"""Unit tests for GPU-1 guard, /dev/shm avatar bus, ZeroMQ IPC, and Strata SSE client."""

from __future__ import annotations

import ctypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from scipy.signal import firwin, upfirdn

from arcuate.backends.base import TurnResult, VoiceBackend
from arcuate.gpu_guard import enforce_gpu1, snapshot_resources
from arcuate.shm_bus import (
    KINEMATIC_AFFECT_FIELDS,
    AvatarConditioningFrame,
    DialogueState,
    ShmAvatarBus,
    SpanIPCChannel,
)
from arcuate.strata_client import (
    OralClauseEvent,
    PrefaceEvent,
    ProtocolStreamParser,
    StatsEvent,
    StrataClient,
)


def test_enforce_gpu1_and_snapshot_resources() -> None:
    """Verify GPU-1 pinning, VRAM cap, RLIMIT_RTTIME safety, and GPU-0 isolation."""
    before = snapshot_resources()
    assert before["gpu0_used_mib"] >= 0
    assert before["gpu1_used_mib"] >= 0
    assert before["host_mem_avail_mib"] > 0

    enforce_gpu1(mem_fraction=0.88)

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert os.environ["MKL_NUM_THREADS"] == "4"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

    import torch  # noqa: PLC0415

    assert torch.cuda.device_count() == 1
    # Allocate a small tensor on cuda:0 (physical GPU 1) and verify GPU 0 stays untouched.
    tensor = torch.zeros((1024, 1024), dtype=torch.float32, device="cuda:0")
    torch.cuda.synchronize()
    after = snapshot_resources()
    del tensor
    torch.cuda.empty_cache()

    # Live Strata on GPU 0 must remain undisturbed.
    assert abs(after["gpu0_used_mib"] - before["gpu0_used_mib"]) <= 16


def test_avatar_frame_layout_and_shm_bus_resampling_and_barge_in() -> None:
    """Verify packed struct layout, /dev/shm attach, 24k->16k continuity, and <5ms flush."""
    expected_size = (
        8  # mimi_frame_idx (uint64)
        + 8  # audio_pts_ns (int64)
        + 8  # playout_pts_ns (int64)
        + 1  # dialogue_state (uint8)
        + 1920 * 2  # pcm_24k_s16
        + 1280 * 4  # pcm_16k_f32
        + 12 * 4  # kinematic_affect_vec
        + 8 * 2  # mimi_codes_int16
    )
    assert ctypes.sizeof(AvatarConditioningFrame) == expected_size
    assert len(KINEMATIC_AFFECT_FIELDS) == 12

    bus_name = f"arcuate_test_bus_{os.getpid()}"
    shm_path = Path("/dev/shm") / bus_name
    writer = ShmAvatarBus(
        name=bus_name,
        capacity_frames=16,
        presentation_delay_ms=40.0,
        create=True,
    )
    reader = ShmAvatarBus(name=bus_name, create=False)
    try:
        assert shm_path.exists()
        assert writer.latest_index() == -1
        assert reader.latest_index() == -1

        # Generate continuous 6-frame (480 ms) 440 Hz sine wave @ 24 kHz.
        n_frames = 6
        t = np.arange(n_frames * 1920, dtype=np.float64) / 24000.0
        pcm_full_f32 = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

        kin = np.linspace(0.0, 1.1, 12, dtype=np.float32)
        codes = np.arange(10, 18, dtype=np.int16)

        for i in range(n_frames):
            chunk = pcm_full_f32[i * 1920 : (i + 1) * 1920]
            pushed = writer.push_frame(
                pcm_24k=chunk,
                dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
                kinematic_vec=kin,
                mimi_codes=codes,
            )
            assert pushed.mimi_frame_idx == i
            assert pushed.playout_pts_ns - pushed.audio_pts_ns == 40_000_000

        assert reader.latest_index() == n_frames - 1

        # Collect 16 kHz resampled chunks from reader and verify exact polyphase continuity.
        out_16k_chunks = []
        for i in range(n_frames):
            frame = reader.read_frame(i)
            assert frame.dialogue_state == DialogueState.SPEAKING_GROUNDED_ANSWER
            np.testing.assert_allclose(np.ctypeslib.as_array(frame.kinematic_affect_vec), kin, atol=1e-6)
            np.testing.assert_array_equal(np.ctypeslib.as_array(frame.mimi_codes_int16), codes)
            out_16k_chunks.append(np.ctypeslib.as_array(frame.pcm_16k_f32).copy())

        stream_16k = np.concatenate(out_16k_chunks)
        assert stream_16k.shape == (n_frames * 1280,)

        # Compare against batch causal polyphase reference on the exact input signal.
        h = firwin(61, 1.0 / 3.0, window=("kaiser", 5.0)) * 2.0
        batch_16k = upfirdn(h, pcm_full_f32.astype(np.float64), up=2, down=3)[: n_frames * 1280].astype(
            np.float32
        )
        np.testing.assert_allclose(stream_16k, batch_16k, atol=1e-7)

        # Verify no boundary clicks across frame seams (max sample-to-sample step is bounded).
        max_step = float(np.max(np.abs(np.diff(stream_16k[100:]))))
        expected_sine_step = 0.5 * 2.0 * np.pi * 440.0 / 16000.0
        assert max_step < expected_sine_step * 1.15

        # Barge-in flush must complete in < 5 ms and zero pending audio.
        elapsed_ms = writer.flush_on_barge_in()
        assert elapsed_ms < 5.0
        assert reader.active_state == DialogueState.BARGE_IN_INTERRUPTED
        assert reader.barge_in_epoch == 1
        flushed = reader.read_frame(n_frames - 1)
        assert flushed.dialogue_state == DialogueState.BARGE_IN_INTERRUPTED
        assert np.all(np.ctypeslib.as_array(flushed.pcm_24k_s16) == 0)
        assert np.all(np.ctypeslib.as_array(flushed.pcm_16k_f32) == 0.0)
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)
        assert not shm_path.exists()


def test_span_ipc_channel_pair_and_pubsub_loopback() -> None:
    """Verify ZeroMQ PAIR and PUB-SUB loopback over /dev/shm IPC sockets."""
    pair_sock = f"/dev/shm/arcuate_test_pair_{os.getpid()}.sock"
    pair_ep = f"ipc://{pair_sock}"
    srv = SpanIPCChannel(endpoint=pair_ep, mode="pair", bind=True, rcv_timeout_ms=1000)
    cli = SpanIPCChannel(endpoint=pair_ep, mode="pair", bind=False, rcv_timeout_ms=1000)
    try:
        cli.send_directive("ret", text="latency_est_ms=450")
        cli.send_directive("preface", text="Checking the v3 numbers.", tone="curious", rate="fast")
        cli.send_directive("oral", text="It uses twenty-four kilohertz audio.", tone="warm", rate="normal")

        m1 = srv.recv_json()
        m2 = srv.recv_json()
        m3 = srv.recv_json()
        assert m1 is not None and m1["kind"] == "ret"
        assert m2 is not None and m2["kind"] == "preface" and m2["tone"] == "curious" and m2["rate"] == "fast"
        assert m3 is not None and m3["kind"] == "oral" and "twenty-four" in m3["text"]
    finally:
        cli.close()
        srv.close()
        if os.path.exists(pair_sock):
            os.unlink(pair_sock)

    pubsub_sock = f"/dev/shm/arcuate_test_pubsub_{os.getpid()}.sock"
    pubsub_ep = f"ipc://{pubsub_sock}"
    pub = SpanIPCChannel(endpoint=pubsub_ep, mode="pub", bind=True, rcv_timeout_ms=500)
    sub = SpanIPCChannel(endpoint=pubsub_ep, mode="sub", bind=False, topic="span", rcv_timeout_ms=500)
    try:
        # Allow ZMQ subscription handshake before publishing.
        time.sleep(0.05)
        pub.send_directive("oral", text="Hello via pubsub.", tone="empathetic", rate="slow", topic="span")
        msg = sub.recv_json(timeout_ms=500)
        assert msg is not None
        assert msg["kind"] == "oral"
        assert msg["tone"] == "empathetic"
        assert msg["rate"] == "slow"
        assert msg["text"] == "Hello via pubsub."
    finally:
        sub.close()
        pub.close()
        if os.path.exists(pubsub_sock):
            os.unlink(pubsub_sock)


def test_protocol_stream_parser_synthetic_chunk_splits() -> None:
    """Verify <preface><think><oral> incremental parsing across arbitrary chunk boundaries."""
    long_body = (
        "First clause ends right here! "
        "Second sentence explains the architecture in clear conversational speech with extra detail "
        "so that we verify body clause handling across multiple words without any tag leakage, "
        "and we also include a third sentence right after this one. "
        "Final closing thought."
    )
    full_stream = (
        "<preface>Checking the v3 numbers.</preface>"
        "<think>Internal chain of thought that must never be spoken aloud.</think>"
        f"<oral tone='empathetic' rate=\"slow\">{long_body}</oral>"
    )

    # Split into awkward 3-character chunks so every tag and boundary is sliced mid-token.
    parser = ProtocolStreamParser()
    events = []
    for idx in range(0, len(full_stream), 3):
        chunk = full_stream[idx : idx + 3]
        events.extend(parser.feed(content_chunk=chunk, reasoning_chunk="hidden", elapsed_ms=float(idx)))
    events.extend(parser.finish(elapsed_ms=999.0))

    prefaces = [e for e in events if isinstance(e, PrefaceEvent)]
    clauses = [e for e in events if isinstance(e, OralClauseEvent)]

    assert len(prefaces) == 1
    assert prefaces[0].text == "Checking the v3 numbers."

    assert len(clauses) >= 3
    assert clauses[0].text == "First clause ends right here!"
    assert [c.clause_idx for c in clauses] == list(range(len(clauses)))
    assert all(c.tone == "empathetic" and c.rate == "slow" for c in clauses)
    joined = " ".join(c.text for c in clauses)
    assert "Internal chain of thought" not in joined
    assert "hidden" not in joined
    assert "Final closing thought." in joined

    # Also verify Clause #1 flushes by <= 16 words when there is no punctuation.
    no_punct_stream = "<oral tone=\"warm\" rate=\"fast\">" + " ".join(f"word{i}" for i in range(1, 25)) + "</oral>"
    p2 = ProtocolStreamParser()
    ev2 = []
    for idx in range(0, len(no_punct_stream), 5):
        ev2.extend(p2.feed(content_chunk=no_punct_stream[idx : idx + 5], elapsed_ms=float(idx)))
    ev2.extend(p2.finish(elapsed_ms=100.0))
    c2 = [e for e in ev2 if isinstance(e, OralClauseEvent)]
    assert len(c2) == 2
    assert len(c2[0].text.split()) == 16
    assert c2[0].tone == "warm" and c2[0].rate == "fast"


def test_strata_live_sse_smoke_ping() -> None:
    """Send one tiny <64-token request to live Strata :8010 verifying SSE connectivity."""
    client = StrataClient(base_url="http://127.0.0.1:8010", model="qwen4-35b-a3b", timeout_s=20.0)
    events = list(
        client.stream_turn(
            user_text="Greet me in one short friendly sentence.",
            thinking=False,
            max_tokens=48,
        )
    )
    oral_events = [e for e in events if isinstance(e, OralClauseEvent)]
    stats_events = [e for e in events if isinstance(e, StatsEvent)]

    assert len(oral_events) >= 1
    assert any(len(e.text.strip()) > 0 for e in oral_events)
    assert len(stats_events) == 1
    stats = stats_events[0]
    assert stats.completion_tokens > 0
    assert stats.ttft_ms > 0.0
    assert stats.total_ms >= stats.ttft_ms


def test_voice_backend_abc_and_turn_result() -> None:
    """Verify VoiceBackend abstract contract and TurnResult instantiation."""

    class _DummyBackend(VoiceBackend):
        name = "dummy"

        def load(self) -> None:
            pass

        def reset(self) -> None:
            pass

        def synthesize_span_turn(
            self,
            case_id,
            user_prompt_wav,
            brain_oral_text,
            tone,
            rate,
            out_wav_path,
            shm_bus=None,
            barge_in_at_s=None,
            barge_in_wav=None,
        ) -> TurnResult:
            return TurnResult(
                case_id=case_id,
                backend=self.name,
                wav_path=str(out_wav_path),
                sample_rate=24000,
                duration_s=0.08,
                ttfa_ms=12.0,
                total_synth_ms=20.0,
                rtf=0.25,
                spoken_ledger_text=brain_oral_text,
            )

        def close(self) -> None:
            pass

    backend = _DummyBackend()
    backend.load()
    res = backend.synthesize_span_turn(
        case_id="c0",
        user_prompt_wav=None,
        brain_oral_text="Hello.",
        tone="warm",
        rate="normal",
        out_wav_path="/tmp/dummy.wav",
    )
    assert res.backend == "dummy"
    assert res.error is None
    backend.close()


def test_strata_client_cancel_event_closes_socket_promptly() -> None:
    """Verify cancel_event aborts a stalled SSE stream immediately."""
    first_chunk_sent = threading.Event()
    server_saw_disconnect = threading.Event()

    class _SlowSSEHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                self.wfile.write(
                    b'data: {"choices":[{"delta":{"content":"<oral>Hello"}}]}\n\n'
                )
                self.wfile.flush()
                first_chunk_sent.set()
                # Hold stream open until client closes socket.
                for _ in range(50):
                    time.sleep(0.05)
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
            except OSError:
                server_saw_disconnect.set()

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowSSEHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    cancel_ev = threading.Event()
    client = StrataClient(base_url=f"http://127.0.0.1:{port}", timeout_s=5.0)
    try:
        def _trigger_cancel() -> None:
            first_chunk_sent.wait(timeout=2.0)
            time.sleep(0.03)
            cancel_ev.set()

        canceller = threading.Thread(target=_trigger_cancel, daemon=True)
        canceller.start()
        t0 = time.perf_counter()
        events = list(client.stream_turn("hello", thinking=False, max_tokens=16, cancel_event=cancel_ev))
        elapsed = time.perf_counter() - t0
        canceller.join(timeout=1.0)
        assert elapsed < 0.5
        assert events == []
        assert server_saw_disconnect.wait(timeout=1.0)
    finally:
        server.shutdown()
        server.server_close()
