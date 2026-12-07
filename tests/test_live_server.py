"""Unit and integration tests for Zero-Latency Stall Bank and B2-Live Server."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
import uuid

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from arcuate.backends.beta_expressive import (
    FRAME_SAMPLES,
    TARGET_SAMPLE_RATE,
    BetaExpressiveBackend,
    split_clauses,
)
from arcuate.live_server import (
    APP_SHM_BUS_KEY,
    APP_STRATA_CLIENT_KEY,
    DEFAULT_CONFIG_PATH,
    create_app,
    load_b2_config,
)
from arcuate.psh_pivot import HESITATION_CUES, PSHPivotController, StallAudioBank
from arcuate.shm_bus import DialogueState, ShmAvatarBus


def test_beta_stall_bank_warming_and_zero_ms_lookup(tmp_path: Path) -> None:
    """Verify StallAudioBank warming and 0-ms cached stall playback in BetaExpressiveBackend."""
    recorded_texts: list[str] = []

    class _RecordingTTS:
        def processor(self, text: str, return_tensors: str | None = None) -> dict[str, list[int]]:
            del return_tensors
            return {"input_ids": list(range(max(1, len(text.split()))))}

        def generate_custom_voice(
            self,
            text: str,
            speaker: str,
            language: str,
            instruct: str,
        ) -> tuple[list[np.ndarray], int]:
            del speaker, language, instruct
            recorded_texts.append(text)
            t = np.arange(FRAME_SAMPLES * 4, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
            wav = (0.20 * np.sin(2.0 * np.pi * 160.0 * t)).astype(np.float32)
            return [wav], TARGET_SAMPLE_RATE

    bank = StallAudioBank()
    psh = PSHPivotController(audio_bank=bank)
    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=False,
        psh_controller=psh,
        warm_stall_bank=True,
        stall_bank=bank,
    )
    backend._tts = _RecordingTTS()

    counts = backend.warm_stall_bank_clips()
    assert backend._stall_bank_warmed is True
    assert set(counts.keys()) == set(HESITATION_CUES)
    assert len(recorded_texts) == len(HESITATION_CUES)

    # Clear call log; Tier-2 hesitation stall must come from StallAudioBank in ~0 ms, NOT TTS.
    recorded_texts.clear()
    shm_name = f"arcuate_stall_test_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=32, create=True)
    try:
        res = backend.synthesize_span_turn(
            case_id="stall_cached",
            user_prompt_wav=None,
            brain_oral_text="Your deployment is healthy.",
            tone="warm_happy",
            rate="normal",
            out_wav_path=tmp_path / "cached_stall.wav",
            shm_bus=bus,
            predicted_wait_ms=800.0,
        )
        assert res.floor_claim_ms is not None
        assert res.stall_kind == "um_lengthened"
        assert recorded_texts == ["Your deployment is healthy."]
        assert res.span_prefill_latencies_ms[0] < 10.0

        # Disabling stall bank falls back cleanly to online TTS synthesis for the stall cue.
        recorded_texts.clear()
        backend.set_runtime_config({"enable_stall_bank": False})
        res_fallback = backend.synthesize_span_turn(
            case_id="stall_fallback",
            user_prompt_wav=None,
            brain_oral_text="All metrics nominal.",
            tone="warm_happy",
            rate="normal",
            out_wav_path=tmp_path / "fallback_stall.wav",
            shm_bus=bus,
            predicted_wait_ms=800.0,
        )
        assert len(recorded_texts) == 2
        assert "All metrics nominal." in recorded_texts
        assert res_fallback.duration_s > 0.0
    finally:
        bus.close(unlink=True)
        backend.close()


def test_beta_runtime_config_and_idempotent_close() -> None:
    """Verify B2 runtime config overrides, word-bounded clause splitting, and idempotent close()."""
    backend = BetaExpressiveBackend(enable_turn_ears=False)
    defaults = backend.get_runtime_config()
    assert defaults["enable_stall_bank"] is True
    assert defaults["stall_threshold_ms"] == pytest.approx(180.0)
    assert defaults["crossfade_ms"] == pytest.approx(5.0)

    updated = backend.set_runtime_config(
        {
            "first_packet_min_words": 2,
            "clause_max_words": 5,
            "stall_threshold_ms": 220.0,
            "stall_gain": 0.85,
            "pitch_jitter_scale": 0.15,
            "crossfade_ms": 8.0,
            "enable_stall_bank": False,
        }
    )
    assert updated["first_packet_min_words"] == 2
    assert updated["clause_max_words"] == 5
    assert updated["stall_threshold_ms"] == pytest.approx(220.0)
    assert updated["stall_gain"] == pytest.approx(0.85)
    assert updated["pitch_jitter_scale"] == pytest.approx(0.15)
    assert updated["crossfade_ms"] == pytest.approx(8.0)
    assert updated["enable_stall_bank"] is False

    clauses = split_clauses(
        "One two three four five six seven eight nine ten.",
        first_packet_min_words=2,
        clause_max_words=4,
    )
    assert len(clauses) >= 3
    assert all(len(c.split()) <= 4 for c in clauses)

    backend.close()
    backend.close()


def test_live_server_http_index_and_health() -> None:
    """Verify GET / returns index.html 200 and GET /health returns JSON 200."""
    async def _run() -> None:
        app = create_app(mock=True, shm_name=f"arcuate_http_{uuid.uuid4().hex[:8]}")
        async with TestClient(TestServer(app)) as client:
            resp_idx = await client.get("/")
            assert resp_idx.status == 200
            html = await resp_idx.text()
            assert "avatarCanvas" in html
            assert "/ws" in html

            resp_health = await client.get("/health")
            assert resp_health.status == 200
            payload = await resp_health.json()
            assert payload["status"] == "ok"
            assert payload["mock"] is True
            assert "config" in payload
            assert "bus" in payload
            assert "um_well" in payload["stall_bank_keys"]

    asyncio.run(_run())


def test_live_server_ws_pcm_ears_telemetry_and_eot_turn() -> None:
    """Verify 16 kHz PCM streaming triggers ears telemetry and EOT triggers ASR + turn."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_ears_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.01,
            mock_frame_pace_s=0.002,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                assert hello["sample_rate"] == 24000

                # Send 160 ms of 16 kHz speech-energy PCM, then 160 ms of silence for EOT.
                t = np.arange(2560, dtype=np.float32) / 16000.0
                speech_pcm = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype("<f4")
                silence_pcm = np.zeros(2560, dtype="<f4")

                await ws.send_bytes(speech_pcm.tobytes())
                ears_1 = await ws.receive_json()
                assert ears_1["type"] == "ears"
                assert ears_1["vad"] >= 0.7

                await ws.send_bytes(silence_pcm.tobytes())
                seen_asr = False
                seen_audio = False
                seen_done = False
                for _ in range(80):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.BINARY:
                        pcm = np.frombuffer(msg.data, dtype="<f4")
                        assert pcm.size == FRAME_SAMPLES
                        seen_audio = True
                    elif msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "asr":
                            seen_asr = True
                        elif ev["type"] == "turn_done":
                            seen_done = True
                            break

                assert seen_asr is True
                assert seen_audio is True
                assert seen_done is True

    asyncio.run(_run())


def test_live_server_ws_text_turn_streams_brain_audio_and_avatar() -> None:
    """Verify text_turn streams <preface>/<think>/<oral>, 24 kHz PCM bytes, and avatar_frame."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_turn_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.01,
            mock_frame_pace_s=0.002,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"

                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Explain how GPU isolation works.",
                        "thinking": True,
                        "predicted_wait_ms": 1500.0,
                    }
                )

                brain_tags: list[str] = []
                avatar_states: list[str] = []
                audio_frames = 0
                done_ev: dict[str, object] | None = None

                for _ in range(200):
                    msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                    if msg.type == WSMsgType.BINARY:
                        arr = np.frombuffer(msg.data, dtype="<f4")
                        assert arr.size == FRAME_SAMPLES
                        assert np.all(np.isfinite(arr))
                        audio_frames += 1
                    elif msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "brain_event":
                            brain_tags.append(ev["tag"])
                        elif ev["type"] == "avatar_frame":
                            assert len(ev["kinematic"]) == 12
                            avatar_states.append(ev["state"])
                        elif ev["type"] == "turn_done":
                            done_ev = ev
                            break

                assert "preface" in brain_tags
                assert "think" in brain_tags
                assert "oral" in brain_tags
                assert "stats" in brain_tags
                assert audio_frames > 0
                assert "SPEAKING_GROUNDED_ANSWER" in avatar_states
                assert avatar_states[-1] == "IDLE_LISTENING"
                assert done_ev is not None and done_ev["cancelled"] is False

    asyncio.run(_run())


def test_live_server_ws_barge_in_flushes_under_15ms() -> None:
    """Verify barge_in cancels active turn, flushes ShmAvatarBus, and emits flush_audio < 15 ms."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_barge_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.04,
            mock_frame_pace_s=0.03,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello

                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Give me a long explanation of our voice stack.",
                        "thinking": True,
                        "predicted_wait_ms": 800.0,
                    }
                )

                # Wait until the turn is actively streaming audio/events before barging in.
                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.BINARY:
                        break
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] in ("brain_event", "avatar_frame"):
                            break

                t_send = time.perf_counter()
                await ws.send_json({"type": "barge_in"})

                flush_ev = None
                barge_avatar_ev = None
                cancelled_done = False
                for _ in range(60):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "flush_audio":
                            flush_ev = ev
                            rtt_ms = (time.perf_counter() - t_send) * 1000.0
                            assert rtt_ms < 25.0
                        elif ev["type"] == "avatar_frame" and ev["state"] == "BARGE_IN_INTERRUPTED":
                            barge_avatar_ev = ev
                        elif ev["type"] == "turn_done" and ev["cancelled"] is True:
                            cancelled_done = True
                            break

                assert flush_ev is not None
                assert flush_ev["flush_ms"] < 15.0
                assert flush_ev["barge_in_epoch"] >= 1
                assert barge_avatar_ev is not None
                assert cancelled_done is True
                assert app[APP_SHM_BUS_KEY].active_state == DialogueState.BARGE_IN_INTERRUPTED

    asyncio.run(_run())


def test_live_server_serializes_concurrent_strata_calls() -> None:
    """Verify concurrent turn requests are strictly serialized behind the Strata lock."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_lock_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.02,
            mock_frame_pace_s=0.001,
        )
        async with TestClient(TestServer(app)) as client:
            async def _run_client_turn(prompt: str) -> bool:
                async with client.ws_connect("/ws") as ws:
                    await ws.receive_json()  # hello
                    await ws.send_json({"type": "text_turn", "text": prompt, "thinking": False})
                    for _ in range(120):
                        msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                        if msg.type == WSMsgType.TEXT:
                            ev = json.loads(msg.data)
                            if ev["type"] == "turn_done":
                                return True
                    return False

            done_flags = await asyncio.gather(
                _run_client_turn("First concurrent prompt"),
                _run_client_turn("Second concurrent prompt"),
                _run_client_turn("Third concurrent prompt"),
            )
            assert all(done_flags)
            strata_proxy = app[APP_STRATA_CLIENT_KEY]
            assert strata_proxy.total_calls == 3
            assert strata_proxy.max_concurrent_calls == 1

    asyncio.run(_run())


def test_load_b2_config_unwraps_optimal_json_params(tmp_path: Path) -> None:
    """Verify load_b2_config unwraps nested optimal_b2_config params and applies cleanly to Beta."""
    nested_payload = {
        "trial_number": 8,
        "params": {
            "first_packet_frames": 1,
            "packet_frames": 7,
            "min_first_clause_chars": 24,
            "crossfade_ms": 11.0,
            "temperature": 0.8500000000000001,
            "top_p": 0.75,
            "repetition_penalty": 1.06,
            "stall_threshold_ms": 140.0,
            "stall_gain": 1.2,
        },
        "metrics": {"L_perc": 357.984},
        "utopian_distance": 1.0,
        "feasible": True,
        "metadata": {"seed": 42},
    }
    nested_path = tmp_path / "optimal_nested.json"
    nested_path.write_text(json.dumps(nested_payload), encoding="utf-8")

    unwrapped = load_b2_config(nested_path)
    assert unwrapped == nested_payload["params"]
    assert "trial_number" not in unwrapped
    assert "utopian_distance" not in unwrapped
    assert "metrics" not in unwrapped
    assert "metadata" not in unwrapped

    # Top-level known runtime overrides merge cleanly over nested params without leaking metadata.
    override_payload = dict(nested_payload, oralize=False, streaming=False)
    override_path = tmp_path / "optimal_override.json"
    override_path.write_text(json.dumps(override_payload), encoding="utf-8")
    overridden = load_b2_config(override_path)
    assert overridden["oralize"] is False
    assert overridden["streaming"] is False
    assert overridden["first_packet_frames"] == 1
    assert "trial_number" not in overridden

    # Flat config JSONs continue to work identically.
    flat_payload = {"first_packet_frames": 2, "packet_frames": 4, "stall_threshold_ms": 180.0}
    flat_path = tmp_path / "flat.json"
    flat_path.write_text(json.dumps(flat_payload), encoding="utf-8")
    assert load_b2_config(flat_path) == flat_payload

    # Real optimal_b2_config.json (if present) unwraps identically.
    if DEFAULT_CONFIG_PATH.is_file():
        real_cfg = load_b2_config(DEFAULT_CONFIG_PATH)
        assert "trial_number" not in real_cfg
        assert "utopian_distance" not in real_cfg
        assert real_cfg["first_packet_frames"] == 1
        assert real_cfg["packet_frames"] == 7
        assert real_cfg["min_first_clause_chars"] == 24
        assert real_cfg["crossfade_ms"] == pytest.approx(11.0)
        assert real_cfg["stall_threshold_ms"] == pytest.approx(140.0)
        assert real_cfg["stall_gain"] == pytest.approx(1.2)

    backend = BetaExpressiveBackend(enable_turn_ears=False, warm_stall_bank=False)
    try:
        applied = backend.set_runtime_config(unwrapped)
        assert backend.first_packet_frames == 1
        assert backend.packet_frames == 7
        assert backend.stall_threshold_ms == pytest.approx(140.0)
        assert backend.stall_gain == pytest.approx(1.2)
        assert backend.crossfade_ms == pytest.approx(11.0)
        assert backend.min_first_clause_chars == 24
        assert backend.temperature == pytest.approx(0.85)
        assert backend.top_p == pytest.approx(0.75)
        assert backend.repetition_penalty == pytest.approx(1.06)

        runtime = backend.get_runtime_config()
        assert runtime == applied
        assert runtime["first_packet_frames"] == 1
        assert runtime["packet_frames"] == 7
        assert runtime["stall_threshold_ms"] == pytest.approx(140.0)
        assert runtime["stall_gain"] == pytest.approx(1.2)
        assert runtime["crossfade_ms"] == pytest.approx(11.0)
        assert runtime["min_first_clause_chars"] == 24
        assert runtime["temperature"] == pytest.approx(0.85)
        assert runtime["top_p"] == pytest.approx(0.75)
        assert runtime["repetition_penalty"] == pytest.approx(1.06)
    finally:
        backend.close()
