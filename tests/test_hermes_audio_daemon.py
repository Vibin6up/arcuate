"""CPU unit tests for arcuate.hermes_audio_daemon (Hermes Discord Gateway bridge)."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import time
import uuid

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest
import torch

from arcuate.hermes_audio_daemon import (
    ArcuateAudioDaemon,
    StreamingBimodalSplitter,
    WhisperEarEngine,
    pcm_24k_mono_f32_to_48k_stereo_s16,
    pcm_48k_stereo_s16_to_16k_mono_f32,
    register_daemon_routes,
)
from arcuate.platonic.nullspace_word_stress import (
    LexicalNullspaceProjector,
    measure_lexical_orthogonality,
)
from arcuate.platonic.shm_tap_ring import (
    PLATONIC_COORDS_OFFSET,
    PLATONIC_FLAG_NONE,
    PLATONIC_FLAG_SINK_TOKEN,
    PLATONIC_FRAME_SIZE,
    PLATONIC_HEADER_SIZE,
    PLATONIC_RANK_K,
    PlatonicTapRing,
)
from arcuate.platonic.slot_isolated_tts import (
    K_STYLE_SLOTS,
    L_CLOSE,
    L_OPEN,
    L_PREFIX,
    fit_slot_isolated_prefix_chart,
    save_slot_prefix_chart,
)


def _unique_tap_name(prefix: str = "hermes_tap") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _make_48k_stereo_sine(freq_hz: float, duration_ms: float, amp: float = 0.25) -> bytes:
    n_samples = int(round(48000 * duration_ms / 1000.0))
    t = np.arange(n_samples, dtype=np.float64) / 48000.0
    mono = amp * np.sin(2.0 * np.pi * freq_hz * t)
    s16 = np.rint(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
    stereo = np.column_stack([s16, s16])
    return stereo.tobytes()


def _make_48k_stereo_silence(duration_ms: float) -> bytes:
    n_samples = int(round(48000 * duration_ms / 1000.0))
    return b"\x00" * (n_samples * 4)


def _make_test_slot_chart_pt(path: Path) -> Path:
    rng = np.random.default_rng(123)
    n_anchors, dim = 24, 256
    brain_states = torch.from_numpy(rng.standard_normal((n_anchors, dim)).astype(np.float32))
    slot_targets = torch.from_numpy(rng.standard_normal((n_anchors, K_STYLE_SLOTS, 2048)).astype(np.float32) * 0.1)
    e_open = torch.from_numpy(rng.standard_normal((1, L_OPEN, 2048)).astype(np.float32) * 0.05)
    e_close = torch.from_numpy(rng.standard_normal((1, L_CLOSE, 2048)).astype(np.float32) * 0.05)
    chart = fit_slot_isolated_prefix_chart(brain_states, slot_targets, e_open, e_close, layer_brain=14)
    return save_slot_prefix_chart(chart, path)


def _make_test_nullspace_pt(path: Path) -> Path:
    rng = np.random.default_rng(321)
    e_vocab = torch.from_numpy(rng.standard_normal((128, 2048)).astype(np.float32))
    projector = LexicalNullspaceProjector.fit_from_token_embeddings(e_vocab, rank=32)
    torch.save({"projector": projector}, path)
    return path


def test_pure_numpy_resamplers_shapes_fidelity_and_latency() -> None:
    """Verify 48k<->16k/24k pure-NumPy resamplers meet shape, signal fidelity, and <0.2ms SLA."""
    assert pcm_48k_stereo_s16_to_16k_mono_f32(b"").size == 0
    assert pcm_48k_stereo_s16_to_16k_mono_f32(b"\x01\x02").size == 0
    assert pcm_24k_mono_f32_to_48k_stereo_s16(np.zeros(0, dtype=np.float32)) == b""

    # 1. Exact frame sizes for 20 ms and 80 ms.
    in_20ms = _make_48k_stereo_sine(440.0, 20.0, amp=0.5)
    out_20ms = pcm_48k_stereo_s16_to_16k_mono_f32(in_20ms)
    assert out_20ms.shape == (320,)
    assert out_20ms.dtype == np.float32
    assert out_20ms.flags["C_CONTIGUOUS"]

    in_80ms = _make_48k_stereo_sine(440.0, 80.0, amp=0.5)
    out_80ms = pcm_48k_stereo_s16_to_16k_mono_f32(in_80ms)
    assert out_80ms.shape == (1280,)

    # 2. Signal fidelity: 440 Hz tone preserved cleanly; 14 kHz ultrasonic tone attenuated.
    t_16k = np.arange(out_80ms.size, dtype=np.float64) / 16000.0
    ref_440 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_16k)
    corr = float(np.corrcoef(out_80ms[16:-16], ref_440[16:-16])[0, 1])
    assert corr > 0.995

    alias_tone = _make_48k_stereo_sine(14000.0, 80.0, amp=0.5)
    alias_16k = pcm_48k_stereo_s16_to_16k_mono_f32(alias_tone)
    alias_rms = float(np.sqrt(np.mean(alias_16k[16:-16] ** 2)))
    pass_rms = float(np.sqrt(np.mean(out_80ms[16:-16] ** 2)))
    assert alias_rms < 0.05 * pass_rms

    # 3. 24k mono f32 -> 48k stereo s16 shape, L==R symmetry, and correlation fidelity.
    t_24k = np.arange(1920, dtype=np.float32) / 24000.0
    sig_24k = (0.4 * np.sin(2.0 * np.pi * 440.0 * t_24k)).astype(np.float32)
    out_48k_bytes = pcm_24k_mono_f32_to_48k_stereo_s16(sig_24k)
    assert len(out_48k_bytes) == 1920 * 2 * 2 * 2  # 15360 bytes (80 ms @ 48k stereo s16)
    stereo_arr = np.frombuffer(out_48k_bytes, dtype="<i2").reshape(-1, 2)
    assert np.array_equal(stereo_arr[:, 0], stereo_arr[:, 1])

    t_48k = np.arange(3840, dtype=np.float64) / 48000.0
    ref_48k = 0.4 * np.sin(2.0 * np.pi * 440.0 * t_48k)
    got_48k = stereo_arr[:, 0].astype(np.float64) / 32767.0
    corr_up = float(np.corrcoef(got_48k[8:-8], ref_48k[8:-8])[0, 1])
    assert corr_up > 0.999

    # 4. Latency benchmark (< 0.2 ms per 80 ms frame after warmup).
    for _ in range(10):
        pcm_48k_stereo_s16_to_16k_mono_f32(in_80ms)
        pcm_24k_mono_f32_to_48k_stereo_s16(sig_24k)

    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        pcm_48k_stereo_s16_to_16k_mono_f32(in_80ms)
    down_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    t1 = time.perf_counter()
    for _ in range(n_iters):
        pcm_24k_mono_f32_to_48k_stereo_s16(sig_24k)
    up_ms = (time.perf_counter() - t1) * 1000.0 / n_iters

    assert down_ms < 0.2, f"48k->16k mean latency {down_ms:.4f} ms >= 0.2 ms"
    assert up_ms < 0.2, f"24k->48k mean latency {up_ms:.4f} ms >= 0.2 ms"


def test_tap_ring_consumption_sink_filtering_crc_and_barge_epoch(tmp_path: Path) -> None:
    """Verify lazy TapRing attach, sink-token filtering, CRC rejection, velocity pivot & barge_epoch."""
    tap_name = _unique_tap_name()
    slot_pt = _make_test_slot_chart_pt(tmp_path / "slot_prefix_chart_35b.pt")

    daemon = ArcuateAudioDaemon(
        mode="platonic_lossless",
        mock=True,
        tap_ring_name=tap_name,
        slot_chart_path=slot_pt,
        nullspace_stress_path=None,
        ear_chart_path=None,
    )
    try:
        # Ring not created yet -> clean fallback.
        empty_poll = daemon.consume_latest_strata_tap()
        assert empty_poll["ring_attached"] is False
        assert empty_poll["tap_frames_read"] == 0
        assert empty_poll["crc_ok"] is False

        producer = PlatonicTapRing(name=tap_name, capacity=16, create=True)
        try:
            rng = np.random.default_rng(77)
            v_sink = rng.standard_normal(PLATONIC_RANK_K).astype(np.float32)
            v_tok1 = np.zeros(PLATONIC_RANK_K, dtype=np.float32)
            v_tok1[:64] = 1.0
            v_tok2 = np.zeros(PLATONIC_RANK_K, dtype=np.float32)
            v_tok2[64:128] = 2.0  # Orthogonal + large delta -> velocity_pivot=True

            producer.publish_frame(
                seq_id=10, token_idx=0, token_id=1, vec_256=v_sink, flags=PLATONIC_FLAG_SINK_TOKEN
            )
            producer.publish_frame(
                seq_id=10, token_idx=1, token_id=2, vec_256=v_tok1, flags=PLATONIC_FLAG_NONE
            )
            producer.publish_frame(
                seq_id=10, token_idx=2, token_id=3, vec_256=v_tok2, flags=PLATONIC_FLAG_NONE
            )

            tel = daemon.consume_latest_strata_tap()
            assert tel["ring_attached"] is True
            assert tel["sink_frames_skipped"] == 1
            assert tel["tap_frames_read"] == 2
            assert tel["crc_ok"] is True
            assert tel["tap_rtt_us"] >= 0.0
            assert tel["velocity_norm"] > 1.0
            assert tel["velocity_pivot"] is True
            assert tel["barge_epoch"] == 0
            assert tel["has_virtual_prefix"] is True
            assert daemon.backend._active_platonic_prefix is not None
            assert tuple(daemon.backend._active_platonic_prefix.shape) == (1, L_PREFIX, 2048)

            # Re-polling with no new frames reads 0 frames.
            tel_idle = daemon.consume_latest_strata_tap()
            assert tel_idle["tap_frames_read"] == 0

            # Corrupt next published slot CRC in /dev/shm -> must reject frame.
            bad_slot = producer.publish_frame(
                seq_id=10, token_idx=3, token_id=4, vec_256=v_tok1, flags=PLATONIC_FLAG_NONE
            )
            bad_off = PLATONIC_HEADER_SIZE + (bad_slot % producer.capacity) * PLATONIC_FRAME_SIZE + PLATONIC_COORDS_OFFSET
            producer._shm.buf[bad_off] ^= 0xFF
            tel_bad = daemon.consume_latest_strata_tap()
            assert tel_bad["crc_errors"] == 1
            assert tel_bad["tap_frames_read"] == 0
            assert tel_bad["crc_ok"] is False

            # Barge-in flush increments barge_epoch and clears active virtual prefix.
            producer.flush_barge_in()
            tel_flush = daemon.consume_latest_strata_tap()
            assert tel_flush["barge_epoch"] == 1
            assert tel_flush["barge_invalidated"] is True
            assert tel_flush["tap_frames_read"] == 0
            assert daemon.backend._active_platonic_prefix is None

            # New frame after barge-in is consumed under new epoch.
            producer.publish_frame(
                seq_id=11, token_idx=0, token_id=5, vec_256=v_tok1, flags=PLATONIC_FLAG_NONE
            )
            tel_post = daemon.consume_latest_strata_tap()
            assert tel_post["barge_epoch"] == 1
            assert tel_post["tap_frames_read"] == 1
            assert tel_post["crc_ok"] is True
            assert tel_post["has_virtual_prefix"] is True
        finally:
            producer.close(unlink=True)
    finally:
        daemon.close()


def test_ab_mode_toggle_lossless_vs_chained_baseline(tmp_path: Path) -> None:
    """Verify A/B switch gates Ear affect key, EOT timing, TapRing prefix, splitter, and nullspace."""
    tap_name = _unique_tap_name()
    slot_pt = _make_test_slot_chart_pt(tmp_path / "slot_prefix_chart_35b.pt")
    null_pt = _make_test_nullspace_pt(tmp_path / "nullspace_stress_35b.pt")

    producer = PlatonicTapRing(name=tap_name, capacity=8, create=True)
    producer.publish_frame(
        seq_id=1,
        token_idx=0,
        token_id=42,
        vec_256=np.ones(PLATONIC_RANK_K, dtype=np.float32) * 0.25,
        flags=PLATONIC_FLAG_NONE,
    )

    daemon = ArcuateAudioDaemon(
        mode="platonic_lossless",
        mock=True,
        tap_ring_name=tap_name,
        slot_chart_path=slot_pt,
        nullspace_stress_path=null_pt,
        ear_chart_path=None,
    )
    try:
        # 1. Lossless EOT: speech + 160 ms silence immediately triggers EOT (0.65) + 512-B ear key.
        speech = _make_48k_stereo_sine(220.0, 160.0, amp=0.28)
        silence_160 = _make_48k_stereo_silence(160.0)

        r1 = daemon.process_incoming_48k_chunk("u1", speech, agent_speaking=False)
        assert r1["vad"] > 0.7
        assert r1["ear_packet_bytes"] == 512
        assert r1["finalized_text"] is None

        r2 = daemon.process_incoming_48k_chunk("u1", silence_160, agent_speaking=False, mock_text="Check GPU status.")
        assert r2["eot"] >= 0.65
        assert r2["ear_packet_bytes"] == 512
        assert r2["ear_affect_hint"] is not None
        assert r2["finalized_text"] == "Check GPU status."

        # Lossless TapRing + Splitter (24-char Clause #1) + Nullspace word stress.
        tap_res = daemon.consume_latest_strata_tap()
        assert tap_res["has_virtual_prefix"] is True
        assert daemon.backend._active_platonic_prefix is not None

        clauses_lossless = daemon.splitter.split(
            "<think>internal reasoning</think><oral tone='warm'>Check the southern pressure gauge, and confirm valve four.</oral>",
            mode="platonic_lossless",
        )
        assert len(clauses_lossless) == 2
        assert len(clauses_lossless[0]) >= 24

        pcm_chunks = list(
            daemon.synthesize_clause_pcm_24k(
                "Deliver the blue folder to station four.",
                focus_word="blue",
            )
        )
        assert len(pcm_chunks) >= 1
        assert daemon._last_word_stress is not None
        assert daemon._last_word_stress["projected"] is True
        assert daemon._last_word_stress["lexical_leakage_norm_ratio"] < 1e-5

        # Verify projector orthogonality directly as well.
        proj = daemon._nullspace_projector
        assert proj is not None
        raw_d = torch.randn(2048, dtype=torch.float32)
        proj_d = proj.project_stress_delta(raw_d)
        ortho = measure_lexical_orthogonality(raw_d, proj_d, proj.U_lex)
        assert ortho["proj_lexical_norm_ratio"] < 1e-6

        # 2. Switch to chained_baseline -> clears prefix, disables Ear key, waits 1.2s silence, strips tags.
        mode_res = daemon.set_mode("chained_baseline")
        assert mode_res["mode"] == "chained_baseline"
        assert daemon.backend._active_platonic_prefix is None

        # Publish new tap frame; baseline consume_latest_strata_tap must disable injection.
        producer.publish_frame(
            seq_id=2, token_idx=0, token_id=99, vec_256=np.ones(PLATONIC_RANK_K, dtype=np.float32)
        )
        tap_base = daemon.consume_latest_strata_tap()
        assert tap_base["disabled_by_mode"] is True
        assert tap_base["has_virtual_prefix"] is False
        assert daemon.backend._active_platonic_prefix is None

        # Baseline speech + 160 ms silence must NOT trigger EOT yet; needs >= 1.2 s silence.
        b1 = daemon.process_incoming_48k_chunk("u2", speech, agent_speaking=False)
        assert b1["ear_packet_bytes"] == 0
        assert b1["ear_affect_hint"] is None

        b_short = daemon.process_incoming_48k_chunk("u2", silence_160, agent_speaking=False)
        assert b_short["eot"] == 0.0
        assert b_short["finalized_text"] is None

        # Feed remaining 1120 ms of silence (total 1280 ms >= 1200 ms).
        b_done = daemon.process_incoming_48k_chunk(
            "u2",
            _make_48k_stereo_silence(1120.0),
            agent_speaking=False,
            mock_text="<think>hidden</think><oral>Check **status** now.</oral>",
        )
        assert b_done["eot"] == 1.0
        assert b_done["ear_packet_bytes"] == 0
        assert b_done["ear_affect_hint"] is None
        assert b_done["finalized_text"] == "Check status now."

        # Baseline splitter uses [.!?] sentence boundaries rather than 24-char comma split.
        clauses_base = daemon.splitter.split(
            "Check the southern pressure gauge, and confirm valve four. Ready now.",
            mode="chained_baseline",
        )
        assert clauses_base == [
            "Check the southern pressure gauge, and confirm valve four.",
            "Ready now.",
        ]

        # Baseline synthesis must NOT trigger nullspace word stress or virtual prefix.
        stress_count_before = daemon.get_status()["telemetry"]["by_mode"]["chained_baseline"]["word_stress_applications"]
        base_48k_chunks = list(
            daemon.synthesize_clause_48k_stereo(
                "Deliver the blue folder to station four.",
                focus_word="blue",
            )
        )
        assert len(base_48k_chunks) >= 1
        assert all(len(c) > 0 and len(c) % 4 == 0 for c in base_48k_chunks)
        assert daemon.get_status()["telemetry"]["by_mode"]["chained_baseline"]["word_stress_applications"] == stress_count_before

        # Separate telemetry tracked per mode.
        status = daemon.get_status()
        assert status["telemetry"]["by_mode"]["platonic_lossless"]["eot_triggers"] == 1
        assert status["telemetry"]["by_mode"]["chained_baseline"]["eot_triggers"] == 1
        assert status["telemetry"]["by_mode"]["platonic_lossless"]["tap_prefix_injections"] >= 1
        assert status["telemetry"]["by_mode"]["chained_baseline"]["tap_prefix_injections"] == 0
    finally:
        daemon.close()
        producer.close(unlink=True)


def test_overlap_pragmatics_backchannel_duck_vs_steer_vs_hard_stop() -> None:
    """Verify 3-way Overlap Pragmatics: backchannel 0.85x duck vs steer vs hard_stop flush."""
    tap_name = _unique_tap_name()
    producer = PlatonicTapRing(name=tap_name, capacity=8, create=True)
    producer.publish_frame(
        seq_id=5, token_idx=0, token_id=7, vec_256=np.ones(PLATONIC_RANK_K, dtype=np.float32)
    )

    daemon = ArcuateAudioDaemon(
        mode="platonic_lossless",
        mock=True,
        tap_ring_name=tap_name,
        slot_chart_path=None,
        nullspace_stress_path=None,
        ear_chart_path=None,
    )
    try:
        # Reference unducked RMS on stream_id="s_ref"
        unducked = np.concatenate(
            list(daemon.synthesize_clause_pcm_24k("Testing volume level.", stream_id="s_ref"))
        )
        unducked_rms = float(np.sqrt(np.mean(unducked**2)))

        # 1. Soft backchannel while agent_speaking=True -> duck 0.85x, no tap flush.
        soft_bc = _make_48k_stereo_sine(180.0, 80.0, amp=0.03)
        res_bc = daemon.process_incoming_48k_chunk("s_overlap", soft_bc, agent_speaking=True)
        assert res_bc["overlap_action"] == "backchannel"
        assert res_bc["duck_gain"] == pytest.approx(0.85)
        assert res_bc["barge_in_flushed"] is False
        assert producer.barge_epoch == 0

        ducked = np.concatenate(
            list(daemon.synthesize_clause_pcm_24k("Testing volume level.", stream_id="s_overlap"))
        )
        ducked_rms = float(np.sqrt(np.mean(ducked**2)))
        assert ducked_rms == pytest.approx(0.85 * unducked_rms, rel=0.05)

        # 2. Second overlap chunk at moderate level triggers "steer".
        res_steer = daemon.process_incoming_48k_chunk("s_overlap", soft_bc, agent_speaking=True)
        assert res_steer["overlap_action"] == "steer"
        assert res_steer["barge_in_flushed"] is False

        # 3. Loud barge-in triggers "hard_stop" and flushes TapRing (barge_epoch increments).
        loud_stop = _make_48k_stereo_sine(240.0, 80.0, amp=0.35)
        res_stop = daemon.process_incoming_48k_chunk("s_overlap", loud_stop, agent_speaking=True)
        assert res_stop["overlap_action"] == "hard_stop"
        assert res_stop["barge_in_flushed"] is True
        assert producer.barge_epoch == 1
    finally:
        daemon.close()
        producer.close(unlink=True)


def test_aiohttp_daemon_ipc_endpoints_and_sleep_consolidation(tmp_path: Path) -> None:
    """Test /api/daemon/status, /mode, /ear/ingest, /tts/stream, and /sleep/consolidate via TestClient."""
    tap_name = _unique_tap_name()
    slot_pt = _make_test_slot_chart_pt(tmp_path / "slot_prefix_chart_35b.pt")
    producer = PlatonicTapRing(name=tap_name, capacity=8, create=True)
    producer.publish_frame(
        seq_id=9, token_idx=0, token_id=12, vec_256=np.ones(PLATONIC_RANK_K, dtype=np.float32) * 0.5
    )

    daemon = ArcuateAudioDaemon(
        mode="platonic_lossless",
        mock=True,
        tap_ring_name=tap_name,
        slot_chart_path=slot_pt,
        nullspace_stress_path=None,
        ear_chart_path=None,
    )

    async def _run() -> None:
        app = web.Application()
        register_daemon_routes(app, daemon)

        async with TestClient(TestServer(app)) as client:
            # 1. GET /api/daemon/status
            st_resp = await client.get("/api/daemon/status")
            assert st_resp.status == 200
            st_data = await st_resp.json()
            assert st_data["status"] == "ok"
            assert st_data["mode"] == "platonic_lossless"
            assert st_data["charts"]["slot_chart_loaded"] is True

            # 2. POST /api/daemon/mode (invalid + valid round-trip)
            bad_mode = await client.post("/api/daemon/mode", json={"mode": "unknown_mode"})
            assert bad_mode.status == 400

            sw_base = await client.post("/api/daemon/mode", json={"mode": "chained_baseline"})
            assert sw_base.status == 200
            assert (await sw_base.json())["mode"] == "chained_baseline"

            sw_lossless = await client.post("/api/daemon/mode", json={"mode": "platonic_lossless"})
            assert sw_lossless.status == 200
            assert (await sw_lossless.json())["mode"] == "platonic_lossless"

            # 3. POST /api/ear/ingest (JSON b64 speech + binary octet-stream silence EOT)
            speech_bytes = _make_48k_stereo_sine(230.0, 160.0, amp=0.25)
            ing1 = await client.post(
                "/api/ear/ingest",
                json={
                    "stream_id": "discord_42",
                    "pcm_48k_s16_b64": base64.b64encode(speech_bytes).decode("ascii"),
                    "agent_speaking": False,
                },
            )
            assert ing1.status == 200
            d1 = await ing1.json()
            assert d1["vad"] > 0.7
            assert d1["ear_packet_bytes"] == 512

            sil_bytes = _make_48k_stereo_silence(160.0)
            ing2 = await client.post(
                "/api/ear/ingest?stream_id=discord_42&agent_speaking=0&mock_text=Hello+Hermes",
                data=sil_bytes,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert ing2.status == 200
            d2 = await ing2.json()
            assert d2["eot"] >= 0.65
            assert d2["finalized_text"] == "Hello Hermes"

            # 4. POST /api/tts/stream -> 48k stereo s16 streaming bytes
            tts_resp = await client.post(
                "/api/tts/stream",
                json={
                    "text": "All systems on GPU one are nominal.",
                    "tone": "warm",
                    "rate": "normal",
                    "format": "pcm_48k_stereo_s16",
                    "consume_tap": True,
                },
            )
            assert tts_resp.status == 200
            assert tts_resp.headers["X-Arcuate-Mode"] == "platonic_lossless"
            assert tts_resp.headers["X-Arcuate-Sample-Rate"] == "48000"
            assert tts_resp.headers["X-Arcuate-Channels"] == "2"
            assert int(tts_resp.headers["X-Arcuate-Tap-Frames"]) >= 1
            audio_bytes = await tts_resp.read()
            assert len(audio_bytes) > 0
            assert len(audio_bytes) % 4 == 0

            # 5. POST /api/sleep/consolidate (empty no-op + populated cycle)
            noop_resp = await client.post("/api/sleep/consolidate", json={"terms": []})
            assert noop_resp.status == 200
            assert (await noop_resp.json())["noop"] is True

            sl_resp = await client.post(
                "/api/sleep/consolidate",
                json={
                    "terms": [
                        {"term": "Arcuate", "tag": "pronunciation"},
                        {"term": "Strata", "tag": "pronunciation"},
                    ]
                },
            )
            assert sl_resp.status == 200
            sl_data = await sl_resp.json()
            assert sl_data["noop"] is False
            assert sl_data["cycle_idx"] == 1
            assert sl_data["n_new_episodes"] == 2
            assert 0.1 < sl_data["cycle_edit_reduction"] <= 1.0
            assert sl_data["cumulative_rel_fro"] > 0.0

    try:
        asyncio.run(_run())
    finally:
        daemon.close()
        producer.close(unlink=True)
