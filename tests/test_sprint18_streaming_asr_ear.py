"""CPU tests for Sprint 18: TargetSpeakerLock, PreIgnite overlap commit, & Live WavLM bridge."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
import uuid

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from arcuate.live_server import PlatonicBridgeController, _allocate_tap_ring, _token_overlap_ratio, create_app
from arcuate.platonic.speaker_lock import TargetSpeakerLock, load_user_profile, save_user_profile


def _make_voice_like_signal(f0_hz: float, *, dur_s: float = 1.5, sr: int = 16000) -> np.ndarray:
    """Create a rich multi-harmonic speech-like waveform with distinct formant balance."""
    t = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    if f0_hz < 170.0:
        # Deep voice dominated by low harmonics
        sig = (
            0.35 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.20 * np.sin(2.0 * np.pi * (2.0 * f0_hz) * t)
            + 0.05 * np.sin(2.0 * np.pi * (5.0 * f0_hz) * t)
        )
    else:
        # Brighter higher-pitched voice with stronger high-order harmonics
        sig = (
            0.12 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.25 * np.sin(2.0 * np.pi * (4.0 * f0_hz) * t)
            + 0.30 * np.sin(2.0 * np.pi * (9.0 * f0_hz) * t)
        )
    return sig.astype(np.float32)


def test_target_speaker_lock_enrollment_verify_and_profile_roundtrip(tmp_path: Path) -> None:
    """Owner speech matches while spectral bystander is rejected; profile persists to disk."""
    owner = _make_voice_like_signal(110.0, dur_s=2.0)
    owner_query = _make_voice_like_signal(114.0, dur_s=1.2)
    bystander = _make_voice_like_signal(320.0, dur_s=1.2)

    lock = TargetSpeakerLock(similarity_threshold=0.72, wavlm_extractor=None)
    st0 = lock.status()
    assert st0["enrolled"] is False and st0["enabled"] is False
    ok_un_enrolled, _ = lock.verify(bystander, sr=16000)
    assert ok_un_enrolled is True

    enroll_st = lock.enroll(owner, sr=16000, enable=True)
    assert enroll_st["enrolled"] is True and enroll_st["enabled"] is True

    ok_owner, sim_owner = lock.verify(owner_query, sr=16000)
    ok_bystander, sim_bystander = lock.verify(bystander, sr=16000)
    assert sim_owner > sim_bystander
    assert ok_owner is True
    assert ok_bystander is False

    prof_path = tmp_path / "user_profile.pt"
    save_user_profile(
        prof_path,
        speaker_lock=lock,
        active_voice_id="pierce_refined_male",
        engine_mode="qwen3_base_clone",
        effort_mode="deep",
    )
    loaded = load_user_profile(prof_path)
    assert loaded is not None
    assert loaded["active_voice_id"] == "pierce_refined_male"
    lock2 = TargetSpeakerLock(similarity_threshold=0.72)
    lock2.load_state_dict(loaded["speaker_lock"])
    ok2, _ = lock2.verify(owner_query, sr=16000)
    assert ok2 is True


def test_speaker_lock_http_and_ws_controls_and_overlap_helper() -> None:
    """Exercise /api/speaker_lock, WS set_speaker_lock, PreIgnite overlap & Platonic summary."""
    assert _token_overlap_ratio("check my live system status", "check my live system status now") >= 0.80
    assert _token_overlap_ratio("open bash", "explain transformer rotary embeddings") < 0.80

    tap = _allocate_tap_ring(tap_ring_name=f"arcuate_s18_ctrl_{uuid.uuid4().hex[:8]}")
    try:
        ctrl = PlatonicBridgeController(tap_ring=tap, use_live_wavlm=False)
        hs = ctrl.health_summary()
        assert hs["wavlm_loaded"] is False
        pkt = ctrl.extract_ear_packet(np.zeros(1600, dtype=np.float32))
        assert pkt["detected_emotion"] == "neutral"
        assert pkt["ear_key_bytes"] == 512
        ctrl.close(unlink=True)
    finally:
        pass

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_s18_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_s18_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.002,
            mock_frame_pace_s=0.001,
        )
        owner = _make_voice_like_signal(115.0, dur_s=1.0)
        async with TestClient(TestServer(app)) as client:
            r_post = await client.post(
                "/api/speaker_lock",
                json={
                    "sample_rate": 16000,
                    "pcm_b64": base64.b64encode(owner.astype("<f4").tobytes()).decode("ascii"),
                    "threshold": 0.70,
                    "enabled": True,
                },
            )
            assert r_post.status == 200
            st = await r_post.json()
            assert st["enrolled"] is True and st["enabled"] is True

            r_get = await client.get("/api/speaker_lock")
            assert r_get.status == 200
            st_get = await r_get.json()
            assert st_get["threshold"] == 0.7

            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                assert hello["speaker_lock"]["enrolled"] is True

                await ws.send_json({"type": "set_speaker_lock", "enabled": False})
                ack = await ws.receive_json()
                assert ack["type"] == "speaker_lock_status"
                assert ack["enabled"] is False

                await ws.send_json({"type": "enroll_speaker_quick", "finish": False})
                cal = await ws.receive_json()
                assert cal["type"] == "calibration_status"
                assert cal["active"] is True

    asyncio.run(_run())
