"""Sprint 15 regression tests: playback-clock barge-in, hybrid overlap, and heard-word ledger."""

from __future__ import annotations

import asyncio
import json
import time
import uuid

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from arcuate.live_server import (
    PreIgniteController,
    _SessionState,
    _classify_overlap_intent,
    _compute_heard_transcript,
    _is_audio_audible,
    create_app,
)


class _StubTurnEars:
    """Stub TurnEars returning controlled vad/int outputs to test hybrid gating."""

    def __init__(self, vad: float = 0.85, int_prob: float = 0.22) -> None:
        self._last_vad = vad
        self._last_eot = 0.05
        self._last_int = int_prob

    def detect_barge_in(
        self,
        pcm_16k: np.ndarray,
        int_threshold: float = 0.5,
        rest_activity: float = 1.0,
    ) -> tuple[bool, float]:
        del pcm_16k, rest_activity
        return bool(self._last_int >= int_threshold), float(self._last_int)

    def step_16k(self, pcm_16k: np.ndarray, rest_activity: float = 0.0) -> dict[str, float]:
        del pcm_16k, rest_activity
        return {"vad": self._last_vad, "eot": self._last_eot, "int": self._last_int}


def test_audible_window_persists_after_is_speaking_false_and_ledger_truncates() -> None:
    """Barge-in stays armed during client playout tail and truncates ledger to heard words."""
    turn_ears = _StubTurnEars()
    session = _SessionState(
        ws=None,  # type: ignore[arg-type]
        turn_ears=turn_ears,
        pre_ignite=PreIgniteController(turn_ears=turn_ears, strata_client=None),
    )
    now = 1000.0
    session.is_speaking = False
    session.playout_end_monotonic = now + 4.5
    session.turn_playout_start_monotonic = now - 2.0
    session.turn_generated_audio_s = 6.5
    session.client_is_playing = True
    session.client_last_playback_ts = now
    session.client_played_s = 2.0
    session.spoken_word_timeline = [
        (0.0, 2.0, "Alpha bravo charlie delta"),
        (2.0, 6.5, "echo foxtrot golf hotel india juliet"),
    ]

    assert _is_audio_audible(session, now=now) is True
    heard_text, heard_s = _compute_heard_transcript(session, now=now)
    assert abs(heard_s - 2.0) < 1e-6
    assert heard_text == "Alpha bravo charlie delta"

    # Interrupt halfway into clause 2 (3.5s / 6.5s)
    session.client_played_s = 3.5
    heard_mid, _ = _compute_heard_transcript(session, now=now)
    assert heard_mid.startswith("Alpha bravo charlie delta echo")
    assert "juliet" not in heard_mid

    # Once playout ends and client stops, audibility drops cleanly.
    session.client_is_playing = False
    session.playout_end_monotonic = now - 0.1
    assert _is_audio_audible(session, now=now) is False


def test_sustained_voiced_speech_interrupts_even_with_low_single_channel_int_prob() -> None:
    """Sustained 80ms voiced chunks (>= 280ms) must trigger interrupt even when int_prob=0.22."""
    turn_ears = _StubTurnEars(vad=0.88, int_prob=0.22)
    session = _SessionState(
        ws=None,  # type: ignore[arg-type]
        turn_ears=turn_ears,
        pre_ignite=PreIgniteController(turn_ears=turn_ears, strata_client=None),
    )
    t80 = np.arange(1280, dtype=np.float32) / 16000.0  # 80 ms @ 16 kHz
    voiced_chunk = (0.045 * np.sin(2.0 * np.pi * 185.0 * t80)).astype(np.float32)

    # First two 80 ms chunks (160 ms total) -> benign backchannel (ducks without cutting off).
    r1 = _classify_overlap_intent(session, voiced_chunk, hit=False, int_prob=0.22)
    r2 = _classify_overlap_intent(session, voiced_chunk, hit=False, int_prob=0.22)
    assert r1 is not None and r1["intent"] == "backchannel" and r1["interrupt"] is False
    assert r2 is not None and r2["intent"] == "backchannel" and r2["interrupt"] is False

    # Brief 1-frame consonant pause (80 ms quiet) must not wipe out accumulated speech.
    quiet = np.zeros(1280, dtype=np.float32)
    turn_ears._last_vad = 0.10
    _ = _classify_overlap_intent(session, quiet, hit=False, int_prob=0.05)

    # 3rd chunk (240 ms) remains tolerance zone for brief "mm-hmm"/"uh-huh";
    # 4th chunk (320 ms >= 280 ms) crosses sustained-speech threshold and interrupts!
    turn_ears._last_vad = 0.88
    r3 = _classify_overlap_intent(session, voiced_chunk, hit=False, int_prob=0.22)
    r4 = _classify_overlap_intent(session, voiced_chunk, hit=False, int_prob=0.22)
    assert r3 is not None and r3["voiced_ms"] >= 240.0
    assert r4 is not None and r4["voiced_ms"] >= 320.0
    assert r4["intent"] in {"steer", "hard_stop"} and r4["interrupt"] is True


def test_ws_post_synthesis_client_playback_barge_in_and_heard_ledger() -> None:
    """Simulate fast TTS finish while client is still playing; spoken barge-in must flush cleanly."""

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_s15_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_s15_tap_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
            mock_chunk_delay_s=0.002,
            mock_frame_pace_s=0.001,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello

                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Explain how the Platonic bridge reduces jitter across clauses.",
                        "thinking": False,
                    }
                )
                # Wait until server finishes fast synthesis (turn_done).
                for _ in range(180):
                    msg = await asyncio.wait_for(ws.receive(), timeout=4.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "turn_done":
                            break

                # Client is STILL playing queued WebAudio locally after server turn_done!
                await ws.send_json(
                    {"type": "playback_status", "is_playing": True, "played_s": 0.25, "queued_s": 2.5}
                )
                await asyncio.sleep(0.02)

                # Send sustained user interruption frames while playback_status=True.
                t80 = np.arange(1280, dtype=np.float32) / 16000.0
                loud = (0.20 * np.sin(2.0 * np.pi * 210.0 * t80)).astype("<f4")
                saw_flush = False
                for _ in range(4):
                    await ws.send_bytes(loud.tobytes())
                    for _ in range(10):
                        try:
                            m = await asyncio.wait_for(ws.receive(), timeout=0.15)
                        except asyncio.TimeoutError:
                            break
                        if m.type == WSMsgType.TEXT:
                            ev = json.loads(m.data)
                            if ev["type"] == "flush_audio":
                                saw_flush = True
                                assert "heard_s" in ev
                                assert "heard_text" in ev
                    if saw_flush:
                        break
                assert saw_flush is True

    asyncio.run(_run())
