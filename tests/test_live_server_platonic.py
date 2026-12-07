"""Unit and integration tests for B2-Live v2 Platonic Neuralese server & UI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import uuid

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import torch

from arcuate.backends.beta_expressive import FRAME_SAMPLES
from arcuate.live_server import (
    APP_BACKEND_KEY,
    APP_PLATONIC_CTRL_KEY,
    APP_SHM_BUS_KEY,
    APP_STRATA_CLIENT_KEY,
    create_app,
    parse_args,
)
from arcuate.shm_bus import DialogueState, ShmAvatarBus


def test_platonic_cli_flags_and_health_and_ui() -> None:
    """Verify --platonic-bridge CLI parsing, /health telemetry, UI badges, and clean /dev/shm unlink."""
    default_args = parse_args(["--mock"])
    assert default_args.platonic_bridge is True
    assert default_args.ear_chart.endswith("ear_to_brain_chart.pt")
    assert default_args.slot_chart.endswith("slot_prefix_chart.pt")

    disabled_args = parse_args(["--mock", "--no-platonic-bridge"])
    assert disabled_args.platonic_bridge is False

    tap_name = f"arcuate_tap_test_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    shm_name = f"arcuate_live_test_{os.getpid()}_{uuid.uuid4().hex[:6]}"

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=shm_name,
            tap_ring_name=tap_name,
            platonic_bridge=True,
            ear_chart_path=Path("/nonexistent/ear_to_brain_chart.pt"),
            slot_chart_path=Path("/nonexistent/slot_prefix_chart.pt"),
        )
        async with TestClient(TestServer(app)) as client:
            resp_idx = await client.get("/")
            assert resp_idx.status == 200
            html = await resp_idx.text()
            assert "Platonic Neuralese Telemetry" in html
            assert "pEarTone" in html
            assert "pTapRtt" in html
            assert "pCrcBadge" in html
            assert "pVelPivot" in html

            resp_health = await client.get("/health")
            assert resp_health.status == 200
            payload = await resp_health.json()
            pb = payload["platonic_bridge"]
            assert pb["enabled"] is True
            assert pb["tap_ring_name"] == tap_name
            assert pb["ear_chart_loaded"] is False
            assert pb["slot_chart_loaded"] is False
            assert pb["tap_frames_published"] == 0
            assert pb["last_tap_rtt_us"] is None
            assert Path(f"/dev/shm/{tap_name}").exists()

        # After TestClient context exit, cleanup must unlink /dev/shm tap ring and bus.
        assert not Path(f"/dev/shm/{tap_name}").exists()
        assert not Path(f"/dev/shm/{shm_name}").exists()

    asyncio.run(_run())


def test_platonic_mic_eot_and_audio_turn_emit_ear_packet_and_affect_hint() -> None:
    """Verify 16 kHz mic EOT and audio_turn emit 512-B platonic_ear and pass vocal affect clue."""
    recorded_prompts: list[str] = []

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_ear_live_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_ear_tap_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
            mock_chunk_delay_s=0.008,
            mock_frame_pace_s=0.001,
        )

        # Spy on serialized StrataClient.stream_turn user_text to verify affect hint injection.
        strata_proxy = app[APP_STRATA_CLIENT_KEY]
        orig_stream = strata_proxy._inner.stream_turn

        def _spy_stream_turn(**kwargs):
            recorded_prompts.append(str(kwargs.get("user_text", "")))
            return orig_stream(**kwargs)

        strata_proxy._inner.stream_turn = _spy_stream_turn

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                assert hello["platonic_bridge"] is True

                # 1. Stream 16 kHz voiced PCM followed by silence to trigger EOT.
                t = np.arange(2560, dtype=np.float32) / 16000.0
                speech_pcm = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype("<f4")
                silence_pcm = np.zeros(2560, dtype="<f4")

                await ws.send_bytes(speech_pcm.tobytes())
                ears_1 = await ws.receive_json()
                assert ears_1["type"] == "ears"

                await ws.send_bytes(silence_pcm.tobytes())
                ear_events: list[dict] = []
                tap_events: list[dict] = []
                seen_asr = False
                seen_done = False
                for _ in range(100):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "platonic_ear":
                            ear_events.append(ev)
                        elif ev["type"] == "platonic_tap":
                            tap_events.append(ev)
                        elif ev["type"] == "asr":
                            seen_asr = True
                        elif ev["type"] == "turn_done":
                            seen_done = True
                            break

                assert seen_asr is True
                assert seen_done is True
                assert len(ear_events) == 1
                assert ear_events[0]["ear_key_bytes"] == 512
                assert isinstance(ear_events[0]["detected_emotion"], str)
                assert ear_events[0]["extract_ms"] >= 0.0
                assert len(tap_events) >= 1

                # 2. Send explicit JSON audio_turn with high-energy 16 kHz tone -> vocal affect clue.
                t_at = np.arange(3200, dtype=np.float32) / 16000.0
                voiced = (0.28 * np.sin(2.0 * np.pi * 240.0 * t_at)).astype("<f4")
                pcm_b64 = base64.b64encode(voiced.tobytes()).decode("ascii")
                await ws.send_json(
                    {
                        "type": "audio_turn",
                        "pcm_b64": pcm_b64,
                        "mic_format": "float32",
                        "text": "How is my GPU looking?",
                        "thinking": False,
                    }
                )
                audio_ear: dict | None = None
                for _ in range(100):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "platonic_ear":
                            audio_ear = ev
                        elif ev["type"] == "turn_done":
                            break

                assert audio_ear is not None
                assert audio_ear["ear_key_bytes"] == 512
                assert audio_ear["detected_emotion"] != "neutral"
                assert any("[Vocal affect clue:" in p for p in recorded_prompts)

    asyncio.run(_run())


def test_platonic_tap_ring_512b_shm_bus_and_virtual_prefix_charts(tmp_path: Path) -> None:
    """Verify text_turn emits CRC32-verified platonic_tap, writes ShmAvatarBus keys, and decodes virtual prefix."""
    ear_chart = tmp_path / "ear_to_brain_chart.pt"
    slot_chart = tmp_path / "slot_prefix_chart.pt"
    torch.save({"proj": torch.eye(256, dtype=torch.float32)}, ear_chart)
    torch.save({"W": torch.ones((256, 11 * 2048), dtype=torch.float32) * 0.01}, slot_chart)

    received_prefixes: list[tuple[int, ...]] = []
    cleared_calls: list[int] = []

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_tap_bus_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_tap_ring_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
            ear_chart_path=ear_chart,
            slot_chart_path=slot_chart,
            mock_chunk_delay_s=0.008,
            mock_frame_pace_s=0.001,
        )
        backend = app[APP_BACKEND_KEY]
        orig_set_prefix = backend.set_active_platonic_prefix
        orig_clear_prefix = backend.clear_active_platonic_prefix

        def _spy_set_prefix(p):
            orig_set_prefix(p)
            assert backend._active_platonic_prefix is not None
            received_prefixes.append(tuple(backend._active_platonic_prefix.shape))

        def _spy_clear_prefix():
            orig_clear_prefix()
            cleared_calls.append(1)

        backend.set_active_platonic_prefix = _spy_set_prefix  # type: ignore[method-assign]
        backend.clear_active_platonic_prefix = _spy_clear_prefix  # type: ignore[method-assign]

        async with TestClient(TestServer(app)) as client:
            health = await (await client.get("/health")).json()
            assert health["platonic_bridge"]["ear_chart_loaded"] is True
            assert health["platonic_bridge"]["slot_chart_loaded"] is True

            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Check telemetry across all clauses.",
                        "thinking": True,
                        "predicted_wait_ms": 0.0,
                    }
                )

                tap_events: list[dict] = []
                for _ in range(200):
                    msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                    if msg.type == WSMsgType.BINARY:
                        assert np.frombuffer(msg.data, dtype="<f4").size == FRAME_SAMPLES
                    elif msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "platonic_tap":
                            tap_events.append(ev)
                        elif ev["type"] == "turn_done":
                            break

                # Expect preface + 2 oral clauses = 3 platonic_tap events.
                assert len(tap_events) == 3
                assert all(ev["crc_ok"] is True for ev in tap_events)
                assert all(ev["packet_bytes"] == 512 for ev in tap_events)
                assert all(ev["frame_bytes"] == 576 for ev in tap_events)
                assert all(ev["has_virtual_prefix"] is True for ev in tap_events)
                assert all(ev["tap_rtt_us"] >= 0.0 for ev in tap_events)
                # Velocity delta across subsequent clauses must be positive.
                assert tap_events[1]["velocity_norm"] > 0.0
                assert tap_events[2]["velocity_norm"] > 0.0

                assert received_prefixes == [(1, 11, 2048)] * 3
                assert len(cleared_calls) >= 1

                # Verify ShmAvatarBus received the 512-B Platonic key on output frames.
                shm_bus: ShmAvatarBus = app[APP_SHM_BUS_KEY]
                latest_idx = shm_bus.latest_index()
                assert latest_idx >= 0
                key = shm_bus.read_platonic_key(latest_idx)
                assert key is not None
                assert key.shape == (256,)

                health_after = await (await client.get("/health")).json()
                assert health_after["platonic_bridge"]["tap_frames_published"] == 3
                assert health_after["platonic_bridge"]["last_tap_rtt_us"] is not None

    asyncio.run(_run())


def test_platonic_barge_in_flushes_both_shm_bus_and_tap_ring_under_15ms() -> None:
    """Verify barge_in flushes ShmAvatarBus, PlatonicTapRing, and virtual prefix in < 15 ms."""
    cleared_calls: list[int] = []

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_barge_bus_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_barge_tap_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
            mock_chunk_delay_s=0.04,
            mock_frame_pace_s=0.03,
        )
        backend = app[APP_BACKEND_KEY]
        orig_clear = backend.clear_active_platonic_prefix

        def _spy_clear():
            orig_clear()
            cleared_calls.append(1)

        backend.clear_active_platonic_prefix = _spy_clear  # type: ignore[method-assign]
        tap_ring = app[APP_PLATONIC_CTRL_KEY].tap_ring

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Explain full duplex neuralese interruption.",
                        "thinking": True,
                        "predicted_wait_ms": 800.0,
                    }
                )

                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "platonic_tap":
                            break

                assert tap_ring.read_latest() is not None
                await ws.send_json({"type": "barge_in"})

                flush_ev = None
                for _ in range(60):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "flush_audio":
                            flush_ev = ev
                        elif ev["type"] == "turn_done" and ev["cancelled"] is True:
                            break

                assert flush_ev is not None
                assert flush_ev["flush_ms"] < 15.0
                assert flush_ev["tap_flush_ms"] < 15.0
                assert app[APP_SHM_BUS_KEY].active_state == DialogueState.BARGE_IN_INTERRUPTED
                # Tap ring slots were cleared & epoch bumped so stale frame is no longer active.
                assert tap_ring.read_latest() is None
                assert len(cleared_calls) >= 1

    asyncio.run(_run())


def test_no_platonic_bridge_clean_disablement() -> None:
    """Verify --no-platonic-bridge disables tap ring & platonic WS events cleanly."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_nobridge_{uuid.uuid4().hex[:8]}",
            platonic_bridge=False,
            mock_chunk_delay_s=0.008,
            mock_frame_pace_s=0.001,
        )
        assert app[APP_PLATONIC_CTRL_KEY] is None

        async with TestClient(TestServer(app)) as client:
            health = await (await client.get("/health")).json()
            assert health["platonic_bridge"] == {
                "enabled": False,
                "tap_ring_name": None,
                "ear_chart_loaded": False,
                "slot_chart_loaded": False,
                "tap_frames_published": 0,
                "last_tap_rtt_us": None,
                "last_ear_emotion": None,
            }

            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["platonic_bridge"] is False

                await ws.send_json({"type": "text_turn", "text": "Plain turn.", "thinking": True})
                seen_types: list[str] = []
                for _ in range(120):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        seen_types.append(ev["type"])
                        if ev["type"] == "turn_done":
                            break

                assert "platonic_tap" not in seen_types
                assert "platonic_ear" not in seen_types
                shm_bus: ShmAvatarBus = app[APP_SHM_BUS_KEY]
                assert shm_bus.read_platonic_key(shm_bus.latest_index()) is None

    asyncio.run(_run())
