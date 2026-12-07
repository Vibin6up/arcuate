"""Unit and integration tests for Arcuate Call PWA, WS controls, and daemon IPC routes."""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid

from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from arcuate.backends.beta_expressive import FRAME_SAMPLES, TARGET_SAMPLE_RATE
from arcuate.live_server import create_app


def test_pwa_manifest_and_arcuate_call_ui() -> None:
    """Verify GET /manifest.json and Arcuate Call PWA UI elements."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_pwa_ui_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_pwa_tap_{uuid.uuid4().hex[:8]}",
        )
        async with TestClient(TestServer(app)) as client:
            resp_m = await client.get("/manifest.json")
            assert resp_m.status == 200
            assert "json" in resp_m.content_type
            manifest = await resp_m.json()
            assert manifest["name"] == "Arcuate Call"
            assert manifest["short_name"] == "Arcuate Call"
            assert manifest["display"] == "standalone"
            assert manifest["start_url"] == "/"

            resp_idx = await client.get("/")
            assert resp_idx.status == 200
            html = await resp_idx.text()
            for token in (
                'rel="manifest" href="/manifest.json"',
                "avatarCanvas",
                "Platonic Neuralese Telemetry",
                "platonicTelemetry",
                "pEarTone",
                "pTapRtt",
                "pCrcBadge",
                "pVelPivot",
                "voiceOrb",
                "artifactTray",
                "xrayDrawer",
                "abSwitch",
                "abPlatonicBtn",
                "abChainedBtn",
                "audioProfileHeadsetBtn",
                "audioProfileSpeakerBtn",
                "calibrateBtn",
                "sleepConsolidateBtn",
                "overlapIntentBadge",
                "tapFramesCount",
                "noiseSuppression: false",
                "autoGainControl: false",
            ):
                assert token in html

    asyncio.run(_run())


def test_ws_ab_mode_audio_profile_calibration_and_sleep_consolidate() -> None:
    """Verify WS controls for A/B mode, audio profile, voice calibration, and <750ms sleep."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_ws_ctrl_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_ws_tap_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
            mock_chunk_delay_s=0.005,
            mock_frame_pace_s=0.001,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["ab_mode"] == "platonic_lossless"
                assert hello["audio_profile"] == "headset_raw"

                # 1. Audio profile toggle: headset_raw vs speakerphone_aec
                await ws.send_json({"type": "set_audio_profile", "profile": "headset_raw"})
                ev_raw = await ws.receive_json()
                assert ev_raw["type"] == "audio_profile"
                assert ev_raw["profile"] == "headset_raw"
                assert ev_raw["constraints"]["noiseSuppression"] is False
                assert ev_raw["constraints"]["autoGainControl"] is False

                await ws.send_json({"type": "set_audio_profile", "profile": "speakerphone_aec"})
                ev_aec = await ws.receive_json()
                assert ev_aec["type"] == "audio_profile"
                assert ev_aec["profile"] == "speakerphone_aec"
                assert ev_aec["constraints"]["noiseSuppression"] is True
                assert ev_aec["constraints"]["autoGainControl"] is True

                # 2. Voice calibration start -> feed 16 kHz audio -> finish
                await ws.send_json({"type": "calibrate_voice_start"})
                cal_start = await ws.receive_json()
                assert cal_start["type"] == "calibration_status"
                assert cal_start["active"] is True
                assert cal_start["status"] == "calibrating"

                t = np.arange(3200, dtype=np.float32) / 16000.0
                voiced = (0.20 * np.sin(2.0 * np.pi * 165.0 * t)).astype("<f4")
                await ws.send_bytes(voiced.tobytes())
                ears_ev = await ws.receive_json()
                assert ears_ev["type"] == "ears"

                await ws.send_json({"type": "calibrate_voice_finish"})
                cal_done = await ws.receive_json()
                assert cal_done["type"] == "calibration_status"
                assert cal_done["active"] is False
                assert cal_done["calibrated"] is True
                assert cal_done["status"] == "calibrated"
                assert cal_done["collected_s"] >= 0.19
                assert cal_done["mean_f0_hz"] is not None

                # 3. Sleep consolidation (< 750 ms)
                t0 = time.perf_counter()
                await ws.send_json(
                    {
                        "type": "sleep_consolidate",
                        "terms": ["Project Arcuate", "Woodbury Sleep", "Platonic Key"],
                    }
                )
                sleep_ev = await ws.receive_json()
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                assert sleep_ev["type"] == "sleep_consolidated"
                assert sleep_ev["cycle_idx"] == 1
                assert sleep_ev["n_episodes"] == 3
                assert sleep_ev["elapsed_ms"] < 750.0
                assert rtt_ms < 750.0

                # 4. Live A/B mode switch suppresses platonic_tap in chained_baseline
                await ws.send_json({"type": "set_ab_mode", "mode": "chained_baseline"})
                ab_ev = await ws.receive_json()
                assert ab_ev == {
                    "type": "ab_mode",
                    "mode": "chained_baseline",
                    "platonic_active": False,
                }

                await ws.send_json({"type": "text_turn", "text": "Simple baseline check.", "thinking": True})
                baseline_types: list[str] = []
                for _ in range(120):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        baseline_types.append(ev["type"])
                        if ev["type"] == "turn_done":
                            assert ev["metrics"]["ab_mode"] == "chained_baseline"
                            break
                assert "platonic_tap" not in baseline_types

                # Switch back to platonic_lossless
                await ws.send_json({"type": "set_ab_mode", "mode": "platonic_lossless"})
                ab_back = await ws.receive_json()
                assert ab_back["mode"] == "platonic_lossless"
                assert ab_back["platonic_active"] is True

    asyncio.run(_run())


def test_ws_bimodal_artifacts_and_overlap_intent() -> None:
    """Verify StreamingBimodalSplitter artifact emission and backchannel vs hard_stop overlap."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_art_ov_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_art_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.03,
            mock_frame_pace_s=0.025,
        )
        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello

                # 1. Trigger artifact-rich turn -> verify code, cli, url, table, path items emitted
                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Please show code and artifact table for call test.",
                        "thinking": False,
                    }
                )
                collected_items: list[dict] = []
                for _ in range(150):
                    msg = await asyncio.wait_for(ws.receive(), timeout=4.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "artifacts":
                            collected_items.extend(ev["items"])
                        elif ev["type"] == "turn_done":
                            break

                kinds = {it["kind"] for it in collected_items}
                assert {"code", "command", "url", "table", "path"}.issubset(kinds)

                # 2. Start a speaking turn and send soft backchannel PCM -> ducks without interrupting
                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Explain how full duplex barge in works across clauses.",
                        "thinking": True,
                        "predicted_wait_ms": 800.0,
                    }
                )
                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.BINARY:
                        break

                t_bc = np.arange(2560, dtype=np.float32) / 16000.0
                soft_pcm = (0.03 * np.sin(2.0 * np.pi * 170.0 * t_bc)).astype("<f4")
                await ws.send_bytes(soft_pcm.tobytes())

                seen_backchannel = False
                saw_turn_done = False
                for _ in range(150):
                    msg = await asyncio.wait_for(ws.receive(), timeout=4.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "overlap_intent" and ev["intent"] == "backchannel":
                            seen_backchannel = True
                            assert ev["interrupt"] is False
                            assert 0.0 < float(ev["duck_gain"]) < 1.0
                        elif ev["type"] == "flush_audio":
                            raise AssertionError("Backchannel must not trigger flush_audio")
                        elif ev["type"] == "turn_done":
                            assert ev["cancelled"] is False
                            saw_turn_done = True
                            break

                assert seen_backchannel is True
                assert saw_turn_done is True

                # 3. Start another turn and send loud overlap PCM -> hard_stop interrupts & flushes
                await ws.send_json(
                    {
                        "type": "text_turn",
                        "text": "Walk through the Woodbury memory update step by step.",
                        "thinking": True,
                        "predicted_wait_ms": 800.0,
                    }
                )
                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.BINARY:
                        break

                loud_pcm = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_bc)).astype("<f4")
                await ws.send_bytes(loud_pcm.tobytes())

                seen_hard_stop = False
                seen_flush = False
                seen_cancelled = False
                for _ in range(80):
                    msg = await asyncio.wait_for(ws.receive(), timeout=4.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "overlap_intent" and ev["intent"] in {"hard_stop", "steer"}:
                            seen_hard_stop = True
                            assert ev["interrupt"] is True
                        elif ev["type"] == "flush_audio":
                            seen_flush = True
                        elif ev["type"] == "turn_done" and ev["cancelled"] is True:
                            seen_cancelled = True
                            break

                assert seen_hard_stop is True
                assert seen_flush is True
                assert seen_cancelled is True

    asyncio.run(_run())


def test_http_daemon_ipc_routes() -> None:
    """Verify /api/daemon/status, /api/daemon/mode, /api/ear/ingest, /api/tts/stream, /api/sleep/consolidate."""
    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_ipc_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_ipc_tap_{uuid.uuid4().hex[:8]}",
            platonic_bridge=True,
        )
        async with TestClient(TestServer(app)) as client:
            # 1. GET /api/daemon/status
            r_status = await client.get("/api/daemon/status")
            assert r_status.status == 200
            st = await r_status.json()
            assert st["status"] == "ok"
            assert st["ab_mode"] == "platonic_lossless"
            assert st["audio_profile"] == "headset_raw"

            # 2. POST /api/daemon/mode
            r_mode = await client.post(
                "/api/daemon/mode",
                json={"mode": "chained_baseline", "audio_profile": "speakerphone_aec"},
            )
            assert r_mode.status == 200
            md = await r_mode.json()
            assert md["ab_mode"] == "chained_baseline"
            assert md["audio_profile"] == "speakerphone_aec"
            assert md["constraints"]["noiseSuppression"] is True

            r_bad = await client.post("/api/daemon/mode", json={"mode": "invalid_mode"})
            assert r_bad.status == 400

            # Restore platonic_lossless before testing ear_ingest
            await client.post("/api/daemon/mode", json={"mode": "platonic_lossless"})

            # 3. POST /api/ear/ingest
            t = np.arange(3200, dtype=np.float32) / 16000.0
            pcm = (0.25 * np.sin(2.0 * np.pi * 240.0 * t)).astype("<f4")
            r_ear = await client.post(
                "/api/ear/ingest",
                json={"pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii")},
            )
            assert r_ear.status == 200
            ear_data = await r_ear.json()
            assert ear_data["vad"] >= 0.7
            assert ear_data["ear_packet"]["ear_key_bytes"] == 512
            assert ear_data["is_final"] is False

            # 3b. Streaming chunked POST /api/ear/ingest accumulates per (guild_id, user_id)
            for idx in range(2):
                r_chunk = await client.post(
                    "/api/ear/ingest",
                    json={
                        "guild_id": 123,
                        "user_id": 456,
                        "is_final": False,
                        "pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii"),
                    },
                )
                assert r_chunk.status == 200
                chunk_data = await r_chunk.json()
                assert chunk_data["is_final"] is False
                assert chunk_data["n_samples"] == 3200
            r_final = await client.post(
                "/api/ear/ingest",
                json={
                    "guild_id": 123,
                    "user_id": 456,
                    "is_final": True,
                    "pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii"),
                },
            )
            assert r_final.status == 200
            final_data = await r_final.json()
            assert final_data["is_final"] is True
            assert final_data["n_samples"] == 9600

            # 4. POST /api/tts/stream (raw stream + json format)
            r_tts_raw = await client.post("/api/tts/stream", json={"text": "IPC audio test."})
            assert r_tts_raw.status == 200
            assert r_tts_raw.headers["X-Sample-Rate"] == str(TARGET_SAMPLE_RATE)
            raw_bytes = await r_tts_raw.read()
            arr = np.frombuffer(raw_bytes, dtype="<f4")
            assert arr.size >= FRAME_SAMPLES
            assert np.all(np.isfinite(arr))

            r_tts_json = await client.post(
                "/api/tts/stream",
                json={
                    "text": "Check docs at https://arcuate.local/docs and file /workspace/project-arcuate/arcuate/live_server.py",
                    "format": "json",
                },
            )
            assert r_tts_json.status == 200
            tts_j = await r_tts_json.json()
            assert tts_j["sample_rate"] == TARGET_SAMPLE_RATE
            assert tts_j["n_samples"] > 0
            assert len(tts_j["artifacts"]) >= 1

            # 5. POST /api/sleep/consolidate
            r_sleep = await client.post(
                "/api/sleep/consolidate",
                json={"terms": ["Hermes", "Arcuate Call"]},
            )
            assert r_sleep.status == 200
            sl = await r_sleep.json()
            assert sl["status"] == "ok"
            assert sl["cycle_idx"] == 1
            assert sl["n_episodes"] == 2
            assert sl["elapsed_ms"] < 750.0

    asyncio.run(_run())


def test_ws_bash_script_stripped_from_oral_and_tts_while_emitted_as_artifact() -> None:
    """Bash scripts in Strata <oral> must go silently to Artifact Tray, NEVER <oral> UI or TTS."""
    from arcuate.live_server import APP_BACKEND_KEY, APP_STRATA_CLIENT_KEY
    from arcuate.strata_client import OralClauseEvent, StatsEvent

    tts_inputs: list[str] = []

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_bash_strip_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_bash_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.005,
            mock_frame_pace_s=0.001,
        )
        backend = app[APP_BACKEND_KEY]
        orig_stream_audio = backend.stream_clause_audio

        def _spy_stream_clause_audio(text: str, tone: str = "warm", rate: str = "normal", on_pcm_chunk=None, cancel_check=None, platonic_prefix_embeds=None):
            tts_inputs.append(text)
            return orig_stream_audio(
                text=text,
                tone=tone,
                rate=rate,
                on_pcm_chunk=on_pcm_chunk,
                cancel_check=cancel_check,
                platonic_prefix_embeds=platonic_prefix_embeds,
            )

        backend.stream_clause_audio = _spy_stream_clause_audio  # type: ignore[method-assign]

        def _fake_stream_turn(**kwargs):
            del kwargs
            yield OralClauseEvent(
                text='Sure, save it as find_files.sh.',
                tone="warm",
                rate="normal",
                clause_idx=0,
                elapsed_ms=5.0,
            )
            yield OralClauseEvent(
                text='```bash\n#!/bin/bash\nread -p "Dir: " search_dir\nfind "$search_dir" -type f -iname "*cat*"\n```\n',
                tone="warm",
                rate="normal",
                clause_idx=1,
                elapsed_ms=10.0,
            )
            yield OralClauseEvent(
                text="This prompts for a directory and finds files matching cat.",
                tone="warm",
                rate="normal",
                clause_idx=2,
                elapsed_ms=15.0,
            )
            yield StatsEvent(ttft_ms=5.0, first_oral_clause_ms=5.0, total_ms=20.0, completion_tokens=30, tok_per_s=150.0)

        app[APP_STRATA_CLIENT_KEY]._inner.stream_turn = _fake_stream_turn  # type: ignore[attr-defined]

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json({"type": "text_turn", "text": "Write a bash script to find cat files.", "thinking": False})

                oral_events: list[str] = []
                artifact_items: list[dict] = []
                saw_turn_start = False
                for _ in range(150):
                    msg = await asyncio.wait_for(ws.receive(), timeout=4.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "turn_start":
                            saw_turn_start = True
                        elif ev["type"] == "brain_event" and ev.get("tag") == "oral":
                            oral_events.append(str(ev["text"]))
                        elif ev["type"] == "artifacts":
                            artifact_items.extend(ev["items"])
                        elif ev["type"] == "turn_done":
                            break

                assert saw_turn_start is True
                joined_oral = " ".join(oral_events)
                joined_tts = " ".join(tts_inputs)
                assert "```" not in joined_oral and "#!/bin/bash" not in joined_oral and "search_dir" not in joined_oral
                assert "```" not in joined_tts and "#!/bin/bash" not in joined_tts and "search_dir" not in joined_tts
                assert "prompts for a directory" in joined_oral
                assert any(it["kind"] == "command" and "#!/bin/bash" in it["content"] for it in artifact_items)

    asyncio.run(_run())


def test_ws_mic_preroll_and_low_eot_vad_hangover_commit_after_long_silence() -> None:
    """Over 16s of silence must not drop speech, and low-EOT (<0.82) pauses still auto-commit."""
    from arcuate.live_server import APP_TURN_EARS_FACTORY_KEY

    class _RealisticLowEotTurnEars:
        """Simulates Turn1MiniV2 behavior: strong VAD on speech, low single-channel EOT (~0.25-0.45)."""

        def __init__(self) -> None:
            self._last_vad = 0.0
            self._last_eot = 0.0
            self._last_int = 0.0

        def reset(self) -> None:
            self._last_vad = 0.0
            self._last_eot = 0.0
            self._last_int = 0.0

        def step_16k(self, pcm_16k_f32: np.ndarray, rest_activity=None):
            del rest_activity
            rms = float(np.sqrt(np.mean(np.square(pcm_16k_f32)))) if pcm_16k_f32.size else 0.0
            if rms >= 0.02:
                self._last_vad = 0.94
                self._last_eot = 0.12
                self._last_int = 0.30
            else:
                self._last_vad = 0.01
                self._last_eot = 0.38  # Critically BELOW 0.82 commit_threshold!
                self._last_int = 0.10
            return {"vad": self._last_vad, "eot": self._last_eot, "int": self._last_int, "step_ms": 0.1}

        def detect_barge_in(self, pcm_16k_f32: np.ndarray, int_threshold: float = 0.5, rest_activity=None):
            del rest_activity
            res = self.step_16k(pcm_16k_f32)
            return (res["int"] >= int_threshold, res["int"])

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_hangover_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_hang_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.005,
            mock_frame_pace_s=0.001,
        )
        app[APP_TURN_EARS_FACTORY_KEY] = _RealisticLowEotTurnEars

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json({"type": "config", "mock_asr_text": "Hello Hermes from mic"})
                await ws.receive_json()  # config_ack

                # 1. Stream 18 seconds of room silence (115 x 2560 samples = 18.4 s @ 16 kHz)
                silence = np.zeros(2560, dtype="<f4")
                for _ in range(115):
                    await ws.send_bytes(silence.tobytes())
                    ev = await ws.receive_json()
                    assert ev["type"] == "ears"
                    assert ev["pre_ignite_action"] != "committed"

                # 2. Stream 640 ms of speech (4 x 2560 = 10240 samples)
                t = np.arange(2560, dtype=np.float32) / 16000.0
                speech = (0.20 * np.sin(2.0 * np.pi * 210.0 * t)).astype("<f4")
                for _ in range(4):
                    await ws.send_bytes(speech.tobytes())
                    ev = await ws.receive_json()
                    assert ev["type"] == "ears"
                    assert ev["vad"] >= 0.9

                # 3. Stream 800 ms of post-speech silence with EOT=0.38 (< 0.82) -> must commit via hangover!
                seen_asr = None
                seen_done = False
                for _ in range(6):
                    await ws.send_bytes(silence.tobytes())
                for _ in range(120):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "asr":
                            seen_asr = ev["text"]
                        elif ev["type"] == "turn_done":
                            seen_done = True
                            break

                assert seen_asr == "Hello Hermes from mic"
                assert seen_done is True

    asyncio.run(_run())


def test_ear_affect_neutral_prior_blocks_low_margin_sad() -> None:
    """Low score margin in EarToBrainChart must default to neutral and never emit false sad."""
    from arcuate.live_server import PlatonicBridgeController, FallbackPlatonicTapRing
    import torch

    class _LowMarginChart:
        ear_dim = 16

        def encode_packet_bf16(self, _x):
            return torch.zeros(256, dtype=torch.bfloat16)

        def decode_emotion_from_packet(self, _pkt):
            return "sad", {"sad": 0.28, "neutral": 0.24, "warm": 0.22}

    ring = FallbackPlatonicTapRing(name=f"arcuate_neut_{uuid.uuid4().hex[:8]}", capacity=4, create=True)
    try:
        ctrl = PlatonicBridgeController(tap_ring=ring, ear_chart_path=None, slot_chart_path=None)
        ctrl._ear_chart = _LowMarginChart()
        import sys
        from types import SimpleNamespace
        fake_eb = SimpleNamespace(
            _fast_numpy_prosody_and_spectrum=lambda w, sr: (np.zeros(4, np.float32), np.zeros(8, np.float32)),
            _normalize_prosody_vector=lambda p: p,
        )
        import arcuate.live_server as ls
        orig_eb = ls._external_ear_bridge
        ls._external_ear_bridge = fake_eb
        try:
            pcm = (0.04 * np.sin(2.0 * np.pi * 145.0 * np.arange(3200, dtype=np.float32) / 16000.0)).astype(np.float32)
            res = ctrl.extract_ear_packet(pcm)
            assert res["detected_emotion"] == "neutral"
            assert res["confidence"] < 0.20
            assert res["affect_hint"] is None
        finally:
            ls._external_ear_bridge = orig_eb
    finally:
        ring.close(unlink=True)


def test_ws_steady_turn_locked_emotion_and_multi_turn_history(tmp_path) -> None:
    """Verify multi-turn WS history forwarding and turn-locked virtual prefix stability."""
    import torch
    from arcuate.live_server import APP_BACKEND_KEY, APP_MOCK_KEY, APP_STRATA_CLIENT_KEY
    from arcuate.strata_client import OralClauseEvent, StatsEvent

    slot_chart = tmp_path / "slot_prefix_chart.pt"
    torch.save({"W": torch.randn((256, 11 * 2048), dtype=torch.float32) * 0.02}, slot_chart)

    recorded_histories: list[object] = []
    captured_prefixes: list[torch.Tensor] = []

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_steady_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_steady_tap_{uuid.uuid4().hex[:8]}",
            slot_chart_path=slot_chart,
            mock_chunk_delay_s=0.005,
            mock_frame_pace_s=0.001,
        )
        # Exercise non-mock history capture path on mock backend/app by wrapping stream_turn
        backend = app[APP_BACKEND_KEY]
        orig_set_prefix = backend.set_active_platonic_prefix

        def _spy_set_prefix(p):
            orig_set_prefix(p)
            captured_prefixes.append(p.detach().cpu().clone())

        backend.set_active_platonic_prefix = _spy_set_prefix  # type: ignore[method-assign]

        def _fake_stream_turn(user_text: str, thinking: bool = False, max_tokens: int = 256, cancel_event=None, system_prompt=None, history=None):
            del thinking, max_tokens, cancel_event, system_prompt
            recorded_histories.append(history)
            yield OralClauseEvent(text="Clause zero steady warm tone.", tone="warm", rate="normal", clause_idx=0, elapsed_ms=4.0)
            yield OralClauseEvent(text="Clause one stays locked warm too.", tone="warm", rate="normal", clause_idx=1, elapsed_ms=8.0)
            yield OralClauseEvent(text="Clause two genuinely shifts surprised!", tone="surprised", rate="fast", clause_idx=2, elapsed_ms=12.0)
            yield StatsEvent(ttft_ms=4.0, first_oral_clause_ms=4.0, total_ms=16.0, completion_tokens=20, tok_per_s=120.0)

        app[APP_STRATA_CLIENT_KEY]._inner.stream_turn = _fake_stream_turn  # type: ignore[attr-defined]
        app[APP_MOCK_KEY] = False

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json({"type": "text_turn", "text": "Remember Silver Falcon."})
                taps: list[dict] = []
                for _ in range(120):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev["type"] == "platonic_tap":
                            taps.append(ev)
                        elif ev["type"] == "turn_done":
                            break

                assert len(taps) == 3
                assert taps[0]["emotion_locked"] is True
                assert taps[1]["emotion_locked"] is True
                assert taps[2]["emotion_locked"] is False
                # Clause 0 and Clause 1 used the exact same locked prefix tensor!
                assert torch.equal(captured_prefixes[0], captured_prefixes[1])
                assert not torch.equal(captured_prefixes[1], captured_prefixes[2])

                # Turn 2 must receive Turn 1 inside history
                await ws.send_json({"type": "text_turn", "text": "What codename?"})
                for _ in range(120):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "turn_done":
                        break

                assert isinstance(recorded_histories[1], list) and len(recorded_histories[1]) >= 2
                assert any("Silver Falcon" in m["content"] for m in recorded_histories[1])

    asyncio.run(_run())


def test_ws_true_packet_streaming_emits_audio_incrementally() -> None:
    """First PCM frame must reach WS from on_pcm_chunk before stream_clause_audio returns."""
    from arcuate.live_server import APP_BACKEND_KEY, APP_STRATA_CLIENT_KEY
    from arcuate.strata_client import OralClauseEvent, StatsEvent

    second_chunk_gate = asyncio.Event() if False else None

    async def _run() -> None:
        import threading

        allow_second = threading.Event()
        first_chunk_emitted = threading.Event()

        app = create_app(
            mock=True,
            shm_name=f"arcuate_pktstream_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_pkt_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.005,
            mock_frame_pace_s=0.001,
        )
        backend = app[APP_BACKEND_KEY]

        def _streaming_stub(text: str, tone: str = "warm", rate: str = "normal", on_pcm_chunk=None, cancel_check=None, platonic_prefix_embeds=None):
            del text, tone, rate, cancel_check, platonic_prefix_embeds
            c1 = np.full(FRAME_SAMPLES, 0.15, dtype=np.float32)
            on_pcm_chunk(c1)
            first_chunk_emitted.set()
            assert allow_second.wait(timeout=3.0), "WS client did not receive packet 1 while synthesis was running!"
            c2 = np.full(FRAME_SAMPLES, 0.05, dtype=np.float32)
            on_pcm_chunk(c2)
            return {"ttfa_ms": 1.0, "elapsed_ms": 5.0, "total_frames": 2, "emitted_frames": 2, "cancelled": False}

        backend.stream_clause_audio = _streaming_stub  # type: ignore[method-assign]

        def _one_clause(**kwargs):
            del kwargs
            yield OralClauseEvent(text="Streaming packet one immediately.", tone="warm", rate="normal", clause_idx=0, elapsed_ms=2.0)
            yield StatsEvent(ttft_ms=2.0, first_oral_clause_ms=2.0, total_ms=5.0, completion_tokens=5, tok_per_s=100.0)

        app[APP_STRATA_CLIENT_KEY]._inner.stream_turn = _one_clause  # type: ignore[attr-defined]

        async with TestClient(TestServer(app)) as client:
            async with client.ws_connect("/ws") as ws:
                await ws.receive_json()  # hello
                await ws.send_json({"type": "text_turn", "text": "Stream packet test.", "thinking": False})

                got_first_binary = False
                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.BINARY:
                        got_first_binary = True
                        # Unblock second chunk ONLY AFTER we already got the first binary packet!
                        allow_second.set()
                        break

                assert got_first_binary is True
                for _ in range(40):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "turn_done":
                        break

    asyncio.run(_run())
