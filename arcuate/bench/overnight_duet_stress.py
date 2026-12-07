"""Full-duplex E2E Duet Stress Suite for Project Arcuate + Strata DFlash-2 (Phase C/D)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import time
from typing import Any
import uuid
import wave

import aiohttp
from aiohttp import WSMsgType, web
import numpy as np

from scipy.signal import resample_poly

from arcuate.backends.audio_dsp import measure_packet_discontinuity


def _write_wav_24k(path: Path, pcm: np.ndarray, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(pcm, dtype=np.float32).reshape(-1), -0.999, 0.999)
    s16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(s16.tobytes())


def _synth_voice_16k(f0_hz: float, dur_s: float) -> np.ndarray:
    t = np.arange(int(dur_s * 16000), dtype=np.float32) / 16000.0
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.5 * t)
    if f0_hz < 170.0:
        sig = (
            0.30 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.18 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
            + 0.06 * np.sin(2.0 * np.pi * 4.0 * f0_hz * t)
        )
    else:
        sig = (
            0.12 * np.sin(2.0 * np.pi * f0_hz * t)
            + 0.22 * np.sin(2.0 * np.pi * 4.0 * f0_hz * t)
            + 0.24 * np.sin(2.0 * np.pi * 8.0 * f0_hz * t)
        )
    return np.ascontiguousarray(sig * env, dtype=np.float32)


def _get_real_or_synth_speech_16k(actor_id: str, f0_fallback: float, dur_s: float = 1.6) -> np.ndarray:
    cand_name = "aria_warm_female.wav" if actor_id == "02" else "hermes_warm_male.wav"
    wav_path = Path.home() / ".arcuate" / "voices" / cand_name
    if wav_path.is_file():
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = int(wf.getframerate())
                frames = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            if sr != 16000 and pcm.size > 0:
                pcm = resample_poly(pcm, 2, 3).astype(np.float32) if sr == 24000 else pcm
            if pcm.size >= 12000:
                return np.ascontiguousarray(pcm[: int(dur_s * 16000)], dtype=np.float32)
        except Exception:
            pass
    return _synth_voice_16k(f0_fallback, dur_s)


async def _collect_turn(ws: aiohttp.ClientWebSocketResponse, *, timeout_s: float = 45.0) -> dict[str, Any]:
    pcm_chunks: list[np.ndarray] = []
    oral_parts: list[str] = []
    think_parts: list[str] = []
    artifacts: list[dict[str, Any]] = []
    tool_events: list[dict[str, Any]] = []
    routing: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    ear_events: list[dict[str, Any]] = []
    tap_events: list[dict[str, Any]] = []

    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        msg = await asyncio.wait_for(ws.receive(), timeout=max(1.0, deadline - time.perf_counter()))
        if msg.type == WSMsgType.BINARY:
            arr = np.frombuffer(msg.data, dtype="<f4").copy()
            pcm_chunks.append(arr)
        elif msg.type == WSMsgType.TEXT:
            ev = json.loads(msg.data)
            etype = ev.get("type")
            if etype == "routing_decision":
                routing = ev
            elif etype == "brain_event":
                tag = ev.get("tag")
                if tag == "oral" and ev.get("text"):
                    oral_parts.append(str(ev["text"]))
                elif tag == "think" and ev.get("text"):
                    think_parts.append(str(ev["text"]))
                elif tag == "stats":
                    stats = ev
            elif etype == "tool_status":
                tool_events.append(ev)
            elif etype == "artifacts":
                artifacts.extend(ev.get("items") or [])
            elif etype == "platonic_ear":
                ear_events.append(ev)
            elif etype == "platonic_tap":
                tap_events.append(ev)
            elif etype == "turn_done":
                metrics = ev.get("metrics") or {}
                break
            elif etype == "error":
                raise RuntimeError(f"WS error during turn: {ev.get('message')}")

    pcm = np.concatenate(pcm_chunks, axis=0) if pcm_chunks else np.zeros(0, dtype=np.float32)
    disc = measure_packet_discontinuity(pcm, 1920 * 4) if pcm.size > 1920 * 5 else {"jump_ratio": 0.0}
    return {
        "oral_text": " ".join(oral_parts).strip(),
        "think_text": " ".join(think_parts).strip(),
        "routing": routing,
        "stats": stats,
        "metrics": metrics,
        "tool_events": tool_events,
        "artifacts": artifacts,
        "ear_events": ear_events,
        "tap_events": tap_events,
        "n_samples": int(pcm.size),
        "audio_s": round(float(pcm.size) / 24000.0, 3),
        "jump_ratio": float(disc.get("jump_ratio", 0.0)),
        "pcm": pcm,
    }


async def run_duet_stress(
    ws_url: str,
    *,
    out_path: Path,
    wav_dir: Path,
    mock_mode: bool = False,
) -> dict[str, Any]:
    http_base = ws_url.replace("ws://", "http://", 1).replace("wss://", "https://", 1)
    if http_base.endswith("/ws"):
        http_base = http_base[:-3]

    report: dict[str, Any] = {
        "ws_url": ws_url,
        "mock_mode": mock_mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checks": {},
    }

    async with aiohttp.ClientSession() as client:
        async with client.get(f"{http_base}/health") as r_h:
            health = await r_h.json()
        async with client.get(f"{http_base}/api/daemon/status") as r_d:
            daemon_st = await r_d.json()
        async with client.get(f"{http_base}/api/voices") as r_v:
            voices_res = await r_v.json()

        report["health"] = {
            "status": health.get("status"),
            "platonic_bridge": health.get("platonic_bridge"),
            "gpu": health.get("gpu"),
        }
        report["daemon_status"] = {
            "engine_mode": daemon_st.get("engine_mode"),
            "active_voice_id": daemon_st.get("active_voice_id"),
            "wavlm_loaded": daemon_st.get("wavlm_loaded"),
            "n_voices": len(voices_res.get("voices") or []),
        }

        async with client.ws_connect(ws_url, max_msg_size=16 * 1024 * 1024) as ws:
            hello = await ws.receive_json()
            report["hello"] = {
                "sample_rate": hello.get("sample_rate"),
                "engine_mode": hello.get("engine_mode"),
                "active_voice_id": hello.get("active_voice_id"),
                "wavlm_loaded": hello.get("wavlm_loaded"),
                "effort_mode": hello.get("effort_mode"),
            }

            # 1. Fast greeting turn
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Hey Hermes! Good morning, how are both GPUs looking today?",
                }
            )
            fast_res = await _collect_turn(ws, timeout_s=45.0)
            if fast_res["pcm"].size > 0 and not mock_mode:
                _write_wav_24k(wav_dir / "01_fast_greeting.wav", fast_res["pcm"])
            fast_res.pop("pcm", None)
            report["checks"]["fast_turn"] = {
                "passed": (
                    fast_res["n_samples"] > 0
                    and bool(fast_res["oral_text"])
                    and fast_res["routing"].get("effort") == "fast"
                ),
                "effort": fast_res["routing"].get("effort"),
                "metrics": fast_res["metrics"],
                "stats": fast_res["stats"],
                "audio_s": fast_res["audio_s"],
                "jump_ratio": fast_res["jump_ratio"],
                "oral_preview": fast_res["oral_text"][:160],
            }

            # 2. Deep reasoning turn
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Why does Slot-Isolated Virtual Prefix preserve speaker identity compared to concatenated prompt instructions?",
                }
            )
            deep_res = await _collect_turn(ws, timeout_s=60.0)
            if deep_res["pcm"].size > 0 and not mock_mode:
                _write_wav_24k(wav_dir / "02_deep_reasoning.wav", deep_res["pcm"])
            deep_res.pop("pcm", None)
            deep_fc = deep_res["metrics"].get("floor_claim_ms")
            report["checks"]["deep_turn"] = {
                "passed": (
                    deep_res["n_samples"] > 0
                    and deep_res["routing"].get("effort") == "deep"
                    and (mock_mode or (deep_fc is not None and float(deep_fc) < 250.0))
                ),
                "effort": deep_res["routing"].get("effort"),
                "enable_thinking": deep_res["routing"].get("enable_thinking"),
                "metrics": deep_res["metrics"],
                "stats": deep_res["stats"],
                "audio_s": deep_res["audio_s"],
                "think_chars": len(deep_res["think_text"]),
                "oral_preview": deep_res["oral_text"][:160],
            }

            # 3. Agentic tool turn
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Check git status in the repository and tell me what files are listed in arcuate.",
                }
            )
            tool_res = await _collect_turn(ws, timeout_s=60.0)
            if tool_res["pcm"].size > 0 and not mock_mode:
                _write_wav_24k(wav_dir / "03_agentic_tools.wav", tool_res["pcm"])
            tool_res.pop("pcm", None)
            report["checks"]["agentic_turn"] = {
                "passed": (
                    tool_res["n_samples"] > 0
                    and tool_res["routing"].get("effort") == "agentic"
                    and (mock_mode or (len(tool_res["tool_events"]) >= 1 and len(tool_res["artifacts"]) >= 1))
                ),
                "effort": tool_res["routing"].get("effort"),
                "n_tool_events": len(tool_res["tool_events"]),
                "n_artifacts": len(tool_res["artifacts"]),
                "metrics": tool_res["metrics"],
                "oral_preview": tool_res["oral_text"][:160],
            }

            # 4. Post-synthesis client playback spoken barge-in
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Count from one to twenty slowly while explaining each step of the pipeline.",
                }
            )
            _ = await _collect_turn(ws, timeout_s=45.0)
            await ws.send_json(
                {
                    "type": "playback_status",
                    "is_playing": True,
                    "played_s": 0.45,
                    "queued_s": 2.4,
                }
            )
            await asyncio.sleep(0.03)
            barge_pcm = _get_real_or_synth_speech_16k("01", 130.0, dur_s=0.48)
            flush_ev = None
            t_b0 = time.perf_counter()
            for off in range(0, barge_pcm.size, 1280):
                await ws.send_bytes(barge_pcm[off : off + 1280].astype("<f4").tobytes())
                await asyncio.sleep(0.02)
            for _ in range(40):
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.6)
                except asyncio.TimeoutError:
                    break
                if msg.type == WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    if ev.get("type") == "flush_audio":
                        flush_ev = ev
                        break
            barge_wall_ms = (time.perf_counter() - t_b0) * 1000.0
            await ws.send_json({"type": "reset"})
            for _ in range(15):
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.4)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "state":
                        break
                except asyncio.TimeoutError:
                    break

            report["checks"]["spoken_barge_in"] = {
                "passed": flush_ev is not None,
                "flush_event": flush_ev,
                "client_wall_ms": round(barge_wall_ms, 2),
            }

            # 5. Backchannel short overlap ducking
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Give a brief overview of how the acoustic post-processor works.",
                }
            )
            _ = await _collect_turn(ws, timeout_s=45.0)
            await ws.send_json(
                {
                    "type": "playback_status",
                    "is_playing": True,
                    "played_s": 0.30,
                    "queued_s": 1.8,
                }
            )
            bc_pcm = (_synth_voice_16k(140.0, 0.16) * 0.28).astype(np.float32)
            overlap_ev = None
            for off in range(0, bc_pcm.size, 1280):
                await ws.send_bytes(bc_pcm[off : off + 1280].astype("<f4").tobytes())
                await asyncio.sleep(0.01)
            for _ in range(25):
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.4)
                except asyncio.TimeoutError:
                    break
                if msg.type == WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    if ev.get("type") == "overlap_intent":
                        overlap_ev = ev
                        break
            await ws.send_json({"type": "reset"})
            for _ in range(15):
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.3)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "state":
                        break
                except asyncio.TimeoutError:
                    break
            report["checks"]["backchannel_ducking"] = {
                "passed": overlap_ev is not None and overlap_ev.get("interrupt") is False,
                "overlap_event": overlap_ev,
            }

            # 6. Multi-engine voice hot-swap check
            engine_bench: dict[str, Any] = {}
            combos = [
                ("qwen3_base_clone", "hermes_warm_male"),
                ("qwen3_custom_voice", "aria_warm_female"),
                ("kokoro_onnx", "sterling_suave"),
            ]
            for em, vid in combos:
                t_sw0 = time.perf_counter()
                await ws.send_json({"type": "set_voice", "voice_id": vid, "engine_mode": em})
                for _ in range(20):
                    msg = await asyncio.wait_for(ws.receive(), timeout=20.0)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "voice_selected":
                        break
                sw_ms = (time.perf_counter() - t_sw0) * 1000.0
                await ws.send_json({"type": "set_effort_mode", "mode": "fast"})
                for _ in range(10):
                    m = await asyncio.wait_for(ws.receive(), timeout=2.0)
                    if m.type == WSMsgType.TEXT and json.loads(m.data).get("type") == "effort_mode":
                        break
                await ws.send_json({"type": "text_turn", "text": "Testing studio clarity and warmth."})
                v_res = await _collect_turn(ws, timeout_s=45.0)
                if v_res["pcm"].size > 0 and not mock_mode:
                    _write_wav_24k(wav_dir / f"06_{em}_{vid}.wav", v_res["pcm"])
                engine_bench[em] = {
                    "voice_id": vid,
                    "switch_ms": round(sw_ms, 2),
                    "ttfa_ms": v_res["metrics"].get("ttfa_ms"),
                    "rtf": v_res["metrics"].get("rtf"),
                    "audio_s": v_res["audio_s"],
                    "jump_ratio": v_res["jump_ratio"],
                }
            report["checks"]["engine_hotswap"] = {
                "passed": all((v.get("audio_s") or 0) > 0 for v in engine_bench.values()),
                "engines": engine_bench,
            }

            # 7. Target-Speaker Lock owner vs bystander check (REST + cleanup back to open default)
            owner_pcm = _get_real_or_synth_speech_16k("01", 112.0, dur_s=1.6)
            async with client.post(
                f"{http_base}/api/speaker_lock",
                json={
                    "sample_rate": 16000,
                    "pcm_b64": base64.b64encode(owner_pcm.astype("<f4").tobytes()).decode("ascii"),
                    "threshold": 0.65,
                    "enabled": True,
                },
            ) as r_sl:
                sl_st = await r_sl.json()
            report["checks"]["speaker_lock"] = {
                "passed": bool(sl_st.get("enrolled") and sl_st.get("enabled")),
                "status": sl_st,
            }

            # 8. REST parity: /api/ear/ingest (live WavLM) + /api/tts/stream (Discord pcm_s16)
            ear_t0 = time.perf_counter()
            async with client.post(
                f"{http_base}/api/ear/ingest",
                json={
                    "sample_rate": 16000,
                    "pcm_b64": base64.b64encode(owner_pcm.astype("<f4").tobytes()).decode("ascii"),
                },
            ) as r_ear:
                ear_res = await r_ear.json()
            ear_wall_ms = (time.perf_counter() - ear_t0) * 1000.0
            report["checks"]["ear_ingest_rest"] = {
                "passed": ear_res.get("status") == "ok" and ear_res.get("ear_packet", {}).get("ear_key_bytes") == 512,
                "wall_ms": round(ear_wall_ms, 2),
                "detected_emotion": ear_res.get("ear_packet", {}).get("detected_emotion"),
                "source": ear_res.get("ear_packet", {}).get("source"),
            }

            tts_t0 = time.perf_counter()
            async with client.post(
                f"{http_base}/api/tts/stream",
                json={"text": "Discord parity streaming check.", "format": "pcm_s16"},
            ) as r_tts:
                tts_bytes = await r_tts.read()
            tts_wall_ms = (time.perf_counter() - tts_t0) * 1000.0
            report["checks"]["discord_tts_rest"] = {
                "passed": r_tts.status == 200 and len(tts_bytes) >= 1920,
                "wall_ms": round(tts_wall_ms, 2),
                "bytes": len(tts_bytes),
            }

            # Restore clean production defaults on exit so user has effortless call setup.
            async with client.post(
                f"{http_base}/api/speaker_lock",
                json={"enabled": False, "clear": True},
            ) as _r_clr:
                await _r_clr.json()
            await ws.send_json({"type": "set_effort_mode", "mode": "auto"})
            await ws.send_json({"type": "set_voice", "voice_id": "hermes_warm_male", "engine_mode": "qwen3_base_clone"})
            for _ in range(10):
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=1.0)
                    if msg.type == WSMsgType.TEXT and json.loads(msg.data).get("type") == "voice_selected":
                        break
                except asyncio.TimeoutError:
                    break

    report["all_passed"] = all(bool(v.get("passed")) for v in report["checks"].values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def _run_mock_inprocess(out_path: Path, wav_dir: Path) -> dict[str, Any]:
    from aiohttp.test_utils import TestServer
    from arcuate.live_server import create_app

    app = create_app(
        mock=True,
        shm_name=f"arcuate_stress_{uuid.uuid4().hex[:8]}",
        tap_ring_name=f"arcuate_stress_tap_{uuid.uuid4().hex[:8]}",
        mock_chunk_delay_s=0.002,
        mock_frame_pace_s=0.001,
    )
    server = TestServer(app)
    await server.start_server()
    try:
        ws_url = str(server.make_url("/ws")).replace("http://", "ws://", 1)
        return await run_duet_stress(ws_url, out_path=out_path, wav_dir=wav_dir, mock_mode=True)
    finally:
        await server.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Arcuate + DFlash-2 Duet Stress Benchmark")
    parser.add_argument("--url", default="ws://127.0.0.1:8020/ws")
    parser.add_argument("--out", default="results/overnight_s15_20/duet_stress_report.json")
    parser.add_argument("--wav-dir", default="results/overnight_demos/live_dflash2")
    parser.add_argument("--mock-inprocess", action="store_true")
    args = parser.parse_args()

    out_p = Path(args.out)
    wav_p = Path(args.wav_dir)
    if args.mock_inprocess:
        res = asyncio.run(_run_mock_inprocess(out_p, wav_p))
    else:
        res = asyncio.run(run_duet_stress(args.url, out_path=out_p, wav_dir=wav_p, mock_mode=False))

    summary = {k: v.get("passed") for k, v in res.get("checks", {}).items()}
    print(json.dumps({"all_passed": res.get("all_passed"), "checks": summary, "out": str(out_p)}, indent=2))
    if not res.get("all_passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
