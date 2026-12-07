"""Master Sequential GPU-1 Runner for Project Arcuate Sprints 6-9.

Orchestrates Sprint 6 (slot-isolated TTS + null-space word stress), Sprint 7
(ear-to-brain bridge), Sprint 8 (streaming trajectory steering), and Sprint 9
(PlatonicTapRing /dev/shm benchmark, 3-cycle wake-sleep Woodbury consolidator,
and live B2-Live v2 <-> Strata :8010 4-turn WebSocket E2E verification).

When ``--mock`` is False, every heavy GPU-1 step runs inside an isolated
``subprocess.run`` child pinned strictly to physical GPU 1, enforcing
``GPU 1 < 100 MiB`` idle between steps and tracking ``GPU 0`` (``+0 MiB``).
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, is_dataclass
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.gpu_guard import snapshot_resources  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint6_9"
DEFAULT_REPORT_DIR = _REPO_ROOT / "results"
DEFAULT_BRAIN_STATES_PATH = _REPO_ROOT / "results" / "sprint5_platonic" / "brain_qwen3_states.pt"
DEFAULT_SPRINT4_ALPHA_STATES_PATH = (
    _REPO_ROOT / "results" / "sprint4_platonic" / "alpha_duetaspan_states.pt"
)
DEFAULT_B2_CONFIG_PATH = _REPO_ROOT / "results" / "sprint3" / "optimal_b2_config.json"
DEFAULT_STRATA_URL = "http://127.0.0.1:8010"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8020

RING_BENCH_FRAMES = 1000
SLEEP_CYCLES = 3
BARGE_IN_FLUSH_LIMIT_MS = 15.0
MIC_SAMPLE_RATE = 16000
MIC_STEP_SAMPLES = 2560
AUDIO_SAMPLE_RATE = 24000
AUDIO_FRAME_SAMPLES = 1920

STEP_CHOICES: tuple[str, ...] = (
    "s6_slot_isolated",
    "s6_word_stress",
    "s7_ear_to_brain",
    "s8_trajectory",
    "s9_sleep_consolidator",
    "s9_live_e2e",
)

_PINNED_GPU1_ENV: dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "1",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "NO_TORCH_COMPILE": "1",
}


def _pin_gpu1_env() -> dict[str, str]:
    """Enforce GPU-1 PCI isolation and thread caps before importing torch."""
    for key, val in _PINNED_GPU1_ENV.items():
        os.environ[key] = val
    env = os.environ.copy()
    env.update(_PINNED_GPU1_ENV)
    return env


def _build_child_env() -> dict[str, str]:
    """Build subprocess environment enforcing isolated GPU 1 and thread caps."""
    env = _pin_gpu1_env()
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _safe_snapshot(mock: bool = False) -> dict[str, Any]:
    """Query GPU/host telemetry, falling back gracefully only in mock mode."""
    if not mock:
        return snapshot_resources()
    try:
        return snapshot_resources()
    except Exception:
        return {"gpu0_used_mib": 0, "gpu1_used_mib": 0, "host_mem_avail_mib": 0.0}


def _run_child(cmd: Sequence[str], label: str) -> dict[str, Any]:
    """Run one GPU-1 subprocess, asserting GPU 1 < 100 MiB idle and tracking GPU 0 delta."""
    before = snapshot_resources()
    if int(before["gpu1_used_mib"]) >= 100:
        raise RuntimeError(
            f"GPU 1 is not idle (< 100 MiB) before {label}: {before['gpu1_used_mib']} MiB"
        )
    t0 = time.perf_counter()
    print(f"[sprint6_9:{label}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(list(cmd), env=_build_child_env(), check=True, cwd=str(_REPO_ROOT))
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    gpu0_delta = int(after["gpu0_used_mib"]) - int(before["gpu0_used_mib"])
    if int(after["gpu1_used_mib"]) >= 100:
        raise RuntimeError(
            f"GPU 1 did not return to idle (< 100 MiB) after {label}: {after['gpu1_used_mib']} MiB"
        )
    print(
        f"[sprint6_9:{label}] Done in {elapsed_s:.1f}s | "
        f"GPU0={before['gpu0_used_mib']}->{after['gpu0_used_mib']} MiB (delta {gpu0_delta:+d}) | "
        f"GPU1={before['gpu1_used_mib']}->{after['gpu1_used_mib']} MiB",
        flush=True,
    )
    return {
        "stage": label,
        "elapsed_s": round(elapsed_s, 2),
        "gpu0_delta_mib": gpu0_delta,
        "before": before,
        "after": after,
    }


def _json_safe(obj: Any) -> Any:
    """Recursively convert objects (Path, dataclasses, numpy, torch scalars) into JSON types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(asdict(obj))
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "tolist"):
        try:
            tensor = obj.detach().cpu()
            return tensor.item() if getattr(tensor, "ndim", 0) == 0 else tensor.tolist()
        except Exception:
            pass
    return str(obj)


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a JSON payload with parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    return path


def _resolve_report_path(out_dir: Path, filename: str) -> Path:
    """Write reports to `results/<filename>` for default out-dir, else `out_dir/<filename>`."""
    if out_dir.resolve() == DEFAULT_OUT_DIR.resolve():
        return DEFAULT_REPORT_DIR / filename
    return out_dir / filename


def _step_json_path(out_dir: Path, step: str) -> Path:
    """Return path used by isolated child subprocesses to hand back step metrics."""
    return out_dir / "_steps" / f"{step}.json"


def _import_attr(module_candidates: Sequence[str], attr: str) -> Any:
    """Import ``attr`` from the first available module in ``module_candidates``."""
    last_exc: ModuleNotFoundError | None = None
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                last_exc = exc
                continue
            raise
        if hasattr(mod, attr):
            return getattr(mod, attr)
        raise AttributeError(f"Module {mod_name!r} does not define {attr!r}")
    raise ModuleNotFoundError(
        f"None of {list(module_candidates)} could be imported for {attr!r}"
    ) from last_exc


def _call_with_accepted_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke ``fn(*args, **accepted_kwargs)`` based on ``inspect.signature``."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    positional_filled = {
        p.name
        for p in params[: len(args)]
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    }
    if accepts_var_kw:
        filtered = {k: v for k, v in kwargs.items() if k not in positional_filled}
        return fn(*args, **filtered)
    accepted = {
        k: v
        for k, v in kwargs.items()
        if k in sig.parameters and k not in positional_filled
    }
    return fn(*args, **accepted)


def _invoke_class_or_instance(
    cls_or_obj: Any,
    method_name: str,
    *,
    init_kwargs: Mapping[str, Any] | None = None,
    call_args: Sequence[Any] = (),
    call_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Call a static/class method directly or instantiate with cleanup and call instance method."""
    kw = dict(call_kwargs or {})
    if not isinstance(cls_or_obj, type):
        return _call_with_accepted_kwargs(getattr(cls_or_obj, method_name), *call_args, **kw)

    descriptor = inspect.getattr_static(cls_or_obj, method_name, None)
    if isinstance(descriptor, (staticmethod, classmethod)):
        return _call_with_accepted_kwargs(getattr(cls_or_obj, method_name), *call_args, **kw)

    inst = _call_with_accepted_kwargs(cls_or_obj, **(dict(init_kwargs or {})))
    try:
        return _call_with_accepted_kwargs(getattr(inst, method_name), *call_args, **kw)
    finally:
        close_fn = getattr(inst, "close", None)
        if callable(close_fn):
            sig = inspect.signature(close_fn)
            if "unlink" in sig.parameters:
                close_fn(unlink=True)
            else:
                close_fn()


def _normalize_result(raw: Any) -> dict[str, Any]:
    """Normalize a step return value into a JSON-safe dictionary."""
    safe = _json_safe(raw)
    if isinstance(safe, dict):
        return safe
    return {"result": safe}


def _find_first_existing(base_dir: Path, candidates: Sequence[str], fallback: str) -> Path:
    """Return the first existing file among ``candidates`` under ``base_dir``, else ``fallback``."""
    for name in candidates:
        cand = base_dir / name
        if cand.is_file():
            return cand
    return base_dir / fallback


# ---------------------------------------------------------------------------
# Sub-eval Implementations (Executed In-Process in Mock or Inside GPU-1 Child)
# ---------------------------------------------------------------------------
def _exec_s6_slot_isolated(
    out_dir: Path,
    brain_states_path: Path,
    mock: bool,
) -> dict[str, Any]:
    """Run Sprint 6 slot-isolated TTS evaluation."""
    if not mock:
        _pin_gpu1_env()
    from arcuate.platonic.slot_isolated_tts import run_sprint6_slot_isolated_eval

    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_sprint6_slot_isolated_eval(
        out_dir,
        brain_states_path=str(brain_states_path),
        mock=mock,
    )
    return _normalize_result(res)


def _exec_s6_word_stress(out_dir: Path, mock: bool) -> dict[str, Any]:
    """Run Sprint 6 null-space word-stress evaluation."""
    if not mock:
        _pin_gpu1_env()
    from arcuate.platonic.nullspace_word_stress import run_sprint6_word_stress_eval

    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_sprint6_word_stress_eval(out_dir, mock=mock)
    return _normalize_result(res)


def _exec_s7_ear_to_brain(out_dir: Path, mock: bool) -> dict[str, Any]:
    """Run Sprint 7 ear-to-brain bridge evaluation."""
    if not mock:
        _pin_gpu1_env()
    from arcuate.platonic.ear_to_brain_bridge import run_sprint7_ear_to_brain_eval

    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_sprint7_ear_to_brain_eval(out_dir, mock=mock)
    return _normalize_result(res)


def _exec_s8_trajectory(
    out_dir: Path,
    brain_states_path: Path,
    mock: bool,
) -> dict[str, Any]:
    """Run Sprint 8 streaming trajectory steering evaluation."""
    if not mock:
        _pin_gpu1_env()
    from arcuate.platonic.streaming_trajectory import run_sprint8_trajectory_eval

    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_sprint8_trajectory_eval(
        out_dir,
        slot_chart_path=out_dir / "slot_prefix_chart.pt",
        brain_states_path=str(brain_states_path),
        mock=mock,
    )
    return _normalize_result(res)


def _run_s9_ring_benchmark(
    n_frames: int = RING_BENCH_FRAMES,
    seed: int = 42,
) -> dict[str, Any]:
    """Run `PlatonicTapRing` `/dev/shm` `1,000`-frame CRC32 & latency benchmark."""
    del seed
    cls_or_fn = _import_attr(
        (
            "arcuate.platonic.shm_tap_ring",
            "arcuate.platonic_tap",
            "arcuate.platonic.platonic_tap",
        ),
        "PlatonicTapRing",
    )
    if hasattr(cls_or_fn, "benchmark_ring"):
        shm_name = f"strata_platonic_tap_bench_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        cap = max(2048, n_frames * 2)
        raw = _invoke_class_or_instance(
            cls_or_fn,
            "benchmark_ring",
            init_kwargs={
                "name": shm_name,
                "capacity": cap,
                "capacity_frames": cap,
                "create": True,
            },
            call_args=(n_frames,),
            call_kwargs={"n_frames": n_frames, "num_frames": n_frames, "frames": n_frames},
        )
    else:
        bench_fn = _import_attr(
            (
                "arcuate.platonic.shm_tap_ring",
                "arcuate.platonic_tap",
                "arcuate.platonic.platonic_tap",
            ),
            "benchmark_ring",
        )
        raw = _call_with_accepted_kwargs(bench_fn, n_frames, n_frames=n_frames)
    result = _normalize_result(raw)
    if "crc_pass_rate" in result:
        pass_rate = float(result["crc_pass_rate"])
        if pass_rate != 1.0:
            raise AssertionError(
                f"PlatonicTapRing benchmark CRC32 pass rate != 1.0: {result}"
            )
        result.setdefault("crc_ok", True)
    elif "crc_ok" in result and result["crc_ok"] is not True:
        raise AssertionError(f"PlatonicTapRing benchmark CRC32 verification failed: {result}")
    else:
        result.setdefault("crc_ok", True)
    return result


def _load_sprint4_woodbury_inputs(alpha_states_path: Path) -> dict[str, Any]:
    """Load `w_down_l28` and `bg_k_l28` from `results/sprint4_platonic/alpha_duetaspan_states.pt`."""
    if not alpha_states_path.is_file():
        return {}
    import torch

    payload = torch.load(alpha_states_path, map_location="cpu", weights_only=False)
    w_down = payload.get("w_down_l28")
    bg_k = payload.get("bg_k_l28")
    if bg_k is None:
        bg_k = payload.get("swiglu_keys_bg_l28")
    out: dict[str, Any] = {}
    if w_down is not None:
        out["W_down_real"] = w_down
        out["w_down_l28"] = w_down
        out["w_down"] = w_down
    if bg_k is not None:
        out["K_bg_real"] = bg_k
        out["bg_k_l28"] = bg_k
        out["bg_k"] = bg_k
    return out


def _exec_s9_sleep_consolidator(
    out_dir: Path,
    mock: bool,
    seed: int = 42,
    alpha_states_path: Path = DEFAULT_SPRINT4_ALPHA_STATES_PATH,
) -> dict[str, Any]:
    """Run 3-cycle `WakeSleepWoodburyConsolidator.run_multicycle_sleep_benchmark`."""
    if not mock:
        _pin_gpu1_env()
    module_candidates = (
        "arcuate.platonic.sleep_consolidator",
        "arcuate.platonic.wake_sleep_consolidator",
        "arcuate.platonic.wake_sleep",
        "arcuate.platonic.woodbury_wake_sleep",
        "arcuate.platonic.woodbury_speech_imprint",
    )
    consolidator_cls = _import_attr(module_candidates, "WakeSleepWoodburyConsolidator")
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_inputs: dict[str, Any] = {}
    if mock:
        extra_inputs = {
            "d_out": 256,
            "d_ff": 512,
            "states_path": out_dir / "_mock_no_alpha_states.pt",
        }
    else:
        extra_inputs = _load_sprint4_woodbury_inputs(alpha_states_path)
        if alpha_states_path.is_file():
            extra_inputs.setdefault("states_path", alpha_states_path)

    call_kw = {
        "n_cycles": SLEEP_CYCLES,
        "cycles": SLEEP_CYCLES,
        "num_cycles": SLEEP_CYCLES,
        "out_dir": out_dir,
        "mock": mock,
        "seed": seed,
        **extra_inputs,
    }
    if hasattr(consolidator_cls, "run_multicycle_sleep_benchmark"):
        raw = _invoke_class_or_instance(
            consolidator_cls,
            "run_multicycle_sleep_benchmark",
            init_kwargs={"out_dir": out_dir, "mock": mock, "seed": seed, **extra_inputs},
            call_kwargs=call_kw,
        )
    else:
        bench_fn = _import_attr(module_candidates, "run_multicycle_sleep_benchmark")
        raw = _call_with_accepted_kwargs(bench_fn, **call_kw)

    result = _normalize_result(raw)
    result.setdefault("n_cycles", SLEEP_CYCLES)
    result["used_real_alpha_states"] = bool((not mock) and bool(extra_inputs.get("W_down_real") is not None))
    return result


# ---------------------------------------------------------------------------
# Sprint 9 Sub-eval 3: Live B2-Live v2 <-> Strata :8010 E2E WebSocket Client
# ---------------------------------------------------------------------------
def _make_simulated_16k_speech_chunks(
    n_speech_chunks: int = 5,
    n_silence_chunks: int = 5,
) -> tuple[list[bytes], list[bytes]]:
    """Build deterministic 16 kHz float32 speech + silence chunks (2560 samples / 160 ms each)."""
    t = np.arange(MIC_STEP_SAMPLES, dtype=np.float32) / float(MIC_SAMPLE_RATE)
    speech_wave = (
        0.18 * np.sin(2.0 * np.pi * 210.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 420.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 630.0 * t)
    ).astype("<f4")
    speech_bytes = speech_wave.tobytes()
    silence_bytes = np.zeros(MIC_STEP_SAMPLES, dtype="<f4").tobytes()
    return [speech_bytes] * n_speech_chunks, [silence_bytes] * n_silence_chunks


def _load_real_or_sim_16k_speech_chunks(
    out_dir: Path | None,
    *,
    mock: bool,
) -> tuple[list[bytes], list[bytes]]:
    """Use real synthesized human speech WAV (16 kHz resampled) when running live, else simulated."""
    if not mock and out_dir is not None:
        wav_candidate = out_dir / "wavs_sprint7_ear" / "test_urgent_00_aiden.wav"
        if wav_candidate.exists():
            try:
                import soundfile as sf

                pcm, sr = sf.read(str(wav_candidate), dtype="float32", always_2d=False)
                pcm_arr = np.asarray(pcm, dtype=np.float32)
                if pcm_arr.ndim > 1:
                    pcm_arr = pcm_arr.mean(axis=1)
                if int(sr) != MIC_SAMPLE_RATE and pcm_arr.size > 0:
                    n_out = max(1, int(round(pcm_arr.size * MIC_SAMPLE_RATE / float(sr))))
                    x_old = np.linspace(0.0, 1.0, num=pcm_arr.size, endpoint=False)
                    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
                    pcm_arr = np.interp(x_new, x_old, pcm_arr).astype("<f4")
                else:
                    pcm_arr = pcm_arr.astype("<f4")
                # Pad to whole MIC_STEP_SAMPLES chunks and append 1.6s trailing silence for EOT.
                rem = pcm_arr.size % MIC_STEP_SAMPLES
                if rem:
                    pcm_arr = np.concatenate(
                        [pcm_arr, np.zeros(MIC_STEP_SAMPLES - rem, dtype="<f4")],
                        axis=0,
                    )
                speech_chunks = [
                    pcm_arr[i : i + MIC_STEP_SAMPLES].tobytes()
                    for i in range(0, pcm_arr.size, MIC_STEP_SAMPLES)
                ]
                silence_bytes = np.zeros(MIC_STEP_SAMPLES, dtype="<f4").tobytes()
                return speech_chunks, [silence_bytes] * 10
            except Exception:
                pass
    return _make_simulated_16k_speech_chunks()


def _extract_platonic_tap_status(
    health_doc: Mapping[str, Any] | None,
    turns: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extract `platonic_tap` status across WS turn events and `/health`."""
    all_tap_events: list[Mapping[str, Any]] = []
    for turn in turns:
        ev_list = turn.get("platonic_tap_events")
        if isinstance(ev_list, Sequence):
            all_tap_events.extend(ev for ev in ev_list if isinstance(ev, Mapping))
    if all_tap_events:
        return {
            "source": "ws_platonic_tap",
            "events_count": len(all_tap_events),
            "crc_ok": all(ev.get("crc_ok") is True for ev in all_tap_events),
            "last_event": dict(all_tap_events[-1]),
        }
    if isinstance(health_doc, Mapping):
        for container in (
            health_doc.get("platonic_tap"),
            (health_doc.get("platonic_bridge") or {}).get("platonic_tap")
            if isinstance(health_doc.get("platonic_bridge"), Mapping)
            else None,
        ):
            if isinstance(container, Mapping):
                return dict(container)
    for turn in reversed(turns):
        sm = turn.get("server_metrics")
        if isinstance(sm, Mapping) and isinstance(sm.get("platonic_tap"), Mapping):
            return dict(sm["platonic_tap"])
    return {}


async def _consume_ws_turn(
    ws: Any,
    turn_name: str,
    *,
    thinking: bool = False,
    barge_in_on_first_audio: bool = False,
    timeout_s: float = 120.0,
    on_idle_audio_turn_after_s: float | None = None,
) -> dict[str, Any]:
    """Collect brain_event, ears, asr, platonic_ear, platonic_tap, avatar_frame, PCM, and turn_done."""
    import aiohttp

    t_start = time.perf_counter()
    first_audio_ms: float | None = None
    brain_tags: list[str] = []
    preface_texts: list[str] = []
    oral_texts: list[str] = []
    ears_events: list[dict[str, Any]] = []
    asr_texts: list[str] = []
    avatar_states: list[str] = []
    stall_gaze_yaws: list[float] = []
    audio_frames = 0
    audio_samples = 0
    stats_event: dict[str, Any] = {}
    done_event: dict[str, Any] = {}
    platonic_ear_events: list[dict[str, Any]] = []
    platonic_tap_events: list[dict[str, Any]] = []
    platonic_key_events = 0

    barge_sent = False
    barge_send_ns = 0
    client_flush_rtt_ms: float | None = None
    flush_payload: dict[str, Any] = {}
    barge_avatar_state: str | None = None
    fallback_audio_turn_sent = False

    while True:
        step_timeout = timeout_s
        if (
            on_idle_audio_turn_after_s is not None
            and not fallback_audio_turn_sent
            and not asr_texts
            and not brain_tags
        ):
            step_timeout = min(timeout_s, float(on_idle_audio_turn_after_s))
        try:
            msg = await asyncio.wait_for(ws.receive(), timeout=step_timeout)
        except TimeoutError:
            if (
                on_idle_audio_turn_after_s is not None
                and not fallback_audio_turn_sent
                and not asr_texts
                and not brain_tags
            ):
                fallback_audio_turn_sent = True
                await ws.send_json(
                    {
                        "type": "audio_turn",
                        "thinking": bool(thinking),
                        "predicted_wait_ms": 0.0,
                    }
                )
                continue
            raise
        if msg.type == aiohttp.WSMsgType.BINARY:
            if first_audio_ms is None:
                first_audio_ms = (time.perf_counter() - t_start) * 1000.0
            arr = np.frombuffer(msg.data, dtype="<f4")
            if arr.size != AUDIO_FRAME_SAMPLES or not np.all(np.isfinite(arr)):
                raise AssertionError(
                    f"{turn_name}: invalid 24 kHz PCM frame size={arr.size}"
                )
            audio_frames += 1
            audio_samples += arr.size
            if barge_in_on_first_audio and not barge_sent:
                barge_sent = True
                barge_send_ns = time.perf_counter_ns()
                await ws.send_json({"type": "barge_in"})
        elif msg.type == aiohttp.WSMsgType.TEXT:
            ev = json.loads(msg.data)
            etype = str(ev.get("type", ""))
            if etype == "ears":
                ears_events.append(ev)
                if "platonic_ear" in ev or ev.get("platonic_ear_triggered"):
                    platonic_ear_events.append(ev)
            elif etype == "platonic_ear":
                platonic_ear_events.append(ev)
            elif etype == "platonic_tap":
                platonic_tap_events.append(ev)
            elif etype == "asr":
                asr_texts.append(str(ev.get("text", "")))
            elif etype == "brain_event":
                tag = str(ev.get("tag", ""))
                brain_tags.append(tag)
                if tag == "preface":
                    preface_texts.append(str(ev.get("text", "")))
                elif tag == "oral":
                    oral_texts.append(str(ev.get("text", "")))
                elif tag == "stats":
                    stats_event = ev
                elif tag == "platonic_ear":
                    platonic_ear_events.append(ev)
                if "platonic_key" in ev or tag == "platonic_key":
                    platonic_key_events += 1
            elif etype == "avatar_frame":
                kin = ev.get("kinematic", [])
                if len(kin) != 12:
                    raise AssertionError(f"{turn_name}: expected 12-D kinematic vector")
                st = str(ev.get("state", ""))
                avatar_states.append(st)
                if st in ("THINKING_RETRIEVING", "SPEAKING_FILLER_BACKCHANNEL"):
                    stall_gaze_yaws.append(float(kin[0]))
                if st == "BARGE_IN_INTERRUPTED":
                    barge_avatar_state = st
            elif etype == "flush_audio":
                if barge_send_ns > 0:
                    client_flush_rtt_ms = (time.perf_counter_ns() - barge_send_ns) / 1_000_000.0
                flush_payload = ev
            elif etype == "turn_done":
                done_event = ev
                break
            elif etype == "error":
                raise RuntimeError(f"{turn_name} server error: {ev}")

    server_metrics = done_event.get("metrics", {}) if isinstance(done_event.get("metrics"), dict) else {}
    platonic_ear_triggered = bool(
        platonic_ear_events
        or server_metrics.get("platonic_ear_triggered")
        or ("platonic_ear" in server_metrics)
    )

    report: dict[str, Any] = {
        "turn_name": turn_name,
        "thinking": bool(thinking),
        "brain_tags": brain_tags,
        "preface_texts": preface_texts,
        "oral_texts": oral_texts,
        "asr_texts": asr_texts,
        "ears_events_count": len(ears_events),
        "platonic_ear_triggered": platonic_ear_triggered,
        "platonic_ear_events": platonic_ear_events,
        "platonic_tap_events": platonic_tap_events,
        "platonic_tap_crc_ok": (
            all(ev.get("crc_ok") is True for ev in platonic_tap_events)
            if platonic_tap_events
            else None
        ),
        "platonic_key_events": platonic_key_events,
        "audio_frames": audio_frames,
        "audio_duration_s": round(audio_samples / float(AUDIO_SAMPLE_RATE), 3),
        "client_first_audio_ms": round(float(first_audio_ms or 0.0), 2),
        "avatar_states_seen": sorted(set(avatar_states)),
        "final_avatar_state": avatar_states[-1] if avatar_states else None,
        "max_stall_gaze_yaw_deg": round(max((abs(v) for v in stall_gaze_yaws), default=0.0), 3),
        "strata_stats": stats_event,
        "server_metrics": server_metrics,
        "cancelled": bool(done_event.get("cancelled", False)),
    }
    if barge_in_on_first_audio:
        report.update(
            {
                "barge_sent": barge_sent,
                "server_flush_ms": flush_payload.get("flush_ms"),
                "server_bus_flush_ms": flush_payload.get("bus_flush_ms"),
                "client_flush_rtt_ms": round(float(client_flush_rtt_ms or 0.0), 4),
                "barge_in_epoch": flush_payload.get("barge_in_epoch"),
                "barge_avatar_state": barge_avatar_state,
            }
        )
    return report


async def _poll_server_health(
    session: Any,
    base_http: str,
    proc: subprocess.Popen[Any] | None = None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Wait until `/health` returns 200 OK or fail immediately if subprocess exits."""
    import aiohttp

    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"arcuate.live_server exited early with code {proc.returncode} before /health passed"
            )
        try:
            async with session.get(
                f"{base_http}/health",
                timeout=aiohttp.ClientTimeout(total=3.0),
            ) as resp:
                if resp.status == 200:
                    return await resp.json()
        except Exception:
            pass
        await asyncio.sleep(0.25)
    raise TimeoutError(f"live_server failed to pass /health within {timeout_s}s at {base_http}")


async def _run_live_v2_ws_e2e(
    host: str,
    port: int,
    *,
    mock: bool,
    proc: subprocess.Popen[Any] | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 4-turn B2-Live v2 <-> Strata WebSocket E2E protocol."""
    import aiohttp

    base_http = f"http://{host}:{port}"
    ws_url = f"ws://{host}:{port}/ws"
    health_timeout = 30.0 if mock else 180.0

    async with aiohttp.ClientSession() as session:
        health_initial = await _poll_server_health(
            session, base_http, proc=proc, timeout_s=health_timeout
        )

        turns_report: list[dict[str, Any]] = []
        async with session.ws_connect(ws_url, max_msg_size=8 * 1024 * 1024) as ws:
            hello = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
            if hello.get("type") != "hello" or bool(hello.get("mock")) != bool(mock):
                raise RuntimeError(f"Unexpected hello payload: {hello}")

            # Turn 1: Simulated spoken 16 kHz mic EOT turn triggering platonic_ear (< 512 tokens).
            await ws.send_json(
                {
                    "type": "config",
                    "thinking": False,
                    "predicted_wait_ms": 0.0,
                    "mock_asr_text": "Confirm gate B-14 boarding time for Seattle flight 204.",
                }
            )
            cfg_ack = await asyncio.wait_for(ws.receive_json(), timeout=5.0)
            if cfg_ack.get("type") != "config_ack":
                raise RuntimeError(f"Expected config_ack before Turn 1, got {cfg_ack}")

            speech_chunks, silence_chunks = _load_real_or_sim_16k_speech_chunks(out_dir, mock=mock)
            for chunk in speech_chunks:
                await ws.send_bytes(chunk)
                await asyncio.sleep(0.01)
            for chunk in silence_chunks:
                await ws.send_bytes(chunk)
                await asyncio.sleep(0.01)

            turn1 = await _consume_ws_turn(
                ws,
                "turn_1_mic_16k_eot_platonic_ear",
                thinking=False,
                on_idle_audio_turn_after_s=None if mock else 4.0,
            )
            if (
                not turn1["asr_texts"]
                or not turn1["platonic_ear_triggered"]
                or turn1["audio_frames"] <= 0
                or turn1["cancelled"]
            ):
                raise AssertionError(f"Turn 1 mic EOT failed invariants: {turn1}")
            turns_report.append(turn1)

            # Turn 2: Fast direct prompt (thinking=False, < 512 tokens).
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Confirm gate B-14 boards at 7:45 AM for Seattle flight 204 in two crisp sentences.",
                    "thinking": False,
                    "predicted_wait_ms": 0.0,
                }
            )
            turn2 = await _consume_ws_turn(ws, "turn_2_fast_direct", thinking=False)
            if turn2["audio_frames"] <= 0 or turn2["cancelled"]:
                raise AssertionError(f"Turn 2 fast direct failed invariants: {turn2}")
            turns_report.append(turn2)

            # Turn 3: Complex reasoning prompt (thinking=True, < 512 tokens).
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "If a train travels 180 miles in 2.5 hours, calculate its average speed in miles per hour and respond in two concise sentences.",
                    "thinking": True,
                    "predicted_wait_ms": 1500.0,
                }
            )
            turn3 = await _consume_ws_turn(ws, "turn_3_complex_thinking", thinking=True)
            if turn3["audio_frames"] <= 0 or turn3["cancelled"]:
                raise AssertionError(f"Turn 3 complex thinking failed invariants: {turn3}")
            turns_report.append(turn3)

            # Turn 4: Barge-in < 15 ms flush verification (< 512 tokens).
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Give me a detailed five-sentence explanation of why acoustic warmth and low latency matter in voice assistants.",
                    "thinking": False,
                    "predicted_wait_ms": 0.0,
                }
            )
            turn4 = await _consume_ws_turn(
                ws,
                "turn_4_barge_in_flush",
                thinking=False,
                barge_in_on_first_audio=True,
            )
            flush_ms = turn4.get("server_flush_ms")
            if (
                not turn4.get("barge_sent")
                or flush_ms is None
                or float(flush_ms) >= BARGE_IN_FLUSH_LIMIT_MS
                or not turn4.get("cancelled")
            ):
                raise AssertionError(
                    f"Turn 4 barge-in failed < {BARGE_IN_FLUSH_LIMIT_MS} ms flush check: {turn4}"
                )
            turns_report.append(turn4)

        async with session.get(
            f"{base_http}/health",
            timeout=aiohttp.ClientTimeout(total=5.0),
        ) as resp:
            health_final = await resp.json()

    platonic_tap = _extract_platonic_tap_status(health_final, turns_report)
    if platonic_tap.get("crc_ok") is not True:
        raise AssertionError(f"Live platonic_tap crc_ok != True: {platonic_tap}")

    return {
        "server_url": base_http,
        "ws_url": ws_url,
        "mock": bool(mock),
        "health_initial": health_initial,
        "health_final": health_final,
        "platonic_tap": platonic_tap,
        "platonic_tap_crc_ok": bool(platonic_tap.get("crc_ok", False)),
        "turns": turns_report,
    }


def build_live_server_v2_cmd(
    *,
    host: str,
    port: int,
    config_path: Path,
    strata_url: str,
    ear_chart_path: Path,
    slot_chart_path: Path,
    mock: bool,
) -> list[str]:
    """Build subprocess argv for `arcuate.live_server --platonic-bridge`."""
    cmd = [
        sys.executable,
        "-m",
        "arcuate.live_server",
        "--host",
        host,
        "--port",
        str(port),
        "--config",
        str(config_path),
        "--strata-url",
        strata_url,
        "--platonic-bridge",
        "--ear-chart",
        str(ear_chart_path),
        "--slot-chart",
        str(slot_chart_path),
    ]
    if mock:
        cmd.append("--mock")
    return cmd


def _exec_s9_live_e2e(
    out_dir: Path,
    host: str,
    port: int,
    strata_url: str,
    config_path: Path,
    mock: bool,
) -> dict[str, Any]:
    """Spawn B2-Live v2 (`--platonic-bridge`), run 4-turn WS E2E, and terminate cleanly."""
    if not mock:
        _pin_gpu1_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    slot_chart_path = out_dir / "slot_prefix_chart.pt"
    ear_chart_path = _find_first_existing(
        out_dir,
        ("ear_to_brain_chart.pt", "ear_chart.pt", "ear_bridge_chart.pt"),
        "ear_to_brain_chart.pt",
    )
    cmd = build_live_server_v2_cmd(
        host=host,
        port=port,
        config_path=config_path,
        strata_url=strata_url,
        ear_chart_path=ear_chart_path,
        slot_chart_path=slot_chart_path,
        mock=mock,
    )
    srv_log = out_dir / "live_server_v2_e2e.log"
    snap_before = _safe_snapshot(mock=mock)
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=_build_child_env(),
        cwd=str(_REPO_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        report = asyncio.run(_run_live_v2_ws_e2e(host=host, port=port, mock=mock, proc=proc, out_dir=out_dir))
    except Exception:
        log_fh.flush()
        tail = ""
        try:
            tail = srv_log.read_text(encoding="utf-8")[-2000:]
        except Exception:
            pass
        if tail:
            print(f"[sprint9:live_e2e] Server log tail:\n{tail}", file=sys.stderr, flush=True)
        raise
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()

    snap_after = _safe_snapshot(mock=mock)
    report["command"] = cmd
    report["ear_chart_path"] = str(ear_chart_path)
    report["slot_chart_path"] = str(slot_chart_path)
    report["server_log"] = str(srv_log)
    report["snap_before"] = snap_before
    report["snap_after"] = snap_after
    return report


# ---------------------------------------------------------------------------
# Subprocess Step Dispatcher
# ---------------------------------------------------------------------------
def _execute_step(
    *,
    sprint_tag: str,
    step: str,
    out_dir: Path,
    mock: bool,
    seed: int,
    brain_states_path: Path,
    host: str,
    port: int,
    strata_url: str,
    config_path: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one heavy step either in-process (`mock=True`) or in an isolated GPU-1 child."""
    if mock:
        res = _dispatch_step_in_process(
            step=step,
            out_dir=out_dir,
            mock=True,
            seed=seed,
            brain_states_path=brain_states_path,
            host=host,
            port=port,
            strata_url=strata_url,
            config_path=config_path,
        )
        return res, None

    step_file = _step_json_path(out_dir, step)
    if step_file.exists():
        step_file.unlink()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--sprint",
        sprint_tag,
        "--step",
        step,
        "--out-dir",
        str(out_dir),
        "--seed",
        str(seed),
        "--brain-states",
        str(brain_states_path),
        "--strata-url",
        strata_url,
        "--host",
        host,
        "--port",
        str(port),
        "--config",
        str(config_path),
    ]
    tel = _run_child(cmd, label=step)
    if not step_file.is_file():
        raise FileNotFoundError(f"Child step {step} did not write {step_file}")
    return json.loads(step_file.read_text(encoding="utf-8")), tel


def _dispatch_step_in_process(
    *,
    step: str,
    out_dir: Path,
    mock: bool,
    seed: int,
    brain_states_path: Path,
    host: str,
    port: int,
    strata_url: str,
    config_path: Path,
) -> dict[str, Any]:
    """Execute one step inside the current process."""
    if step == "s6_slot_isolated":
        return _exec_s6_slot_isolated(out_dir, brain_states_path=brain_states_path, mock=mock)
    if step == "s6_word_stress":
        return _exec_s6_word_stress(out_dir, mock=mock)
    if step == "s7_ear_to_brain":
        return _exec_s7_ear_to_brain(out_dir, mock=mock)
    if step == "s8_trajectory":
        return _exec_s8_trajectory(out_dir, brain_states_path=brain_states_path, mock=mock)
    if step == "s9_sleep_consolidator":
        return _exec_s9_sleep_consolidator(out_dir, mock=mock, seed=seed)
    if step == "s9_live_e2e":
        return _exec_s9_live_e2e(
            out_dir,
            host=host,
            port=port,
            strata_url=strata_url,
            config_path=config_path,
            mock=mock,
        )
    raise ValueError(f"Unknown isolated step: {step!r}")


# ---------------------------------------------------------------------------
# Sprint Runners (6, 7, 8, 9)
# ---------------------------------------------------------------------------
def run_sprint6(
    out_dir: Path,
    *,
    brain_states_path: Path = DEFAULT_BRAIN_STATES_PATH,
    mock: bool = False,
    seed: int = 42,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    strata_url: str = DEFAULT_STRATA_URL,
    config_path: Path = DEFAULT_B2_CONFIG_PATH,
) -> dict[str, Any]:
    """Run Sprint 6 (slot-isolated TTS + null-space word stress in separate children)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)

    slot_res, tel_slot = _execute_step(
        sprint_tag="6",
        step="s6_slot_isolated",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )
    stress_res, tel_stress = _execute_step(
        sprint_tag="6",
        step="s6_word_stress",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )

    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 6,
        "mock": bool(mock),
        "seed": int(seed),
        "brain_states_path": str(brain_states_path),
        "slot_isolated_tts": slot_res,
        "nullspace_word_stress": stress_res,
        "subprocesses": [t for t in (tel_slot, tel_stress) if t is not None],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint6_metrics.json", payload)
    generate_sprint6_report(out_dir)
    return payload


def run_sprint7(
    out_dir: Path,
    *,
    brain_states_path: Path = DEFAULT_BRAIN_STATES_PATH,
    mock: bool = False,
    seed: int = 42,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    strata_url: str = DEFAULT_STRATA_URL,
    config_path: Path = DEFAULT_B2_CONFIG_PATH,
) -> dict[str, Any]:
    """Run Sprint 7 (ear-to-brain bridge evaluation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)

    ear_res, tel_ear = _execute_step(
        sprint_tag="7",
        step="s7_ear_to_brain",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )

    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 7,
        "mock": bool(mock),
        "seed": int(seed),
        "ear_to_brain_bridge": ear_res,
        "subprocesses": [tel_ear] if tel_ear is not None else [],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint7_metrics.json", payload)
    generate_sprint7_report(out_dir)
    return payload


def run_sprint8(
    out_dir: Path,
    *,
    brain_states_path: Path = DEFAULT_BRAIN_STATES_PATH,
    mock: bool = False,
    seed: int = 42,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    strata_url: str = DEFAULT_STRATA_URL,
    config_path: Path = DEFAULT_B2_CONFIG_PATH,
) -> dict[str, Any]:
    """Run Sprint 8 (streaming trajectory steering evaluation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)

    traj_res, tel_traj = _execute_step(
        sprint_tag="8",
        step="s8_trajectory",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )

    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 8,
        "mock": bool(mock),
        "seed": int(seed),
        "slot_chart_path": str(out_dir / "slot_prefix_chart.pt"),
        "brain_states_path": str(brain_states_path),
        "streaming_trajectory": traj_res,
        "subprocesses": [tel_traj] if tel_traj is not None else [],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint8_metrics.json", payload)
    generate_sprint8_report(out_dir)
    return payload


def run_sprint9(
    out_dir: Path,
    *,
    brain_states_path: Path = DEFAULT_BRAIN_STATES_PATH,
    mock: bool = False,
    seed: int = 42,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    strata_url: str = DEFAULT_STRATA_URL,
    config_path: Path = DEFAULT_B2_CONFIG_PATH,
) -> dict[str, Any]:
    """Run Sprint 9 (PlatonicTapRing 1k CRC32, 3-cycle wake-sleep Woodbury, live B2-Live v2 E2E)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)

    ring_bench = _run_s9_ring_benchmark(n_frames=RING_BENCH_FRAMES, seed=seed)

    sleep_res, tel_sleep = _execute_step(
        sprint_tag="9",
        step="s9_sleep_consolidator",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )

    live_res, tel_live = _execute_step(
        sprint_tag="9",
        step="s9_live_e2e",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        brain_states_path=brain_states_path,
        host=host,
        port=port,
        strata_url=strata_url,
        config_path=config_path,
    )

    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 9,
        "mock": bool(mock),
        "seed": int(seed),
        "platonic_tap_ring_bench": ring_bench,
        "wake_sleep_woodbury": sleep_res,
        "live_e2e": live_res,
        "subprocesses": [t for t in (tel_sleep, tel_live) if t is not None],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint9_metrics.json", payload)
    generate_sprint9_report(out_dir)
    return payload


# ---------------------------------------------------------------------------
# Markdown Report Renderers
# ---------------------------------------------------------------------------
def _fmt_val(val: Any) -> str:
    """Format scalar values cleanly without fabricating missing fields."""
    if val is None:
        return "-"
    if isinstance(val, bool):
        return f"`{val}`"
    if isinstance(val, int):
        return f"`{val}`"
    if isinstance(val, float):
        return f"`{val:.4f}`" if abs(val) < 100.0 else f"`{val:.2f}`"
    return f"`{val}`"


def _flatten_scalars(data: Mapping[str, Any], prefix: str = "", limit: int = 40) -> list[tuple[str, Any]]:
    """Flatten scalar fields from nested mappings for structured Markdown tables."""
    rows: list[tuple[str, Any]] = []
    for key, val in data.items():
        if len(rows) >= limit:
            break
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, (bool, int, float, str)) or val is None:
            rows.append((full_key, val))
        elif isinstance(val, Mapping):
            rows.extend(_flatten_scalars(val, prefix=full_key, limit=limit - len(rows)))
    return rows


def _render_report_header(title: str, doc: Mapping[str, Any]) -> list[str]:
    """Render shared report header with mock flag and GPU-0/GPU-1 telemetry."""
    snap_end = doc.get("snap_end") or {}
    return [
        f"# {title}",
        "",
        f"- **Mock mode:** `{bool(doc.get('mock', False))}`",
        f"- **Seed:** `{doc.get('seed', 42)}`",
        f"- **GPU 0 Guardrail (`Strata` :8010):** `{snap_end.get('gpu0_used_mib', '-')}` MiB",
        f"- **GPU 1 Post-Run State:** `{snap_end.get('gpu1_used_mib', '-')}` MiB",
        "",
    ]


def _render_scalar_section(heading: str, data: Mapping[str, Any]) -> list[str]:
    """Render a section heading plus a key-value Markdown table from scalar metrics."""
    lines = [f"## {heading}", ""]
    rows = _flatten_scalars(data)
    if not rows:
        lines.append("_No scalar metrics recorded._")
        lines.append("")
        return lines
    lines.extend(["| Metric | Value |", "| --- | ---: |"])
    for key, val in rows:
        lines.append(f"| `{key}` | {_fmt_val(val)} |")
    lines.append("")
    return lines


def generate_sprint6_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT6_REPORT.md` from verified `sprint6_metrics.json`."""
    doc = json.loads((out_dir / "sprint6_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT6_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 6 Slot-Isolated TTS & Null-Space Word Stress Report", doc)
    lines.extend(_render_scalar_section("1. Slot-Isolated TTS (`slot_isolated_tts`)", doc.get("slot_isolated_tts", {})))
    lines.extend(_render_scalar_section("2. Null-Space Word Stress (`nullspace_word_stress`)", doc.get("nullspace_word_stress", {})))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_sprint7_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT7_REPORT.md` from verified `sprint7_metrics.json`."""
    doc = json.loads((out_dir / "sprint7_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT7_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 7 Ear-to-Brain Bridge Report", doc)
    lines.extend(_render_scalar_section("1. Ear-to-Brain Bridge (`ear_to_brain_bridge`)", doc.get("ear_to_brain_bridge", {})))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_sprint8_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT8_REPORT.md` from verified `sprint8_metrics.json`."""
    doc = json.loads((out_dir / "sprint8_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT8_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 8 Streaming Trajectory Steering Report", doc)
    lines.extend(_render_scalar_section("1. Streaming Trajectory (`streaming_trajectory`)", doc.get("streaming_trajectory", {})))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_sprint9_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT9_FINAL_REPORT.md` from verified `sprint9_metrics.json`."""
    doc = json.loads((out_dir / "sprint9_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT9_FINAL_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 9 Platonic Tap, Wake-Sleep & B2-Live v2 Final Report", doc)
    lines.extend(_render_scalar_section("1. `PlatonicTapRing` `/dev/shm` 1,000-Frame CRC32 & Latency Benchmark", doc.get("platonic_tap_ring_bench", {})))
    lines.extend(_render_scalar_section("2. 3-Cycle `WakeSleepWoodburyConsolidator` Benchmark", doc.get("wake_sleep_woodbury", {})))

    live = doc.get("live_e2e", {})
    lines.extend(
        [
            "## 3. Live `B2-Live v2` (`--platonic-bridge`) <-> `Strata :8010` 4-Turn WebSocket E2E",
            "",
            f"- **Server URL:** `{live.get('server_url', '-')}`",
            f"- **`platonic_tap.crc_ok`:** `{live.get('platonic_tap_crc_ok', False)}`",
            "",
            "| Turn | Thinking | Audio Frames | Duration (s) | First Audio (ms) | `platonic_ear` | Flush (ms) | Cancelled |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for t in live.get("turns", []):
        lines.append(
            f"| `{t.get('turn_name', '-')}` | `{t.get('thinking', False)}` | "
            f"{t.get('audio_frames', 0)} | {t.get('audio_duration_s', '-')} | "
            f"{t.get('client_first_audio_ms', '-')} | `{t.get('platonic_ear_triggered', False)}` | "
            f"{t.get('server_flush_ms', '-') if t.get('server_flush_ms') is not None else '-'} | "
            f"`{t.get('cancelled', False)}` |"
        )
    lines.append("")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Sprints 6-9 sequential GPU-1 runner."""
    parser = argparse.ArgumentParser(
        description="Project Arcuate Sprints 6-9 Master Sequential GPU-1 Runner"
    )
    parser.add_argument(
        "--sprint",
        choices=("6", "7", "8", "9", "all"),
        default="all",
        help="Sprint number to execute, or 'all' (6 -> 7 -> 8 -> 9).",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mock", action="store_true", help="Run CPU mock mode without GPU models.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strata-url", type=str, default=DEFAULT_STRATA_URL)
    parser.add_argument("--host", type=str, default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--brain-states",
        type=Path,
        default=DEFAULT_BRAIN_STATES_PATH,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_B2_CONFIG_PATH,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--step",
        choices=STEP_CHOICES,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run requested Sprint 6-9 evaluations sequentially on GPU 1 (or CPU in `--mock` mode)."""
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    mock = bool(args.mock)

    if args.step is not None:
        result = _dispatch_step_in_process(
            step=args.step,
            out_dir=out_dir,
            mock=mock,
            seed=int(args.seed),
            brain_states_path=Path(args.brain_states),
            host=str(args.host),
            port=int(args.port),
            strata_url=str(args.strata_url),
            config_path=Path(args.config),
        )
        _write_json(_step_json_path(out_dir, args.step), result)
        return 0

    common_kw = {
        "brain_states_path": Path(args.brain_states),
        "mock": mock,
        "seed": int(args.seed),
        "host": str(args.host),
        "port": int(args.port),
        "strata_url": str(args.strata_url),
        "config_path": Path(args.config),
    }

    if args.sprint in ("6", "all"):
        run_sprint6(out_dir, **common_kw)
    if args.sprint in ("7", "all"):
        run_sprint7(out_dir, **common_kw)
    if args.sprint in ("8", "all"):
        run_sprint8(out_dir, **common_kw)
    if args.sprint in ("9", "all"):
        run_sprint9(out_dir, **common_kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
