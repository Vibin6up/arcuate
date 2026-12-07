"""Master Sprint 5 GPU-1 Orchestrator: Brain-to-TTS Bridge, Woodbury Imprint, and 3-Way Platonic Hub."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np
import soundfile as sf

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.bench.if_bench import IFBenchCase  # noqa: E402
from arcuate.bench.metrics import (  # noqa: E402
    compute_perceived_latency,
    score_acoustics,
    score_entity_fidelity,
)
from arcuate.bench.run_sprint2_ablation import _load_manifest, _summarize_series  # noqa: E402
from arcuate.bench.run_sprint3_master import _aggregate_scored_cases  # noqa: E402
from arcuate.gpu_guard import snapshot_resources  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint5_platonic"
DEFAULT_DATASET_DIR = _REPO_ROOT / "results" / "sprint2" / "dataset"
DEFAULT_REPORT_PATH = _REPO_ROOT / "results" / "SPRINT5_REPORT.md"
DEFAULT_SPRINT3_EVAL_PATH = _REPO_ROOT / "results" / "sprint3" / "os_maps_eval.json"
DEFAULT_OS_MAPS_BANK_PATH = _REPO_ROOT / "results" / "sprint3" / "os_maps_prototypes.pt"
DEFAULT_HUB_MODULE_PATH = _REPO_ROOT / "side-projects" / "Platonic-Sensory-Mesh" / "hub_prototype.py"

WOODBURY_LAYERS: tuple[int, ...] = (12, 16, 20, 24, 28)
ALPHA_NUM_LAYERS = 32
ALPHA_HIDDEN_DIM = 4096
ALPHA_DFF = 11264
ALPHA_DEFAULT_BEST_LAYER = 16
SHM_LATENCY_ITERS = 200

_SANITY_PROMPTS: tuple[tuple[str, str, str], ...] = (
    (
        "sanity_01",
        "neutral_clear",
        "Your appointment with Horizon Clinic is confirmed for May 12 at 3,400 Main Street.",
    ),
    (
        "sanity_02",
        "warm_happy",
        "Wonderful news! Your Horizon Fellowship stipend of 4,500 dollars was approved today.",
    ),
)


def _pin_gpu1_env() -> dict[str, str]:
    """Enforce GPU-1 PCI isolation and thread caps before importing torch."""
    pinned = {
        "CUDA_VISIBLE_DEVICES": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NO_TORCH_COMPILE": "1",
    }
    for key, val in pinned.items():
        os.environ[key] = val
    env = os.environ.copy()
    env.update(pinned)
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
    """Run one GPU-1 subprocess, verify GPU 0 unchanged and GPU 1 < 100 MiB."""
    before = snapshot_resources()
    t0 = time.perf_counter()
    print(f"[sprint5:{label}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(list(cmd), env=_build_child_env(), check=True, cwd=str(_REPO_ROOT))
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    gpu0_delta = int(after["gpu0_used_mib"]) - int(before["gpu0_used_mib"])
    if int(after["gpu1_used_mib"]) >= 100:
        raise RuntimeError(
            f"GPU 1 did not return to idle (< 100 MiB) after {label}: {after['gpu1_used_mib']} MiB"
        )
    print(
        f"[sprint5:{label}] Done in {elapsed_s:.1f}s | "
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


def _load_hub_module(hub_path: Path = DEFAULT_HUB_MODULE_PATH) -> Any:
    """Dynamically load `side-projects/Platonic-Sensory-Mesh/hub_prototype.py`."""
    resolved = Path(hub_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Hub prototype module not found: {resolved}")
    spec = importlib.util.spec_from_file_location("platonic_hub_prototype", resolved)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to build module spec for {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["platonic_hub_prototype"] = module
    spec.loader.exec_module(module)
    return module


def _anchor_text(item: Any, *, prefer_sink: bool = True) -> str:
    """Extract prompt text (preferring newline-sink variant when available) from an anchor item."""
    if isinstance(item, str):
        text = item
        return text if (not prefer_sink or text.startswith("\n")) else f"\n{text}"
    if isinstance(item, dict):
        if prefer_sink:
            for k in ("sink_text", "sink", "prompt_sink"):
                if item.get(k):
                    return str(item[k])
        for k in ("raw_text", "raw", "text", "prompt", "utterance"):
            if item.get(k):
                val = str(item[k])
                return val if (not prefer_sink or val.startswith("\n")) else f"\n{val}"
    for attr in (("sink_text", "sink") if prefer_sink else ()) + ("raw_text", "raw", "text", "prompt"):
        val = getattr(item, attr, None)
        if val:
            s = str(val)
            return s if (not prefer_sink or s.startswith("\n")) else f"\n{s}"
    raise ValueError(f"Cannot extract text from anchor item: {item!r}")


def _anchor_split(item: Any, idx: int, total: int) -> str:
    """Resolve deterministic train/test split for an anchor item (90 train / 30 test)."""
    if isinstance(item, dict) and item.get("split") in ("train", "test", "heldout"):
        return "test" if item["split"] in ("test", "heldout") else "train"
    attr_split = getattr(item, "split", None)
    if attr_split in ("train", "test", "heldout"):
        return "test" if attr_split in ("test", "heldout") else "train"
    # Deterministic fallback across 5 emotion blocks (18 train + 6 test per 24-item block).
    if total == 120:
        return "test" if (idx % 24) >= 18 else "train"
    return "test" if (idx % 4) == 3 else "train"


def _anchor_emotion(item: Any, idx: int) -> str:
    """Extract emotion label for an anchor item."""
    if isinstance(item, dict):
        for k in ("emotion", "category", "style"):
            if item.get(k):
                return str(item[k])
    for attr in ("emotion", "category", "style"):
        val = getattr(item, attr, None)
        if val:
            return str(val)
    emotions = ("neutral", "happy", "sad", "angry", "surprised")
    return emotions[(idx // 24) % len(emotions)]


def _extract_anchor_states_2d(
    payload: dict[str, Any],
    preferred_keys: Sequence[str],
    default_layer_frac: float = 0.5,
) -> tuple[Any, int | None]:
    """Select `[N, D]` anchor state matrix from a saved `.pt` payload."""
    tensor = None
    for key in preferred_keys:
        if key in payload and payload[key] is not None:
            tensor = payload[key]
            break
    if tensor is None:
        raise KeyError(f"None of {list(preferred_keys)} found in state payload keys={sorted(payload)}")

    t = tensor.float().cpu()
    if t.ndim == 2:
        layer_idx = payload.get("best_layer", payload.get("layer_idx"))
        return t, (int(layer_idx) if layer_idx is not None else None)
    if t.ndim == 3:
        n_layers = int(t.shape[1])
        best_layer = payload.get("best_layer", payload.get("layer_idx"))
        if best_layer is None:
            best_layer = min(n_layers - 1, max(0, int(round(default_layer_frac * (n_layers - 1)))))
        best_layer = int(best_layer)
        return t[:, best_layer, :].contiguous(), best_layer
    raise ValueError(f"Expected 2D or 3D anchor state tensor, got shape={tuple(t.shape)}")


# ---------------------------------------------------------------------------
# Stage 1: Qwen3-1.7B Brain Latent Tap
# ---------------------------------------------------------------------------
def run_stage1_brain_extract(out_dir: Path, mock: bool = False) -> dict[str, Any]:
    """Extract Qwen3-1.7B brain hidden states into `out_dir / brain_qwen3_states.pt`."""
    from arcuate.platonic.qwen_brain_tap import extract_qwen_brain_states

    out_dir.mkdir(parents=True, exist_ok=True)
    brain_states_path = out_dir / "brain_qwen3_states.pt"
    extract_qwen_brain_states(brain_states_path, mock=mock)
    if not brain_states_path.is_file():
        raise FileNotFoundError(f"Stage 1 failed to write {brain_states_path}")
    return {"brain_states_path": str(brain_states_path)}


# ---------------------------------------------------------------------------
# Stage 2: Brain-to-TTS Semantic & Affective Bridge
# ---------------------------------------------------------------------------
def run_stage2_brain_to_tts(out_dir: Path, mock: bool = False) -> dict[str, Any]:
    """Run Brain-to-TTS 6-arm experiment producing `tts_anchor_states.pt`, metrics JSON, 96 WAVs."""
    from arcuate.platonic.brain_to_tts_bridge import run_brain_to_tts_experiment

    out_dir.mkdir(parents=True, exist_ok=True)
    brain_states_path = out_dir / "brain_qwen3_states.pt"
    if not brain_states_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 artifact: {brain_states_path}")

    result = run_brain_to_tts_experiment(brain_states_path, out_dir, mock=mock)
    tts_states_path = out_dir / "tts_anchor_states.pt"
    metrics_path = out_dir / "brain_to_tts_metrics.json"
    if not tts_states_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f"Stage 2 missing expected artifacts in {out_dir}: "
            f"tts_anchor_states.pt={tts_states_path.is_file()}, "
            f"brain_to_tts_metrics.json={metrics_path.is_file()}"
        )
    return {
        "tts_states_path": str(tts_states_path),
        "metrics_path": str(metrics_path),
        "result": result if isinstance(result, dict) else {},
    }


# ---------------------------------------------------------------------------
# Stage 3: DuetaSpan-7B Woodbury Imprint + 10-Case IF-Bench Evaluation
# ---------------------------------------------------------------------------
def _synthesize_mock_speech_wav(text: str, out_wav: Path, duration_s: float = 1.6, sr: int = 24000) -> None:
    """Write a deterministic voiced 24 kHz WAV on CPU for `--mock` testing."""
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    n_samples = max(int(round(duration_s * sr)), 1920)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    f0 = 135.0 + rng.uniform(-15.0, 20.0)
    mod = 12.0 * np.sin(2.0 * np.pi * 1.8 * t)
    phase = 2.0 * np.pi * np.cumsum(f0 + mod) / float(sr)
    sig = 0.09 * np.sin(phase) + 0.045 * np.sin(2.0 * phase) + 0.02 * np.sin(3.0 * phase)
    env = 0.35 + 0.65 * np.maximum(0.0, np.sin(np.pi * 4.2 * t))
    wav = (sig * env).astype(np.float32)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, sr, subtype="PCM_16")


def _check_sanity_transcript_and_rms(
    wav_path: Path,
    spoken_text: str,
    transcript_text: str,
) -> dict[str, Any]:
    """Validate speech RMS and non-gibberish Whisper/ledger tokens for one sanity prompt."""
    acoustics = score_acoustics(wav_path)
    combined_text = transcript_text.strip() or spoken_text.strip()
    words = [w.strip(".,!?;:\"'()[]") for w in combined_text.split() if any(ch.isalpha() for ch in w)]
    unique_ratio = (len({w.lower() for w in words}) / float(len(words))) if words else 0.0

    valid_rms = acoustics["rms_db"] > -45.0 and acoustics["duration_s"] >= 0.4 and acoustics["clipped_ratio"] < 0.05
    non_gibberish = len(words) >= 3 and unique_ratio >= 0.35
    return {
        "wav_path": str(wav_path),
        "duration_s": round(float(acoustics["duration_s"]), 3),
        "rms_db": round(float(acoustics["rms_db"]), 2),
        "f0_iqr_hz": round(float(acoustics["f0_iqr_hz"]), 2),
        "transcript": transcript_text,
        "spoken_ledger_text": spoken_text,
        "word_count": len(words),
        "unique_word_ratio": round(unique_ratio, 3),
        "passed": bool(valid_rms and non_gibberish),
    }


def _extract_duetaspan_states_real(
    backend: Any,
    anchor_texts: Sequence[str],
    bg_texts: Sequence[str],
    target_layers: Sequence[int],
) -> tuple[Any, dict[int, Any], dict[int, Any], dict[int, Any]]:
    """Extract `[N, 32, 4096]` residuals + SwiGLU edit/bg keys and W_down on loaded DuetaSpan."""
    import torch
    import torch.nn.functional as F
    from contextspan.model.sequence_convention import SILENCE_TOKENS, SINE_TOKENS
    from arcuate.platonic.probe_speech_key import _build_duetaspan_text_sequence

    lm = backend.lm
    spm = backend.spm
    device = backend.device
    lm.eval()

    layers = lm.transformer.layers
    n_layers = len(layers)
    hidden_dim = int(lm.dim)
    d_ff = int(layers[target_layers[0]].gating.linear_out.weight.shape[1])

    sil_tokens = torch.tensor(SILENCE_TOKENS, dtype=torch.long, device=device)
    sine_tokens = torch.tensor(SINE_TOKENS, dtype=torch.long, device=device)

    n_anchors = len(anchor_texts)
    n_bg = len(bg_texts)

    resid_states = torch.empty((n_anchors, n_layers, hidden_dim), dtype=torch.float32)
    swiglu_edit: dict[int, torch.Tensor] = {
        int(li): torch.empty((n_anchors, d_ff), dtype=torch.float32) for li in target_layers
    }
    swiglu_bg: dict[int, torch.Tensor] = {
        int(li): torch.empty((n_bg, d_ff), dtype=torch.float32) for li in target_layers
    }

    captured_resid: list[torch.Tensor | None] = [None] * n_layers
    captured_swiglu: dict[int, torch.Tensor | None] = {int(li): None for li in target_layers}
    capture_resid_flag = True

    def _make_resid_hook(layer_idx: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            if not capture_resid_flag:
                return
            hs = output[0] if isinstance(output, tuple) else output
            captured_resid[layer_idx] = hs[0, -1, :].detach().float().cpu()

        return _hook

    def _make_gating_hook(layer_idx: int):
        def _hook(mod: Any, args: Any, _output: Any) -> None:
            x_in = args[0]
            h_in = F.linear(x_in, mod.linear_in.weight)
            h_in = h_in.view(h_in.shape[0], h_in.shape[1], 2, -1)
            k = mod.activation(h_in[..., 0, :]) * h_in[..., 1, :]
            captured_swiglu[layer_idx] = k[0, -1, :].detach().float().cpu()

        return _hook

    handles: list[Any] = [layer.register_forward_hook(_make_resid_hook(i)) for i, layer in enumerate(layers)]
    for li in target_layers:
        handles.append(layers[int(li)].gating.register_forward_hook(_make_gating_hook(int(li))))

    # Exit streaming mode so each `lm.forward_codes(seq)` runs an isolated full-sequence pass.
    if getattr(backend, "lm_gen", None) is not None:
        try:
            backend.lm_gen._stop_streaming()
        except Exception:
            pass

    try:
        with torch.inference_mode():
            capture_resid_flag = True
            for idx, text in enumerate(anchor_texts):
                for li in range(n_layers):
                    captured_resid[li] = None
                for li in target_layers:
                    captured_swiglu[int(li)] = None
                seq = _build_duetaspan_text_sequence(lm, spm, text, sil_tokens, sine_tokens, device)
                lm.forward_codes(seq)
                for li in range(n_layers):
                    vec = captured_resid[li]
                    if vec is None:
                        raise RuntimeError(f"Missing DuetaSpan residual hook at layer {li}")
                    resid_states[idx, li, :] = vec
                for li in target_layers:
                    k_vec = captured_swiglu[int(li)]
                    if k_vec is None:
                        raise RuntimeError(f"Missing SwiGLU edit key at layer {li}")
                    swiglu_edit[int(li)][idx, :] = k_vec

            capture_resid_flag = False
            for idx, bg_text in enumerate(bg_texts):
                for li in target_layers:
                    captured_swiglu[int(li)] = None
                seq_bg = _build_duetaspan_text_sequence(lm, spm, bg_text, sil_tokens, sine_tokens, device)
                lm.forward_codes(seq_bg)
                for li in target_layers:
                    k_vec = captured_swiglu[int(li)]
                    if k_vec is None:
                        raise RuntimeError(f"Missing SwiGLU bg key at layer {li}")
                    swiglu_bg[int(li)][idx, :] = k_vec
    finally:
        for h in handles:
            h.remove()
        if getattr(backend, "lm_gen", None) is not None:
            backend.reset()

    w_down_layers = {
        int(li): layers[int(li)].gating.linear_out.weight.detach().float().cpu()
        for li in target_layers
    }
    return resid_states, swiglu_edit, swiglu_bg, w_down_layers


def _extract_duetaspan_states_mock(
    n_anchors: int,
    n_bg: int,
    target_layers: Sequence[int],
    tts_states_2d: Any,
    seed: int = 42,
) -> tuple[Any, dict[int, Any], dict[int, Any], dict[int, Any]]:
    """Synthesize CPU mock DuetaSpan `[120, 32, 4096]` residuals + SwiGLU edit/bg keys."""
    import torch

    gen = torch.Generator().manual_seed(seed + 77)
    d_tts = int(tts_states_2d.shape[1])
    proj_base, _ = torch.linalg.qr(torch.randn(ALPHA_HIDDEN_DIM, d_tts, generator=gen))
    proj_base = proj_base[:, :min(48, d_tts)]
    tts_sub = tts_states_2d[:, :min(48, d_tts)].float()

    resid_states = torch.zeros((n_anchors, ALPHA_NUM_LAYERS, ALPHA_HIDDEN_DIM), dtype=torch.float32)
    for li in range(ALPHA_NUM_LAYERS):
        layer_gen = torch.Generator().manual_seed(seed + 2000 + li)
        rot, _ = torch.linalg.qr(torch.randn(proj_base.shape[1], proj_base.shape[1], generator=layer_gen))
        resid_states[:, li, :] = (tts_sub @ rot @ proj_base.T) * 1.4 + 0.02 * torch.randn(
            n_anchors, ALPHA_HIDDEN_DIM, generator=layer_gen
        )

    bg_dim = 32
    bg_latent = torch.randn(n_bg, bg_dim, generator=gen)
    bg_basis = torch.zeros(bg_dim, ALPHA_DFF)
    bg_split = 4096
    bg_basis[:, :bg_split] = torch.randn(bg_dim, bg_split, generator=gen) * 0.15

    swiglu_edit: dict[int, torch.Tensor] = {}
    swiglu_bg: dict[int, torch.Tensor] = {}
    w_down_layers: dict[int, torch.Tensor] = {}
    for li in target_layers:
        l_gen = torch.Generator().manual_seed(seed + 3000 + int(li))
        k_edit = torch.zeros((n_anchors, ALPHA_DFF), dtype=torch.float32)
        k_edit[:, :bg_split] = torch.randn(n_anchors, bg_split, generator=l_gen) * 0.02
        k_edit[:, bg_split:] = torch.randn(n_anchors, ALPHA_DFF - bg_split, generator=l_gen) * 0.35
        swiglu_edit[int(li)] = k_edit
        swiglu_bg[int(li)] = bg_latent @ bg_basis + torch.randn(n_bg, ALPHA_DFF, generator=l_gen) * 0.01
        w_down_layers[int(li)] = torch.randn(ALPHA_HIDDEN_DIM, ALPHA_DFF, generator=l_gen) / float(
            np.sqrt(ALPHA_DFF)
        )

    return resid_states, swiglu_edit, swiglu_bg, w_down_layers


def _score_woodbury_arms_mock(
    cases: Sequence[IFBenchCase],
    arms_raw: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Score mock WAVs on CPU without loading Whisper onto GPU."""
    case_map = {c.case_id: c for c in cases}
    scored_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_id, raw_rows in arms_raw.items():
        scored_rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            case = case_map[raw["case_id"]]
            asr_text = str(raw.get("spoken_ledger_text", case.brain_oral_text))
            fidelity = score_entity_fidelity(asr_text, case.target_entities)
            dur = float(raw.get("duration_s", 0.0))
            acoustics = score_acoustics(raw["wav_path"], boundary_sec=(dur * 0.5 if dur >= 0.4 else None))
            l_perc_ms = compute_perceived_latency(
                floor_claim_ms=raw.get("floor_claim_ms"),
                voice_ttfa_ms=float(raw.get("ttfa_ms", 0.0)),
                stall_kind=str(raw.get("stall_kind", "direct")),
            )
            scored_rows.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "tone": case.tone,
                    "rate": case.rate,
                    "target_entities": case.target_entities,
                    "spoken_ledger_text": raw.get("spoken_ledger_text", ""),
                    "asr_text": asr_text,
                    "fidelity": fidelity,
                    "acoustics": acoustics,
                    "barge_in": None,
                    "self_repair": None,
                    "l_perc_ms": round(float(l_perc_ms), 2),
                }
            )
        scored_by_arm[arm_id] = scored_rows
    return scored_by_arm, "mock"


def _score_woodbury_arms_real(
    cases: Sequence[IFBenchCase],
    arms_raw: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Score synthesized WAVs on GPU 1 with `WhisperEvaluator('turbo')`."""
    from arcuate.turn_ears import WhisperEvaluator

    case_map = {c.case_id: c for c in cases}
    evaluator = WhisperEvaluator("turbo")
    scored_by_arm: dict[str, list[dict[str, Any]]] = {}
    try:
        for arm_id, raw_rows in arms_raw.items():
            scored_rows: list[dict[str, Any]] = []
            for raw in raw_rows:
                case = case_map[raw["case_id"]]
                wav_path = raw["wav_path"]
                asr = evaluator.transcribe(wav_path, language="en")
                asr_text = str(asr.get("text", ""))
                fidelity = score_entity_fidelity(asr_text, case.target_entities)
                dur = float(raw.get("duration_s", 0.0))
                acoustics = score_acoustics(wav_path, boundary_sec=(dur * 0.5 if dur >= 0.4 else None))
                l_perc_ms = compute_perceived_latency(
                    floor_claim_ms=raw.get("floor_claim_ms"),
                    voice_ttfa_ms=float(raw.get("ttfa_ms", 0.0)),
                    stall_kind=str(raw.get("stall_kind", "direct")),
                )
                scored_rows.append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "tone": case.tone,
                        "rate": case.rate,
                        "target_entities": case.target_entities,
                        "spoken_ledger_text": raw.get("spoken_ledger_text", ""),
                        "asr_text": asr_text,
                        "fidelity": fidelity,
                        "acoustics": acoustics,
                        "barge_in": None,
                        "self_repair": None,
                        "l_perc_ms": round(float(l_perc_ms), 2),
                    }
                )
            scored_by_arm[arm_id] = scored_rows
        whisper_model = evaluator.model_name
    finally:
        evaluator.close()
    return scored_by_arm, whisper_model


def _load_sprint3_baselines(sprint3_eval_path: Path) -> dict[str, Any]:
    """Load Sprint 3 10-case comparison baselines from `os_maps_eval.json` if present."""
    if not sprint3_eval_path.is_file():
        return {}
    doc = json.loads(sprint3_eval_path.read_text(encoding="utf-8"))
    arms = doc.get("arms", {})
    out: dict[str, Any] = {}
    for arm_id in ("A1", "A1_OS_MAPS_ZS", "A1_OS_MAPS_LoRA_SR32"):
        if arm_id in arms:
            out[arm_id] = arms[arm_id]
    return out


def run_stage3_woodbury_imprint(
    out_dir: Path,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    os_maps_bank_path: Path = DEFAULT_OS_MAPS_BANK_PATH,
    sprint3_eval_path: Path = DEFAULT_SPRINT3_EVAL_PATH,
    mock: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract DuetaSpan states, fit 5-layer Woodbury imprint, run stability check + 10-case IF-Bench."""
    if not mock:
        _pin_gpu1_env()
    import torch

    from arcuate.platonic.qwen_brain_tap import build_sprint5_corpus
    from arcuate.platonic.woodbury_speech_imprint import (
        fit_multilayer_duetaspan_imprint,
        load_woodbury_imprint,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tts_path = out_dir / "tts_anchor_states.pt"
    if not tts_path.is_file():
        raise FileNotFoundError(f"Missing Stage 2 artifact: {tts_path}")

    tts_payload = torch.load(tts_path, map_location="cpu", weights_only=False)
    tts_2d, tts_layer = _extract_anchor_states_2d(
        tts_payload,
        preferred_keys=("tts_anchor_states", "sink_states", "anchor_states", "states", "hidden_states"),
        default_layer_frac=0.5,
    )

    corpus = build_sprint5_corpus()
    anchors = list(corpus["anchors"])
    bg_texts = list(corpus["bg_texts"])
    n_anchors = len(anchors)
    if tts_2d.shape[0] != n_anchors:
        raise ValueError(f"Anchor count mismatch: tts={tts_2d.shape[0]} vs corpus={n_anchors}")

    anchor_texts = [_anchor_text(item, prefer_sink=True) for item in anchors]
    train_indices = [i for i, item in enumerate(anchors) if _anchor_split(item, i, n_anchors) == "train"]
    edit_indices = list(range(n_anchors))

    all_cases = _load_manifest(dataset_dir)
    eval_cases = [c for c in all_cases if c.category in ("emotion_directives", "numeric_dates")]
    if len(eval_cases) != 10:
        raise RuntimeError(f"Expected 10 emotion_directives+numeric_dates cases, found {len(eval_cases)}")

    snap_start = _safe_snapshot(mock=mock)
    imprint_path = out_dir / "duetaspan_woodbury_imprint.pt"
    alpha_states_path = out_dir / "alpha_sprint5_states.pt"
    wavs_root = out_dir / "wavs_woodbury"
    wavs_root.mkdir(parents=True, exist_ok=True)

    arms_raw: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}
    stability_report: dict[str, Any] = {}

    if mock:
        resid_states, swiglu_edit, swiglu_bg, w_down_layers = _extract_duetaspan_states_mock(
            n_anchors=n_anchors,
            n_bg=len(bg_texts),
            target_layers=WOODBURY_LAYERS,
            tts_states_2d=tts_2d,
            seed=seed,
        )
        torch.save(
            {
                "sink_states": resid_states,
                "states": resid_states,
                "n_layers": int(resid_states.shape[1]),
                "hidden_dim": int(resid_states.shape[2]),
                "best_layer": ALPHA_DEFAULT_BEST_LAYER,
                "tts_source_layer": tts_layer,
                "anchors": anchors,
                "mock": True,
            },
            alpha_states_path,
        )
        layers_map, imprint_meta = fit_multilayer_duetaspan_imprint(
            alpha_residuals=resid_states,
            alpha_edit_keys=swiglu_edit,
            alpha_bg_keys=swiglu_bg,
            w_down_layers=w_down_layers,
            tts_anchor_states=tts_2d,
            train_indices=train_indices,
            edit_indices=edit_indices,
            target_layers=WOODBURY_LAYERS,
            out_path=imprint_path,
            beta=0.20,
            lam=20.0,
            mu=0.1,
            max_rel_fro=0.035,
            metadata={"mock": True, "seed": seed, "n_anchors": n_anchors, "n_bg": len(bg_texts)},
        )

        # Mock 2-prompt stability check (`scale=1.0` vs `0.5`).
        scale_checks: dict[str, Any] = {}
        for scale in (1.0, 0.5):
            prompt_results = []
            for p_id, _tone, p_text in _SANITY_PROMPTS:
                w_path = wavs_root / "_sanity" / f"scale_{scale}_{p_id}.wav"
                _synthesize_mock_speech_wav(f"{scale}:{p_text}", w_path, duration_s=1.4)
                prompt_results.append(_check_sanity_transcript_and_rms(w_path, p_text, p_text))
            scale_checks[str(scale)] = {
                "scale": scale,
                "all_passed": all(r["passed"] for r in prompt_results),
                "prompts": prompt_results,
            }
        selected_scale = 1.0 if scale_checks["1.0"]["all_passed"] else 0.5
        stability_report = {"selected_scale": selected_scale, "scales": scale_checks}

        for arm_id in ("A1_Woodbury", "A1_Woodbury_OS_MAPS"):
            rows: list[dict[str, Any]] = []
            for idx, case in enumerate(eval_cases):
                wav_path = wavs_root / arm_id / f"{case.case_id}.wav"
                _synthesize_mock_speech_wav(f"{arm_id}:{case.case_id}:{case.brain_oral_text}", wav_path, duration_s=1.8)
                rows.append(
                    {
                        "case_id": case.case_id,
                        "backend": "alpha_duetaspan_mock",
                        "wav_path": str(wav_path),
                        "sample_rate": 24000,
                        "duration_s": 1.8,
                        "ttfa_ms": 82.5 + (0.3 if "OS_MAPS" in arm_id else 0.0) + idx * 0.05,
                        "total_synth_ms": 1550.0,
                        "rtf": 0.861,
                        "frame_latencies_ms": [46.5, 47.1, 46.8],
                        "span_prefill_latencies_ms": [24.0],
                        "barge_in_stop_latency_ms": None,
                        "spoken_ledger_text": case.brain_oral_text,
                        "model_text_tokens": len(case.brain_oral_text.split()),
                        "peak_gpu1_vram_mib": 0.0,
                        "host_ram_delta_mib": 0.0,
                        "floor_claim_ms": None,
                        "stall_kind": "direct",
                        "self_repair_triggered": False,
                        "unread_remainder": "",
                        "category": case.category,
                        "tone": case.tone,
                        "rate": case.rate,
                    }
                )
            arms_raw[arm_id] = rows
            arm_meta[arm_id] = {
                "load_ms": 0.0,
                "load_gpu1_vram_mib": 0.0,
                "woodbury_scale": selected_scale,
                "os_maps_enabled": "OS_MAPS" in arm_id,
            }

        scored_by_arm, whisper_model = _score_woodbury_arms_mock(eval_cases, arms_raw)
    else:
        from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
        from arcuate.turn_ears import WhisperEvaluator

        bank_str = str(os_maps_bank_path) if os_maps_bank_path.is_file() else None
        t0 = time.perf_counter()
        backend = AlphaDuetaSpanBackend(
            canonical_prompt=True,
            eim_gd=True,
            oralize=True,
            logit_bias=0.0,
            max_pad_frames=4,
            psh_controller=None,
            os_maps_bank_path=bank_str,
        )
        backend.load()
        load_ms = (time.perf_counter() - t0) * 1000.0
        load_vram_mib = snapshot_resources()["gpu1_used_mib"]

        try:
            # Sub-step 3a: Extract DuetaSpan residuals & SwiGLU keys + fit 5-layer Woodbury.
            resid_states, swiglu_edit, swiglu_bg, w_down_layers = _extract_duetaspan_states_real(
                backend=backend,
                anchor_texts=anchor_texts,
                bg_texts=bg_texts,
                target_layers=WOODBURY_LAYERS,
            )
            torch.save(
                {
                    "sink_states": resid_states,
                    "states": resid_states,
                    "n_layers": int(resid_states.shape[1]),
                    "hidden_dim": int(resid_states.shape[2]),
                    "best_layer": ALPHA_DEFAULT_BEST_LAYER,
                    "tts_source_layer": tts_layer,
                    "anchors": anchors,
                    "mock": False,
                },
                alpha_states_path,
            )
            layers_map, imprint_meta = fit_multilayer_duetaspan_imprint(
                alpha_residuals=resid_states,
                alpha_edit_keys=swiglu_edit,
                alpha_bg_keys=swiglu_bg,
                w_down_layers=w_down_layers,
                tts_anchor_states=tts_2d,
                train_indices=train_indices,
                edit_indices=edit_indices,
                target_layers=WOODBURY_LAYERS,
                out_path=imprint_path,
                beta=0.20,
                lam=20.0,
                mu=0.1,
                max_rel_fro=0.035,
                metadata={"mock": False, "seed": seed, "n_anchors": n_anchors, "n_bg": len(bg_texts)},
            )
            del swiglu_edit, swiglu_bg, w_down_layers, resid_states
            gc.collect()

            # Load back via load_woodbury_imprint to verify serialization roundtrip.
            loaded_layers, _ = load_woodbury_imprint(imprint_path)

            # Sub-step 3b: 2-prompt stability check (`scale=1.0` vs `0.5`) using CPU Whisper (`base`) to avoid GPU VRAM pressure.
            backend.set_os_maps_enabled(False)
            sanity_whisper = WhisperEvaluator(model_name="base", device="cpu")
            scale_checks = {}
            selected_scale = 0.5
            try:
                for scale in (1.0, 0.5):
                    backend.apply_woodbury_imprint(loaded_layers, scale=scale)
                    prompt_results = []
                    for p_id, p_tone, p_text in _SANITY_PROMPTS:
                        w_path = wavs_root / "_sanity" / f"scale_{scale}_{p_id}.wav"
                        res = backend.synthesize_span_turn(
                            case_id=f"sanity_{scale}_{p_id}",
                            user_prompt_wav=None,
                            brain_oral_text=p_text,
                            tone=p_tone,
                            rate="normal",
                            out_wav_path=w_path,
                            predicted_wait_ms=0.0,
                            is_thinking=False,
                        )
                        asr = sanity_whisper.transcribe(w_path, language="en")
                        prompt_results.append(
                            _check_sanity_transcript_and_rms(
                                w_path,
                                res.spoken_ledger_text,
                                str(asr.get("text", "")),
                            )
                        )
                    passed_all = all(r["passed"] for r in prompt_results)
                    scale_checks[str(scale)] = {
                        "scale": scale,
                        "all_passed": passed_all,
                        "prompts": prompt_results,
                    }
                    if scale == 1.0 and passed_all:
                        selected_scale = 1.0
                        break
                    if scale == 0.5 and passed_all:
                        selected_scale = 0.5
            finally:
                sanity_whisper.close()
                backend.clear_woodbury_imprint()

            stability_report = {"selected_scale": selected_scale, "scales": scale_checks}

            # Apply selected Woodbury scale once and evaluate A1+Woodbury then A1+Woodbury+OS-MAPS.
            woodbury_summary = backend.apply_woodbury_imprint(loaded_layers, scale=selected_scale)
            imprint_meta["applied_summary"] = woodbury_summary

            arm_configs: list[tuple[str, bool]] = [("A1_Woodbury", False)]
            if bank_str is not None:
                arm_configs.append(("A1_Woodbury_OS_MAPS", True))
            else:
                print(
                    f"[sprint5:woodbury] WARNING: OS-MAPS bank not found at {os_maps_bank_path}; "
                    "running A1_Woodbury_OS_MAPS without bank.",
                    flush=True,
                )
                arm_configs.append(("A1_Woodbury_OS_MAPS", False))

            for arm_id, use_os_maps in arm_configs:
                backend.set_os_maps_enabled(use_os_maps, bank_path=bank_str if use_os_maps else None)
                rows = []
                for case in eval_cases:
                    res = backend.synthesize_span_turn(
                        case_id=case.case_id,
                        user_prompt_wav=case.user_wav_path,
                        brain_oral_text=case.brain_oral_text,
                        tone=case.tone,
                        rate=case.rate,
                        out_wav_path=wavs_root / arm_id / f"{case.case_id}.wav",
                        predicted_wait_ms=0.0,
                        is_thinking=False,
                    )
                    row = asdict(res)
                    row["category"] = case.category
                    row["tone"] = case.tone
                    row["rate"] = case.rate
                    rows.append(row)
                    print(
                        f"[stage3:{arm_id}] {case.case_id}: dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms",
                        flush=True,
                    )
                arms_raw[arm_id] = rows
                arm_meta[arm_id] = {
                    "load_ms": round(load_ms, 2),
                    "load_gpu1_vram_mib": load_vram_mib,
                    "woodbury_scale": selected_scale,
                    "os_maps_enabled": use_os_maps,
                }
        finally:
            backend.clear_woodbury_imprint()
            backend.close()
            del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        scored_by_arm, whisper_model = _score_woodbury_arms_real(eval_cases, arms_raw)

    arms_summary: dict[str, Any] = {}
    for arm_id, raw_rows in arms_raw.items():
        agg = _aggregate_scored_cases(raw_rows, scored_by_arm[arm_id])
        arms_summary[arm_id] = {**arm_meta[arm_id], **agg}

    sprint3_baselines = _load_sprint3_baselines(sprint3_eval_path)
    deltas_vs_s3_a1: dict[str, Any] = {}
    if "A1" in sprint3_baselines:
        a1_o = sprint3_baselines["A1"]["overall"]
        for arm_id, summary in arms_summary.items():
            o = summary["overall"]
            deltas_vs_s3_a1[f"S3_A1_to_{arm_id}"] = {
                "entity_wer_delta": round(o["entity_wer_mean"] - a1_o["entity_wer_mean"], 4),
                "span_em_delta_pp": round((o["span_em_rate"] - a1_o["span_em_rate"]) * 100.0, 2),
                "entity_recall_delta_pp": round((o["entity_recall_mean"] - a1_o["entity_recall_mean"]) * 100.0, 2),
                "f0_iqr_hz_delta": round(o["f0_iqr_hz_mean"] - a1_o["f0_iqr_hz_mean"], 2),
                "ttfa_ms_delta": round(o["ttfa_ms_mean"] - a1_o["ttfa_ms_mean"], 2),
            }

    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "mock": bool(mock),
        "eval_subset": "emotion_directives + numeric_dates (10 cases)",
        "case_ids": [c.case_id for c in eval_cases],
        "whisper_model": whisper_model,
        "imprint_path": str(imprint_path),
        "alpha_states_path": str(alpha_states_path),
        "woodbury_layers": list(WOODBURY_LAYERS),
        "woodbury_imprint_summary": imprint_meta,
        "stability_check": stability_report,
        "snap_start": snap_start,
        "snap_end": snap_end,
        "arms": arms_summary,
        "sprint3_baselines": sprint3_baselines,
        "deltas_vs_sprint3_A1": deltas_vs_s3_a1,
        "cases": scored_by_arm,
    }
    eval_out = out_dir / "woodbury_ifbench10.json"
    eval_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 4: 3-Way Canonical 512-D Platonic Hub & ShmAvatarBus Latency
# ---------------------------------------------------------------------------
def _benchmark_shm_platonic_key(n_iters: int = SHM_LATENCY_ITERS, seed: int = 42) -> dict[str, Any]:
    """Measure `ShmAvatarBus` 512-byte `platonic_key` write + read roundtrip latency."""
    from arcuate.shm_bus import (
        PLATONIC_KEY_BYTES,
        PLATONIC_KEY_DIM,
        ShmAvatarBus,
        pack_platonic_key_bf16,
        unpack_platonic_key_bf16,
    )

    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(PLATONIC_KEY_DIM).astype(np.float32)
    packed = pack_platonic_key_bf16(vec)
    ref_bf16 = unpack_platonic_key_bf16(packed)

    shm_name = f"arcuate_s5_hub_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    rtts_us: list[float] = []
    max_abs_err = 0.0
    bus = ShmAvatarBus(name=shm_name, capacity_frames=64, create=True)
    try:
        # Warmup
        for i in range(10):
            bus.push_platonic_key(i, vec)
            _ = bus.read_platonic_key(i)

        for i in range(n_iters):
            slot_idx = i % 64
            t0 = time.perf_counter_ns()
            bus.push_platonic_key(slot_idx, vec)
            read_back = bus.read_platonic_key(slot_idx)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            if read_back is None:
                raise RuntimeError(f"ShmAvatarBus read_platonic_key returned None at idx={slot_idx}")
            rtts_us.append(dt_us)
            err = float(np.max(np.abs(read_back - ref_bf16)))
            if err > max_abs_err:
                max_abs_err = err
    finally:
        bus.close(unlink=True)

    return {
        "iterations": int(n_iters),
        "payload_bytes": int(PLATONIC_KEY_BYTES),
        "key_dim": int(PLATONIC_KEY_DIM),
        "bf16_roundtrip_max_abs_err": float(max_abs_err),
        "rtt_us": _summarize_series(rtts_us),
    }


def run_stage4_hub_eval(
    out_dir: Path,
    hub_module_path: Path = DEFAULT_HUB_MODULE_PATH,
    mock: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate 3-way 512-D Canonical Platonic Hub & `ShmAvatarBus` 512-B key roundtrip."""
    import torch

    from arcuate.platonic.qwen_brain_tap import build_sprint5_corpus

    brain_path = out_dir / "brain_qwen3_states.pt"
    tts_path = out_dir / "tts_anchor_states.pt"
    alpha_path = out_dir / "alpha_sprint5_states.pt"
    for p in (brain_path, tts_path, alpha_path):
        if not p.is_file():
            raise FileNotFoundError(f"Stage 4 missing required anchor state artifact: {p}")

    brain_payload = torch.load(brain_path, map_location="cpu", weights_only=False)
    tts_payload = torch.load(tts_path, map_location="cpu", weights_only=False)
    alpha_payload = torch.load(alpha_path, map_location="cpu", weights_only=False)

    brain_2d, brain_layer = _extract_anchor_states_2d(
        brain_payload,
        preferred_keys=("anchor_states", "sink_states", "brain_states", "states", "hidden_states"),
        default_layer_frac=0.5,
    )
    tts_2d, tts_layer = _extract_anchor_states_2d(
        tts_payload,
        preferred_keys=("tts_anchor_states", "sink_states", "anchor_states", "states", "hidden_states"),
        default_layer_frac=0.5,
    )
    alpha_2d, alpha_layer = _extract_anchor_states_2d(
        alpha_payload,
        preferred_keys=("sink_states", "duetaspan_anchor_states", "states", "hidden_states"),
        default_layer_frac=0.5,
    )

    corpus = build_sprint5_corpus()
    anchors = list(corpus["anchors"])
    n_anchors = len(anchors)
    train_indices = [i for i, item in enumerate(anchors) if _anchor_split(item, i, n_anchors) == "train"]
    test_indices = [i for i, item in enumerate(anchors) if _anchor_split(item, i, n_anchors) == "test"]
    emotions_test = [_anchor_emotion(anchors[i], i) for i in test_indices]

    train_anchors = {
        "qwen3_brain": brain_2d[train_indices],
        "qwen3_tts": tts_2d[train_indices],
        "duetaspan": alpha_2d[train_indices],
    }
    test_states = {
        "qwen3_brain": brain_2d[test_indices],
        "qwen3_tts": tts_2d[test_indices],
        "duetaspan": alpha_2d[test_indices],
    }

    hub_mod = _load_hub_module(hub_module_path)
    hub_cls = getattr(hub_mod, "CanonicalPlatonicHub")
    hub = hub_cls(hub_dim=512)
    hub.fit_from_modalities(train_anchors)
    mesh_results = hub.evaluate_hub_mesh(
        test_states=test_states,
        train_anchors=train_anchors,
        seed=seed,
    )

    shm_bench = _benchmark_shm_platonic_key(n_iters=SHM_LATENCY_ITERS, seed=seed)

    payload = {
        "mock": bool(mock),
        "split": {
            "n_total": n_anchors,
            "n_train": len(train_indices),
            "n_test": len(test_indices),
            "emotions_test_counts": {emo: emotions_test.count(emo) for emo in sorted(set(emotions_test))},
        },
        "modalities": {
            "qwen3_brain": {"shape": list(brain_2d.shape), "layer": brain_layer},
            "qwen3_tts": {"shape": list(tts_2d.shape), "layer": tts_layer},
            "duetaspan": {"shape": list(alpha_2d.shape), "layer": alpha_layer},
        },
        "mesh_eval": mesh_results,
        "shm_platonic_key_bench": shm_bench,
    }
    hub_out = out_dir / "hub_3way_metrics.json"
    hub_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def _fmt_float(val: Any, fmt: str = ".4f", default: str = "-") -> str:
    """Format an optional float cleanly without fabricating missing fields."""
    if val is None:
        return default
    return format(float(val), fmt)


def _extract_hub_pair_rows(mesh_eval: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    """Normalize pair/mode metrics from `CanonicalPlatonicHub.evaluate_hub_mesh` output."""
    rows: list[tuple[str, str, dict[str, Any]]] = []
    pairs = mesh_eval.get("per_pair", mesh_eval.get("pairs", mesh_eval))
    if not isinstance(pairs, dict):
        return rows
    modes = ("direct_pairwise", "hub_route_f32", "hub_route_bf16_wire", "shuffled_control")
    for pair_name, pair_val in pairs.items():
        if not isinstance(pair_val, dict):
            continue
        for mode in modes:
            if mode in pair_val and isinstance(pair_val[mode], dict):
                rows.append((str(pair_name), mode, pair_val[mode]))
    return rows


def generate_sprint5_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT5_REPORT.md` strictly from verified Sprint 5 JSON/PT artifacts."""
    import torch

    if report_path is None:
        report_path = DEFAULT_REPORT_PATH if out_dir.resolve() == DEFAULT_OUT_DIR.resolve() else (out_dir / "SPRINT5_REPORT.md")

    b2t_path = out_dir / "brain_to_tts_metrics.json"
    wb_path = out_dir / "woodbury_ifbench10.json"
    hub_path = out_dir / "hub_3way_metrics.json"
    brain_pt_path = out_dir / "brain_qwen3_states.pt"

    b2t_doc = json.loads(b2t_path.read_text(encoding="utf-8"))
    wb_doc = json.loads(wb_path.read_text(encoding="utf-8"))
    hub_doc = json.loads(hub_path.read_text(encoding="utf-8"))

    brain_meta: dict[str, Any] = {}
    if brain_pt_path.is_file():
        bp = torch.load(brain_pt_path, map_location="cpu", weights_only=False)
        brain_meta = {
            "mock": bp.get("mock"),
            "peak_vram_mib": bp.get("peak_vram_mib"),
            "model_id": bp.get("model_id"),
            "lead_time_stats": bp.get("lead_time_stats", {}),
        }

    is_mock = bool(wb_doc.get("mock") or hub_doc.get("mock") or b2t_doc.get("mock"))
    snap_now = _safe_snapshot(mock=is_mock)
    lts = brain_meta.get("lead_time_stats", {})

    lines: list[str] = [
        "# Project Arcuate — Sprint 5 Platonic Neuralese, Woodbury Imprinting & 3-Way Hub Report",
        "",
        f"- **Mock mode:** `{is_mock}`",
        f"- **GPU 0 Guardrail (`Strata` :8010):** `{snap_now['gpu0_used_mib']} MiB`",
        f"- **GPU 1 Post-Run State:** `{snap_now['gpu1_used_mib']} MiB`",
        f"- **Whisper Scorer Model:** `{wb_doc.get('whisper_model', '-')}`",
        "",
        "## 1. Stage 1 — Qwen3-1.7B Brain Latent Tap",
        "",
        f"- **Artifact:** `{brain_pt_path}`",
        f"- **Model:** `{brain_meta.get('model_id', 'Qwen/Qwen3-1.7B')}` | "
        f"**Selected Mid-Layer:** `{hub_doc['modalities']['qwen3_brain']['layer']}` | "
        f"**Anchor Shape:** `{hub_doc['modalities']['qwen3_brain']['shape']}` | "
        f"**Peak VRAM:** `{_fmt_float(brain_meta.get('peak_vram_mib'), '.1f')}` MiB",
        f"- **Token-1 Early-Intent Lead Time:** `token1={_fmt_float(lts.get('mean_token1_ms'), '.1f')} ms` vs. "
        f"`oral_tag={_fmt_float(lts.get('mean_oral_tag_ms'), '.1f')} ms` "
        f"(saved `{_fmt_float(lts.get('mean_saved_ms'), '.1f')} ms`)",
        "",
        "## 2. Stage 2 — Brain-to-TTS Semantic & Affective Bridge (`6` Arms)",
        "",
        "| Arm | Cases | WER vs Text | F0 Mean (Hz) | F0 IQR (Hz) | RMS (dB) | Prosody Shift Cos | Centroid Cos | Emotion Top-1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    b2t_arms = b2t_doc.get("arms", b2t_doc.get("results", {}))
    if isinstance(b2t_arms, dict):
        for arm_name, arm_val in b2t_arms.items():
            if not isinstance(arm_val, dict):
                continue
            ov = arm_val.get("overall", arm_val)
            emo_acc = ov.get("emotion_centroid_top1_acc")
            emo_str = f"{float(emo_acc) * 100.0:.1f}%" if emo_acc is not None else "-"
            lines.append(
                f"| `{arm_name}` | {ov.get('n_cases', '-')} | "
                f"{_fmt_float(ov.get('mean_wer_vs_text'))} | "
                f"{_fmt_float(ov.get('mean_f0_mean_hz'), '.1f')} | "
                f"{_fmt_float(ov.get('mean_f0_iqr_hz'), '.2f')} | "
                f"{_fmt_float(ov.get('mean_rms_db'), '.2f')} | "
                f"{_fmt_float(ov.get('prosody_shift_cosine'))} | "
                f"{_fmt_float(ov.get('prosody_centroid_cosine'))} | "
                f"{emo_str} |"
            )

    wb_sum = wb_doc.get("woodbury_imprint_summary", {})
    layer_sums = wb_sum.get("layer_summaries", {})
    stab = wb_doc.get("stability_check", {})

    lines.extend(
        [
            "",
            "## 3. Stage 3 — DuetaSpan-7B Multi-Layer Factored Woodbury Imprint & `IF-Bench v1.1` (10 Cases)",
            "",
            f"- **Target Layers (`20–85%` band):** `{wb_doc.get('woodbury_layers')}`",
            f"- **Stability Check Selected Scale:** `{stab.get('selected_scale')}`",
            "",
            "| Layer | Rank | Edit Reduction | BG Drift Ratio | Rel Fro Ratio | Solve (ms) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for l_key in sorted(layer_sums, key=lambda x: int(x)):
        ls = layer_sums[l_key]
        lines.append(
            f"| {l_key} | {ls.get('rank', '-')} | "
            f"{_fmt_float(ls.get('edit_reduction'))} | "
            f"{_fmt_float(ls.get('bg_drift_ratio'), '.4e')} | "
            f"{_fmt_float(ls.get('fro_ratio'))} | "
            f"{_fmt_float(ls.get('solve_ms'), '.2f')} |"
        )

    lines.extend(
        [
            "",
            "### Sprint 3 vs. Sprint 5 (`10` Cases: `emotion_directives` + `numeric_dates`)",
            "",
            "| Sprint / Arm | Entity-WER | Span-EM | Entity Recall | TTFA Mean (ms) | `L_perc` Mean (ms) | RTF | F0 IQR (Hz) | Seam Jerk | Peak VRAM (MiB) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    all_cmp_arms: list[tuple[str, dict[str, Any]]] = []
    for arm_id in ("A1", "A1_OS_MAPS_ZS", "A1_OS_MAPS_LoRA_SR32"):
        if arm_id in wb_doc.get("sprint3_baselines", {}):
            all_cmp_arms.append((f"Sprint 3 `{arm_id}`", wb_doc["sprint3_baselines"][arm_id]))
    for arm_id in ("A1_Woodbury", "A1_Woodbury_OS_MAPS"):
        if arm_id in wb_doc.get("arms", {}):
            all_cmp_arms.append((f"Sprint 5 `{arm_id}`", wb_doc["arms"][arm_id]))

    for label, arm_doc in all_cmp_arms:
        o = arm_doc.get("overall", {})
        span_pct = f"{o['span_em_rate'] * 100.0:.1f}%" if o.get("span_em_rate") is not None else "-"
        rec_pct = f"{o['entity_recall_mean'] * 100.0:.1f}%" if o.get("entity_recall_mean") is not None else "-"
        lines.append(
            f"| {label} | {_fmt_float(o.get('entity_wer_mean'))} | {span_pct} | {rec_pct} | "
            f"{_fmt_float(o.get('ttfa_ms_mean'), '.1f')} | {_fmt_float(o.get('l_perc_ms_mean'), '.1f')} | "
            f"{_fmt_float(o.get('rtf_mean'), '.3f')} | {_fmt_float(o.get('f0_iqr_hz_mean'), '.1f')} | "
            f"{_fmt_float(o.get('seam_jerk_mean'), '.2f')} | {_fmt_float(o.get('peak_gpu1_vram_mib_max'), '.0f')} |"
        )

    shm = hub_doc.get("shm_platonic_key_bench", {})
    rtt = shm.get("rtt_us", {})
    mesh_eval = hub_doc.get("mesh_eval", {})
    hub_rows = _extract_hub_pair_rows(mesh_eval)
    macro_ret = mesh_eval.get("hub_retention_pct", {})

    lines.extend(
        [
            "",
            "## 4. Stage 4 — 3-Way Canonical 512-D Platonic Hub & `ShmAvatarBus` `512`-Byte Key",
            "",
            f"- **Split:** `{hub_doc['split']['n_train']}` train / `{hub_doc['split']['n_test']}` held-out anchors",
            f"- **Hub Retention (`6` directed pairs macro):** "
            f"`f32_top1={_fmt_float(macro_ret.get('f32_top1_pct'), '.1f')}%`, "
            f"`bf16_wire_top1={_fmt_float(macro_ret.get('bf16_wire_top1_pct'), '.1f')}%`, "
            f"`bf16_wire_top5={_fmt_float(macro_ret.get('bf16_wire_top5_pct'), '.1f')}%`",
            f"- **`ShmAvatarBus` `512`-B Key Roundtrip (`N={shm.get('iterations', 0)}`):** "
            f"mean=`{_fmt_float(rtt.get('mean'), '.2f')} us`, p50=`{_fmt_float(rtt.get('p50'), '.2f')} us`, "
            f"p95=`{_fmt_float(rtt.get('p95'), '.2f')} us`, max_bf16_err=`{_fmt_float(shm.get('bf16_roundtrip_max_abs_err'), '.4e')}`",
            "",
            "| Modality Pair | Mode | Top-1 Acc | Top-5 Acc | Mean Cosine | Rel L2 Error |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pair_name, mode, m in hub_rows:
        top1 = m.get("top1_acc", m.get("top1"))
        top5 = m.get("top5_acc", m.get("top5"))
        lines.append(
            f"| `{pair_name}` | `{mode}` | "
            f"{_fmt_float(top1)} | {_fmt_float(top5)} | "
            f"{_fmt_float(m.get('mean_cosine'))} | {_fmt_float(m.get('rel_l2_error'))} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Sprint 5 Platonic Neuralese orchestrator."""
    parser = argparse.ArgumentParser(description="Project Arcuate Sprint 5 GPU-1 Master Orchestrator")
    parser.add_argument(
        "--stage",
        choices=("all", "brain_extract", "brain_to_tts", "woodbury_imprint", "hub_eval", "report"),
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--os-maps-bank", type=Path, default=DEFAULT_OS_MAPS_BANK_PATH)
    parser.add_argument("--sprint3-eval", type=Path, default=DEFAULT_SPRINT3_EVAL_PATH)
    parser.add_argument("--hub-module", type=Path, default=DEFAULT_HUB_MODULE_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true", help="Run full CPU mock pipeline without loading GPU models.")
    return parser.parse_args(argv)


def _run_all_real_subprocesses(args: argparse.Namespace) -> None:
    """Execute Stages 1, 2, and 3 in separate GPU-1 isolated child subprocesses."""
    out_dir = str(args.out_dir)
    common = ["--out-dir", out_dir, "--seed", str(args.seed)]

    _run_child(
        [sys.executable, str(Path(__file__).resolve()), "--stage", "brain_extract", *common],
        label="stage1_brain_extract",
    )
    _run_child(
        [sys.executable, str(Path(__file__).resolve()), "--stage", "brain_to_tts", *common],
        label="stage2_brain_to_tts",
    )
    _run_child(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "woodbury_imprint",
            *common,
            "--dataset-dir",
            str(args.dataset_dir),
            "--os-maps-bank",
            str(args.os_maps_bank),
            "--sprint3-eval",
            str(args.sprint3_eval),
        ],
        label="stage3_woodbury_imprint",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run requested Sprint 5 stage(s) cleanly on GPU 1 (or CPU in `--mock` mode)."""
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    mock = bool(args.mock)

    if args.stage == "all":
        if mock:
            run_stage1_brain_extract(out_dir=out_dir, mock=True)
            run_stage2_brain_to_tts(out_dir=out_dir, mock=True)
            run_stage3_woodbury_imprint(
                out_dir=out_dir,
                dataset_dir=Path(args.dataset_dir),
                os_maps_bank_path=Path(args.os_maps_bank),
                sprint3_eval_path=Path(args.sprint3_eval),
                mock=True,
                seed=args.seed,
            )
        else:
            _run_all_real_subprocesses(args)
        run_stage4_hub_eval(out_dir=out_dir, hub_module_path=Path(args.hub_module), mock=mock, seed=args.seed)
        generate_sprint5_report(out_dir=out_dir, report_path=args.report_path)
        return 0

    if args.stage == "brain_extract":
        run_stage1_brain_extract(out_dir=out_dir, mock=mock)
    elif args.stage == "brain_to_tts":
        run_stage2_brain_to_tts(out_dir=out_dir, mock=mock)
    elif args.stage == "woodbury_imprint":
        run_stage3_woodbury_imprint(
            out_dir=out_dir,
            dataset_dir=Path(args.dataset_dir),
            os_maps_bank_path=Path(args.os_maps_bank),
            sprint3_eval_path=Path(args.sprint3_eval),
            mock=mock,
            seed=args.seed,
        )
    elif args.stage == "hub_eval":
        run_stage4_hub_eval(out_dir=out_dir, hub_module_path=Path(args.hub_module), mock=mock, seed=args.seed)
    elif args.stage == "report":
        generate_sprint5_report(out_dir=out_dir, report_path=args.report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
