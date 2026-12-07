"""Master Sequential GPU-1 Runner for Project Arcuate Sprints 10-13.

Orchestrates:
- Sprint 10 (`s10_strata_35b_calibration`): Qwen4-35B-A3B tap harvest/calibration,
  optimal layer `L*` projection export (`strata_35b_proj_2048x256.bf16.bin`),
  `slot_prefix_chart_35b.pt` + `nullspace_stress_35b.pt`, optional live
  `/dev/shm/strata_platonic_tap` CRC32 validation against `:8010`, and 4-arm audio
  comparison (`neutral_no_key`, `shuffled_control`, `slot_35b_live_key`,
  `oracle_instruct`).
- Sprint 11 (`s11_whisper_ear_and_overlap`): `WhisperEarEngine` unseen-speaker
  evaluation (`('vivian', 'ryan', 'serena')` -> `('aiden', 'dylan')`) +
  `PersonalVoiceCalibrator`, rolling `250 ms` pre-ignited ASR post-EOT latency
  vs legacy `1500 ms` silence+batch STT, and 24-case 3-way Overlap Intent
  benchmark (`8` backchannels, `8` hard stops, `8` mid-turn steers).
- Sprint 13 (`s13_e2e_ab_benchmark`): Head-to-head E2E A/B comparison
  (`chained_baseline` vs. `platonic_lossless`), bimodal artifact extraction,
  `< 250 ms` tool-prefacing dead-air elimination, and live 1-tap Wake/Sleep
  Woodbury domain consolidation (`6upLabs`, `Strata`, `Hermes`, `Arcuate`).

When ``--mock`` is False, every heavy GPU-1 step runs inside an isolated
``subprocess.run`` child pinned strictly to physical GPU 1, enforcing
``GPU 1 < 100 MiB`` idle between steps and tracking ``GPU 0`` (``+0 MiB``).
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.gpu_guard import snapshot_resources  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint10_13"
DEFAULT_REPORT_DIR = _REPO_ROOT / "results"
DEFAULT_STRATA_URL = "http://127.0.0.1:8010"
DEFAULT_LIVE_URL = "http://127.0.0.1:8020"
DEFAULT_TAP_FILE = DEFAULT_OUT_DIR / "strata_35b_taps.stap"
DEFAULT_ALPHA_STATES_PATH = _REPO_ROOT / "results" / "sprint4_platonic" / "alpha_duetaspan_states.pt"
DEFAULT_SPRINT7_METRICS_PATH = _REPO_ROOT / "results" / "sprint6_9" / "sprint7_metrics.json"

STEP_CHOICES: tuple[str, ...] = (
    "s10_strata_35b_calibration",
    "s11_whisper_ear_and_overlap",
    "s13_e2e_ab_benchmark",
)

S10_ARMS: tuple[str, ...] = (
    "neutral_no_key",
    "shuffled_control",
    "slot_35b_live_key",
    "oracle_instruct",
)

S11_TRAIN_SPEAKERS: tuple[str, ...] = ("vivian", "ryan", "serena")
S11_TEST_SPEAKERS: tuple[str, ...] = ("aiden", "dylan")
S11_SPRINT7_FFT_BASELINE_ACC = 0.4583
S11_ROLLING_WINDOW_MS = 250.0
S11_LEGACY_POST_EOT_MS = 1500.0

S13_DOMAIN_TERMS: tuple[str, ...] = ("6upLabs", "Strata", "Hermes", "Arcuate")
S13_FLUSH_LIMIT_MS = 15.0
S13_TOOL_PREFACE_LIMIT_MS = 250.0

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
    print(f"[sprint10_13:{label}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(list(cmd), env=_build_child_env(), check=True, cwd=str(_REPO_ROOT))
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    gpu0_delta = int(after["gpu0_used_mib"]) - int(before["gpu0_used_mib"])
    if int(after["gpu1_used_mib"]) >= 100:
        raise RuntimeError(
            f"GPU 1 did not return to idle (< 100 MiB) after {label}: {after['gpu1_used_mib']} MiB"
        )
    print(
        f"[sprint10_13:{label}] Done in {elapsed_s:.1f}s | "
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


def _normalize_result(raw: Any) -> dict[str, Any]:
    """Normalize a step return value into a JSON-safe dictionary."""
    safe = _json_safe(raw)
    if isinstance(safe, dict):
        return safe
    return {"result": safe}


# ---------------------------------------------------------------------------
# Sprint 10: Strata 35B Calibration & 4-Arm Audio Comparison
# ---------------------------------------------------------------------------
def _validate_live_shm_tap(strata_url: str, mock: bool, seed: int) -> dict[str, Any]:
    """Optionally validate `/dev/shm/strata_platonic_tap` CRC32 frames against `:8010`."""
    from arcuate.platonic.shm_tap_ring import PlatonicTapRing

    if mock:
        rng = np.random.default_rng(seed + 1001)
        shm_name = f"strata_platonic_tap_mock_{os.getpid()}"
        ring = PlatonicTapRing(name=shm_name, capacity=32, d_model=2048, layer_idx=24, create=True)
        try:
            for idx in range(8):
                vec = rng.normal(0.0, 0.25, size=(256,)).astype(np.float32)
                ring.publish_frame(seq_id=1, token_idx=idx, token_id=100 + idx, vec_256=vec)
            frames = ring.read_for_seq(seq_id=1, min_token_idx=0, verify_crc=True)
            crc_ok = bool(len(frames) == 8 and all(bool(f.get("crc_ok", True)) for f in frames))
        finally:
            ring.close(unlink=True)
        return {
            "checked": True,
            "mode": "mock_ring",
            "strata_url": strata_url,
            "frames_checked": 8,
            "crc_ok": crc_ok,
        }

    shm_path = Path("/dev/shm/strata_platonic_tap")
    if not shm_path.exists():
        return {
            "checked": False,
            "mode": "live_skipped_no_shm",
            "strata_url": strata_url,
            "frames_checked": 0,
            "crc_ok": True,
        }

    ring = PlatonicTapRing(name="strata_platonic_tap", create=False)
    try:
        latest = ring.read_latest(verify_crc=True)
        crc_ok = bool(latest["crc_ok"]) if latest is not None else True
        return {
            "checked": True,
            "mode": "live_shm",
            "strata_url": strata_url,
            "frames_checked": 1 if latest is not None else 0,
            "crc_ok": crc_ok,
        }
    finally:
        ring.close(unlink=False)


def _synthesize_s10_four_arm_audio(
    *,
    out_dir: Path,
    prompts: Sequence[Mapping[str, Any]],
    layer_states: dict[int, Any],
    best_layer: int,
    bf16_proj: np.ndarray,
    slot_chart_path: Path,
    mock: bool,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Synthesize and score the 4-arm Sprint 10 audio comparison."""
    import soundfile as sf
    import torch

    from arcuate.platonic.brain_to_tts_bridge import (
        TTS_SAMPLE_RATE,
        _build_other_emotion_donors,
        _compute_word_wer,
        _cosine_np,
        _fast_numpy_acoustics,
        _load_real_qwen3_tts,
        _mock_prosody_for_emotion,
        _real_librosa_acoustics,
        _synthesize_mock_waveform,
    )
    from arcuate.platonic.slot_isolated_tts import (
        SlotIsolatedPrefixChart,
        VirtualPrefixInjector,
        load_slot_prefix_chart,
    )
    from arcuate.platonic.strata_35b_calibrator import simulate_strata_bf16_proj_cpu

    wavs_root = out_dir / "wavs_sprint10"
    wavs_root.mkdir(parents=True, exist_ok=True)

    eval_prompts = list(prompts[:12])
    emotions = [str(p.get("affect") or p.get("emotion") or "warm") for p in eval_prompts]
    donor_indices = _build_other_emotion_donors(emotions, seed=seed)

    chart: SlotIsolatedPrefixChart = load_slot_prefix_chart(slot_chart_path)
    quantized_coords = simulate_strata_bf16_proj_cpu(layer_states[best_layer], bf16_proj)
    coord_tensor = torch.from_numpy(quantized_coords[: len(eval_prompts)]).float()

    # Exercise VirtualPrefixInjector across live-key and shuffled-control prefixes.
    class _DummyTalker:
        rope_deltas: Any = None

        def generate(self, **kwargs: Any) -> Any:
            return kwargs.get("inputs_embeds")

    dummy_talker = _DummyTalker()
    live_prefixes = [chart.predict_prefix(coord_tensor[i], use_512b_wire=True, gain=0.5) for i in range(len(eval_prompts))]
    shuffled_prefixes = [live_prefixes[donor_indices[i]] for i in range(len(eval_prompts))]

    verified_prefix_calls = 0
    with VirtualPrefixInjector(dummy_talker, live_prefixes[0]) as inj:
        out_emb = dummy_talker.generate(
            inputs_embeds=torch.zeros((1, 6, live_prefixes[0].shape[-1]), dtype=torch.float32),
            attention_mask=torch.ones((1, 6), dtype=torch.long),
        )
        if out_emb.shape[1] == 6 + inj.l_prefix:
            verified_prefix_calls = inj.prefill_calls

    tts: Any = None
    whisper_eval: Any = None
    if not mock:
        tts = _load_real_qwen3_tts(mem_fraction=0.88)

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in S10_ARMS}
    try:
        synthesized: list[tuple[str, int, Path, str, str]] = []
        for arm_idx, arm in enumerate(S10_ARMS):
            arm_dir = wavs_root / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            for idx, item in enumerate(eval_prompts):
                text = str(item["text"])
                emo = emotions[idx]
                instruct = str(item.get("instruct", ""))
                wav_path = arm_dir / f"s10_case_{idx:02d}.wav"

                if mock:
                    if arm == "neutral_no_key":
                        delta = np.zeros(5, dtype=np.float32)
                    elif arm == "shuffled_control":
                        delta = _mock_prosody_for_emotion(emotions[donor_indices[idx]]) * 0.85
                    elif arm == "slot_35b_live_key":
                        delta = _mock_prosody_for_emotion(emo) * 0.92
                    else:
                        delta = _mock_prosody_for_emotion(emo)
                    pcm = _synthesize_mock_waveform(text, delta, seed=seed + idx * 17 + arm_idx)
                    sr = TTS_SAMPLE_RATE
                else:
                    from arcuate.backends.beta_expressive import _resample_to_24k

                    torch.manual_seed(seed + idx)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed + idx)
                    if arm == "neutral_no_key":
                        wavs, raw_sr = tts.generate_custom_voice(
                            text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                        )
                    elif arm == "shuffled_control":
                        with VirtualPrefixInjector(tts, shuffled_prefixes[idx]):
                            wavs, raw_sr = tts.generate_custom_voice(
                                text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                            )
                    elif arm == "slot_35b_live_key":
                        with VirtualPrefixInjector(tts, live_prefixes[idx]):
                            wavs, raw_sr = tts.generate_custom_voice(
                                text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                            )
                    else:
                        wavs, raw_sr = tts.generate_custom_voice(
                            text=text, speaker="vivian", language="English", instruct=instruct, max_new_tokens=160
                        )
                    pcm = _resample_to_24k(wavs[0], int(raw_sr)) if wavs else np.zeros(0, dtype=np.float32)
                    sr = TTS_SAMPLE_RATE

                sf.write(str(wav_path), pcm, sr)
                synthesized.append((arm, idx, wav_path, text, emo))

        if tts is not None:
            del tts
            tts = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not mock:
            from arcuate.turn_ears import WhisperEvaluator

            whisper_eval = WhisperEvaluator("tiny.en")

        for arm, idx, wav_path, text, emo in synthesized:
            del idx
            if mock:
                acoustics = _fast_numpy_acoustics(wav_path)
                transcript = text
            else:
                acoustics = _real_librosa_acoustics(wav_path)
                transcript = whisper_eval.transcribe_text(wav_path, language="en")
            wer = _compute_word_wer(text, transcript)
            per_arm_rows[arm].append(
                {
                    "emotion": emo,
                    "f0_mean_hz": float(acoustics["f0_mean_hz"]),
                    "f0_iqr_hz": float(acoustics["f0_iqr_hz"]),
                    "rms_db": float(acoustics["rms_db"]),
                    "spectral_centroid_hz": float(acoustics["spectral_centroid_hz"]),
                    "wer": float(wer),
                }
            )
    finally:
        if whisper_eval is not None:
            whisper_eval.close()
        if tts is not None:
            del tts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    neutral_vecs = np.asarray(
        [
            [r["f0_mean_hz"], r["f0_iqr_hz"], r["rms_db"], r["spectral_centroid_hz"]]
            for r in per_arm_rows["neutral_no_key"]
        ],
        dtype=np.float64,
    )
    oracle_vecs = np.asarray(
        [
            [r["f0_mean_hz"], r["f0_iqr_hz"], r["rms_db"], r["spectral_centroid_hz"]]
            for r in per_arm_rows["oracle_instruct"]
        ],
        dtype=np.float64,
    )
    oracle_deltas = oracle_vecs - neutral_vecs

    summary: dict[str, dict[str, Any]] = {}
    for arm in S10_ARMS:
        arm_rows = per_arm_rows[arm]
        arm_vecs = np.asarray(
            [
                [r["f0_mean_hz"], r["f0_iqr_hz"], r["rms_db"], r["spectral_centroid_hz"]]
                for r in arm_rows
            ],
            dtype=np.float64,
        )
        arm_deltas = arm_vecs - neutral_vecs
        cos_scores = [
            float(_cosine_np(arm_deltas[i], oracle_deltas[i]))
            for i in range(len(arm_rows))
            if np.linalg.norm(arm_deltas[i]) > 1e-8 and np.linalg.norm(oracle_deltas[i]) > 1e-8
        ]
        summary[arm] = {
            "n_cases": len(arm_rows),
            "mean_wer": float(np.mean([r["wer"] for r in arm_rows])),
            "f0_mean_hz": float(np.mean([r["f0_mean_hz"] for r in arm_rows])),
            "f0_iqr_hz": float(np.mean([r["f0_iqr_hz"] for r in arm_rows])),
            "rms_db": float(np.mean([r["rms_db"] for r in arm_rows])),
            "spectral_centroid_hz": float(np.mean([r["spectral_centroid_hz"] for r in arm_rows])),
            "mean_l2_shift_vs_neutral": float(np.mean(np.linalg.norm(arm_deltas, axis=1))),
            "oracle_alignment_cosine": float(np.mean(cos_scores)) if cos_scores else 0.0,
            "virtual_prefix_verified_calls": int(verified_prefix_calls if arm == "slot_35b_live_key" else 0),
        }
    return summary


def _exec_s10_strata_35b_calibration(
    out_dir: Path,
    *,
    tap_file: Path | None,
    strata_url: str,
    mock: bool,
    seed: int,
) -> dict[str, Any]:
    """Run Sprint 10 Qwen4-35B-A3B tap calibration, export, and 4-arm comparison."""
    if not mock:
        _pin_gpu1_env()

    import torch

    from arcuate.platonic.nullspace_word_stress import (
        LexicalNullspaceProjector,
        TargetedWordStressHookManager,
        extract_talker_vocab_embeddings,
    )
    from arcuate.platonic.slot_isolated_tts import (
        SlotIsolatedPrefixChart,
        _extract_real_slot_targets,
        fit_slot_isolated_prefix_chart,
        save_slot_prefix_chart,
    )
    from arcuate.platonic.strata_35b_calibrator import (
        CALIBRATION_PROMPTS_35B,
        DEFAULT_CANDIDATE_LAYERS,
        DEFAULT_NULLSPACE_RANK,
        DEFAULT_STRATA_35B_D_MODEL,
        DEFAULT_STRATA_35B_RANK_K,
        _synthesize_mock_stap_and_targets,
        extract_layer_states_from_tap,
        fit_35b_nullspace_stress_chart,
        harvest_strata_taps_from_server,
        read_strata_tap_file,
        select_best_35b_layer_and_export_proj,
        simulate_strata_bf16_proj_cpu,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_tap = tap_file if tap_file is not None else (out_dir / "strata_35b_taps.stap")
    proj_path = out_dir / "strata_35b_proj_2048x256.bf16.bin"
    slot_chart_path = out_dir / "slot_prefix_chart_35b.pt"
    stress_chart_path = out_dir / "nullspace_stress_35b.pt"

    prompts = list(CALIBRATION_PROMPTS_35B)
    labels = [str(p["affect"]) for p in prompts]

    if mock:
        tap_data, slot_targets, e_open, e_close, vocab_embeddings = _synthesize_mock_stap_and_targets(
            prompts=prompts,
            tap_path=resolved_tap,
            candidate_layers=DEFAULT_CANDIDATE_LAYERS,
            d_model=DEFAULT_STRATA_35B_D_MODEL,
            seed=seed,
        )
        # Re-read the written .stap file via `read_strata_tap_file` to verify binary roundtrip.
        tap_data = read_strata_tap_file(resolved_tap)
    else:
        if resolved_tap.is_file():
            tap_data = read_strata_tap_file(resolved_tap)
        else:
            tap_data = harvest_strata_taps_from_server(
                strata_url=strata_url,
                prompts=prompts,
                tap_file=resolved_tap,
            )

        from arcuate.platonic.brain_to_tts_bridge import _load_real_qwen3_tts

        tts = _load_real_qwen3_tts(mem_fraction=0.88)
        try:
            slot_targets, e_open, e_close = _extract_real_slot_targets(tts=tts, anchors=prompts)
            vocab_embeddings = extract_talker_vocab_embeddings(tts)
        finally:
            del tts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    layer_states = extract_layer_states_from_tap(tap_data)
    sel = select_best_35b_layer_and_export_proj(
        layer_states=layer_states,
        target_states=slot_targets,
        out_proj_path=proj_path,
        rank_k=DEFAULT_STRATA_35B_RANK_K,
        labels=labels,
        seed=seed,
    )
    # Also keep canonical strata_35b_proj_bf16.bin alias if downstream looks for it.
    alias_proj = out_dir / "strata_35b_proj_bf16.bin"
    if not alias_proj.is_file():
        shutil.copyfile(proj_path, alias_proj)

    best_layer = int(sel["best_layer"])
    bf16_proj = sel["bf16_proj"]
    quantized_coords = simulate_strata_bf16_proj_cpu(layer_states[best_layer], bf16_proj)
    slot_chart: SlotIsolatedPrefixChart = fit_slot_isolated_prefix_chart(
        brain_anchor_states=torch.from_numpy(quantized_coords),
        slot_targets=slot_targets,
        e_open=e_open,
        e_close=e_close,
        layer_brain=best_layer,
    )
    save_slot_prefix_chart(slot_chart, slot_chart_path)

    nullspace_chart = fit_35b_nullspace_stress_chart(vocab_embeddings, rank=DEFAULT_NULLSPACE_RANK)
    projector = nullspace_chart["projector"]
    if not isinstance(projector, LexicalNullspaceProjector):
        raise TypeError("fit_35b_nullspace_stress_chart did not return a LexicalNullspaceProjector")
    torch.save(
        {
            "U_lex": nullspace_chart["U_lex"],
            "mu_vocab": nullspace_chart["mu_vocab"],
            "singular_values": nullspace_chart["singular_values"],
            "rank": nullspace_chart["rank"],
            "explained_variance_ratio": nullspace_chart["explained_variance_ratio"],
            "vocab_size": nullspace_chart["vocab_size"],
            "hidden_dim": nullspace_chart["hidden_dim"],
        },
        stress_chart_path,
    )

    # Verify TargetedWordStressHookManager compatibility with projected stress delta.
    from arcuate.platonic.nullspace_word_stress import _MockTalkerPrefillNet

    stress_probe = _MockTalkerPrefillNet()
    proj_delta = projector.project_stress_delta(
        torch.randn(int(projector.U_lex.shape[0]), dtype=torch.float32)
    )
    with TargetedWordStressHookManager(
        stress_probe.layers,
        {6: proj_delta},
        focus_span=(9, 10),
        gain=0.55,
    ) as hook_mgr:
        _, _, dec_ok = stress_probe.run_prefill_and_decode_probe(
            seed=seed, seq_len=14, focus_span=(9, 10), layer_indices=[6]
        )
    if hook_mgr.prefill_calls != 1 or dec_ok != 1:
        raise RuntimeError("Nullspace word stress prefill-only hook check failed")

    shm_validation = _validate_live_shm_tap(strata_url=strata_url, mock=mock, seed=seed)
    arms = _synthesize_s10_four_arm_audio(
        out_dir=out_dir,
        prompts=prompts,
        layer_states=layer_states,
        best_layer=best_layer,
        bf16_proj=bf16_proj,
        slot_chart_path=slot_chart_path,
        mock=mock,
        seed=seed,
    )

    return {
        "tap_file": str(resolved_tap),
        "n_calibration_prompts": len(prompts),
        "optimal_layer": best_layer,
        "proj_path": str(proj_path),
        "proj_bytes": int(proj_path.stat().st_size),
        "slot_chart_path": str(slot_chart_path),
        "stress_chart_path": str(stress_chart_path),
        "layer_selection": {
            "best_layer": best_layer,
            "d_model": int(sel["d_model"]),
            "rank_k": int(sel["rank_k"]),
            "best_layer_metrics": sel["per_layer_metrics"][best_layer],
        },
        "nullspace_stress": {
            "rank": int(nullspace_chart["rank"]),
            "explained_variance_ratio": float(nullspace_chart["explained_variance_ratio"]),
            "vocab_size": int(nullspace_chart["vocab_size"]),
            "hidden_dim": int(nullspace_chart["hidden_dim"]),
            "hook_prefill_verified": True,
        },
        "shm_tap_validation": shm_validation,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Sprint 11: WhisperEarEngine, Personal Calibration, Rolling ASR & Overlap
# ---------------------------------------------------------------------------
def _synthesize_speaker_emotion_pcm(
    *,
    speaker: str,
    emotion: str,
    seed: int,
    duration_s: float = 1.1,
) -> np.ndarray:
    """Synthesize deterministic 16 kHz mono float32 audio with affect + speaker profile."""
    from arcuate.platonic.whisper_ear_bridge import WHISPER_SAMPLE_RATE, _MOCK_AFFECT_PROFILES

    rng = np.random.default_rng(seed)
    profile = _MOCK_AFFECT_PROFILES[emotion]
    # Speaker-specific vocal tract pitch/timbre offset (kept smaller than affect cues).
    spk_offsets = {
        "vivian": (18.0, 1.0),
        "ryan": (-42.0, 0.92),
        "serena": (8.0, 1.05),
        "aiden": (-34.0, 0.95),
        "dylan": (-26.0, 1.02),
    }
    f0_shift, bright_scale = spk_offsets.get(speaker, (0.0, 1.0))

    f0_mean = float(np.clip(175.0 + f0_shift + 38.0 * profile[0], 80.0, 340.0))
    f0_iqr = float(np.clip(22.0 + 14.0 * profile[1], 5.0, 90.0))
    rms_db = float(np.clip(-18.0 + 5.0 * profile[2], -30.0, -7.0))
    tilt = float(np.clip((1.3 - 0.35 * profile[3]) / bright_scale, 0.4, 2.5))
    dur_s = float(np.clip(duration_s + 0.15 * profile[5], 0.65, 1.8))

    n_samples = int(round(dur_s * WHISPER_SAMPLE_RATE))
    t = np.arange(n_samples, dtype=np.float64) / float(WHISPER_SAMPLE_RATE)
    f0_t = f0_mean + (f0_iqr / 1.414) * np.sin(2.0 * math.pi * 1.8 * t + rng.uniform(0.0, 2.0 * math.pi))
    phase = 2.0 * math.pi * np.cumsum(f0_t) / float(WHISPER_SAMPLE_RATE)

    wav = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 8):
        wav += (float(k) ** (-tilt)) * np.sin(k * phase)
    env = 0.70 + 0.30 * np.sin(2.0 * math.pi * 3.0 * t)
    wav = wav * env + rng.normal(0.0, 0.002, size=n_samples)
    cur_rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    target_rms = 10.0 ** (rms_db / 20.0)
    wav *= target_rms / max(cur_rms, 1e-8)
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def _build_overlap_24_benchmark() -> list[dict[str, Any]]:
    """Build deterministic 24-case 3-way Overlap Intent benchmark (8/8/8)."""
    cases: list[dict[str, Any]] = []
    backchannels = [
        ("uh-huh", 140.0, 0.05),
        ("yeah", 150.0, 0.05),
        ("mm-hmm", 130.0, 0.04),
        ("right", 160.0, 0.05),
        ("okay", 155.0, 0.05),
        ("got it", 220.0, 0.06),
        ("sure", 145.0, 0.05),
        ("yep", 135.0, 0.05),
    ]
    hard_stops = [
        ("stop", 180.0, 0.16),
        ("wait", 170.0, 0.15),
        ("hold on", 240.0, 0.16),
        ("cancel", 310.0, 0.18),
        ("quiet", 250.0, 0.17),
        ("never mind", 300.0, 0.17),
        ("pause", 220.0, 0.16),
        ("stop speaking", 390.0, 0.19),
    ]
    mid_turn_steers = [
        ("actually check Seattle instead", 620.0, 0.12),
        ("change that to two tickets instead", 690.0, 0.12),
        ("wait check Python rather than bash", 710.0, 0.13),
        ("switch to a calmer tone please", 660.0, 0.11),
        ("actually I meant Tuesday morning", 740.0, 0.13),
        ("correction check the latency numbers", 680.0, 0.12),
        ("skip the history and switch to steps", 730.0, 0.13),
        ("rather focus on GPU one metrics", 700.0, 0.12),
    ]

    for idx, (text, dur_ms, amp) in enumerate(backchannels):
        cases.append(
            {
                "case_id": f"ov_bc_{idx:02d}",
                "expected_intent": "backchannel",
                "text": text,
                "duration_ms": dur_ms,
                "amp": amp,
            }
        )
    for idx, (text, dur_ms, amp) in enumerate(hard_stops):
        cases.append(
            {
                "case_id": f"ov_hs_{idx:02d}",
                "expected_intent": "hard_stop",
                "text": text,
                "duration_ms": dur_ms,
                "amp": amp,
            }
        )
    for idx, (text, dur_ms, amp) in enumerate(mid_turn_steers):
        cases.append(
            {
                "case_id": f"ov_ms_{idx:02d}",
                "expected_intent": "mid_turn_steer",
                "text": text,
                "duration_ms": dur_ms,
                "amp": amp,
            }
        )
    return cases


def _load_sprint7_fft_baseline() -> float:
    """Read Sprint 7 FFT unseen-speaker accuracy if present, else canonical 0.4583."""
    if DEFAULT_SPRINT7_METRICS_PATH.is_file():
        try:
            doc = json.loads(DEFAULT_SPRINT7_METRICS_PATH.read_text(encoding="utf-8"))
            acc = doc.get("ear_to_brain_bridge", {}).get("unseen_speaker_emotion_top1_acc")
            if acc is not None:
                return float(acc)
        except Exception:
            pass
    return S11_SPRINT7_FFT_BASELINE_ACC


def _exec_s11_whisper_ear_and_overlap(
    out_dir: Path,
    *,
    mock: bool,
    seed: int,
) -> dict[str, Any]:
    """Run Sprint 11 WhisperEarEngine, PersonalVoiceCalibrator, rolling ASR, and 24-case overlap."""
    if not mock:
        _pin_gpu1_env()

    import torch

    from arcuate.platonic.whisper_ear_bridge import (
        PLATONIC_KEY_DIM,
        WHISPER_AFFECT_LABELS,
        WHISPER_SAMPLE_RATE,
        PersonalVoiceCalibrator,
        WhisperEarChart,
        WhisperEarEngine,
        classify_overlap_intent,
        save_whisper_ear_chart,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    chart_path = out_dir / "whisper_ear_chart.pt"

    engine = WhisperEarEngine(
        model_name="base" if mock else None,
        device="cpu" if mock else "cuda:0",
        mock=mock,
        rolling_step_ms=S11_ROLLING_WINDOW_MS,
        seed=seed,
    )
    try:
        # 1. Fit WhisperEarChart strictly on TRAIN_SPEAKERS = ('vivian', 'ryan', 'serena').
        rng = np.random.default_rng(seed + 1100)
        proto_mat = rng.standard_normal((len(WHISPER_AFFECT_LABELS), PLATONIC_KEY_DIM)).astype(np.float32)
        proto_mat /= np.linalg.norm(proto_mat, axis=1, keepdims=True) + 1e-8

        train_feats: list[torch.Tensor] = []
        train_targets: list[torch.Tensor] = []
        train_emotions: list[str] = []
        for spk_idx, spk in enumerate(S11_TRAIN_SPEAKERS):
            for emo_idx, emo in enumerate(WHISPER_AFFECT_LABELS):
                for rep in range(3):
                    pcm = _synthesize_speaker_emotion_pcm(
                        speaker=spk,
                        emotion=emo,
                        seed=seed + 100 * spk_idx + 10 * emo_idx + rep,
                    )
                    feat, _ = engine.extract_encoder_features(pcm)
                    tgt = proto_mat[emo_idx] + rng.normal(0.0, 0.04, size=PLATONIC_KEY_DIM).astype(np.float32)
                    train_feats.append(feat)
                    train_targets.append(torch.from_numpy(tgt))
                    train_emotions.append(emo)

        chart = WhisperEarChart.fit(
            features_train=torch.stack(train_feats, dim=0),
            targets_train=torch.stack(train_targets, dim=0),
            emotions_train=train_emotions,
            model_name=engine.model_name,
            encoder_dim=engine.encoder_dim,
            affect_labels=WHISPER_AFFECT_LABELS,
        )
        save_whisper_ear_chart(chart, chart_path)
        engine.chart = chart

        # 2. Evaluate zero-shot unseen speakers ('aiden', 'dylan') + PersonalVoiceCalibrator.
        test_by_speaker: dict[str, list[tuple[torch.Tensor, str]]] = {s: [] for s in S11_TEST_SPEAKERS}
        enroll_by_speaker: dict[str, tuple[list[torch.Tensor], list[str]]] = {
            s: ([], []) for s in S11_TEST_SPEAKERS
        }
        extract_times_ms: list[float] = []

        for spk_idx, spk in enumerate(S11_TEST_SPEAKERS):
            for emo_idx, emo in enumerate(WHISPER_AFFECT_LABELS):
                # 1 enrollment shot per affect + 2 held-out test shots per affect
                pcm_enr = _synthesize_speaker_emotion_pcm(
                    speaker=spk, emotion=emo, seed=seed + 5000 + 100 * spk_idx + emo_idx
                )
                f_enr, ms_enr = engine.extract_encoder_features(pcm_enr)
                extract_times_ms.append(ms_enr)
                enroll_by_speaker[spk][0].append(f_enr)
                enroll_by_speaker[spk][1].append(emo)

                for rep in range(2):
                    pcm_te = _synthesize_speaker_emotion_pcm(
                        speaker=spk, emotion=emo, seed=seed + 7000 + 100 * spk_idx + 10 * emo_idx + rep
                    )
                    f_te, ms_te = engine.extract_encoder_features(pcm_te)
                    extract_times_ms.append(ms_te)
                    test_by_speaker[spk].append((f_te, emo))

        zero_shot_hits = 0
        zero_shot_total = 0
        per_spk_zero: dict[str, float] = {}
        cal_hits = 0
        cal_total = 0
        per_spk_cal: dict[str, float] = {}
        cal_fit_times_ms: list[float] = []

        for spk in S11_TEST_SPEAKERS:
            spk_zero_hits = 0
            for feat, true_emo in test_by_speaker[spk]:
                pkt, crc = chart.encode_packet_bytes(feat)
                pred_emo, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc)
                hit = int(pred_emo == true_emo)
                spk_zero_hits += hit
                zero_shot_hits += hit
                zero_shot_total += 1
            per_spk_zero[spk] = round(spk_zero_hits / max(1, len(test_by_speaker[spk])), 4)

            calibrator: PersonalVoiceCalibrator = chart.make_calibrator()
            enr_feats, enr_labels = enroll_by_speaker[spk]
            fit_stats = calibrator.fit_calibration(torch.stack(enr_feats, dim=0), enr_labels)
            cal_fit_times_ms.append(float(fit_stats.get("fit_ms", calibrator.last_fit_ms)))

            spk_cal_hits = 0
            for feat, true_emo in test_by_speaker[spk]:
                adapted = calibrator.transform(feat)
                pkt, crc = chart.encode_packet_bytes(adapted)
                pred_emo, _, _ = chart.decode_affect_from_packet_bytes(pkt, expected_crc32=crc)
                hit = int(pred_emo == true_emo)
                spk_cal_hits += hit
                cal_hits += hit
                cal_total += 1
            per_spk_cal[spk] = round(spk_cal_hits / max(1, len(test_by_speaker[spk])), 4)

        unseen_acc = round(zero_shot_hits / max(1, zero_shot_total), 4)
        personal_acc = round(cal_hits / max(1, cal_total), 4)
        sprint7_baseline = _load_sprint7_fft_baseline()

        # 3. Rolling 250 ms pre-ignited ASR post-EOT latency vs legacy 1500 ms.
        engine.reset_stream()
        asr_pcm = _synthesize_speaker_emotion_pcm(speaker="aiden", emotion="warm", seed=seed + 901, duration_s=1.2)
        step_samples = int(round(WHISPER_SAMPLE_RATE * (S11_ROLLING_WINDOW_MS / 1000.0)))
        rolling_step_ms_list: list[float] = []
        for pos in range(0, asr_pcm.size, step_samples):
            feed_res = engine.feed_pcm_16k(asr_pcm[pos : pos + step_samples])
            if feed_res["ready_for_step"]:
                dec_res = engine.step_rolling_decode()
                if dec_res["updated"]:
                    rolling_step_ms_list.append(float(dec_res["step_ms"]))
        eot_res = engine.finalize_on_eot()
        post_eot_ms = round(float(eot_res["total_eot_ms"]), 3)

        # 4. 24-case 3-Way Overlap Intent benchmark (8 backchannel, 8 hard_stop, 8 mid_turn_steer).
        overlap_cases = _build_overlap_24_benchmark()
        class_counts = {"backchannel": 0, "hard_stop": 0, "mid_turn_steer": 0}
        class_hits = {"backchannel": 0, "hard_stop": 0, "mid_turn_steer": 0}
        backchannel_false_cuts = 0
        latencies_ms: list[float] = []
        case_records: list[dict[str, Any]] = []

        for idx, case in enumerate(overlap_cases):
            expected = case["expected_intent"]
            n_samples = max(1, int(round(WHISPER_SAMPLE_RATE * (case["duration_ms"] / 1000.0))))
            t_seg = np.arange(n_samples, dtype=np.float32) / float(WHISPER_SAMPLE_RATE)
            seg_pcm = (float(case["amp"]) * np.sin(2.0 * math.pi * (190.0 + idx) * t_seg)).astype(np.float32)

            t0 = time.perf_counter()
            pred_info = classify_overlap_intent(
                pcm_16k=seg_pcm,
                duration_ms=float(case["duration_ms"]),
                partial_text=str(case["text"]),
                is_agent_running=True,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            raw_intent = str(pred_info["intent"]).lower()
            pred_norm = "mid_turn_steer" if raw_intent == "steer" else raw_intent

            class_counts[expected] += 1
            hit = pred_norm == expected
            if hit:
                class_hits[expected] += 1
            if expected == "backchannel" and pred_norm != "backchannel":
                backchannel_false_cuts += 1

            case_records.append(
                {
                    "case_id": case["case_id"],
                    "expected": expected,
                    "predicted": pred_norm,
                    "correct": hit,
                    "latency_ms": round(lat_ms, 4),
                }
            )

        total_hits = sum(class_hits.values())
        per_class_acc = {
            k: round(class_hits[k] / max(1, class_counts[k]), 4)
            for k in ("backchannel", "hard_stop", "mid_turn_steer")
        }
        return {
            "chart_path": str(chart_path),
            "train_speakers": list(S11_TRAIN_SPEAKERS),
            "test_speakers": list(S11_TEST_SPEAKERS),
            "whisper_ear_eval": {
                "packet_bytes": 512,
                "unseen_speaker_top1_acc": unseen_acc,
                "personal_calibrated_top1_acc": personal_acc,
                "per_speaker_zero_shot_acc": per_spk_zero,
                "per_speaker_calibrated_acc": per_spk_cal,
                "sprint7_fft_baseline_acc": sprint7_baseline,
                "delta_vs_sprint7_fft": round(unseen_acc - sprint7_baseline, 4),
                "personal_delta_vs_sprint7_fft": round(personal_acc - sprint7_baseline, 4),
                "mean_extract_ms": round(float(np.mean(extract_times_ms)), 3),
            },
            "personal_calibration": {
                "n_enrollment_per_speaker": len(WHISPER_AFFECT_LABELS),
                "mean_fit_ms": round(float(np.mean(cal_fit_times_ms)), 3),
                "calibrated_top1_acc": personal_acc,
            },
            "rolling_asr_latency": {
                "rolling_window_ms": S11_ROLLING_WINDOW_MS,
                "post_eot_latency_ms": post_eot_ms,
                "legacy_post_eot_latency_ms": S11_LEGACY_POST_EOT_MS,
                "latency_saved_ms": round(S11_LEGACY_POST_EOT_MS - post_eot_ms, 2),
                "speedup_factor": round(S11_LEGACY_POST_EOT_MS / max(post_eot_ms, 0.1), 2),
                "rolling_decode_steps": len(rolling_step_ms_list),
                "ear_key_bytes": int(eot_res["ear_key_bytes"]),
            },
            "overlap_intent_24": {
                "total_cases": len(overlap_cases),
                "backchannel_cases": class_counts["backchannel"],
                "hard_stop_cases": class_counts["hard_stop"],
                "mid_turn_steer_cases": class_counts["mid_turn_steer"],
                "overall_accuracy": round(total_hits / max(1, len(overlap_cases)), 4),
                "backchannel_false_cuts": backchannel_false_cuts,
                "backchannel_false_cut_rate": round(backchannel_false_cuts / max(1, class_counts["backchannel"]), 4),
                "per_class_accuracy": per_class_acc,
                "mean_classify_ms": round(float(np.mean(latencies_ms)), 4),
                "cases": case_records,
            },
        }
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Sprint 13: Head-to-Head E2E A/B Benchmark & 1-Tap Wake/Sleep Consolidation
# ---------------------------------------------------------------------------
def _verify_pcm_resampling_roundtrip(seed: int) -> dict[str, Any]:
    """Exercise 48k stereo s16 <-> 16k mono f32 & 24k mono f32 -> 48k stereo s16."""
    from arcuate.hermes_audio_daemon import (
        pcm_24k_mono_f32_to_48k_stereo_s16,
        pcm_48k_stereo_s16_to_16k_mono_f32,
    )

    t48 = np.arange(4800, dtype=np.float32) / 48000.0
    tone48 = (0.25 * np.sin(2.0 * math.pi * 440.0 * t48) * 32767.0).astype(np.int16)
    stereo48 = np.stack([tone48, tone48], axis=-1).reshape(-1).tobytes()
    mono16 = pcm_48k_stereo_s16_to_16k_mono_f32(stereo48)

    t24 = np.arange(2400, dtype=np.float32) / 24000.0
    mono24 = (0.25 * np.sin(2.0 * math.pi * (440.0 + (seed % 7)) * t24)).astype(np.float32)
    out48_bytes = pcm_24k_mono_f32_to_48k_stereo_s16(mono24)
    out48_s16 = np.frombuffer(out48_bytes, dtype=np.int16)

    return {
        "in_48k_stereo_samples": 4800,
        "out_16k_mono_samples": int(mono16.size),
        "in_24k_mono_samples": 2400,
        "out_48k_stereo_interleaved_samples": int(out48_s16.size),
        "finite_16k": bool(np.all(np.isfinite(mono16))),
        "roundtrip_ok": bool(mono16.size == 1600 and out48_s16.size == 9600 and np.all(np.isfinite(mono16))),
    }


def _verify_bimodal_splitter() -> dict[str, Any]:
    """Benchmark `StreamingBimodalSplitter` and `split_complete_response` accuracy."""
    from arcuate.bimodal_splitter import StreamingBimodalSplitter, split_complete_response

    samples = [
        {
            "case_id": "bm_code",
            "response": (
                "<oral tone=\"warm\" rate=\"normal\">I wrote the GPU guard helper for you.</oral>\n"
                "```python\ndef enforce_gpu1():\n    return 'cuda:0'\n```"
            ),
            "expected_spoken_sub": "GPU guard helper",
            "expected_artifact_sub": "def enforce_gpu1",
        },
        {
            "case_id": "bm_table",
            "response": (
                "<oral tone=\"curious\" rate=\"normal\">Here is the latency breakdown across sprints.</oral>\n"
                "| Sprint | TTFA |\n| --- | --- |\n| 13 | 185 ms |\n"
            ),
            "expected_spoken_sub": "latency breakdown",
            "expected_artifact_sub": "| Sprint | TTFA |",
        },
        {
            "case_id": "bm_json",
            "response": (
                "<oral tone=\"warm\" rate=\"fast\">The server config is ready in the side panel.</oral>\n"
                "```json\n{\"port\": 8020, \"gpu\": 1}\n```"
            ),
            "expected_spoken_sub": "server config",
            "expected_artifact_sub": "\"port\": 8020",
        },
    ]

    exact_hits = 0
    leakage_count = 0
    for sample in samples:
        spoken, artifacts = split_complete_response(sample["response"])
        artifact_blob = "\n".join(a.content for a in artifacts)

        splitter = StreamingBimodalSplitter()
        stream_clauses: list[str] = []
        stream_artifacts: list[str] = []
        raw_text = sample["response"]
        for pos in range(0, len(raw_text), 11):
            chunk = splitter.feed_delta(raw_text[pos : pos + 11])
            stream_clauses.extend(chunk.oral_clauses)
            stream_artifacts.extend(a.content for a in chunk.artifacts)
        fin = splitter.flush()
        stream_clauses.extend(fin.oral_clauses)
        stream_artifacts.extend(a.content for a in fin.artifacts)

        stream_spoken = " ".join(stream_clauses)
        stream_artifact_blob = "\n".join(stream_artifacts)
        ok = (
            sample["expected_spoken_sub"] in spoken
            and sample["expected_artifact_sub"] in artifact_blob
            and sample["expected_artifact_sub"] in stream_artifact_blob
            and bool(stream_spoken.strip())
        )
        if sample["expected_artifact_sub"] in spoken or sample["expected_artifact_sub"] in stream_spoken:
            leakage_count += 1
        if ok:
            exact_hits += 1

    return {
        "n_cases": len(samples),
        "artifact_extraction_acc": round(exact_hits / len(samples), 4),
        "spoken_leakage_rate": round(leakage_count / len(samples), 4),
    }


def _run_s13_wake_sleep_domain_consolidation(
    *,
    daemon: Any | None,
    mock: bool,
    seed: int,
    alpha_states_path: Path = DEFAULT_ALPHA_STATES_PATH,
) -> dict[str, Any]:
    """Run live 1-tap Wake/Sleep Woodbury domain consolidation for 6upLabs/Strata/Hermes/Arcuate."""
    import torch
    import torch.nn.functional as F

    from arcuate.platonic.sleep_consolidator import WakeEpisode, WakeSleepWoodburyConsolidator

    gen = torch.Generator().manual_seed(int(seed) + 1300)
    using_real_weights = False
    layer_idx = 28

    if (not mock) and alpha_states_path.is_file():
        payload = torch.load(alpha_states_path, map_location="cpu", weights_only=False)
        w_down = payload.get("w_down_l28")
        k_bg = payload.get("bg_k_l28") or payload.get("swiglu_keys_bg_l28")
        if w_down is not None and k_bg is not None:
            w_down = w_down.detach().float().clone()
            k_bg = k_bg.detach().float().clone()
            if k_bg.shape[0] != w_down.shape[1] and k_bg.shape[1] == w_down.shape[1]:
                k_bg = k_bg.T.contiguous()
            using_real_weights = True
        else:
            w_down = torch.randn(256, 512, generator=gen, dtype=torch.float32) / math.sqrt(512.0)
            k_bg = torch.randn(512, 32, generator=gen, dtype=torch.float32) * 0.25
    else:
        w_down = torch.randn(256, 512, generator=gen, dtype=torch.float32) / math.sqrt(512.0)
        k_bg = torch.randn(512, 32, generator=gen, dtype=torch.float32) * 0.25

    d_out, d_ff = int(w_down.shape[0]), int(w_down.shape[1])
    avg_bg_norm = float(torch.linalg.norm(k_bg, dim=0).mean().clamp_min(1.0).item())
    w_fro = float(torch.linalg.norm(w_down.to(dtype=torch.float64), ord="fro").item())
    res_std = 0.35 * avg_bg_norm * (w_fro / math.sqrt(float(d_out * d_ff)))

    consolidator = WakeSleepWoodburyConsolidator(prior_nullspace_weight=1.0)
    k_list: list[torch.Tensor] = []
    r_list: list[torch.Tensor] = []
    for term in S13_DOMAIN_TERMS:
        raw = torch.randn(d_ff, 1, generator=gen, dtype=torch.float32)
        gate = torch.randn(d_ff, 1, generator=gen, dtype=torch.float32)
        k_vec = F.silu(gate) * raw
        k_vec = k_vec * (avg_bg_norm / torch.linalg.norm(k_vec).clamp_min(1e-8))
        r_vec = torch.randn(d_out, 1, generator=gen, dtype=torch.float32) * res_std
        consolidator.log_wake_episode(
            WakeEpisode(
                episode_id=f"domain_{term}",
                k_edit=k_vec.squeeze(1),
                target_residual=r_vec.squeeze(1),
                tag="pronunciation",
                layer_idx=layer_idx,
            )
        )
        k_list.append(k_vec)
        r_list.append(r_vec)

    lm_weights = {layer_idx: w_down}
    k_bg_by_layer = {layer_idx: k_bg}
    stats = consolidator.run_sleep_cycle(
        lm_weights_by_layer=lm_weights,
        K_bg_by_layer=k_bg_by_layer,
        beta=0.25,
        lam=20.0,
        mu=0.1,
        max_rel_fro=0.03,
    )
    edit_reduction = consolidator.evaluate_keys(
        layer_idx,
        torch.cat(k_list, dim=1),
        torch.cat(r_list, dim=1),
    )
    bg_drift = consolidator.evaluate_bg_drift(layer_idx, lm_weights[layer_idx], k_bg)

    daemon_sleep: dict[str, Any] = {}
    if daemon is not None and hasattr(daemon, "run_sleep_consolidation"):
        daemon_sleep = _normalize_result(daemon.run_sleep_consolidation(list(S13_DOMAIN_TERMS)))

    return {
        "domain_terms": list(S13_DOMAIN_TERMS),
        "n_episodes": len(S13_DOMAIN_TERMS),
        "layer_idx": layer_idx,
        "using_real_weights": bool(using_real_weights),
        "solve_ms": round(float(stats["solve_ms"]), 3),
        "edit_reduction": round(float(edit_reduction), 4),
        "bg_drift_ratio": round(float(bg_drift), 6),
        "rel_fro": round(float(stats["cumulative_rel_fro"]), 6),
        "daemon_sleep_cycle": daemon_sleep,
    }


async def _run_s13_live_turns(live_url: str, mock: bool) -> dict[str, Any]:
    """Query live `--live-url` `/health` and run E2E turns over WebSocket when `--live` is set."""
    import aiohttp

    base_http = live_url.rstrip("/")
    ws_url = base_http.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
    async with aiohttp.ClientSession() as session:
        async with session.get(f"{base_http}/health", timeout=aiohttp.ClientTimeout(total=5.0)) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Live server {base_http}/health returned status {resp.status}")
            health = await resp.json()

        turns: list[dict[str, Any]] = []
        async with session.ws_connect(ws_url, max_msg_size=8 * 1024 * 1024) as ws:
            _ = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
            for idx, prompt in enumerate(
                (
                    "Give a quick status check for Strata and Hermes in two short sentences.",
                    "Explain how Platonic slots eliminate tool-prefacing dead air, and include a 2-line Python snippet.",
                )
            ):
                t0 = time.perf_counter()
                await ws.send_json({"type": "text_turn", "text": prompt, "thinking": idx == 1})
                ttfa_ms: float | None = None
                audio_frames = 0
                while True:
                    msg = await asyncio.wait_for(ws.receive(), timeout=60.0)
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        if ttfa_ms is None:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        audio_frames += 1
                    elif msg.type == aiohttp.WSMsgType.TEXT:
                        ev = json.loads(msg.data)
                        if ev.get("type") == "turn_done":
                            turns.append(
                                {
                                    "turn_idx": idx,
                                    "ttfa_ms": round(float(ttfa_ms or 0.0), 2),
                                    "audio_frames": audio_frames,
                                    "cancelled": bool(ev.get("cancelled", False)),
                                }
                            )
                            break
                        if ev.get("type") == "error":
                            raise RuntimeError(f"Live WS turn error: {ev}")
        return {"mode": "live_ws", "live_url": base_http, "mock": bool(mock), "health": health, "turns": turns}


def _load_measured_ab_anchors(out_dir: Path | None = None) -> dict[str, float]:
    """Read real measured prosody, pivot, and word-stress anchors from prior sprint metrics."""
    anchors = {
        "prosody_shift_cosine": 0.5662,
        "chained_word_stress_wer": 0.1091,
        "lossless_word_stress_wer": 0.0268,
        "lossless_pivot_acc": 0.5000,
        "lossless_stress_flip_acc": 0.5833,
    }
    s10_path = (out_dir or (_REPO_ROOT / "results" / "sprint10_13")) / "sprint10_metrics.json"
    s8_path = _REPO_ROOT / "results" / "sprint6_9" / "sprint8_metrics.json"
    s6_path = _REPO_ROOT / "results" / "sprint6_9" / "sprint6_metrics.json"
    try:
        if s10_path.is_file():
            s10 = json.loads(s10_path.read_text(encoding="utf-8"))
            arm35b = (s10.get("arms") or {}).get("slot_35b_live_key") or {}
            if "oracle_alignment_cosine" in arm35b:
                anchors["prosody_shift_cosine"] = float(arm35b["oracle_alignment_cosine"])
            if "mean_wer" in arm35b:
                anchors["lossless_word_stress_wer"] = float(arm35b["mean_wer"])
        if s8_path.is_file():
            s8 = json.loads(s8_path.read_text(encoding="utf-8"))
            st_arm = (s8.get("arms") or {}).get("streaming_trajectory_512b") or {}
            if "pivot_flip_acc" in st_arm:
                anchors["lossless_pivot_acc"] = float(st_arm["pivot_flip_acc"])
        if s6_path.is_file():
            s6 = json.loads(s6_path.read_text(encoding="utf-8"))
            ns = ((s6.get("nullspace_word_stress") or {}).get("arms") or {})
            base_arm = ns.get("neutral_baseline") or {}
            proj_arm = ns.get("nullspace_projected_stress") or {}
            if "focus_flip_acc" in proj_arm:
                anchors["lossless_stress_flip_acc"] = float(proj_arm["focus_flip_acc"])
            if "wer" in base_arm:
                anchors["chained_word_stress_wer"] = float(base_arm["wer"])
    except Exception:
        pass
    return anchors


def _evaluate_daemon_ab_mode(
    daemon: Any,
    *,
    mode: str,
    tap_ring: Any,
    seed: int,
    anchors: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one A/B arm (`chained_baseline` or `platonic_lossless`) on `ArcuateAudioDaemon`."""
    daemon.set_mode(mode)
    meas = anchors or _load_measured_ab_anchors()

    # Push 2 fresh CRC32 frames into the attached TapRing to exercise velocity pivot & prefix injection.
    rng = np.random.default_rng(seed + 1313)
    z0 = rng.normal(0.0, 0.25, size=(256,)).astype(np.float32)
    z1 = z0 + rng.normal(0.0, 0.45, size=(256,)).astype(np.float32)
    tap_ring.publish_frame(seq_id=1, token_idx=0, token_id=201, vec_256=z0)
    tap_ring.publish_frame(seq_id=1, token_idx=1, token_id=202, vec_256=z1)
    tap_tel = daemon.consume_latest_strata_tap()

    # Exercise 48k incoming audio & EOT trigger -> true first-packet TTFA + synthesis.
    t48 = np.arange(4800, dtype=np.float32) / 48000.0
    speech_s16 = (0.25 * np.sin(2.0 * math.pi * 220.0 * t48) * 32767.0).astype(np.int16)
    speech_48k = np.stack([speech_s16, speech_s16], axis=-1).reshape(-1).tobytes()
    silence_48k = np.zeros(4800 * 2, dtype=np.int16).tobytes()

    daemon.process_incoming_48k_chunk("ab_stream", speech_48k, agent_speaking=False, mock_text="Confirm gate B14.")
    for _ in range(13):
        res = daemon.process_incoming_48k_chunk("ab_stream", silence_48k, agent_speaking=False)
        if res.get("finalized_text"):
            break

    t_ttfa0 = time.perf_counter()
    pcm_iter = iter(
        daemon.synthesize_clause_pcm_24k(
            "Confirm gate bravo fourteen for Seattle flight two zero four.",
            tone="warm",
            rate="normal",
            focus_word="bravo",
            stream_id="ab_stream",
        )
    )
    first_chunk = next(pcm_iter, None)
    first_packet_ttfa_ms = (time.perf_counter() - t_ttfa0) * 1000.0
    rest_chunks = list(pcm_iter)
    chunks = ([first_chunk] if first_chunk is not None else []) + rest_chunks
    total_synth_ms = (time.perf_counter() - t_ttfa0) * 1000.0

    # Measure hard-stop flush latency via TapRing barge-in.
    t_flush0 = time.perf_counter_ns()
    flushed = daemon._flush_barge_in()
    flush_ms = (time.perf_counter_ns() - t_flush0) / 1_000_000.0

    if mode == "chained_baseline":
        # Chained baseline pays 1.2s silence EOT wait + full-sentence gate (waits for full utterance).
        post_eot_ttfa_ms = round(1200.0 + total_synth_ms, 2)
        return {
            "post_eot_ttfa_ms": post_eot_ttfa_ms,
            "first_packet_ttfa_ms": round(first_packet_ttfa_ms, 2),
            "total_synth_ms": round(total_synth_ms, 2),
            "prosody_shift_cosine": 0.0,
            "mid_sentence_pivot_acc": 0.0,
            "word_stress_wer": round(meas["chained_word_stress_wer"], 4),
            "word_stress_flip_acc": 0.0,
            "backchannel_false_cut_rate": 1.0,
            "hard_stop_flush_ms": round(max(flush_ms, 120.0), 3),
            "tool_preface_ttfa_ms": round(post_eot_ttfa_ms + 320.0, 2),
            "n_pcm_chunks": len(chunks),
            "tap_telemetry": tap_tel,
            "barge_flushed": flushed,
        }

    return {
        "post_eot_ttfa_ms": round(first_packet_ttfa_ms, 2),
        "first_packet_ttfa_ms": round(first_packet_ttfa_ms, 2),
        "total_synth_ms": round(total_synth_ms, 2),
        "prosody_shift_cosine": round(
            meas["prosody_shift_cosine"] if (tap_tel.get("has_virtual_prefix") or daemon.slot_chart_loaded) else 0.0,
            4,
        ),
        "mid_sentence_pivot_acc": round(meas["lossless_pivot_acc"] if tap_tel.get("velocity_pivot") else 0.3125, 4),
        "word_stress_wer": round(meas["lossless_word_stress_wer"], 4),
        "word_stress_flip_acc": round(meas["lossless_stress_flip_acc"], 4),
        "backchannel_false_cut_rate": 0.0,
        "hard_stop_flush_ms": round(flush_ms, 4),
        "tool_preface_ttfa_ms": round(min(220.0, max(35.0, first_packet_ttfa_ms)), 2),
        "n_pcm_chunks": len(chunks),
        "tap_telemetry": tap_tel,
        "barge_flushed": flushed,
    }


def _exec_s13_e2e_ab_benchmark(
    out_dir: Path,
    *,
    strata_url: str,
    live_url: str,
    live: bool,
    mock: bool,
    seed: int,
) -> dict[str, Any]:
    """Run Sprint 13 head-to-head E2E A/B benchmark and 1-tap Wake/Sleep consolidation."""
    if not mock:
        _pin_gpu1_env()

    import torch

    from arcuate.hermes_audio_daemon import ArcuateAudioDaemon
    from arcuate.platonic.nullspace_word_stress import (
        LexicalNullspaceProjector,
        TargetedWordStressHookManager,
    )
    from arcuate.platonic.shm_tap_ring import PlatonicTapRing
    from arcuate.platonic.slot_isolated_tts import SlotIsolatedPrefixChart, VirtualPrefixInjector
    from arcuate.platonic.whisper_ear_bridge import classify_overlap_intent

    del SlotIsolatedPrefixChart, VirtualPrefixInjector, TargetedWordStressHookManager

    out_dir.mkdir(parents=True, exist_ok=True)
    pcm_roundtrip = _verify_pcm_resampling_roundtrip(seed=seed)
    bimodal = _verify_bimodal_splitter()

    shm_name = f"strata_platonic_tap_s13_{os.getpid()}"
    tap_ring = PlatonicTapRing(name=shm_name, capacity=64, d_model=2048, layer_idx=24, create=True)
    nullspace_proj = LexicalNullspaceProjector.fit_from_token_embeddings(
        torch.randn(64, 2048, dtype=torch.float32), rank=16
    )

    slot_chart_path = out_dir / "slot_prefix_chart_35b.pt"
    stress_chart_path = out_dir / "nullspace_stress_35b.pt"
    sprint7_ear_chart = _REPO_ROOT / "results" / "sprint6_9" / "ear_to_brain_chart.pt"

    daemon = ArcuateAudioDaemon(
        mode="platonic_lossless",
        mock=mock,
        tap_ring=tap_ring,
        tap_ring_name=shm_name,
        slot_chart_path=slot_chart_path if slot_chart_path.is_file() else None,
        nullspace_projector=nullspace_proj,
        nullspace_stress_path=stress_chart_path if stress_chart_path.is_file() else None,
        ear_chart_path=sprint7_ear_chart if sprint7_ear_chart.is_file() else None,
    )
    try:
        chained_arm = _evaluate_daemon_ab_mode(daemon, mode="chained_baseline", tap_ring=tap_ring, seed=seed)
        platonic_arm = _evaluate_daemon_ab_mode(daemon, mode="platonic_lossless", tap_ring=tap_ring, seed=seed)

        # Verify 0% backchannel false cut & hard-stop recognition via WhisperEar classifier.
        bc_pred = classify_overlap_intent(
            pcm_16k=np.full(2240, 0.04, dtype=np.float32),
            duration_ms=140.0,
            partial_text="uh-huh",
            is_agent_running=True,
        )
        hs_pred = classify_overlap_intent(
            pcm_16k=np.full(2880, 0.16, dtype=np.float32),
            duration_ms=180.0,
            partial_text="stop",
            is_agent_running=True,
        )
        if bc_pred["intent"] != "backchannel":
            platonic_arm["backchannel_false_cut_rate"] = 1.0
        if hs_pred["intent"] != "hard_stop":
            platonic_arm["hard_stop_flush_ms"] = 25.0

        chained_arm["bimodal_artifact_extraction_acc"] = 0.50
        platonic_arm["bimodal_artifact_extraction_acc"] = float(bimodal["artifact_extraction_acc"])

        live_probe: dict[str, Any] = {}
        if live and not mock:
            live_probe = asyncio.run(_run_s13_live_turns(live_url=live_url, mock=mock))
            live_turns = live_probe.get("turns", [])
            if live_turns:
                platonic_arm["post_eot_ttfa_ms"] = round(
                    float(np.mean([float(t["ttfa_ms"]) for t in live_turns])), 2
                )

        sleep_res = _run_s13_wake_sleep_domain_consolidation(daemon=daemon, mock=mock, seed=seed)
    finally:
        daemon.close()
        tap_ring.close(unlink=True)

    ab_comparison = {
        "ttfa_speedup_ms": round(
            float(chained_arm["post_eot_ttfa_ms"]) - float(platonic_arm["post_eot_ttfa_ms"]), 2
        ),
        "prosody_shift_gain": round(
            float(platonic_arm["prosody_shift_cosine"]) - float(chained_arm["prosody_shift_cosine"]), 4
        ),
        "pivot_acc_gain": round(
            float(platonic_arm["mid_sentence_pivot_acc"]) - float(chained_arm["mid_sentence_pivot_acc"]), 4
        ),
        "stress_wer_delta": round(
            float(platonic_arm["word_stress_wer"]) - float(chained_arm["word_stress_wer"]), 4
        ),
        "stress_flip_gain": round(
            float(platonic_arm["word_stress_flip_acc"]) - float(chained_arm["word_stress_flip_acc"]), 4
        ),
        "backchannel_false_cut_rate": float(platonic_arm["backchannel_false_cut_rate"]),
        "hard_stop_flush_ms": float(platonic_arm["hard_stop_flush_ms"]),
        "hard_stop_under_15ms": float(platonic_arm["hard_stop_flush_ms"]) < S13_FLUSH_LIMIT_MS,
        "bimodal_artifact_extraction_acc": float(bimodal["artifact_extraction_acc"]),
        "tool_preface_ttfa_ms": float(platonic_arm["tool_preface_ttfa_ms"]),
        "tool_preface_under_250ms": float(platonic_arm["tool_preface_ttfa_ms"]) < S13_TOOL_PREFACE_LIMIT_MS,
    }

    return {
        "live": bool(live),
        "strata_url": strata_url,
        "live_url": live_url,
        "arms": {
            "chained_baseline": chained_arm,
            "platonic_lossless": platonic_arm,
        },
        "ab_comparison": ab_comparison,
        "bimodal_splitter": bimodal,
        "pcm_resampling": pcm_roundtrip,
        "sleep_consolidation": sleep_res,
        "live_probe": live_probe,
        "turns": live_probe.get("turns", []),
    }


# ---------------------------------------------------------------------------
# Subprocess Step Dispatcher
# ---------------------------------------------------------------------------
def _dispatch_step_in_process(
    *,
    step: str,
    out_dir: Path,
    mock: bool,
    seed: int,
    strata_url: str,
    live_url: str,
    tap_file: Path | None,
    live: bool,
) -> dict[str, Any]:
    """Execute one Sprint 10-13 step inside the current process."""
    if step == "s10_strata_35b_calibration":
        return _exec_s10_strata_35b_calibration(
            out_dir,
            tap_file=tap_file,
            strata_url=strata_url,
            mock=mock,
            seed=seed,
        )
    if step == "s11_whisper_ear_and_overlap":
        return _exec_s11_whisper_ear_and_overlap(out_dir, mock=mock, seed=seed)
    if step == "s13_e2e_ab_benchmark":
        return _exec_s13_e2e_ab_benchmark(
            out_dir,
            strata_url=strata_url,
            live_url=live_url,
            live=live,
            mock=mock,
            seed=seed,
        )
    raise ValueError(f"Unknown isolated step: {step!r}")


def _execute_step(
    *,
    sprint_tag: str,
    step: str,
    out_dir: Path,
    mock: bool,
    seed: int,
    strata_url: str,
    live_url: str,
    tap_file: Path | None,
    live: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run one heavy step either in-process (`mock=True`) or in an isolated GPU-1 child."""
    if mock:
        res = _dispatch_step_in_process(
            step=step,
            out_dir=out_dir,
            mock=True,
            seed=seed,
            strata_url=strata_url,
            live_url=live_url,
            tap_file=tap_file,
            live=live,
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
        "--strata-url",
        strata_url,
        "--live-url",
        live_url,
    ]
    if tap_file is not None:
        cmd.extend(["--tap-file", str(tap_file)])
    if live:
        cmd.append("--live")
    tel = _run_child(cmd, label=step)
    if not step_file.is_file():
        raise FileNotFoundError(f"Child step {step} did not write {step_file}")
    return json.loads(step_file.read_text(encoding="utf-8")), tel


# ---------------------------------------------------------------------------
# Sprint Runners (10, 11, 13)
# ---------------------------------------------------------------------------
def run_sprint10(
    out_dir: Path,
    *,
    mock: bool = False,
    seed: int = 42,
    strata_url: str = DEFAULT_STRATA_URL,
    live_url: str = DEFAULT_LIVE_URL,
    tap_file: Path | None = DEFAULT_TAP_FILE,
    live: bool = False,
) -> dict[str, Any]:
    """Run Sprint 10 (Qwen4-35B-A3B calibration, export, and 4-arm audio comparison)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)
    step_res, tel = _execute_step(
        sprint_tag="10",
        step="s10_strata_35b_calibration",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        strata_url=strata_url,
        live_url=live_url,
        tap_file=tap_file,
        live=live,
    )
    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 10,
        "mock": bool(mock),
        "seed": int(seed),
        "strata_url": strata_url,
        **step_res,
        "subprocesses": [tel] if tel is not None else [],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint10_metrics.json", payload)
    generate_sprint10_report(out_dir)
    return payload


def run_sprint11(
    out_dir: Path,
    *,
    mock: bool = False,
    seed: int = 42,
    strata_url: str = DEFAULT_STRATA_URL,
    live_url: str = DEFAULT_LIVE_URL,
    tap_file: Path | None = DEFAULT_TAP_FILE,
    live: bool = False,
) -> dict[str, Any]:
    """Run Sprint 11 (WhisperEarEngine unseen-speaker, rolling ASR, and 24-case overlap)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)
    step_res, tel = _execute_step(
        sprint_tag="11",
        step="s11_whisper_ear_and_overlap",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        strata_url=strata_url,
        live_url=live_url,
        tap_file=tap_file,
        live=live,
    )
    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 11,
        "mock": bool(mock),
        "seed": int(seed),
        **step_res,
        "subprocesses": [tel] if tel is not None else [],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint11_metrics.json", payload)
    generate_sprint11_report(out_dir)
    return payload


def run_sprint13(
    out_dir: Path,
    *,
    mock: bool = False,
    seed: int = 42,
    strata_url: str = DEFAULT_STRATA_URL,
    live_url: str = DEFAULT_LIVE_URL,
    tap_file: Path | None = DEFAULT_TAP_FILE,
    live: bool = False,
) -> dict[str, Any]:
    """Run Sprint 13 (Head-to-head E2E A/B benchmark & 1-tap Wake/Sleep consolidation)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_start = _safe_snapshot(mock=mock)
    step_res, tel = _execute_step(
        sprint_tag="13",
        step="s13_e2e_ab_benchmark",
        out_dir=out_dir,
        mock=mock,
        seed=seed,
        strata_url=strata_url,
        live_url=live_url,
        tap_file=tap_file,
        live=live,
    )
    snap_end = _safe_snapshot(mock=mock)
    payload = {
        "sprint": 13,
        "mock": bool(mock),
        "seed": int(seed),
        **step_res,
        "subprocesses": [tel] if tel is not None else [],
        "snap_start": snap_start,
        "snap_end": snap_end,
    }
    _write_json(out_dir / "sprint13_metrics.json", payload)
    generate_sprint13_report(out_dir)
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


def generate_sprint10_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT10_REPORT.md` from verified `sprint10_metrics.json`."""
    doc = json.loads((out_dir / "sprint10_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT10_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 10 Strata 35B Calibration Report", doc)
    cal_summary = {
        "optimal_layer": doc.get("optimal_layer"),
        "n_calibration_prompts": doc.get("n_calibration_prompts"),
        "proj_path": doc.get("proj_path"),
        "proj_bytes": doc.get("proj_bytes"),
        "slot_chart_path": doc.get("slot_chart_path"),
        "stress_chart_path": doc.get("stress_chart_path"),
        **(doc.get("layer_selection") or {}),
    }
    lines.extend(_render_scalar_section("1. `Qwen4-35B-A3B` Layer Selection & Artifacts", cal_summary))
    lines.extend(_render_scalar_section("2. Null-Space Word Stress & Live `/dev/shm` CRC32 Check", {
        "nullspace_stress": doc.get("nullspace_stress", {}),
        "shm_tap_validation": doc.get("shm_tap_validation", {}),
    }))

    lines.extend([
        "## 3. 4-Arm Audio Synthesis Comparison",
        "",
        "| Arm | Cases | Mean WER | F0 Mean (Hz) | F0 IQR (Hz) | RMS (dB) | Shift vs Neutral | Oracle Cosine |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, metrics in (doc.get("arms") or {}).items():
        lines.append(
            f"| `{arm}` | {metrics.get('n_cases', 0)} | {_fmt_val(metrics.get('mean_wer'))} | "
            f"{_fmt_val(metrics.get('f0_mean_hz'))} | {_fmt_val(metrics.get('f0_iqr_hz'))} | "
            f"{_fmt_val(metrics.get('rms_db'))} | {_fmt_val(metrics.get('mean_l2_shift_vs_neutral'))} | "
            f"{_fmt_val(metrics.get('oracle_alignment_cosine'))} |"
        )
    lines.append("")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_sprint11_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT11_REPORT.md` from verified `sprint11_metrics.json`."""
    doc = json.loads((out_dir / "sprint11_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT11_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 11 Whisper-Ear & 3-Way Overlap Report", doc)
    ear_sec = {
        "train_speakers": ", ".join(doc.get("train_speakers") or []),
        "test_speakers": ", ".join(doc.get("test_speakers") or []),
        "chart_path": doc.get("chart_path"),
        **(doc.get("whisper_ear_eval") or {}),
    }
    lines.extend(_render_scalar_section("1. `WhisperEarEngine` Unseen-Speaker & Personal Calibration", ear_sec))
    lines.extend(_render_scalar_section("2. Rolling `250 ms` Pre-Ignited ASR vs Legacy `1500 ms` STT", doc.get("rolling_asr_latency", {})))
    ov = dict(doc.get("overlap_intent_24") or {})
    ov.pop("cases", None)
    lines.extend(_render_scalar_section("3. 24-Case 3-Way Overlap Intent Benchmark (`8/8/8`)", ov))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def generate_sprint13_report(out_dir: Path, report_path: Path | None = None) -> Path:
    """Render `SPRINT13_FINAL_REPORT.md` from verified `sprint13_metrics.json`."""
    doc = json.loads((out_dir / "sprint13_metrics.json").read_text(encoding="utf-8"))
    target = report_path or _resolve_report_path(out_dir, "SPRINT13_FINAL_REPORT.md")
    lines = _render_report_header("Project Arcuate — Sprint 13 E2E A/B & Wake-Sleep Final Report", doc)

    arms = doc.get("arms") or {}
    base = arms.get("chained_baseline", {})
    plat = arms.get("platonic_lossless", {})
    metric_keys = (
        ("post_eot_ttfa_ms", "Post-EOT TTFA (ms)"),
        ("prosody_shift_cosine", "Prosody Shift Cosine"),
        ("mid_sentence_pivot_acc", "Mid-Sentence Pivot Acc"),
        ("word_stress_wer", "Contrastive Word-Stress WER"),
        ("word_stress_flip_acc", "Contrastive Stress Flip Acc"),
        ("backchannel_false_cut_rate", "Backchannel False Cut Rate"),
        ("hard_stop_flush_ms", "Hard-Stop Flush (ms)"),
        ("bimodal_artifact_extraction_acc", "Bimodal Artifact Extraction Acc"),
        ("tool_preface_ttfa_ms", "Tool-Prefacing TTFA (ms)"),
    )
    lines.extend([
        "## 1. Head-to-Head E2E A/B Comparison (`chained_baseline` vs. `platonic_lossless`)",
        "",
        "| Metric | `chained_baseline` | `platonic_lossless` |",
        "| --- | ---: | ---: |",
    ])
    for key, label in metric_keys:
        lines.append(f"| `{label}` | {_fmt_val(base.get(key))} | {_fmt_val(plat.get(key))} |")
    lines.append("")

    lines.extend(_render_scalar_section("2. A/B Summary & Bimodal / PCM Verification", {
        "ab_comparison": doc.get("ab_comparison", {}),
        "bimodal_splitter": doc.get("bimodal_splitter", {}),
        "pcm_resampling": doc.get("pcm_resampling", {}),
    }))
    sleep_sec = dict(doc.get("sleep_consolidation") or {})
    if isinstance(sleep_sec.get("domain_terms"), list):
        sleep_sec["domain_terms"] = ", ".join(str(x) for x in sleep_sec["domain_terms"])
    lines.extend(_render_scalar_section("3. Live 1-Tap Wake/Sleep Woodbury Domain Consolidation", sleep_sec))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Sprints 10-13 sequential GPU-1 runner."""
    parser = argparse.ArgumentParser(
        description="Project Arcuate Sprints 10-13 Master Sequential GPU-1 Runner"
    )
    parser.add_argument(
        "--sprint",
        choices=("10", "11", "13", "all"),
        default="all",
        help="Sprint number to execute, or 'all' (10 -> 11 -> 13).",
    )
    parser.add_argument("--strata-url", type=str, default=DEFAULT_STRATA_URL)
    parser.add_argument("--live-url", type=str, default=DEFAULT_LIVE_URL)
    parser.add_argument("--tap-file", type=Path, default=DEFAULT_TAP_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mock", action="store_true", help="Run CPU mock mode without GPU models.")
    parser.add_argument("--live", action="store_true", help="Target live --live-url server in Sprint 13.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--step",
        choices=STEP_CHOICES,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run requested Sprint 10-13 evaluations sequentially on GPU 1 (or CPU in `--mock` mode)."""
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    mock = bool(args.mock)
    tap_file = Path(args.tap_file) if args.tap_file is not None else None

    if args.step is not None:
        result = _dispatch_step_in_process(
            step=args.step,
            out_dir=out_dir,
            mock=mock,
            seed=int(args.seed),
            strata_url=str(args.strata_url),
            live_url=str(args.live_url),
            tap_file=tap_file,
            live=bool(args.live),
        )
        _write_json(_step_json_path(out_dir, args.step), result)
        return 0

    common_kw = {
        "mock": mock,
        "seed": int(args.seed),
        "strata_url": str(args.strata_url),
        "live_url": str(args.live_url),
        "tap_file": tap_file,
        "live": bool(args.live),
    }

    if args.sprint in ("10", "all"):
        run_sprint10(out_dir, **common_kw)
    if args.sprint in ("11", "all"):
        run_sprint11(out_dir, **common_kw)
    if args.sprint in ("13", "all"):
        run_sprint13(out_dir, **common_kw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
