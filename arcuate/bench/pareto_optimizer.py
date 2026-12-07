"""Multi-objective NSGA-II Pareto optimizer for B2-Fast (`BetaExpressiveBackend` + `PSHPivotController`)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import uuid
from typing import Any, Mapping, Sequence

import optuna

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.bench.if_bench import IFBenchCase, build_if_bench_dataset
from arcuate.bench.metrics import (
    compute_perceived_latency,
    score_acoustics,
    score_entity_fidelity,
    score_self_repair,
)

MAX_RTF: float = 0.85
MAX_VRAM_MIB: float = 22.8 * 1024.0  # 23347.2 MiB

DEFAULT_OUTPUT_DIR: Path = _REPO_ROOT / "results" / "sprint3"
DEFAULT_DATASET_DIR: Path = _REPO_ROOT / "results" / "sprint2" / "dataset"
DEFAULT_BASELINE_METRICS_PATH: Path = _REPO_ROOT / "results" / "sprint2" / "ablation_metrics.json"

CORE_CATEGORIES: tuple[str, ...] = (
    "nonce_entities",
    "numeric_dates",
    "emotion_directives",
    "barge_in_resumption",
    "thought_change_self_repair",
)

WAIT_MS_BY_CATEGORY: dict[str, float] = {
    "nonce_entities": 250.0,
    "numeric_dates": 250.0,
    "emotion_directives": 750.0,
    "barge_in_resumption": 0.0,
    "thought_change_self_repair": 450.0,
}

DEFAULT_B2_BASELINE_PARAMS: dict[str, Any] = {
    "first_packet_frames": 2,
    "packet_frames": 4,
    "min_first_clause_chars": 12,
    "crossfade_ms": 5.0,
    "temperature": 0.70,
    "top_p": 0.90,
    "repetition_penalty": 1.05,
    "stall_threshold_ms": 180.0,
    "stall_gain": 1.0,
}


def _pin_gpu1_env() -> None:
    """Pin GPU-1 isolation and thread limits prior to importing torch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ.setdefault("NO_TORCH_COMPILE", "1")


def _clear_gpu_cache() -> None:
    """Release temporary CUDA allocations between optimization trials."""
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_or_build_if_bench_cases(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> list[IFBenchCase]:
    """Load IF-Bench v1.1 manifest if present, otherwise build a deterministic dataset."""
    ds_path = Path(dataset_dir)
    for candidate_name in ("manifest_v1_1.json", "manifest.json"):
        candidate = ds_path / candidate_name
        if candidate.is_file():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            return [IFBenchCase(**item) for item in raw]

    fallback_dir = Path(output_dir) / "dataset"
    cases = build_if_bench_dataset(fallback_dir, version="v1.1")
    (fallback_dir / "manifest_v1_1.json").write_text(
        json.dumps([asdict(c) for c in cases], indent=2),
        encoding="utf-8",
    )
    return cases


def select_stratified_cases(
    cases: Sequence[IFBenchCase],
    n_cases: int = 8,
    seed: int = 42,
) -> list[IFBenchCase]:
    """Select a stratified subset of `IFBenchCase` covering all core categories."""
    if n_cases < 1:
        raise ValueError(f"n_cases must be >= 1, got {n_cases}")
    if not cases:
        raise ValueError("Cannot select stratified cases from an empty sequence.")

    grouped: dict[str, list[IFBenchCase]] = defaultdict(list)
    for case in cases:
        grouped[case.category].append(case)

    ordered_cats = [cat for cat in CORE_CATEGORIES if cat in grouped]
    for cat in sorted(grouped):
        if cat not in ordered_cats:
            ordered_cats.append(cat)

    rng = random.Random(seed)
    shuffled_groups: dict[str, list[IFBenchCase]] = {}
    for cat in ordered_cats:
        items = list(grouped[cat])
        rng.shuffle(items)
        shuffled_groups[cat] = items

    selected: list[IFBenchCase] = []
    target_count = min(n_cases, len(cases))
    round_idx = 0
    while len(selected) < target_count:
        added_this_round = False
        for cat in ordered_cats:
            if len(selected) >= target_count:
                break
            pool = shuffled_groups[cat]
            if round_idx < len(pool):
                selected.append(pool[round_idx])
                added_this_round = True
        if not added_this_round:
            break
        round_idx += 1
    return selected


def suggest_b2_params(trial: optuna.Trial) -> dict[str, Any]:
    """Sample a B2-Fast runtime configuration from the Optuna search space."""
    return {
        "first_packet_frames": int(trial.suggest_int("first_packet_frames", 1, 4)),
        "packet_frames": int(trial.suggest_int("packet_frames", 2, 8)),
        "min_first_clause_chars": int(trial.suggest_int("min_first_clause_chars", 8, 28, step=4)),
        "crossfade_ms": float(trial.suggest_float("crossfade_ms", 2.0, 14.0, step=1.0)),
        "temperature": float(trial.suggest_float("temperature", 0.45, 0.95, step=0.05)),
        "top_p": float(trial.suggest_float("top_p", 0.75, 1.00, step=0.05)),
        "repetition_penalty": float(trial.suggest_float("repetition_penalty", 1.00, 1.20, step=0.02)),
        "stall_threshold_ms": float(trial.suggest_float("stall_threshold_ms", 120.0, 320.0, step=20.0)),
        "stall_gain": float(trial.suggest_float("stall_gain", 0.60, 1.20, step=0.10)),
    }


def _normalize_b2_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize B2-Fast config fields with safe defaults and concrete numeric types."""
    merged = dict(DEFAULT_B2_BASELINE_PARAMS)
    merged.update(dict(cfg))
    return {
        "first_packet_frames": max(1, int(merged["first_packet_frames"])),
        "packet_frames": max(1, int(merged["packet_frames"])),
        "min_first_clause_chars": max(4, int(merged["min_first_clause_chars"])),
        "crossfade_ms": max(0.0, float(merged["crossfade_ms"])),
        "temperature": float(merged["temperature"]),
        "top_p": float(merged["top_p"]),
        "repetition_penalty": float(merged["repetition_penalty"]),
        "stall_threshold_ms": max(0.0, float(merged["stall_threshold_ms"])),
        "stall_gain": max(0.0, float(merged["stall_gain"])),
    }


def apply_b2_config(backend: Any, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Apply a B2-Fast runtime config via `set_runtime_config(cfg)` and/or direct attributes."""
    normalized = _normalize_b2_config(cfg)

    if hasattr(backend, "set_runtime_config") and callable(backend.set_runtime_config):
        backend.set_runtime_config(dict(normalized))

    backend.streaming = True
    backend.oralize = True
    backend.first_packet_frames = normalized["first_packet_frames"]
    backend.packet_frames = normalized["packet_frames"]
    backend.runtime_config = dict(normalized)

    optional_attrs = (
        "min_first_clause_chars",
        "crossfade_ms",
        "temperature",
        "top_p",
        "repetition_penalty",
        "stall_threshold_ms",
        "stall_gain",
    )
    for attr in optional_attrs:
        setattr(backend, attr, normalized[attr])

    if hasattr(backend, "crossfade_samples"):
        backend.crossfade_samples = int(round(normalized["crossfade_ms"] * 24.0))

    gen_kwargs = getattr(backend, "generation_kwargs", None)
    if isinstance(gen_kwargs, dict):
        gen_kwargs.update(
            {
                "temperature": normalized["temperature"],
                "top_p": normalized["top_p"],
                "repetition_penalty": normalized["repetition_penalty"],
            }
        )

    psh = getattr(backend, "psh_controller", None)
    if psh is not None:
        if hasattr(psh, "set_runtime_config") and callable(psh.set_runtime_config):
            psh.set_runtime_config(dict(normalized))
        psh.runtime_config = dict(normalized)
        for attr in ("stall_threshold_ms", "stall_gain"):
            setattr(psh, attr, normalized[attr])

    return normalized


def _instantiate_beta_backend(cfg: Mapping[str, Any] | None = None) -> Any:
    """Instantiate `BetaExpressiveBackend` cleanly across current and extended signatures."""
    from arcuate.backends.beta_expressive import BetaExpressiveBackend
    from arcuate.psh_pivot import PSHPivotController

    normalized = _normalize_b2_config(cfg or {})
    sig = inspect.signature(BetaExpressiveBackend.__init__)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs: dict[str, Any] = {
        "enable_turn_ears": True,
        "streaming": True,
        "oralize": True,
        "psh_controller": PSHPivotController(),
        **normalized,
    }
    init_kwargs = {
        k: v
        for k, v in candidate_kwargs.items()
        if accepts_var_kw or (k in params and k != "self")
    }
    backend = BetaExpressiveBackend(**init_kwargs)
    apply_b2_config(backend, normalized)
    return backend


def compute_case_q_sem(
    fidelity: Mapping[str, Any],
    self_repair: Mapping[str, Any] | None = None,
) -> float:
    """Compute bounded `[0, 1]` semantic/ASR preservation score `Q_sem` for one case."""
    recall = float(fidelity.get("entity_recall", 0.0))
    wer = max(0.0, float(fidelity.get("entity_wer", 1.0)))
    span_em = float(fidelity.get("span_em", 0.0))

    base = 0.50 * recall + 0.35 * max(0.0, 1.0 - min(1.0, wer)) + 0.15 * span_em
    if self_repair is not None:
        coherent = 1.0 if self_repair.get("self_repair_coherent", False) else 0.0
        base = 0.80 * base + 0.20 * coherent
    return float(max(0.0, min(1.0, base)))


def compute_case_q_emo(
    acoustics: Mapping[str, Any],
    case: IFBenchCase,
) -> float:
    """Compute bounded `[0, 1]` expressive prosody/emotion adherence score `Q_emo`."""
    f0_iqr = max(0.0, float(acoustics.get("f0_iqr_hz", 0.0)))
    seam_jerk = acoustics.get("seam_jerk")
    jerk_val = max(0.0, float(seam_jerk)) if seam_jerk is not None else 0.0
    clipped_ratio = max(0.0, float(acoustics.get("clipped_ratio", 0.0)))
    rms_db = float(acoustics.get("rms_db", -100.0))
    duration_s = max(0.0, float(acoustics.get("duration_s", 0.0)))

    # Normalize expressive F0 interquartile range against a 75 Hz expressive target.
    f0_score = min(1.0, f0_iqr / 75.0)
    seam_score = max(0.0, 1.0 - (jerk_val / 30.0))
    signal_clean = max(0.0, 1.0 - 5.0 * clipped_ratio)
    if rms_db < -45.0:
        signal_clean *= 0.25

    score = 0.50 * f0_score + 0.35 * seam_score + 0.15 * signal_clean

    # Reward rate/expressivity consistency on emotion_directives turns.
    if case.category == "emotion_directives" and duration_s > 0.0:
        word_count = max(1, len(case.brain_oral_text.split()))
        wps = word_count / duration_s
        if case.rate == "slow":
            rate_align = 1.0 if wps <= 3.0 else max(0.4, 1.0 - 0.25 * (wps - 3.0))
        elif case.rate == "fast":
            rate_align = 1.0 if wps >= 2.4 else max(0.4, wps / 2.4)
        else:
            rate_align = 1.0 if 1.8 <= wps <= 3.8 else 0.75
        score = 0.85 * score + 0.15 * rate_align

    return float(max(0.0, min(1.0, score)))


def _build_b2_turn_kwargs(case: IFBenchCase, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Build consistent per-case `synthesize_span_turn` kwargs for B2-Fast."""
    is_barge = case.category == "barge_in_resumption"
    is_repair = case.category == "thought_change_self_repair"
    predicted_wait = WAIT_MS_BY_CATEGORY.get(case.category, 0.0)
    if predicted_wait > 0.0 and predicted_wait < float(cfg["stall_threshold_ms"]):
        predicted_wait = 0.0

    brain_text = case.brain_oral_text
    if is_repair and case.corrected_entity:
        for sep in ("\u2014actually,", "\u2014wait,", ", or more specifically,", "\u2014oh, got it,"):
            idx = brain_text.lower().find(sep.lower())
            if idx != -1:
                # Extract the post-pivot grounded continuation just like Sprint 2 B2.
                tail = brain_text[idx:].split(",", 1)[-1].strip()
                if tail:
                    brain_text = tail
                break

    return {
        "brain_oral_text": brain_text,
        "barge_in_at_s": case.barge_in_at_s if is_barge else None,
        "barge_in_wav": case.barge_in_wav_path if is_barge else None,
        "predicted_wait_ms": predicted_wait,
        "is_thinking": False,
        "speculative_lead": case.speculative_lead if is_repair else None,
        "user_addendum": case.user_addendum if is_repair else None,
        "force_self_repair": False,
    }


def evaluate_trial_real(
    backend: Any,
    evaluator: Any,
    cases: Sequence[IFBenchCase],
    cfg: Mapping[str, Any],
    work_dir: Path,
    shm_bus: Any = None,
) -> dict[str, Any]:
    """Evaluate a B2-Fast configuration using the preloaded GPU-1 backend and Whisper scorer."""
    import torch
    from arcuate.gpu_guard import snapshot_resources

    normalized = apply_b2_config(backend, cfg)
    work_dir.mkdir(parents=True, exist_ok=True)

    q_sem_vals: list[float] = []
    q_emo_vals: list[float] = []
    l_perc_vals: list[float] = []
    rtf_vals: list[float] = []
    peak_vram_mib = 0.0

    for case in cases:
        turn_kwargs = _build_b2_turn_kwargs(case, normalized)
        out_wav = work_dir / f"{case.case_id}.wav"
        res = backend.synthesize_span_turn(
            case_id=case.case_id,
            user_prompt_wav=case.user_wav_path,
            tone=case.tone,
            rate=case.rate,
            out_wav_path=out_wav,
            shm_bus=shm_bus,
            **turn_kwargs,
        )
        asr = evaluator.transcribe(out_wav, language="en")
        asr_text = str(asr.get("text", ""))
        fidelity = score_entity_fidelity(asr_text, case.target_entities)
        dur = float(getattr(res, "duration_s", 0.0))
        acoustics = score_acoustics(
            out_wav,
            boundary_sec=(dur * 0.5 if dur >= 0.4 else None),
        )
        self_repair = (
            score_self_repair(
                asr_text,
                wrong_entity=case.wrong_entity,
                corrected_entity=case.corrected_entity,
                expected_pivot_markers=case.expected_pivot_markers,
            )
            if case.category == "thought_change_self_repair"
            else None
        )
        unrepaired = bool(self_repair is not None and not self_repair["self_repair_coherent"])
        l_perc_ms = compute_perceived_latency(
            floor_claim_ms=getattr(res, "floor_claim_ms", None),
            voice_ttfa_ms=float(getattr(res, "ttfa_ms", 0.0)),
            stall_kind=str(getattr(res, "stall_kind", "direct")),
            has_dead_air_seam=False,
            repeat_filler=False,
            unrepaired_contradiction=unrepaired,
        )

        q_sem_vals.append(compute_case_q_sem(fidelity, self_repair=self_repair))
        q_emo_vals.append(compute_case_q_emo(acoustics, case))
        l_perc_vals.append(float(l_perc_ms))
        rtf_vals.append(float(getattr(res, "rtf", 0.0)))

        torch_peak = (
            torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else 0.0
        )
        try:
            smi_vram = float(snapshot_resources().get("gpu1_used_mib", 0.0))
        except Exception:
            smi_vram = 0.0
        peak_vram_mib = max(peak_vram_mib, float(getattr(res, "peak_gpu1_vram_mib", 0.0)), torch_peak, smi_vram)

    return {
        "Q_sem": round(float(statistics.mean(q_sem_vals)), 6),
        "Q_emo": round(float(statistics.mean(q_emo_vals)), 6),
        "L_perc": round(float(statistics.mean(l_perc_vals)), 3),
        "rtf": round(float(statistics.mean(rtf_vals)), 6),
        "vram_mib": round(float(peak_vram_mib), 2),
    }


def evaluate_trial_mock(
    cases: Sequence[IFBenchCase],
    cfg: Mapping[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic CPU physics simulator for `--mock` Pareto optimization and tests."""
    p = _normalize_b2_config(cfg)
    first_pkt = p["first_packet_frames"]
    pkt = p["packet_frames"]
    clause_chars = p["min_first_clause_chars"]
    crossfade = p["crossfade_ms"]
    temp = p["temperature"]
    top_p = p["top_p"]
    rep_pen = p["repetition_penalty"]
    stall_thr = p["stall_threshold_ms"]
    stall_gain = p["stall_gain"]

    # Deterministic per-parameter response curves centered around Sprint-2 B2 baselines.
    temp_sem_penalty = 0.22 * max(0.0, temp - 0.62) ** 2 + 0.05 * max(0.0, 0.52 - temp)
    rep_sem_bonus = 0.05 * (1.0 - abs(rep_pen - 1.08) / 0.12)
    top_p_sem_adj = -0.04 * max(0.0, top_p - 0.92) - 0.03 * max(0.0, 0.80 - top_p)
    clause_sem_bonus = 0.03 * min(1.0, (clause_chars - 8) / 16.0)

    # Prosody / emotion adherence improves with expressive temperature, smooth crossfade, and larger context.
    temp_emo_gain = 0.14 * (1.0 - abs(temp - 0.78) / 0.35)
    crossfade_emo = 0.07 * (1.0 - abs(crossfade - 8.0) / 10.0)
    pkt_emo_gain = 0.045 * ((first_pkt - 1) / 3.0) + 0.025 * ((pkt - 2) / 6.0)
    gain_emo = 0.04 * (1.0 - abs(stall_gain - 0.90) / 0.50)

    # Streaming TTFA increases with first_packet_frames (80 ms/frame) and clause wait.
    base_ttfa_ms = 32.0 + first_pkt * 38.0 + clause_chars * 1.45 + pkt * 4.5

    # Decoder overlap overhead raises RTF for tiny packets/clauses; extreme settings can exceed 0.85.
    rtf = (
        0.38
        + 0.22 * (1.0 / max(1, first_pkt))
        + 0.28 * (1.0 / max(1, pkt))
        + 0.14 * max(0.0, 12.0 - clause_chars) / 4.0
        + 0.04 * max(0.0, rep_pen - 1.0)
    )

    # Peak GPU-1 VRAM stays well within 22.8 GiB (~4900-5450 MiB, matching Sprint-2 B2 4927 MiB).
    vram_mib = 4880.0 + 42.0 * first_pkt + 28.0 * pkt + 15.0 * max(0.0, crossfade - 5.0)

    q_sem_vals: list[float] = []
    q_emo_vals: list[float] = []
    l_perc_vals: list[float] = []

    for idx, case in enumerate(cases):
        cat_jitter = ((seed + idx * 17 + len(case.case_id)) % 11 - 5) * 0.0025
        case_sem = 0.855 + rep_sem_bonus + top_p_sem_adj + clause_sem_bonus - temp_sem_penalty + cat_jitter
        case_emo = 0.675 + temp_emo_gain + crossfade_emo + pkt_emo_gain + gain_emo - cat_jitter * 0.5

        wait_ms = WAIT_MS_BY_CATEGORY.get(case.category, 0.0)
        if wait_ms > 0.0 and wait_ms >= stall_thr:
            floor_claim_ms = 12.0 + max(0.0, stall_thr - 120.0) * 0.12
            stall_kind = "in_breath" if wait_ms <= 550.0 else "um_lengthened"
            voice_ttfa_ms = base_ttfa_ms + (28.0 if stall_kind == "um_lengthened" else 12.0)
        else:
            floor_claim_ms = None
            stall_kind = "direct"
            voice_ttfa_ms = base_ttfa_ms + (wait_ms * 0.35 if wait_ms > 0.0 else 0.0)

        unrepaired = case.category == "thought_change_self_repair" and case_sem < 0.72
        l_perc = compute_perceived_latency(
            floor_claim_ms=floor_claim_ms,
            voice_ttfa_ms=voice_ttfa_ms,
            stall_kind=stall_kind,
            has_dead_air_seam=crossfade < 3.0,
            repeat_filler=False,
            unrepaired_contradiction=unrepaired,
        )

        q_sem_vals.append(max(0.0, min(1.0, case_sem)))
        q_emo_vals.append(max(0.0, min(1.0, case_emo)))
        l_perc_vals.append(float(l_perc))

    return {
        "Q_sem": round(float(statistics.mean(q_sem_vals)), 6),
        "Q_emo": round(float(statistics.mean(q_emo_vals)), 6),
        "L_perc": round(float(statistics.mean(l_perc_vals)), 3),
        "rtf": round(float(rtf), 6),
        "vram_mib": round(float(vram_mib), 2),
    }


def is_trial_feasible(
    trial_record: Mapping[str, Any],
    max_rtf: float = MAX_RTF,
    max_vram_mib: float = MAX_VRAM_MIB,
) -> bool:
    """Return True iff trial satisfies both `RTF <= max_rtf` and `vram_mib <= max_vram_mib`."""
    return (
        float(trial_record["rtf"]) <= float(max_rtf)
        and float(trial_record["vram_mib"]) <= float(max_vram_mib)
    )


def _dominates(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Return True if trial `a` Pareto-dominates `b` for `(max Q_sem, max Q_emo, min L_perc)`."""
    a_sem, a_emo, a_lat = float(a["Q_sem"]), float(a["Q_emo"]), float(a["L_perc"])
    b_sem, b_emo, b_lat = float(b["Q_sem"]), float(b["Q_emo"]), float(b["L_perc"])
    no_worse = (a_sem >= b_sem) and (a_emo >= b_emo) and (a_lat <= b_lat)
    strictly_better = (a_sem > b_sem) or (a_emo > b_emo) or (a_lat < b_lat)
    return bool(no_worse and strictly_better)


def compute_pareto_front(
    trials: Sequence[Mapping[str, Any]],
    max_rtf: float = MAX_RTF,
    max_vram_mib: float = MAX_VRAM_MIB,
) -> list[int]:
    """Return `trial_number` list forming the feasible non-dominated Pareto front."""
    feasible = [t for t in trials if is_trial_feasible(t, max_rtf=max_rtf, max_vram_mib=max_vram_mib)]
    pareto_nums: list[int] = []
    for cand in feasible:
        dominated = any(
            other is not cand and _dominates(other, cand)
            for other in feasible
        )
        if not dominated:
            pareto_nums.append(int(cand["trial_number"]))
    return pareto_nums


def _constraint_violation_score(
    trial: Mapping[str, Any],
    max_rtf: float = MAX_RTF,
    max_vram_mib: float = MAX_VRAM_MIB,
) -> float:
    """Compute normalized positive hard-constraint violation (0.0 when feasible)."""
    rtf_viol = max(0.0, float(trial["rtf"]) - max_rtf) / max(1e-6, max_rtf)
    vram_viol = max(0.0, float(trial["vram_mib"]) - max_vram_mib) / max(1.0, max_vram_mib)
    return float(rtf_viol + vram_viol)


def select_utopian_knee(
    trials: Sequence[Mapping[str, Any]],
    max_rtf: float = MAX_RTF,
    max_vram_mib: float = MAX_VRAM_MIB,
) -> dict[str, Any]:
    """Select the utopian-distance knee on the feasible Pareto front `(Q_sem, Q_emo, -L_perc)`."""
    if not trials:
        raise ValueError("Cannot select utopian knee from an empty trial sequence.")

    pareto_nums = compute_pareto_front(trials, max_rtf=max_rtf, max_vram_mib=max_vram_mib)
    pareto_set = set(pareto_nums)
    front = [t for t in trials if int(t["trial_number"]) in pareto_set]

    if not front:
        # Safe fallback when 0 trials satisfy hard constraints: pick minimum constraint violation.
        ranked = sorted(
            trials,
            key=lambda t: (
                _constraint_violation_score(t, max_rtf=max_rtf, max_vram_mib=max_vram_mib),
                -float(t["Q_sem"]),
                -float(t["Q_emo"]),
                float(t["L_perc"]),
                int(t["trial_number"]),
            ),
        )
        chosen = ranked[0]
        return {
            "optimal_trial_number": int(chosen["trial_number"]),
            "pareto_trial_numbers": [],
            "utopian_distance": None,
            "utopian_normalized": None,
            "pareto_distances": {},
            "fallback_used": True,
        }

    q_sems = [float(t["Q_sem"]) for t in front]
    q_emos = [float(t["Q_emo"]) for t in front]
    neg_lats = [-float(t["L_perc"]) for t in front]

    sem_min, sem_max = min(q_sems), max(q_sems)
    emo_min, emo_max = min(q_emos), max(q_emos)
    lat_min, lat_max = min(neg_lats), max(neg_lats)

    def _minmax(val: float, lo: float, hi: float) -> float:
        return (val - lo) / (hi - lo) if hi > lo else 1.0

    scored_front: list[tuple[float, dict[str, float], Mapping[str, Any]]] = []
    pareto_distances: dict[int, float] = {}
    for t in front:
        sem_n = _minmax(float(t["Q_sem"]), sem_min, sem_max)
        emo_n = _minmax(float(t["Q_emo"]), emo_min, emo_max)
        lat_n = _minmax(-float(t["L_perc"]), lat_min, lat_max)
        dist = math.sqrt((1.0 - sem_n) ** 2 + (1.0 - emo_n) ** 2 + (1.0 - lat_n) ** 2)
        t_num = int(t["trial_number"])
        pareto_distances[t_num] = round(dist, 6)
        scored_front.append(
            (
                dist,
                {
                    "Q_sem_norm": round(sem_n, 6),
                    "Q_emo_norm": round(emo_n, 6),
                    "L_perc_norm": round(lat_n, 6),
                },
                t,
            )
        )

    scored_front.sort(
        key=lambda item: (
            item[0],
            -float(item[2]["Q_sem"]),
            -float(item[2]["Q_emo"]),
            float(item[2]["L_perc"]),
            int(item[2]["trial_number"]),
        )
    )
    best_dist, best_norm, best_trial = scored_front[0]
    return {
        "optimal_trial_number": int(best_trial["trial_number"]),
        "pareto_trial_numbers": pareto_nums,
        "utopian_distance": round(float(best_dist), 6),
        "utopian_normalized": best_norm,
        "pareto_distances": pareto_distances,
        "fallback_used": False,
    }


def _load_b2_baseline_metadata(baseline_metrics_path: str | Path) -> dict[str, Any]:
    """Load Sprint-2 B2 baseline reference metrics if available, else return static baseline."""
    path = Path(baseline_metrics_path)
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        b2_overall = doc.get("arms", {}).get("B2", {}).get("overall")
        if isinstance(b2_overall, dict):
            recall = float(b2_overall.get("entity_recall_mean", 0.6733))
            wer = float(b2_overall.get("entity_wer_mean", 0.164))
            span_em = float(b2_overall.get("span_em_rate", 0.44))
            q_sem_est = max(0.0, min(1.0, 0.50 * recall + 0.35 * max(0.0, 1.0 - wer) + 0.15 * span_em))
            f0_iqr = float(b2_overall.get("f0_iqr_hz_mean", 61.69))
            seam_jerk = float(b2_overall.get("seam_jerk_mean", 12.43))
            q_emo_est = max(
                0.0,
                min(1.0, 0.50 * min(1.0, f0_iqr / 75.0) + 0.35 * max(0.0, 1.0 - seam_jerk / 30.0) + 0.15),
            )
            return {
                "baseline_arm": "B2",
                "baseline_source": str(path),
                "baseline_params": dict(DEFAULT_B2_BASELINE_PARAMS),
                "baseline_metrics": {
                    "Q_sem_est": round(q_sem_est, 6),
                    "Q_emo_est": round(q_emo_est, 6),
                    "L_perc": float(b2_overall.get("l_perc_ms_mean", 601.1)),
                    "rtf": float(b2_overall.get("rtf_mean", 0.4794)),
                    "vram_mib": float(b2_overall.get("peak_gpu1_vram_mib_max", 4927.0)),
                    "entity_wer_mean": wer,
                    "entity_recall_mean": recall,
                    "span_em_rate": span_em,
                    "f0_iqr_hz_mean": f0_iqr,
                },
            }

    return {
        "baseline_arm": "B2",
        "baseline_source": "static_sprint2_default",
        "baseline_params": dict(DEFAULT_B2_BASELINE_PARAMS),
        "baseline_metrics": {
            "Q_sem_est": 0.69525,
            "Q_emo_est": 0.76625,
            "L_perc": 601.1,
            "rtf": 0.4794,
            "vram_mib": 4927.0,
        },
    }


def run_pareto_optimization(
    n_trials: int = 24,
    n_cases: int = 8,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    mock: bool = False,
    seed: int = 42,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    baseline_metrics_path: str | Path = DEFAULT_BASELINE_METRICS_PATH,
) -> dict[str, Any]:
    """Run NSGA-II 3-objective Pareto optimization over `B2-Fast` and export Sprint-3 JSONs."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_cases = load_or_build_if_bench_cases(dataset_dir=dataset_dir, output_dir=out_path)
    selected_cases = select_stratified_cases(all_cases, n_cases=n_cases, seed=seed)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.NSGAIISampler(seed=seed)
    study = optuna.create_study(
        study_name="arcuate_b2_fast_pareto",
        directions=["maximize", "maximize", "minimize"],
        sampler=sampler,
    )

    backend: Any = None
    evaluator: Any = None
    shm_bus: Any = None
    trial_records: list[dict[str, Any]] = []

    if not mock:
        _pin_gpu1_env()
        from arcuate.shm_bus import ShmAvatarBus
        from arcuate.turn_ears import WhisperEvaluator

        backend = _instantiate_beta_backend()
        backend.load()
        evaluator = WhisperEvaluator("turbo")
        shm_bus = ShmAvatarBus(
            name=f"arcuate_pareto_{uuid.uuid4().hex[:8]}",
            capacity_frames=1024,
            create=True,
        )

    tmp_eval_dir = out_path / "_tmp_trial_wavs"

    try:
        def _objective(trial: optuna.Trial) -> tuple[float, float, float]:
            cfg = suggest_b2_params(trial)
            try:
                if mock:
                    metrics = evaluate_trial_mock(selected_cases, cfg, seed=seed)
                else:
                    metrics = evaluate_trial_real(
                        backend=backend,
                        evaluator=evaluator,
                        cases=selected_cases,
                        cfg=cfg,
                        work_dir=tmp_eval_dir / f"trial_{trial.number:03d}",
                        shm_bus=shm_bus,
                    )
            finally:
                if not mock:
                    _clear_gpu_cache()

            rtf = float(metrics["rtf"])
            vram_mib = float(metrics["vram_mib"])
            rtf_viol = rtf - MAX_RTF
            vram_viol = vram_mib - MAX_VRAM_MIB
            trial.set_constraint("rtf", rtf_viol)
            trial.set_constraint("vram_mib", vram_viol)

            feasible = is_trial_feasible(metrics)
            trial.set_user_attr("rtf", rtf)
            trial.set_user_attr("vram_mib", vram_mib)
            trial.set_user_attr("feasible", feasible)

            trial_records.append(
                {
                    "trial_number": int(trial.number),
                    "params": dict(cfg),
                    "Q_sem": float(metrics["Q_sem"]),
                    "Q_emo": float(metrics["Q_emo"]),
                    "L_perc": float(metrics["L_perc"]),
                    "rtf": rtf,
                    "vram_mib": vram_mib,
                    "feasible": bool(feasible),
                    "is_pareto": False,
                    "is_optimal": False,
                    "constraint_violations": {
                        "rtf": round(rtf_viol, 6),
                        "vram_mib": round(vram_viol, 2),
                    },
                }
            )
            return float(metrics["Q_sem"]), float(metrics["Q_emo"]), float(metrics["L_perc"])

        study.optimize(_objective, n_trials=n_trials)
    finally:
        if shm_bus is not None:
            shm_bus.close(unlink=True)
        if evaluator is not None:
            evaluator.close()
        if backend is not None:
            backend.close()
        if not mock:
            _clear_gpu_cache()

    knee = select_utopian_knee(trial_records)
    pareto_set = set(knee["pareto_trial_numbers"])
    opt_num = int(knee["optimal_trial_number"])

    optimal_record: dict[str, Any] | None = None
    for rec in trial_records:
        t_num = int(rec["trial_number"])
        rec["is_pareto"] = t_num in pareto_set
        rec["is_optimal"] = t_num == opt_num
        if t_num in knee["pareto_distances"]:
            rec["utopian_distance"] = knee["pareto_distances"][t_num]
        if rec["is_optimal"]:
            optimal_record = rec

    assert optimal_record is not None

    feasible_count = sum(1 for r in trial_records if r["feasible"])
    case_ids = [c.case_id for c in selected_cases]
    categories = [c.category for c in selected_cases]

    trials_payload = {
        "metadata": {
            "seed": int(seed),
            "n_trials": int(n_trials),
            "n_cases": len(selected_cases),
            "case_ids": case_ids,
            "categories": categories,
            "mock": bool(mock),
            "constraints": {
                "max_rtf": MAX_RTF,
                "max_vram_mib": MAX_VRAM_MIB,
            },
            "feasible_count": int(feasible_count),
            "pareto_count": len(pareto_set),
        },
        "trials": trial_records,
    }
    trials_path = out_path / "pareto_trials.json"
    trials_path.write_text(json.dumps(trials_payload, indent=2), encoding="utf-8")

    baseline_meta = _load_b2_baseline_metadata(baseline_metrics_path)
    base_m = baseline_meta["baseline_metrics"]
    baseline_meta["deltas"] = {
        "Q_sem_delta": round(optimal_record["Q_sem"] - float(base_m["Q_sem_est"]), 6),
        "Q_emo_delta": round(optimal_record["Q_emo"] - float(base_m["Q_emo_est"]), 6),
        "L_perc_delta_ms": round(optimal_record["L_perc"] - float(base_m["L_perc"]), 3),
        "rtf_delta": round(optimal_record["rtf"] - float(base_m["rtf"]), 6),
    }

    optimal_payload = {
        "trial_number": opt_num,
        "params": dict(optimal_record["params"]),
        "metrics": {
            "Q_sem": optimal_record["Q_sem"],
            "Q_emo": optimal_record["Q_emo"],
            "L_perc": optimal_record["L_perc"],
            "rtf": optimal_record["rtf"],
            "vram_mib": optimal_record["vram_mib"],
        },
        "utopian_distance": knee["utopian_distance"],
        "utopian_normalized": knee["utopian_normalized"],
        "feasible": bool(optimal_record["feasible"]),
        "fallback_used": bool(knee["fallback_used"]),
        "pareto_front_size": len(pareto_set),
        "feasible_trials": int(feasible_count),
        "total_trials": len(trial_records),
        "baseline_comparison": baseline_meta,
        "metadata": {
            "seed": int(seed),
            "n_cases": len(selected_cases),
            "case_ids": case_ids,
            "categories": categories,
            "mock": bool(mock),
        },
    }
    optimal_path = out_path / "optimal_b2_config.json"
    optimal_path.write_text(json.dumps(optimal_payload, indent=2), encoding="utf-8")

    return {
        "trials_path": str(trials_path),
        "optimal_config_path": str(optimal_path),
        "trials_payload": trials_payload,
        "optimal_config": optimal_payload,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Sprint-3 Pareto optimization."""
    parser = argparse.ArgumentParser(
        description="NSGA-II 3-objective Pareto optimizer for B2-Fast (BetaExpressiveBackend + PSHPivot).",
    )
    parser.add_argument("--n-trials", type=int, default=24, help="Number of Optuna NSGA-II trials.")
    parser.add_argument("--cases", type=int, default=8, help="Stratified IF-Bench v1.1 case count.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for pareto_trials.json and optimal_b2_config.json.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fast deterministic CPU simulation instead of loading GPU-1 models.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampler and subset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Directory containing IF-Bench v1.1 manifest_v1_1.json.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint."""
    args = _parse_args(argv)
    result = run_pareto_optimization(
        n_trials=args.n_trials,
        n_cases=args.cases,
        output_dir=args.output_dir,
        mock=args.mock,
        seed=args.seed,
        dataset_dir=args.dataset_dir,
    )
    opt = result["optimal_config"]
    m = opt["metrics"]
    print(
        f"[pareto] Optimal trial #{opt['trial_number']} | "
        f"Q_sem={m['Q_sem']:.4f} Q_emo={m['Q_emo']:.4f} L_perc={m['L_perc']:.1f}ms "
        f"RTF={m['rtf']:.3f} VRAM={m['vram_mib']:.1f}MiB | "
        f"pareto={opt['pareto_front_size']}/{opt['feasible_trials']} feasible | "
        f"utopian_dist={opt['utopian_distance']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
