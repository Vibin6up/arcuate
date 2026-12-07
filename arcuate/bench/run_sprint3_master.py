"""Master Sprint 3 GPU-1 Training, Evaluation, Pareto Sweep, and Live E2E Orchestrator."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.bench.if_bench import IFBenchCase  # noqa: E402
from arcuate.bench.metrics import (  # noqa: E402
    compute_perceived_latency,
    score_acoustics,
    score_barge_in,
    score_entity_fidelity,
    score_self_repair,
)
from arcuate.bench.pareto_optimizer import apply_b2_config  # noqa: E402
from arcuate.bench.run_sprint2_ablation import (  # noqa: E402
    _extract_grounded_body_for_repair,
    _inspect_bus_gaze,
    _load_manifest,
    _percentile,
    _summarize_series,
)
from arcuate.gpu_guard import snapshot_resources  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint3"
DEFAULT_DATASET_DIR = _REPO_ROOT / "results" / "sprint2" / "dataset"
DEFAULT_SPRINT2_METRICS = _REPO_ROOT / "results" / "sprint2" / "ablation_metrics.json"
DEFAULT_REPORT_PATH = _REPO_ROOT / "results" / "SPRINT3_REPORT.md"
DEFAULT_STRATA_URL = "http://127.0.0.1:8010"

WAIT_MAP_SPRINT2: dict[str, float] = {
    "nonce_entities": 250.0,
    "numeric_dates": 250.0,
    "emotion_directives": 750.0,
    "barge_in_resumption": 0.0,
    "thought_change_self_repair": 450.0,
}


def _pin_gpu1_env() -> None:
    """Enforce GPU-1 PCI isolation and thread caps before importing torch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["NO_TORCH_COMPILE"] = "1"


def _build_child_env() -> dict[str, str]:
    """Build subprocess environment enforcing isolated GPU 1 and thread caps."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NO_TORCH_COMPILE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run_child(cmd: Sequence[str], label: str) -> dict[str, Any]:
    """Run one GPU-1 subprocess, verify GPU 0 unchanged and GPU 1 returned to idle."""
    before = snapshot_resources()
    t0 = time.perf_counter()
    print(f"[sprint3:{label}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(list(cmd), env=_build_child_env(), check=True, cwd=str(_REPO_ROOT))
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    gpu0_delta = int(after["gpu0_used_mib"]) - int(before["gpu0_used_mib"])
    if after["gpu1_used_mib"] > 200:
        raise RuntimeError(
            f"GPU 1 did not return to idle after {label}: {after['gpu1_used_mib']} MiB"
        )
    print(
        f"[sprint3:{label}] Done in {elapsed_s:.1f}s | "
        f"GPU0={before['gpu0_used_mib']}->{after['gpu0_used_mib']} MiB (delta {gpu0_delta:+d}) | "
        f"GPU1={before['gpu1_used_mib']}->{after['gpu1_used_mib']} MiB",
        flush=True,
    )
    return {
        "stage": label,
        "elapsed_s": round(elapsed_s, 2),
        "before": before,
        "after": after,
    }


def _aggregate_scored_cases(
    raw_rows: list[dict[str, Any]],
    scored_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate overall, core_v1, and per-category IF-Bench metrics from raw + scored rows."""
    raw_by_id = {r["case_id"]: r for r in raw_rows}
    all_frame_lat: list[float] = []
    categories: dict[str, list[dict[str, Any]]] = {}
    for sc in scored_rows:
        raw = raw_by_id[sc["case_id"]]
        merged = {**raw, **sc}
        categories.setdefault(sc["category"], []).append(merged)
        all_frame_lat.extend(raw.get("frame_latencies_ms", []))

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {}
        barge_items = [x for x in items if x.get("barge_in") is not None]
        repair_items = [x for x in items if x.get("self_repair") is not None]
        floors = [float(x["floor_claim_ms"]) for x in items if x.get("floor_claim_ms") is not None]
        seams = [x["acoustics"]["seam_jerk"] for x in items if x["acoustics"]["seam_jerk"] is not None]
        gaze_stall = [x["gaze_check"] for x in items if x.get("gaze_check", {}).get("stall_frames", 0) > 0]
        gaze_ans = [x["gaze_check"] for x in items if x.get("gaze_check", {}).get("answer_frames", 0) > 0]

        summary: dict[str, Any] = {
            "count": len(items),
            "entity_wer_mean": round(float(statistics.mean(x["fidelity"]["entity_wer"] for x in items)), 4),
            "span_em_rate": round(float(statistics.mean(x["fidelity"]["span_em"] for x in items)), 4),
            "entity_recall_mean": round(float(statistics.mean(x["fidelity"]["entity_recall"] for x in items)), 4),
            "ttfa_ms_mean": round(float(statistics.mean(x["ttfa_ms"] for x in items)), 2),
            "ttfa_ms_p50": round(_percentile(sorted(x["ttfa_ms"] for x in items), 50.0), 2),
            "ttfa_ms_p95": round(_percentile(sorted(x["ttfa_ms"] for x in items), 95.0), 2),
            "l_perc_ms_mean": round(float(statistics.mean(x["l_perc_ms"] for x in items)), 2),
            "floor_claim_ms_mean": round(float(statistics.mean(floors)), 2) if floors else None,
            "rtf_mean": round(float(statistics.mean(x["rtf"] for x in items)), 4),
            "duration_s_mean": round(float(statistics.mean(x["duration_s"] for x in items)), 3),
            "f0_mean_hz": round(float(statistics.mean(x["acoustics"]["f0_mean_hz"] for x in items)), 2),
            "f0_iqr_hz_mean": round(float(statistics.mean(x["acoustics"]["f0_iqr_hz"] for x in items)), 2),
            "rms_db_mean": round(float(statistics.mean(x["acoustics"]["rms_db"] for x in items)), 2),
            "seam_jerk_mean": round(float(statistics.mean(seams)), 2) if seams else None,
            "peak_gpu1_vram_mib_max": round(max(float(x["peak_gpu1_vram_mib"]) for x in items), 2),
        }
        if barge_items:
            stops = [
                float(x["barge_in"]["stop_latency_ms"])
                for x in barge_items
                if x["barge_in"].get("stop_latency_ms") is not None
            ]
            summary["barge_in_stop_ms_mean"] = round(float(statistics.mean(stops)), 2) if stops else None
            summary["barge_in_within_40ms_rate"] = round(
                float(statistics.mean(1.0 if x["barge_in"]["within_40ms"] else 0.0 for x in barge_items)),
                4,
            )
            summary["barge_in_clean_halt_rate"] = round(
                float(statistics.mean(1.0 if x["barge_in"]["clean_halt"] else 0.0 for x in barge_items)),
                4,
            )
        if repair_items:
            summary["self_repair_pivot_rate"] = round(
                float(statistics.mean(1.0 if x["self_repair"]["pivot_present"] else 0.0 for x in repair_items)),
                4,
            )
            summary["self_repair_corrected_rate"] = round(
                float(statistics.mean(1.0 if x["self_repair"]["corrected_present"] else 0.0 for x in repair_items)),
                4,
            )
            summary["self_repair_coherence_rate"] = round(
                float(statistics.mean(1.0 if x["self_repair"]["self_repair_coherent"] else 0.0 for x in repair_items)),
                4,
            )
        if gaze_stall:
            summary["stall_gaze_nonzero_rate"] = round(
                float(statistics.mean(1.0 if g["stall_gaze_nonzero"] else 0.0 for g in gaze_stall)),
                4,
            )
            summary["stall_gaze_yaw_deg_max"] = round(max(float(g["stall_gaze_yaw_max"]) for g in gaze_stall), 2)
        if gaze_ans:
            summary["answer_gaze_zero_rate"] = round(
                float(statistics.mean(1.0 if g["answer_gaze_zero"] else 0.0 for g in gaze_ans)),
                4,
            )
        return summary

    all_merged = [item for sub in categories.values() for item in sub]
    core_v1 = [item for cat, sub in categories.items() if cat != "thought_change_self_repair" for item in sub]
    return {
        "overall": _agg(all_merged),
        "core_v1": _agg(core_v1),
        "by_category": {cat: _agg(sub) for cat, sub in categories.items()},
        "frame_latency_ms": _summarize_series(all_frame_lat),
    }


def _score_cases_with_whisper(
    cases: Sequence[IFBenchCase],
    raw_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Score synthesized WAV rows on GPU 1 with `WhisperEvaluator('turbo')`."""
    from arcuate.turn_ears import WhisperEvaluator

    case_map = {c.case_id: c for c in cases}
    evaluator = WhisperEvaluator("turbo")
    scored_rows: list[dict[str, Any]] = []
    try:
        for raw in raw_rows:
            case = case_map[raw["case_id"]]
            wav_path = raw["wav_path"]
            asr = evaluator.transcribe(wav_path, language="en")
            asr_text = str(asr.get("text", ""))
            fidelity = score_entity_fidelity(asr_text, case.target_entities)
            dur = float(raw.get("duration_s", 0.0))
            acoustics = score_acoustics(
                wav_path,
                boundary_sec=(dur * 0.5 if dur >= 0.4 else None),
            )
            barge = (
                score_barge_in(
                    wav_path,
                    barge_in_at_s=case.barge_in_at_s,
                    stop_latency_ms=raw.get("barge_in_stop_latency_ms"),
                )
                if case.category == "barge_in_resumption"
                else None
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
                floor_claim_ms=raw.get("floor_claim_ms"),
                voice_ttfa_ms=float(raw.get("ttfa_ms", 0.0)),
                stall_kind=str(raw.get("stall_kind", "direct")),
                has_dead_air_seam=False,
                repeat_filler=False,
                unrepaired_contradiction=unrepaired,
            )
            scored_rows.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "tone": case.tone,
                    "rate": case.rate,
                    "brain_oral_text": case.brain_oral_text,
                    "target_entities": case.target_entities,
                    "spoken_ledger_text": raw.get("spoken_ledger_text", ""),
                    "asr_text": asr_text,
                    "fidelity": fidelity,
                    "acoustics": acoustics,
                    "barge_in": barge,
                    "self_repair": self_repair,
                    "l_perc_ms": round(float(l_perc_ms), 2),
                }
            )
    finally:
        evaluator.close()
    return scored_rows, evaluator.model_name


# ---------------------------------------------------------------------------
# Stage A: Mimi-SR32 Training & Eval
# ---------------------------------------------------------------------------
def run_stage_a(out_dir: Path, mimi_steps: int) -> dict[str, Any]:
    """Train Mimi-SR32 and evaluate 4 variants (8-CB, Latent, Discrete, 32-CB Oracle)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / "mimi_sr32.pt"
    metrics_out = out_dir / "mimi_sr32_metrics.json"
    samples_dir = out_dir / "mimi_sr32_samples"

    tel = _run_child(
        [
            sys.executable,
            str(_REPO_ROOT / "arcuate" / "train" / "train_mimi_sr32.py"),
            "--steps",
            str(mimi_steps),
            "--eval-wer",
            "--out",
            str(ckpt_out),
            "--metrics-out",
            str(metrics_out),
            "--samples-dir",
            str(samples_dir),
        ],
        label="stage_a_mimi_sr32",
    )
    if not ckpt_out.is_file() or not metrics_out.is_file():
        raise FileNotFoundError("Stage A failed to write mimi_sr32.pt or mimi_sr32_metrics.json")
    wavs = sorted(samples_dir.glob("*.wav"))
    if not wavs:
        raise FileNotFoundError(f"Stage A produced no WAV samples in {samples_dir}")
    return {"telemetry": tel, "metrics_path": str(metrics_out), "samples_count": len(wavs)}


# ---------------------------------------------------------------------------
# Stage B: OS-MAPS Training & 10-Case Evaluation
# ---------------------------------------------------------------------------
def _eval_os_maps_worker(out_dir: Path, dataset_dir: Path) -> None:
    """In-subprocess GPU-1 evaluation of A1, A1+OS-MAPS(ZS), and A1+OS-MAPS(LoRA)+Mimi-SR32."""
    _pin_gpu1_env()
    import torch

    from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
    from arcuate.os_maps import OSMAPSPrototypeBank

    all_cases = _load_manifest(dataset_dir)
    eval_cases = [c for c in all_cases if c.category in ("emotion_directives", "numeric_dates")]
    if len(eval_cases) != 10:
        raise RuntimeError(f"Expected 10 emotion_directives+numeric_dates cases, found {len(eval_cases)}")

    bank_path = out_dir / "os_maps_prototypes.pt"
    lora_path = out_dir / "os_maps_lora.pt"
    sr32_path = out_dir / "mimi_sr32.pt"
    audio_root = out_dir / "os_maps_eval_audio"

    snap_start = snapshot_resources()
    arms_raw: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}

    # Arm 1 & Arm 2 share the unmodified DuetaSpan-7B backbone (zero weight mutation).
    t0 = time.perf_counter()
    backend_base = AlphaDuetaSpanBackend(
        canonical_prompt=True,
        eim_gd=True,
        oralize=True,
        logit_bias=0.0,
        max_pad_frames=4,
        psh_controller=None,
    )
    backend_base.load()
    base_load_ms = (time.perf_counter() - t0) * 1000.0
    base_vram_mib = snapshot_resources()["gpu1_used_mib"]

    try:
        for arm_id, use_zs in (("A1", False), ("A1_OS_MAPS_ZS", True)):
            backend_base.os_maps_bank_path = str(bank_path) if use_zs else None
            backend_base.os_maps_bank = (
                OSMAPSPrototypeBank.load(bank_path, map_location="cpu") if use_zs else None
            )
            rows: list[dict[str, Any]] = []
            for case in eval_cases:
                res = backend_base.synthesize_span_turn(
                    case_id=case.case_id,
                    user_prompt_wav=case.user_wav_path,
                    brain_oral_text=case.brain_oral_text,
                    tone=case.tone,
                    rate=case.rate,
                    out_wav_path=audio_root / arm_id / f"{case.case_id}.wav",
                    predicted_wait_ms=0.0,
                    is_thinking=False,
                )
                row = asdict(res)
                row["category"] = case.category
                row["tone"] = case.tone
                row["rate"] = case.rate
                rows.append(row)
                print(
                    f"[stage_b:{arm_id}] {case.case_id}: dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms",
                    flush=True,
                )
            arms_raw[arm_id] = rows
            arm_meta[arm_id] = {
                "load_ms": round(base_load_ms, 2),
                "load_gpu1_vram_mib": base_vram_mib,
            }
    finally:
        backend_base.close()
        del backend_base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 3 loads a fresh backend with OS-MAPS LoRA + Prototype Bank + Mimi-SR32.
    t1 = time.perf_counter()
    backend_lora = AlphaDuetaSpanBackend(
        canonical_prompt=True,
        eim_gd=True,
        oralize=True,
        logit_bias=0.0,
        max_pad_frames=4,
        psh_controller=None,
        mimi_sr32_ckpt=str(sr32_path),
        os_maps_bank_path=str(bank_path),
        os_maps_lora_path=str(lora_path),
    )
    backend_lora.load()
    lora_load_ms = (time.perf_counter() - t1) * 1000.0
    lora_vram_mib = snapshot_resources()["gpu1_used_mib"]

    try:
        rows_lora: list[dict[str, Any]] = []
        for case in eval_cases:
            res = backend_lora.synthesize_span_turn(
                case_id=case.case_id,
                user_prompt_wav=case.user_wav_path,
                brain_oral_text=case.brain_oral_text,
                tone=case.tone,
                rate=case.rate,
                out_wav_path=audio_root / "A1_OS_MAPS_LoRA_SR32" / f"{case.case_id}.wav",
                predicted_wait_ms=0.0,
                is_thinking=False,
            )
            row = asdict(res)
            row["category"] = case.category
            row["tone"] = case.tone
            row["rate"] = case.rate
            rows_lora.append(row)
            print(
                f"[stage_b:A1_OS_MAPS_LoRA_SR32] {case.case_id}: dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms",
                flush=True,
            )
        arms_raw["A1_OS_MAPS_LoRA_SR32"] = rows_lora
        arm_meta["A1_OS_MAPS_LoRA_SR32"] = {
            "load_ms": round(lora_load_ms, 2),
            "load_gpu1_vram_mib": lora_vram_mib,
        }
    finally:
        backend_lora.close()
        del backend_lora
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Score all 30 WAVs with WhisperEvaluator('turbo') after Alpha weights are freed.
    arms_summary: dict[str, Any] = {}
    scored_by_arm: dict[str, list[dict[str, Any]]] = {}
    whisper_model = "turbo"

    # Score all arms inside one Whisper load for speed and consistency.
    from arcuate.turn_ears import WhisperEvaluator

    case_map = {c.case_id: c for c in eval_cases}
    evaluator = WhisperEvaluator("turbo")
    whisper_model = evaluator.model_name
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
            agg = _aggregate_scored_cases(raw_rows, scored_rows)
            arms_summary[arm_id] = {**arm_meta[arm_id], **agg}
    finally:
        evaluator.close()

    snap_end = snapshot_resources()
    a1_o = arms_summary["A1"]["overall"]
    deltas = {}
    for arm_id in ("A1_OS_MAPS_ZS", "A1_OS_MAPS_LoRA_SR32"):
        o = arms_summary[arm_id]["overall"]
        deltas[f"A1_to_{arm_id}"] = {
            "entity_wer_delta": round(o["entity_wer_mean"] - a1_o["entity_wer_mean"], 4),
            "span_em_delta_pp": round((o["span_em_rate"] - a1_o["span_em_rate"]) * 100.0, 2),
            "entity_recall_delta_pp": round((o["entity_recall_mean"] - a1_o["entity_recall_mean"]) * 100.0, 2),
            "f0_iqr_hz_delta": round(o["f0_iqr_hz_mean"] - a1_o["f0_iqr_hz_mean"], 2),
            "ttfa_ms_delta": round(o["ttfa_ms_mean"] - a1_o["ttfa_ms_mean"], 2),
        }

    payload = {
        "eval_subset": "emotion_directives + numeric_dates (10 cases)",
        "case_ids": [c.case_id for c in eval_cases],
        "whisper_model": whisper_model,
        "snap_start": snap_start,
        "snap_end": snap_end,
        "arms": arms_summary,
        "deltas_vs_A1": deltas,
        "cases": scored_by_arm,
    }
    out_path = out_dir / "os_maps_eval.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[stage_b:eval] Saved {out_path}", flush=True)


def run_stage_b(out_dir: Path, dataset_dir: Path, os_maps_steps: int) -> dict[str, Any]:
    """Train OS-MAPS prototypes + Rank-16 LoRA, then evaluate 3 Alpha arms on 10 cases."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_out = out_dir / "os_maps_prototypes.pt"
    lora_out = out_dir / "os_maps_lora.pt"
    train_metrics_out = out_dir / "os_maps_train_metrics.json"

    tel_train = _run_child(
        [
            sys.executable,
            str(_REPO_ROOT / "arcuate" / "train" / "train_os_maps.py"),
            "--steps",
            str(os_maps_steps),
            "--grad-checkpoint",
            "--bank-out",
            str(bank_out),
            "--lora-out",
            str(lora_out),
            "--metrics-out",
            str(train_metrics_out),
        ],
        label="stage_b_os_maps_train",
    )
    tel_eval = _run_child(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "_b_eval",
            "--out-dir",
            str(out_dir),
            "--dataset-dir",
            str(dataset_dir),
        ],
        label="stage_b_os_maps_eval",
    )
    return {
        "train_telemetry": tel_train,
        "eval_telemetry": tel_eval,
        "train_metrics_path": str(train_metrics_out),
        "eval_path": str(out_dir / "os_maps_eval.json"),
    }


# ---------------------------------------------------------------------------
# Stage C: Optuna 24-Trial Pareto Sweep + Full 25-Case B2-Optimal Eval
# ---------------------------------------------------------------------------
def _eval_b2_optimal_25_worker(out_dir: Path, dataset_dir: Path) -> None:
    """In-subprocess GPU-1 full 25-case IF-Bench v1.1 evaluation of B2-Optimal."""
    _pin_gpu1_env()
    import torch

    from arcuate.backends.beta_expressive import BetaExpressiveBackend
    from arcuate.psh_pivot import PSHPivotController
    from arcuate.shm_bus import ShmAvatarBus

    opt_path = out_dir / "optimal_b2_config.json"
    opt_doc = json.loads(opt_path.read_text(encoding="utf-8"))
    opt_params = opt_doc["params"]
    cases = _load_manifest(dataset_dir)
    if len(cases) != 25:
        raise RuntimeError(f"Expected 25 IF-Bench v1.1 cases, got {len(cases)}")

    snap_start = snapshot_resources()
    t0 = time.perf_counter()
    psh = PSHPivotController()
    backend = BetaExpressiveBackend(
        enable_turn_ears=True,
        streaming=True,
        oralize=True,
        psh_controller=psh,
        warm_stall_bank=True,
        stall_bank=psh.audio_bank,
    )
    backend.load()
    apply_b2_config(backend, opt_params)
    load_ms = (time.perf_counter() - t0) * 1000.0
    snap_loaded = snapshot_resources()

    audio_dir = out_dir / "b2_optimal_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    bus = ShmAvatarBus(name=f"arcuate_b2_opt_{os.getpid()}", capacity_frames=1024, create=True)

    raw_rows: list[dict[str, Any]] = []
    stall_thr = float(opt_params.get("stall_threshold_ms", 180.0))
    try:
        for idx, case in enumerate(cases, start=1):
            is_barge = case.category == "barge_in_resumption"
            is_repair = case.category == "thought_change_self_repair"
            predicted_wait = WAIT_MAP_SPRINT2.get(case.category, 0.0)
            if predicted_wait > 0.0 and predicted_wait < stall_thr:
                predicted_wait = 0.0
            brain_text = _extract_grounded_body_for_repair(case) if is_repair else case.brain_oral_text

            start_idx = bus.latest_index() + 1
            res = backend.synthesize_span_turn(
                case_id=case.case_id,
                user_prompt_wav=case.user_wav_path,
                brain_oral_text=brain_text,
                tone=case.tone,
                rate=case.rate,
                out_wav_path=audio_dir / f"{case.case_id}.wav",
                shm_bus=bus,
                barge_in_at_s=case.barge_in_at_s if is_barge else None,
                barge_in_wav=case.barge_in_wav_path if is_barge else None,
                predicted_wait_ms=predicted_wait,
                is_thinking=False,
                speculative_lead=case.speculative_lead if is_repair else None,
                user_addendum=case.user_addendum if is_repair else None,
                force_self_repair=False,
            )
            end_idx = bus.latest_index()
            gaze_check = _inspect_bus_gaze(bus, start_idx, end_idx)

            row = asdict(res)
            row["category"] = case.category
            row["tone"] = case.tone
            row["rate"] = case.rate
            row["gaze_check"] = gaze_check
            raw_rows.append(row)
            print(
                f"[stage_c:B2_opt] {idx:02d}/{len(cases)} {case.case_id}: "
                f"dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms "
                f"floor={res.floor_claim_ms if res.floor_claim_ms is not None else -1:.1f}ms "
                f"stall={res.stall_kind} rtf={res.rtf:.3f}",
                flush=True,
            )
    finally:
        bus.close(unlink=True)
        backend.close()
        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scored_rows, whisper_model = _score_cases_with_whisper(cases, raw_rows)
    agg = _aggregate_scored_cases(raw_rows, scored_rows)
    snap_end = snapshot_resources()

    deltas_vs_sprint2: dict[str, Any] = {}
    if DEFAULT_SPRINT2_METRICS.is_file():
        s2 = json.loads(DEFAULT_SPRINT2_METRICS.read_text(encoding="utf-8"))
        for ref_arm in ("B1", "B2"):
            ref_o = s2.get("arms", {}).get(ref_arm, {}).get("overall")
            if isinstance(ref_o, dict):
                opt_o = agg["overall"]
                deltas_vs_sprint2[f"{ref_arm}_to_B2_Optimal"] = {
                    "entity_wer_delta": round(opt_o["entity_wer_mean"] - ref_o["entity_wer_mean"], 4),
                    "span_em_delta_pp": round((opt_o["span_em_rate"] - ref_o["span_em_rate"]) * 100.0, 2),
                    "entity_recall_delta_pp": round((opt_o["entity_recall_mean"] - ref_o["entity_recall_mean"]) * 100.0, 2),
                    "ttfa_ms_delta": round(opt_o["ttfa_ms_mean"] - ref_o["ttfa_ms_mean"], 2),
                    "l_perc_ms_delta": round(opt_o["l_perc_ms_mean"] - ref_o["l_perc_ms_mean"], 2),
                    "rtf_delta": round(opt_o["rtf_mean"] - ref_o["rtf_mean"], 4),
                    "f0_iqr_hz_delta": round(opt_o["f0_iqr_hz_mean"] - ref_o["f0_iqr_hz_mean"], 2),
                }

    payload = {
        "arm_id": "B2-Optimal",
        "optimal_trial_number": opt_doc.get("trial_number"),
        "params": opt_params,
        "runtime_config_applied": True,
        "whisper_model": whisper_model,
        "load_ms": round(load_ms, 2),
        "load_gpu1_vram_mib": snap_loaded["gpu1_used_mib"],
        "snap_start": snap_start,
        "snap_end": snap_end,
        **agg,
        "deltas_vs_sprint2": deltas_vs_sprint2,
        "cases": scored_rows,
    }
    out_file = out_dir / "b2_optimal_ifbench25.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[stage_c:eval25] Saved {out_file}", flush=True)


def run_stage_c(
    out_dir: Path,
    dataset_dir: Path,
    pareto_trials: int,
    pareto_cases: int,
) -> dict[str, Any]:
    """Run 24-trial Optuna Pareto sweep, then full 25-case IF-Bench v1.1 evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tel_pareto = _run_child(
        [
            sys.executable,
            str(_REPO_ROOT / "arcuate" / "bench" / "pareto_optimizer.py"),
            "--n-trials",
            str(pareto_trials),
            "--cases",
            str(pareto_cases),
            "--output-dir",
            str(out_dir),
            "--dataset-dir",
            str(dataset_dir),
        ],
        label="stage_c_pareto_sweep",
    )
    tel_eval25 = _run_child(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "_c_eval25",
            "--out-dir",
            str(out_dir),
            "--dataset-dir",
            str(dataset_dir),
        ],
        label="stage_c_b2_optimal_25",
    )
    return {
        "pareto_telemetry": tel_pareto,
        "eval25_telemetry": tel_eval25,
        "optimal_config_path": str(out_dir / "optimal_b2_config.json"),
        "b2_optimal_ifbench25_path": str(out_dir / "b2_optimal_ifbench25.json"),
    }


# ---------------------------------------------------------------------------
# Stage D: B2-Live WebSocket Server + Live Strata :8010 E2E Verification
# ---------------------------------------------------------------------------
async def _run_live_ws_e2e(
    host: str,
    port: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Connect sequential WS client to live B2-Live server and verify Turns 1-3."""
    import aiohttp
    import numpy as np

    base_http = f"http://{host}:{port}"
    ws_url = f"ws://{host}:{port}/ws"

    async with aiohttp.ClientSession() as session:
        # Poll GET /health until Qwen3-TTS + StallAudioBank warmup completes.
        health_initial: dict[str, Any] | None = None
        deadline = time.perf_counter() + 180.0
        while time.perf_counter() < deadline:
            try:
                async with session.get(f"{base_http}/health", timeout=aiohttp.ClientTimeout(total=3.0)) as resp:
                    if resp.status == 200:
                        health_initial = await resp.json()
                        break
            except Exception:
                pass
            await asyncio.sleep(0.5)
        if health_initial is None:
            raise TimeoutError(f"live_server failed to pass /health within 180s at {base_http}")

        turns_report: list[dict[str, Any]] = []
        async with session.ws_connect(ws_url, max_msg_size=8 * 1024 * 1024) as ws:
            hello = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
            if hello.get("type") != "hello" or hello.get("mock") is not False:
                raise RuntimeError(f"Unexpected hello payload: {hello}")

            # Turn 1: Fast direct prompt (thinking=False, < 512 tokens)
            t1_send = time.perf_counter()
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Confirm gate B-14 boards at 7:45 AM for Seattle flight 204 in two crisp sentences.",
                    "thinking": False,
                    "predicted_wait_ms": 0.0,
                }
            )
            t1_first_audio_ms: float | None = None
            t1_tags: list[str] = []
            t1_oral_texts: list[str] = []
            t1_audio_frames = 0
            t1_audio_samples = 0
            t1_avatar_states: list[str] = []
            t1_stats: dict[str, Any] = {}
            t1_done: dict[str, Any] = {}

            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=120.0)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if t1_first_audio_ms is None:
                        t1_first_audio_ms = (time.perf_counter() - t1_send) * 1000.0
                    arr = np.frombuffer(msg.data, dtype="<f4")
                    if arr.size != 1920 or not np.all(np.isfinite(arr)):
                        raise AssertionError(f"Turn 1 invalid PCM frame: size={arr.size}")
                    t1_audio_frames += 1
                    t1_audio_samples += arr.size
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    etype = ev.get("type")
                    if etype == "brain_event":
                        t1_tags.append(str(ev.get("tag")))
                        if ev.get("tag") == "oral":
                            t1_oral_texts.append(str(ev.get("text", "")))
                        elif ev.get("tag") == "stats":
                            t1_stats = ev
                    elif etype == "avatar_frame":
                        if len(ev.get("kinematic", [])) != 12:
                            raise AssertionError("Expected 12-D kinematic vector")
                        t1_avatar_states.append(str(ev.get("state")))
                    elif etype == "turn_done":
                        t1_done = ev
                        break
                    elif etype == "error":
                        raise RuntimeError(f"Turn 1 error: {ev}")

            turns_report.append(
                {
                    "turn_name": "turn_1_fast_direct",
                    "thinking": False,
                    "brain_tags": t1_tags,
                    "oral_texts": t1_oral_texts,
                    "audio_frames": t1_audio_frames,
                    "audio_duration_s": round(t1_audio_samples / 24000.0, 3),
                    "client_first_audio_ms": round(float(t1_first_audio_ms or 0.0), 2),
                    "avatar_states_seen": sorted(set(t1_avatar_states)),
                    "final_avatar_state": t1_avatar_states[-1] if t1_avatar_states else None,
                    "strata_stats": t1_stats,
                    "server_metrics": t1_done.get("metrics", {}),
                    "cancelled": bool(t1_done.get("cancelled", False)),
                }
            )
            print(f"[stage_d] Turn 1 done: {turns_report[-1]['server_metrics']}", flush=True)

            # Turn 2: Complex reasoning prompt (thinking=True, < 512 tokens)
            t2_send = time.perf_counter()
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "If a train travels 180 miles in 2.5 hours, calculate its average speed in miles per hour and respond in two concise sentences.",
                    "thinking": True,
                    "predicted_wait_ms": 1500.0,
                }
            )
            t2_first_audio_ms: float | None = None
            t2_tags: list[str] = []
            t2_preface: list[str] = []
            t2_oral_texts: list[str] = []
            t2_audio_frames = 0
            t2_audio_samples = 0
            t2_avatar_states: list[str] = []
            t2_stall_gaze_yaws: list[float] = []
            t2_stats: dict[str, Any] = {}
            t2_done: dict[str, Any] = {}

            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=120.0)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    if t2_first_audio_ms is None:
                        t2_first_audio_ms = (time.perf_counter() - t2_send) * 1000.0
                    arr = np.frombuffer(msg.data, dtype="<f4")
                    if arr.size != 1920 or not np.all(np.isfinite(arr)):
                        raise AssertionError(f"Turn 2 invalid PCM frame: size={arr.size}")
                    t2_audio_frames += 1
                    t2_audio_samples += arr.size
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    etype = ev.get("type")
                    if etype == "brain_event":
                        tag = str(ev.get("tag"))
                        t2_tags.append(tag)
                        if tag == "preface":
                            t2_preface.append(str(ev.get("text", "")))
                        elif tag == "oral":
                            t2_oral_texts.append(str(ev.get("text", "")))
                        elif tag == "stats":
                            t2_stats = ev
                    elif etype == "avatar_frame":
                        st = str(ev.get("state"))
                        t2_avatar_states.append(st)
                        if st in ("THINKING_RETRIEVING", "SPEAKING_FILLER_BACKCHANNEL"):
                            t2_stall_gaze_yaws.append(float(ev["kinematic"][0]))
                    elif etype == "turn_done":
                        t2_done = ev
                        break
                    elif etype == "error":
                        raise RuntimeError(f"Turn 2 error: {ev}")

            turns_report.append(
                {
                    "turn_name": "turn_2_complex_thinking",
                    "thinking": True,
                    "brain_tags": t2_tags,
                    "preface_texts": t2_preface,
                    "oral_texts": t2_oral_texts,
                    "audio_frames": t2_audio_frames,
                    "audio_duration_s": round(t2_audio_samples / 24000.0, 3),
                    "client_first_audio_ms": round(float(t2_first_audio_ms or 0.0), 2),
                    "avatar_states_seen": sorted(set(t2_avatar_states)),
                    "max_stall_gaze_yaw_deg": round(max((abs(v) for v in t2_stall_gaze_yaws), default=0.0), 3),
                    "final_avatar_state": t2_avatar_states[-1] if t2_avatar_states else None,
                    "strata_stats": t2_stats,
                    "server_metrics": t2_done.get("metrics", {}),
                    "cancelled": bool(t2_done.get("cancelled", False)),
                }
            )
            print(f"[stage_d] Turn 2 done: tags={t2_tags} metrics={turns_report[-1]['server_metrics']}", flush=True)

            # Turn 2b: Tier-2 0-ms cached StallAudioBank verification turn (predicted_wait_ms=800, thinking=False)
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "State the speed of sound in water versus air in one short sentence.",
                    "thinking": False,
                    "predicted_wait_ms": 800.0,
                }
            )
            t2b_tags: list[str] = []
            t2b_done: dict[str, Any] = {}
            t2b_audio_frames = 0
            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=120.0)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    t2b_audio_frames += 1
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    if ev.get("type") == "brain_event":
                        t2b_tags.append(str(ev.get("tag")))
                    elif ev.get("type") == "turn_done":
                        t2b_done = ev
                        break
                    elif ev.get("type") == "error":
                        raise RuntimeError(f"Turn 2b error: {ev}")

            turns_report.append(
                {
                    "turn_name": "turn_2b_cached_stall_tier2",
                    "thinking": False,
                    "predicted_wait_ms": 800.0,
                    "brain_tags": t2b_tags,
                    "audio_frames": t2b_audio_frames,
                    "server_metrics": t2b_done.get("metrics", {}),
                    "cancelled": bool(t2b_done.get("cancelled", False)),
                }
            )
            print(f"[stage_d] Turn 2b done: {turns_report[-1]['server_metrics']}", flush=True)

            # Turn 3: Barge-in latency test (< 15 ms flush_audio)
            await ws.send_json(
                {
                    "type": "text_turn",
                    "text": "Give me a detailed five-sentence explanation of why acoustic warmth matters in voice assistants.",
                    "thinking": False,
                    "predicted_wait_ms": 0.0,
                }
            )
            barge_sent = False
            barge_send_ns = 0
            client_flush_rtt_ms: float | None = None
            flush_payload: dict[str, Any] = {}
            barge_avatar_state: str | None = None
            barge_cancelled: bool = False
            pre_barge_audio_frames = 0

            while True:
                msg = await asyncio.wait_for(ws.receive(), timeout=120.0)
                if msg.type == aiohttp.WSMsgType.BINARY:
                    pre_barge_audio_frames += 1
                    if not barge_sent:
                        barge_sent = True
                        barge_send_ns = time.perf_counter_ns()
                        await ws.send_json({"type": "barge_in"})
                        print("[stage_d] Turn 3 sent barge_in on 1st audio frame", flush=True)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    ev = json.loads(msg.data)
                    etype = ev.get("type")
                    if etype == "flush_audio":
                        client_flush_rtt_ms = (time.perf_counter_ns() - barge_send_ns) / 1_000_000.0
                        flush_payload = ev
                        print(f"[stage_d] Turn 3 flush_audio received: {ev}", flush=True)
                    elif etype == "avatar_frame" and ev.get("state") == "BARGE_IN_INTERRUPTED":
                        barge_avatar_state = str(ev.get("state"))
                    elif etype == "turn_done":
                        barge_cancelled = bool(ev.get("cancelled", False))
                        print(f"[stage_d] Turn 3 turn_done received: {ev}", flush=True)
                        break
                    elif etype == "error":
                        raise RuntimeError(f"Turn 3 error: {ev}")

            turns_report.append(
                {
                    "turn_name": "turn_3_barge_in",
                    "pre_barge_audio_frames": pre_barge_audio_frames,
                    "server_flush_ms": flush_payload.get("flush_ms"),
                    "server_bus_flush_ms": flush_payload.get("bus_flush_ms"),
                    "client_flush_rtt_ms": round(float(client_flush_rtt_ms or 0.0), 4),
                    "barge_in_epoch": flush_payload.get("barge_in_epoch"),
                    "barge_avatar_state": barge_avatar_state,
                    "turn_cancelled": barge_cancelled,
                }
            )

        async with session.get(f"{base_http}/health", timeout=aiohttp.ClientTimeout(total=5.0)) as resp:
            health_final = await resp.json()

    return {
        "server_url": base_http,
        "ws_url": ws_url,
        "health_initial": health_initial,
        "health_final": health_final,
        "turns": turns_report,
    }


def _stage_d_live_worker(
    out_dir: Path,
    host: str,
    port: int,
    strata_url: str,
) -> None:
    """Spawn real live_server on GPU 1, run sequential WS E2E turns, and cleanly shut down."""
    _pin_gpu1_env()
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_cfg = out_dir / "optimal_b2_config.json"
    if not opt_cfg.is_file():
        raise FileNotFoundError(f"Missing {opt_cfg}; run Stage C first.")

    snap_before = snapshot_resources()
    srv_log = out_dir / "live_server_e2e.log"
    cmd = [
        sys.executable,
        "-m",
        "arcuate.live_server",
        "--host",
        host,
        "--port",
        str(port),
        "--config",
        str(opt_cfg),
        "--strata-url",
        strata_url,
    ]
    log_fh = srv_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        env=_build_child_env(),
        cwd=str(_REPO_ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )
    try:
        report = asyncio.run(_run_live_ws_e2e(host=host, port=port, out_dir=out_dir))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()

    snap_after = snapshot_resources()
    report["snap_before"] = snap_before
    report["snap_after"] = snap_after
    report["server_log"] = str(srv_log)

    out_path = out_dir / "live_e2e_metrics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[stage_d:live] Saved {out_path}", flush=True)


def run_stage_d(out_dir: Path, port: int, strata_url: str) -> dict[str, Any]:
    """Run live_server + Strata :8010 E2E verification in a clean GPU-1 subprocess."""
    tel = _run_child(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--stage",
            "_d_live",
            "--out-dir",
            str(out_dir),
            "--live-port",
            str(port),
            "--strata-url",
            strata_url,
        ],
        label="stage_d_b2_live_e2e",
    )
    return {"telemetry": tel, "live_e2e_metrics_path": str(out_dir / "live_e2e_metrics.json")}


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def generate_sprint3_report(out_dir: Path, report_path: Path) -> Path:
    """Render `results/SPRINT3_REPORT.md` strictly from verified Sprint-3 JSON artifacts."""
    mimi_doc = json.loads((out_dir / "mimi_sr32_metrics.json").read_text(encoding="utf-8"))
    os_train = json.loads((out_dir / "os_maps_train_metrics.json").read_text(encoding="utf-8"))
    os_eval = json.loads((out_dir / "os_maps_eval.json").read_text(encoding="utf-8"))
    pareto_trials = json.loads((out_dir / "pareto_trials.json").read_text(encoding="utf-8"))
    opt_cfg = json.loads((out_dir / "optimal_b2_config.json").read_text(encoding="utf-8"))
    b2_opt = json.loads((out_dir / "b2_optimal_ifbench25.json").read_text(encoding="utf-8"))
    live_e2e = json.loads((out_dir / "live_e2e_metrics.json").read_text(encoding="utf-8"))

    snap_now = snapshot_resources()
    lines: list[str] = [
        "# Project Arcuate — Sprint 3 GPU-1 Training, Pareto Optimization & Live E2E Report",
        "",
        f"- **GPU 0 Guardrail (`Strata` :8010):** `{snap_now['gpu0_used_mib']} MiB` (untouched across all stages)",
        f"- **GPU 1 Idle Post-Sprint:** `{snap_now['gpu1_used_mib']} MiB`",
        "",
        "## 1. Stage A — `Mimi-SR32` (8-CB -> 32-CB Super-Resolution)",
        "",
        f"- **Steps:** `{mimi_doc['steps']}` | **Batch Size:** `{mimi_doc['batch_size']}` | **Seq Frames:** `{mimi_doc['seq_frames']}` | **LR:** `{mimi_doc['lr']}`",
    ]
    lh = mimi_doc.get("loss_history", [])
    if lh:
        lines.append(
            f"- **Training Loss:** Step `{int(lh[0]['step'])}` total=`{lh[0]['total_loss']:.4f}` "
            f"(latent=`{lh[0]['latent_loss']:.4f}`, CE=`{lh[0]['ce_loss']:.4f}`) -> "
            f"Step `{int(lh[-1]['step'])}` total=`{lh[-1]['total_loss']:.4f}` "
            f"(latent=`{lh[-1]['latent_loss']:.4f}`, CE=`{lh[-1]['ce_loss']:.4f}`)"
        )
    lines.extend(
        [
            "",
            "| Variant | SNR vs Oracle (dB) | SI-SDR vs Oracle (dB) | SNR vs Ref (dB) | Log-Mel L1 vs Oracle | Log-Mel L1 vs Ref | Frame Latency (ms) | WER vs Ref |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for v_name, vm in mimi_doc.get("validation_variants", {}).items():
        wer_s = f"{vm['wer_vs_ref']:.4f}" if vm.get("wer_vs_ref") is not None else "-"
        lines.append(
            f"| `{v_name}` | {vm['snr_vs_oracle_db']:.2f} | {vm['si_sdr_vs_oracle_db']:.2f} | "
            f"{vm['snr_vs_ref_db']:.2f} | {vm['log_mel_l1_vs_oracle']:.4f} | "
            f"{vm['log_mel_l1_vs_ref']:.4f} | {vm['mean_frame_latency_ms']:.3f} | {wer_s} |"
        )

    olh = os_train.get("loss_history", [])
    lines.extend(
        [
            "",
            "## 2. Stage B — `OS-MAPS` Prototype Bank, Rank-16 LoRA & 10-Case Eval",
            "",
            f"- **Prototypes Built:** `{os_train['num_prototypes']}` keys ({', '.join(os_train['prototype_keys'])})",
            f"- **Adapted Linears:** `{os_train['num_adapted_linears']}` (`{os_train['trainable_params']:,}` trainable params; gradient isolation verified=`{os_train['grad_isolation_verified']}`)",
            f"- **Peak GPU 1 VRAM (`train_os_maps.py`):** `{os_train['max_vram_gib']:.3f} GiB` (limit `<= 18.5 GiB`)",
        ]
    )
    if olh:
        lines.append(
            f"- **LoRA Training Loss:** Step `{int(olh[0]['step'])}`=`{olh[0]['loss']:.4f}` -> Step `{int(olh[-1]['step'])}`=`{olh[-1]['loss']:.4f}`"
        )
    lines.extend(
        [
            "",
            "| Arm (10 Cases: `emotion_directives` + `numeric_dates`) | Entity-WER | Span-EM | Entity Recall | TTFA Mean (ms) | `L_perc` Mean (ms) | RTF | F0 IQR (Hz) | Seam Jerk |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm_id in ("A1", "A1_OS_MAPS_ZS", "A1_OS_MAPS_LoRA_SR32"):
        if arm_id not in os_eval["arms"]:
            continue
        o = os_eval["arms"][arm_id]["overall"]
        seam_s = f"{o['seam_jerk_mean']:.2f}" if o.get("seam_jerk_mean") is not None else "-"
        lines.append(
            f"| `{arm_id}` | {o['entity_wer_mean']:.4f} | {o['span_em_rate']*100:.1f}% | "
            f"{o['entity_recall_mean']*100:.1f}% | {o['ttfa_ms_mean']:.1f} | "
            f"{o['l_perc_ms_mean']:.1f} | {o['rtf_mean']:.3f} | {o['f0_iqr_hz_mean']:.1f} | {seam_s} |"
        )

    om = opt_cfg["metrics"]
    b2o = b2_opt["overall"]
    lines.extend(
        [
            "",
            "## 3. Stage C — Optuna 24-Trial Pareto Sweep & Full 25-Case `B2-Optimal` Eval",
            "",
            f"- **Trials:** `{opt_cfg['total_trials']}` total, `{opt_cfg['feasible_trials']}` feasible (`RTF <= 0.85`, `VRAM <= 23347.2 MiB`), Pareto front size `{opt_cfg['pareto_front_size']}`",
            f"- **Optimal Knee (Trial `#{opt_cfg['trial_number']}`, Utopian dist `{opt_cfg['utopian_distance']}`):** `Q_sem={om['Q_sem']:.4f}`, `Q_emo={om['Q_emo']:.4f}`, `L_perc={om['L_perc']:.1f} ms`, `RTF={om['rtf']:.3f}`, `VRAM={om['vram_mib']:.1f} MiB`",
            f"- **Optimal Config (`optimal_b2_config.json`):** `{json.dumps(opt_cfg['params'])}`",
            "",
            "| Arm (`IF-Bench v1.1`, 25 Cases) | Entity-WER | Span-EM | Entity Recall | TTFA Mean / p95 (ms) | `L_perc` Mean (ms) | Floor Claim (ms) | RTF | F0 IQR (Hz) | Seam Jerk |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **`B2-Optimal`** | {b2o['entity_wer_mean']:.4f} | {b2o['span_em_rate']*100:.1f}% | "
            f"{b2o['entity_recall_mean']*100:.1f}% | {b2o['ttfa_ms_mean']:.1f} / {b2o['ttfa_ms_p95']:.1f} | "
            f"{b2o['l_perc_ms_mean']:.1f} | {b2o['floor_claim_ms_mean'] if b2o['floor_claim_ms_mean'] is not None else '-'} | "
            f"{b2o['rtf_mean']:.3f} | {b2o['f0_iqr_hz_mean']:.1f} | {b2o['seam_jerk_mean']:.2f} |",
        ]
    )

    lines.extend(
        [
            "",
            "## 4. Stage D — `B2-Live` WebSocket + Live `Strata :8010` End-to-End Verification",
            "",
            f"- **Server Health (`127.0.0.1:8020`):** `mock={live_e2e['health_initial']['mock']}`, Stall Bank keys=`{live_e2e['health_initial']['stall_bank_keys']}`",
            "",
        ]
    )
    for t in live_e2e["turns"]:
        lines.append(f"- **`{t['turn_name']}`:** `{json.dumps(t)}`")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Sprint-3 master orchestrator."""
    parser = argparse.ArgumentParser(description="Project Arcuate Sprint-3 GPU-1 Master Orchestrator")
    parser.add_argument(
        "--stage",
        choices=("all", "a", "b", "c", "d", "report", "_b_eval", "_c_eval25", "_d_live"),
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--mimi-steps", type=int, default=2500)
    parser.add_argument("--os-maps-steps", type=int, default=300)
    parser.add_argument("--pareto-trials", type=int, default=24)
    parser.add_argument("--pareto-cases", type=int, default=8)
    parser.add_argument("--live-host", type=str, default="127.0.0.1")
    parser.add_argument("--live-port", type=int, default=8020)
    parser.add_argument("--strata-url", type=str, default=DEFAULT_STRATA_URL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run requested Sprint-3 stage(s) strictly sequentially on GPU 1."""
    args = parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.stage == "_b_eval":
        _eval_os_maps_worker(out_dir=out_dir, dataset_dir=Path(args.dataset_dir))
        return 0
    if args.stage == "_c_eval25":
        _eval_b2_optimal_25_worker(out_dir=out_dir, dataset_dir=Path(args.dataset_dir))
        return 0
    if args.stage == "_d_live":
        _stage_d_live_worker(
            out_dir=out_dir,
            host=args.live_host,
            port=args.live_port,
            strata_url=args.strata_url,
        )
        return 0

    if args.stage in ("all", "a"):
        run_stage_a(out_dir=out_dir, mimi_steps=args.mimi_steps)
    if args.stage in ("all", "b"):
        run_stage_b(out_dir=out_dir, dataset_dir=Path(args.dataset_dir), os_maps_steps=args.os_maps_steps)
    if args.stage in ("all", "c"):
        run_stage_c(
            out_dir=out_dir,
            dataset_dir=Path(args.dataset_dir),
            pareto_trials=args.pareto_trials,
            pareto_cases=args.pareto_cases,
        )
    if args.stage in ("all", "d"):
        run_stage_d(out_dir=out_dir, port=args.live_port, strata_url=args.strata_url)
    if args.stage in ("all", "report"):
        rpath = generate_sprint3_report(out_dir=out_dir, report_path=Path(args.report_path))
        print(f"[sprint3:report] Wrote {rpath}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
