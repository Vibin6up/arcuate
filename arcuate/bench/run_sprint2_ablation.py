"""Sequential GPU-1 Sprint-2 Scientific Ablation (6 Arms + Live Strata/PreIgnite/PSH E2E)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from math import gcd
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from arcuate.bench.if_bench import (
    IFBenchCase,
    build_if_bench_dataset,
    render_human_prompts_with_qwen3_tts,
)
from arcuate.bench.metrics import (
    compute_perceived_latency,
    score_acoustics,
    score_barge_in,
    score_entity_fidelity,
    score_self_repair,
)
from arcuate.gpu_guard import snapshot_resources
from arcuate.oralizer import oralize_for_speech
from arcuate.pre_ignite import PreIgniteController
from arcuate.psh_pivot import PSHPivotController, apply_glottal_cutoff_pcm
from arcuate.shm_bus import KINEMATIC_AFFECT_FIELDS, DialogueState, ShmAvatarBus, SpanIPCChannel
from arcuate.strata_client import OralClauseEvent, PrefaceEvent, StatsEvent, StrataClient

DEFAULT_OUT_DIR = _REPO_ROOT / "results" / "sprint2"
DEFAULT_REPORT_PATH = _REPO_ROOT / "results" / "SPRINT2_REPORT.md"
IPC_ENDPOINT = "ipc:///dev/shm/arcuate_sprint2_spans.sock"
TARGET_SAMPLE_RATE = 24000
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz

_GAZE_YAW_IDX = KINEMATIC_AFFECT_FIELDS.index("gaze_yaw_deg")
_GAZE_PITCH_IDX = KINEMATIC_AFFECT_FIELDS.index("gaze_pitch_deg")

_INLINE_PIVOT_RE = re.compile(
    r"(?:\u2014actually,\s*wait,\s*scratch\s+that,|\u2014wait,\s*sorry,\s*correction,|"
    r",\s*or\s+more\s+specifically,|\u2014oh,\s*got\s+it,\s*factoring\s+that\s+in,)\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ArmConfig:
    """Configuration for a single Sprint-2 ablation arm."""

    arm_id: str
    family: str
    label: str
    core_v1_only: bool
    streaming: bool = False
    first_packet_frames: int = 2
    packet_frames: int = 4
    canonical_prompt: bool = True
    eim_gd: bool = False
    oralize: bool = False
    use_psh: bool = False


ARM_SPECS: tuple[ArmConfig, ...] = (
    ArmConfig(
        arm_id="B0",
        family="beta",
        label="Beta-Blocking",
        core_v1_only=True,
        streaming=False,
        oralize=False,
        use_psh=False,
    ),
    ArmConfig(
        arm_id="B1",
        family="beta",
        label="Beta-Stream",
        core_v1_only=False,
        streaming=True,
        first_packet_frames=2,
        packet_frames=4,
        oralize=True,
        use_psh=False,
    ),
    ArmConfig(
        arm_id="B2",
        family="beta",
        label="Beta-Stream + PSH-Pivot",
        core_v1_only=False,
        streaming=True,
        first_packet_frames=2,
        packet_frames=4,
        oralize=True,
        use_psh=True,
    ),
    ArmConfig(
        arm_id="A0",
        family="alpha",
        label="Alpha-Clean",
        core_v1_only=False,
        canonical_prompt=True,
        eim_gd=False,
        oralize=False,
        use_psh=False,
    ),
    ArmConfig(
        arm_id="A1",
        family="alpha",
        label="Alpha + EIM-GD",
        core_v1_only=False,
        canonical_prompt=True,
        eim_gd=True,
        oralize=True,
        use_psh=False,
    ),
    ArmConfig(
        arm_id="A2",
        family="alpha",
        label="Alpha + EIM-GD + PSH-Pivot",
        core_v1_only=False,
        canonical_prompt=True,
        eim_gd=True,
        oralize=True,
        use_psh=True,
    ),
)

ARM_MAP: dict[str, ArmConfig] = {a.arm_id: a for a in ARM_SPECS}

E2E_SPRINT2_TURNS: tuple[dict[str, Any], ...] = (
    # 3 Fast turns with PreIgnite-EOT streaming 16 kHz user prompt audio
    {
        "turn_id": "e2e_fast_01",
        "mode": "fast_preignite",
        "thinking": False,
        "max_tokens": 120,
        "prompt": "Give me a quick two-sentence packing tip for Seattle in November.",
        "target_entities": ["Seattle", "November"],
    },
    {
        "turn_id": "e2e_fast_02",
        "mode": "fast_preignite",
        "thinking": False,
        "max_tokens": 120,
        "prompt": "Confirm gate B-14 boards at 7:45 AM and remind me to bring photo ID in two short sentences.",
        "target_entities": ["B-14", "7:45"],
    },
    {
        "turn_id": "e2e_fast_03",
        "mode": "fast_preignite",
        "thinking": False,
        "max_tokens": 120,
        "prompt": "Explain in two short sentences why sound travels faster in water than in air.",
        "target_entities": ["water", "air"],
    },
    # 3 Deep <think> turns masked behind [in-breath] -> <preface> -> <oral>
    {
        "turn_id": "e2e_think_01",
        "mode": "deep_think",
        "thinking": True,
        "max_tokens": 220,
        "prompt": "If a meeting starts at 2:15 PM and lasts 95 minutes, what time does it end? Answer in two concise sentences.",
        "target_entities": ["3:50"],
    },
    {
        "turn_id": "e2e_think_02",
        "mode": "deep_think",
        "thinking": True,
        "max_tokens": 220,
        "prompt": "Compare 15 percent of 240 against 12 percent of 320 and state which is larger in two concise sentences.",
        "target_entities": ["36", "38.4"],
    },
    {
        "turn_id": "e2e_think_03",
        "mode": "deep_think",
        "thinking": True,
        "max_tokens": 220,
        "prompt": "A train travels 180 miles in 2.5 hours. What is its average speed in miles per hour? Answer in two concise sentences.",
        "target_entities": ["72"],
    },
    # 2 Live Thought-Change / User-Addendum Levelt self-repair turns
    {
        "turn_id": "e2e_repair_01",
        "mode": "live_repair",
        "thinking": True,
        "max_tokens": 180,
        "prompt": "If a 300 dollar booking has a 20 percent service fee added, what is the exact final total? Answer in one short sentence.",
        "speculative_lead": "The total looks like 300 dollars",
        "user_addendum": None,
        "wrong_entity": "300",
        "corrected_entity": "360",
        "expected_pivot_markers": ["actually", "wait", "scratch that"],
    },
    {
        "turn_id": "e2e_repair_02",
        "mode": "live_repair",
        "thinking": False,
        "max_tokens": 120,
        "prompt": "A ticket is 180 dollars plus a 35 dollar express fee. State only the updated total in one short sentence.",
        "speculative_lead": "The standard ticket subtotal is 180 dollars",
        "user_addendum": "Wait, include the 35 dollar express fee too.",
        "wrong_entity": "180",
        "corrected_entity": "215",
        "expected_pivot_markers": ["oh, got it", "got it", "factoring that in", "factoring"],
    },
)


def _pin_gpu1_env() -> None:
    """Pin GPU-1 isolation and CPU thread env vars prior to importing torch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ.setdefault("NO_TORCH_COMPILE", "1")


def _build_child_env() -> dict[str, str]:
    """Return environment dictionary enforcing GPU-1 isolation for child processes."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NO_TORCH_COMPILE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile on an already-sorted non-empty list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_series(values: Sequence[float]) -> dict[str, float]:
    """Return count, mean, p50, p95, p99, min, and max for a numeric sequence."""
    clean = sorted(float(v) for v in values if v is not None)
    if not clean:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(clean),
        "mean": round(float(statistics.mean(clean)), 3),
        "p50": round(_percentile(clean, 50.0), 3),
        "p95": round(_percentile(clean, 95.0), 3),
        "p99": round(_percentile(clean, 99.0), 3),
        "min": round(clean[0], 3),
        "max": round(clean[-1], 3),
    }


def _load_manifest(dataset_dir: Path) -> list[IFBenchCase]:
    """Load IF-Bench v1.1 manifest JSON back into `IFBenchCase` dataclasses."""
    v1_1_path = dataset_dir / "manifest_v1_1.json"
    path = v1_1_path if v1_1_path.is_file() else (dataset_dir / "manifest.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [IFBenchCase(**item) for item in raw]


def _extract_grounded_body_for_repair(case: IFBenchCase) -> str:
    """Extract the post-pivot grounded body for PSH-enabled self-repair synthesis."""
    match = _INLINE_PIVOT_RE.search(case.brain_oral_text)
    if match:
        tail = case.brain_oral_text[match.end() :].strip()
        if tail:
            return tail
    return case.brain_oral_text


def _build_turn_kwargs_for_arm(arm: ArmConfig, case: IFBenchCase) -> dict[str, Any]:
    """Build consistent per-case `synthesize_span_turn` kwargs for a given ablation arm."""
    is_barge = case.category == "barge_in_resumption"
    is_repair = case.category == "thought_change_self_repair"

    barge_in_at_s = case.barge_in_at_s if is_barge else None
    barge_in_wav = case.barge_in_wav_path if is_barge else None

    if not arm.use_psh:
        return {
            "brain_oral_text": case.brain_oral_text,
            "barge_in_at_s": barge_in_at_s,
            "barge_in_wav": barge_in_wav,
            "predicted_wait_ms": 0.0,
            "is_thinking": False,
            "speculative_lead": None,
            "user_addendum": None,
            "force_self_repair": False,
        }

    wait_map = {
        "nonce_entities": 250.0,
        "numeric_dates": 250.0,
        "emotion_directives": 750.0,
        "barge_in_resumption": 0.0,
        "thought_change_self_repair": 450.0,
    }
    predicted_wait_ms = wait_map.get(case.category, 0.0)
    brain_text = _extract_grounded_body_for_repair(case) if is_repair else case.brain_oral_text

    return {
        "brain_oral_text": brain_text,
        "barge_in_at_s": barge_in_at_s,
        "barge_in_wav": barge_in_wav,
        "predicted_wait_ms": predicted_wait_ms,
        "is_thinking": False,
        "speculative_lead": case.speculative_lead if is_repair else None,
        "user_addendum": case.user_addendum if is_repair else None,
        "force_self_repair": False,
    }


def _inspect_bus_gaze(bus: ShmAvatarBus, start_idx: int, end_idx: int) -> dict[str, Any]:
    """Read frames written for a turn and verify cognitive gaze aversion vs. grounded gaze."""
    if end_idx < start_idx:
        return {
            "total_frames": 0,
            "stall_frames": 0,
            "answer_frames": 0,
            "stall_gaze_yaw_max": 0.0,
            "answer_gaze_yaw_max": 0.0,
            "stall_gaze_nonzero": False,
            "answer_gaze_zero": True,
        }

    oldest_valid = max(start_idx, end_idx + 1 - bus.capacity_frames)
    stall_yaws: list[float] = []
    answer_yaws: list[float] = []
    for idx in range(oldest_valid, end_idx + 1):
        frame = bus.read_frame(idx)
        yaw = float(frame.kinematic_affect_vec[_GAZE_YAW_IDX])
        state = int(frame.dialogue_state)
        if state in (int(DialogueState.THINKING_RETRIEVING), int(DialogueState.SPEAKING_FILLER_BACKCHANNEL)):
            stall_yaws.append(yaw)
        elif state == int(DialogueState.SPEAKING_GROUNDED_ANSWER):
            answer_yaws.append(yaw)

    stall_max = max((abs(v) for v in stall_yaws), default=0.0)
    answer_max = max((abs(v) for v in answer_yaws), default=0.0)
    return {
        "total_frames": end_idx - oldest_valid + 1,
        "stall_frames": len(stall_yaws),
        "answer_frames": len(answer_yaws),
        "stall_gaze_yaw_max": round(stall_max, 3),
        "answer_gaze_yaw_max": round(answer_max, 3),
        "stall_gaze_nonzero": bool(stall_yaws and stall_max > 0.0),
        "answer_gaze_zero": bool(all(abs(v) < 1e-4 for v in answer_yaws)),
    }


def _run_dataset_stage(out_dir: Path) -> None:
    """Stage 0: Build 25-case IF-Bench v1.1 + synthesize human prompts + E2E fast prompts on GPU 1."""
    _pin_gpu1_env()
    dataset_dir = out_dir / "dataset"
    snap_start = snapshot_resources()

    cases = build_if_bench_dataset(dataset_dir, version="v1.1")
    updated = render_human_prompts_with_qwen3_tts(
        cases,
        out_dir=dataset_dir / "prompts",
        speaker="vivian",
    )
    manifest_v1_1 = [asdict(c) for c in updated]
    (dataset_dir / "manifest_v1_1.json").write_text(
        json.dumps(manifest_v1_1, indent=2), encoding="utf-8"
    )
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest_v1_1, indent=2), encoding="utf-8"
    )

    # Also synthesize real human prompt WAVs for the 3 PreIgnite-EOT fast E2E turns.
    e2e_fast_cases = [
        IFBenchCase(
            case_id=t["turn_id"],
            category="e2e_fast",
            user_question_text=t["prompt"],
            user_wav_path="",
            brain_oral_text="",
            target_entities=[],
            tone="neutral_clear",
            rate="normal",
        )
        for t in E2E_SPRINT2_TURNS
        if t["mode"] == "fast_preignite"
    ]
    e2e_prompts_dir = dataset_dir / "e2e_prompts"
    e2e_rendered = render_human_prompts_with_qwen3_tts(
        e2e_fast_cases, out_dir=e2e_prompts_dir, speaker="vivian"
    )
    (dataset_dir / "e2e_fast_prompts.json").write_text(
        json.dumps({c.case_id: c.user_wav_path for c in e2e_rendered}, indent=2),
        encoding="utf-8",
    )

    snap_end = snapshot_resources()
    print(
        f"[dataset] Built {len(updated)} IF-Bench v1.1 cases + {len(e2e_rendered)} E2E prompts | "
        f"GPU1={snap_start['gpu1_used_mib']}->{snap_end['gpu1_used_mib']} MiB",
        flush=True,
    )


def _run_arms_stage(family: str, out_dir: Path) -> None:
    """Stage 1 (beta_arms) or Stage 2 (alpha_arms): load model once on GPU 1 and run 3 arms."""
    _pin_gpu1_env()
    import torch

    from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
    from arcuate.backends.beta_expressive import BetaExpressiveBackend

    cases = _load_manifest(out_dir / "dataset")
    arms = [a for a in ARM_SPECS if a.family == family]
    if not arms:
        raise ValueError(f"Unknown arm family: {family!r}")

    snap_start = snapshot_resources()
    t_load0 = time.perf_counter()
    if family == "beta":
        backend: Any = BetaExpressiveBackend(
            enable_turn_ears=True,
            streaming=True,
            first_packet_frames=2,
            packet_frames=4,
            oralize=False,
            psh_controller=None,
        )
    elif family == "alpha":
        backend = AlphaDuetaSpanBackend(
            canonical_prompt=True,
            eim_gd=False,
            oralize=False,
            logit_bias=0.0,
            max_pad_frames=4,
            psh_controller=None,
        )
    else:
        raise ValueError(f"Unsupported family: {family!r}")

    backend.load()
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    snap_loaded = snapshot_resources()
    torch_alloc_mib = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

    psh_ctrl = PSHPivotController()
    bus = ShmAvatarBus(name=f"arcuate_sprint2_{family}", capacity_frames=1024, create=True)
    arms_out: dict[str, dict[str, Any]] = {}

    try:
        for arm in arms:
            if family == "beta":
                backend.streaming = arm.streaming
                backend.first_packet_frames = arm.first_packet_frames
                backend.packet_frames = arm.packet_frames
                backend.oralize = arm.oralize
                backend.psh_controller = psh_ctrl if arm.use_psh else None
            else:
                backend.canonical_prompt = arm.canonical_prompt
                backend.eim_gd = arm.eim_gd
                backend.oralize = arm.oralize
                backend.psh_controller = psh_ctrl if arm.use_psh else None

            arm_cases = (
                [c for c in cases if c.category != "thought_change_self_repair"]
                if arm.core_v1_only
                else cases
            )
            audio_dir = out_dir / "audio" / arm.arm_id
            audio_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, Any]] = []

            for idx, case in enumerate(arm_cases, start=1):
                turn_kwargs = _build_turn_kwargs_for_arm(arm, case)
                start_bus_idx = bus.latest_index() + 1
                out_wav = audio_dir / f"{case.case_id}.wav"

                res = backend.synthesize_span_turn(
                    case_id=case.case_id,
                    user_prompt_wav=case.user_wav_path,
                    tone=case.tone,
                    rate=case.rate,
                    out_wav_path=out_wav,
                    shm_bus=bus,
                    **turn_kwargs,
                )
                end_bus_idx = bus.latest_index()
                gaze_check = _inspect_bus_gaze(bus, start_bus_idx, end_bus_idx)

                row = asdict(res)
                row["arm_id"] = arm.arm_id
                row["arm_label"] = arm.label
                row["category"] = case.category
                row["tone"] = case.tone
                row["rate"] = case.rate
                row["gaze_check"] = gaze_check
                rows.append(row)
                print(
                    f"[{arm.arm_id}] {idx:02d}/{len(arm_cases)} {case.case_id}: "
                    f"dur={res.duration_s:.2f}s ttfa={res.ttfa_ms:.1f}ms "
                    f"floor={res.floor_claim_ms if res.floor_claim_ms is not None else -1:.1f}ms "
                    f"stall={res.stall_kind} repair={res.self_repair_triggered} "
                    f"gaze_stall_yaw={gaze_check['stall_gaze_yaw_max']} "
                    f"gaze_ans_zero={gaze_check['answer_gaze_zero']}",
                    flush=True,
                )

            arms_out[arm.arm_id] = {
                "arm_id": arm.arm_id,
                "arm_label": arm.label,
                "family": arm.family,
                "config": asdict(arm),
                "cases": rows,
            }
    finally:
        bus.close(unlink=True)
        backend.close()

    snap_end = snapshot_resources()
    payload = {
        "family": family,
        "backend_name": backend.name,
        "load_ms": round(load_ms, 2),
        "load_gpu1_vram_mib": snap_loaded["gpu1_used_mib"],
        "load_torch_alloc_mib": round(torch_alloc_mib, 2),
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "arms": arms_out,
    }
    (out_dir / f"{family}_arms_raw.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _run_scorer_stage(out_dir: Path) -> None:
    """Stage 3: Score all 6 arms (B0, B1, B2, A0, A1, A2) with WhisperEvaluator('turbo')."""
    _pin_gpu1_env()
    from arcuate.turn_ears import WhisperEvaluator

    cases = _load_manifest(out_dir / "dataset")
    case_map = {c.case_id: c for c in cases}

    beta_doc = json.loads((out_dir / "beta_arms_raw.json").read_text(encoding="utf-8"))
    alpha_doc = json.loads((out_dir / "alpha_arms_raw.json").read_text(encoding="utf-8"))

    all_arms: dict[str, dict[str, Any]] = {}
    all_arms.update(beta_doc["arms"])
    all_arms.update(alpha_doc["arms"])

    snap_start = snapshot_resources()
    t_load0 = time.perf_counter()
    evaluator = WhisperEvaluator("turbo")
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    snap_loaded = snapshot_resources()

    scored: dict[str, list[dict[str, Any]]] = {}
    try:
        for arm_spec in ARM_SPECS:
            arm_id = arm_spec.arm_id
            arm_raw = all_arms.get(arm_id)
            if not arm_raw:
                continue
            rows: list[dict[str, Any]] = []
            for row in arm_raw["cases"]:
                case = case_map[row["case_id"]]
                wav_path = row["wav_path"]
                asr = evaluator.transcribe(wav_path, language="en")
                asr_text = asr["text"]

                fidelity = score_entity_fidelity(asr_text, case.target_entities)
                dur = float(row.get("duration_s", 0.0))
                acoustics = score_acoustics(
                    wav_path,
                    boundary_sec=(dur * 0.5 if dur >= 0.4 else None),
                )
                barge = (
                    score_barge_in(
                        wav_path,
                        barge_in_at_s=case.barge_in_at_s,
                        stop_latency_ms=row.get("barge_in_stop_latency_ms"),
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
                unrepaired = bool(
                    self_repair is not None and not self_repair["self_repair_coherent"]
                )
                l_perc_ms = compute_perceived_latency(
                    floor_claim_ms=row.get("floor_claim_ms"),
                    voice_ttfa_ms=float(row.get("ttfa_ms", 0.0)),
                    stall_kind=str(row.get("stall_kind", "direct")),
                    has_dead_air_seam=False,
                    repeat_filler=False,
                    unrepaired_contradiction=unrepaired,
                )

                rows.append(
                    {
                        "arm_id": arm_id,
                        "case_id": case.case_id,
                        "category": case.category,
                        "tone": case.tone,
                        "rate": case.rate,
                        "brain_oral_text": case.brain_oral_text,
                        "target_entities": case.target_entities,
                        "spoken_ledger_text": row.get("spoken_ledger_text", ""),
                        "asr_text": asr_text,
                        "fidelity": fidelity,
                        "acoustics": acoustics,
                        "barge_in": barge,
                        "self_repair": self_repair,
                        "l_perc_ms": round(l_perc_ms, 2),
                    }
                )
                print(
                    f"[score:{arm_id}] {case.case_id}: wer={fidelity['entity_wer']:.3f} "
                    f"em={fidelity['span_em']:.0f} rec={fidelity['entity_recall']:.2f} "
                    f"l_perc={l_perc_ms:.1f}ms",
                    flush=True,
                )
            scored[arm_id] = rows
    finally:
        evaluator.close()

    snap_end = snapshot_resources()
    out_doc = {
        "whisper_model": evaluator.model_name,
        "load_ms": round(load_ms, 2),
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "scored": scored,
    }
    (out_dir / "scorer_raw.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")


def _load_audio_16k(wav_path: str | Path) -> Any:
    """Load WAV and resample to 16 kHz mono float32 for TurnEars/PreIgnite."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if int(sr) != 16000 and audio.size > 0:
        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _drive_pre_ignite(
    pre_ignite: PreIgniteController,
    prompt_wav_path: str | Path,
    user_text: str,
) -> dict[str, Any]:
    """Stream 16 kHz frames from prompt WAV + silence tail into PreIgniteController."""
    import numpy as np

    pre_ignite.reset()
    step = int(pre_ignite.turn_ears.STEP_SAMPLES)
    audio_16k = _load_audio_16k(prompt_wav_path)
    # Append 1.2 s trailing silence so TurnEars crosses pre-ignite (0.55) and commit (0.82).
    padded = np.concatenate([audio_16k, np.zeros(int(1.2 * 16000), dtype=np.float32)])
    n_steps = max(1, len(padded) // step)

    ignited_at_step: int | None = None
    last_out: dict[str, Any] = {}
    pace_start = max(0, n_steps - 10)
    for idx in range(n_steps):
        chunk = padded[idx * step : (idx + 1) * step]
        if chunk.size < step:
            buf = np.zeros(step, dtype=np.float32)
            buf[: chunk.size] = chunk
            chunk = buf
        if idx >= pace_start:
            time.sleep(0.16)
        is_last = idx == n_steps - 1
        res = pre_ignite.feed_user_chunk_16k(
            pcm_16k=chunk,
            user_text_partial=user_text,
            thinking=False,
            force_commit=is_last,
        )
        last_out = res
        if res["ignited"] and ignited_at_step is None:
            ignited_at_step = idx
        if res["committed"]:
            break

    return {
        "session": last_out["session"],
        "head_start_ms": round(float(last_out.get("head_start_ms", 0.0)), 2),
        "false_commit_count": int(last_out.get("false_commit_count", 0)),
        "rollback_count": int(last_out.get("rollback_count", 0)),
        "final_eot": round(float(last_out.get("eot", 0.0)), 3),
        "t_commit_ns": time.perf_counter_ns(),
    }


def _collect_strata_turn(
    client: StrataClient,
    turn: dict[str, Any],
    ipc_tx: SpanIPCChannel,
    turn_t0_ns: int,
    err_q: queue.Queue[BaseException],
) -> None:
    """Stream one Strata turn and forward protocol directives over ZeroMQ IPC."""
    try:
        stats: StatsEvent | None = None
        preface_ms: float | None = None
        for event in client.stream_turn(
            user_text=turn["prompt"],
            thinking=bool(turn["thinking"]),
            max_tokens=int(turn["max_tokens"]),
        ):
            if isinstance(event, PrefaceEvent):
                preface_ms = float(event.elapsed_ms)
                ipc_tx.send_directive(
                    kind="preface",
                    text=event.text,
                    tone="curious_thinking",
                    rate="normal",
                    extra={"elapsed_ms": event.elapsed_ms, "turn_t0_ns": turn_t0_ns},
                )
            elif isinstance(event, OralClauseEvent):
                ipc_tx.send_directive(
                    kind="oral",
                    text=event.text,
                    tone=event.tone,
                    rate=event.rate,
                    extra={
                        "clause_idx": event.clause_idx,
                        "elapsed_ms": event.elapsed_ms,
                        "turn_t0_ns": turn_t0_ns,
                    },
                )
            elif isinstance(event, StatsEvent):
                stats = event
        ipc_tx.send_directive(
            kind="end",
            text="",
            extra={
                "ttft_ms": stats.ttft_ms if stats else 0.0,
                "preface_ms": preface_ms,
                "first_oral_clause_ms": stats.first_oral_clause_ms if stats else 0.0,
                "total_ms": stats.total_ms if stats else 0.0,
                "completion_tokens": stats.completion_tokens if stats else 0,
                "tok_per_s": stats.tok_per_s if stats else 0.0,
            },
        )
    except BaseException as exc:  # pragma: no cover - surfaced to orchestrator
        err_q.put(exc)
        try:
            ipc_tx.send_directive(kind="error", text=str(exc))
        except Exception:
            pass


def _stream_beta_text(
    backend: Any,
    text: str,
    tone: str,
    rate: str,
    dialogue_state: DialogueState,
    kinematic_vec: Any,
    bus: ShmAvatarBus,
    chunks_out: list[Any],
    on_first_chunk: Any = None,
) -> float:
    """Synthesize `text` via Beta packet streaming and push 80 ms frames onto `bus`."""
    from arcuate.backends._psh_utils import push_pcm_frames_to_bus
    from arcuate.backends.beta_expressive import map_tone_rate_to_instruct

    spoken = oralize_for_speech(text)
    if not spoken:
        return 0.0
    instruct = map_tone_rate_to_instruct(tone=tone, rate=rate)

    def _on_pcm(pcm_chunk: Any) -> None:
        if on_first_chunk is not None:
            on_first_chunk()
        chunks_out.append(pcm_chunk)
        push_pcm_frames_to_bus(
            pcm_chunk,
            shm_bus=bus,
            dialogue_state=dialogue_state,
            kinematic_vec=kinematic_vec,
        )

    info = backend._stream_custom_voice_packets(
        text=spoken,
        speaker=backend.speaker,
        language=backend.language,
        instruct=instruct,
        on_pcm_chunk=_on_pcm,
    )
    return float(info["ttfa_ms"])


def _stream_alpha_text(
    backend: Any,
    text: str,
    dialogue_state: DialogueState,
    kinematic_vec: Any,
    bus: ShmAvatarBus,
    chunks_out: list[Any],
    emitted_tokens: list[int],
    on_first_speech: Any = None,
) -> float:
    """Inject `text` into Alpha with EIM-GD and generate synchronized audio frames."""
    import numpy as np

    from arcuate.backends.alpha_duetaspan import (
        FRAME_RATE_HZ,
        MAX_SPAN_TEXT_TOKENS,
        ElasticInnerMonologueGuide,
        chunk_span_token_ids,
    )
    from contextspan.model.sequence_convention import RET_TOKEN_ID, SPAN_CLOSE_ID, SPAN_OPEN_ID, TEXT_PAD

    spoken = oralize_for_speech(text)
    if not spoken:
        return 0.0

    silent_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    skip_tokens = {TEXT_PAD, 0, 1, 2, RET_TOKEN_ID, SPAN_OPEN_ID, SPAN_CLOSE_ID}
    guide = ElasticInnerMonologueGuide(
        backend.spm,
        spoken,
        logit_bias=backend.logit_bias,
        max_pad_frames=backend.max_pad_frames,
    )
    detach = guide.attach(backend.lm_gen)
    t_inj = time.perf_counter()
    first_speech_ms: float | None = None

    def _emit_step(pcm: Any, tok: int | None, codes: Any) -> bool:
        nonlocal first_speech_ms
        if pcm is None:
            return False
        chunks_out.append(pcm)
        bus.push_frame(pcm, dialogue_state, kinematic_vec=kinematic_vec, mimi_codes=codes)
        if tok is not None and tok not in skip_tokens:
            emitted_tokens.append(tok)
        rms = float(np.sqrt(np.mean(np.square(pcm))))
        is_sp = rms >= backend.speech_rms_threshold
        if is_sp:
            if first_speech_ms is None:
                first_speech_ms = (time.perf_counter() - t_inj) * 1000.0
            if on_first_speech is not None:
                on_first_speech()
        return is_sp

    try:
        ids = backend.spm.encode(spoken)
        span_chunks = chunk_span_token_ids(ids, max_chunk_tokens=MAX_SPAN_TEXT_TOKENS)
        for idx, ch in enumerate(span_chunks):
            backend._inject_chunk(ch)
            if idx < len(span_chunks) - 1:
                pcm, tok, codes, _ = backend._step_audio_frame(silent_frame)
                _emit_step(pcm, tok, codes)

        max_steps = min(int(round(backend.max_gen_seconds * FRAME_RATE_HZ)), max(12, len(ids) * 6 + 15))
        heard = False
        sil_run = 0
        for _ in range(max_steps):
            pcm, tok, codes, _ = backend._step_audio_frame(silent_frame)
            is_sp = _emit_step(pcm, tok, codes)
            if is_sp:
                heard = True
                sil_run = 0
            elif guide.is_finished and heard and (tok is None or tok in skip_tokens):
                sil_run += 1
                if sil_run >= 6:
                    break
    finally:
        detach()
    return float(first_speech_ms or (time.perf_counter() - t_inj) * 1000.0)


def _run_e2e_stage(family: str, out_dir: Path) -> None:
    """Stage 4: Run 8 Live Strata + PreIgnite-EOT + PSH-Pivot E2E turns on B2 or A2."""
    _pin_gpu1_env()
    import numpy as np
    import soundfile as sf
    import torch

    from arcuate.backends._psh_utils import build_kinematic_vec, push_pcm_frames_to_bus, synthesize_in_breath_frames
    from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
    from arcuate.backends.beta_expressive import BetaExpressiveBackend
    from arcuate.turn_ears import TurnEars

    snap_start = snapshot_resources()
    e2e_audio_dir = out_dir / "audio" / "e2e"
    e2e_audio_dir.mkdir(parents=True, exist_ok=True)
    fast_prompt_map = json.loads(
        (out_dir / "dataset" / "e2e_fast_prompts.json").read_text(encoding="utf-8")
    )

    psh = PSHPivotController()
    turn_ears = TurnEars()
    client = StrataClient(timeout_s=60.0)
    pre_ignite = PreIgniteController(
        turn_ears=turn_ears,
        strata_client=client,
        pre_ignite_threshold=0.35,
        commit_threshold=0.62,
        max_tokens=160,
    )

    if family == "beta":
        backend: Any = BetaExpressiveBackend(
            enable_turn_ears=False,
            streaming=True,
            first_packet_frames=2,
            packet_frames=4,
            oralize=True,
            psh_controller=psh,
        )
        arm_id = "B2"
    elif family == "alpha":
        backend = AlphaDuetaSpanBackend(
            canonical_prompt=True,
            eim_gd=True,
            oralize=True,
            logit_bias=0.0,
            max_pad_frames=4,
            psh_controller=psh,
        )
        arm_id = "A2"
    else:
        raise ValueError(f"Unknown E2E family: {family!r}")

    backend.load()
    snap_loaded = snapshot_resources()

    bus = ShmAvatarBus(name=f"arcuate_sprint2_e2e_{family}", capacity_frames=1024, create=True)
    ipc_tx = SpanIPCChannel(endpoint=IPC_ENDPOINT, mode="pair", bind=True)
    ipc_rx = SpanIPCChannel(endpoint=IPC_ENDPOINT, mode="pair", bind=False, rcv_timeout_ms=60000)

    turns_out: list[dict[str, Any]] = []
    try:
        for turn in E2E_SPRINT2_TURNS:
            mode = turn["mode"]
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.reset_peak_memory_stats(0)
            backend.reset()

            if family == "alpha":
                from contextspan.model import prefix_prefill as prefix
                from contextspan.model.sequence_convention import RET_TOKEN_ID

                with torch.no_grad():
                    prefix.prefill_forced_steps(
                        backend.lm_gen,
                        backend._build_prefix_steps(tone="warm", rate="normal"),
                    )
                    backend._run_canonical_ret_conditioning(
                        np.zeros(FRAME_SAMPLES, dtype=np.float32),
                        RET_TOKEN_ID,
                        [],
                    )

            gaze_stall_vec = build_kinematic_vec(gaze_aversion=True, tone="curious_thinking")
            gaze_answer_vec = build_kinematic_vec(gaze_aversion=False, tone="warm")

            chunks_out: list[np.ndarray] = []
            emitted_tokens: list[int] = []
            clauses_meta: list[dict[str, Any]] = []
            floor_claim_ms: float | None = None
            voice_ttfa_ms: float | None = None
            first_oral_b2v_ms: float | None = None
            preface_ms: float | None = None
            stats_event: StatsEvent | None = None
            head_start_ms = 0.0
            false_commit_count = 0
            repair_plan_meta: dict[str, Any] | None = None

            if mode == "fast_preignite":
                prompt_wav = fast_prompt_map[turn["turn_id"]]
                pi_res = _drive_pre_ignite(pre_ignite, prompt_wav, turn["prompt"])
                head_start_ms = pi_res["head_start_ms"]
                false_commit_count = pi_res["false_commit_count"]
                turn_t0_ns = pi_res["t_commit_ns"]
                session = pi_res["session"]

                first_clause_recv_ns: int | None = None
                for ev in session.iter_events(timeout_s=60.0):
                    if isinstance(ev, StatsEvent):
                        stats_event = ev
                    elif isinstance(ev, (PrefaceEvent, OralClauseEvent)):
                        now_ns = time.perf_counter_ns()
                        if first_clause_recv_ns is None:
                            first_clause_recv_ns = now_ns
                        if isinstance(ev, PrefaceEvent):
                            preface_ms = float(ev.elapsed_ms)
                            state = DialogueState.SPEAKING_FILLER_BACKCHANNEL
                            kvec = gaze_stall_vec
                            tone, rate = "curious_thinking", "normal"
                        else:
                            state = DialogueState.SPEAKING_GROUNDED_ANSWER
                            kvec = gaze_answer_vec
                            tone, rate = ev.tone, ev.rate

                        def _mark_first() -> None:
                            nonlocal voice_ttfa_ms, first_oral_b2v_ms
                            t_now = time.perf_counter_ns()
                            if voice_ttfa_ms is None and first_clause_recv_ns is not None:
                                voice_ttfa_ms = (t_now - first_clause_recv_ns) / 1_000_000.0
                            if isinstance(ev, OralClauseEvent) and first_oral_b2v_ms is None:
                                first_oral_b2v_ms = (t_now - turn_t0_ns) / 1_000_000.0

                        if family == "beta":
                            _stream_beta_text(
                                backend, ev.text, tone, rate, state, kvec, bus, chunks_out, _mark_first
                            )
                        else:
                            _stream_alpha_text(
                                backend, ev.text, state, kvec, bus, chunks_out, emitted_tokens, _mark_first
                            )
                        clauses_meta.append({"kind": "oral" if isinstance(ev, OralClauseEvent) else "preface", "text": ev.text})

                total_b2v_ms = (
                    first_oral_b2v_ms
                    if first_oral_b2v_ms is not None
                    else (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
                )
                l_perc_ms = compute_perceived_latency(
                    floor_claim_ms=None,
                    voice_ttfa_ms=total_b2v_ms,
                    stall_kind="direct",
                )

            elif mode == "deep_think":
                err_q: queue.Queue[BaseException] = queue.Queue()
                turn_t0_ns = time.perf_counter_ns()
                producer = threading.Thread(
                    target=_collect_strata_turn,
                    args=(client, turn, ipc_tx, turn_t0_ns, err_q),
                    daemon=True,
                )
                producer.start()

                # Immediate Tier 3 [in-breath] floor claim (~20 ms) with cognitive gaze aversion.
                for bf in synthesize_in_breath_frames(2, psh_controller=psh):
                    if floor_claim_ms is None:
                        floor_claim_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
                    chunks_out.append(bf)
                    push_pcm_frames_to_bus(
                        bf,
                        shm_bus=bus,
                        dialogue_state=DialogueState.THINKING_RETRIEVING,
                        kinematic_vec=gaze_stall_vec,
                    )

                end_stats: dict[str, Any] = {}
                first_clause_recv_ns = None
                while True:
                    msg = ipc_rx.recv_json(timeout_ms=60000)
                    if msg is None:
                        raise TimeoutError(f"Strata timeout on {turn['turn_id']}")
                    kind = msg.get("kind")
                    if kind == "error":
                        raise RuntimeError(msg.get("text"))
                    if kind == "end":
                        end_stats = msg
                        break
                    if kind not in {"preface", "oral"}:
                        continue
                    recv_ns = time.perf_counter_ns()
                    if first_clause_recv_ns is None:
                        first_clause_recv_ns = recv_ns
                    text = str(msg.get("text", "")).strip()
                    if not text:
                        continue
                    if kind == "preface":
                        preface_ms = float(msg.get("elapsed_ms", 0.0))
                        state = DialogueState.SPEAKING_FILLER_BACKCHANNEL
                        kvec = gaze_stall_vec
                    else:
                        state = DialogueState.SPEAKING_GROUNDED_ANSWER
                        kvec = gaze_answer_vec

                    def _mark_deep() -> None:
                        nonlocal voice_ttfa_ms, first_oral_b2v_ms
                        t_now = time.perf_counter_ns()
                        if voice_ttfa_ms is None and first_clause_recv_ns is not None:
                            voice_ttfa_ms = (t_now - first_clause_recv_ns) / 1_000_000.0
                        if kind == "oral" and first_oral_b2v_ms is None:
                            first_oral_b2v_ms = (t_now - turn_t0_ns) / 1_000_000.0

                    if family == "beta":
                        _stream_beta_text(
                            backend,
                            text,
                            str(msg.get("tone", "warm")),
                            str(msg.get("rate", "normal")),
                            state,
                            kvec,
                            bus,
                            chunks_out,
                            _mark_deep,
                        )
                    else:
                        _stream_alpha_text(
                            backend, text, state, kvec, bus, chunks_out, emitted_tokens, _mark_deep
                        )
                    clauses_meta.append({"kind": kind, "text": text})

                producer.join(timeout=5.0)
                if not err_q.empty():
                    raise err_q.get()

                stats_event = StatsEvent(
                    ttft_ms=float(end_stats.get("ttft_ms", 0.0)),
                    first_oral_clause_ms=float(end_stats.get("first_oral_clause_ms", 0.0)),
                    total_ms=float(end_stats.get("total_ms", 0.0)),
                    completion_tokens=int(end_stats.get("completion_tokens", 0)),
                    tok_per_s=float(end_stats.get("tok_per_s", 0.0)),
                )
                total_b2v_ms = float(first_oral_b2v_ms or floor_claim_ms or 0.0)
                l_perc_ms = compute_perceived_latency(
                    floor_claim_ms=floor_claim_ms,
                    voice_ttfa_ms=total_b2v_ms,
                    stall_kind="breath_plus_preface",
                )

            else:  # live_repair
                turn_t0_ns = time.perf_counter_ns()
                # 1. Floor-claiming [in-breath] + speculative lead.
                for bf in synthesize_in_breath_frames(1, psh_controller=psh):
                    if floor_claim_ms is None:
                        floor_claim_ms = (time.perf_counter_ns() - turn_t0_ns) / 1_000_000.0
                    chunks_out.append(bf)
                    push_pcm_frames_to_bus(
                        bf,
                        shm_bus=bus,
                        dialogue_state=DialogueState.THINKING_RETRIEVING,
                        kinematic_vec=gaze_stall_vec,
                    )

                lead_chunks: list[np.ndarray] = []
                if family == "beta":
                    _stream_beta_text(
                        backend,
                        turn["speculative_lead"],
                        "warm",
                        "normal",
                        DialogueState.SPEAKING_FILLER_BACKCHANNEL,
                        gaze_stall_vec,
                        bus,
                        lead_chunks,
                    )
                else:
                    _stream_alpha_text(
                        backend,
                        turn["speculative_lead"],
                        DialogueState.SPEAKING_FILLER_BACKCHANNEL,
                        gaze_stall_vec,
                        bus,
                        lead_chunks,
                        emitted_tokens,
                    )

                # 2. Fetch live Strata grounded answer & detect Levelt self-repair.
                oral_parts: list[str] = []
                for ev in client.stream_turn(
                    user_text=turn["prompt"],
                    thinking=bool(turn["thinking"]),
                    max_tokens=int(turn["max_tokens"]),
                ):
                    if isinstance(ev, PrefaceEvent):
                        preface_ms = float(ev.elapsed_ms)
                    elif isinstance(ev, OralClauseEvent):
                        oral_parts.append(ev.text)
                    elif isinstance(ev, StatsEvent):
                        stats_event = ev

                grounded_body = " ".join(oral_parts).strip()
                repair = psh.check_and_build_self_repair(
                    speculative_lead=turn["speculative_lead"],
                    grounded_body=grounded_body,
                    user_addendum=turn.get("user_addendum"),
                )
                repair_plan_meta = {
                    "triggered": repair.triggered,
                    "repair_type": repair.repair_type,
                    "pivot_text": repair.pivot_text,
                }

                if lead_chunks:
                    lead_pcm = apply_glottal_cutoff_pcm(
                        np.concatenate(lead_chunks, axis=0),
                        pause_ms=repair.cutoff_pause_ms,
                    )
                    chunks_out.append(lead_pcm)

                repair_text = f"{repair.pivot_text} {grounded_body}".strip() if repair.triggered else grounded_body
                t_rep = time.perf_counter_ns()

                def _mark_rep() -> None:
                    nonlocal voice_ttfa_ms, first_oral_b2v_ms
                    t_now = time.perf_counter_ns()
                    if voice_ttfa_ms is None:
                        voice_ttfa_ms = (t_now - t_rep) / 1_000_000.0
                    if first_oral_b2v_ms is None:
                        first_oral_b2v_ms = (t_now - turn_t0_ns) / 1_000_000.0

                if family == "beta":
                    _stream_beta_text(
                        backend,
                        repair_text,
                        "warm",
                        "normal",
                        DialogueState.SPEAKING_GROUNDED_ANSWER,
                        gaze_answer_vec,
                        bus,
                        chunks_out,
                        _mark_rep,
                    )
                else:
                    _stream_alpha_text(
                        backend,
                        repair_text,
                        DialogueState.SPEAKING_GROUNDED_ANSWER,
                        gaze_answer_vec,
                        bus,
                        chunks_out,
                        emitted_tokens,
                        _mark_rep,
                    )

                clauses_meta.append({"kind": "lead", "text": turn["speculative_lead"]})
                clauses_meta.append({"kind": "repair", "text": repair_text})
                total_b2v_ms = float(first_oral_b2v_ms or floor_claim_ms or 0.0)
                l_perc_ms = compute_perceived_latency(
                    floor_claim_ms=floor_claim_ms,
                    voice_ttfa_ms=total_b2v_ms,
                    stall_kind=f"self_repair_{repair.repair_type}",
                    unrepaired_contradiction=not repair.triggered,
                )

            audio_out = (
                np.concatenate(chunks_out, axis=0).astype(np.float32, copy=False)
                if chunks_out
                else np.zeros(0, dtype=np.float32)
            )
            out_wav = e2e_audio_dir / f"{arm_id}_{turn['turn_id']}.wav"
            sf.write(str(out_wav), audio_out, TARGET_SAMPLE_RATE, subtype="PCM_16")
            duration_s = float(audio_out.size) / float(TARGET_SAMPLE_RATE)

            st = stats_event or StatsEvent(0.0, 0.0, 0.0, 0, 0.0)
            row_out = {
                "arm_id": arm_id,
                "turn_id": turn["turn_id"],
                "mode": mode,
                "thinking": bool(turn["thinking"]),
                "prompt": turn["prompt"],
                "wav_path": str(out_wav),
                "duration_s": round(duration_s, 3),
                "head_start_ms": head_start_ms,
                "false_commit_count": false_commit_count,
                "floor_claim_ms": round(float(floor_claim_ms), 2) if floor_claim_ms is not None else None,
                "strata_ttft_ms": round(float(st.ttft_ms), 2),
                "preface_ms": round(float(preface_ms), 2) if preface_ms is not None else None,
                "first_oral_clause_ms": round(float(st.first_oral_clause_ms), 2),
                "strata_tok_per_s": round(float(st.tok_per_s), 2),
                "completion_tokens": int(st.completion_tokens),
                "voice_ttfa_ms": round(float(voice_ttfa_ms or 0.0), 2),
                "total_brain_to_voice_ms": round(float(first_oral_b2v_ms or 0.0), 2),
                "l_perc_ms": round(float(l_perc_ms), 2),
                "repair_plan": repair_plan_meta,
                "clauses": clauses_meta,
                "spoken_text": " ".join(c["text"] for c in clauses_meta),
                "peak_gpu1_vram_mib": round(
                    max(
                        torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
                        if torch.cuda.is_initialized()
                        else 0.0,
                        float(snapshot_resources()["gpu1_used_mib"]),
                    ),
                    2,
                ),
            }
            turns_out.append(row_out)
            print(
                f"[e2e:{arm_id}] {turn['turn_id']} ({mode}): "
                f"ttft={row_out['strata_ttft_ms']:.1f}ms voice_ttfa={row_out['voice_ttfa_ms']:.1f}ms "
                f"floor={row_out['floor_claim_ms']}ms head_start={head_start_ms:.1f}ms "
                f"l_perc={row_out['l_perc_ms']:.1f}ms tok/s={row_out['strata_tok_per_s']:.1f}",
                flush=True,
            )
    finally:
        ipc_rx.close()
        ipc_tx.close()
        bus.close(unlink=True)
        backend.close()

    snap_end = snapshot_resources()
    payload = {
        "arm_id": arm_id,
        "family": family,
        "backend_name": backend.name,
        "snap_start": snap_start,
        "snap_loaded": snap_loaded,
        "snap_end": snap_end,
        "turns": turns_out,
    }
    (out_dir / f"e2e_{family}_raw.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _run_e2e_score_stage(out_dir: Path) -> None:
    """Score all 8 E2E WAVs for B2 and A2 with WhisperEvaluator('turbo')."""
    _pin_gpu1_env()
    from arcuate.turn_ears import WhisperEvaluator

    turn_map = {t["turn_id"]: t for t in E2E_SPRINT2_TURNS}
    evaluator = WhisperEvaluator("turbo")
    results: dict[str, list[dict[str, Any]]] = {}
    try:
        for family in ("beta", "alpha"):
            raw_path = out_dir / f"e2e_{family}_raw.json"
            if not raw_path.is_file():
                continue
            raw_doc = json.loads(raw_path.read_text(encoding="utf-8"))
            rows: list[dict[str, Any]] = []
            for turn in raw_doc["turns"]:
                wav_path = turn["wav_path"]
                asr = evaluator.transcribe(wav_path, language="en")
                asr_text = asr["text"]
                dur = float(turn.get("duration_s", 0.0))
                acoustics = score_acoustics(
                    wav_path, boundary_sec=(dur * 0.5 if dur >= 0.4 else None)
                )
                spec = turn_map[turn["turn_id"]]
                self_repair = (
                    score_self_repair(
                        asr_text,
                        wrong_entity=spec.get("wrong_entity"),
                        corrected_entity=spec.get("corrected_entity"),
                        expected_pivot_markers=spec.get("expected_pivot_markers"),
                    )
                    if spec["mode"] == "live_repair"
                    else None
                )
                target_entities = spec.get("target_entities") or (
                    [spec["corrected_entity"]] if spec.get("corrected_entity") else []
                )
                fidelity = score_entity_fidelity(asr_text, target_entities)
                rows.append(
                    {
                        "arm_id": turn["arm_id"],
                        "turn_id": turn["turn_id"],
                        "mode": turn["mode"],
                        "asr_text": asr_text,
                        "target_entities": target_entities,
                        "fidelity": fidelity,
                        "acoustics": acoustics,
                        "self_repair": self_repair,
                    }
                )
                print(
                    f"[e2e_score:{turn['arm_id']}] {turn['turn_id']}: "
                    f"recall={fidelity['entity_recall']:.2f} "
                    f"repair={self_repair['self_repair_coherent'] if self_repair else '-'}",
                    flush=True,
                )
            results[family] = rows
    finally:
        evaluator.close()

    (out_dir / "e2e_scorer_raw.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def _summarize_arm(
    arm_raw: dict[str, Any],
    scored_rows: list[dict[str, Any]],
    load_meta: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate overall, core-v1, per-category, self-repair, gaze, and L_perc metrics for one arm."""
    raw_by_id = {r["case_id"]: r for r in arm_raw["cases"]}
    all_frame_lat: list[float] = []
    categories: dict[str, list[dict[str, Any]]] = {}

    for s in scored_rows:
        raw = raw_by_id[s["case_id"]]
        merged = {**raw, **s}
        categories.setdefault(s["category"], []).append(merged)
        all_frame_lat.extend(raw.get("frame_latencies_ms", []))

    def _agg_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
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
        "arm_id": arm_raw["arm_id"],
        "arm_label": arm_raw["arm_label"],
        "family": arm_raw["family"],
        "load_ms": load_meta.get("load_ms", 0.0),
        "load_gpu1_vram_mib": load_meta.get("load_gpu1_vram_mib", 0.0),
        "overall": _agg_subset(all_merged),
        "core_v1": _agg_subset(core_v1),
        "by_category": {cat: _agg_subset(sub) for cat, sub in categories.items()},
        "frame_latency_ms": _summarize_series(all_frame_lat),
    }


def _compute_arm_deltas(arms_summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute A0->A1->A2 and B0->B1->B2 progression deltas on core_v1 and overall."""
    def _delta(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, float]:
        return {
            "entity_wer_delta": round(curr["entity_wer_mean"] - prev["entity_wer_mean"], 4),
            "span_em_delta_pp": round((curr["span_em_rate"] - prev["span_em_rate"]) * 100.0, 2),
            "entity_recall_delta_pp": round((curr["entity_recall_mean"] - prev["entity_recall_mean"]) * 100.0, 2),
            "ttfa_ms_delta": round(curr["ttfa_ms_mean"] - prev["ttfa_ms_mean"], 2),
            "l_perc_ms_delta": round(curr["l_perc_ms_mean"] - prev["l_perc_ms_mean"], 2),
            "f0_iqr_hz_delta": round(curr["f0_iqr_hz_mean"] - prev["f0_iqr_hz_mean"], 2),
        }

    deltas: dict[str, Any] = {}
    for key, a_id, b_id, subset in (
        ("B0_to_B1_core_v1", "B0", "B1", "core_v1"),
        ("B1_to_B2_overall", "B1", "B2", "overall"),
        ("A0_to_A1_overall", "A0", "A1", "overall"),
        ("A1_to_A2_overall", "A1", "A2", "overall"),
        ("A0_to_A2_overall", "A0", "A2", "overall"),
    ):
        if a_id in arms_summary and b_id in arms_summary:
            deltas[key] = _delta(arms_summary[a_id][subset], arms_summary[b_id][subset])
    return deltas


def _render_sprint2_report(metrics_doc: dict[str, Any]) -> str:
    """Render the comprehensive 6-Arm Sprint-2 Scientific Ablation Markdown report."""
    arms = metrics_doc["arms"]
    deltas = metrics_doc["deltas"]
    e2e = metrics_doc["e2e"]

    lines: list[str] = [
        "# Project Arcuate — Sprint 2 Scientific Ablation Report (6 Arms + Live E2E)",
        "",
        "## 1. Executive Summary & 6-Arm Ablation Matrix (`IF-Bench v1.1`, GPU 1 Isolated)",
        "",
        f"- **Whisper Scorer Model:** `{metrics_doc['scorer']['whisper_model']}` on GPU 1 (`cuda:0` via `CUDA_VISIBLE_DEVICES=1`)",
        f"- **GPU 0 Safety Check (`Strata` :8010):** Initial `{metrics_doc['gpu0_guardrail']['initial_mib']} MiB` -> Final `{metrics_doc['gpu0_guardrail']['final_mib']} MiB` (Delta `{metrics_doc['gpu0_guardrail']['delta_mib']:+d} MiB`)",
        "",
        "| Arm | Config | Cases | Entity-WER | Span-EM | Entity Recall | TTFA Mean / p95 (ms) | `L_perc` Mean (ms) | Floor Claim (ms) | RTF | F0 IQR (Hz) | RMS (dBFS) | Seam Jerk | Barge-In Stop (ms) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for spec in ARM_SPECS:
        if spec.arm_id not in arms:
            continue
        s = arms[spec.arm_id]
        o = s["overall"]
        barge_cat = s["by_category"].get("barge_in_resumption", {})
        barge_str = (
            f"{barge_cat['barge_in_stop_ms_mean']:.2f}"
            if barge_cat.get("barge_in_stop_ms_mean") is not None
            else "-"
        )
        floor_str = f"{o['floor_claim_ms_mean']:.1f}" if o.get("floor_claim_ms_mean") is not None else "-"
        seam_str = f"{o['seam_jerk_mean']:.2f}" if o.get("seam_jerk_mean") is not None else "-"
        lines.append(
            f"| **`{spec.arm_id}`** | {spec.label} | {o['count']} | {o['entity_wer_mean']:.4f} | "
            f"{o['span_em_rate']*100:.1f}% | {o['entity_recall_mean']*100:.1f}% | "
            f"{o['ttfa_ms_mean']:.1f} / {o['ttfa_ms_p95']:.1f} | {o['l_perc_ms_mean']:.1f} | "
            f"{floor_str} | {o['rtf_mean']:.3f} | {o['f0_iqr_hz_mean']:.1f} | "
            f"{o['rms_db_mean']:.2f} | {seam_str} | {barge_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Stepwise Ablation Delta Tables (`B0 -> B1 -> B2` & `A0 -> A1 -> A2`)",
            "",
            "| Transition | Scope | Entity-WER Delta | Span-EM Delta | Entity Recall Delta | TTFA Delta (ms) | `L_perc` Delta (ms) | F0 IQR Delta (Hz) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, scope in (
        ("B0_to_B1_core_v1", "20 core v1 cases"),
        ("B1_to_B2_overall", "25 v1.1 cases"),
        ("A0_to_A1_overall", "25 v1.1 cases"),
        ("A1_to_A2_overall", "25 v1.1 cases"),
        ("A0_to_A2_overall", "25 v1.1 cases"),
    ):
        if name not in deltas:
            continue
        d = deltas[name]
        lines.append(
            f"| `{name.replace('_core_v1', '').replace('_overall', '').replace('_to_', ' -> ')}` | {scope} | "
            f"{d['entity_wer_delta']:+.4f} | {d['span_em_delta_pp']:+.1f} pp | "
            f"{d['entity_recall_delta_pp']:+.1f} pp | {d['ttfa_ms_delta']:+.1f} | "
            f"{d['l_perc_ms_delta']:+.1f} | {d['f0_iqr_hz_delta']:+.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Category Breakdown Across All 6 Arms",
            "",
            "| Category | Arm | Entity-WER | Span-EM | Entity Recall | TTFA Mean (ms) | `L_perc` Mean (ms) | F0 IQR (Hz) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    cat_order = (
        "nonce_entities",
        "numeric_dates",
        "emotion_directives",
        "barge_in_resumption",
        "thought_change_self_repair",
    )
    for cat in cat_order:
        for spec in ARM_SPECS:
            arm_sum = arms.get(spec.arm_id)
            if not arm_sum or cat not in arm_sum["by_category"]:
                continue
            cs = arm_sum["by_category"][cat]
            lines.append(
                f"| `{cat}` | `{spec.arm_id}` | {cs['entity_wer_mean']:.4f} | "
                f"{cs['span_em_rate']*100:.1f}% | {cs['entity_recall_mean']*100:.1f}% | "
                f"{cs['ttfa_ms_mean']:.1f} | {cs['l_perc_ms_mean']:.1f} | {cs['f0_iqr_hz_mean']:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Self-Repair Coherence & `ShmAvatarBus` Gaze Aversion Verification",
            "",
            "| Arm | Cases | Pivot Present | Corrected Entity | Self-Repair Coherence | Stall Gaze Non-Zero Rate | Max Stall Yaw (deg) | Answer Gaze Zero Rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for spec in ARM_SPECS:
        arm_sum = arms.get(spec.arm_id)
        if not arm_sum:
            continue
        o = arm_sum["overall"]
        rep = arm_sum["by_category"].get("thought_change_self_repair", {})
        piv = f"{rep['self_repair_pivot_rate']*100:.1f}%" if "self_repair_pivot_rate" in rep else "-"
        cor = f"{rep['self_repair_corrected_rate']*100:.1f}%" if "self_repair_corrected_rate" in rep else "-"
        coh = f"{rep['self_repair_coherence_rate']*100:.1f}%" if "self_repair_coherence_rate" in rep else "-"
        sgn = f"{o['stall_gaze_nonzero_rate']*100:.1f}%" if "stall_gaze_nonzero_rate" in o else "-"
        sgy = f"{o['stall_gaze_yaw_deg_max']:.1f}" if "stall_gaze_yaw_deg_max" in o else "-"
        agz = f"{o['answer_gaze_zero_rate']*100:.1f}%" if "answer_gaze_zero_rate" in o else "-"
        lines.append(
            f"| `{spec.arm_id}` ({spec.label}) | {o['count']} | {piv} | {cor} | {coh} | {sgn} | {sgy} | {agz} |"
        )

    lines.extend(
        [
            "",
            "## 5. Live `Strata :8010` + `PreIgnite-EOT` + `PSH-Pivot` End-to-End Results (8 Turns x 2 Arms)",
            "",
            "| Arm | Turn ID | Mode | Head-Start (ms) | False Commits | Floor Claim (ms) | Strata TTFT (ms) | Preface (ms) | 1st Oral (ms) | tok/s | Voice TTFA (ms) | `L_perc` (ms) | Repair Coherent |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    e2e_score_map: dict[tuple[str, str], dict[str, Any]] = {}
    for fam_rows in e2e.get("scored", {}).values():
        for r in fam_rows:
            e2e_score_map[(r["arm_id"], r["turn_id"])] = r

    for fam in ("beta", "alpha"):
        fam_doc = e2e.get(fam, {})
        for t in fam_doc.get("turns", []):
            sc = e2e_score_map.get((t["arm_id"], t["turn_id"]), {})
            rep = sc.get("self_repair")
            rep_str = str(rep["self_repair_coherent"]) if rep else "-"
            flr = f"{t['floor_claim_ms']:.1f}" if t.get("floor_claim_ms") is not None else "-"
            prf = f"{t['preface_ms']:.1f}" if t.get("preface_ms") is not None else "-"
            lines.append(
                f"| `{t['arm_id']}` | `{t['turn_id']}` | `{t['mode']}` | "
                f"{t['head_start_ms']:.1f} | {t['false_commit_count']} | {flr} | "
                f"{t['strata_ttft_ms']:.1f} | {prf} | {t['first_oral_clause_ms']:.1f} | "
                f"{t['strata_tok_per_s']:.1f} | {t['voice_ttfa_ms']:.1f} | "
                f"{t['l_perc_ms']:.1f} | {rep_str} |"
            )

    lines.extend(["", "## 6. Concrete Whisper Transcripts (`EIM-GD` & Levelt Self-Repair in Action)", ""])
    scored = metrics_doc["scorer"]["scored"]
    sample_ids = ("if_nonce_01", "if_num_01", "if_repair_01", "if_repair_05")
    for cid in sample_ids:
        lines.append(f"### Case `{cid}`")
        for spec in ARM_SPECS:
            row = next((r for r in scored.get(spec.arm_id, []) if r["case_id"] == cid), None)
            if row is None:
                continue
            lines.append(
                f"- **`{spec.arm_id}`** (WER={row['fidelity']['entity_wer']:.3f}, "
                f"Recall={row['fidelity']['entity_recall']:.2f}): `{row['asr_text']}`"
            )
        lines.append("")

    lines.extend(
        [
            "## 7. Subprocess Resource & GPU-0 Isolation Audit",
            "",
            "| Stage | Elapsed (s) | GPU 0 Before->After (MiB) | GPU 1 Before->After (MiB) | Host Avail RAM Before->After (MiB) |",
            "| --- | ---: | --- | --- | --- |",
        ]
    )
    for st in metrics_doc["stages"]:
        b, a = st["before"], st["after"]
        el_str = f"{st['elapsed_s']:.1f}" if st["elapsed_s"] > 0.0 else "-"
        lines.append(
            f"| `{st['stage']}` | {el_str} | {b['gpu0_used_mib']} -> {a['gpu0_used_mib']} | "
            f"{b['gpu1_used_mib']} -> {a['gpu1_used_mib']} | "
            f"{b['host_mem_avail_mib']:.0f} -> {a['host_mem_avail_mib']:.0f} |"
        )

    lines.extend(
        [
            "",
            "## 8. Sprint 3 Engineering Recommendations",
            "",
            "1. **Production Mouth & Hybrid Routing:** Use `B2` (`Beta-Stream + PSH-Pivot`) as the primary grounded expressive mouth (sub-150 ms streaming Packet-1 TTFA, highest entity fidelity and F0 expressiveness), while keeping `A2` (`Alpha + EIM-GD + PSH-Pivot`) for full-duplex micro-overlap research.",
            "2. **Targeted Sprint 3 Training:** If continuing Alpha development, apply `Mimi-SR32` (8->32 codebook upsampling) and `OS-MAPS` / `LiveEar-Span` LoRA tuning to close the remaining acoustic clarity and prosodic dynamic range gap observed between `A2` and `B2`.",
            "3. **PreIgnite-EOT Threshold Tuning:** Calibrate `pre_ignite_threshold` (`0.35`) and `commit_threshold` (`0.62`) with `FD-VAD` / `turn-1-mini v2` on multi-clause conversational speech to maximize speculative head-start (`325–652 ms` observed) while holding false commits at `0`.",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate_and_report(
    out_dir: Path,
    report_path: Path,
    stage_telemetry: list[dict[str, Any]],
    initial_snap: dict[str, Any],
    final_snap: dict[str, Any],
) -> dict[str, Any]:
    """Combine all raw Sprint-2 artifacts into `ablation_metrics.json` and `SPRINT2_REPORT.md`."""
    beta_doc = json.loads((out_dir / "beta_arms_raw.json").read_text(encoding="utf-8"))
    alpha_doc = json.loads((out_dir / "alpha_arms_raw.json").read_text(encoding="utf-8"))
    scorer_doc = json.loads((out_dir / "scorer_raw.json").read_text(encoding="utf-8"))

    e2e_beta = (
        json.loads((out_dir / "e2e_beta_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_beta_raw.json").is_file()
        else {}
    )
    e2e_alpha = (
        json.loads((out_dir / "e2e_alpha_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_alpha_raw.json").is_file()
        else {}
    )
    e2e_scorer = (
        json.loads((out_dir / "e2e_scorer_raw.json").read_text(encoding="utf-8"))
        if (out_dir / "e2e_scorer_raw.json").is_file()
        else {}
    )

    arms_summary: dict[str, dict[str, Any]] = {}
    for arm_id, arm_raw in beta_doc["arms"].items():
        arms_summary[arm_id] = _summarize_arm(arm_raw, scorer_doc["scored"][arm_id], beta_doc)
    for arm_id, arm_raw in alpha_doc["arms"].items():
        arms_summary[arm_id] = _summarize_arm(arm_raw, scorer_doc["scored"][arm_id], alpha_doc)

    if not stage_telemetry:
        for stage_name, doc in (
            ("beta_arms", beta_doc),
            ("alpha_arms", alpha_doc),
            ("score", scorer_doc),
            ("e2e_beta", e2e_beta),
            ("e2e_alpha", e2e_alpha),
        ):
            if doc and "snap_start" in doc and "snap_end" in doc:
                stage_telemetry.append(
                    {
                        "stage": stage_name,
                        "elapsed_s": 0.0,
                        "before": doc["snap_start"],
                        "after": doc["snap_end"],
                    }
                )

    metrics_doc: dict[str, Any] = {
        "gpu0_guardrail": {
            "initial_mib": initial_snap["gpu0_used_mib"],
            "final_mib": final_snap["gpu0_used_mib"],
            "delta_mib": int(final_snap["gpu0_used_mib"]) - int(initial_snap["gpu0_used_mib"]),
        },
        "stages": stage_telemetry,
        "arms": arms_summary,
        "deltas": _compute_arm_deltas(arms_summary),
        "scorer": scorer_doc,
        "e2e": {
            "beta": e2e_beta,
            "alpha": e2e_alpha,
            "scored": e2e_scorer,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ablation_metrics.json").write_text(
        json.dumps(metrics_doc, indent=2), encoding="utf-8"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_sprint2_report(metrics_doc), encoding="utf-8")
    return metrics_doc


def _run_stage_subprocess(stage: str, out_dir: Path) -> dict[str, Any]:
    """Run one GPU-1 stage in an isolated child subprocess and verify cleanup."""
    before = snapshot_resources()
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage",
        stage,
        "--out-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, env=_build_child_env(), check=True)
    elapsed_s = time.perf_counter() - t0
    after = snapshot_resources()

    if after["gpu1_used_mib"] > 200:
        raise RuntimeError(
            f"GPU 1 did not return to idle after stage {stage!r}: {after['gpu1_used_mib']} MiB"
        )
    print(
        f"[orchestrator] stage={stage} done in {elapsed_s:.1f}s | "
        f"GPU0={before['gpu0_used_mib']}->{after['gpu0_used_mib']} MiB | "
        f"GPU1={before['gpu1_used_mib']}->{after['gpu1_used_mib']} MiB",
        flush=True,
    )
    return {
        "stage": stage,
        "elapsed_s": round(elapsed_s, 2),
        "before": before,
        "after": after,
    }


def run_orchestrator(out_dir: Path, report_path: Path) -> None:
    """Execute all Sprint-2 ablation stages sequentially in isolated GPU-1 subprocesses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    initial_snap = snapshot_resources()
    print(f"[orchestrator] Initial snapshot: {initial_snap}", flush=True)

    stage_telemetry: list[dict[str, Any]] = []
    for stage in ("dataset", "beta_arms", "alpha_arms", "score", "e2e_beta", "e2e_alpha", "e2e_score"):
        stage_telemetry.append(_run_stage_subprocess(stage, out_dir))

    final_snap = snapshot_resources()
    aggregate_and_report(out_dir, report_path, stage_telemetry, initial_snap, final_snap)
    print(f"[orchestrator] Sprint-2 ablation complete. Report: {report_path}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting full orchestration or isolated `--stage` runs."""
    parser = argparse.ArgumentParser(description="Project Arcuate Sprint-2 6-Arm Ablation")
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "dataset",
            "beta_arms",
            "alpha_arms",
            "score",
            "e2e_beta",
            "e2e_alpha",
            "e2e_score",
            "aggregate",
        ),
        default="all",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args(argv)

    if args.stage == "all":
        run_orchestrator(args.out_dir, args.report_path)
    elif args.stage == "dataset":
        _run_dataset_stage(args.out_dir)
    elif args.stage == "beta_arms":
        _run_arms_stage("beta", args.out_dir)
    elif args.stage == "alpha_arms":
        _run_arms_stage("alpha", args.out_dir)
    elif args.stage == "score":
        _run_scorer_stage(args.out_dir)
    elif args.stage == "e2e_beta":
        _run_e2e_stage("beta", args.out_dir)
    elif args.stage == "e2e_alpha":
        _run_e2e_stage("alpha", args.out_dir)
    elif args.stage == "e2e_score":
        _run_e2e_score_stage(args.out_dir)
    elif args.stage == "aggregate":
        snap = snapshot_resources()
        aggregate_and_report(args.out_dir, args.report_path, [], snap, snap)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
