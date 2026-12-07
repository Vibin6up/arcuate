"""CPU unit tests for Sprint-2 6-Arm Ablation orchestration, kwargs, gaze audit, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
import uuid

import numpy as np

from arcuate.bench.if_bench import build_if_bench_dataset
from arcuate.bench.run_sprint2_ablation import (
    ARM_MAP,
    ARM_SPECS,
    E2E_SPRINT2_TURNS,
    _build_turn_kwargs_for_arm,
    _extract_grounded_body_for_repair,
    _inspect_bus_gaze,
    aggregate_and_report,
)
from arcuate.psh_pivot import PSHPivotController
from arcuate.shm_bus import KINEMATIC_AFFECT_FIELDS, PCM_24K_SAMPLES, DialogueState, ShmAvatarBus


def test_arm_specs_and_e2e_turns_structure() -> None:
    """Verify exact 6 arms and 8 live E2E turn breakdown."""
    assert [a.arm_id for a in ARM_SPECS] == ["B0", "B1", "B2", "A0", "A1", "A2"]
    assert ARM_MAP["B0"].core_v1_only is True
    assert ARM_MAP["B1"].streaming is True and ARM_MAP["B1"].oralize is True
    assert ARM_MAP["B2"].use_psh is True
    assert ARM_MAP["A0"].canonical_prompt is True and ARM_MAP["A0"].eim_gd is False
    assert ARM_MAP["A1"].eim_gd is True and ARM_MAP["A1"].oralize is True
    assert ARM_MAP["A2"].use_psh is True

    assert len(E2E_SPRINT2_TURNS) == 8
    modes = [t["mode"] for t in E2E_SPRINT2_TURNS]
    assert modes.count("fast_preignite") == 3
    assert modes.count("deep_think") == 3
    assert modes.count("live_repair") == 2


def test_build_turn_kwargs_and_self_repair_triggers(tmp_path: Path) -> None:
    """Verify PSH wait mapping, grounded body extraction, and all 5 self-repair triggers."""
    cases = build_if_bench_dataset(tmp_path / "ds", version="v1.1")
    ctrl = PSHPivotController()

    for case in cases:
        kw_b1 = _build_turn_kwargs_for_arm(ARM_MAP["B1"], case)
        kw_b2 = _build_turn_kwargs_for_arm(ARM_MAP["B2"], case)

        if case.category == "barge_in_resumption":
            assert kw_b1["barge_in_at_s"] == 1.6
            assert kw_b2["barge_in_at_s"] == 1.6
        else:
            # Repair addendum case (if_repair_05) must not hard-halt as a barge-in.
            assert kw_b1["barge_in_at_s"] is None
            assert kw_b2["barge_in_at_s"] is None

        if case.category in ("nonce_entities", "numeric_dates"):
            assert kw_b2["predicted_wait_ms"] == 250.0
        elif case.category == "emotion_directives":
            assert kw_b2["predicted_wait_ms"] == 750.0
        elif case.category == "thought_change_self_repair":
            assert kw_b2["predicted_wait_ms"] == 450.0
            body = _extract_grounded_body_for_repair(case)
            assert body != case.brain_oral_text
            plan = ctrl.check_and_build_self_repair(
                speculative_lead=kw_b2["speculative_lead"] or "",
                grounded_body=body,
                user_addendum=kw_b2["user_addendum"],
            )
            assert plan.triggered is True, f"Self-repair did not trigger for {case.case_id}"

    # Verify word-form numbers ("three hundred sixty") also trigger contradiction detection.
    word_plan = ctrl.check_and_build_self_repair(
        speculative_lead="The total looks like 300 dollars",
        grounded_body="The final total comes out to exactly three hundred sixty dollars.",
    )
    assert word_plan.triggered is True
    assert word_plan.repair_type == "contradiction"


def test_inspect_bus_gaze_aversion_roundtrip() -> None:
    """Verify _inspect_bus_gaze detects non-zero yaw during stalls and 0.0 during answers."""
    yaw_idx = KINEMATIC_AFFECT_FIELDS.index("gaze_yaw_deg")
    bus = ShmAvatarBus(name=f"arcuate_test_gaze_{uuid.uuid4().hex[:8]}", capacity_frames=16, create=True)
    try:
        k_stall = np.zeros(12, dtype=np.float32)
        k_stall[yaw_idx] = 8.5
        k_ans = np.zeros(12, dtype=np.float32)
        pcm = np.zeros(PCM_24K_SAMPLES, dtype=np.float32)

        bus.push_frame(pcm, DialogueState.THINKING_RETRIEVING, kinematic_vec=k_stall)
        bus.push_frame(pcm, DialogueState.SPEAKING_FILLER_BACKCHANNEL, kinematic_vec=k_stall)
        bus.push_frame(pcm, DialogueState.SPEAKING_GROUNDED_ANSWER, kinematic_vec=k_ans)

        audit = _inspect_bus_gaze(bus, 0, bus.latest_index())
        assert audit["stall_frames"] == 2
        assert audit["answer_frames"] == 1
        assert audit["stall_gaze_nonzero"] is True
        assert audit["stall_gaze_yaw_max"] == 8.5
        assert audit["answer_gaze_zero"] is True
    finally:
        bus.close(unlink=True)


def test_aggregate_and_render_sprint2_report_synthetic(tmp_path: Path) -> None:
    """Verify 6-arm JSON aggregation, delta computation, and Markdown rendering."""
    cats = (
        "nonce_entities",
        "numeric_dates",
        "emotion_directives",
        "barge_in_resumption",
        "thought_change_self_repair",
    )

    def _make_arm_raw(arm_id: str, family: str, label: str, core_only: bool, use_psh: bool) -> dict:
        rows = []
        for idx, cat in enumerate(cats):
            if core_only and cat == "thought_change_self_repair":
                continue
            rows.append(
                {
                    "arm_id": arm_id,
                    "arm_label": label,
                    "case_id": f"c_{idx}",
                    "category": cat,
                    "tone": "neutral_clear",
                    "rate": "normal",
                    "duration_s": 2.0,
                    "ttfa_ms": 110.0 if arm_id != "B0" else 1600.0,
                    "total_synth_ms": 900.0,
                    "rtf": 0.45,
                    "frame_latencies_ms": [0.1, 0.2],
                    "floor_claim_ms": 15.0 if use_psh else None,
                    "stall_kind": "in_breath" if use_psh else "direct",
                    "self_repair_triggered": bool(use_psh and cat == "thought_change_self_repair"),
                    "spoken_ledger_text": "actually forty two",
                    "peak_gpu1_vram_mib": 4500.0 if family == "beta" else 18800.0,
                    "gaze_check": {
                        "total_frames": 10,
                        "stall_frames": 2 if use_psh else 0,
                        "answer_frames": 8,
                        "stall_gaze_yaw_max": 8.0 if use_psh else 0.0,
                        "answer_gaze_yaw_max": 0.0,
                        "stall_gaze_nonzero": use_psh,
                        "answer_gaze_zero": True,
                    },
                }
            )
        return {"arm_id": arm_id, "arm_label": label, "family": family, "config": {}, "cases": rows}

    beta_arms = {
        "B0": _make_arm_raw("B0", "beta", "Beta-Blocking", True, False),
        "B1": _make_arm_raw("B1", "beta", "Beta-Stream", False, False),
        "B2": _make_arm_raw("B2", "beta", "Beta-Stream + PSH-Pivot", False, True),
    }
    alpha_arms = {
        "A0": _make_arm_raw("A0", "alpha", "Alpha-Clean", False, False),
        "A1": _make_arm_raw("A1", "alpha", "Alpha + EIM-GD", False, False),
        "A2": _make_arm_raw("A2", "alpha", "Alpha + EIM-GD + PSH-Pivot", False, True),
    }
    (tmp_path / "beta_arms_raw.json").write_text(
        json.dumps({"load_ms": 2000.0, "load_gpu1_vram_mib": 4500, "arms": beta_arms}),
        encoding="utf-8",
    )
    (tmp_path / "alpha_arms_raw.json").write_text(
        json.dumps({"load_ms": 3500.0, "load_gpu1_vram_mib": 18800, "arms": alpha_arms}),
        encoding="utf-8",
    )

    scored = {}
    for arm_id in ("B0", "B1", "B2", "A0", "A1", "A2"):
        rows = []
        for idx, cat in enumerate(cats):
            if arm_id == "B0" and cat == "thought_change_self_repair":
                continue
            rows.append(
                {
                    "arm_id": arm_id,
                    "case_id": f"c_{idx}",
                    "category": cat,
                    "tone": "neutral_clear",
                    "rate": "normal",
                    "brain_oral_text": "hello",
                    "target_entities": ["42"],
                    "spoken_ledger_text": "forty two",
                    "asr_text": "actually 42",
                    "fidelity": {"entity_wer": 0.0, "span_em": 1.0, "entity_recall": 1.0, "matched": ["42"], "missed": []},
                    "acoustics": {"f0_mean_hz": 150.0, "f0_std_hz": 20.0, "f0_iqr_hz": 30.0, "rms_db": -20.0, "seam_jerk": 2.0},
                    "barge_in": {"stop_latency_ms": 5.0, "within_40ms": True, "clean_halt": True} if cat == "barge_in_resumption" else None,
                    "self_repair": {"pivot_present": True, "corrected_present": True, "self_repair_coherent": True} if cat == "thought_change_self_repair" else None,
                    "l_perc_ms": 15.0 if arm_id in ("B2", "A2") else 110.0,
                }
            )
        scored[arm_id] = rows
    (tmp_path / "scorer_raw.json").write_text(
        json.dumps({"whisper_model": "turbo", "scored": scored}),
        encoding="utf-8",
    )

    report_path = tmp_path / "SPRINT2_REPORT.md"
    doc = aggregate_and_report(
        out_dir=tmp_path,
        report_path=report_path,
        stage_telemetry=[],
        initial_snap={"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 28000.0},
        final_snap={"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 28000.0},
    )
    assert (tmp_path / "ablation_metrics.json").is_file()
    assert report_path.is_file()
    assert set(doc["arms"].keys()) == {"B0", "B1", "B2", "A0", "A1", "A2"}
    assert "B0_to_B1_core_v1" in doc["deltas"]
    assert "A0_to_A2_overall" in doc["deltas"]
