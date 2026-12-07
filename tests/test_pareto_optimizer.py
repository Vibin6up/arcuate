"""CPU unit tests for Sprint-3 NSGA-II Pareto optimizer (`arcuate.bench.pareto_optimizer`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from arcuate.backends.beta_expressive import BetaExpressiveBackend
from arcuate.bench.pareto_optimizer import (
    CORE_CATEGORIES,
    DEFAULT_B2_BASELINE_PARAMS,
    MAX_RTF,
    MAX_VRAM_MIB,
    apply_b2_config,
    compute_pareto_front,
    load_or_build_if_bench_cases,
    main as pareto_cli_main,
    run_pareto_optimization,
    select_stratified_cases,
    select_utopian_knee,
)
from arcuate.psh_pivot import PSHPivotController


def test_stratified_subset_covers_all_core_categories(tmp_path: Path) -> None:
    """Verify 8-case stratified IF-Bench v1.1 subset covers all 5 core categories."""
    cases = load_or_build_if_bench_cases(output_dir=tmp_path)
    subset = select_stratified_cases(cases, n_cases=8, seed=42)

    assert len(subset) == 8
    assert len({c.case_id for c in subset}) == 8
    cats_present = {c.category for c in subset}
    assert set(CORE_CATEGORIES).issubset(cats_present)


def test_apply_b2_config_supports_set_runtime_config_and_direct_attrs() -> None:
    """Verify apply_b2_config handles both `set_runtime_config(cfg)` and direct attributes."""
    # 1. Existing BetaExpressiveBackend without calling .load() (no GPU model loaded).
    psh = PSHPivotController()
    backend = BetaExpressiveBackend(enable_turn_ears=False, psh_controller=psh)
    cfg = dict(DEFAULT_B2_BASELINE_PARAMS)
    cfg["first_packet_frames"] = 3
    cfg["packet_frames"] = 6
    cfg["temperature"] = 0.65
    cfg["stall_threshold_ms"] = 220.0

    applied = apply_b2_config(backend, cfg)
    assert applied["first_packet_frames"] == 3
    assert applied["packet_frames"] == 6
    assert backend.first_packet_frames == 3
    assert backend.packet_frames == 6
    assert backend.streaming is True
    assert backend.oralize is True
    assert backend.runtime_config["temperature"] == 0.65
    assert psh.runtime_config["stall_threshold_ms"] == 220.0

    # 2. Backend exposing an optional `set_runtime_config(cfg)` method.
    received: list[dict[str, Any]] = []

    class _HookBackend:
        def __init__(self) -> None:
            self.first_packet_frames = 2
            self.packet_frames = 4
            self.streaming = True
            self.oralize = True
            self.psh_controller = SimpleNamespace()

        def set_runtime_config(self, config: dict[str, Any]) -> None:
            received.append(dict(config))

    hook_backend = _HookBackend()
    apply_b2_config(hook_backend, cfg)
    assert len(received) == 1
    assert received[0]["first_packet_frames"] == 3
    assert received[0]["temperature"] == 0.65
    assert hook_backend.first_packet_frames == 3
    assert hook_backend.psh_controller.stall_threshold_ms == 220.0


def test_mock_nsgaii_run_schemas_and_nonempty_pareto(tmp_path: Path) -> None:
    """Verify 8-trial `--mock` NSGA-II run writes valid schemas and a non-empty Pareto front."""
    out_dir = tmp_path / "sprint3_mock"
    pareto_cli_main(
        [
            "--mock",
            "--n-trials",
            "8",
            "--cases",
            "8",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ]
    )

    trials_path = out_dir / "pareto_trials.json"
    optimal_path = out_dir / "optimal_b2_config.json"
    assert trials_path.is_file()
    assert optimal_path.is_file()

    trials_doc = json.loads(trials_path.read_text(encoding="utf-8"))
    opt_doc = json.loads(optimal_path.read_text(encoding="utf-8"))

    assert trials_doc["metadata"]["n_trials"] == 8
    assert trials_doc["metadata"]["n_cases"] == 8
    assert trials_doc["metadata"]["mock"] is True
    assert trials_doc["metadata"]["pareto_count"] >= 1
    assert len(trials_doc["trials"]) == 8

    required_trial_keys = {
        "trial_number",
        "params",
        "Q_sem",
        "Q_emo",
        "L_perc",
        "rtf",
        "vram_mib",
        "feasible",
        "is_pareto",
        "is_optimal",
    }
    pareto_trials = []
    optimal_trials = []
    for row in trials_doc["trials"]:
        assert required_trial_keys.issubset(row.keys())
        assert 0.0 <= row["Q_sem"] <= 1.0
        assert 0.0 <= row["Q_emo"] <= 1.0
        assert row["L_perc"] >= 0.0
        if row["is_pareto"]:
            assert row["feasible"] is True
            assert row["rtf"] <= MAX_RTF
            assert row["vram_mib"] <= MAX_VRAM_MIB
            pareto_trials.append(row)
        if row["is_optimal"]:
            optimal_trials.append(row)

    assert len(pareto_trials) >= 1
    assert len(optimal_trials) == 1
    assert optimal_trials[0]["trial_number"] == opt_doc["trial_number"]

    for key in (
        "trial_number",
        "params",
        "metrics",
        "utopian_distance",
        "feasible",
        "pareto_front_size",
        "baseline_comparison",
    ):
        assert key in opt_doc
    assert opt_doc["feasible"] is True
    assert opt_doc["pareto_front_size"] == len(pareto_trials)
    assert opt_doc["utopian_distance"] is not None
    assert "deltas" in opt_doc["baseline_comparison"]


def test_hard_constraint_filter_rejects_high_rtf_and_vram() -> None:
    """Verify trials exceeding RTF > 0.85 or VRAM > 22.8 GiB are excluded from Pareto & knee."""
    synthetic_trials = [
        # Dominates everything on objectives, but violates RTF > 0.85
        {"trial_number": 0, "Q_sem": 0.99, "Q_emo": 0.99, "L_perc": 40.0, "rtf": 0.86, "vram_mib": 5000.0},
        # Dominates everything on objectives, but violates VRAM > 22.8 GiB (23347.2 MiB)
        {"trial_number": 1, "Q_sem": 0.98, "Q_emo": 0.98, "L_perc": 50.0, "rtf": 0.50, "vram_mib": 23348.0},
        # Feasible boundary point (exact RTF=0.85, VRAM <= limit)
        {"trial_number": 2, "Q_sem": 0.86, "Q_emo": 0.78, "L_perc": 120.0, "rtf": 0.85, "vram_mib": 6000.0},
        # Feasible low-latency trade-off
        {"trial_number": 3, "Q_sem": 0.82, "Q_emo": 0.74, "L_perc": 90.0, "rtf": 0.60, "vram_mib": 5200.0},
    ]

    front = compute_pareto_front(synthetic_trials)
    assert 0 not in front
    assert 1 not in front
    assert set(front) == {2, 3}

    knee = select_utopian_knee(synthetic_trials)
    assert knee["fallback_used"] is False
    assert knee["optimal_trial_number"] in {2, 3}
    assert knee["optimal_trial_number"] not in {0, 1}


def test_utopian_distance_knee_picks_balanced_knee_and_handles_all_infeasible() -> None:
    """Verify utopian-distance knee selector picks the balanced knee on synthetic Pareto points."""
    # Pareto front with 3 non-dominated points:
    # - Trial 10: extreme Q_sem=1.0, poor Q_emo=0.0, poor L_perc=300.0 -> norm (1, 0, 0), dist=sqrt(2)
    # - Trial 11: poor Q_sem=0.0, extreme Q_emo=1.0, poor L_perc=300.0 -> norm (0, 1, 0), dist=sqrt(2)
    # - Trial 12: balanced knee Q_sem=0.85, Q_emo=0.85, L_perc=100.0 -> norm (0.85, 0.85, 1.0), dist=sqrt(2*0.15^2)
    # - Trial 13: poor Q_sem=0.0, poor Q_emo=0.0, extreme L_perc=100.0 -> norm (0, 0, 1), dist=sqrt(2)
    synthetic = [
        {"trial_number": 10, "Q_sem": 1.00, "Q_emo": 0.00, "L_perc": 300.0, "rtf": 0.50, "vram_mib": 5000.0},
        {"trial_number": 11, "Q_sem": 0.00, "Q_emo": 1.00, "L_perc": 300.0, "rtf": 0.50, "vram_mib": 5000.0},
        {"trial_number": 12, "Q_sem": 0.85, "Q_emo": 0.85, "L_perc": 100.0, "rtf": 0.50, "vram_mib": 5000.0},
        {"trial_number": 13, "Q_sem": 0.00, "Q_emo": 0.00, "L_perc": 100.0, "rtf": 0.50, "vram_mib": 5000.0},
        # Dominated feasible point (worse than 12 in all 3 objectives)
        {"trial_number": 14, "Q_sem": 0.70, "Q_emo": 0.70, "L_perc": 150.0, "rtf": 0.45, "vram_mib": 4900.0},
    ]

    front = compute_pareto_front(synthetic)
    assert set(front) == {10, 11, 12}

    knee = select_utopian_knee(synthetic)
    assert knee["fallback_used"] is False
    assert knee["optimal_trial_number"] == 12
    expected_dist = math.sqrt(0.15**2 + 0.15**2 + 0.0**2)
    assert math.isclose(knee["utopian_distance"], expected_dist, rel_tol=1e-5, abs_tol=1e-5)

    # All-infeasible fallback should pick minimum constraint violation.
    all_infeasible = [
        {"trial_number": 20, "Q_sem": 0.90, "Q_emo": 0.90, "L_perc": 80.0, "rtf": 1.40, "vram_mib": 6000.0},
        {"trial_number": 21, "Q_sem": 0.80, "Q_emo": 0.80, "L_perc": 110.0, "rtf": 0.88, "vram_mib": 6000.0},
    ]
    fb = select_utopian_knee(all_infeasible)
    assert fb["fallback_used"] is True
    assert fb["pareto_trial_numbers"] == []
    assert fb["optimal_trial_number"] == 21


def test_run_pareto_optimization_programmatic_determinism(tmp_path: Path) -> None:
    """Verify `run_pareto_optimization` is importable and deterministic across identical seeds."""
    res_a = run_pareto_optimization(n_trials=6, n_cases=8, output_dir=tmp_path / "run_a", mock=True, seed=7)
    res_b = run_pareto_optimization(n_trials=6, n_cases=8, output_dir=tmp_path / "run_b", mock=True, seed=7)

    assert res_a["optimal_config"]["trial_number"] == res_b["optimal_config"]["trial_number"]
    assert res_a["optimal_config"]["params"] == res_b["optimal_config"]["params"]
    assert res_a["optimal_config"]["metrics"] == res_b["optimal_config"]["metrics"]
