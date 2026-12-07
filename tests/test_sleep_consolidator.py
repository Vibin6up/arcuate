"""CPU unit tests for `arcuate.platonic.sleep_consolidator`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from arcuate.platonic.sleep_consolidator import (
    DEFAULT_ALPHA_STATES_PATH,
    VALID_EPISODE_TAGS,
    WakeEpisode,
    WakeSleepWoodburyConsolidator,
    main,
    run_multicycle_sleep_benchmark,
)


def _make_synthetic_weights_and_bg(
    *,
    layers: tuple[int, ...] = (24, 28),
    d_out: int = 128,
    d_ff: int = 384,
    n_bg: int = 40,
    seed: int = 17,
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Build synthetic per-layer W_down and K_bg tensors."""
    gen = torch.Generator().manual_seed(seed)
    weights: dict[int, torch.Tensor] = {}
    bg_keys: dict[int, torch.Tensor] = {}
    bg_split = d_ff // 2
    for idx in layers:
        weights[idx] = torch.randn(d_out, d_ff, generator=gen, dtype=torch.float32) / math.sqrt(
            float(d_ff)
        )
        k_bg = torch.zeros(d_ff, n_bg, dtype=torch.float32)
        k_bg[:bg_split, :] = torch.randn(bg_split, n_bg, generator=gen) * 0.35
        k_bg[bg_split:, :] = torch.randn(d_ff - bg_split, n_bg, generator=gen) * 0.01
        bg_keys[idx] = k_bg
    return weights, bg_keys


def test_wake_episode_shapes_and_validation() -> None:
    """WakeEpisode normalizes 1D/2D tensors and enforces tags and matching columns."""
    ep_1d = WakeEpisode(
        episode_id="ep_1d",
        k_edit=torch.randn(64),
        target_residual=torch.randn(32),
        tag="prosody",
    )
    assert ep_1d.k_matrix.shape == (64, 1)
    assert ep_1d.residual_matrix.shape == (32, 1)

    ep_2d = WakeEpisode(
        episode_id="ep_2d",
        k_edit=torch.randn(64, 4),
        target_residual=torch.randn(32, 4),
        tag="gaze",
        layer_idx=28,
    )
    assert ep_2d.k_matrix.shape == (64, 4)
    assert ep_2d.residual_matrix.shape == (32, 4)
    assert ep_2d.layer_idx == 28

    with pytest.raises(ValueError, match="Unsupported episode tag"):
        WakeEpisode("bad_tag", torch.randn(64), torch.randn(32), tag="invalid")

    with pytest.raises(ValueError, match="column mismatch"):
        WakeEpisode("bad_cols", torch.randn(64, 2), torch.randn(32, 3), tag="pronunciation")


def test_empty_queue_sleep_cycle_is_idempotent_noop() -> None:
    """Running Sleep with an empty Wake buffer leaves weights and state unchanged."""
    weights, bg_keys = _make_synthetic_weights_and_bg(layers=(28,))
    w_before = weights[28].clone()
    consolidator = WakeSleepWoodburyConsolidator()

    out1 = consolidator.run_sleep_cycle(weights, bg_keys)
    out2 = consolidator.run_sleep_cycle(weights, bg_keys)

    assert out1["noop"] is True
    assert out2["noop"] is True
    assert out1["n_new_episodes"] == 0
    assert out1["cycle_idx"] == 0
    assert out2["cycle_idx"] == 0
    assert out1["solve_ms"] == 0.0
    assert torch.equal(weights[28], w_before)
    assert consolidator.cycle_history == []

    # After one real cycle, another empty sleep cycle remains an idempotent no-op.
    consolidator.log_wake_episode(
        episode_id="ep_real",
        k_edit=torch.randn(384),
        target_residual=torch.randn(128) * 0.1,
        tag="pronunciation",
    )
    res_real = consolidator.run_sleep_cycle(weights, bg_keys)
    assert res_real["noop"] is False
    assert res_real["cycle_idx"] == 1
    assert len(consolidator.wake_buffer) == 0

    w_after_c1 = weights[28].clone()
    noop_after = consolidator.run_sleep_cycle(weights, bg_keys)
    assert noop_after["noop"] is True
    assert noop_after["cycle_idx"] == 1
    assert noop_after["cumulative_rel_fro"] == pytest.approx(res_real["cumulative_rel_fro"])
    assert torch.equal(weights[28], w_after_c1)


def test_dynamic_residual_gap_and_multilayer_composition() -> None:
    """Sequential cycles compute residual gaps dynamically against consolidated weights."""
    weights, bg_keys = _make_synthetic_weights_and_bg(layers=(24, 28), d_out=96, d_ff=256)
    consolidator = WakeSleepWoodburyConsolidator()

    gen = torch.Generator().manual_seed(9)
    k_ep = torch.zeros(256, 1)
    k_ep[128:, :] = torch.randn(128, 1, generator=gen) * 0.4
    r_target = torch.randn(96, 1, generator=gen) * 0.12

    # Cycle 1: broadcast episode across both layers (layer_idx=None).
    consolidator.log_wake_episode("shared_skill", k_ep, r_target, tag="prosody")
    s1 = consolidator.run_sleep_cycle(weights, bg_keys, beta=0.5, lam=20.0, mu=0.1, max_rel_fro=0.05)
    assert s1["cycle_idx"] == 1
    assert set(s1["layers"].keys()) == {24, 28}
    err_after_c1 = {
        idx: float(
            torch.linalg.norm(
                r_target - consolidator.cumulative_applied_delta(idx, k_ep)
            ).item()
        )
        for idx in (24, 28)
    }

    # Cycle 2: re-logging the same target on layer 28 only fills the remaining gap cleanly.
    consolidator.log_wake_episode("refine_l28", k_ep, r_target, tag="gaze", layer_idx=28)
    s2 = consolidator.run_sleep_cycle(weights, bg_keys, beta=0.5, lam=20.0, mu=0.1, max_rel_fro=0.05)
    assert s2["cycle_idx"] == 2
    assert set(s2["layers"].keys()) == {28}
    assert len(consolidator.trajectory_by_layer[28]) == 2
    assert len(consolidator.trajectory_by_layer[24]) == 1

    err_after_c2_l28 = float(
        torch.linalg.norm(r_target - consolidator.cumulative_applied_delta(28, k_ep)).item()
    )
    assert err_after_c2_l28 < err_after_c1[28]
    # Layer 24 untouched in Cycle 2.
    err_after_c2_l24 = float(
        torch.linalg.norm(r_target - consolidator.cumulative_applied_delta(24, k_ep)).item()
    )
    assert err_after_c2_l24 == pytest.approx(err_after_c1[24], rel=1e-6)


def test_multicycle_sleep_benchmark_synthetic_retention_and_json_schema() -> None:
    """3-cycle synthetic benchmark meets >=75% Cycle-1 retention, <0.05 drift, and JSON schema."""
    weights, bg_keys = _make_synthetic_weights_and_bg(layers=(28,), d_out=128, d_ff=384, n_bg=48)
    report = run_multicycle_sleep_benchmark(
        K_bg_real=bg_keys[28],
        W_down_real=weights[28],
        n_cycles=3,
        episodes_per_cycle=30,
        seed=42,
    )

    # Verify JSON-serializability and top-level schema.
    serialized = json.dumps(report)
    decoded = json.loads(serialized)

    expected_top_keys = {
        "n_cycles",
        "episodes_per_cycle",
        "total_episodes",
        "layer_idx",
        "matrix_shape",
        "n_bg",
        "using_real_weights",
        "seed",
        "hyperparams",
        "cycles",
        "final_retention_of_cycle1_pct",
        "final_cumulative_all_skill_reduction",
        "final_cumulative_bg_drift_ratio",
        "final_cumulative_rel_fro",
        "total_sleep_ms",
    }
    assert expected_top_keys.issubset(decoded.keys())
    assert decoded["n_cycles"] == 3
    assert decoded["episodes_per_cycle"] == 30
    assert decoded["total_episodes"] == 90
    assert decoded["matrix_shape"] == [128, 384]
    assert len(decoded["cycles"]) == 3
    assert decoded["total_sleep_ms"] > 0.0

    expected_cycle_keys = {
        "cycle_idx",
        "n_new_episodes",
        "n_cumulative_episodes",
        "solve_ms",
        "cycle_edit_reduction",
        "bg_drift_ratio",
        "cumulative_rel_fro",
        "cycle1_edit_reduction",
        "retention_of_cycle1_pct",
        "cumulative_all_skill_reduction",
        "cumulative_bg_drift_ratio",
    }
    for i, cyc in enumerate(decoded["cycles"], start=1):
        assert expected_cycle_keys.issubset(cyc.keys())
        assert cyc["cycle_idx"] == i
        assert cyc["n_new_episodes"] == 30
        assert cyc["n_cumulative_episodes"] == i * 30
        assert cyc["retention_of_cycle1_pct"] >= 75.0
        assert cyc["cumulative_bg_drift_ratio"] < 0.05
        assert cyc["cumulative_all_skill_reduction"] > 0.10

    assert decoded["final_retention_of_cycle1_pct"] >= 75.0
    assert decoded["final_cumulative_bg_drift_ratio"] < 0.05


def test_multicycle_sleep_benchmark_real_duetaspan_layer28_and_cli(tmp_path: Path) -> None:
    """Runs cleanly on real DuetaSpan-7B Layer-28 [4096, 11264] weights when available."""
    if not DEFAULT_ALPHA_STATES_PATH.exists():
        pytest.skip(f"Real Alpha states not found at {DEFAULT_ALPHA_STATES_PATH}")

    out_json = tmp_path / "sleep_benchmark.json"
    rc = main(["--benchmark", "--n-cycles", "3", "--episodes-per-cycle", "30", "--out-json", str(out_json)])
    assert rc == 0
    assert out_json.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["using_real_weights"] is True
    assert report["matrix_shape"] == [4096, 11264]
    assert report["total_episodes"] == 90
    assert len(report["cycles"]) == 3
    assert report["final_retention_of_cycle1_pct"] >= 75.0
    assert report["final_cumulative_bg_drift_ratio"] < 0.05
    assert report["final_cumulative_all_skill_reduction"] > 0.15


def test_validation_errors_are_atomic() -> None:
    """Validation errors leave Wake buffer and weights untouched."""
    weights, bg_keys = _make_synthetic_weights_and_bg(layers=(28,), d_out=64, d_ff=128)
    w_before = weights[28].clone()
    consolidator = WakeSleepWoodburyConsolidator()
    consolidator.log_wake_episode("ep0", torch.randn(128), torch.randn(64), tag=VALID_EPISODE_TAGS[0])

    with pytest.raises(ValueError, match="mu must be positive"):
        consolidator.run_sleep_cycle(weights, bg_keys, mu=0.0)

    assert len(consolidator.wake_buffer) == 1
    assert consolidator.cycle_idx == 0
    assert torch.equal(weights[28], w_before)
