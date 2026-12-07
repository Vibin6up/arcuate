"""Unit tests for Project Arcuate Platonic linear algebra & Woodbury imprinting."""

from __future__ import annotations

import math
import pytest
import torch

from arcuate.platonic import (
    PlatonicMap,
    WhitenedPlatonicMap,
    compose_platonic_chain,
    fit_centered_procrustes,
    fit_whitened_procrustes,
    linear_cka,
    participation_ratio,
    retrieval_metrics,
    woodbury_nullspace_imprint,
)


def _random_semi_orthogonal(d_in: int, d_out: int, seed: int) -> torch.Tensor:
    """Create a semi-orthogonal matrix Q of shape [d_in, d_out] (Q @ Q.T = I when d_in <= d_out)."""
    gen = torch.Generator().manual_seed(seed)
    if d_in <= d_out:
        mat = torch.randn(d_out, d_in, generator=gen, dtype=torch.float64)
        q, _ = torch.linalg.qr(mat)
        return q.T
    mat = torch.randn(d_in, d_out, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat)
    return q


def test_exact_recovery_rectangular_2048_to_4096() -> None:
    """Exact recovery on synthetic rotated, scaled, translated 2048 -> 4096 point clouds."""
    torch.manual_seed(0)
    n_train, n_test = 2400, 200
    d_a, d_b = 2048, 4096

    q_true = _random_semi_orthogonal(d_a, d_b, seed=11)
    true_scale = 1.75
    shift_a = torch.randn(d_a, dtype=torch.float64) * 0.5
    shift_b = torch.randn(d_b, dtype=torch.float64) * 1.2

    x_all = torch.randn(n_train + n_test, d_a, dtype=torch.float64) + shift_a
    y_all = shift_b + true_scale * (x_all - shift_a) @ q_true

    x_tr, x_te = x_all[:n_train], x_all[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]

    assert linear_cka(x_te, y_te) > 0.999999

    centered_map = fit_centered_procrustes(x_tr, y_tr)
    assert isinstance(centered_map, PlatonicMap)
    assert centered_map.rotation.shape == (d_a, d_b)
    assert math.isclose(centered_map.scale, true_scale, rel_tol=1e-6)
    eye_err = torch.linalg.norm(
        centered_map.rotation @ centered_map.rotation.T - torch.eye(d_a, dtype=torch.float64)
    )
    assert eye_err < 1e-10

    y_hat_c = centered_map.transform(x_te)
    metrics_c = retrieval_metrics(y_hat_c, y_te)
    assert metrics_c["top1"] == 1.0
    assert metrics_c["top5"] == 1.0
    assert metrics_c["mean_cosine"] > 0.999999
    assert metrics_c["rel_l2_error"] < 1e-10

    whitened_map = fit_whitened_procrustes(x_tr, y_tr, alpha=0.5, gamma=1e-2)
    assert isinstance(whitened_map, WhitenedPlatonicMap)
    assert whitened_map.operator.shape == (d_a, d_b)
    y_hat_w = whitened_map.transform(x_te)
    metrics_w = retrieval_metrics(y_hat_w, y_te)
    assert metrics_w["top1"] == 1.0
    assert metrics_w["mean_cosine"] > 0.99999
    assert metrics_w["rel_l2_error"] < 5e-3

    # With gamma=0.0 on full-rank ambient dimensions, whitened Procrustes recovers exact map
    whitened_exact = fit_whitened_procrustes(x_tr, y_tr, alpha=0.5, gamma=0.0)
    metrics_w_exact = retrieval_metrics(whitened_exact.transform(x_te), y_te)
    assert metrics_w_exact["top1"] == 1.0
    assert metrics_w_exact["mean_cosine"] > 0.999999
    assert metrics_w_exact["rel_l2_error"] < 1e-10

    # Verify dtype preservation on float32 and bfloat16 inputs to transform()
    y_hat_f32 = whitened_map.transform(x_te.to(torch.float32))
    assert y_hat_f32.dtype == torch.float32
    y_hat_bf16 = centered_map.transform(x_te.to(torch.bfloat16))
    assert y_hat_bf16.dtype == torch.bfloat16


def test_pca_256_procrustes_2048_to_4096() -> None:
    """256-PC Procrustes recovers a rank-256 aligned manifold in 2048 -> 4096 space."""
    torch.manual_seed(7)
    n_train, n_test = 600, 150
    d_a, d_b, rank = 2048, 4096, 256

    u_a = _random_semi_orthogonal(rank, d_a, seed=21)  # [256, 2048]
    q_true = _random_semi_orthogonal(d_a, d_b, seed=22)  # [2048, 4096]
    latent = torch.randn(n_train + n_test, rank, dtype=torch.float64)

    x_all = latent @ u_a + 0.3
    y_all = (x_all - 0.3) @ q_true * 1.4 - 0.8

    x_tr, x_te = x_all[:n_train], x_all[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]

    pca_map = fit_centered_procrustes(x_tr, y_tr, rank_pca=rank)
    assert pca_map.rank_pca == rank
    assert pca_map.pca_a is not None and pca_map.pca_a.shape == (d_a, rank)
    assert pca_map.pca_b is not None and pca_map.pca_b.shape == (d_b, rank)
    assert pca_map.rotation.shape == (rank, rank)
    assert pca_map.operator.shape == (d_a, d_b)

    y_hat = pca_map.transform(x_te)
    assert y_hat.shape == (n_test, d_b)
    metrics = retrieval_metrics(y_hat, y_te)
    assert metrics["top1"] == 1.0
    assert metrics["top5"] == 1.0
    assert metrics["mean_cosine"] > 0.999999
    assert metrics["rel_l2_error"] < 1e-10


def test_outlier_spike_participation_ratio_and_whitened_robustness() -> None:
    """Position-0 outlier spike collapses PR near 1.01 and degrades centered vs whitened Procrustes."""
    torch.manual_seed(42)
    n_train, n_test = 800, 200
    d_a, d_b = 128, 256

    z = torch.randn(n_train + n_test, d_a, dtype=torch.float64)
    q_true = _random_semi_orthogonal(d_a, d_b, seed=99)
    y_all = z @ q_true

    # Clean participation ratio should reflect spread across 128 dimensions
    pr_clean = participation_ratio(z)
    assert pr_clean > 80.0

    # Inject huge outlier spike on coordinate 0 so PR drops near ~1.01
    x_spiked = z.clone()
    x_spiked[:, 0] = 150.0 * torch.randn(n_train + n_test, dtype=torch.float64)

    pr_spiked = participation_ratio(x_spiked)
    assert 1.0 < pr_spiked < 1.03

    x_tr, x_te = x_spiked[:n_train], x_spiked[n_train:]
    y_tr, y_te = y_all[:n_train], y_all[n_train:]

    centered_map = fit_centered_procrustes(x_tr, y_tr)
    centered_metrics = retrieval_metrics(centered_map.transform(x_te), y_te)

    whitened_map = fit_whitened_procrustes(x_tr, y_tr, alpha=0.8, gamma=1e-3)
    whitened_metrics = retrieval_metrics(whitened_map.transform(x_te), y_te)

    # Centered Procrustes degrades severely under the position-0 spike, while whitened stays >95%
    assert centered_metrics["top1"] < 0.30
    assert whitened_metrics["top1"] > 0.95
    assert whitened_metrics["mean_cosine"] > 0.95
    assert whitened_metrics["top1"] > centered_metrics["top1"] + 0.65


def test_compose_platonic_chain_a_to_b_to_c() -> None:
    """Composed A -> B -> C map matches step-by-step transforms and direct A -> C map."""
    torch.manual_seed(123)
    n_train, n_test = 400, 120
    d_a, d_b, d_c = 64, 96, 128

    q_ab = _random_semi_orthogonal(d_a, d_b, seed=1)
    q_bc = _random_semi_orthogonal(d_b, d_c, seed=2)

    x_a = torch.randn(n_train + n_test, d_a, dtype=torch.float64) + 0.25
    x_b = 1.2 * (x_a - 0.25) @ q_ab - 0.4
    x_c = 0.85 * (x_b + 0.4) @ q_bc + 0.9

    # Use slightly different splits for A->B and B->C so mu_b_ab != mu_b_bc is also exercised
    map_ab = fit_centered_procrustes(x_a[:300], x_b[:300])
    map_bc = fit_whitened_procrustes(x_b[100:n_train], x_c[100:n_train], alpha=0.5, gamma=1e-3)
    direct_ac = fit_whitened_procrustes(x_a[:n_train], x_c[:n_train], alpha=0.5, gamma=1e-3)

    composed_ac = compose_platonic_chain(map_ab, map_bc)
    assert isinstance(composed_ac, WhitenedPlatonicMap)
    assert composed_ac.operator.shape == (d_a, d_c)

    x_te = x_a[n_train:]
    y_te = x_c[n_train:]

    y_seq = map_bc.transform(map_ab.transform(x_te))
    y_comp = composed_ac.transform(x_te)
    y_direct = direct_ac.transform(x_te)

    # Exact algebraic equivalence with sequential application
    assert torch.allclose(y_comp, y_seq, atol=1e-11, rtol=1e-11)
    # High retention compared to direct A -> C fit
    assert torch.allclose(y_comp, y_direct, atol=1e-3, rtol=1e-3)
    metrics = retrieval_metrics(y_comp, y_te)
    assert metrics["top1"] == 1.0
    assert metrics["mean_cosine"] > 0.999999
    assert retrieval_metrics(y_comp, y_direct)["mean_cosine"] > 0.999999


def test_woodbury_nullspace_imprint_constraints_and_exactness() -> None:
    """Woodbury imprint achieves tiny edit residual while suppressing background drift."""
    torch.manual_seed(2026)
    d_ff, d_out, m, n_bg = 64, 48, 8, 256

    # Background lives in a rank-32 manifold inside d_ff=64; edit keys sit mainly in the
    # orthogonal complement with small overlap so null-space constraint preserves edit accuracy.
    r_bg = 32
    basis_full = _random_semi_orthogonal(d_ff, d_ff, seed=77)
    u_bg = basis_full[:, :r_bg]
    u_null = basis_full[:, r_bg:]
    k_bg = u_bg @ torch.randn(r_bg, n_bg, dtype=torch.float64)
    k_edit = u_null[:, :m] * 2.0 + 0.1 * u_bg[:, :m]
    r_gap = torch.randn(d_out, m, dtype=torch.float64)

    mu = 1e-4
    lam = 50.0

    dw_constrained = woodbury_nullspace_imprint(k_edit, r_gap, K_bg=k_bg, lam=lam, mu=mu)
    dw_unconstrained = woodbury_nullspace_imprint(k_edit, r_gap, K_bg=k_bg, lam=0.0, mu=mu)
    dw_no_bg = woodbury_nullspace_imprint(k_edit, r_gap, K_bg=None, lam=lam, mu=mu)

    assert dw_constrained.shape == (d_out, d_ff)
    assert torch.allclose(dw_unconstrained, dw_no_bg, atol=1e-12, rtol=1e-12)

    # Verify exact agreement with naive primal [d_ff, d_ff] inverse
    primal_sys = (
        mu * torch.eye(d_ff, dtype=torch.float64)
        + k_edit @ k_edit.T
        + (lam / n_bg) * (k_bg @ k_bg.T)
    )
    dw_primal = torch.linalg.solve(primal_sys.T, (r_gap @ k_edit.T).T).T
    assert torch.allclose(dw_constrained, dw_primal, atol=1e-10, rtol=1e-10)

    # Near-zero edit residual
    edit_rel_err = torch.linalg.norm(dw_constrained @ k_edit - r_gap) / torch.linalg.norm(r_gap)
    assert edit_rel_err < 1e-2

    # Background drift is dramatically smaller than unconstrained update
    bg_drift_constrained = torch.linalg.norm(dw_constrained @ k_bg)
    bg_drift_unconstrained = torch.linalg.norm(dw_unconstrained @ k_bg)
    assert bg_drift_constrained < 0.25 * bg_drift_unconstrained

    # Dtype preservation for float32 and bfloat16
    dw_f32 = woodbury_nullspace_imprint(k_edit.to(torch.float32), r_gap.to(torch.float32), K_bg=k_bg.to(torch.float32))
    assert dw_f32.dtype == torch.float32
    dw_bf16 = woodbury_nullspace_imprint(k_edit.to(torch.bfloat16), r_gap.to(torch.bfloat16))
    assert dw_bf16.dtype == torch.bfloat16


def test_validation_errors() -> None:
    """Invalid shapes or hyperparameters raise ValueError cleanly."""
    x = torch.randn(10, 8)
    y_bad_rows = torch.randn(9, 8)
    with pytest.raises(ValueError):
        fit_centered_procrustes(x, y_bad_rows)
    with pytest.raises(ValueError):
        fit_whitened_procrustes(x, x, rank=0)
    with pytest.raises(ValueError):
        woodbury_nullspace_imprint(torch.randn(8, 3), torch.randn(4, 3), mu=0.0)
    with pytest.raises(ValueError):
        linear_cka(x, y_bad_rows)
