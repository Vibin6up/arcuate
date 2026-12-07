"""CPU unit tests for `arcuate.platonic.woodbury_speech_imprint`."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from arcuate.platonic.procrustes import woodbury_nullspace_imprint
from arcuate.platonic.woodbury_speech_imprint import (
    DEFAULT_IMPRINT_LAYERS,
    FactoredWoodburyLayer,
    fit_factored_woodbury_layer,
    fit_multilayer_duetaspan_imprint,
    fuse_woodbury_into_duetaspan,
    load_woodbury_imprint,
    main,
    save_woodbury_imprint,
)


def _make_synthetic_layer_problem(
    *,
    d_out: int = 128,
    d_ff: int = 384,
    m: int = 24,
    n_bg: int = 40,
    seed: int = 7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build synthetic [W_down, K_edit, R_target_gap, K_bg] with separable subspaces."""
    gen = torch.Generator().manual_seed(seed)
    w_down = torch.randn(d_out, d_ff, generator=gen, dtype=torch.float32) / math.sqrt(d_ff)

    bg_split = d_ff // 2
    k_edit = torch.zeros(d_ff, m, dtype=torch.float32)
    k_edit[:bg_split, :] = torch.randn(bg_split, m, generator=gen) * 0.02
    k_edit[bg_split:, :] = torch.randn(d_ff - bg_split, m, generator=gen) * 0.40

    k_bg = torch.zeros(d_ff, n_bg, dtype=torch.float32)
    k_bg[:bg_split, :] = torch.randn(bg_split, n_bg, generator=gen) * 0.35
    k_bg[bg_split:, :] = torch.randn(d_ff - bg_split, n_bg, generator=gen) * 0.01

    r_gap = torch.randn(d_out, m, generator=gen, dtype=torch.float32) * 0.25
    return w_down, k_edit, r_gap, k_bg


def _build_mock_duetaspan_lm(
    layer_indices: tuple[int, ...],
    d_out: int,
    d_ff: int,
    dtype: torch.dtype,
    *,
    use_mlp_style: bool = False,
    seed: int = 11,
) -> SimpleNamespace:
    """Create a lightweight MockLM matching `transformer.layers[idx].gating.linear_out.weight`."""
    torch.manual_seed(seed)
    max_idx = max(layer_indices)
    layers: list[SimpleNamespace] = []
    for idx in range(max_idx + 1):
        weight = nn.Parameter(
            (torch.randn(d_out, d_ff, dtype=torch.float32) / math.sqrt(d_ff)).to(dtype=dtype),
            requires_grad=False,
        )
        if use_mlp_style:
            layers.append(SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace(weight=weight))))
        else:
            layers.append(SimpleNamespace(gating=SimpleNamespace(linear_out=SimpleNamespace(weight=weight))))
    return SimpleNamespace(transformer=SimpleNamespace(layers=layers))


def test_fit_factored_matches_dense_woodbury_and_caps_fro_ratio() -> None:
    """Factored solve matches dense `woodbury_nullspace_imprint` and enforces `max_rel_fro`."""
    w_down, k_edit, r_gap, k_bg = _make_synthetic_layer_problem()
    beta = 0.20
    lam = 20.0
    mu = 0.1

    dense_dw = beta * woodbury_nullspace_imprint(
        k_edit,
        r_gap,
        K_bg=k_bg,
        lam=lam,
        mu=mu,
        dtype=torch.float64,
    )
    uncapped = fit_factored_woodbury_layer(
        W_down=w_down,
        K_edit=k_edit,
        R_target_gap=r_gap,
        K_bg=k_bg,
        layer_idx=28,
        beta=beta,
        lam=lam,
        mu=mu,
        max_rel_fro=10.0,
    )

    assert isinstance(uncapped, FactoredWoodburyLayer)
    assert uncapped.layer_idx == 28
    assert uncapped.left.dtype == torch.bfloat16
    assert uncapped.right.dtype == torch.bfloat16
    assert uncapped.left.device.type == "cpu"
    assert uncapped.right.device.type == "cpu"
    assert uncapped.left.shape == (w_down.shape[0], k_edit.shape[1])
    assert uncapped.right.shape == (w_down.shape[1], k_edit.shape[1])
    assert uncapped.solve_ms > 0.0

    factored_dense = uncapped.dense_delta(dtype=torch.float64)
    assert torch.allclose(factored_dense, dense_dw, atol=1e-3, rtol=2e-2)

    expected_fro_ratio = float(
        torch.linalg.norm(dense_dw, ord="fro") / torch.linalg.norm(w_down.double(), ord="fro")
    )
    assert uncapped.fro_ratio == pytest.approx(expected_fro_ratio, rel=1e-5)

    # Enforce strict cap strictly below uncapped fro_ratio.
    cap = 0.035
    assert uncapped.fro_ratio > cap
    capped = fit_factored_woodbury_layer(
        W_down=w_down,
        K_edit=k_edit,
        R_target_gap=r_gap,
        K_bg=k_bg,
        layer_idx=28,
        beta=beta,
        lam=lam,
        mu=mu,
        max_rel_fro=cap,
    )
    assert capped.fro_ratio == pytest.approx(cap, abs=1e-7)
    capped_fro = float(
        torch.linalg.norm(capped.dense_delta(dtype=torch.float64), ord="fro")
        / torch.linalg.norm(w_down.double(), ord="fro")
    )
    assert capped_fro <= cap * 1.02


def test_woodbury_nullspace_lam20_cuts_bg_drift_vs_lam0() -> None:
    """Null-space constraint (`lam=20.0`) drastically cuts `bg_drift_ratio` vs `lam=0.0`."""
    w_down, k_edit, r_gap, k_bg = _make_synthetic_layer_problem()

    res_lam0 = fit_factored_woodbury_layer(
        W_down=w_down,
        K_edit=k_edit,
        R_target_gap=r_gap,
        K_bg=k_bg,
        layer_idx=24,
        beta=0.20,
        lam=0.0,
        mu=0.1,
        max_rel_fro=1.0,
    )
    res_lam20 = fit_factored_woodbury_layer(
        W_down=w_down,
        K_edit=k_edit,
        R_target_gap=r_gap,
        K_bg=k_bg,
        layer_idx=24,
        beta=0.20,
        lam=20.0,
        mu=0.1,
        max_rel_fro=1.0,
    )

    assert res_lam20.edit_reduction > 0.10
    assert res_lam20.bg_drift_ratio < 0.1 * res_lam0.bg_drift_ratio


def test_save_and_load_woodbury_imprint_roundtrip(tmp_path: Path) -> None:
    """`save_woodbury_imprint` and `load_woodbury_imprint` roundtrip tensors & metadata."""
    w_down, k_edit, r_gap, k_bg = _make_synthetic_layer_problem()
    layers_map = {
        idx: fit_factored_woodbury_layer(
            W_down=w_down,
            K_edit=k_edit,
            R_target_gap=r_gap,
            K_bg=k_bg,
            layer_idx=idx,
        )
        for idx in (12, 20, 28)
    }
    metadata = {"model": "duetaspan-7b", "layers": [12, 20, 28], "beta": 0.20}

    artifact_path = tmp_path / "imprint.pt"
    save_woodbury_imprint(artifact_path, layers_map, metadata=metadata)
    loaded_layers, loaded_meta = load_woodbury_imprint(artifact_path)

    assert set(loaded_layers.keys()) == {12, 20, 28}
    assert loaded_meta == metadata
    for idx, orig in layers_map.items():
        got = loaded_layers[idx]
        assert got.layer_idx == orig.layer_idx
        assert got.left.dtype == torch.bfloat16
        assert got.right.dtype == torch.bfloat16
        assert torch.equal(got.left, orig.left)
        assert torch.equal(got.right, orig.right)
        assert got.edit_reduction == pytest.approx(orig.edit_reduction)
        assert got.bg_drift_ratio == pytest.approx(orig.bg_drift_ratio)
        assert got.fro_ratio == pytest.approx(orig.fro_ratio)
        assert got.solve_ms == pytest.approx(orig.solve_ms)


@pytest.mark.parametrize(
    ("dtype", "preserve_original", "atol"),
    [
        (torch.float32, False, 1e-6),
        (torch.bfloat16, True, 0.0),
        (torch.bfloat16, False, 1e-3),
    ],
)
def test_fuse_and_idempotent_unfuse_restores_weights(
    dtype: torch.dtype,
    preserve_original: bool,
    atol: float,
) -> None:
    """`fuse_woodbury_into_duetaspan` modifies weights and idempotent `unfuse()` restores them."""
    target_layers = (12, 20, 28)
    d_out, d_ff = 64, 192
    w_down, k_edit, r_gap, k_bg = _make_synthetic_layer_problem(d_out=d_out, d_ff=d_ff, m=16, n_bg=24)

    layers_map = {
        idx: fit_factored_woodbury_layer(
            W_down=w_down,
            K_edit=k_edit,
            R_target_gap=r_gap,
            K_bg=k_bg,
            layer_idx=idx,
            beta=0.20,
            max_rel_fro=0.035,
        )
        for idx in target_layers
    }

    lm = _build_mock_duetaspan_lm(target_layers, d_out, d_ff, dtype=dtype)
    orig_weights = {
        idx: lm.transformer.layers[idx].gating.linear_out.weight.detach().clone()
        for idx in target_layers
    }

    unfuse = fuse_woodbury_into_duetaspan(
        lm,
        layers_map,
        scale=1.5,
        preserve_original=preserve_original,
    )

    for idx in target_layers:
        fused_w = lm.transformer.layers[idx].gating.linear_out.weight
        assert fused_w.dtype == dtype
        assert not torch.equal(fused_w, orig_weights[idx])

    unfuse()
    for idx in target_layers:
        restored_w = lm.transformer.layers[idx].gating.linear_out.weight
        assert restored_w.dtype == dtype
        if preserve_original:
            assert torch.equal(restored_w, orig_weights[idx])
        else:
            assert torch.allclose(restored_w, orig_weights[idx], atol=atol, rtol=1e-5)

    # Second call must be an idempotent no-op.
    snapshot_after_first = {
        idx: lm.transformer.layers[idx].gating.linear_out.weight.detach().clone()
        for idx in target_layers
    }
    unfuse()
    for idx in target_layers:
        assert torch.equal(
            lm.transformer.layers[idx].gating.linear_out.weight,
            snapshot_after_first[idx],
        )


def test_fuse_supports_mlp_down_proj_and_validates_shapes() -> None:
    """Verify `.mlp.down_proj.weight` compatibility and atomic shape validation."""
    d_out, d_ff = 32, 96
    w_down, k_edit, r_gap, k_bg = _make_synthetic_layer_problem(d_out=d_out, d_ff=d_ff, m=8, n_bg=16)
    entry = fit_factored_woodbury_layer(w_down, k_edit, r_gap, k_bg, layer_idx=2)

    lm_mlp = _build_mock_duetaspan_lm((2,), d_out, d_ff, dtype=torch.float32, use_mlp_style=True)
    orig = lm_mlp.transformer.layers[2].mlp.down_proj.weight.detach().clone()
    unfuse = fuse_woodbury_into_duetaspan(lm_mlp, {2: entry})
    assert not torch.equal(lm_mlp.transformer.layers[2].mlp.down_proj.weight, orig)
    unfuse()
    assert torch.allclose(lm_mlp.transformer.layers[2].mlp.down_proj.weight, orig, atol=1e-6)

    # Shape mismatch must raise without modifying any layers.
    lm_bad = _build_mock_duetaspan_lm((2,), d_out + 4, d_ff, dtype=torch.float32)
    with pytest.raises(ValueError, match="weight shape"):
        fuse_woodbury_into_duetaspan(lm_bad, {2: entry})


def test_fit_multilayer_and_cli_mock_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`fit_multilayer_duetaspan_imprint` and CLI `--mock` produce valid 5-layer artifact."""
    # Direct API call on compact dimensions with train/edit split.
    gen = torch.Generator().manual_seed(99)
    n_train, n_edit, n_bg = 32, 12, 20
    d_tts, d_out, d_ff = 64, 96, 256
    target_layers = (12, 16, 20, 24, 28)

    tts_states = torch.randn(n_train + n_edit, d_tts, generator=gen)
    alpha_resid = {
        idx: torch.randn(n_train + n_edit, d_out, generator=gen) for idx in target_layers
    }
    edit_keys = {idx: torch.randn(n_edit, d_ff, generator=gen) for idx in target_layers}
    bg_keys = {idx: torch.randn(n_bg, d_ff, generator=gen) for idx in target_layers}
    w_downs = {
        idx: torch.randn(d_out, d_ff, generator=gen) / math.sqrt(d_ff) for idx in target_layers
    }

    api_out = tmp_path / "api_imprint.pt"
    layers_map, meta = fit_multilayer_duetaspan_imprint(
        alpha_residuals=alpha_resid,
        alpha_edit_keys=edit_keys,
        alpha_bg_keys=bg_keys,
        w_down_layers=w_downs,
        tts_anchor_states=tts_states,
        train_indices=list(range(n_train)),
        edit_indices=list(range(n_train, n_train + n_edit)),
        target_layers=target_layers,
        out_path=api_out,
    )
    assert tuple(sorted(layers_map.keys())) == target_layers
    assert api_out.exists()
    assert set(meta["layer_summaries"].keys()) == set(target_layers)

    # CLI `--mock` end-to-end at full DuetaSpan dimensions (4096 x 11264).
    cli_out = tmp_path / "cli_mock_imprint.pt"
    rc = main(["--mock", "--out-path", str(cli_out)])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["mock"] is True
    assert captured["target_layers"] == list(DEFAULT_IMPRINT_LAYERS)

    loaded_layers, loaded_meta = load_woodbury_imprint(cli_out)
    assert tuple(sorted(loaded_layers.keys())) == DEFAULT_IMPRINT_LAYERS
    assert loaded_meta["mock"] is True
    for idx in DEFAULT_IMPRINT_LAYERS:
        entry = loaded_layers[idx]
        assert entry.left.shape == (4096, 30)
        assert entry.right.shape == (11264, 30)
        assert entry.left.dtype == torch.bfloat16
        assert entry.right.dtype == torch.bfloat16
        assert entry.fro_ratio <= 0.035 + 1e-7
        assert entry.bg_drift_ratio < 0.05
