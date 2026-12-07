"""Factored Woodbury null-space speech imprinting for DuetaSpan-7B.

Stores low-rank ``left`` (``[d_out, r]``) and ``right`` (``[d_ff, r]``) factors in
``bfloat16`` instead of materializing dense ``[d_out, d_ff]`` weight deltas,
computes exact Frobenius norms via ``m x m`` Gram traces, and provides safe
idempotent weight fusion/unfusion hooks for DuetaSpan FFN down-projections.

CLI (CPU mock):
    python -m arcuate.platonic.woodbury_speech_imprint --mock
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import torch

from arcuate.platonic.procrustes import fit_whitened_procrustes

logger = logging.getLogger(__name__)

DEFAULT_IMPRINT_LAYERS: tuple[int, ...] = (12, 16, 20, 24, 28)
DEFAULT_MOCK_OUT_PATH = Path("results/sprint5_woodbury/duetaspan_woodbury_imprint_mock.pt")
_FORMAT_TAG = "arcuate_factored_woodbury_v1"


@dataclass
class FactoredWoodburyLayer:
    """Factored rank-``r`` Woodbury null-space update for a single FFN down-projection.

    Represents ``dW = left @ right.T`` of shape ``[d_out, d_ff]`` without
    persisting the dense matrix.
    """

    layer_idx: int
    left: torch.Tensor
    right: torch.Tensor
    edit_reduction: float
    bg_drift_ratio: float
    fro_ratio: float
    solve_ms: float

    @property
    def rank(self) -> int:
        """Factorization rank ``r``."""
        return int(self.left.shape[1])

    def dense_delta(
        self,
        *,
        scale: float = 1.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Materialize ``(scale * (left @ right.T))`` in ``dtype`` on ``device``."""
        return _compute_delta(
            self.left,
            self.right,
            scale=scale,
            device=self.left.device if device is None else device,
            dtype=dtype,
        )


def _compute_delta(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    scale: float,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``(scale * (left_f32 @ right_f32.T)).to(dtype)`` on ``device``."""
    left_f32 = left.to(device=device, dtype=torch.float32)
    right_f32 = right.to(device=device, dtype=torch.float32)
    delta = left_f32 @ right_f32.T
    if scale != 1.0:
        delta = delta * float(scale)
    return delta.to(dtype=dtype)


def fit_factored_woodbury_layer(
    W_down: torch.Tensor,
    K_edit: torch.Tensor,
    R_target_gap: torch.Tensor,
    K_bg: torch.Tensor | None,
    layer_idx: int,
    beta: float = 0.20,
    lam: float = 20.0,
    mu: float = 0.1,
    max_rel_fro: float | None = 0.035,
) -> FactoredWoodburyLayer:
    """Solve factored Woodbury null-space update for one FFN down-projection.

    All linear solves run in ``torch.float64`` without materializing dense
    ``[d_out, d_ff]`` update matrices; Frobenius norm capping uses the ``m x m``
    trace identity ``||L R^T||_F^2 = tr((L^T L)(R^T R))``.

    Args:
        W_down: Current FFN down-projection weight of shape ``[d_out, d_ff]``.
        K_edit: Edit SwiGLU keys of shape ``[d_ff, m]``.
        R_target_gap: Target residual gap ``[d_out, m]``.
        K_bg: Optional background SwiGLU keys of shape ``[d_ff, N_bg]``.
        layer_idx: Transformer layer index.
        beta: Step size scaling factor on ``R_target_gap``.
        lam: Null-space background preservation weight.
        mu: Ridge damping parameter (strictly positive).
        max_rel_fro: Optional relative Frobenius norm cap ``||dW||_F / ||W_down||_F``.

    Returns:
        :class:`FactoredWoodburyLayer` with CPU ``bfloat16`` factors and metrics.
    """
    if W_down.ndim != 2 or K_edit.ndim != 2 or R_target_gap.ndim != 2:
        raise ValueError("W_down, K_edit, and R_target_gap must all be 2D tensors")
    d_out, d_ff = W_down.shape
    if K_edit.shape[0] != d_ff:
        raise ValueError(
            f"K_edit row dim {K_edit.shape[0]} does not match W_down d_ff={d_ff}"
        )
    if R_target_gap.shape[0] != d_out:
        raise ValueError(
            f"R_target_gap row dim {R_target_gap.shape[0]} does not match W_down d_out={d_out}"
        )
    if K_edit.shape[1] != R_target_gap.shape[1]:
        raise ValueError(
            f"Edit sample count mismatch: K_edit={tuple(K_edit.shape)}, "
            f"R_target_gap={tuple(R_target_gap.shape)}"
        )
    if K_edit.shape[1] == 0:
        raise ValueError("Cannot fit Woodbury layer with m=0 edit samples")
    if mu <= 0.0:
        raise ValueError(f"mu must be positive, got {mu}")
    if lam < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}")
    if beta < 0.0:
        raise ValueError(f"beta must be non-negative, got {beta}")
    if max_rel_fro is not None and max_rel_fro <= 0.0:
        raise ValueError(f"max_rel_fro must be positive when provided, got {max_rel_fro}")

    has_bg = K_bg is not None and K_bg.shape[1] > 0
    if K_bg is not None:
        if K_bg.ndim != 2 or K_bg.shape[0] != d_ff:
            raise ValueError(
                f"K_bg shape mismatch: expected [{d_ff}, N_bg], got {tuple(K_bg.shape)}"
            )

    t0 = time.perf_counter()

    k_edit64 = K_edit.to(dtype=torch.float64)
    r_gap64 = R_target_gap.to(device=k_edit64.device, dtype=torch.float64)
    w_down64 = W_down.to(device=k_edit64.device, dtype=torch.float64)
    k_bg64 = (
        K_bg.to(device=k_edit64.device, dtype=torch.float64) if has_bg and K_bg is not None else None
    )

    if k_bg64 is not None and lam > 0.0:
        b_bg = k_bg64 / math.sqrt(float(k_bg64.shape[1]))
        a_mat = torch.cat([k_edit64, math.sqrt(float(lam)) * b_bg], dim=1)
    else:
        a_mat = k_edit64

    n_cols = a_mat.shape[1]
    eye = torch.eye(n_cols, device=a_mat.device, dtype=torch.float64)
    sys_mat = float(mu) * eye + a_mat.T @ a_mat
    rhs = a_mat.T @ k_edit64

    try:
        m_inv_rhs = torch.linalg.solve(sys_mat, rhs)
    except torch.linalg.LinAlgError:
        jitter = 1e-10 * sys_mat.diagonal().mean().abs().clamp_min(1.0)
        m_inv_rhs = torch.linalg.solve(sys_mat + jitter * eye, rhs)

    right_f64 = k_edit64 - a_mat @ m_inv_rhs  # [d_ff, m]
    left_f64 = (float(beta) / float(mu)) * r_gap64  # [d_out, m]

    # Exact Frobenius norm via m x m trace: ||L R^T||_F^2 = tr((L^T L)(R^T R)).
    lt_l = left_f64.T @ left_f64
    rt_r = right_f64.T @ right_f64
    delta_fro_sq = float((lt_l * rt_r).sum().item())
    delta_fro = math.sqrt(max(0.0, delta_fro_sq))
    w_fro = float(torch.linalg.norm(w_down64, ord="fro").item())
    fro_ratio = delta_fro / (w_fro + 1e-12)

    if max_rel_fro is not None and fro_ratio > float(max_rel_fro):
        scale_cap = float(max_rel_fro) / fro_ratio
        left_f64 = left_f64 * scale_cap
        fro_ratio = float(max_rel_fro)

    before_res = float(torch.linalg.norm(r_gap64, ord="fro").item())
    applied_edit = left_f64 @ (right_f64.T @ k_edit64)
    after_res = float(torch.linalg.norm(applied_edit - r_gap64, ord="fro").item())
    edit_reduction = 1.0 - (after_res / (before_res + 1e-12))

    if k_bg64 is not None:
        bg_delta = left_f64 @ (right_f64.T @ k_bg64)
        bg_base = w_down64 @ k_bg64
        bg_drift_ratio = float(torch.linalg.norm(bg_delta, ord="fro").item()) / (
            float(torch.linalg.norm(bg_base, ord="fro").item()) + 1e-12
        )
    else:
        bg_drift_ratio = 0.0

    solve_ms = (time.perf_counter() - t0) * 1000.0

    return FactoredWoodburyLayer(
        layer_idx=int(layer_idx),
        left=left_f64.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        right=right_f64.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
        edit_reduction=float(edit_reduction),
        bg_drift_ratio=float(bg_drift_ratio),
        fro_ratio=float(fro_ratio),
        solve_ms=float(solve_ms),
    )


def save_woodbury_imprint(
    path: str | Path,
    layers_map: dict[int, FactoredWoodburyLayer],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize factored multi-layer Woodbury imprint to disk as a ``.pt`` artifact."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    serialized_layers: dict[int, dict[str, Any]] = {}
    for idx, entry in sorted(layers_map.items()):
        serialized_layers[int(idx)] = {
            "layer_idx": int(entry.layer_idx),
            "left": entry.left.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "right": entry.right.detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            "edit_reduction": float(entry.edit_reduction),
            "bg_drift_ratio": float(entry.bg_drift_ratio),
            "fro_ratio": float(entry.fro_ratio),
            "solve_ms": float(entry.solve_ms),
        }

    payload = {
        "format": _FORMAT_TAG,
        "layers": serialized_layers,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    torch.save(payload, out_path)
    return out_path


def load_woodbury_imprint(
    path: str | Path,
) -> tuple[dict[int, FactoredWoodburyLayer], dict[str, Any]]:
    """Load a factored multi-layer Woodbury imprint from ``path`` onto CPU."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "layers" not in payload:
        raise ValueError(f"Invalid Woodbury imprint file at {path}")

    layers_map: dict[int, FactoredWoodburyLayer] = {}
    for idx, raw in payload["layers"].items():
        layer_idx = int(raw.get("layer_idx", idx))
        layers_map[int(idx)] = FactoredWoodburyLayer(
            layer_idx=layer_idx,
            left=raw["left"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            right=raw["right"].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
            edit_reduction=float(raw["edit_reduction"]),
            bg_drift_ratio=float(raw["bg_drift_ratio"]),
            fro_ratio=float(raw["fro_ratio"]),
            solve_ms=float(raw["solve_ms"]),
        )
    metadata = dict(payload.get("metadata", {}))
    return layers_map, metadata


def _resolve_down_proj_weight(lm: Any, layer_idx: int) -> torch.Tensor:
    """Resolve FFN down-projection weight tensor on DuetaSpan or Llama-style LMs."""
    if hasattr(lm, "transformer") and hasattr(lm.transformer, "layers"):
        layers = lm.transformer.layers
    elif hasattr(lm, "model") and hasattr(lm.model, "layers"):
        layers = lm.model.layers
    elif hasattr(lm, "layers"):
        layers = lm.layers
    else:
        raise AttributeError("Cannot locate transformer layers on language model")

    layer = layers[layer_idx]
    if hasattr(layer, "gating") and hasattr(layer.gating, "linear_out"):
        return layer.gating.linear_out.weight
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj.weight
    raise AttributeError(
        f"Layer {layer_idx} has neither gating.linear_out.weight nor mlp.down_proj.weight"
    )


def fuse_woodbury_into_duetaspan(
    lm: Any,
    layers_map: dict[int, FactoredWoodburyLayer],
    scale: float = 1.0,
    preserve_original: bool = False,
) -> Callable[[], None]:
    """Fuse factored Woodbury updates into DuetaSpan FFN weights in-place.

    Args:
        lm: Language model exposing ``transformer.layers[idx].gating.linear_out.weight``
            (or ``mlp.down_proj.weight``).
        layers_map: Mapping from layer index to :class:`FactoredWoodburyLayer`.
        scale: Multiplier applied to each factor product before adding.
        preserve_original: When ``True``, snapshots original weights on CPU so
            ``unfuse()`` performs bit-exact restoration even in ``bfloat16``.
            When ``False`` (default), stores only the low-rank factors on CPU
            and subtracts the exact added delta during ``unfuse()``.

    Returns:
        Idempotent zero-argument ``unfuse()`` callable reversing the fusion.
    """
    resolved: list[tuple[int, torch.Tensor, FactoredWoodburyLayer]] = []
    for idx, entry in sorted(layers_map.items()):
        w = _resolve_down_proj_weight(lm, int(idx))
        expected_shape = (int(entry.left.shape[0]), int(entry.right.shape[0]))
        if tuple(w.shape) != expected_shape:
            raise ValueError(
                f"Layer {idx} weight shape {tuple(w.shape)} != expected {expected_shape}"
            )
        resolved.append((int(idx), w, entry))

    saved_originals: dict[int, torch.Tensor] = {}
    saved_factors: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    target_weights: list[tuple[int, torch.Tensor]] = []
    scale_f = float(scale)

    with torch.no_grad():
        for idx, w, entry in resolved:
            left_c = entry.left.detach().to(device="cpu", dtype=torch.bfloat16).clone()
            right_c = entry.right.detach().to(device="cpu", dtype=torch.bfloat16).clone()
            if preserve_original:
                saved_originals[idx] = w.data.detach().cpu().clone()
            else:
                saved_factors[idx] = (left_c, right_c)
            delta = _compute_delta(
                left_c,
                right_c,
                scale=scale_f,
                device=w.device,
                dtype=w.dtype,
            )
            w.data.add_(delta)
            target_weights.append((idx, w))

    unfused = False

    def unfuse() -> None:
        nonlocal unfused
        if unfused:
            return
        unfused = True
        with torch.no_grad():
            for idx, w in target_weights:
                if preserve_original:
                    orig = saved_originals.pop(idx)
                    w.data.copy_(orig.to(device=w.device, dtype=w.dtype))
                else:
                    left_c, right_c = saved_factors.pop(idx)
                    delta = _compute_delta(
                        left_c,
                        right_c,
                        scale=scale_f,
                        device=w.device,
                        dtype=w.dtype,
                    )
                    w.data.sub_(delta)

    return unfuse


def _select_layer_tensor(
    source: dict[int, torch.Tensor] | torch.Tensor,
    layer_idx: int,
    name: str,
) -> torch.Tensor:
    """Index a per-layer dict or ``[N, L, D]`` tensor cleanly."""
    if isinstance(source, dict):
        if layer_idx not in source:
            raise KeyError(f"Missing layer {layer_idx} in {name}")
        return source[layer_idx]
    if source.ndim == 3:
        return source[:, layer_idx, :]
    if source.ndim == 2:
        return source
    raise ValueError(f"Expected 2D/3D tensor or dict for {name}, got shape={tuple(source.shape)}")


def fit_multilayer_duetaspan_imprint(
    alpha_residuals: dict[int, torch.Tensor] | torch.Tensor,
    alpha_edit_keys: dict[int, torch.Tensor],
    alpha_bg_keys: dict[int, torch.Tensor] | None,
    w_down_layers: dict[int, torch.Tensor],
    tts_anchor_states: dict[int, torch.Tensor] | torch.Tensor,
    *,
    tts_edit_states: dict[int, torch.Tensor] | torch.Tensor | None = None,
    train_indices: Sequence[int] | None = None,
    edit_indices: Sequence[int] | None = None,
    target_layers: Sequence[int] = DEFAULT_IMPRINT_LAYERS,
    out_path: str | Path | None = None,
    beta: float = 0.20,
    lam: float = 20.0,
    mu: float = 0.1,
    max_rel_fro: float | None = 0.035,
    procrustes_alpha: float = 0.5,
    procrustes_gamma: float = 1e-2,
    procrustes_rank: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> tuple[dict[int, FactoredWoodburyLayer], dict[str, Any]]:
    """Fit Procrustes ``TTS -> Alpha`` + factored Woodbury imprint across target layers.

    At each ``layer_idx`` in ``target_layers`` (default ``(12, 16, 20, 24, 28)``):
    1. Fits whitened Procrustes from donor ``tts_anchor_states`` to Alpha residuals.
    2. Computes target residual gap ``R_target_gap = (H_hat_alpha - H_alpha_curr).T``.
    3. Solves :func:`fit_factored_woodbury_layer` using SwiGLU edit/background keys.
    4. Optionally saves the resulting multi-layer imprint ``.pt`` file.
    """
    layers_map: dict[int, FactoredWoodburyLayer] = {}
    layer_summaries: dict[int, dict[str, float | int]] = {}

    train_idx_list = None if train_indices is None else list(train_indices)
    edit_idx_list = None if edit_indices is None else list(edit_indices)

    for raw_idx in target_layers:
        layer_idx = int(raw_idx)
        h_alpha_all = _select_layer_tensor(alpha_residuals, layer_idx, "alpha_residuals").float()
        tts_anchor_all = _select_layer_tensor(
            tts_anchor_states, layer_idx, "tts_anchor_states"
        ).float()

        h_alpha_train = (
            h_alpha_all[train_idx_list] if train_idx_list is not None else h_alpha_all
        )
        tts_train = (
            tts_anchor_all[train_idx_list]
            if (train_idx_list is not None and tts_anchor_all.shape[0] == h_alpha_all.shape[0])
            else tts_anchor_all
        )

        if tts_edit_states is not None:
            tts_edit = _select_layer_tensor(tts_edit_states, layer_idx, "tts_edit_states").float()
        elif edit_idx_list is not None and tts_anchor_all.shape[0] == h_alpha_all.shape[0]:
            tts_edit = tts_anchor_all[edit_idx_list]
        else:
            tts_edit = tts_train

        h_alpha_curr = (
            h_alpha_all[edit_idx_list] if edit_idx_list is not None else h_alpha_all
        )

        if layer_idx not in alpha_edit_keys:
            raise KeyError(f"Missing layer {layer_idx} in alpha_edit_keys")
        if layer_idx not in w_down_layers:
            raise KeyError(f"Missing layer {layer_idx} in w_down_layers")

        k_edit = alpha_edit_keys[layer_idx].float()
        if k_edit.shape[0] != h_alpha_curr.shape[0] or tts_edit.shape[0] != k_edit.shape[0]:
            raise ValueError(
                f"Layer {layer_idx} edit count mismatch: k_edit={k_edit.shape[0]}, "
                f"h_alpha_curr={h_alpha_curr.shape[0]}, tts_edit={tts_edit.shape[0]}"
            )

        mapper = fit_whitened_procrustes(
            tts_train,
            h_alpha_train,
            alpha=procrustes_alpha,
            gamma=procrustes_gamma,
            rank=procrustes_rank,
        )
        h_hat_alpha = mapper.transform(tts_edit)
        r_target_gap = (h_hat_alpha - h_alpha_curr).T.contiguous()

        k_bg = (
            None
            if (alpha_bg_keys is None or layer_idx not in alpha_bg_keys)
            else alpha_bg_keys[layer_idx].float().T.contiguous()
        )
        w_down = w_down_layers[layer_idx]

        entry = fit_factored_woodbury_layer(
            W_down=w_down,
            K_edit=k_edit.T.contiguous(),
            R_target_gap=r_target_gap,
            K_bg=k_bg,
            layer_idx=layer_idx,
            beta=beta,
            lam=lam,
            mu=mu,
            max_rel_fro=max_rel_fro,
        )
        layers_map[layer_idx] = entry
        layer_summaries[layer_idx] = {
            "rank": entry.rank,
            "edit_reduction": entry.edit_reduction,
            "bg_drift_ratio": entry.bg_drift_ratio,
            "fro_ratio": entry.fro_ratio,
            "solve_ms": entry.solve_ms,
        }

    full_metadata: dict[str, Any] = {
        "target_layers": [int(i) for i in target_layers],
        "beta": float(beta),
        "lam": float(lam),
        "mu": float(mu),
        "max_rel_fro": None if max_rel_fro is None else float(max_rel_fro),
        "procrustes_alpha": float(procrustes_alpha),
        "procrustes_gamma": float(procrustes_gamma),
        "procrustes_rank": procrustes_rank,
        "layer_summaries": layer_summaries,
    }
    if metadata is not None:
        full_metadata.update(metadata)

    if out_path is not None:
        save_woodbury_imprint(out_path, layers_map, metadata=full_metadata)

    return layers_map, full_metadata


def run_mock_imprint(
    out_path: str | Path = DEFAULT_MOCK_OUT_PATH,
    *,
    target_layers: Sequence[int] = DEFAULT_IMPRINT_LAYERS,
    d_tts: int = 2048,
    d_out: int = 4096,
    d_ff: int = 11264,
    n_train: int = 90,
    n_edit: int = 30,
    n_bg: int = 60,
    beta: float = 0.20,
    lam: float = 20.0,
    mu: float = 0.1,
    max_rel_fro: float | None = 0.035,
    seed: int = 42,
) -> tuple[dict[int, FactoredWoodburyLayer], dict[str, Any]]:
    """Synthesize a CPU mock multi-layer Woodbury imprint matching DuetaSpan dimensions."""
    gen = torch.Generator().manual_seed(seed)
    n_total = n_train + n_edit
    latent_dim = 48

    z = torch.randn(n_total, latent_dim, generator=gen)
    z = z / (torch.linalg.norm(z, dim=1, keepdim=True) + 1e-8)

    q_tts, _ = torch.linalg.qr(torch.randn(d_tts, latent_dim, generator=gen))
    tts_states = z @ q_tts.T + 0.02 * torch.randn(n_total, d_tts, generator=gen)

    bg_dim = 32
    bg_latent = torch.randn(n_bg, bg_dim, generator=gen)
    bg_basis = torch.zeros(bg_dim, d_ff)
    bg_split = min(4096, d_ff // 2)
    bg_basis[:, :bg_split] = torch.randn(bg_dim, bg_split, generator=gen) * 0.15

    alpha_residuals: dict[int, torch.Tensor] = {}
    alpha_edit_keys: dict[int, torch.Tensor] = {}
    alpha_bg_keys: dict[int, torch.Tensor] = {}
    w_down_layers: dict[int, torch.Tensor] = {}

    for layer_idx in target_layers:
        q_alpha, _ = torch.linalg.qr(torch.randn(d_out, latent_dim, generator=gen))
        alpha_residuals[int(layer_idx)] = (
            z @ q_alpha.T * 1.3 + 0.03 * torch.randn(n_total, d_out, generator=gen)
        )

        k_edit = torch.zeros(n_edit, d_ff)
        k_edit[:, :bg_split] = torch.randn(n_edit, bg_split, generator=gen) * 0.02
        k_edit[:, bg_split:] = torch.randn(n_edit, d_ff - bg_split, generator=gen) * 0.35
        alpha_edit_keys[int(layer_idx)] = k_edit

        alpha_bg_keys[int(layer_idx)] = (
            bg_latent @ bg_basis + torch.randn(n_bg, d_ff, generator=gen) * 0.01
        )
        w_down_layers[int(layer_idx)] = torch.randn(d_out, d_ff, generator=gen) / math.sqrt(
            float(d_ff)
        )

    return fit_multilayer_duetaspan_imprint(
        alpha_residuals=alpha_residuals,
        alpha_edit_keys=alpha_edit_keys,
        alpha_bg_keys=alpha_bg_keys,
        w_down_layers=w_down_layers,
        tts_anchor_states=tts_states,
        train_indices=list(range(n_train)),
        edit_indices=list(range(n_train, n_total)),
        target_layers=target_layers,
        out_path=out_path,
        beta=beta,
        lam=lam,
        mu=mu,
        max_rel_fro=max_rel_fro,
        metadata={"mock": True, "seed": int(seed)},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``arcuate.platonic.woodbury_speech_imprint``."""
    parser = argparse.ArgumentParser(description="Factored Woodbury Speech Imprinter")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run CPU synthetic mock multi-layer Woodbury imprinting without GPU models.",
    )
    parser.add_argument(
        "--out-path",
        type=Path,
        default=DEFAULT_MOCK_OUT_PATH,
        help="Destination path for saved multi-layer imprint .pt artifact.",
    )
    parser.add_argument("--beta", type=float, default=0.20, help="Target gap step scale.")
    parser.add_argument("--lam", type=float, default=20.0, help="Background null-space weight.")
    parser.add_argument("--mu", type=float, default=0.1, help="Ridge damping parameter.")
    parser.add_argument("--max-rel-fro", type=float, default=0.035, help="Max ||dW||_F / ||W||_F.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint supporting ``--mock`` CPU multi-layer Woodbury imprinting."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.mock:
        raise SystemExit("Pass --mock for standalone CPU execution or call fit_multilayer_duetaspan_imprint from Python.")

    _, meta = run_mock_imprint(
        out_path=args.out_path,
        beta=args.beta,
        lam=args.lam,
        mu=args.mu,
        max_rel_fro=args.max_rel_fro,
        seed=args.seed,
    )
    print(json.dumps({"out_path": str(args.out_path), **meta}, indent=2))
    return 0


__all__ = [
    "DEFAULT_IMPRINT_LAYERS",
    "FactoredWoodburyLayer",
    "fit_factored_woodbury_layer",
    "fit_multilayer_duetaspan_imprint",
    "fuse_woodbury_into_duetaspan",
    "load_woodbury_imprint",
    "main",
    "parse_args",
    "run_mock_imprint",
    "save_woodbury_imprint",
]


if __name__ == "__main__":
    raise SystemExit(main())
