"""Multi-cycle Wake/Sleep Woodbury consolidator for DuetaSpan-7B.

Maintains an episodic Wake buffer of daytime ``(k_edit, target_residual)``
interactions across prosody, pronunciation, and gaze tags, and consolidates
them during Sleep via sequential factored Woodbury null-space imprinting.

Each Sleep cycle:
1. Computes the remaining residual gap dynamically against already-consolidated
   weights so sequential cycles compose cleanly without overshooting.
2. Protects both background keys ``K_bg`` and previously consolidated skill keys
   ``K_prior`` inside the null-space constraint.
3. Solves low-rank factored updates via :func:`fit_factored_woodbury_layer`
   without materializing dense ``[d_out, d_ff]`` update matrices during
   Frobenius norm capping or trajectory accounting.
4. Fuses updates in-place into ``lm_weights_by_layer``, clears the Wake buffer,
   and records cycle and per-layer trajectory diagnostics.

CLI:
    python -m arcuate.platonic.sleep_consolidator --benchmark
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from arcuate.platonic.woodbury_speech_imprint import (
    FactoredWoodburyLayer,
    fit_factored_woodbury_layer,
)

logger = logging.getLogger(__name__)

VALID_EPISODE_TAGS: tuple[str, ...] = ("prosody", "pronunciation", "gaze")
DEFAULT_ALPHA_STATES_PATH = Path("results/sprint4_platonic/alpha_duetaspan_states.pt")


def _to_col_matrix(tensor: torch.Tensor, name: str) -> torch.Tensor:
    """Normalize a 1D ``[D]`` or 2D ``[D, m]`` tensor to 2D ``[D, m]``."""
    if tensor.ndim == 1:
        return tensor.unsqueeze(1)
    if tensor.ndim == 2:
        if tensor.shape[1] == 0:
            raise ValueError(f"{name} must have at least 1 column, got shape={tuple(tensor.shape)}")
        return tensor
    raise ValueError(f"{name} must be 1D or 2D, got ndim={tensor.ndim}")


@dataclass
class WakeEpisode:
    """Single daytime Wake interaction episode queued for Sleep consolidation.

    Attributes:
        episode_id: Unique identifier for the interaction episode.
        k_edit: SwiGLU activation key(s) of shape ``[d_ff]`` or ``[d_ff, m]``.
        target_residual: Desired FFN residual shift of shape ``[d_out]`` or ``[d_out, m]``.
        tag: Interaction domain tag (``"prosody"``, ``"pronunciation"``, or ``"gaze"``).
        layer_idx: Optional specific target layer index; ``None`` applies to all
            layers passed to :meth:`WakeSleepWoodburyConsolidator.run_sleep_cycle`.
    """

    episode_id: str
    k_edit: torch.Tensor
    target_residual: torch.Tensor
    tag: str = "prosody"
    layer_idx: int | None = None

    def __post_init__(self) -> None:
        if not self.episode_id or not isinstance(self.episode_id, str):
            raise ValueError("episode_id must be a non-empty string")
        if self.tag not in VALID_EPISODE_TAGS:
            raise ValueError(
                f"Unsupported episode tag {self.tag!r}; expected one of {VALID_EPISODE_TAGS}"
            )
        k_mat = _to_col_matrix(self.k_edit, "k_edit")
        r_mat = _to_col_matrix(self.target_residual, "target_residual")
        if k_mat.shape[1] != r_mat.shape[1]:
            raise ValueError(
                f"Episode {self.episode_id!r} column mismatch: "
                f"k_edit={tuple(k_mat.shape)} vs target_residual={tuple(r_mat.shape)}"
            )
        self.k_edit = self.k_edit.detach()
        self.target_residual = self.target_residual.detach()

    @property
    def k_matrix(self) -> torch.Tensor:
        """Return ``k_edit`` reshaped to ``[d_ff, m]``."""
        return _to_col_matrix(self.k_edit, "k_edit")

    @property
    def residual_matrix(self) -> torch.Tensor:
        """Return ``target_residual`` reshaped to ``[d_out, m]``."""
        return _to_col_matrix(self.target_residual, "target_residual")


def _build_cumulative_nullspace_keys(
    k_bg: torch.Tensor | None,
    k_prior: torch.Tensor | None,
    prior_nullspace_weight: float,
    device: torch.device,
) -> torch.Tensor | None:
    """Combine background and prior-episode keys preserving per-sample scaling.

    ``fit_factored_woodbury_layer`` scales its ``K_bg`` argument by
    ``1 / sqrt(N_arg)``. Rescaling each block keeps the exact objective penalty
    ``(lam / N_bg) ||dW K_bg||_F^2 + (lam * w_prior / N_prior) ||dW K_prior||_F^2``.
    """
    has_bg = k_bg is not None and k_bg.shape[1] > 0
    has_prior = k_prior is not None and k_prior.shape[1] > 0 and prior_nullspace_weight > 0.0

    if not has_bg and not has_prior:
        return None
    if has_bg and not has_prior:
        assert k_bg is not None
        return k_bg.to(device=device, dtype=torch.float32)
    if has_prior and not has_bg:
        assert k_prior is not None
        return k_prior.to(device=device, dtype=torch.float32) * math.sqrt(prior_nullspace_weight)

    assert k_bg is not None and k_prior is not None
    n_bg = float(k_bg.shape[1])
    n_pr = float(k_prior.shape[1])
    n_tot = n_bg + n_pr
    bg_scaled = k_bg.to(device=device, dtype=torch.float32) * math.sqrt(n_tot / n_bg)
    pr_scaled = k_prior.to(device=device, dtype=torch.float32) * math.sqrt(
        prior_nullspace_weight * n_tot / n_pr
    )
    return torch.cat([bg_scaled, pr_scaled], dim=1)


def _compute_factored_fro_norm(factors: Sequence[FactoredWoodburyLayer]) -> float:
    """Compute exact ``||sum_i L_i R_i^T||_F`` via the ``R_tot x R_tot`` Gram trace."""
    if not factors:
        return 0.0
    left_all = torch.cat([f.left.to(dtype=torch.float64) for f in factors], dim=1)
    right_all = torch.cat([f.right.to(dtype=torch.float64) for f in factors], dim=1)
    lt_l = left_all.T @ left_all
    rt_r = right_all.T @ right_all
    fro_sq = float((lt_l * rt_r).sum().item())
    return math.sqrt(max(0.0, fro_sq))


class WakeSleepWoodburyConsolidator:
    """Multi-cycle Wake/Sleep memory consolidator using factored Woodbury updates.

    Maintains an episodic Wake queue and a cumulative factored ``W_down``
    trajectory per layer so sequential Sleep cycles build on prior cycles while
    preserving background behavior and previously consolidated skills.
    """

    def __init__(self, prior_nullspace_weight: float = 1.0) -> None:
        """Initialize an empty Wake/Sleep consolidator.

        Args:
            prior_nullspace_weight: Relative preservation weight applied to
                previously consolidated episode keys compared to ``K_bg``.
        """
        if prior_nullspace_weight < 0.0:
            raise ValueError(
                f"prior_nullspace_weight must be non-negative, got {prior_nullspace_weight}"
            )
        self.prior_nullspace_weight = float(prior_nullspace_weight)
        self.wake_buffer: list[WakeEpisode] = []
        self.factors_by_layer: dict[int, list[FactoredWoodburyLayer]] = {}
        self.prior_keys_by_layer: dict[int, torch.Tensor] = {}
        self.prior_targets_by_layer: dict[int, torch.Tensor] = {}
        self.base_fro_by_layer: dict[int, float] = {}
        self.trajectory_by_layer: dict[int, list[dict[str, Any]]] = {}
        self.cycle_history: list[dict[str, Any]] = []
        self.cycle_idx: int = 0
        self._auto_ep_counter: int = 0

    def reset(self) -> None:
        """Clear all queued Wake episodes and consolidated trajectory state."""
        self.wake_buffer.clear()
        self.factors_by_layer.clear()
        self.prior_keys_by_layer.clear()
        self.prior_targets_by_layer.clear()
        self.base_fro_by_layer.clear()
        self.trajectory_by_layer.clear()
        self.cycle_history.clear()
        self.cycle_idx = 0
        self._auto_ep_counter = 0

    def log_wake_episode(
        self,
        episode: WakeEpisode | str | None = None,
        k_edit: torch.Tensor | None = None,
        target_residual: torch.Tensor | None = None,
        tag: str = "prosody",
        layer_idx: int | None = None,
        *,
        episode_id: str | None = None,
    ) -> WakeEpisode:
        """Append a Wake episode ``(K_edit, R_target)`` to the daytime buffer.

        Accepts either a :class:`WakeEpisode` instance as the first argument or
        explicit ``(episode_id, k_edit, target_residual, tag, layer_idx)`` args.
        """
        if isinstance(episode, WakeEpisode):
            ep = episode
        else:
            resolved_id = episode_id if episode_id is not None else episode
            if resolved_id is None:
                self._auto_ep_counter += 1
                resolved_id = f"wake_ep_{self._auto_ep_counter:05d}"
            if k_edit is None or target_residual is None:
                raise ValueError(
                    "k_edit and target_residual are required when not passing a WakeEpisode"
                )
            ep = WakeEpisode(
                episode_id=resolved_id,
                k_edit=k_edit,
                target_residual=target_residual,
                tag=tag,
                layer_idx=layer_idx,
            )

        self.wake_buffer.append(ep)
        return ep

    def cumulative_applied_delta(self, layer_idx: int, keys: torch.Tensor) -> torch.Tensor:
        """Compute ``sum_c dW_c @ keys`` from stored low-rank factors in ``float64``."""
        k_mat = _to_col_matrix(keys, "keys").to(dtype=torch.float64)
        factors = self.factors_by_layer.get(int(layer_idx), [])
        if not factors:
            raise KeyError(f"No consolidated factors recorded for layer {layer_idx}")

        accum: torch.Tensor | None = None
        for entry in factors:
            left64 = entry.left.to(device=k_mat.device, dtype=torch.float64)
            right64 = entry.right.to(device=k_mat.device, dtype=torch.float64)
            contrib = left64 @ (right64.T @ k_mat)
            accum = contrib if accum is None else (accum + contrib)
        assert accum is not None
        return accum

    def cumulative_rel_fro(self, layer_idx: int) -> float:
        """Return exact ``||sum_c dW_c||_F / ||W_base||_F`` for ``layer_idx``."""
        idx = int(layer_idx)
        factors = self.factors_by_layer.get(idx, [])
        if not factors:
            return 0.0
        base_fro = self.base_fro_by_layer.get(idx)
        if base_fro is None or base_fro <= 0.0:
            return 0.0
        return _compute_factored_fro_norm(factors) / (base_fro + 1e-12)

    def _mean_cumulative_rel_fro(self) -> float:
        """Return mean cumulative relative Frobenius shift across tracked layers."""
        if not self.factors_by_layer:
            return 0.0
        vals = [self.cumulative_rel_fro(idx) for idx in sorted(self.factors_by_layer)]
        return sum(vals) / float(len(vals))

    def evaluate_keys(
        self,
        layer_idx: int,
        k_eval: torch.Tensor,
        r_target_eval: torch.Tensor,
    ) -> float:
        """Compute residual reduction ``1 - ||R_target - dW_cum K||_F / ||R_target||_F``."""
        r_mat = _to_col_matrix(r_target_eval, "r_target_eval").to(dtype=torch.float64)
        denom = float(torch.linalg.norm(r_mat, ord="fro").item())
        if int(layer_idx) not in self.factors_by_layer:
            return 0.0
        applied = self.cumulative_applied_delta(int(layer_idx), k_eval).to(device=r_mat.device)
        rem = float(torch.linalg.norm(r_mat - applied, ord="fro").item())
        return 1.0 - (rem / (denom + 1e-12))

    def evaluate_bg_drift(
        self,
        layer_idx: int,
        w_curr: torch.Tensor,
        k_bg: torch.Tensor,
    ) -> float:
        """Compute cumulative background drift ``||dW_cum K_bg||_F / ||W_base K_bg||_F``."""
        idx = int(layer_idx)
        k_mat = _to_col_matrix(k_bg, "k_bg").to(device=w_curr.device, dtype=torch.float64)
        curr_out = w_curr.to(dtype=torch.float64) @ k_mat
        if idx not in self.factors_by_layer:
            return 0.0
        cum_delta = self.cumulative_applied_delta(idx, k_mat)
        base_out = curr_out - cum_delta
        return float(torch.linalg.norm(cum_delta, ord="fro").item()) / (
            float(torch.linalg.norm(base_out, ord="fro").item()) + 1e-12
        )

    def _validate_sleep_inputs(
        self,
        lm_weights_by_layer: dict[int, torch.Tensor],
        K_bg_by_layer: dict[int, torch.Tensor] | None,
        beta: float,
        lam: float,
        mu: float,
        max_rel_fro: float | None,
    ) -> dict[int, tuple[list[WakeEpisode], torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Validate layer weights, background keys, and queued episodes before mutating state."""
        if not lm_weights_by_layer:
            raise ValueError("lm_weights_by_layer must be non-empty")
        if beta < 0.0:
            raise ValueError(f"beta must be non-negative, got {beta}")
        if lam < 0.0:
            raise ValueError(f"lam must be non-negative, got {lam}")
        if mu <= 0.0:
            raise ValueError(f"mu must be positive, got {mu}")
        if max_rel_fro is not None and max_rel_fro <= 0.0:
            raise ValueError(f"max_rel_fro must be positive when provided, got {max_rel_fro}")

        for ep in self.wake_buffer:
            if ep.layer_idx is not None and ep.layer_idx not in lm_weights_by_layer:
                raise KeyError(
                    f"Episode {ep.episode_id!r} targets layer {ep.layer_idx}, "
                    f"which is missing from lm_weights_by_layer"
                )

        prepared: dict[
            int, tuple[list[WakeEpisode], torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = {}
        for raw_idx, w_down in sorted(lm_weights_by_layer.items()):
            layer_idx = int(raw_idx)
            if w_down.ndim != 2:
                raise ValueError(
                    f"Layer {layer_idx} weight must be 2D, got shape={tuple(w_down.shape)}"
                )
            d_out, d_ff = w_down.shape
            eps_for_layer = [
                ep for ep in self.wake_buffer if ep.layer_idx is None or ep.layer_idx == layer_idx
            ]
            if not eps_for_layer:
                continue

            k_list: list[torch.Tensor] = []
            r_list: list[torch.Tensor] = []
            for ep in eps_for_layer:
                k_m = ep.k_matrix
                r_m = ep.residual_matrix
                if k_m.shape[0] != d_ff:
                    raise ValueError(
                        f"Episode {ep.episode_id!r} k_edit dim {k_m.shape[0]} != d_ff={d_ff} "
                        f"for layer {layer_idx}"
                    )
                if r_m.shape[0] != d_out:
                    raise ValueError(
                        f"Episode {ep.episode_id!r} target_residual dim {r_m.shape[0]} != "
                        f"d_out={d_out} for layer {layer_idx}"
                    )
                k_list.append(k_m.to(device=w_down.device, dtype=torch.float32))
                r_list.append(r_m.to(device=w_down.device, dtype=torch.float32))

            k_edit_new = torch.cat(k_list, dim=1)
            r_target_new = torch.cat(r_list, dim=1)

            k_bg = None if K_bg_by_layer is None else K_bg_by_layer.get(layer_idx)
            if k_bg is not None:
                if k_bg.ndim != 2 or k_bg.shape[0] != d_ff:
                    raise ValueError(
                        f"Layer {layer_idx} K_bg shape mismatch: expected [{d_ff}, N_bg], "
                        f"got {tuple(k_bg.shape)}"
                    )
                if k_bg.shape[1] == 0:
                    k_bg = None

            prepared[layer_idx] = (eps_for_layer, k_edit_new, r_target_new, k_bg)

        return prepared

    def run_sleep_cycle(
        self,
        lm_weights_by_layer: dict[int, torch.Tensor],
        K_bg_by_layer: dict[int, torch.Tensor] | None,
        beta: float = 0.25,
        lam: float = 20.0,
        mu: float = 0.1,
        max_rel_fro: float = 0.03,
    ) -> dict[str, Any]:
        """Consolidate all queued Wake episodes via sequential factored Woodbury updates.

        When the Wake buffer is empty, returns an idempotent no-op summary without
        modifying ``lm_weights_by_layer`` or advancing ``cycle_idx``.
        """
        if not self.wake_buffer:
            return {
                "cycle_idx": int(self.cycle_idx),
                "n_new_episodes": 0,
                "noop": True,
                "solve_ms": 0.0,
                "cycle_edit_reduction": 0.0,
                "bg_drift_ratio": 0.0,
                "cumulative_bg_drift_ratio": 0.0,
                "cumulative_rel_fro": float(self._mean_cumulative_rel_fro()),
                "layers": {},
            }

        prepared = self._validate_sleep_inputs(
            lm_weights_by_layer=lm_weights_by_layer,
            K_bg_by_layer=K_bg_by_layer,
            beta=beta,
            lam=lam,
            mu=mu,
            max_rel_fro=max_rel_fro,
        )

        next_cycle_idx = self.cycle_idx + 1
        n_new_episodes = len(self.wake_buffer)
        cycle_t0 = time.perf_counter()

        layer_stats: dict[int, dict[str, Any]] = {}
        for layer_idx, (eps_for_layer, k_edit_new, r_target_new, k_bg) in sorted(prepared.items()):
            w_down = lm_weights_by_layer[layer_idx]
            if layer_idx not in self.base_fro_by_layer:
                self.base_fro_by_layer[layer_idx] = float(
                    torch.linalg.norm(w_down.to(dtype=torch.float64), ord="fro").item()
                )

            if layer_idx in self.factors_by_layer:
                already_applied = self.cumulative_applied_delta(layer_idx, k_edit_new).to(
                    dtype=torch.float32
                )
                r_gap = r_target_new - already_applied
            else:
                r_gap = r_target_new

            k_prior = self.prior_keys_by_layer.get(layer_idx)
            k_null = _build_cumulative_nullspace_keys(
                k_bg=k_bg,
                k_prior=k_prior,
                prior_nullspace_weight=self.prior_nullspace_weight,
                device=w_down.device,
            )

            entry = fit_factored_woodbury_layer(
                W_down=w_down,
                K_edit=k_edit_new,
                R_target_gap=r_gap,
                K_bg=k_null,
                layer_idx=layer_idx,
                beta=beta,
                lam=lam,
                mu=mu,
                max_rel_fro=max_rel_fro,
            )

            # Evaluate actual cycle edit reduction and true background drift using the fused factors.
            left64 = entry.left.to(device=w_down.device, dtype=torch.float64)
            right64 = entry.right.to(device=w_down.device, dtype=torch.float64)
            applied_cycle = left64 @ (right64.T @ k_edit_new.to(dtype=torch.float64))
            r_gap64 = r_gap.to(dtype=torch.float64)
            cycle_edit_reduction = 1.0 - (
                float(torch.linalg.norm(r_gap64 - applied_cycle, ord="fro").item())
                / (float(torch.linalg.norm(r_gap64, ord="fro").item()) + 1e-12)
            )

            if k_bg is not None:
                k_bg64 = k_bg.to(device=w_down.device, dtype=torch.float64)
                w_curr_bg = w_down.to(dtype=torch.float64) @ k_bg64
                cycle_bg_delta = left64 @ (right64.T @ k_bg64)
                cycle_bg_drift = float(torch.linalg.norm(cycle_bg_delta, ord="fro").item()) / (
                    float(torch.linalg.norm(w_curr_bg, ord="fro").item()) + 1e-12
                )
            else:
                cycle_bg_drift = 0.0

            with torch.no_grad():
                delta = entry.dense_delta(device=w_down.device, dtype=w_down.dtype)
                w_down.data.add_(delta)

            self.factors_by_layer.setdefault(layer_idx, []).append(entry)
            k_cpu = k_edit_new.detach().to(device="cpu", dtype=torch.float32)
            r_cpu = r_target_new.detach().to(device="cpu", dtype=torch.float32)
            if layer_idx in self.prior_keys_by_layer:
                self.prior_keys_by_layer[layer_idx] = torch.cat(
                    [self.prior_keys_by_layer[layer_idx], k_cpu], dim=1
                )
                self.prior_targets_by_layer[layer_idx] = torch.cat(
                    [self.prior_targets_by_layer[layer_idx], r_cpu], dim=1
                )
            else:
                self.prior_keys_by_layer[layer_idx] = k_cpu
                self.prior_targets_by_layer[layer_idx] = r_cpu

            cum_rel_fro = self.cumulative_rel_fro(layer_idx)
            cum_bg_drift = (
                self.evaluate_bg_drift(layer_idx, w_down, k_bg) if k_bg is not None else 0.0
            )
            cum_rank = sum(f.rank for f in self.factors_by_layer[layer_idx])
            n_cum_eps = int(self.prior_keys_by_layer[layer_idx].shape[1])

            stat = {
                "cycle_idx": int(next_cycle_idx),
                "layer_idx": int(layer_idx),
                "rank": int(entry.rank),
                "cum_rank": int(cum_rank),
                "n_new_episodes": int(len(eps_for_layer)),
                "n_new_keys": int(k_edit_new.shape[1]),
                "n_cumulative_keys": n_cum_eps,
                "solve_ms": float(entry.solve_ms),
                "cycle_edit_reduction": float(cycle_edit_reduction),
                "bg_drift_ratio": float(cycle_bg_drift),
                "cumulative_bg_drift_ratio": float(cum_bg_drift),
                "cycle_fro_ratio": float(entry.fro_ratio),
                "cumulative_rel_fro": float(cum_rel_fro),
            }
            layer_stats[layer_idx] = stat
            self.trajectory_by_layer.setdefault(layer_idx, []).append(stat)

        total_ms = (time.perf_counter() - cycle_t0) * 1000.0
        self.cycle_idx = next_cycle_idx
        self.wake_buffer.clear()

        n_layers = max(1, len(layer_stats))
        summary = {
            "cycle_idx": int(self.cycle_idx),
            "n_new_episodes": int(n_new_episodes),
            "noop": False,
            "solve_ms": float(total_ms),
            "cycle_edit_reduction": sum(
                s["cycle_edit_reduction"] for s in layer_stats.values()
            )
            / float(n_layers),
            "bg_drift_ratio": sum(s["bg_drift_ratio"] for s in layer_stats.values())
            / float(n_layers),
            "cumulative_bg_drift_ratio": sum(
                s["cumulative_bg_drift_ratio"] for s in layer_stats.values()
            )
            / float(n_layers),
            "cumulative_rel_fro": sum(
                s["cumulative_rel_fro"] for s in layer_stats.values()
            )
            / float(n_layers),
            "layers": layer_stats,
        }
        self.cycle_history.append(summary)
        return summary


def _load_real_alpha_layer_states(
    states_path: Path,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ``W_down`` and ``K_bg`` (``[d_ff, N_bg]``) from an Alpha states ``.pt`` file."""
    payload = torch.load(states_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict payload in {states_path}")

    if f"w_down_l{layer_idx}" in payload:
        w_down = payload[f"w_down_l{layer_idx}"]
    elif "w_down_l28" in payload:
        w_down = payload["w_down_l28"]
    else:
        raise KeyError(f"Missing w_down_l{layer_idx} / w_down_l28 in {states_path}")

    bg_layers = payload.get("swiglu_keys_bg_layers")
    if isinstance(bg_layers, dict) and layer_idx in bg_layers:
        k_bg_raw = bg_layers[layer_idx]
    elif f"swiglu_keys_bg_l{layer_idx}" in payload:
        k_bg_raw = payload[f"swiglu_keys_bg_l{layer_idx}"]
    elif "swiglu_keys_bg_l28" in payload:
        k_bg_raw = payload["swiglu_keys_bg_l28"]
    else:
        raise KeyError(f"Missing swiglu_keys_bg for layer {layer_idx} in {states_path}")

    d_ff = int(w_down.shape[1])
    k_bg = _normalize_bg_matrix(k_bg_raw, d_ff=d_ff)
    return w_down.clone(), k_bg.clone()


def _normalize_bg_matrix(k_bg: torch.Tensor, d_ff: int) -> torch.Tensor:
    """Normalize background key matrix to ``[d_ff, N_bg]``."""
    if k_bg.ndim != 2:
        raise ValueError(f"K_bg must be 2D, got shape={tuple(k_bg.shape)}")
    if k_bg.shape[0] == d_ff:
        return k_bg
    if k_bg.shape[1] == d_ff:
        return k_bg.T.contiguous()
    raise ValueError(f"K_bg shape {tuple(k_bg.shape)} incompatible with d_ff={d_ff}")


def _generate_cycle_episodes(
    *,
    cycle_idx: int,
    episodes_per_cycle: int,
    d_out: int,
    d_ff: int,
    k_bg: torch.Tensor,
    w_fro: float,
    gen: torch.Generator,
    device: torch.device,
) -> list[WakeEpisode]:
    """Synthesize realistic SwiGLU-gated Wake episodes with partial background overlap."""
    bg_mean = k_bg.mean(dim=1, keepdim=True)
    avg_bg_norm = float(torch.linalg.norm(k_bg, dim=0).mean().clamp_min(1.0).item())

    raw = torch.randn(d_ff, episodes_per_cycle, generator=gen, dtype=torch.float32)
    gate = torch.randn(d_ff, episodes_per_cycle, generator=gen, dtype=torch.float32)
    k_sparse = F.silu(gate) * raw
    k_mat = 0.85 * k_sparse + 0.15 * bg_mean.to(device="cpu", dtype=torch.float32)
    k_norms = torch.linalg.norm(k_mat, dim=0, keepdim=True).clamp_min(1e-8)
    k_mat = k_mat * (avg_bg_norm / k_norms)

    # Scale target residuals relative to W_down per-entry scale so updates remain
    # well inside max_rel_fro across both compact unit-test and 4096x11264 matrices.
    res_std = 0.35 * avg_bg_norm * (w_fro / math.sqrt(float(d_out * d_ff)))
    r_mat = torch.randn(d_out, episodes_per_cycle, generator=gen, dtype=torch.float32) * res_std

    episodes: list[WakeEpisode] = []
    for idx in range(episodes_per_cycle):
        tag = VALID_EPISODE_TAGS[(cycle_idx * episodes_per_cycle + idx) % len(VALID_EPISODE_TAGS)]
        episodes.append(
            WakeEpisode(
                episode_id=f"c{cycle_idx}_ep{idx:03d}",
                k_edit=k_mat[:, idx].to(device=device),
                target_residual=r_mat[:, idx].to(device=device),
                tag=tag,
            )
        )
    return episodes


def run_multicycle_sleep_benchmark(
    K_bg_real: torch.Tensor | None = None,
    W_down_real: torch.Tensor | None = None,
    n_cycles: int = 3,
    episodes_per_cycle: int = 30,
    seed: int = 42,
    *,
    states_path: str | Path | None = None,
    layer_idx: int = 28,
    d_out: int = 4096,
    d_ff: int = 11264,
    n_bg: int = 60,
    beta: float = 0.25,
    lam: float = 20.0,
    mu: float = 0.1,
    max_rel_fro: float = 0.03,
    prior_nullspace_weight: float = 1.0,
) -> dict[str, Any]:
    """Run an ``n_cycles`` sequential Wake/Sleep consolidation benchmark.

    Uses ``W_down_real`` / ``K_bg_real`` when provided, loads real DuetaSpan-7B
    Layer-28 matrices from ``states_path`` or :data:`DEFAULT_ALPHA_STATES_PATH`
    when available, or synthesizes ``[d_out, d_ff]`` weights otherwise.
    """
    if n_cycles <= 0:
        raise ValueError(f"n_cycles must be positive, got {n_cycles}")
    if episodes_per_cycle <= 0:
        raise ValueError(f"episodes_per_cycle must be positive, got {episodes_per_cycle}")

    gen = torch.Generator().manual_seed(int(seed))
    using_real_weights = False

    if W_down_real is not None or K_bg_real is not None:
        if W_down_real is not None:
            w_down = W_down_real.detach().clone()
            d_out_eff, d_ff_eff = int(w_down.shape[0]), int(w_down.shape[1])
        else:
            assert K_bg_real is not None
            d_out_eff = int(d_out)
            d_ff_eff = int(d_ff if K_bg_real.shape[0] != d_ff and K_bg_real.shape[1] == d_ff else K_bg_real.shape[0])
            w_down = torch.randn(d_out_eff, d_ff_eff, generator=gen, dtype=torch.float32) / math.sqrt(
                float(d_ff_eff)
            )
        if K_bg_real is not None:
            k_bg_mat = _normalize_bg_matrix(K_bg_real.detach().clone(), d_ff=d_ff_eff).to(
                device=w_down.device
            )
        else:
            k_bg_mat = (
                torch.randn(d_ff_eff, n_bg, generator=gen, dtype=torch.float32) * 0.25
            ).to(device=w_down.device)
        using_real_weights = W_down_real is not None and K_bg_real is not None
    else:
        resolved_path = Path(states_path) if states_path is not None else DEFAULT_ALPHA_STATES_PATH
        if resolved_path.exists():
            w_down, k_bg_mat = _load_real_alpha_layer_states(resolved_path, layer_idx=layer_idx)
            using_real_weights = True
        else:
            w_down = torch.randn(d_out, d_ff, generator=gen, dtype=torch.float32) / math.sqrt(
                float(d_ff)
            )
            k_bg_mat = torch.randn(d_ff, n_bg, generator=gen, dtype=torch.float32) * 0.25

    d_out_eff, d_ff_eff = int(w_down.shape[0]), int(w_down.shape[1])
    w_fro = float(torch.linalg.norm(w_down.to(dtype=torch.float64), ord="fro").item())

    consolidator = WakeSleepWoodburyConsolidator(prior_nullspace_weight=prior_nullspace_weight)
    lm_weights = {int(layer_idx): w_down}
    k_bg_by_layer = {int(layer_idx): k_bg_mat}

    all_keys: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    cycle1_keys: torch.Tensor | None = None
    cycle1_targets: torch.Tensor | None = None
    cycle1_baseline_red: float | None = None

    cycle_reports: list[dict[str, Any]] = []
    total_sleep_ms = 0.0

    for cyc in range(1, n_cycles + 1):
        episodes = _generate_cycle_episodes(
            cycle_idx=cyc,
            episodes_per_cycle=episodes_per_cycle,
            d_out=d_out_eff,
            d_ff=d_ff_eff,
            k_bg=k_bg_mat.cpu(),
            w_fro=w_fro,
            gen=gen,
            device=w_down.device,
        )
        for ep in episodes:
            consolidator.log_wake_episode(ep)

        cyc_k = torch.cat([ep.k_matrix for ep in episodes], dim=1)
        cyc_r = torch.cat([ep.residual_matrix for ep in episodes], dim=1)
        all_keys.append(cyc_k)
        all_targets.append(cyc_r)
        if cyc == 1:
            cycle1_keys = cyc_k
            cycle1_targets = cyc_r

        stats = consolidator.run_sleep_cycle(
            lm_weights_by_layer=lm_weights,
            K_bg_by_layer=k_bg_by_layer,
            beta=beta,
            lam=lam,
            mu=mu,
            max_rel_fro=max_rel_fro,
        )
        total_sleep_ms += float(stats["solve_ms"])

        assert cycle1_keys is not None and cycle1_targets is not None
        c1_red = consolidator.evaluate_keys(int(layer_idx), cycle1_keys, cycle1_targets)
        if cycle1_baseline_red is None:
            cycle1_baseline_red = c1_red
        retention_pct = (
            100.0 * (c1_red / cycle1_baseline_red)
            if abs(cycle1_baseline_red) > 1e-12
            else 100.0
        )

        cum_all_red = consolidator.evaluate_keys(
            int(layer_idx),
            torch.cat(all_keys, dim=1),
            torch.cat(all_targets, dim=1),
        )
        cum_bg_drift = consolidator.evaluate_bg_drift(
            int(layer_idx),
            lm_weights[int(layer_idx)],
            k_bg_mat,
        )

        cycle_reports.append(
            {
                "cycle_idx": int(cyc),
                "n_new_episodes": int(stats["n_new_episodes"]),
                "n_cumulative_episodes": int(cyc * episodes_per_cycle),
                "solve_ms": float(stats["solve_ms"]),
                "cycle_edit_reduction": float(stats["cycle_edit_reduction"]),
                "bg_drift_ratio": float(stats["bg_drift_ratio"]),
                "cumulative_rel_fro": float(stats["cumulative_rel_fro"]),
                "cycle1_edit_reduction": float(c1_red),
                "retention_of_cycle1_pct": float(retention_pct),
                "cumulative_all_skill_reduction": float(cum_all_red),
                "cumulative_bg_drift_ratio": float(cum_bg_drift),
            }
        )

    final_cycle = cycle_reports[-1]
    return {
        "n_cycles": int(n_cycles),
        "episodes_per_cycle": int(episodes_per_cycle),
        "total_episodes": int(n_cycles * episodes_per_cycle),
        "layer_idx": int(layer_idx),
        "matrix_shape": [d_out_eff, d_ff_eff],
        "n_bg": int(k_bg_mat.shape[1]),
        "using_real_weights": bool(using_real_weights),
        "seed": int(seed),
        "hyperparams": {
            "beta": float(beta),
            "lam": float(lam),
            "mu": float(mu),
            "max_rel_fro": float(max_rel_fro),
            "prior_nullspace_weight": float(prior_nullspace_weight),
        },
        "cycles": cycle_reports,
        "final_retention_of_cycle1_pct": float(final_cycle["retention_of_cycle1_pct"]),
        "final_cumulative_all_skill_reduction": float(
            final_cycle["cumulative_all_skill_reduction"]
        ),
        "final_cumulative_bg_drift_ratio": float(final_cycle["cumulative_bg_drift_ratio"]),
        "final_cumulative_rel_fro": float(final_cycle["cumulative_rel_fro"]),
        "total_sleep_ms": float(total_sleep_ms),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``arcuate.platonic.sleep_consolidator``."""
    parser = argparse.ArgumentParser(description="Multi-Cycle Wake/Sleep Woodbury Consolidator")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run 3-cycle Wake/Sleep benchmark (loads real Layer-28 states if available).",
    )
    parser.add_argument(
        "--states-path",
        type=Path,
        default=None,
        help="Optional path to DuetaSpan Alpha states .pt file.",
    )
    parser.add_argument("--n-cycles", type=int, default=3, help="Number of Wake/Sleep cycles.")
    parser.add_argument(
        "--episodes-per-cycle", type=int, default=30, help="Wake episodes per cycle."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running the multi-cycle Wake/Sleep benchmark."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    if not args.benchmark:
        raise SystemExit("Pass --benchmark to run the 3-cycle Wake/Sleep consolidator benchmark.")

    report = run_multicycle_sleep_benchmark(
        n_cycles=args.n_cycles,
        episodes_per_cycle=args.episodes_per_cycle,
        seed=args.seed,
        states_path=args.states_path,
    )
    rendered = json.dumps(report, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


__all__ = [
    "DEFAULT_ALPHA_STATES_PATH",
    "VALID_EPISODE_TAGS",
    "WakeEpisode",
    "WakeSleepWoodburyConsolidator",
    "main",
    "parse_args",
    "run_multicycle_sleep_benchmark",
]


if __name__ == "__main__":
    raise SystemExit(main())
