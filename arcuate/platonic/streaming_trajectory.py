"""Streaming Clause-Rate Trajectory Neuralese for Sprint 8.

Projects per-clause 256-PC ``bfloat16`` (512-byte) brain keyframes with an
intra-turn velocity sharpening term ``z_k + lambda_v * (z_k - z_{k-1})`` through
a slot-isolated virtual prefix chart (``[1, 11, 2048]``) and streams consecutive
clauses through ``BetaExpressiveBackend`` configured with Optuna Trial #8
``B2-Optimal`` streaming parameters.

CLI:
    python -m arcuate.platonic.streaming_trajectory \\
        --out-dir results/sprint6_9 \\
        --slot-chart results/sprint6_9/slot_prefix_chart.pt [--mock]
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import soundfile as sf

from arcuate.backends.beta_expressive import (
    TARGET_SAMPLE_RATE,
    BetaExpressiveBackend,
    _concat_with_crossfade,
    _pin_gpu1_env,
    split_clauses,
)
from arcuate.bench.metrics import score_acoustics
from arcuate.platonic.brain_to_tts_bridge import (
    PCA_PACKET_RANK,
    TTS_HIDDEN_DIM,
    _compute_word_wer,
    _cosine_np,
    _fast_numpy_acoustics,
    _generate_mock_brain_states,
    _real_librosa_acoustics,
    _synthesize_mock_waveform,
)
from arcuate.platonic.procrustes import fit_centered_procrustes

logger = logging.getLogger(__name__)

DEFAULT_OUT_DIR = Path("results/sprint6_9")
DEFAULT_SLOT_CHART_PATH = DEFAULT_OUT_DIR / "slot_prefix_chart.pt"
DEFAULT_BRAIN_STATES_PATH = Path("results/sprint5_platonic/brain_qwen3_states.pt")
DEFAULT_BRAIN_MODEL_ID = "Qwen/Qwen3-1.7B"

NUM_PREFIX_SLOTS = 11
DEFAULT_LAMBDA_V = 0.45
DEFAULT_MAX_VELOCITY_NORM = 64.0
DEFAULT_VELOCITY_CLAMP = 16.0

B2_OPTIMAL_CONFIG: dict[str, Any] = {
    "first_packet_frames": 1,
    "packet_frames": 7,
    "min_first_clause_chars": 24,
    "crossfade_ms": 11.0,
}

TRANSITION_TYPES: tuple[str, ...] = (
    "calm->urgent",
    "sad->excited",
    "excited->whisper",
    "confident->hesitant_repair",
)

ARMS: tuple[str, ...] = (
    "flat_neutral",
    "static_turn_key",
    "shuffled_trajectory_control",
    "streaming_trajectory_512b",
    "oracle_clause_instruct",
)

# 5-D prosody deltas relative to neutral: (d_f0_hz, d_f0_iqr_hz, d_rms_db, d_dur_s, d_centroid_hz)
PIVOT_EMOTION_PROSODY: dict[str, tuple[float, float, float, float, float]] = {
    "calm": (-24.0, -8.0, -3.0, 0.30, -280.0),
    "urgent": (38.0, 12.0, 3.5, -0.32, 480.0),
    "sad": (-34.0, -10.0, -4.5, 0.42, -360.0),
    "excited": (55.0, 25.0, 4.0, -0.25, 560.0),
    "whisper": (-18.0, -12.0, -6.5, 0.35, -450.0),
    "confident": (20.0, 10.0, 3.0, -0.10, 340.0),
    "hesitant_repair": (-16.0, -7.0, -3.5, 0.28, -240.0),
    "neutral": (0.0, 0.0, 0.0, 0.0, 0.0),
}

CONTRAST_FEATURE_KEYS: tuple[str, ...] = (
    "delta_f0",
    "delta_rms",
    "delta_iqr",
    "delta_centroid",
)


def _make_pivot_case(
    idx: int,
    transition: str,
    emotion_1: str,
    emotion_2: str,
    clause_1: str,
    clause_2: str,
    brain_context_1: str,
    brain_context_2: str,
    oracle_instruct_1: str,
    oracle_instruct_2: str,
) -> dict[str, str]:
    """Construct a single normalized two-clause pivot benchmark entry."""
    slug = transition.replace("->", "_to_")
    return {
        "case_id": f"pivot_{idx:02d}_{slug}",
        "transition": transition,
        "emotion_1": emotion_1,
        "emotion_2": emotion_2,
        "clause_1": clause_1,
        "clause_2": clause_2,
        "full_text": f"{clause_1} {clause_2}",
        "brain_context_1": brain_context_1,
        "brain_context_2": brain_context_2,
        "oracle_instruct_1": oracle_instruct_1,
        "oracle_instruct_2": oracle_instruct_2,
    }


TWO_CLAUSE_PIVOT_CASES: tuple[dict[str, str], ...] = (
    # 4 x calm -> urgent
    _make_pivot_case(
        0,
        "calm->urgent",
        "calm",
        "urgent",
        "Check the eastern corridor sensors.",
        "Also review the lower valve chart.",
        "A technician performs a calm, routine morning walkthrough of the empty wing.",
        "Suddenly the pressure telemetry spikes past redline and you must alert the crew immediately.",
        "Speak gently in a calm, measured, reassuring tone.",
        "Speak crisply with alert energy, urgent focus, and brisk pace.",
    ),
    _make_pivot_case(
        1,
        "calm->urgent",
        "calm",
        "urgent",
        "Place the blue binder beside the terminal.",
        "Clear the main access lane before noon.",
        "You are calmly organizing everyday paperwork on a quiet afternoon desk.",
        "A dispatch chime sounds because an inbound unit needs the lane cleared right now.",
        "Speak calmly in a relaxed, steady, unhurried voice.",
        "Speak crisply with urgent intensity and brisk momentum.",
    ),
    _make_pivot_case(
        2,
        "calm->urgent",
        "calm",
        "urgent",
        "Read the summary on page fourteen.",
        "Switch the backup pump to manual mode.",
        "You are leisurely reviewing an operations manual during a peaceful shift.",
        "Smoke appears near the intake manifold and the backup pump must be engaged at once.",
        "Speak gently in a soothing, composed, unhurried tone.",
        "Speak rapidly and crisply with sharp, urgent focus.",
    ),
    _make_pivot_case(
        3,
        "calm->urgent",
        "calm",
        "urgent",
        "Lock the storage cabinet after inventory.",
        "Send the updated manifest to gate four.",
        "You are peacefully finishing routine end-of-day checklists with a colleague.",
        "Security calls to say the transport convoy departs in thirty seconds and needs the manifest immediately.",
        "Speak calmly in an even, tranquil, measured voice.",
        "Speak urgently with crisp, alert energy and brisk pace.",
    ),
    # 4 x sad -> excited
    _make_pivot_case(
        4,
        "sad->excited",
        "sad",
        "excited",
        "The old observatory closed last winter.",
        "The new telescope mirror arrived today.",
        "You reflect with deep sorrow and quiet disappointment on losing the historic dome.",
        "Suddenly you spot the delivery crate and realize the flagship mirror actually made it.",
        "Speak softly with low, subdued, sorrowful emotion and slow pace.",
        "Speak with lively enthusiasm, wide pitch range, and bright excited energy.",
    ),
    _make_pivot_case(
        5,
        "sad->excited",
        "sad",
        "excited",
        "Only two envelopes sat inside the mailbox.",
        "The grant committee approved the project.",
        "You feel heavy-hearted and discouraged after months of funding rejections.",
        "You open the second envelope and see your entire team won the multi-year fellowship.",
        "Speak gently with heavy, downcast sadness and quiet resignation.",
        "Speak with thrilled excitement, bright energy, and lively enthusiasm.",
    ),
    _make_pivot_case(
        6,
        "sad->excited",
        "sad",
        "excited",
        "Most seats in the auditorium remained empty.",
        "The full orchestra just walked onto the stage.",
        "You feel lonely and melancholy thinking the evening concert was canceled.",
        "The stage lights blaze on and the surprise philharmonic ensemble marches out for a premiere.",
        "Speak softly in a sad, subdued, wistful voice.",
        "Speak excitedly with bright vocal energy and joyful anticipation.",
    ),
    _make_pivot_case(
        7,
        "sad->excited",
        "sad",
        "excited",
        "Our wooden boat drifted back toward the pier.",
        "A pod of whales surfaced beside the harbor.",
        "You sigh in quiet grief and disappointment as the fogged-in voyage seems over.",
        "Massive spouts erupt ten yards away and you burst with thrilled amazement.",
        "Speak slowly with quiet sorrow and low, subdued tone.",
        "Speak with thrilled, lively excitement and radiant energy.",
    ),
    # 4 x excited -> whisper
    _make_pivot_case(
        8,
        "excited->whisper",
        "excited",
        "whisper",
        "Every lantern along the street just lit up.",
        "Someone is sleeping behind the curtain.",
        "You cheer aloud in thrilled celebration as the festival parade begins down the avenue.",
        "You step inside the nursery doorway and immediately drop to a tiny hush so the infant stays asleep.",
        "Speak with lively enthusiasm, bright vocal energy, and joyful excitement.",
        "Speak in a very soft, quiet, hushed whisper.",
    ),
    _make_pivot_case(
        9,
        "excited->whisper",
        "excited",
        "whisper",
        "We found the hidden staircase behind the shelf.",
        "Footsteps are crossing the marble hallway.",
        "You beam with exhilarating triumph upon discovering the secret passage.",
        "A guard's shadow sweeps under the door and you freeze, whispering barely above breath.",
        "Speak excitedly with bright, animated vocal energy.",
        "Speak in a quiet, secretive, hushed whisper.",
    ),
    _make_pivot_case(
        10,
        "excited->whisper",
        "excited",
        "whisper",
        "The championship trophy sits on the table.",
        "Leave the spare cable beside the microphone.",
        "You burst into celebratory excitement right after winning the final match.",
        "The broadcast engineer points at the live hot mic in the quiet booth and signals total hush.",
        "Speak with buoyant, energetic excitement and wide inflection.",
        "Speak in a soft, low, intimate whisper.",
    ),
    _make_pivot_case(
        11,
        "excited->whisper",
        "excited",
        "whisper",
        "The comet trail crossed the northern ridge.",
        "The nocturnal owl perched above the branch.",
        "You exclaim with awe and bright excitement at the blazing meteor shower overhead.",
        "A rare owl lands three feet away in the dark pines and you whisper so it does not startle.",
        "Speak with lively, bright excitement and enthusiastic energy.",
        "Speak in a gentle, quiet, hushed whisper.",
    ),
    # 4 x confident -> hesitant_repair
    _make_pivot_case(
        12,
        "confident->hesitant_repair",
        "confident",
        "hesitant_repair",
        "The eastern bridge carries forty tons easily.",
        "Check the second column on that datasheet.",
        "You state an engineering specification with crisp, unshakeable authority and certainty.",
        "Mid-sentence you catch an unfamiliar footnote and pause tentatively, doubting the units.",
        "Speak in a steady, confident, authoritative, assured tone.",
        "Speak tentatively with hesitant uncertainty and self-correcting caution.",
    ),
    _make_pivot_case(
        13,
        "confident->hesitant_repair",
        "confident",
        "hesitant_repair",
        "Flight twelve departs from concourse bravo.",
        "Look at the updated gate display board.",
        "You answer a traveler briskly with complete, assured confidence in the schedule.",
        "You glance up and notice a flashing revision notice, trailing off hesitantly to double-check.",
        "Speak firmly with crisp, confident, authoritative clarity.",
        "Speak cautiously in a hesitant, uncertain, self-repairing tone.",
    ),
    _make_pivot_case(
        14,
        "confident->hesitant_repair",
        "confident",
        "hesitant_repair",
        "The archive folder contains all twelve receipts.",
        "Count the yellow slips inside the sleeve.",
        "You brief the auditor decisively with strong, self-assured certainty.",
        "You open the sleeve and realize several slips look missing, wavering hesitantly mid-thought.",
        "Speak decisively with steady, confident, composed authority.",
        "Speak softly with hesitant, tentative self-correction and uncertainty.",
    ),
    _make_pivot_case(
        15,
        "confident->hesitant_repair",
        "confident",
        "hesitant_repair",
        "Our server cluster handles eight hundred requests.",
        "Verify the memory ceiling before the rollout.",
        "You present capacity numbers with bold, commanding executive confidence.",
        "You suddenly remember last week's patch and soften into a hesitant, second-guessing caveat.",
        "Speak with steady, assured, confident vocal authority.",
        "Speak tentatively with hesitant, uncertain, self-checking inflection.",
    ),
)


@dataclass
class LocalSlotPrefixChart:
    """Fallback affine slot-isolated chart mapping keys into ``[1, n_slots, hidden_dim]``."""

    mu_in: Any
    mu_slots: Any
    weights: Any  # [n_slots, in_dim, hidden_dim]
    n_slots: int = NUM_PREFIX_SLOTS
    hidden_dim: int = TTS_HIDDEN_DIM
    emotion_centroids: dict[str, Any] | None = None

    @property
    def in_dim(self) -> int:
        return int(self.weights.shape[1])

    def project(self, key: Any) -> Any:
        """Project a ``[in_dim]`` or ``[B, in_dim]`` vector into ``[B, n_slots, hidden_dim]``."""
        import torch

        t = torch.as_tensor(key, dtype=torch.float32)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        centered = t.cpu() - self.mu_in
        out = self.mu_slots.unsqueeze(0) + torch.einsum("bi,sid->bsd", centered, self.weights)
        return out.contiguous()

    @classmethod
    def fit_from_pairs(
        cls,
        inputs: Any,
        slot_targets: Any,
        labels: Sequence[str] | None = None,
        ridge: float = 1e-2,
    ) -> LocalSlotPrefixChart:
        """Fit per-slot centered ridge projections ``inputs -> slot_targets``."""
        import torch

        x = torch.as_tensor(inputs, dtype=torch.float64).cpu()
        y = torch.as_tensor(slot_targets, dtype=torch.float64).cpu()
        if x.ndim != 2 or y.ndim != 3 or x.shape[0] != y.shape[0]:
            raise ValueError(f"Expected [N, D] and [N, S, H], got {tuple(x.shape)} and {tuple(y.shape)}")

        n_samples, in_dim = x.shape
        _, n_slots, hidden_dim = y.shape
        mu_in = x.mean(dim=0)
        mu_slots = y.mean(dim=0)
        xc = x - mu_in

        reg = ridge * max(1.0, float((xc * xc).sum() / max(1, n_samples * in_dim)))
        gram = xc.T @ xc + reg * torch.eye(in_dim, dtype=torch.float64)
        gram_inv_xt = torch.linalg.solve(gram, xc.T)  # [in_dim, N]

        weights = torch.zeros((n_slots, in_dim, hidden_dim), dtype=torch.float32)
        for s_idx in range(n_slots):
            yc_s = y[:, s_idx, :] - mu_slots[s_idx]
            weights[s_idx] = (gram_inv_xt @ yc_s).to(dtype=torch.float32)

        chart = cls(
            mu_in=mu_in.to(dtype=torch.float32),
            mu_slots=mu_slots.to(dtype=torch.float32),
            weights=weights,
            n_slots=n_slots,
            hidden_dim=hidden_dim,
        )
        if labels is not None:
            centroids: dict[str, Any] = {}
            preds = chart.project(x.float())
            for lbl in sorted(set(labels)):
                idxs = [i for i, item in enumerate(labels) if item == lbl]
                centroids[lbl] = preds[idxs].mean(dim=0, keepdim=True)
            chart.emotion_centroids = centroids
        return chart


def _normalize_prefix_tensor(prefix: Any, n_slots: int = NUM_PREFIX_SLOTS, hidden_dim: int = TTS_HIDDEN_DIM) -> Any:
    """Normalize chart output to shape ``[1, n_slots, hidden_dim]`` float32 tensor."""
    import torch

    tensor = torch.as_tensor(prefix, dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3 or tensor.shape[1] != n_slots or tensor.shape[2] != hidden_dim:
        raise ValueError(
            f"Expected prefix shape [B, {n_slots}, {hidden_dim}], got {tuple(tensor.shape)}"
        )
    return tensor.contiguous()


def _try_load_external_slot_chart(slot_chart_path: Path | None) -> Any | None:
    """Dynamically load ``slot_prefix_chart.pt`` via Worker 1's module if available."""
    if slot_chart_path is None or not slot_chart_path.is_file():
        return None
    try:
        from arcuate.platonic import slot_isolated_tts  # type: ignore[import-not-found]

        loader = getattr(slot_isolated_tts, "load_slot_prefix_chart", None)
        if callable(loader):
            return loader(slot_chart_path)
        chart_cls = getattr(slot_isolated_tts, "SlotIsolatedPrefixChart", None)
        if chart_cls is not None and hasattr(chart_cls, "load"):
            return chart_cls.load(slot_chart_path)
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("Falling back from slot_isolated_tts loader due to error: %s", exc)

    import torch

    payload = torch.load(slot_chart_path, map_location="cpu", weights_only=False)
    if isinstance(payload, LocalSlotPrefixChart) or hasattr(payload, "project") or hasattr(payload, "predict"):
        return payload
    if isinstance(payload, Mapping) and {"mu_in", "mu_slots", "weights"}.issubset(payload.keys()):
        return LocalSlotPrefixChart(
            mu_in=torch.as_tensor(payload["mu_in"], dtype=torch.float32),
            mu_slots=torch.as_tensor(payload["mu_slots"], dtype=torch.float32),
            weights=torch.as_tensor(payload["weights"], dtype=torch.float32),
            emotion_centroids=payload.get("emotion_centroids"),
        )
    return payload


def _invoke_slot_chart(chart: Any, key_256: Any, recon_2048: Any | None = None) -> Any:
    """Duck-typed projection through an external or local ``SlotIsolatedPrefixChart``."""
    import torch

    if isinstance(chart, Mapping) and "slot_maps" in chart:
        # Support dict of per-slot Procrustes maps if serialized directly.
        slot_maps = chart["slot_maps"]
        inp = recon_2048 if recon_2048 is not None else key_256
        x = torch.as_tensor(inp, dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        cols = [m.transform(x).squeeze(0) for m in slot_maps]
        return _normalize_prefix_tensor(torch.stack(cols, dim=0).unsqueeze(0))

    method_names = (
        "project_key_to_prefix",
        "predict_prefix",
        "project",
        "map_to_prefix",
        "predict",
        "encode_to_prefix",
        "transform",
        "forward",
        "__call__",
    )
    candidates: list[Any] = []
    expected_dim = getattr(chart, "in_dim", None) or getattr(chart, "input_dim", None) or getattr(chart, "rank", None)
    k_tensor = torch.as_tensor(key_256, dtype=torch.float32)
    if k_tensor.ndim == 1:
        k_tensor = k_tensor.unsqueeze(0)
    r_tensor = None
    if recon_2048 is not None:
        r_tensor = torch.as_tensor(recon_2048, dtype=torch.float32)
        if r_tensor.ndim == 1:
            r_tensor = r_tensor.unsqueeze(0)

    if expected_dim == TTS_HIDDEN_DIM and r_tensor is not None:
        candidates = [r_tensor, k_tensor]
    elif hasattr(chart, "slot_maps_full") and r_tensor is not None:
        candidates = [r_tensor, k_tensor]
    elif expected_dim == PCA_PACKET_RANK:
        candidates = [k_tensor, r_tensor] if r_tensor is not None else [k_tensor]
    else:
        candidates = [k_tensor, r_tensor] if r_tensor is not None else [k_tensor]

    last_err: Exception | None = None
    for name in method_names:
        fn = getattr(chart, name, None)
        if not callable(fn):
            continue
        for cand in candidates:
            try:
                out = fn(cand)
                return _normalize_prefix_tensor(out)
            except Exception as exc:
                last_err = exc
                continue
    if last_err is not None:
        raise RuntimeError(f"Failed to invoke slot prefix chart ({type(chart).__name__}): {last_err}") from last_err
    raise TypeError(f"Unsupported slot prefix chart object: {type(chart).__name__}")


def _orthonormal_256_basis(x_centered: Any, rank: int = PCA_PACKET_RANK, seed: int = 42) -> Any:
    """Build an orthonormal ``[D, rank]`` PCA basis, extending cleanly when ``N < rank``."""
    import torch

    x64 = x_centered.detach().cpu().to(dtype=torch.float64)
    _, d_in = x64.shape
    eff_rank = min(rank, d_in)
    _, _, vh = torch.linalg.svd(x64, full_matrices=False)
    top_k = min(eff_rank, int(vh.shape[0]))
    basis = vh[:top_k, :].T.contiguous()
    if top_k < eff_rank:
        gen = torch.Generator().manual_seed(seed + 907)
        extra = torch.randn((d_in, eff_rank - top_k), generator=gen, dtype=torch.float64)
        extra = extra - basis @ (basis.T @ extra)
        q_extra, _ = torch.linalg.qr(extra, mode="reduced")
        # Re-orthogonalize once for numerical precision.
        q_extra = q_extra - basis @ (basis.T @ q_extra)
        q_extra, _ = torch.linalg.qr(q_extra, mode="reduced")
        basis = torch.cat([basis, q_extra[:, : eff_rank - top_k]], dim=1)
    return basis.to(dtype=torch.float32).contiguous()


class VelocityTrajectoryMapper:
    """Clause-rate 512-B ``bf16`` trajectory encoder with intra-turn velocity sharpening.

    Encodes each clause brain state into a 256-PC ``bfloat16`` wire packet
    (``512 bytes``), computes ``z_k + lambda_v * (z_k - z_{k-1})`` with clean
    norm and elementwise clamping, and projects each keyframe through a
    ``SlotIsolatedPrefixChart`` into ``[1, 11, 2048]`` virtual prefix embeddings.
    """

    def __init__(
        self,
        mu_brain: Any,
        pca_basis: Any,
        slot_chart: Any,
        lambda_v: float = DEFAULT_LAMBDA_V,
        max_velocity_norm: float | None = DEFAULT_MAX_VELOCITY_NORM,
        velocity_clamp: float | None = DEFAULT_VELOCITY_CLAMP,
        packet_rank: int = PCA_PACKET_RANK,
    ) -> None:
        import torch

        if lambda_v < 0.0:
            raise ValueError(f"lambda_v must be non-negative, got {lambda_v}")
        self.mu_brain = torch.as_tensor(mu_brain, dtype=torch.float32).cpu().reshape(-1)
        self.pca_basis = torch.as_tensor(pca_basis, dtype=torch.float32).cpu()
        self.slot_chart = slot_chart
        self.lambda_v = float(lambda_v)
        self.max_velocity_norm = max_velocity_norm
        self.velocity_clamp = velocity_clamp
        self.packet_rank = int(packet_rank)
        self.packet_bytes = self.packet_rank * 2

        if self.pca_basis.ndim != 2 or self.pca_basis.shape[0] != self.mu_brain.numel():
            raise ValueError(
                f"Expected pca_basis shape [{self.mu_brain.numel()}, {self.packet_rank}], got {tuple(self.pca_basis.shape)}"
            )
        if self.pca_basis.shape[1] != self.packet_rank:
            raise ValueError(
                f"Expected pca_basis rank {self.packet_rank}, got {self.pca_basis.shape[1]}"
            )

    @classmethod
    def from_brain_states(
        cls,
        anchor_states: Any,
        slot_chart: Any | None = None,
        anchor_emotions: Sequence[str] | None = None,
        lambda_v: float = DEFAULT_LAMBDA_V,
        seed: int = 42,
    ) -> VelocityTrajectoryMapper:
        """Fit a 256-PC basis (and fallback ``LocalSlotPrefixChart`` if needed) from anchors."""
        import torch

        anchors_t = torch.as_tensor(anchor_states, dtype=torch.float32).cpu()
        if anchors_t.ndim == 3:
            chart_layer = getattr(slot_chart, "layer_brain", None)
            if chart_layer is not None and 0 <= int(chart_layer) < int(anchors_t.shape[1]):
                x = anchors_t[:, int(chart_layer), :]
            else:
                mid = anchors_t.shape[1] // 2
                lo = max(0, mid - 2)
                hi = min(anchors_t.shape[1], mid + 3)
                x = anchors_t[:, lo:hi, :].mean(dim=1)
        elif anchors_t.ndim == 2:
            x = anchors_t
        else:
            raise ValueError(f"Expected 2D or 3D anchor_states, got {tuple(anchors_t.shape)}")

        mu_brain = x.mean(dim=0)
        pca_basis = _orthonormal_256_basis(x - mu_brain, rank=PCA_PACKET_RANK, seed=seed)

        if slot_chart is None:
            z_anchors = (x - mu_brain) @ pca_basis
            slot_targets = _build_mock_slot_targets(
                n_samples=int(x.shape[0]),
                emotions=anchor_emotions or ["neutral"] * int(x.shape[0]),
                seed=seed,
            )
            slot_chart = LocalSlotPrefixChart.fit_from_pairs(
                inputs=z_anchors,
                slot_targets=slot_targets,
                labels=anchor_emotions,
            )

        return cls(
            mu_brain=mu_brain,
            pca_basis=pca_basis,
            slot_chart=slot_chart,
            lambda_v=lambda_v,
        )

    def encode_key_512b(self, brain_state: Any) -> Any:
        """Project brain hidden state(s) into a ``256``-PC ``bfloat16`` wire packet (``512`` B)."""
        import torch

        x = torch.as_tensor(brain_state, dtype=torch.float32).cpu()
        squeeze = x.ndim == 1
        if squeeze:
            x = x.unsqueeze(0)
        if x.shape[-1] == self.packet_rank and x.shape[-1] != self.mu_brain.numel():
            coords = x
        else:
            coords = (x - self.mu_brain) @ self.pca_basis
        packet = coords.to(dtype=torch.bfloat16).contiguous()
        return packet.squeeze(0) if squeeze else packet

    def decode_key_512b(self, packet_bf16: Any) -> Any:
        """Decode ``256``-PC ``bfloat16`` packet to ``float32`` coordinates."""
        import torch

        pkt = torch.as_tensor(packet_bf16).cpu()
        if pkt.dtype != torch.bfloat16:
            pkt = pkt.to(dtype=torch.bfloat16)
        return pkt.to(dtype=torch.float32).contiguous()

    def reconstruct_brain_state(self, z_coords: Any) -> Any:
        """Reconstruct approximate ``2048-D`` brain state from ``256``-PC coordinates."""
        import torch

        z = torch.as_tensor(z_coords, dtype=torch.float32).cpu()
        return (self.mu_brain + z @ self.pca_basis.T).contiguous()

    def sharpen_key(
        self,
        z_k: Any,
        z_prev: Any | None = None,
        lambda_v: float | None = None,
    ) -> Any:
        """Apply clamped intra-turn velocity sharpening ``z_k + lambda_v * (z_k - z_{k-1})``."""
        import torch

        curr = torch.as_tensor(z_k, dtype=torch.float32).cpu()
        if z_prev is None:
            return curr.clone()

        prev = torch.as_tensor(z_prev, dtype=torch.float32).cpu()
        gain = self.lambda_v if lambda_v is None else float(lambda_v)
        vel = gain * (curr - prev)

        if self.max_velocity_norm is not None and self.max_velocity_norm > 0.0:
            norm = float(torch.linalg.norm(vel).item())
            if norm > self.max_velocity_norm:
                vel = vel * (float(self.max_velocity_norm) / max(norm, 1e-12))

        if self.velocity_clamp is not None and self.velocity_clamp > 0.0:
            vel = torch.clamp(vel, -float(self.velocity_clamp), float(self.velocity_clamp))

        return (curr + vel).contiguous()

    def project_key_to_prefix(self, z_key: Any) -> Any:
        """Project a ``256``-PC key (or ``512``-B ``bf16`` packet) to ``[1, 11, 2048]``."""
        z_f32 = self.decode_key_512b(z_key) if getattr(z_key, "dtype", None) == _torch_bfloat16() else z_key
        recon = self.reconstruct_brain_state(z_f32)
        return _invoke_slot_chart(self.slot_chart, z_f32, recon_2048=recon)

    def map_clause_trajectory(
        self,
        clause_brain_states: Sequence[Any],
        velocity_boost: bool = True,
    ) -> list[dict[str, Any]]:
        """Stream-encode a sequence of clause brain states into 512-B packets & prefixes."""
        outputs: list[dict[str, Any]] = []
        z_prev: Any | None = None
        for idx, h_k in enumerate(clause_brain_states):
            pkt_static = self.encode_key_512b(h_k)
            z_static = self.decode_key_512b(pkt_static)
            if idx == 0 or not velocity_boost:
                z_eff = z_static
            else:
                z_eff = self.sharpen_key(z_static, z_prev)
            pkt_eff = z_eff.to(dtype=_torch_bfloat16()).contiguous()
            z_wire = self.decode_key_512b(pkt_eff)
            prefix_embeds = self.project_key_to_prefix(z_wire)
            nbytes = int(pkt_eff.numel() * pkt_eff.element_size())
            outputs.append(
                {
                    "clause_idx": idx,
                    "packet_bf16": pkt_eff,
                    "packet_bytes": nbytes,
                    "z_static": z_static,
                    "z_sharpened": z_wire,
                    "prefix_embeds": prefix_embeds,
                }
            )
            z_prev = z_static
        return outputs


def _torch_bfloat16() -> Any:
    import torch

    return torch.bfloat16


def _build_mock_slot_targets(
    n_samples: int,
    emotions: Sequence[str],
    seed: int = 42,
    n_slots: int = NUM_PREFIX_SLOTS,
    hidden_dim: int = TTS_HIDDEN_DIM,
) -> Any:
    """Synthesize deterministic `[N, 11, 2048]` slot embeddings correlated with emotion."""
    import torch

    rng = np.random.default_rng(seed + 701)
    all_emos = sorted(set(list(PIVOT_EMOTION_PROSODY.keys()) + list(emotions)))
    emo_to_idx = {e: i for i, e in enumerate(all_emos)}
    q_slot, _ = np.linalg.qr(rng.standard_normal((hidden_dim, len(all_emos) * n_slots)))

    base = rng.normal(0.0, 0.05, size=(1, n_slots, hidden_dim)).astype(np.float32)
    out = np.repeat(base, n_samples, axis=0)
    for row_idx in range(n_samples):
        e_idx = emo_to_idx[emotions[row_idx]]
        for s_idx in range(n_slots):
            col = e_idx * n_slots + s_idx
            out[row_idx, s_idx, :] += 0.65 * q_slot[:, col].astype(np.float32)
    return torch.from_numpy(out)


def _generate_mock_pivot_brain_states(
    anchor_states: Any,
    anchors: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> tuple[Any, Any]:
    """Generate paired Clause-1 / Clause-2 brain states aligned with anchor emotion geometry."""
    import torch

    x_anchors = torch.as_tensor(anchor_states, dtype=torch.float32).cpu()
    if x_anchors.ndim == 3:
        mid = x_anchors.shape[1] // 2
        x_mid = x_anchors[:, max(0, mid - 2) : min(x_anchors.shape[1], mid + 3), :].mean(dim=1)
    else:
        x_mid = x_anchors

    mu = x_mid.mean(dim=0)
    xc = x_mid - mu

    # Derive orthogonal emotion prototypes from existing anchor clusters + clean deterministic extras.
    emo_groups: dict[str, list[int]] = {}
    for idx, item in enumerate(anchors):
        emo = str(item.get("emotion", "neutral")).lower()
        emo_groups.setdefault(emo, []).append(idx)

    proto_by_emo: dict[str, Any] = {}
    for emo, idxs in emo_groups.items():
        proto_by_emo[emo] = xc[idxs].mean(dim=0)

    # Map pivot emotions cleanly onto distinct directions inside the anchor PCA span.
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    basis = vh[: min(32, vh.shape[0]), :]  # [r, D]

    def _get_emo_vec(emo: str) -> Any:
        if emo in proto_by_emo:
            return proto_by_emo[emo]
        if emo == "whisper":
            return -0.7 * proto_by_emo.get("excited", basis[0]) + 0.6 * proto_by_emo.get("sad", basis[1])
        if emo == "confident":
            return 0.8 * proto_by_emo.get("urgent", basis[2]) - 0.4 * proto_by_emo.get("sad", basis[3])
        if emo == "hesitant_repair":
            return -0.6 * proto_by_emo.get("urgent", basis[2]) + 0.7 * proto_by_emo.get("calm", basis[4])
        return torch.zeros_like(mu)

    rng = np.random.default_rng(seed + 131)
    n_cases = len(TWO_CLAUSE_PIVOT_CASES)
    dim = int(mu.numel())
    c1_states = torch.zeros((n_cases, dim), dtype=torch.float32)
    c2_states = torch.zeros((n_cases, dim), dtype=torch.float32)
    for i, case in enumerate(TWO_CLAUSE_PIVOT_CASES):
        noise1 = torch.from_numpy(rng.normal(0.0, 0.04, size=dim).astype(np.float32))
        noise2 = torch.from_numpy(rng.normal(0.0, 0.04, size=dim).astype(np.float32))
        c1_states[i] = mu + _get_emo_vec(case["emotion_1"]) + noise1
        c2_states[i] = mu + _get_emo_vec(case["emotion_2"]) + noise2
    return c1_states, c2_states


def _extract_real_pivot_brain_states(
    out_root: Path,
    brain_states_path: Path | None,
    mem_fraction: float,
    target_layer_override: int | None = None,
) -> tuple[Any, Any, Any, list[str]]:
    """Load anchor states and extract/load real Qwen3-1.7B Brain states for pivot clauses."""
    _pin_gpu1_env()
    import torch

    from arcuate.gpu_guard import enforce_gpu1

    cache_path = out_root / "pivot_brain_states.pt"
    if brain_states_path is not None and brain_states_path.is_file():
        payload = torch.load(brain_states_path, map_location="cpu", weights_only=False)
        anchor_states = torch.as_tensor(payload["anchor_states"], dtype=torch.float32).cpu()
        anchor_emotions = [str(a.get("emotion", "neutral")) for a in payload.get("anchors", [])]
    else:
        raise FileNotFoundError(
            f"Real mode requires --brain-states pointing to brain_qwen3_states.pt; missing: {brain_states_path}"
        )

    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        return (
            torch.as_tensor(cached["clause_1_states"], dtype=torch.float32).cpu(),
            torch.as_tensor(cached["clause_2_states"], dtype=torch.float32).cpu(),
            anchor_states,
            anchor_emotions,
        )

    enforce_gpu1(mem_fraction)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BRAIN_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_BRAIN_MODEL_ID,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.eval()

    target_layer = (
        int(target_layer_override)
        if target_layer_override is not None
        else (int(anchor_states.shape[1] // 2) if anchor_states.ndim == 3 else 14)
    )
    c1_list: list[torch.Tensor] = []
    c2_list: list[torch.Tensor] = []

    def _encode_ctx(ctx_prompt: str, clause_text: str) -> torch.Tensor:
        prompt = f"Context: {ctx_prompt}\nSpoken clause: {clause_text}"
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        layer_idx = min(target_layer, len(out.hidden_states) - 1)
        return out.hidden_states[layer_idx][0, -1, :].detach().float().cpu()

    try:
        for case in TWO_CLAUSE_PIVOT_CASES:
            c1_list.append(_encode_ctx(case["brain_context_1"], case["clause_1"]))
            c2_list.append(_encode_ctx(case["brain_context_2"], case["clause_2"]))
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    c1_states = torch.stack(c1_list, dim=0)
    c2_states = torch.stack(c2_list, dim=0)
    torch.save({"clause_1_states": c1_states, "clause_2_states": c2_states}, cache_path)
    return c1_states, c2_states, anchor_states, anchor_emotions


def _decode_prefix_to_mock_prosody(
    prefix_embeds: Any,
    emotion_centroids: Mapping[str, Any],
) -> np.ndarray:
    """Decode ``[1, 11, 2048]`` virtual prefix into 5-D prosody delta for CPU mock mode."""
    import torch

    if not emotion_centroids:
        return np.zeros(5, dtype=np.float32)

    p = torch.as_tensor(prefix_embeds, dtype=torch.float64).cpu().reshape(-1)
    emos = sorted(emotion_centroids.keys())
    c_vecs = torch.stack(
        [torch.as_tensor(emotion_centroids[e], dtype=torch.float64).cpu().reshape(-1) for e in emos],
        dim=0,
    )
    mu = c_vecs.mean(dim=0)
    p_c = p - mu
    c_c = c_vecs - mu

    p_norm = float(torch.linalg.norm(p_c).item())
    c_norms = torch.linalg.norm(c_c, dim=-1)
    if p_norm < 1e-9:
        return np.zeros(5, dtype=np.float32)

    cos_sims = (c_c @ p_c) / (c_norms * p_norm + 1e-9)
    weights = torch.softmax(cos_sims * 10.0, dim=0).numpy()
    mean_c_norm = float(c_norms.mean().item())
    mag_scale = float(np.clip(p_norm / max(mean_c_norm, 1e-6), 0.5, 1.6))

    delta = np.zeros(5, dtype=np.float32)
    for w, emo in zip(weights, emos):
        base = np.array(PIVOT_EMOTION_PROSODY.get(emo, PIVOT_EMOTION_PROSODY["neutral"]), dtype=np.float32)
        delta += float(w) * base
    return delta * mag_scale


def _synthesize_clause_with_backend(
    backend: Any,
    clause_text: str,
    instruct: str = "",
    prefix_embeds: Any | None = None,
) -> tuple[np.ndarray, float, float]:
    """Synthesize a single clause on GPU 1 using duck-typed prefix injection."""
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    ttfa_holder: list[float] = []

    def _on_chunk(chunk: np.ndarray) -> None:
        if not ttfa_holder:
            ttfa_holder.append((time.perf_counter() - t0) * 1000.0)
        chunks.append(np.asarray(chunk, dtype=np.float32))

    has_prefix_setter = hasattr(backend, "set_active_platonic_prefix")
    injector_ctx: Any = None
    if has_prefix_setter:
        backend.set_active_platonic_prefix(prefix_embeds)
    elif prefix_embeds is not None:
        try:
            from arcuate.platonic.slot_isolated_tts import VirtualPrefixInjector  # type: ignore[import-not-found]

            injector_ctx = VirtualPrefixInjector(getattr(backend, "_tts", backend), prefix_embeds)
        except ImportError:
            injector_ctx = None

    try:
        if injector_ctx is not None:
            with injector_ctx:
                pcm, ttfa_ms, elapsed_ms = _run_backend_clause(
                    backend, clause_text, instruct, _on_chunk, chunks, ttfa_holder, t0
                )
        else:
            pcm, ttfa_ms, elapsed_ms = _run_backend_clause(
                backend, clause_text, instruct, _on_chunk, chunks, ttfa_holder, t0
            )
    finally:
        if has_prefix_setter:
            backend.set_active_platonic_prefix(None)

    return pcm, ttfa_ms, elapsed_ms


def _run_backend_clause(
    backend: Any,
    clause_text: str,
    instruct: str,
    on_chunk: Any,
    chunks: list[np.ndarray],
    ttfa_holder: list[float],
    t0: float,
) -> tuple[np.ndarray, float, float]:
    """Execute one clause through ``BetaExpressiveBackend`` streaming or clause fallback."""
    if getattr(backend, "streaming", False) and backend._supports_packet_streaming():
        info = backend._stream_custom_voice_packets(
            text=clause_text,
            speaker=backend.speaker,
            language=backend.language,
            instruct=instruct,
            on_pcm_chunk=on_chunk,
        )
        pcm = np.concatenate(chunks, axis=0).astype(np.float32, copy=False) if chunks else np.zeros(0, dtype=np.float32)
        ttfa_ms = float(info.get("ttfa_ms", ttfa_holder[0] if ttfa_holder else (time.perf_counter() - t0) * 1000.0))
        elapsed_ms = float(info.get("elapsed_ms", (time.perf_counter() - t0) * 1000.0))
        return pcm, ttfa_ms, elapsed_ms

    pcm, elapsed_ms = backend._synthesize_clause(clause_text, instruct)
    return pcm, float(elapsed_ms), float(elapsed_ms)


def _score_clause_pcm(
    pcm: np.ndarray,
    tmp_dir: Path,
    tag: str,
    mock: bool,
) -> dict[str, float]:
    """Score per-clause acoustic features using fast numpy (mock) or librosa (real)."""
    tmp_wav = tmp_dir / f"{tag}.wav"
    sf.write(str(tmp_wav), pcm, TARGET_SAMPLE_RATE, subtype="PCM_16")
    return _fast_numpy_acoustics(tmp_wav) if mock else _real_librosa_acoustics(tmp_wav)


def _stitch_clauses(pcm_c1: np.ndarray, pcm_c2: np.ndarray, crossfade_ms: float) -> tuple[np.ndarray, float]:
    """Crossfade Clause 1 and Clause 2 at ``crossfade_ms`` and return ``(pcm, boundary_sec)``."""
    fade_samples = max(0, int(round(float(crossfade_ms) * TARGET_SAMPLE_RATE / 1000.0)))
    ov = min(fade_samples, pcm_c1.size // 4, pcm_c2.size // 4) if fade_samples > 1 else 0
    if ov <= 1:
        ov = 0
    boundary_samples = max(0, pcm_c1.size - ov // 2)
    boundary_sec = float(boundary_samples) / float(TARGET_SAMPLE_RATE)
    stitched = _concat_with_crossfade([pcm_c1, pcm_c2], fade_samples=fade_samples)
    return stitched, boundary_sec


def _compute_trajectory_metrics(per_arm_rows: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], list[float]]:
    """Compute Intra-Turn Prosodic Contrast Cosine, Pivot Flip Accuracy, Seam Jerk, TTFA, WER."""
    n_cases = len(TWO_CLAUSE_PIVOT_CASES)
    delta_by_arm: dict[str, np.ndarray] = {}
    for arm, rows in per_arm_rows.items():
        delta_by_arm[arm] = np.array(
            [[float(row[k]) for k in CONTRAST_FEATURE_KEYS] for row in rows],
            dtype=np.float64,
        )

    oracle_mat = delta_by_arm["oracle_clause_instruct"]
    shuf_mat = delta_by_arm["shuffled_trajectory_control"]
    std_oracle = np.maximum(np.std(oracle_mat, axis=0), 1e-6)

    oracle_norm = oracle_mat / std_oracle
    shuf_norm = shuf_mat / std_oracle

    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = per_arm_rows[arm]
        arm_norm = delta_by_arm[arm] / std_oracle

        cos_list: list[float] = []
        flips = 0
        for i in range(n_cases):
            c_arm = _cosine_np(arm_norm[i], oracle_norm[i])
            c_shuf = _cosine_np(shuf_norm[i], oracle_norm[i])
            cos_list.append(c_arm)
            if c_arm > c_shuf and c_arm > 0.0:
                flips += 1

        by_transition: dict[str, dict[str, float]] = {}
        for trans in TRANSITION_TYPES:
            idxs = [i for i, c in enumerate(TWO_CLAUSE_PIVOT_CASES) if c["transition"] == trans]
            t_flips = sum(
                1
                for i in idxs
                if _cosine_np(arm_norm[i], oracle_norm[i]) > _cosine_np(shuf_norm[i], oracle_norm[i])
                and _cosine_np(arm_norm[i], oracle_norm[i]) > 0.0
            )
            by_transition[trans] = {
                "n_cases": float(len(idxs)),
                "contrast_cosine_mean": float(np.mean([cos_list[i] for i in idxs])),
                "pivot_flip_accuracy_pct": float(100.0 * t_flips / max(1, len(idxs))),
                "delta_f0_mean": float(np.mean([rows[i]["delta_f0"] for i in idxs])),
                "delta_rms_mean": float(np.mean([rows[i]["delta_rms"] for i in idxs])),
                "delta_iqr_mean": float(np.mean([rows[i]["delta_iqr"] for i in idxs])),
                "delta_centroid_mean": float(np.mean([rows[i]["delta_centroid"] for i in idxs])),
            }

        flip_pct = 0.0 if arm in ("flat_neutral", "shuffled_trajectory_control") else float(100.0 * flips / max(1, n_cases))
        arm_summary[arm] = {
            "n_cases": n_cases,
            "intra_turn_contrast_cosine": 0.0 if arm == "flat_neutral" else float(np.mean(cos_list)),
            "pivot_flip_accuracy_pct": flip_pct,
            "ttfa_ms_mean": float(np.mean([r["ttfa_ms"] for r in rows])),
            "boundary_seam_jerk_mean": float(np.mean([r["boundary_seam_jerk"] for r in rows])),
            "wer_mean": float(np.mean([r["wer_vs_text"] for r in rows])),
            "delta_f0_abs_mean": float(np.mean([abs(r["delta_f0"]) for r in rows])),
            "delta_rms_abs_mean": float(np.mean([abs(r["delta_rms"]) for r in rows])),
            "delta_iqr_abs_mean": float(np.mean([abs(r["delta_iqr"]) for r in rows])),
            "delta_centroid_abs_mean": float(np.mean([abs(r["delta_centroid"]) for r in rows])),
            "by_transition": by_transition,
            "cases": rows,
        }

    return arm_summary, [float(v) for v in std_oracle]


def run_sprint8_trajectory_eval(
    out_dir: str | Path,
    slot_chart_path: str | Path | None = None,
    brain_states_path: str | Path | None = None,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
) -> dict[str, Any]:
    """Run Sprint 8 streaming clause-rate trajectory evaluation across 5 arms (80 WAVs)."""
    if not mock:
        _pin_gpu1_env()
    import torch

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wavs_root = out_root / "wavs_sprint8_traj"

    # 1. Configure BetaExpressiveBackend with Trial #8 B2-Optimal config (warm_stall_bank=False).
    backend = BetaExpressiveBackend(
        mem_fraction=mem_fraction,
        enable_turn_ears=False,
        streaming=True,
        first_packet_frames=B2_OPTIMAL_CONFIG["first_packet_frames"],
        packet_frames=B2_OPTIMAL_CONFIG["packet_frames"],
        warm_stall_bank=False,
    )
    runtime_cfg = backend.set_runtime_config(B2_OPTIMAL_CONFIG)

    # 2. Load / prepare Brain states & SlotIsolatedPrefixChart + VelocityTrajectoryMapper.
    chart_path = Path(slot_chart_path) if slot_chart_path is not None else None
    external_chart = _try_load_external_slot_chart(chart_path)

    if mock:
        mock_brain_path = Path(brain_states_path) if brain_states_path is not None else (out_root / "mock_brain_states.pt")
        if not mock_brain_path.is_file():
            _generate_mock_brain_states(mock_brain_path, seed=seed)
        brain_payload = torch.load(mock_brain_path, map_location="cpu", weights_only=False)
        anchor_states = torch.as_tensor(brain_payload["anchor_states"], dtype=torch.float32).cpu()
        anchors = list(brain_payload["anchors"])
        anchor_emotions = [str(a.get("emotion", "neutral")) for a in anchors]
        c1_states, c2_states = _generate_mock_pivot_brain_states(anchor_states, anchors, seed=seed)
    else:
        b_path = Path(brain_states_path) if brain_states_path is not None else DEFAULT_BRAIN_STATES_PATH
        chart_layer = getattr(external_chart, "layer_brain", None)
        c1_states, c2_states, anchor_states, anchor_emotions = _extract_real_pivot_brain_states(
            out_root=out_root,
            brain_states_path=b_path,
            mem_fraction=mem_fraction,
            target_layer_override=None if chart_layer is None else int(chart_layer),
        )

    mapper = VelocityTrajectoryMapper.from_brain_states(
        anchor_states=anchor_states,
        slot_chart=external_chart,
        anchor_emotions=anchor_emotions,
        lambda_v=DEFAULT_LAMBDA_V,
        seed=seed,
    )

    # Fit emotion prefix centroids for mock prefix->prosody decoding when running --mock.
    mock_prefix_centroids: dict[str, Any] = {}
    if mock:
        if isinstance(mapper.slot_chart, LocalSlotPrefixChart) and mapper.slot_chart.emotion_centroids:
            mock_prefix_centroids = dict(mapper.slot_chart.emotion_centroids)
        # Ensure every pivot emotion has a clean centroid in virtual prefix space.
        for case_idx, case in enumerate(TWO_CLAUSE_PIVOT_CASES):
            for emo, st in ((case["emotion_1"], c1_states[case_idx]), (case["emotion_2"], c2_states[case_idx])):
                if emo not in mock_prefix_centroids:
                    pkt = mapper.encode_key_512b(st)
                    mock_prefix_centroids[emo] = mapper.project_key_to_prefix(pkt)
                else:
                    # Refine prototype toward pivot emotion states so mock decoder stays calibrated.
                    pkt = mapper.encode_key_512b(st)
                    pref = mapper.project_key_to_prefix(pkt)
                    mock_prefix_centroids[emo] = 0.5 * mock_prefix_centroids[emo] + 0.5 * pref

    # Precompute clause trajectories (512-B bf16 wire packets + [1, 11, 2048] prefixes) for all 16 turns.
    turn_plans: list[dict[str, Any]] = []
    for i, case in enumerate(TWO_CLAUSE_PIVOT_CASES):
        clauses = split_clauses(
            case["full_text"],
            min_first_clause_chars=int(runtime_cfg["min_first_clause_chars"]),
            first_packet_min_words=int(runtime_cfg["first_packet_min_words"]),
            clause_max_words=runtime_cfg["clause_max_words"],
        )
        if len(clauses) != 2:
            clauses = [case["clause_1"], case["clause_2"]]

        traj_stream = mapper.map_clause_trajectory([c1_states[i], c2_states[i]], velocity_boost=True)
        # Reversed trajectory control: stream Clause-2 state first, then velocity-reversed Clause-1 state.
        traj_reversed = mapper.map_clause_trajectory([c2_states[i], c1_states[i]], velocity_boost=True)
        turn_plans.append(
            {
                "case": case,
                "clauses": clauses,
                "stream": traj_stream,
                "reversed": traj_reversed,
            }
        )

    if not mock:
        backend.load()

    # 3. Synthesize all 16 turns across all 5 arms (80 WAVs) and score per-clause & boundary metrics.
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    synthesized_records: list[dict[str, Any]] = []
    crossfade_ms = float(runtime_cfg["crossfade_ms"])

    with tempfile.TemporaryDirectory() as tmp_dir_raw:
        tmp_dir = Path(tmp_dir_raw)
        try:
            for arm in ARMS:
                arm_dir = wavs_root / arm
                arm_dir.mkdir(parents=True, exist_ok=True)
                for idx, plan in enumerate(turn_plans):
                    case = plan["case"]
                    c1_text, c2_text = plan["clauses"][0], plan["clauses"][1]
                    case_seed = seed + idx

                    p1_embeds: Any | None = None
                    p2_embeds: Any | None = None
                    inst1, inst2 = "", ""
                    packet_bytes = 0

                    if arm == "flat_neutral":
                        pass
                    elif arm == "static_turn_key":
                        p1_embeds = plan["stream"][0]["prefix_embeds"]
                        p2_embeds = plan["stream"][0]["prefix_embeds"]
                        packet_bytes = plan["stream"][0]["packet_bytes"]
                    elif arm == "shuffled_trajectory_control":
                        p1_embeds = plan["reversed"][0]["prefix_embeds"]
                        p2_embeds = plan["reversed"][1]["prefix_embeds"]
                        packet_bytes = plan["reversed"][0]["packet_bytes"] + plan["reversed"][1]["packet_bytes"]
                    elif arm == "streaming_trajectory_512b":
                        p1_embeds = plan["stream"][0]["prefix_embeds"]
                        p2_embeds = plan["stream"][1]["prefix_embeds"]
                        packet_bytes = plan["stream"][0]["packet_bytes"] + plan["stream"][1]["packet_bytes"]
                    elif arm == "oracle_clause_instruct":
                        inst1 = case["oracle_instruct_1"]
                        inst2 = case["oracle_instruct_2"]

                    if mock:
                        t_c1 = time.perf_counter()
                        if arm == "flat_neutral":
                            d1 = np.zeros(5, dtype=np.float32)
                            d2 = np.zeros(5, dtype=np.float32)
                        elif arm == "oracle_clause_instruct":
                            d1 = np.array(PIVOT_EMOTION_PROSODY[case["emotion_1"]], dtype=np.float32)
                            d2 = np.array(PIVOT_EMOTION_PROSODY[case["emotion_2"]], dtype=np.float32)
                        else:
                            d1 = _decode_prefix_to_mock_prosody(p1_embeds, mock_prefix_centroids)
                            d2 = _decode_prefix_to_mock_prosody(p2_embeds, mock_prefix_centroids)

                        pcm_c1 = _synthesize_mock_waveform(c1_text, d1, seed=case_seed * 10 + 1)
                        ttfa_ms = (time.perf_counter() - t_c1) * 1000.0
                        pcm_c2 = _synthesize_mock_waveform(c2_text, d2, seed=case_seed * 10 + 2)
                        total_synth_ms = (time.perf_counter() - t_c1) * 1000.0
                    else:
                        torch.manual_seed(case_seed)
                        if torch.cuda.is_available():
                            torch.cuda.manual_seed_all(case_seed)
                        t_turn0 = time.perf_counter()
                        pcm_c1, ttfa_ms, _ = _synthesize_clause_with_backend(
                            backend, c1_text, instruct=inst1, prefix_embeds=p1_embeds
                        )
                        pcm_c2, _, _ = _synthesize_clause_with_backend(
                            backend, c2_text, instruct=inst2, prefix_embeds=p2_embeds
                        )
                        total_synth_ms = (time.perf_counter() - t_turn0) * 1000.0

                    turn_wav, boundary_sec = _stitch_clauses(pcm_c1, pcm_c2, crossfade_ms=crossfade_ms)
                    wav_path = arm_dir / f"{case['case_id']}.wav"
                    sf.write(str(wav_path), turn_wav, TARGET_SAMPLE_RATE, subtype="PCM_16")

                    ac1 = _score_clause_pcm(pcm_c1, tmp_dir, f"{arm}_{idx}_c1", mock=mock)
                    ac2 = _score_clause_pcm(pcm_c2, tmp_dir, f"{arm}_{idx}_c2", mock=mock)
                    seam_info = score_acoustics(wav_path, boundary_sec=boundary_sec)
                    boundary_seam_jerk = float(seam_info.get("seam_jerk") or 0.0)

                    synthesized_records.append(
                        {
                            "arm": arm,
                            "case_idx": idx,
                            "case": case,
                            "wav_path": wav_path,
                            "ac1": ac1,
                            "ac2": ac2,
                            "ttfa_ms": float(ttfa_ms),
                            "total_synth_ms": float(total_synth_ms),
                            "boundary_sec": float(boundary_sec),
                            "boundary_seam_jerk": boundary_seam_jerk,
                            "packet_bytes": int(packet_bytes),
                            "duration_s": float(turn_wav.size) / float(TARGET_SAMPLE_RATE),
                            "rms_db": float(seam_info["rms_db"]),
                        }
                    )
        finally:
            if not mock:
                backend.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # 4. Score Whisper WER (freeing TTS first so GPU-1 VRAM stays clean).
    whisper_eval: Any = None
    if not mock:
        from arcuate.turn_ears import WhisperEvaluator

        whisper_eval = WhisperEvaluator("tiny.en")

    try:
        for rec in synthesized_records:
            case = rec["case"]
            wav_path = rec["wav_path"]
            if mock:
                healthy = rec["duration_s"] >= 0.4 and rec["rms_db"] > -45.0
                transcript = case["full_text"] if healthy else ""
            else:
                transcript = whisper_eval.transcribe_text(wav_path, language="en")

            wer = _compute_word_wer(case["full_text"], transcript)
            ac1, ac2 = rec["ac1"], rec["ac2"]
            row = {
                "case_id": case["case_id"],
                "transition": case["transition"],
                "emotion_1": case["emotion_1"],
                "emotion_2": case["emotion_2"],
                "clause_1": case["clause_1"],
                "clause_2": case["clause_2"],
                "full_text": case["full_text"],
                "transcript": transcript,
                "wav_path": str(wav_path),
                "packet_bytes": rec["packet_bytes"],
                "f0_c1": float(ac1["f0_mean_hz"]),
                "f0_c2": float(ac2["f0_mean_hz"]),
                "delta_f0": float(ac2["f0_mean_hz"] - ac1["f0_mean_hz"]),
                "rms_c1": float(ac1["rms_db"]),
                "rms_c2": float(ac2["rms_db"]),
                "delta_rms": float(ac2["rms_db"] - ac1["rms_db"]),
                "iqr_c1": float(ac1["f0_iqr_hz"]),
                "iqr_c2": float(ac2["f0_iqr_hz"]),
                "delta_iqr": float(ac2["f0_iqr_hz"] - ac1["f0_iqr_hz"]),
                "centroid_c1": float(ac1["spectral_centroid_hz"]),
                "centroid_c2": float(ac2["spectral_centroid_hz"]),
                "delta_centroid": float(ac2["spectral_centroid_hz"] - ac1["spectral_centroid_hz"]),
                "boundary_sec": rec["boundary_sec"],
                "boundary_seam_jerk": rec["boundary_seam_jerk"],
                "ttfa_ms": rec["ttfa_ms"],
                "total_synth_ms": rec["total_synth_ms"],
                "wer_vs_text": float(wer),
            }
            per_arm_rows[rec["arm"]].append(row)
    finally:
        if whisper_eval is not None:
            whisper_eval.close()

    arm_summary, std_oracle = _compute_trajectory_metrics(per_arm_rows)

    metrics_payload: dict[str, Any] = {
        "mock": bool(mock),
        "out_dir": str(out_root),
        "slot_chart_path": str(chart_path) if chart_path is not None else None,
        "b2_optimal_config": runtime_cfg,
        "warm_stall_bank": False,
        "lambda_v": DEFAULT_LAMBDA_V,
        "packet_rank": PCA_PACKET_RANK,
        "packet_bytes_per_clause": PCA_PACKET_RANK * 2,
        "prefix_shape": [1, NUM_PREFIX_SLOTS, TTS_HIDDEN_DIM],
        "n_cases": len(TWO_CLAUSE_PIVOT_CASES),
        "n_wavs_written": len(synthesized_records),
        "contrast_feature_keys": list(CONTRAST_FEATURE_KEYS),
        "std_oracle": std_oracle,
        "arms": arm_summary,
    }

    metrics_path = out_root / "sprint8_trajectory_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``arcuate.platonic.streaming_trajectory``."""
    parser = argparse.ArgumentParser(description="Sprint 8 Streaming Clause-Rate Trajectory Neuralese Eval")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for WAVs and sprint8_trajectory_metrics.json",
    )
    parser.add_argument(
        "--slot-chart",
        type=Path,
        default=DEFAULT_SLOT_CHART_PATH,
        help="Path to slot_prefix_chart.pt",
    )
    parser.add_argument(
        "--brain-states",
        type=Path,
        default=None,
        help="Optional path to brain_qwen3_states.pt",
    )
    parser.add_argument("--mock", action="store_true", help="Run CPU mock evaluation without loading GPU models")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 VRAM fraction cap")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_sprint8_trajectory_eval(
        out_dir=args.out_dir,
        slot_chart_path=args.slot_chart,
        brain_states_path=args.brain_states,
        mock=bool(args.mock),
        seed=int(args.seed),
        mem_fraction=float(args.mem_fraction),
    )
    logger.info(
        "Completed Sprint 8 trajectory eval: n_wavs=%d, streaming_cos=%.3f, static_cos=%.3f, shuffled_cos=%.3f, flip_acc=%.1f%%",
        summary["n_wavs_written"],
        summary["arms"]["streaming_trajectory_512b"]["intra_turn_contrast_cosine"],
        summary["arms"]["static_turn_key"]["intra_turn_contrast_cosine"],
        summary["arms"]["shuffled_trajectory_control"]["intra_turn_contrast_cosine"],
        summary["arms"]["streaming_trajectory_512b"]["pivot_flip_accuracy_pct"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
