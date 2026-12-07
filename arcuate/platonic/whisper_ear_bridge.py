"""Whisper-Latent Ear Bridge, 3-Way Overlap Intent Classifier, and Voice Calibrator.

Provides:
1. ``WHISPER_AFFECT_LABELS`` and ``BACKCHANNEL_PHRASES`` with 3-way overlap intent
   pragmatics classification (``"backchannel"``, ``"hard_stop"``, ``"steer"``).
2. ``PersonalVoiceCalibrator``: lightweight speaker z-score / centroid adapter
   updated in ``< 50 ms`` from 3-5 calibration utterances without refitting
   the global Procrustes chart.
3. ``WhisperEarChart`` and ``save_whisper_ear_chart`` / ``load_whisper_ear_chart``:
   Whitened Procrustes + ``PCA256`` projection packing to an exact ``512``-byte
   ``bfloat16`` wire packet with CRC-32 integrity checking.
4. ``WhisperEarEngine``: offline local ``openai-whisper`` encoder (with 25%, 50%,
   75% residual-block forward hooks over non-silent Mel frames) or deterministic
   CPU ``mock=True`` mode, plus a rolling ``250 ms`` pre-ignited streaming buffer
   with ``feed_pcm_16k``, ``step_rolling_decode``, and ``finalize_on_eot``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import gc
import os
from pathlib import Path
import re
import time
from typing import Any
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from arcuate.platonic.ear_to_brain_bridge import (
    _fast_numpy_prosody_and_spectrum,
)
from arcuate.platonic.procrustes import (
    WhitenedPlatonicMap,
    fit_whitened_procrustes,
)
from arcuate.shm_bus import (
    PLATONIC_KEY_BYTES,
    PLATONIC_KEY_DIM,
    pack_platonic_key_bf16,
    unpack_platonic_key_bf16,
)

WHISPER_SAMPLE_RATE = 16000
ROLLING_STEP_MS = 250.0
ROLLING_STEP_SAMPLES = int(WHISPER_SAMPLE_RATE * (ROLLING_STEP_MS / 1000.0))  # 4000
MAX_CONTEXT_SECONDS = 30
MAX_CONTEXT_SAMPLES = WHISPER_SAMPLE_RATE * MAX_CONTEXT_SECONDS

WHISPER_AFFECT_LABELS: tuple[str, ...] = (
    "urgent",
    "excited",
    "warm",
    "hesitant",
    "sad",
    "calm",
)

BACKCHANNEL_PHRASES: frozenset[str] = frozenset(
    {
        "uh huh",
        "uh-huh",
        "mm hmm",
        "mm-hmm",
        "mhm",
        "yeah",
        "yep",
        "right",
        "okay",
        "ok",
        "got it",
        "sure",
        "i see",
        "true",
    }
)

HARD_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stop",
        "hold on",
        "wait",
        "quiet",
        "cancel",
        "never mind",
        "nevermind",
        "shush",
        "pause",
    }
)

STEER_MARKERS: tuple[str, ...] = (
    "instead",
    "actually",
    "change",
    "no check",
    "wait check",
    "rather",
    "switch",
    "correction",
)

_HOOK_DEPTH_FRACTIONS: tuple[float, ...] = (0.25, 0.50, 0.75)

# (n_state / encoder_dim, n_mels, n_layer)
_WHISPER_MODEL_SPECS: dict[str, tuple[int, int, int]] = {
    "tiny": (384, 80, 4),
    "tiny.en": (384, 80, 4),
    "base": (512, 80, 6),
    "base.en": (512, 80, 6),
    "small": (768, 80, 12),
    "small.en": (768, 80, 12),
    "medium": (1024, 80, 24),
    "medium.en": (1024, 80, 24),
    "large-v3-turbo": (1280, 128, 32),
    "turbo": (1280, 128, 32),
    "large-v3": (1280, 128, 32),
    "large": (1280, 80, 32),
}

# Synthetic 12-D acoustic profiles matching `_fast_numpy_prosody_and_spectrum` layout
# for deterministic mock calibration & unit testing.
# [f0_mean, f0_iqr, rms_db, centroid, voiced_ratio, duration_s, rms_std, zcr, b0, b1, b2, b3]
_MOCK_AFFECT_PROFILES: dict[str, tuple[float, ...]] = {
    "urgent": (0.75, 0.35, 1.05, 0.70, 1.15, -0.70, 0.85, 0.65, -0.35, 0.30, 0.75, 0.45),
    "excited": (1.20, 1.25, 1.20, 1.00, 1.30, -0.25, 0.95, 0.85, -0.20, 0.45, 0.65, 0.60),
    "warm": (-0.15, 0.15, 0.25, -0.25, 0.80, 0.10, -0.20, -0.35, 0.85, 0.55, -0.30, -0.55),
    "hesitant": (0.05, 0.65, -0.45, 0.05, -0.75, 0.25, 1.10, 0.20, 0.15, 0.10, 0.05, -0.15),
    "sad": (-1.10, -0.55, -1.15, -0.95, 0.15, 0.90, -0.60, -0.70, 0.90, -0.20, -0.65, -0.80),
    "calm": (-0.35, -0.65, -0.10, -0.40, 0.55, 0.35, -0.85, -0.45, 0.55, 0.40, -0.15, -0.40),
}

_MOCK_TRANSCRIPT_VOCAB: tuple[str, ...] = (
    "check",
    "status",
    "on",
    "port",
    "eighty",
    "ten",
    "and",
    "confirm",
    "the",
    "panel",
    "reading",
    "now",
)


def _pin_gpu1_env() -> None:
    """Enforce GPU 1 isolation and CPU thread bounds before loading CUDA weights."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _normalize_overlap_text(text: str) -> str:
    """Normalize ASR partial transcript for deterministic overlap intent lookup."""
    cleaned = re.sub(r"[^\w\s-]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _compute_hook_indices(n_layers: int) -> tuple[int, int, int]:
    """Return encoder residual block indices at 25%, 50%, and 75% depth."""
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    if n_layers == 1:
        return (0, 0, 0)
    if n_layers == 2:
        return (0, 1, 1)
    if n_layers == 3:
        return (0, 1, 2)
    return tuple(
        max(0, min(n_layers - 1, int(frac * n_layers)))
        for frac in _HOOK_DEPTH_FRACTIONS
    )  # type: ignore[return-value]


def _resolve_model_spec(model_name: str, encoder_dim: int | None = None) -> tuple[int, int, int]:
    """Resolve ``(encoder_dim, n_mels, n_layers)`` for a Whisper model name."""
    if model_name in _WHISPER_MODEL_SPECS:
        dim, n_mels, n_layers = _WHISPER_MODEL_SPECS[model_name]
        if encoder_dim is not None:
            dim = int(encoder_dim)
        return dim, n_mels, n_layers
    dim = int(encoder_dim) if encoder_dim is not None else 512
    n_mels = 128 if "turbo" in model_name or "v3" in model_name else 80
    n_layers = 32 if dim >= 1280 else (12 if dim >= 768 else (6 if dim >= 512 else 4))
    return dim, n_mels, n_layers


def classify_overlap_intent(
    pcm_16k: np.ndarray,
    duration_ms: float,
    partial_text: str,
    is_agent_running: bool,
) -> dict[str, Any]:
    """Classify overlapping user speech into ``backchannel``, ``hard_stop``, or ``steer``.

    Args:
        pcm_16k: Mono 16 kHz float32 audio array for the overlapping segment.
        duration_ms: Segment duration in milliseconds.
        partial_text: Partial ASR transcript produced so far.
        is_agent_running: Whether the conversational/TTS agent is actively running.

    Returns:
        Dictionary containing ``intent``, ``duck_gain``, ``duck_ms``,
        ``should_abort_tts``, ``should_steer_agent``, ``rms``,
        ``duration_ms``, ``normalized_text``, and ``is_agent_running``.
    """
    audio = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-12)) if audio.size > 0 else 0.0
    dur = float(duration_ms)
    norm_text = _normalize_overlap_text(partial_text)
    words = norm_text.split() if norm_text else []
    n_words = len(words)

    has_steer_marker = any(
        re.search(rf"\b{re.escape(marker)}\b", norm_text) for marker in STEER_MARKERS
    )
    has_stop_phrase = norm_text in HARD_STOP_PHRASES or any(
        norm_text.startswith(f"{phrase} ") for phrase in HARD_STOP_PHRASES
    )

    if (
        (has_steer_marker and (n_words >= 2 or dur > 480.0))
        or (
            n_words >= 3
            and dur > 480.0
            and norm_text not in BACKCHANNEL_PHRASES
            and norm_text not in HARD_STOP_PHRASES
        )
    ):
        intent = "steer"
    elif has_stop_phrase:
        intent = "hard_stop"
    elif norm_text in BACKCHANNEL_PHRASES and dur <= 480.0:
        intent = "backchannel"
    elif norm_text == "":
        if rms >= 0.14 or dur >= 360.0:
            intent = "hard_stop"
        else:
            intent = "backchannel"
    else:
        intent = "hard_stop"

    is_backchannel = intent == "backchannel"
    return {
        "intent": intent,
        "duck_gain": 0.85 if is_backchannel else 0.0,
        "duck_ms": float(min(480.0, max(120.0, dur))) if is_backchannel else 0.0,
        "should_abort_tts": not is_backchannel,
        "should_steer_agent": intent == "steer",
        "rms": rms,
        "duration_ms": dur,
        "normalized_text": norm_text,
        "is_agent_running": bool(is_agent_running),
    }


class PersonalVoiceCalibrator:
    """Lightweight speaker z-score and centroid adapter updated in ``< 50 ms``.

    Adjusts incoming Whisper-Ear feature vectors using per-speaker shift and
    shrinkage-regularized variance scaling estimated from 3-5 calibration
    utterances without refitting the global Procrustes map.
    """

    def __init__(
        self,
        dim: int | None = None,
        base_mean: torch.Tensor | np.ndarray | None = None,
        base_std: torch.Tensor | np.ndarray | None = None,
        base_emotion_offsets: dict[str, torch.Tensor | np.ndarray] | None = None,
        std_shrink_k: float = 4.0,
        min_scale: float = 0.5,
        max_scale: float = 2.0,
    ) -> None:
        if std_shrink_k < 0.0:
            raise ValueError(f"std_shrink_k must be non-negative, got {std_shrink_k}")
        if min_scale <= 0.0 or min_scale > max_scale:
            raise ValueError(f"Invalid scale bounds [{min_scale}, {max_scale}]")

        self.std_shrink_k = float(std_shrink_k)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

        self.base_mean: torch.Tensor | None = (
            self._to_1d_f32(base_mean) if base_mean is not None else None
        )
        self.base_std: torch.Tensor | None = (
            self._to_1d_f32(base_std).clamp_min(1e-4) if base_std is not None else None
        )
        if self.base_mean is not None and dim is None:
            dim = int(self.base_mean.numel())
        if self.base_std is not None and dim is None:
            dim = int(self.base_std.numel())

        self.dim: int | None = int(dim) if dim is not None else None
        self.base_emotion_offsets: dict[str, torch.Tensor] = (
            {str(k): self._to_1d_f32(v) for k, v in base_emotion_offsets.items()}
            if base_emotion_offsets is not None
            else {}
        )
        self.spk_mean: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None
        self.is_calibrated: bool = False
        self.last_fit_ms: float = 0.0
        self.num_utterances: int = 0

    @staticmethod
    def _to_1d_f32(x: torch.Tensor | np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=torch.float32).detach().cpu().reshape(-1)
        return t.contiguous()

    @staticmethod
    def _to_2d_f32(x: torch.Tensor | np.ndarray) -> torch.Tensor:
        t = torch.as_tensor(x, dtype=torch.float32).detach().cpu()
        if t.ndim == 1:
            t = t.unsqueeze(0)
        if t.ndim != 2:
            raise ValueError(f"Expected 1D or 2D embeddings, got shape {tuple(t.shape)}")
        return t.contiguous()

    def reset(self) -> None:
        """Clear speaker calibration parameters back to the identity adapter."""
        self.spk_mean = None
        self.scale = None
        self.is_calibrated = False
        self.last_fit_ms = 0.0
        self.num_utterances = 0

    def fit_calibration(
        self,
        embeddings: torch.Tensor | np.ndarray,
        labels: Sequence[str],
    ) -> dict[str, Any]:
        """Fit speaker shift and shrinkage-regularized scale from 3-5 utterances."""
        t0 = time.perf_counter()
        x = self._to_2d_f32(embeddings)
        n_samples, d_feat = x.shape
        if n_samples == 0:
            raise ValueError("Cannot fit PersonalVoiceCalibrator on empty embeddings")
        if len(labels) != n_samples:
            raise ValueError(
                f"Sample count mismatch: embeddings={n_samples}, labels={len(labels)}"
            )
        if self.dim is None:
            self.dim = d_feat
        elif d_feat != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {d_feat}")

        if self.base_mean is None:
            self.base_mean = torch.zeros(d_feat, dtype=torch.float32)
        if self.base_std is None:
            self.base_std = torch.ones(d_feat, dtype=torch.float32)

        lbl_list = [str(lbl) for lbl in labels]
        if self.base_emotion_offsets:
            offsets = torch.stack(
                [
                    self.base_emotion_offsets.get(
                        lbl, torch.zeros(d_feat, dtype=torch.float32)
                    )
                    for lbl in lbl_list
                ],
                dim=0,
            )
            neutralized = x - offsets
            spk_mean = neutralized.mean(dim=0)
        else:
            # Class-balanced speaker centroid prevents skewed calibration label counts
            # from pulling the estimated speaker center toward one emotion.
            neutralized = x
            unique_labels = list(dict.fromkeys(lbl_list))
            class_means = []
            for lbl in unique_labels:
                idx = [i for i, item in enumerate(lbl_list) if item == lbl]
                class_means.append(x[idx].mean(dim=0))
            spk_mean = torch.stack(class_means, dim=0).mean(dim=0)

        scale = torch.ones(d_feat, dtype=torch.float32)
        if n_samples >= 2:
            residuals = neutralized - neutralized.mean(dim=0, keepdim=True)
            rms_spk = float(torch.sqrt((residuals * residuals).mean()).item())
            rms_base = float(torch.sqrt((self.base_std * self.base_std).mean()).item())
            if rms_spk > 1e-5:
                global_ratio = max(
                    self.min_scale, min(self.max_scale, rms_base / rms_spk)
                )
                spk_std = residuals.std(dim=0, unbiased=False).clamp_min(1e-5)
                per_dim_ratio = (self.base_std / spk_std).clamp(
                    self.min_scale, self.max_scale
                )
                alpha_std = float(n_samples) / float(n_samples + self.std_shrink_k)
                scale = (
                    (1.0 - alpha_std) * global_ratio + alpha_std * per_dim_ratio
                ).clamp(self.min_scale, self.max_scale)

        self.spk_mean = spk_mean.contiguous()
        self.scale = scale.contiguous()
        self.is_calibrated = True
        self.num_utterances = n_samples
        self.last_fit_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "calibrated": True,
            "num_utterances": int(n_samples),
            "fit_ms": self.last_fit_ms,
            "shift_norm": float(torch.linalg.norm(self.spk_mean - self.base_mean).item()),
            "mean_scale": float(self.scale.mean().item()),
        }

    def transform(self, embedding: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:
        """Adapt incoming embedding(s) `[D]` or `[N, D]` while preserving container type."""
        is_numpy = isinstance(embedding, np.ndarray)
        t = torch.as_tensor(embedding, dtype=torch.float32)
        orig_ndim = t.ndim
        if orig_ndim not in (1, 2):
            raise ValueError(f"Expected 1D or 2D embedding, got shape {tuple(t.shape)}")
        if not self.is_calibrated or self.spk_mean is None or self.scale is None:
            return embedding.astype(np.float32, copy=False) if is_numpy else t.to(dtype=torch.float32)

        assert self.base_mean is not None
        dev = t.device
        spk_mean = self.spk_mean.to(device=dev, dtype=torch.float32)
        base_mean = self.base_mean.to(device=dev, dtype=torch.float32)
        scale = self.scale.to(device=dev, dtype=torch.float32)
        adapted = base_mean + (t - spk_mean) * scale
        if is_numpy:
            return adapted.detach().cpu().numpy().astype(np.float32, copy=False)
        return adapted

    def state_dict(self) -> dict[str, Any]:
        """Serialize calibrator state to CPU tensors and primitives."""
        return {
            "dim": self.dim,
            "std_shrink_k": self.std_shrink_k,
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "base_mean": None if self.base_mean is None else self.base_mean.detach().cpu(),
            "base_std": None if self.base_std is None else self.base_std.detach().cpu(),
            "base_emotion_offsets": {
                k: v.detach().cpu() for k, v in self.base_emotion_offsets.items()
            },
            "spk_mean": None if self.spk_mean is None else self.spk_mean.detach().cpu(),
            "scale": None if self.scale is None else self.scale.detach().cpu(),
            "is_calibrated": bool(self.is_calibrated),
            "last_fit_ms": float(self.last_fit_ms),
            "num_utterances": int(self.num_utterances),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> PersonalVoiceCalibrator:
        """Restore a `PersonalVoiceCalibrator` from serialized state."""
        cal = cls(
            dim=state.get("dim"),
            base_mean=state.get("base_mean"),
            base_std=state.get("base_std"),
            base_emotion_offsets=state.get("base_emotion_offsets"),
            std_shrink_k=float(state.get("std_shrink_k", 4.0)),
            min_scale=float(state.get("min_scale", 0.5)),
            max_scale=float(state.get("max_scale", 2.0)),
        )
        if state.get("spk_mean") is not None and state.get("scale") is not None:
            cal.spk_mean = cls._to_1d_f32(state["spk_mean"])
            cal.scale = cls._to_1d_f32(state["scale"])
            cal.is_calibrated = bool(state.get("is_calibrated", True))
            cal.last_fit_ms = float(state.get("last_fit_ms", 0.0))
            cal.num_utterances = int(state.get("num_utterances", 0))
        return cal


def pack_ear_key_bf16(vec_256: np.ndarray | torch.Tensor | Sequence[float]) -> tuple[bytes, int]:
    """Pack a 256-D vector into an exact ``512``-byte ``bf16`` packet plus CRC-32."""
    if isinstance(vec_256, torch.Tensor):
        arr = vec_256.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(vec_256, dtype=np.float32)
    packet_bytes = pack_platonic_key_bf16(arr)
    crc32 = zlib.crc32(packet_bytes) & 0xFFFFFFFF
    return packet_bytes, int(crc32)


def unpack_ear_key_bf16(
    packet_bytes: bytes | bytearray | memoryview,
    expected_crc32: int | None = None,
) -> np.ndarray:
    """Verify optional CRC-32 and unpack a ``512``-byte ``bf16`` packet to ``float32[256]``."""
    if len(packet_bytes) != PLATONIC_KEY_BYTES:
        raise ValueError(
            f"Expected {PLATONIC_KEY_BYTES}-byte Ear key packet, got {len(packet_bytes)}"
        )
    if expected_crc32 is not None:
        actual_crc = zlib.crc32(packet_bytes) & 0xFFFFFFFF
        if actual_crc != int(expected_crc32):
            raise ValueError(
                f"Ear key CRC-32 mismatch: expected {int(expected_crc32):#010x}, "
                f"got {actual_crc:#010x}"
            )
    return unpack_platonic_key_bf16(packet_bytes)


def _map_to_state_dict(m: WhitenedPlatonicMap) -> dict[str, Any]:
    return {
        "mu_a": m.mu_a.detach().cpu(),
        "mu_b": m.mu_b.detach().cpu(),
        "operator": m.operator.detach().cpu(),
        "alpha": float(m.alpha),
        "gamma": float(m.gamma),
        "scale": float(m.scale),
        "rank": m.rank,
    }


def _map_from_state_dict(d: dict[str, Any]) -> WhitenedPlatonicMap:
    return WhitenedPlatonicMap(
        mu_a=d["mu_a"].detach().cpu(),
        mu_b=d["mu_b"].detach().cpu(),
        operator=d["operator"].detach().cpu(),
        alpha=float(d["alpha"]),
        gamma=float(d["gamma"]),
        scale=float(d["scale"]),
        rank=None if d.get("rank") is None else int(d["rank"]),
    )


@dataclass
class WhisperEarChart:
    """Whitened Procrustes + PCA256 Whisper-Ear projection chart (``512``-B ``bf16`` wire)."""

    platonic_map: WhitenedPlatonicMap
    basis_b: torch.Tensor
    enc_proj: torch.Tensor
    packet_rank: int
    feat_mean: torch.Tensor
    feat_std: torch.Tensor
    emotion_centroids: dict[str, torch.Tensor]
    feature_emotion_offsets: dict[str, torch.Tensor]
    affect_labels: tuple[str, ...] = WHISPER_AFFECT_LABELS
    model_name: str = "large-v3-turbo"
    encoder_dim: int = 1280
    feat_dim: int = 7680
    target_dim: int = 256
    hook_depths: tuple[float, ...] = _HOOK_DEPTH_FRACTIONS
    temperature: float = 0.15
    wire_bytes: int = PLATONIC_KEY_BYTES

    def __post_init__(self) -> None:
        if self.packet_rank <= 0 or self.packet_rank > PLATONIC_KEY_DIM:
            raise ValueError(
                f"packet_rank must be in [1, {PLATONIC_KEY_DIM}], got {self.packet_rank}"
            )
        if self.wire_bytes != PLATONIC_KEY_BYTES:
            raise ValueError(
                f"wire_bytes must equal {PLATONIC_KEY_BYTES}, got {self.wire_bytes}"
            )

    @classmethod
    def fit(
        cls,
        features_train: torch.Tensor | np.ndarray,
        targets_train: torch.Tensor | np.ndarray,
        emotions_train: Sequence[str],
        *,
        alpha: float = 0.5,
        gamma: float = 1e-2,
        max_rank: int = PLATONIC_KEY_DIM,
        model_name: str = "large-v3-turbo",
        encoder_dim: int = 1280,
        affect_labels: Sequence[str] = WHISPER_AFFECT_LABELS,
        temperature: float = 0.15,
    ) -> WhisperEarChart:
        """Fit Whitened Procrustes + PCA256 map and emotion centroids strictly on train."""
        if max_rank <= 0 or max_rank > PLATONIC_KEY_DIM:
            raise ValueError(
                f"max_rank must be in [1, {PLATONIC_KEY_DIM}], got {max_rank}"
            )
        f32 = torch.as_tensor(features_train, dtype=torch.float32).detach().cpu()
        t32 = torch.as_tensor(targets_train, dtype=torch.float32).detach().cpu()
        if f32.ndim != 2 or t32.ndim != 2:
            raise ValueError("features_train and targets_train must be 2D matrices")
        n_train, feat_dim = f32.shape
        n_tgt, target_dim = t32.shape
        if n_train != n_tgt or n_train != len(emotions_train):
            raise ValueError("Sample counts of features, targets, and emotions must match")

        feat_mean = f32.mean(dim=0)
        feat_std = f32.std(dim=0, unbiased=False).clamp_min(1e-4)
        f_norm = (f32 - feat_mean) / feat_std

        eff_rank = min(int(max_rank), int(n_train), int(feat_dim), int(target_dim))
        platonic_map = fit_whitened_procrustes(
            f_norm,
            t32,
            alpha=alpha,
            gamma=gamma,
            rank=eff_rank,
            dtype=torch.float64,
        )

        t64 = t32.to(dtype=torch.float64)
        mu_b = t64.mean(dim=0)
        _, _, vh_b = torch.linalg.svd(t64 - mu_b, full_matrices=False)
        basis_b = vh_b[:eff_rank, :].T.contiguous()
        enc_proj = (platonic_map.operator.to(dtype=torch.float64) @ basis_b).contiguous()

        label_tuple = tuple(affect_labels)
        emo_list = [str(e) for e in emotions_train]
        emotion_centroids: dict[str, torch.Tensor] = {}
        feature_emotion_offsets: dict[str, torch.Tensor] = {}
        for emo in label_tuple:
            idxs = [i for i, lbl in enumerate(emo_list) if lbl == emo]
            if not idxs:
                raise ValueError(f"No training examples found for affect label {emo!r}")
            emotion_centroids[emo] = (t64[idxs] - mu_b).mean(dim=0).to(dtype=torch.float32)
            feature_emotion_offsets[emo] = (f32[idxs].mean(dim=0) - feat_mean).to(
                dtype=torch.float32
            )

        return cls(
            platonic_map=platonic_map,
            basis_b=basis_b.to(dtype=torch.float32),
            enc_proj=enc_proj.to(dtype=torch.float32),
            packet_rank=eff_rank,
            feat_mean=feat_mean,
            feat_std=feat_std,
            emotion_centroids=emotion_centroids,
            feature_emotion_offsets=feature_emotion_offsets,
            affect_labels=label_tuple,
            model_name=str(model_name),
            encoder_dim=int(encoder_dim),
            feat_dim=int(feat_dim),
            target_dim=int(target_dim),
            temperature=float(temperature),
        )

    def encode_coords_256(self, feat: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Project feature vector `[D_feat]` into a `float32[256]` PCA256 vector."""
        x = torch.as_tensor(feat, dtype=torch.float64).detach().cpu().reshape(-1)
        f_mean = self.feat_mean.to(dtype=torch.float64)
        f_std = self.feat_std.to(dtype=torch.float64)
        x_norm = (x - f_mean) / f_std
        mu_a = self.platonic_map.mu_a.detach().cpu().to(dtype=torch.float64)
        proj = self.enc_proj.detach().cpu().to(dtype=torch.float64)
        coords = ((x_norm - mu_a) @ proj).to(dtype=torch.float32)
        if coords.numel() == PLATONIC_KEY_DIM:
            return coords
        padded = torch.zeros(PLATONIC_KEY_DIM, dtype=torch.float32)
        padded[: self.packet_rank] = coords[: self.packet_rank]
        return padded

    def encode_packet_bf16(self, feat: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Project feature vector into a `bfloat16[256]` tensor (512 bytes)."""
        return self.encode_coords_256(feat).to(dtype=torch.bfloat16)

    def encode_packet_bytes(self, feat: torch.Tensor | np.ndarray) -> tuple[bytes, int]:
        """Project feature vector to an exact `512`-byte `bf16` wire packet + CRC-32."""
        coords_256 = self.encode_coords_256(feat)
        return pack_ear_key_bf16(coords_256)

    def decode_packet_bytes(
        self,
        packet_bytes: bytes | bytearray | memoryview,
        expected_crc32: int | None = None,
    ) -> torch.Tensor:
        """Unpack `512`-B `bf16` packet (verifying CRC-32) back to target latent `[D_target]`."""
        coords_256 = torch.from_numpy(
            unpack_ear_key_bf16(packet_bytes, expected_crc32=expected_crc32)
        ).to(dtype=torch.float64)
        coords = coords_256[: self.packet_rank]
        mu_b = self.platonic_map.mu_b.detach().cpu().to(dtype=torch.float64)
        basis = self.basis_b.detach().cpu().to(dtype=torch.float64)
        return (mu_b + coords @ basis.T).to(dtype=torch.float32)

    def decode_affect_from_packet_bytes(
        self,
        packet_bytes: bytes | bytearray | memoryview,
        expected_crc32: int | None = None,
    ) -> tuple[str, float, dict[str, float]]:
        """Decode predicted affect label, confidence, and probability distribution."""
        b_hat = self.decode_packet_bytes(
            packet_bytes, expected_crc32=expected_crc32
        ).to(dtype=torch.float64)
        mu_b = self.platonic_map.mu_b.detach().cpu().to(dtype=torch.float64)
        delta = b_hat - mu_b

        sims: list[float] = []
        for emo in self.affect_labels:
            cent = self.emotion_centroids[emo].detach().cpu().to(dtype=torch.float64)
            sim = float(
                F.cosine_similarity(
                    delta.unsqueeze(0), cent.unsqueeze(0), dim=-1, eps=1e-12
                ).item()
            )
            sims.append(sim)

        temp = max(1e-3, float(self.temperature))
        probs_tensor = torch.softmax(torch.tensor(sims, dtype=torch.float64) / temp, dim=0)
        affect_probs = {
            emo: float(probs_tensor[idx].item())
            for idx, emo in enumerate(self.affect_labels)
        }
        best_emo = max(self.affect_labels, key=lambda e: affect_probs[e])
        return best_emo, affect_probs[best_emo], affect_probs

    def make_calibrator(self) -> PersonalVoiceCalibrator:
        """Create a `PersonalVoiceCalibrator` anchored to this chart's feature baseline."""
        return PersonalVoiceCalibrator(
            dim=self.feat_dim,
            base_mean=self.feat_mean,
            base_std=self.feat_std,
            base_emotion_offsets=self.feature_emotion_offsets,
        )


def save_whisper_ear_chart(chart: WhisperEarChart, path: str | Path) -> Path:
    """Persist a ``WhisperEarChart`` cleanly to disk (e.g. ``whisper_ear_chart.pt``)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "platonic_map": _map_to_state_dict(chart.platonic_map),
        "basis_b": chart.basis_b.detach().cpu(),
        "enc_proj": chart.enc_proj.detach().cpu(),
        "packet_rank": int(chart.packet_rank),
        "feat_mean": chart.feat_mean.detach().cpu(),
        "feat_std": chart.feat_std.detach().cpu(),
        "emotion_centroids": {
            k: v.detach().cpu() for k, v in chart.emotion_centroids.items()
        },
        "feature_emotion_offsets": {
            k: v.detach().cpu() for k, v in chart.feature_emotion_offsets.items()
        },
        "affect_labels": tuple(chart.affect_labels),
        "model_name": str(chart.model_name),
        "encoder_dim": int(chart.encoder_dim),
        "feat_dim": int(chart.feat_dim),
        "target_dim": int(chart.target_dim),
        "hook_depths": tuple(float(d) for d in chart.hook_depths),
        "temperature": float(chart.temperature),
        "wire_bytes": int(chart.wire_bytes),
    }
    torch.save(payload, out_path)
    return out_path


def load_whisper_ear_chart(path: str | Path) -> WhisperEarChart:
    """Load a ``WhisperEarChart`` checkpoint saved by ``save_whisper_ear_chart``."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return WhisperEarChart(
        platonic_map=_map_from_state_dict(payload["platonic_map"]),
        basis_b=payload["basis_b"].detach().cpu(),
        enc_proj=payload["enc_proj"].detach().cpu(),
        packet_rank=int(payload["packet_rank"]),
        feat_mean=payload["feat_mean"].detach().cpu(),
        feat_std=payload["feat_std"].detach().cpu(),
        emotion_centroids={
            k: v.detach().cpu() for k, v in payload["emotion_centroids"].items()
        },
        feature_emotion_offsets={
            k: v.detach().cpu()
            for k, v in payload.get("feature_emotion_offsets", {}).items()
        },
        affect_labels=tuple(payload["affect_labels"]),
        model_name=str(payload["model_name"]),
        encoder_dim=int(payload["encoder_dim"]),
        feat_dim=int(payload["feat_dim"]),
        target_dim=int(payload["target_dim"]),
        hook_depths=tuple(float(d) for d in payload["hook_depths"]),
        temperature=float(payload.get("temperature", 0.15)),
        wire_bytes=int(payload.get("wire_bytes", PLATONIC_KEY_BYTES)),
    )


def summarize_hooked_blocks(
    hooked_outputs: Sequence[torch.Tensor],
    voiced_enc_mask: torch.Tensor,
    n_active_enc: int,
) -> torch.Tensor:
    """Compute concatenated voiced-frame ``[mean, std]`` summaries across hooked blocks."""
    summaries: list[torch.Tensor] = []
    n_active = max(1, int(n_active_enc))
    mask = voiced_enc_mask[:n_active]
    if not bool(mask.any()):
        mask = torch.ones(n_active, dtype=torch.bool, device=voiced_enc_mask.device)

    for block_out in hooked_outputs:
        seq = block_out[0, :n_active, :].float()
        voiced = seq[mask]
        mean_vec = voiced.mean(dim=0)
        if voiced.shape[0] > 1:
            std_vec = voiced.std(dim=0, unbiased=False)
        else:
            std_vec = torch.zeros_like(mean_vec)
        summaries.append(torch.cat([mean_vec, std_vec], dim=0))
    return torch.cat(summaries, dim=0).cpu().to(dtype=torch.float32)


class WhisperEarEngine:
    """Whisper-Latent Paralinguistic Ear with 25/50/75% encoder hooks and 250 ms streaming."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        mock: bool = False,
        encoder_dim: int | None = None,
        chart: WhisperEarChart | None = None,
        chart_path: str | Path | None = None,
        language: str = "en",
        rolling_step_ms: float = ROLLING_STEP_MS,
        seed: int = 42,
    ) -> None:
        self.mock = bool(mock)
        self.language = str(language)
        self.seed = int(seed)
        self.rolling_step_ms = float(rolling_step_ms)
        self.rolling_step_samples = max(
            1, int(round(WHISPER_SAMPLE_RATE * (self.rolling_step_ms / 1000.0)))
        )

        requested_name = model_name or ("base" if self.mock else "large-v3-turbo")
        self.model_name = requested_name
        self._whisper_model: Any = None
        self._whisper_pkg: Any = None
        self._hook_handles: list[Any] = []
        self._hook_cache: dict[int, torch.Tensor] = {}

        if self.mock:
            self.device = "cpu"
            dim, n_mels, n_layers = _resolve_model_spec(
                requested_name, encoder_dim=encoder_dim
            )
            self.encoder_dim = dim
            self.n_mels = n_mels
            self.n_layers = n_layers
            self.hook_block_indices = _compute_hook_indices(n_layers)
            self.feat_dim = len(self.hook_block_indices) * 2 * self.encoder_dim
            self._mock_layer_projs = self._init_mock_layer_projections()
        else:
            self._load_real_whisper(model_name=model_name, device=device)

        if chart is not None:
            self.chart = chart
        elif chart_path is not None:
            self.chart = load_whisper_ear_chart(chart_path)
        else:
            self.chart = self._build_default_chart()

        self.calibrator = self.chart.make_calibrator()

        # Rolling 250 ms streaming buffer state.
        self._pcm_chunks: list[np.ndarray] = []
        self._total_samples: int = 0
        self._last_decoded_samples: int = 0
        self._partial_transcript: str = ""
        self._mock_emitted_words: int = 0

    def _init_mock_layer_projections(self) -> tuple[np.ndarray, ...]:
        """Create 3 deterministic orthonormal 12-D -> encoder_dim projections."""
        projs: list[np.ndarray] = []
        for idx, block_idx in enumerate(self.hook_block_indices):
            rng = np.random.default_rng(self.seed + 1009 * (idx + 1) + block_idx)
            mat = rng.standard_normal((12, self.encoder_dim)).astype(np.float32)
            q, _ = np.linalg.qr(mat.T)
            projs.append(q[:, :12].T.astype(np.float32))  # [12, encoder_dim]
        return tuple(projs)

    def _load_real_whisper(self, model_name: str | None, device: str | None) -> None:
        """Load offline local openai-whisper weights and attach 25/50/75% residual hooks."""
        if device is not None and device == "cuda:1":
            raise ValueError(
                "Never force device='cuda:1'; set CUDA_VISIBLE_DEVICES=1 and use 'cuda:0'."
            )
        if device is None or device.startswith("cuda"):
            _pin_gpu1_env()
        import whisper

        self._whisper_pkg = whisper
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError(
                "CUDA_VISIBLE_DEVICES must be set to '1' before loading Whisper on GPU."
            )
        self.device = device

        download_root = Path.home() / ".cache" / "whisper"
        candidates = (
            [model_name]
            if model_name is not None
            else ["large-v3-turbo", "base", "tiny", "tiny.en"]
        )
        last_err: Exception | None = None
        loaded_name = ""
        for cand in candidates:
            local_pt = download_root / f"{cand}.pt"
            if not local_pt.is_file() and model_name is None:
                continue
            try:
                self._whisper_model = whisper.load_model(
                    cand,
                    device=self.device,
                    download_root=str(download_root),
                )
                loaded_name = cand
                break
            except Exception as exc:
                last_err = exc

        if self._whisper_model is None:
            raise RuntimeError(
                f"Failed to load local Whisper model from {candidates}: {last_err}"
            )

        self._whisper_model.eval()
        self.model_name = loaded_name
        dims = self._whisper_model.dims
        self.encoder_dim = int(dims.n_audio_state)
        self.n_mels = int(dims.n_mels)
        self.n_layers = int(len(self._whisper_model.encoder.blocks))
        self.hook_block_indices = _compute_hook_indices(self.n_layers)
        self.feat_dim = len(self.hook_block_indices) * 2 * self.encoder_dim
        self._attach_encoder_hooks()

    def _attach_encoder_hooks(self) -> None:
        """Register forward hooks on encoder residual blocks at 25%, 50%, 75% depth."""
        self._remove_encoder_hooks()
        blocks = self._whisper_model.encoder.blocks
        for slot_idx, block_idx in enumerate(self.hook_block_indices):
            def _make_hook(slot: int) -> Any:
                def _hook(_mod: Any, _inp: Any, output: torch.Tensor) -> None:
                    self._hook_cache[slot] = output.detach()
                return _hook
            handle = blocks[block_idx].register_forward_hook(_make_hook(slot_idx))
            self._hook_handles.append(handle)

    def _remove_encoder_hooks(self) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self._hook_cache.clear()

    def _mock_features_from_descriptor(self, desc_12: np.ndarray) -> torch.Tensor:
        """Simulate 25/50/75% residual block voiced mean+std summary from 12-D descriptor."""
        blocks: list[torch.Tensor] = []
        for idx, proj in enumerate(self._mock_layer_projs):
            # Depth-specific mean + small realistic spread so std block carries signal too.
            mean_np = (desc_12 @ proj) * (0.9 + 0.1 * idx)
            std_np = np.abs(mean_np) * (0.18 + 0.04 * idx) + 0.02
            blocks.append(
                torch.cat(
                    [torch.from_numpy(mean_np), torch.from_numpy(std_np)], dim=0
                )
            )
        return torch.cat(blocks, dim=0).to(dtype=torch.float32)

    def _build_default_chart(self) -> WhisperEarChart:
        """Build a deterministic bootstrap chart for the 6 ``WHISPER_AFFECT_LABELS``."""
        rng = np.random.default_rng(self.seed + 313)
        target_dim = PLATONIC_KEY_DIM
        proto_mat = rng.standard_normal((len(WHISPER_AFFECT_LABELS), target_dim)).astype(
            np.float32
        )
        proto_mat /= np.linalg.norm(proto_mat, axis=1, keepdims=True) + 1e-8

        feats: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        emotions: list[str] = []
        for emo_idx, emo in enumerate(WHISPER_AFFECT_LABELS):
            base_desc = np.asarray(_MOCK_AFFECT_PROFILES[emo], dtype=np.float32)
            for _ in range(6):
                noisy_desc = base_desc + rng.normal(0.0, 0.08, size=12).astype(
                    np.float32
                )
                if self.mock:
                    feat = self._mock_features_from_descriptor(noisy_desc)
                else:
                    # Deterministic projection across 6 * encoder_dim for offline bootstrap.
                    local_rng = np.random.default_rng(self.seed + 503)
                    proj = local_rng.standard_normal((12, self.feat_dim)).astype(
                        np.float32
                    ) / np.sqrt(12.0)
                    feat = torch.from_numpy((noisy_desc @ proj).astype(np.float32))
                tgt = proto_mat[emo_idx] + rng.normal(
                    0.0, 0.05, size=target_dim
                ).astype(np.float32)
                feats.append(feat)
                targets.append(torch.from_numpy(tgt))
                emotions.append(emo)

        return WhisperEarChart.fit(
            features_train=torch.stack(feats, dim=0),
            targets_train=torch.stack(targets, dim=0),
            emotions_train=emotions,
            model_name=self.model_name,
            encoder_dim=self.encoder_dim,
            affect_labels=WHISPER_AFFECT_LABELS,
        )

    def extract_encoder_features(self, pcm_16k: np.ndarray) -> tuple[torch.Tensor, float]:
        """Extract hooked 25/50/75% Whisper encoder voiced summary features and time (ms)."""
        t0 = time.perf_counter()
        audio = np.ascontiguousarray(np.asarray(pcm_16k, dtype=np.float32).reshape(-1))
        if audio.size > MAX_CONTEXT_SAMPLES:
            audio = audio[-MAX_CONTEXT_SAMPLES:]

        if self.mock:
            _, desc = _fast_numpy_prosody_and_spectrum(audio, WHISPER_SAMPLE_RATE)
            feat = self._mock_features_from_descriptor(desc)
            extract_ms = float((time.perf_counter() - t0) * 1000.0)
            return feat, extract_ms

        if self._whisper_model is None or self._whisper_pkg is None:
            raise RuntimeError("WhisperEarEngine has been closed.")

        mel = self._whisper_pkg.log_mel_spectrogram(audio, n_mels=self.n_mels)
        n_mel_frames = int(mel.shape[1])
        mel_energy = mel.mean(dim=0)
        energy_thr = mel_energy.max() - 0.8
        voiced_mel = mel_energy >= energy_thr

        mel_pad = (
            self._whisper_pkg.pad_or_trim(mel, 3000).unsqueeze(0).to(self.device)
        )
        enc_dtype = self._whisper_model.encoder.conv1.weight.dtype
        mel_pad = mel_pad.to(dtype=enc_dtype)

        self._hook_cache.clear()
        with torch.inference_mode():
            _ = self._whisper_model.encoder(mel_pad)

        n_active_enc = max(1, min(1500, (n_mel_frames + 1) // 2))
        even_len = (min(n_mel_frames, n_active_enc * 2) // 2) * 2
        if even_len >= 2:
            voiced_enc = (
                voiced_mel[:even_len].reshape(-1, 2).any(dim=1).to(self.device)
            )
            if voiced_enc.shape[0] < n_active_enc:
                pad_tail = torch.zeros(
                    n_active_enc - voiced_enc.shape[0],
                    dtype=torch.bool,
                    device=self.device,
                )
                voiced_enc = torch.cat([voiced_enc, pad_tail], dim=0)
        else:
            voiced_enc = torch.ones(n_active_enc, dtype=torch.bool, device=self.device)

        hooked_outputs = [
            self._hook_cache[i] for i in range(len(self.hook_block_indices))
        ]
        feat = summarize_hooked_blocks(
            hooked_outputs, voiced_enc_mask=voiced_enc, n_active_enc=n_active_enc
        )
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        extract_ms = float((time.perf_counter() - t0) * 1000.0)
        return feat, extract_ms

    def extract_ear_key(self, pcm_16k: np.ndarray) -> dict[str, Any]:
        """Extract calibrated ``512``-B ``bf16`` Whisper-Ear key and decoded affect."""
        t0 = time.perf_counter()
        feat, enc_ms = self.extract_encoder_features(pcm_16k)
        adapted = self.calibrator.transform(feat)
        packet_bytes, crc32 = self.chart.encode_packet_bytes(adapted)
        emotion, confidence, affect_probs = self.chart.decode_affect_from_packet_bytes(
            packet_bytes, expected_crc32=crc32
        )
        total_ms = max(enc_ms, float((time.perf_counter() - t0) * 1000.0))
        return {
            "emotion": emotion,
            "confidence": float(confidence),
            "affect_probs": affect_probs,
            "extract_ms": total_ms,
            "ear_key_bytes": len(packet_bytes),
            "packet_bytes": packet_bytes,
            "packet_crc32": crc32,
        }

    def fit_personal_voice_calibration(
        self,
        pcm_utterances: Sequence[np.ndarray],
        labels: Sequence[str],
    ) -> dict[str, Any]:
        """Extract features from 3-5 calibration utterances and update ``self.calibrator``."""
        if len(pcm_utterances) != len(labels):
            raise ValueError("pcm_utterances and labels counts must match")
        feats = [self.extract_encoder_features(pcm)[0] for pcm in pcm_utterances]
        return self.calibrator.fit_calibration(torch.stack(feats, dim=0), labels)

    def reset_stream(self) -> None:
        """Reset the rolling 250 ms streaming audio buffer and partial transcript."""
        self._pcm_chunks.clear()
        self._total_samples = 0
        self._last_decoded_samples = 0
        self._partial_transcript = ""
        self._mock_emitted_words = 0

    def _buffered_audio(self) -> np.ndarray:
        if not self._pcm_chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(self._pcm_chunks, axis=0)
        if audio.size > MAX_CONTEXT_SAMPLES:
            audio = audio[-MAX_CONTEXT_SAMPLES:]
        return np.ascontiguousarray(audio, dtype=np.float32)

    def _transcribe_audio_16k(self, audio_16k: np.ndarray) -> str:
        if audio_16k.size == 0:
            return ""
        if self.mock:
            n_windows = max(1, audio_16k.size // self.rolling_step_samples)
            words: list[str] = []
            for w_idx in range(n_windows):
                start = w_idx * self.rolling_step_samples
                end = min(audio_16k.size, start + self.rolling_step_samples)
                seg = audio_16k[start:end]
                rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
                if rms >= 0.008:
                    words.append(
                        _MOCK_TRANSCRIPT_VOCAB[w_idx % len(_MOCK_TRANSCRIPT_VOCAB)]
                    )
            return " ".join(words)

        if self._whisper_model is None:
            raise RuntimeError("WhisperEarEngine has been closed.")
        res = self._whisper_model.transcribe(
            audio_16k,
            language=self.language,
            fp16=self.device.startswith("cuda"),
            condition_on_previous_text=False,
            without_timestamps=True,
            beam_size=1,
            best_of=1,
        )
        return str(res.get("text", "")).strip()

    def feed_pcm_16k(self, chunk_f32: np.ndarray) -> dict[str, Any]:
        """Append a 16 kHz mono float32 PCM chunk into the rolling 250 ms buffer."""
        chunk = np.ascontiguousarray(
            np.asarray(chunk_f32, dtype=np.float32).reshape(-1)
        )
        if chunk.size > 0:
            self._pcm_chunks.append(chunk)
            self._total_samples += int(chunk.size)
        pending = self._total_samples - self._last_decoded_samples
        return {
            "buffered_samples": self._total_samples,
            "buffered_ms": float(self._total_samples * 1000.0 / WHISPER_SAMPLE_RATE),
            "pending_samples": pending,
            "ready_for_step": pending >= self.rolling_step_samples,
        }

    def step_rolling_decode(self, force: bool = False) -> dict[str, Any]:
        """Incrementally update partial transcript once >= 250 ms new audio arrives."""
        pending = self._total_samples - self._last_decoded_samples
        if not force and pending < self.rolling_step_samples:
            return {
                "updated": False,
                "partial_text": self._partial_transcript,
                "step_ms": 0.0,
                "buffered_ms": float(self._total_samples * 1000.0 / WHISPER_SAMPLE_RATE),
            }

        t0 = time.perf_counter()
        audio = self._buffered_audio()
        self._partial_transcript = self._transcribe_audio_16k(audio)
        self._last_decoded_samples = self._total_samples
        step_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "updated": True,
            "partial_text": self._partial_transcript,
            "step_ms": step_ms,
            "buffered_ms": float(self._total_samples * 1000.0 / WHISPER_SAMPLE_RATE),
        }

    def finalize_on_eot(self) -> dict[str, Any]:
        """Finalize tail transcript, extract 512-B Ear key on EOT, and reset buffer."""
        t0 = time.perf_counter()
        audio = self._buffered_audio()
        duration_ms = float(audio.size * 1000.0 / WHISPER_SAMPLE_RATE)

        if audio.size == 0:
            zero_pkt, zero_crc = pack_ear_key_bf16(np.zeros(PLATONIC_KEY_DIM, dtype=np.float32))
            self.reset_stream()
            return {
                "transcript": "",
                "emotion": self.chart.affect_labels[-1],
                "confidence": 1.0 / float(len(self.chart.affect_labels)),
                "affect_probs": {
                    emo: 1.0 / float(len(self.chart.affect_labels))
                    for emo in self.chart.affect_labels
                },
                "extract_ms": float((time.perf_counter() - t0) * 1000.0),
                "total_eot_ms": float((time.perf_counter() - t0) * 1000.0),
                "duration_ms": 0.0,
                "ear_key_bytes": len(zero_pkt),
                "packet_bytes": zero_pkt,
                "packet_crc32": zero_crc,
            }

        if self._total_samples > self._last_decoded_samples or not self._partial_transcript:
            transcript = self._transcribe_audio_16k(audio)
        else:
            transcript = self._partial_transcript

        key_info = self.extract_ear_key(audio)
        total_eot_ms = float((time.perf_counter() - t0) * 1000.0)
        self.reset_stream()
        return {
            "transcript": transcript,
            "emotion": key_info["emotion"],
            "confidence": key_info["confidence"],
            "affect_probs": key_info["affect_probs"],
            "extract_ms": key_info["extract_ms"],
            "total_eot_ms": total_eot_ms,
            "duration_ms": duration_ms,
            "ear_key_bytes": key_info["ear_key_bytes"],
            "packet_bytes": key_info["packet_bytes"],
            "packet_crc32": key_info["packet_crc32"],
        }

    def close(self) -> None:
        """Detach hooks, release Whisper weights, and clear CUDA cache."""
        self._remove_encoder_hooks()
        if getattr(self, "_whisper_model", None) is not None:
            del self._whisper_model
            self._whisper_model = None
        gc.collect()
        if not self.mock and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> WhisperEarEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "BACKCHANNEL_PHRASES",
    "HARD_STOP_PHRASES",
    "PersonalVoiceCalibrator",
    "ROLLING_STEP_MS",
    "ROLLING_STEP_SAMPLES",
    "STEER_MARKERS",
    "WHISPER_AFFECT_LABELS",
    "WHISPER_SAMPLE_RATE",
    "WhisperEarChart",
    "WhisperEarEngine",
    "classify_overlap_intent",
    "load_whisper_ear_chart",
    "pack_ear_key_bf16",
    "save_whisper_ear_chart",
    "summarize_hooked_blocks",
    "unpack_ear_key_bf16",
]
