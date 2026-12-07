"""Lexical-Null-Space Contrastive Word Stress Control for Qwen3-TTS.

Projects Brain-derived contrastive focus/salience deltas onto the orthogonal
complement ``P_perp = I - U_lex U_lex^T`` of Qwen3-TTS's vocabulary projection
subspace (``talker.text_projection(talker.get_text_embeddings()(ids))``), then
injects the stress shift exclusively at the focus word's token span during
talker prefill (``seq_len > 1``) while keeping ``instruct=""`` and leaving all
non-focus tokens and autoregressive codec decoding steps untouched.

CLI:
    python -m arcuate.platonic.nullspace_word_stress --out-dir results/sprint6_9 [--mock]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gc
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_TTS_DIR = _REPO_ROOT / "vendor" / "Qwen3-TTS"

DEFAULT_BRAIN_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_SPEAKER = "vivian"
DEFAULT_LANGUAGE = "English"
DEFAULT_OUT_DIR = Path("results/sprint6_9")

TTS_NUM_LAYERS = 24
TTS_HIDDEN_DIM = 2048
BRAIN_NUM_LAYERS = 28
BRAIN_HIDDEN_DIM = 2048
TTS_SAMPLE_RATE = 24000

DEFAULT_LEXICAL_RANK = 128
DEFAULT_BRAIN_LAYER = 16
DEFAULT_TTS_LAYER_BAND: tuple[int, ...] = (6, 10, 14, 18)
DEFAULT_INJECT_GAIN = 0.55

ARMS: tuple[str, ...] = (
    "neutral_baseline",
    "unprojected_stress_raw",
    "nullspace_projected_stress",
)

# 6 minimal pairs (12 total items) with identical words and instruct="" per pair,
# differing only in whether the early or late content word receives stress.
WORD_STRESS_PAIRS: tuple[dict[str, str], ...] = (
    {
        "pair_id": "pair_01",
        "text": "Deliver the blue folder to station four",
        "early_word": "blue",
        "late_word": "four",
        "instruct": "",
    },
    {
        "pair_id": "pair_02",
        "text": "Send the steel container before Tuesday",
        "early_word": "steel",
        "late_word": "Tuesday",
        "instruct": "",
    },
    {
        "pair_id": "pair_03",
        "text": "Check the yellow valve near sector nine",
        "early_word": "yellow",
        "late_word": "nine",
        "instruct": "",
    },
    {
        "pair_id": "pair_04",
        "text": "Move the heavy crate beside platform two",
        "early_word": "heavy",
        "late_word": "two",
        "instruct": "",
    },
    {
        "pair_id": "pair_05",
        "text": "Lock the silver cabinet after midnight",
        "early_word": "silver",
        "late_word": "midnight",
        "instruct": "",
    },
    {
        "pair_id": "pair_06",
        "text": "Carry the glass lantern across bridge five",
        "early_word": "glass",
        "late_word": "five",
        "instruct": "",
    },
)

_MOCK_LEXICAL_DRIFT_SUBSTITUTIONS: dict[str, str] = {
    "blue": "glue",
    "four": "floor",
    "steel": "steal",
    "tuesday": "choose",
    "yellow": "fellow",
    "nine": "line",
    "heavy": "levy",
    "two": "through",
    "silver": "sliver",
    "midnight": "midway",
    "glass": "grass",
    "five": "hive",
}


def build_word_stress_items(
    pairs: Sequence[dict[str, str]] = WORD_STRESS_PAIRS,
) -> list[dict[str, str]]:
    """Expand minimal-pair specs into the 12-item early/late stress evaluation set."""
    items: list[dict[str, str]] = []
    for pair in pairs:
        pair_id = str(pair["pair_id"])
        text = str(pair["text"])
        early_word = str(pair["early_word"])
        late_word = str(pair["late_word"])
        instruct = str(pair.get("instruct", ""))
        items.append(
            {
                "item_id": f"{pair_id}_early",
                "pair_id": pair_id,
                "text": text,
                "instruct": instruct,
                "target_side": "early",
                "focus_word": early_word,
                "contrast_word": late_word,
            }
        )
        items.append(
            {
                "item_id": f"{pair_id}_late",
                "pair_id": pair_id,
                "text": text,
                "instruct": instruct,
                "target_side": "late",
                "focus_word": late_word,
                "contrast_word": early_word,
            }
        )
    return items


WORD_STRESS_ITEMS: tuple[dict[str, str], ...] = tuple(build_word_stress_items())


def _pin_gpu1_env() -> dict[str, str]:
    """Pin GPU-1 isolation environment variables before torch is imported."""
    pinned = {
        "CUDA_VISIBLE_DEVICES": "1",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "NO_TORCH_COMPILE": "1",
    }
    for key, val in pinned.items():
        os.environ[key] = val
    env = os.environ.copy()
    env.update(pinned)
    return env


def _measure_lexical_orthogonality_impl(
    delta_raw: torch.Tensor,
    delta_proj: torch.Tensor,
    U_lex: torch.Tensor,
) -> dict[str, float]:
    """Measure prosodic energy retained vs. lexical subspace leakage reduction."""
    import torch

    if U_lex.ndim != 2:
        raise ValueError(f"Expected 2D U_lex [D, r], got shape {tuple(U_lex.shape)}")
    dim = int(U_lex.shape[0])
    if delta_raw.shape[-1] != dim or delta_proj.shape[-1] != dim:
        raise ValueError(
            f"Trailing dim mismatch: U_lex={dim}, delta_raw={delta_raw.shape[-1]}, delta_proj={delta_proj.shape[-1]}"
        )

    u64 = U_lex.detach().to(device="cpu", dtype=torch.float64)
    raw64 = delta_raw.detach().to(device="cpu", dtype=torch.float64).reshape(-1, dim)
    proj64 = delta_proj.detach().to(device="cpu", dtype=torch.float64).reshape(-1, dim)

    raw_energy = float((raw64 * raw64).sum().item())
    proj_energy = float((proj64 * proj64).sum().item())
    energy_kept_ratio = proj_energy / max(raw_energy, 1e-12)
    norm_kept_ratio = math.sqrt(max(proj_energy, 0.0)) / max(math.sqrt(max(raw_energy, 0.0)), 1e-12)

    raw_lex = raw64 @ u64
    proj_lex = proj64 @ u64

    raw_lex_energy = float((raw_lex * raw_lex).sum().item())
    proj_lex_energy = float((proj_lex * proj_lex).sum().item())

    raw_lex_energy_ratio = raw_lex_energy / max(raw_energy, 1e-12)
    proj_lex_energy_ratio = proj_lex_energy / max(proj_energy, 1e-12)
    raw_lex_norm_ratio = math.sqrt(max(raw_lex_energy, 0.0)) / max(
        math.sqrt(max(raw_energy, 0.0)), 1e-12
    )
    proj_lex_norm_ratio = math.sqrt(max(proj_lex_energy, 0.0)) / max(
        math.sqrt(max(proj_energy, 0.0)), 1e-12
    )

    max_dot_raw = float(raw_lex.abs().max().item()) if raw_lex.numel() > 0 else 0.0
    max_dot_proj = float(proj_lex.abs().max().item()) if proj_lex.numel() > 0 else 0.0

    leakage_drop = max(0.0, raw_lex_energy_ratio - proj_lex_energy_ratio)
    raw_lex_norm = math.sqrt(max(raw_lex_energy, 0.0))
    proj_lex_norm = math.sqrt(max(proj_lex_energy, 0.0))
    leakage_reduction_ratio = 1.0 - (proj_lex_norm / max(raw_lex_norm, 1e-12))

    return {
        "energy_kept_ratio": float(energy_kept_ratio),
        "norm_kept_ratio": float(norm_kept_ratio),
        "raw_lexical_energy_ratio": float(raw_lex_energy_ratio),
        "proj_lexical_energy_ratio": float(proj_lex_energy_ratio),
        "raw_lexical_norm_ratio": float(raw_lex_norm_ratio),
        "proj_lexical_norm_ratio": float(proj_lex_norm_ratio),
        "max_dot_with_vocab_raw": float(max_dot_raw),
        "max_dot_with_vocab": float(max_dot_proj),
        "lexical_leakage_drop": float(leakage_drop),
        "lexical_leakage_reduction_ratio": float(leakage_reduction_ratio),
    }


@dataclass
class LexicalNullspaceProjector:
    """Orthogonal projector ``P_perp = I - U_lex U_lex^T`` off lexical token directions."""

    U_lex: torch.Tensor
    mu_vocab: torch.Tensor
    singular_values: torch.Tensor
    rank: int
    explained_variance_ratio: float

    @classmethod
    def fit_from_token_embeddings(
        cls,
        E_vocab: torch.Tensor,
        rank: int = DEFAULT_LEXICAL_RANK,
    ) -> LexicalNullspaceProjector:
        """Extract top ``rank`` orthonormal right singular vectors via centered SVD."""
        import torch

        if E_vocab.ndim != 2:
            raise ValueError(f"Expected 2D E_vocab [V, D], got shape {tuple(E_vocab.shape)}")
        n_vocab, dim = int(E_vocab.shape[0]), int(E_vocab.shape[1])
        if n_vocab < 2 or dim < 1:
            raise ValueError(f"Invalid E_vocab shape {tuple(E_vocab.shape)}")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        e64 = E_vocab.detach().to(device="cpu", dtype=torch.float64)
        mu = e64.mean(dim=0)
        e_centered = e64 - mu
        _, s, vh = torch.linalg.svd(e_centered, full_matrices=False)

        eff_rank = min(int(rank), int(vh.shape[0]))
        u_lex = vh[:eff_rank, :].T.contiguous()
        total_var = float((s * s).sum().item())
        kept_var = float((s[:eff_rank] * s[:eff_rank]).sum().item())
        explained = kept_var / max(total_var, 1e-12)

        return cls(
            U_lex=u_lex,
            mu_vocab=mu,
            singular_values=s[:eff_rank].contiguous(),
            rank=eff_rank,
            explained_variance_ratio=float(explained),
        )

    def project_stress_delta(self, delta: torch.Tensor) -> torch.Tensor:
        """Project ``delta`` into the orthogonal complement ``delta - (delta @ U_lex) @ U_lex^T``."""
        import torch

        if delta.shape[-1] != self.U_lex.shape[0]:
            raise ValueError(
                f"Expected trailing dim {self.U_lex.shape[0]}, got {delta.shape[-1]}"
            )
        orig_dtype = delta.dtype
        u64 = self.U_lex.to(device=delta.device, dtype=torch.float64)
        d64 = delta.to(dtype=torch.float64)
        proj64 = d64 - (d64 @ u64) @ u64.T
        return proj64.to(dtype=orig_dtype)

    @staticmethod
    def measure_lexical_orthogonality(
        delta_raw: torch.Tensor,
        delta_proj: torch.Tensor,
        U_lex: torch.Tensor,
    ) -> dict[str, float]:
        """Compare retained energy against lexical subspace leakage before/after projection."""
        return _measure_lexical_orthogonality_impl(delta_raw, delta_proj, U_lex)


measure_lexical_orthogonality = LexicalNullspaceProjector.measure_lexical_orthogonality


def extract_talker_vocab_embeddings(tts: Any, batch_size: int = 4096) -> torch.Tensor:
    """Extract projected vocabulary embeddings ``talker.text_projection(get_text_embeddings()(ids))``."""
    import torch

    talker = tts.model.talker
    text_emb = talker.get_text_embeddings()
    text_proj = talker.text_projection
    vocab_size = int(text_emb.num_embeddings)
    device = talker.device

    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, vocab_size, batch_size):
            end = min(vocab_size, start + batch_size)
            ids = torch.arange(start, end, device=device, dtype=torch.long)
            proj = text_proj(text_emb(ids)).detach().float().cpu()
            chunks.append(proj)
    return torch.cat(chunks, dim=0)


def locate_focus_word_char_span(text: str, focus_word: str) -> tuple[int, int]:
    """Locate case-insensitive whole-word character span ``(start, end)`` of ``focus_word``."""
    pattern = re.compile(rf"\b{re.escape(focus_word)}\b", flags=re.IGNORECASE)
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"Focus word {focus_word!r} not found in text {text!r}")
    return int(match.start()), int(match.end())


def locate_focus_word_token_span(
    tokenizer: Any,
    text: str,
    focus_word: str,
    prefix_len: int = 0,
) -> tuple[int, int]:
    """Find token span ``[start, end)`` overlapping ``focus_word`` shifted by ``prefix_len``."""
    char_start, char_end = locate_focus_word_char_span(text, focus_word)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoded["input_ids"]
    offsets = encoded.get("offset_mapping")

    hit_indices: list[int] = []
    if offsets is not None:
        for idx, (s, e) in enumerate(offsets):
            if e > char_start and s < char_end:
                hit_indices.append(idx)
    else:
        prev_len = 0
        for idx in range(len(input_ids)):
            cur_text = tokenizer.decode(input_ids[: idx + 1], skip_special_tokens=False)
            cur_len = len(cur_text)
            if cur_len > char_start and prev_len < char_end:
                hit_indices.append(idx)
            prev_len = cur_len

    if not hit_indices:
        raise RuntimeError(
            f"Could not align focus word {focus_word!r} in tokenized text {text!r}"
        )
    return int(prefix_len + min(hit_indices)), int(prefix_len + max(hit_indices) + 1)


def compute_qwen3_tts_text_prefix_len(
    tts: Any,
    text: str,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
) -> tuple[int, int]:
    """Return ``(text_start_idx, n_text_tokens)`` in ``non_streaming_mode=True`` prefill."""
    full_prompt = tts._build_assistant_text(text)
    input_id = tts._tokenize_texts([full_prompt])[0]
    n_text = int(input_id[:, 3:-5].shape[1])

    tcfg = tts.model.config.talker_config
    lang_key = language.lower()
    lang_tokens = 3 if lang_key == "auto" else 4
    has_speaker = 1 if (speaker and speaker.lower() in getattr(tcfg, "spk_id", {})) else 0
    # 3 role tokens + codec_prefill(3|4) + speaker(0|1) + codec_pad(1)
    text_start = 3 + lang_tokens + has_speaker + 1
    return int(text_start), n_text


class TargetedWordStressHookManager:
    """Prefill-only hook injecting a stress delta exclusively on ``focus_span`` tokens.

    During autoregressive decoding (``hidden_states.shape[1] == 1``), hidden states
    pass through unmodified. During prompt prefill (``seq_len > 1``), only token
    positions ``[span_start, span_end)`` receive the normalized stress shift.
    """

    def __init__(
        self,
        layers: Sequence[Any],
        layer_deltas: dict[int, torch.Tensor],
        focus_span: tuple[int, int],
        gain: float = DEFAULT_INJECT_GAIN,
    ) -> None:
        self.layers = layers
        self.layer_deltas = layer_deltas
        self.focus_span = (int(focus_span[0]), int(focus_span[1]))
        self.gain = float(gain)
        self.handles: list[Any] = []
        self.prefill_calls: int = 0
        self.decode_calls: int = 0

    def _make_hook(self, delta_vec: torch.Tensor):
        import torch

        delta_cpu = delta_vec.detach().cpu().float().reshape(-1)

        def _hook(_mod: Any, _args: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hs = output[0] if is_tuple else output
            if hs.ndim != 3 or hs.shape[1] <= 1:
                if hs.ndim == 3 and hs.shape[1] == 1:
                    self.decode_calls += 1
                return output

            self.prefill_calls += 1
            seq_len = int(hs.shape[1])
            s_idx = max(0, min(self.focus_span[0], seq_len - 1))
            e_idx = max(s_idx + 1, min(self.focus_span[1], seq_len))

            delta = delta_cpu.to(device=hs.device, dtype=torch.float32)
            span_slice = hs[:, s_idx:e_idx, :].detach().float()
            hs_std = span_slice.std().clamp_min(1e-6)
            delta_std = delta.std().clamp_min(1e-6)
            norm_scale = hs_std / delta_std
            shift = (self.gain * norm_scale * delta).view(1, 1, -1).to(dtype=hs.dtype)

            hs_mod = hs.clone()
            hs_mod[:, s_idx:e_idx, :] = hs_mod[:, s_idx:e_idx, :] + shift
            if is_tuple:
                return (hs_mod,) + output[1:]
            return hs_mod

        return _hook

    def __enter__(self) -> TargetedWordStressHookManager:
        for layer_idx, delta_vec in self.layer_deltas.items():
            handle = self.layers[layer_idx].register_forward_hook(self._make_hook(delta_vec))
            self.handles.append(handle)
        return self

    def __exit__(self, *_: object) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


class _MockTalkerPrefillNet:
    """Lightweight CPU talker stub verifying focus-span-only prefill hook behavior."""

    def __init__(self, n_layers: int = TTS_NUM_LAYERS, hidden_dim: int = TTS_HIDDEN_DIM) -> None:
        import torch
        import torch.nn as nn

        class _IdentityBlock(nn.Module):
            def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor]:
                return (hs,)

        self.layers = nn.ModuleList([_IdentityBlock() for _ in range(n_layers)])
        self.hidden_dim = hidden_dim

    def run_prefill_and_decode_probe(
        self,
        seed: int,
        seq_len: int,
        focus_span: tuple[int, int],
        layer_indices: Sequence[int],
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, int]:
        import torch

        rng = torch.Generator(device="cpu").manual_seed(int(seed))
        base_hs = torch.randn((1, seq_len, self.hidden_dim), generator=rng, dtype=torch.float32)
        decode_hs = torch.randn((1, 1, self.hidden_dim), generator=rng, dtype=torch.float32)

        applied_deltas: dict[int, torch.Tensor] = {}
        non_focus_max_diff = 0.0
        s_idx, e_idx = focus_span

        for li in layer_indices:
            prefill_in = base_hs.clone()
            prefill_out = self.layers[li](prefill_in)[0]
            delta_span = (prefill_out[0, s_idx:e_idx, :] - prefill_in[0, s_idx:e_idx, :]).mean(dim=0)
            applied_deltas[int(li)] = delta_span

            if s_idx > 0:
                non_focus_max_diff = max(
                    non_focus_max_diff,
                    float((prefill_out[:, :s_idx, :] - prefill_in[:, :s_idx, :]).abs().max().item()),
                )
            if e_idx < seq_len:
                non_focus_max_diff = max(
                    non_focus_max_diff,
                    float((prefill_out[:, e_idx:, :] - prefill_in[:, e_idx:, :]).abs().max().item()),
                )

            decode_out = self.layers[li](decode_hs)[0]
            if not torch.allclose(decode_out, decode_hs, atol=1e-7):
                raise RuntimeError(f"Decode step perturbed at layer {li}")

        if non_focus_max_diff > 1e-6:
            raise RuntimeError(
                f"Non-focus tokens perturbed during prefill (max_diff={non_focus_max_diff})"
            )

        mean_delta = torch.stack(list(applied_deltas.values()), dim=0).mean(dim=0)
        return applied_deltas, mean_delta, 1


def _build_mock_stress_setup(
    seed: int = 42,
    rank: int = DEFAULT_LEXICAL_RANK,
    layer_band: Sequence[int] = DEFAULT_TTS_LAYER_BAND,
) -> dict[str, Any]:
    """Build deterministic mock vocabulary, Brain/TTS alignment, and contrastive deltas."""
    import torch

    from arcuate.platonic.procrustes import fit_whitened_procrustes

    rng = np.random.default_rng(seed)
    dim = TTS_HIDDEN_DIM
    n_vocab = 512

    # Structured lexical embeddings + orthonormal prosodic axis orthogonal to top lexical modes.
    q_full, _ = np.linalg.qr(rng.standard_normal((dim, rank + 16)))
    u_lex_true = q_full[:, :rank]
    u_prosody_true = q_full[:, rank]

    vocab_coeffs = rng.standard_normal((n_vocab, rank)) * np.linspace(3.5, 0.8, rank)[None, :]
    vocab_tail = rng.standard_normal((n_vocab, dim)) * 0.03
    e_vocab_np = vocab_coeffs @ u_lex_true.T + vocab_tail + rng.standard_normal((1, dim)) * 0.1
    e_vocab = torch.from_numpy(e_vocab_np.astype(np.float32))

    projector = LexicalNullspaceProjector.fit_from_token_embeddings(e_vocab, rank=rank)

    # Paired Brain -> TTS anchor calibration for fit_whitened_procrustes.
    n_anchors = 64
    q_rot, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    z_shared = rng.standard_normal((n_anchors, 48))
    b_basis, _ = np.linalg.qr(rng.standard_normal((dim, 48)))
    t_basis = np.column_stack([u_prosody_true, u_lex_true[:, :15], q_full[:, rank + 1 : rank + 16]])
    # Pad t_basis to 48 cols using remaining random orthonormal cols.
    extra_cols, _ = np.linalg.qr(rng.standard_normal((dim, 48 - t_basis.shape[1])))
    t_basis = np.column_stack([t_basis, extra_cols])

    x_brain = torch.from_numpy(
        (z_shared @ b_basis.T + 0.04 * rng.standard_normal((n_anchors, dim))).astype(np.float32)
    )
    y_tts = torch.from_numpy(
        (z_shared @ t_basis.T + 0.04 * rng.standard_normal((n_anchors, dim))).astype(np.float32)
    )
    whitened_map = fit_whitened_procrustes(x_brain, y_tts, alpha=0.5, gamma=1e-2)

    u_prosody_t = torch.from_numpy(u_prosody_true.astype(np.float32))
    u_lex_t = projector.U_lex.float()

    # Construct contrastive Brain focus deltas per item that map via whitened_map to
    # a strong prosody direction PLUS non-trivial lexical leakage along U_lex.
    op_pinv = torch.linalg.pinv(whitened_map.operator.float())
    pair_deltas_raw: dict[str, dict[int, torch.Tensor]] = {}
    pair_deltas_proj: dict[str, dict[int, torch.Tensor]] = {}
    ortho_reports: dict[str, dict[str, float]] = {}

    for idx, item in enumerate(WORD_STRESS_ITEMS):
        item_rng = np.random.default_rng(seed + 100 + idx)
        # Desired TTS target delta combines prosody salience + lexical interference from focus prompt.
        lex_weights = torch.from_numpy(item_rng.standard_normal(min(16, projector.rank)).astype(np.float32))
        lex_weights = lex_weights / lex_weights.norm().clamp_min(1e-6)
        lex_component = u_lex_t[:, : len(lex_weights)] @ lex_weights

        tts_desired = 1.15 * u_prosody_t + 1.05 * lex_component
        brain_delta = tts_desired @ op_pinv
        # Map back through whitened_map linear operator (equivalent to W(h_focus) - W(h_neutral)).
        delta_raw = (brain_delta @ whitened_map.operator.float()).detach()
        delta_proj = projector.project_stress_delta(delta_raw)

        ortho = measure_lexical_orthogonality(delta_raw, delta_proj, projector.U_lex)
        ortho_reports[item["item_id"]] = ortho
        pair_deltas_raw[item["item_id"]] = {int(l): delta_raw.clone() for l in layer_band}
        pair_deltas_proj[item["item_id"]] = {int(l): delta_proj.clone() for l in layer_band}

    return {
        "projector": projector,
        "whitened_map": whitened_map,
        "u_prosody": u_prosody_t,
        "pair_deltas_raw": pair_deltas_raw,
        "pair_deltas_proj": pair_deltas_proj,
        "orthogonality_per_item": ortho_reports,
        "q_rot": q_rot,
    }


def _synthesize_mock_word_stress_wav(
    text: str,
    target_side: str,
    prosody_drive: float,
    seed: int,
    sr: int = TTS_SAMPLE_RATE,
) -> np.ndarray:
    """Generate a deterministic 24 kHz voiced speech-like waveform with half-level stress."""
    rng = np.random.default_rng(seed)
    n_words = max(4, len(text.split()))
    duration_s = float(np.clip(0.32 * n_words, 1.8, 2.8))
    n_samples = int(round(duration_s * sr))
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float64)

    base_f0 = 186.0 + float(rng.uniform(-4.0, 4.0))
    # Smooth half-window profiles for early vs late focus contrast.
    mid = duration_s * 0.5
    early_env = np.exp(-0.5 * ((t - 0.28 * duration_s) / (0.14 * duration_s)) ** 2)
    late_env = np.exp(-0.5 * ((t - 0.74 * duration_s) / (0.14 * duration_s)) ** 2)

    drive = float(np.clip(prosody_drive, 0.0, 1.8))
    if drive <= 0.05:
        f0_contour = np.full_like(t, base_f0) + 1.5 * np.sin(2.0 * np.pi * 1.2 * t)
        amp_contour = np.ones_like(t) * 0.16
    elif target_side == "early":
        f0_contour = base_f0 + 46.0 * drive * early_env - 12.0 * drive * late_env
        amp_contour = 0.14 * (1.0 + 0.85 * drive * early_env - 0.18 * drive * late_env)
    else:
        f0_contour = base_f0 - 12.0 * drive * early_env + 46.0 * drive * late_env
        amp_contour = 0.14 * (1.0 - 0.18 * drive * early_env + 0.85 * drive * late_env)

    # Syllable-like amplitude modulation plus leading/trailing gentle fade.
    syllable_mod = 0.72 + 0.28 * np.sin(2.0 * np.pi * (n_words / duration_s) * t) ** 2
    fade = np.ones_like(t)
    fade_n = min(int(0.04 * sr), n_samples // 8)
    if fade_n > 0:
        fade[:fade_n] = np.linspace(0.0, 1.0, fade_n)
        fade[-fade_n:] = np.linspace(1.0, 0.0, fade_n)

    phase = 2.0 * np.pi * np.cumsum(f0_contour) / float(sr)
    voiced = (
        0.62 * np.sin(phase)
        + 0.26 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
    )
    # Keep tiny silence margins so midpoint trimming is exercised on realistic envelopes.
    silence_guard = np.where((t >= 0.03 * duration_s) & (t <= 0.97 * duration_s), 1.0, 0.02)
    wav = amp_contour * syllable_mod * fade * silence_guard * voiced
    wav += rng.normal(0.0, 0.002, size=n_samples)
    peak = float(np.max(np.abs(wav)))
    if peak > 0.85:
        wav = wav * (0.85 / peak)
    # Ensure exact symmetry at midpoint for neutral baseline if drive == 0.
    if drive <= 0.05 and len(wav) >= 2 * int(0.05 * sr):
        _ = mid
    return wav.astype(np.float32)


def _trim_active_speech(audio: np.ndarray, sr: int) -> np.ndarray:
    """Trim leading/trailing low-energy silence margins before half splitting."""
    if audio.size < int(0.4 * sr):
        return audio
    win = max(1, int(0.02 * sr))
    hop = max(1, int(0.01 * sr))
    if audio.size < win:
        return audio
    frames = np.lib.stride_tricks.sliding_window_view(audio, win)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    thresh = max(0.12 * float(np.max(rms)), 1e-4)
    active = np.where(rms >= thresh)[0]
    if active.size < 4:
        return audio
    start = int(active[0]) * hop
    end = min(audio.size, int(active[-1]) * hop + win)
    if end - start < int(0.25 * sr):
        return audio
    return audio[start:end]


def _segment_rms_and_f0_numpy(segment: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute segment RMS (dB) and median voiced F0 (Hz) via autocorrelation."""
    seg = np.asarray(segment, dtype=np.float32).reshape(-1)
    if seg.size == 0 or sr <= 0:
        return -80.0, 0.0

    rms_val = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))

    frame_len = min(2048, seg.size)
    hop_len = max(120, min(240, frame_len // 4))
    if seg.size < frame_len or frame_len < 256:
        return rms_db, 0.0

    frames = np.lib.stride_tricks.sliding_window_view(seg, frame_len)[::hop_len]
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    voiced_idx = np.where(frame_rms >= max(0.15 * float(np.max(frame_rms)), 1e-4))[0]
    if voiced_idx.size == 0:
        return rms_db, 0.0

    min_lag = max(2, int(sr / 480.0))
    max_lag = min(frame_len - 2, int(sr / 55.0))
    f0_vals: list[float] = []
    for idx in voiced_idx:
        fr = frames[idx]
        fr_zm = fr - float(np.mean(fr))
        fft_f = np.fft.rfft(fr_zm, n=2 * frame_len)
        ac = np.fft.irfft(fft_f * np.conj(fft_f))[:frame_len]
        if ac[0] <= 1e-9 or max_lag <= min_lag + 2:
            continue
        seg_ac = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(seg_ac))
        lag = float(min_lag + best_rel)
        if 0 < best_rel < len(seg_ac) - 1:
            y0, y1, y2 = (
                float(seg_ac[best_rel - 1]),
                float(seg_ac[best_rel]),
                float(seg_ac[best_rel + 1]),
            )
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                lag += 0.5 * (y0 - y2) / denom
        if lag > 0:
            f0_vals.append(float(sr / lag))

    f0_hz = float(np.median(np.asarray(f0_vals, dtype=np.float64))) if f0_vals else 0.0
    return rms_db, f0_hz


def _segment_rms_and_f0_librosa(segment: np.ndarray, sr: int) -> tuple[float, float]:
    """Compute segment RMS (dB) and median voiced F0 (Hz) using librosa.yin."""
    import librosa

    seg = np.asarray(segment, dtype=np.float32).reshape(-1)
    if seg.size == 0 or sr <= 0:
        return -80.0, 0.0
    rms_val = float(np.sqrt(np.mean(seg * seg) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))
    if seg.size < 512:
        return rms_db, 0.0

    f0 = librosa.yin(seg, fmin=55.0, fmax=480.0, sr=sr, frame_length=min(2048, seg.size))
    rms_frames = librosa.feature.rms(y=seg, frame_length=min(2048, seg.size))[0]
    n = min(len(f0), len(rms_frames))
    if n == 0:
        return rms_db, 0.0
    valid = (rms_frames[:n] >= max(0.12 * float(np.max(rms_frames[:n])), 1e-4)) & np.isfinite(
        f0[:n]
    )
    voiced_f0 = f0[:n][valid]
    voiced_f0 = voiced_f0[(voiced_f0 >= 60.0) & (voiced_f0 <= 460.0)]
    f0_hz = float(np.median(voiced_f0)) if voiced_f0.size > 0 else 0.0
    return rms_db, f0_hz


def evaluate_half_segment_contrast(wav_path: Path, mock: bool = False) -> dict[str, float]:
    """Compare early-half vs. late-half RMS (dB) and F0 (Hz) of a synthesized WAV."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration_s = float(audio.size / float(sr)) if sr > 0 else 0.0

    active = _trim_active_speech(audio, int(sr))
    mid = active.size // 2
    early_seg = active[:mid]
    late_seg = active[mid:]

    scorer = _segment_rms_and_f0_numpy if mock else _segment_rms_and_f0_librosa
    early_rms_db, early_f0_hz = scorer(early_seg, int(sr))
    late_rms_db, late_f0_hz = scorer(late_seg, int(sr))

    return {
        "duration_s": float(duration_s),
        "early_rms_db": float(early_rms_db),
        "late_rms_db": float(late_rms_db),
        "rms_contrast_db": float(early_rms_db - late_rms_db),
        "early_f0_hz": float(early_f0_hz),
        "late_f0_hz": float(late_f0_hz),
        "f0_contrast_hz": float(early_f0_hz - late_f0_hz),
    }


def _compute_word_wer(reference: str, hypothesis: str) -> float:
    """Compute normalized word error rate (Levenshtein distance / reference word count)."""
    ref_words = re.sub(r"[^\w\s]", "", reference.lower()).split()
    hyp_words = re.sub(r"[^\w\s]", "", hypothesis.lower()).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    dp = list(range(len(hyp_words) + 1))
    for i, rw in enumerate(ref_words, 1):
        new_dp = [i]
        for j, hw in enumerate(hyp_words, 1):
            cost = 0 if rw == hw else 1
            new_dp.append(min(dp[j] + 1, new_dp[j - 1] + 1, dp[j - 1] + cost))
        dp = new_dp
    return float(dp[-1] / float(len(ref_words)))


def _simulate_mock_transcript(
    text: str,
    focus_word: str,
    applied_delta: torch.Tensor | None,
    U_lex: torch.Tensor,
) -> str:
    """Simulate ASR transcript where high lexical leakage corrupts the stressed word."""
    if applied_delta is None:
        return text
    import torch

    d64 = applied_delta.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    u64 = U_lex.detach().to(device="cpu", dtype=torch.float64)
    total_norm = float(d64.norm().item())
    if total_norm <= 1e-8:
        return text
    lex_norm = float((d64 @ u64).norm().item())
    leakage_ratio = lex_norm / total_norm
    if leakage_ratio < 0.15:
        return text

    sub = _MOCK_LEXICAL_DRIFT_SUBSTITUTIONS.get(focus_word.lower(), "blank")
    pattern = re.compile(rf"\b{re.escape(focus_word)}\b", flags=re.IGNORECASE)
    return pattern.sub(sub, text, count=1)


def _extract_real_stress_vectors(
    mem_fraction: float,
    rank: int,
    brain_layer: int,
    tts_layer_band: Sequence[int],
    speaker: str,
    language: str,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]], dict[str, dict[str, float]], LexicalNullspaceProjector]:
    """Extract contrastive focus deltas from Qwen3-1.7B, map via Whitened Procrustes, and project off U_lex."""
    _pin_gpu1_env()
    if str(_QWEN3_TTS_DIR) not in sys.path:
        sys.path.insert(0, str(_QWEN3_TTS_DIR))

    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from arcuate.backends.beta_expressive import _patch_qwen3_tts_transformers5_compat
    from arcuate.platonic.procrustes import fit_whitened_procrustes
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    # 1. Extract contrastive Brain focus vectors from Qwen/Qwen3-1.7B.
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_BRAIN_MODEL_ID)
    brain = AutoModelForCausalLM.from_pretrained(
        DEFAULT_BRAIN_MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        use_kernels=False,
    )
    brain.eval()

    brain_captured: torch.Tensor | None = None

    def _brain_hook(_mod: Any, _args: Any, output: Any) -> None:
        nonlocal brain_captured
        hs = output[0] if isinstance(output, tuple) else output
        brain_captured = hs[0, -1, :].detach().float().cpu()

    handle = brain.model.layers[brain_layer].register_forward_hook(_brain_hook)
    brain_focus_vecs: list[torch.Tensor] = []
    brain_neutral_vecs: list[torch.Tensor] = []
    brain_deltas: dict[str, torch.Tensor] = {}

    try:
        with torch.inference_mode():
            for item in WORD_STRESS_ITEMS:
                focus_prompt = (
                    f"Speak this sentence placing strong vocal emphasis ONLY on the word "
                    f"'{item['focus_word']}': {item['text']}"
                )
                neutral_prompt = (
                    f"Speak this sentence in a flat, neutral tone without emphasizing any word: "
                    f"{item['text']}"
                )
                vecs: list[torch.Tensor] = []
                for prompt in (focus_prompt, neutral_prompt):
                    if hasattr(tokenizer, "apply_chat_template"):
                        rendered = tokenizer.apply_chat_template(
                            [{"role": "user", "content": prompt}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    else:
                        rendered = prompt
                    enc = tokenizer(rendered, return_tensors="pt").to("cuda:0")
                    brain_captured = None
                    brain(**enc, use_cache=False)
                    if brain_captured is None:
                        raise RuntimeError("Missing Qwen3-1.7B focus hook output")
                    vecs.append(brain_captured)
                h_focus, h_neutral = vecs
                brain_focus_vecs.append(h_focus)
                brain_neutral_vecs.append(h_neutral)
                brain_deltas[item["item_id"]] = h_focus - h_neutral
    finally:
        handle.remove()

    del brain
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load Qwen3-TTS-12Hz-1.7B-CustomVoice, fit U_lex, and fit Whitened Procrustes.
    tts = Qwen3TTSModel.from_pretrained(
        DEFAULT_TTS_MODEL_ID,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    _patch_qwen3_tts_transformers5_compat(tts)
    tts.model.eval()

    e_vocab = extract_talker_vocab_embeddings(tts)
    projector = LexicalNullspaceProjector.fit_from_token_embeddings(e_vocab, rank=rank)

    from arcuate.platonic.brain_to_tts_bridge import prepare_qwen3_tts_instruct_talker_inputs

    tts_layers = tts.model.talker.model.layers
    tts_captured: dict[int, torch.Tensor | None] = {int(l): None for l in tts_layer_band}
    current_pos = 0

    def _make_tts_hook(li: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            tts_captured[li] = hs[0, current_pos, :].detach().float().cpu()

        return _hook

    tts_handles = [tts_layers[int(l)].register_forward_hook(_make_tts_hook(int(l))) for l in tts_layer_band]
    tts_anchor_by_layer: dict[int, list[torch.Tensor]] = {int(l): [] for l in tts_layer_band}

    try:
        with torch.inference_mode():
            for item in WORD_STRESS_ITEMS:
                focus_ins = f"Emphasize ONLY the word {item['focus_word']} strongly."
                for ins in (focus_ins, "Speak calmly in a neutral tone."):
                    embeds, mask, pos, target_pos = prepare_qwen3_tts_instruct_talker_inputs(
                        tts,
                        text=item["text"],
                        instruct=ins,
                        speaker=speaker,
                        language=language,
                    )
                    current_pos = target_pos
                    for li in tts_layer_band:
                        tts_captured[int(li)] = None
                    tts.model.talker.model(
                        inputs_embeds=embeds,
                        attention_mask=mask,
                        position_ids=pos,
                        use_cache=False,
                    )
                    for li in tts_layer_band:
                        vec = tts_captured[int(li)]
                        if vec is None:
                            raise RuntimeError(f"Missing Qwen3-TTS anchor output at layer {li}")
                        tts_anchor_by_layer[int(li)].append(vec)
    finally:
        for h in tts_handles:
            h.remove()

    x_brain_anchors = torch.stack(
        [v for pair in zip(brain_focus_vecs, brain_neutral_vecs) for v in pair], dim=0
    )
    pair_deltas_raw: dict[str, dict[int, torch.Tensor]] = {item["item_id"]: {} for item in WORD_STRESS_ITEMS}
    pair_deltas_proj: dict[str, dict[int, torch.Tensor]] = {item["item_id"]: {} for item in WORD_STRESS_ITEMS}
    ortho_per_item: dict[str, dict[str, float]] = {}

    for li in tts_layer_band:
        y_tts_anchors = torch.stack(tts_anchor_by_layer[int(li)], dim=0)
        w_map = fit_whitened_procrustes(x_brain_anchors, y_tts_anchors, alpha=0.5, gamma=1e-2)
        op_f32 = w_map.operator.float()
        for item in WORD_STRESS_ITEMS:
            iid = item["item_id"]
            d_raw = brain_deltas[iid] @ op_f32
            d_proj = projector.project_stress_delta(d_raw)
            pair_deltas_raw[iid][int(li)] = d_raw
            pair_deltas_proj[iid][int(li)] = d_proj

    for item in WORD_STRESS_ITEMS:
        iid = item["item_id"]
        mean_raw = torch.stack(list(pair_deltas_raw[iid].values()), dim=0).mean(dim=0)
        mean_proj = torch.stack(list(pair_deltas_proj[iid].values()), dim=0).mean(dim=0)
        ortho_per_item[iid] = measure_lexical_orthogonality(mean_raw, mean_proj, projector.U_lex)

    del tts
    gc.collect()
    torch.cuda.empty_cache()

    return pair_deltas_raw, pair_deltas_proj, ortho_per_item, projector


def run_sprint6_word_stress_eval(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
    rank: int = DEFAULT_LEXICAL_RANK,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
    gain: float = DEFAULT_INJECT_GAIN,
    layer_band: Sequence[int] = DEFAULT_TTS_LAYER_BAND,
    brain_layer: int = DEFAULT_BRAIN_LAYER,
) -> dict[str, Any]:
    """Run the 3-arm lexical-null-space contrastive word-stress benchmark."""
    if not mock:
        _pin_gpu1_env()

    import torch

    out_root = Path(out_dir)
    wavs_root = out_root / "wavs_sprint6_stress"
    out_root.mkdir(parents=True, exist_ok=True)
    wavs_root.mkdir(parents=True, exist_ok=True)

    if mock:
        setup = _build_mock_stress_setup(seed=seed, rank=rank, layer_band=layer_band)
        projector: LexicalNullspaceProjector = setup["projector"]
        u_prosody: torch.Tensor = setup["u_prosody"]
        pair_deltas_raw: dict[str, dict[int, torch.Tensor]] = setup["pair_deltas_raw"]
        pair_deltas_proj: dict[str, dict[int, torch.Tensor]] = setup["pair_deltas_proj"]
        ortho_per_item: dict[str, dict[str, float]] = setup["orthogonality_per_item"]
        mock_net = _MockTalkerPrefillNet()
        tts: Any = None
    else:
        pair_deltas_raw, pair_deltas_proj, ortho_per_item, projector = _extract_real_stress_vectors(
            mem_fraction=mem_fraction,
            rank=rank,
            brain_layer=brain_layer,
            tts_layer_band=layer_band,
            speaker=speaker,
            language=language,
        )
        from arcuate.backends.beta_expressive import _patch_qwen3_tts_transformers5_compat
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

        if str(_QWEN3_TTS_DIR) not in sys.path:
            sys.path.insert(0, str(_QWEN3_TTS_DIR))
        tts = Qwen3TTSModel.from_pretrained(
            DEFAULT_TTS_MODEL_ID,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        _patch_qwen3_tts_transformers5_compat(tts)
        tts.model.eval()
        mock_net = None
        u_prosody = torch.zeros(TTS_HIDDEN_DIM)

    # Synthesize all 12 items x 3 arms = 36 WAVs.
    synthesized_records: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_dir = wavs_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(WORD_STRESS_ITEMS):
            iid = item["item_id"]
            text = item["text"]
            instruct = item["instruct"]
            focus_word = item["focus_word"]
            target_side = item["target_side"]
            item_seed = int(seed) + idx
            wav_path = arm_dir / f"{iid}.wav"

            if arm == "neutral_baseline":
                layer_deltas: dict[int, torch.Tensor] | None = None
            elif arm == "unprojected_stress_raw":
                layer_deltas = pair_deltas_raw[iid]
            else:
                layer_deltas = pair_deltas_proj[iid]

            t0 = time.perf_counter()
            if mock:
                assert mock_net is not None
                words = text.split()
                n_words = len(words)
                prefix_len = 9
                seq_len = prefix_len + n_words + 2
                word_idx = next(
                    i for i, w in enumerate(words) if re.sub(r"[^\w]", "", w).lower() == focus_word.lower()
                )
                focus_span = (prefix_len + word_idx, prefix_len + word_idx + 1)

                applied_mean: torch.Tensor | None = None
                if layer_deltas is not None:
                    with TargetedWordStressHookManager(
                        mock_net.layers,
                        layer_deltas,
                        focus_span=focus_span,
                        gain=gain,
                    ) as hook_mgr:
                        _, applied_mean, dec_ok = mock_net.run_prefill_and_decode_probe(
                            seed=item_seed,
                            seq_len=seq_len,
                            focus_span=focus_span,
                            layer_indices=list(layer_deltas.keys()),
                        )
                    if hook_mgr.prefill_calls != len(layer_deltas) or dec_ok != 1:
                        raise RuntimeError("Targeted prefill-only hook invariant failed")
                    prosody_cos = float(
                        torch.dot(applied_mean.float(), u_prosody.float()).item()
                        / max(float(applied_mean.float().norm().item()), 1e-6)
                    )
                    prosody_drive = max(0.0, prosody_cos * 1.45)
                else:
                    prosody_drive = 0.0

                pcm = _synthesize_mock_word_stress_wav(
                    text=text,
                    target_side=target_side,
                    prosody_drive=prosody_drive,
                    seed=item_seed,
                )
                sr = TTS_SAMPLE_RATE
                mock_transcript = _simulate_mock_transcript(
                    text=text,
                    focus_word=focus_word,
                    applied_delta=applied_mean,
                    U_lex=projector.U_lex,
                )
            else:
                text_start, _ = compute_qwen3_tts_text_prefix_len(
                    tts, text=text, speaker=speaker, language=language
                )
                focus_span = locate_focus_word_token_span(
                    tts.processor.tokenizer,
                    text=text,
                    focus_word=focus_word,
                    prefix_len=text_start,
                )
                torch.manual_seed(item_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(item_seed)

                if layer_deltas is not None:
                    with TargetedWordStressHookManager(
                        tts.model.talker.model.layers,
                        layer_deltas,
                        focus_span=focus_span,
                        gain=gain,
                    ):
                        wavs, raw_sr = tts.generate_custom_voice(
                            text=text,
                            speaker=speaker,
                            language=language,
                            instruct=instruct,
                            max_new_tokens=160,
                        )
                else:
                    wavs, raw_sr = tts.generate_custom_voice(
                        text=text,
                        speaker=speaker,
                        language=language,
                        instruct=instruct,
                        max_new_tokens=160,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                from arcuate.backends.beta_expressive import _resample_to_24k

                pcm = _resample_to_24k(wavs[0], int(raw_sr)) if wavs else np.zeros(0, dtype=np.float32)
                sr = TTS_SAMPLE_RATE
                mock_transcript = ""

            synth_ms = (time.perf_counter() - t0) * 1000.0
            sf.write(str(wav_path), pcm, sr)
            synthesized_records.append(
                {
                    "arm": arm,
                    "item_id": iid,
                    "pair_id": item["pair_id"],
                    "text": text,
                    "instruct": instruct,
                    "target_side": target_side,
                    "focus_word": focus_word,
                    "focus_token_span": [int(focus_span[0]), int(focus_span[1])],
                    "wav_path": str(wav_path),
                    "synth_ms": float(synth_ms),
                    "mock_transcript": mock_transcript,
                }
            )

    if not mock and tts is not None:
        del tts
        tts = None
        gc.collect()
        torch.cuda.empty_cache()

    whisper_eval: Any = None
    if not mock:
        from arcuate.turn_ears import WhisperEvaluator

        whisper_eval = WhisperEvaluator("tiny.en")

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    try:
        for rec in synthesized_records:
            wav_path = Path(rec["wav_path"])
            seg_metrics = evaluate_half_segment_contrast(wav_path, mock=mock)
            transcript = (
                str(rec["mock_transcript"])
                if mock
                else whisper_eval.transcribe_text(wav_path, language="en")
            )
            wer = _compute_word_wer(rec["text"], transcript)

            is_early = rec["target_side"] == "early"
            rms_flipped = bool(
                (seg_metrics["rms_contrast_db"] > 0.0)
                if is_early
                else (seg_metrics["rms_contrast_db"] < 0.0)
            )
            f0_flipped = bool(
                (seg_metrics["f0_contrast_hz"] > 0.0)
                if is_early
                else (seg_metrics["f0_contrast_hz"] < 0.0)
            )
            contrast_flipped = bool(rms_flipped and f0_flipped)

            per_arm_rows[rec["arm"]].append(
                {
                    "item_id": rec["item_id"],
                    "pair_id": rec["pair_id"],
                    "text": rec["text"],
                    "instruct": rec["instruct"],
                    "target_side": rec["target_side"],
                    "focus_word": rec["focus_word"],
                    "focus_token_span": rec["focus_token_span"],
                    "wav_path": rec["wav_path"],
                    "transcript": transcript,
                    "wer": float(wer),
                    "duration_s": float(seg_metrics["duration_s"]),
                    "early_rms_db": float(seg_metrics["early_rms_db"]),
                    "late_rms_db": float(seg_metrics["late_rms_db"]),
                    "rms_contrast_db": float(seg_metrics["rms_contrast_db"]),
                    "early_f0_hz": float(seg_metrics["early_f0_hz"]),
                    "late_f0_hz": float(seg_metrics["late_f0_hz"]),
                    "f0_contrast_hz": float(seg_metrics["f0_contrast_hz"]),
                    "rms_flipped": rms_flipped,
                    "f0_flipped": f0_flipped,
                    "contrast_flipped": contrast_flipped,
                    "synth_ms": float(rec["synth_ms"]),
                }
            )
    finally:
        if whisper_eval is not None:
            whisper_eval.close()

    neutral_by_id = {row["item_id"]: row for row in per_arm_rows["neutral_baseline"]}
    arm_summaries: dict[str, Any] = {}
    for arm in ARMS:
        rows = per_arm_rows[arm]
        early_rows = [r for r in rows if r["target_side"] == "early"]
        late_rows = [r for r in rows if r["target_side"] == "late"]

        adj_flips: list[bool] = []
        for r in rows:
            base = neutral_by_id[r["item_id"]]
            d_rms = r["rms_contrast_db"] - base["rms_contrast_db"]
            d_f0 = r["f0_contrast_hz"] - base["f0_contrast_hz"]
            if r["target_side"] == "early":
                adj_flips.append(bool(d_rms > 0.0 and d_f0 > 0.0))
            else:
                adj_flips.append(bool(d_rms < 0.0 and d_f0 < 0.0))

        arm_summaries[arm] = {
            "n_items": len(rows),
            "mean_wer": float(np.mean([r["wer"] for r in rows])),
            "early_mean_rms_contrast_db": float(np.mean([r["rms_contrast_db"] for r in early_rows])),
            "late_mean_rms_contrast_db": float(np.mean([r["rms_contrast_db"] for r in late_rows])),
            "early_mean_f0_contrast_hz": float(np.mean([r["f0_contrast_hz"] for r in early_rows])),
            "late_mean_f0_contrast_hz": float(np.mean([r["f0_contrast_hz"] for r in late_rows])),
            "rms_contrast_flip_acc": float(np.mean([float(r["rms_flipped"]) for r in rows])),
            "f0_contrast_flip_acc": float(np.mean([float(r["f0_flipped"]) for r in rows])),
            "contrast_flip_acc": float(np.mean([float(r["contrast_flipped"]) for r in rows])),
            "baseline_adjusted_contrast_flip_acc": float(np.mean([float(x) for x in adj_flips])),
            "mean_synth_ms": float(np.mean([r["synth_ms"] for r in rows])),
            "items": rows,
        }

    ortho_vals = list(ortho_per_item.values())
    ortho_summary = {
        "rank": int(projector.rank),
        "explained_variance_ratio": float(projector.explained_variance_ratio),
        "mean_energy_kept_ratio": float(np.mean([o["energy_kept_ratio"] for o in ortho_vals])),
        "mean_raw_lexical_energy_ratio": float(
            np.mean([o["raw_lexical_energy_ratio"] for o in ortho_vals])
        ),
        "mean_proj_lexical_energy_ratio": float(
            np.mean([o["proj_lexical_energy_ratio"] for o in ortho_vals])
        ),
        "mean_max_dot_with_vocab_raw": float(np.mean([o["max_dot_with_vocab_raw"] for o in ortho_vals])),
        "max_dot_with_vocab": float(np.max([o["max_dot_with_vocab"] for o in ortho_vals])),
        "mean_lexical_leakage_drop": float(np.mean([o["lexical_leakage_drop"] for o in ortho_vals])),
        "lexical_leakage_reduction_ratio": float(
            np.mean([o["lexical_leakage_reduction_ratio"] for o in ortho_vals])
        ),
        "per_item": ortho_per_item,
    }

    raw_arm = arm_summaries["unprojected_stress_raw"]
    proj_arm = arm_summaries["nullspace_projected_stress"]
    metrics_payload: dict[str, Any] = {
        "mock": bool(mock),
        "out_dir": str(out_root),
        "speaker": speaker,
        "language": language,
        "rank": int(projector.rank),
        "brain_layer": int(brain_layer),
        "layer_band_tts": [int(l) for l in layer_band],
        "inject_gain": float(gain),
        "seed": int(seed),
        "n_pairs": len(WORD_STRESS_PAIRS),
        "n_items": len(WORD_STRESS_ITEMS),
        "n_wavs_written": len(synthesized_records),
        "orthogonality": ortho_summary,
        "arms": arm_summaries,
        "comparison": {
            "wer_raw": float(raw_arm["mean_wer"]),
            "wer_projected": float(proj_arm["mean_wer"]),
            "wer_delta": float(raw_arm["mean_wer"] - proj_arm["mean_wer"]),
            "wer_preserved_better": bool(proj_arm["mean_wer"] < raw_arm["mean_wer"]),
            "lexical_leakage_reduction_ratio": float(ortho_summary["lexical_leakage_reduction_ratio"]),
            "contrast_flip_acc_raw": float(raw_arm["contrast_flip_acc"]),
            "contrast_flip_acc_projected": float(proj_arm["contrast_flip_acc"]),
        },
    }

    metrics_path = out_root / "sprint6_stress_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `arcuate.platonic.nullspace_word_stress`."""
    parser = argparse.ArgumentParser(
        description="Sprint 6B Lexical-Null-Space Contrastive Word Stress Evaluation"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for WAVs and sprint6_stress_metrics.json",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fast deterministic CPU mock mode without loading 1.7B models",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 VRAM cap")
    parser.add_argument(
        "--rank",
        type=int,
        default=DEFAULT_LEXICAL_RANK,
        help="Rank of lexical subspace U_lex projected out of stress deltas",
    )
    parser.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER, help="Qwen3-TTS speaker")
    parser.add_argument("--language", type=str, default=DEFAULT_LANGUAGE, help="Language")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_sprint6_word_stress_eval(
        out_dir=args.out_dir,
        mock=bool(args.mock),
        seed=int(args.seed),
        mem_fraction=float(args.mem_fraction),
        rank=int(args.rank),
        speaker=str(args.speaker),
        language=str(args.language),
    )
    logger.info(
        "Completed Sprint 6B word stress eval: n_wavs=%d, wer_raw=%.3f, wer_proj=%.3f, "
        "flip_acc_proj=%.3f, lex_red=%.6f",
        summary["n_wavs_written"],
        summary["comparison"]["wer_raw"],
        summary["comparison"]["wer_projected"],
        summary["comparison"]["contrast_flip_acc_projected"],
        summary["comparison"]["lexical_leakage_reduction_ratio"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
