"""Neuralese Brain-to-TTS Prosody Bridge on Qwen3-TTS-12Hz-1.7B-CustomVoice.

Maps brain hidden states (`brain_qwen3_states.pt`) into Qwen3-TTS talker middle-band
hidden spaces via regularized Whitened Procrustes (`2048-D`) and PCA-256 `bfloat16`
(`<= 512-byte` packet) Centered Procrustes, then injects the predicted style shift
exclusively during prompt prefill (`hidden_states.shape[1] > 1`) without perturbing
single-token autoregressive codec decoding (`seq_len == 1`).

CLI:
    python -m arcuate.platonic.brain_to_tts_bridge \\
        --brain-states results/sprint5_platonic/brain_qwen3_states.pt \\
        --out-dir results/sprint5_platonic [--mock]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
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
from typing import Any

import numpy as np
import soundfile as sf

from arcuate.platonic.procrustes import (
    PlatonicMap,
    WhitenedPlatonicMap,
    fit_centered_procrustes,
    fit_whitened_procrustes,
    retrieval_metrics,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_TTS_DIR = _REPO_ROOT / "vendor" / "Qwen3-TTS"

DEFAULT_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_SPEAKER = "vivian"
DEFAULT_LANGUAGE = "English"
DEFAULT_OUT_DIR = Path("results/sprint5_platonic")

TTS_NUM_LAYERS = 24
TTS_HIDDEN_DIM = 2048
TTS_SAMPLE_RATE = 24000
PCA_PACKET_RANK = 256
DEFAULT_LAYER_BAND: tuple[int, ...] = (4, 8, 12, 16)
CALIBRATION_GAINS: tuple[float, ...] = (0.65, 0.45, 0.25)

ARMS: tuple[str, ...] = (
    "neutral_no_key",
    "shuffled_key_control",
    "rotated_brain_key",
    "pca256_512byte_key",
    "token1_early_key",
    "oracle_text_instruct",
)

PROSODY_FEATURE_KEYS: tuple[str, ...] = (
    "f0_mean_hz",
    "f0_iqr_hz",
    "rms_db",
    "duration_s",
    "spectral_centroid_hz",
)

_MOCK_EMOTIONS: tuple[str, ...] = ("happy", "sad", "angry", "calm", "excited", "urgent")
_MOCK_INSTRUCTS: dict[str, str] = {
    "happy": "Speak with bright, cheerful warmth and upbeat conversational energy.",
    "sad": "Speak softly with low, subdued, sorrowful emotion and unhurried pace.",
    "angry": "Speak forcefully with sharp, intense frustration and firm emphasis.",
    "calm": "Speak gently in a soothing, composed, unhurried, reassuring tone.",
    "excited": "Speak with lively enthusiasm, wide pitch range, and bright vocal energy.",
    "urgent": "Speak crisply with alert urgency, brisk momentum, and focused intensity.",
    "whisper": "Speak in a soft, quiet, hushed whisper.",
    "neutral": "Speak in a clear, natural, balanced conversational tone.",
}
# Deltas relative to neutral baseline: [d_f0_hz, d_f0_iqr_hz, d_rms_db, d_dur_s, d_centroid_hz]
_MOCK_EMOTION_PROSODY: dict[str, tuple[float, float, float, float, float]] = {
    "happy": (42.0, 18.0, 2.5, -0.18, 420.0),
    "excited": (55.0, 25.0, 4.0, -0.25, 560.0),
    "angry": (32.0, 14.0, 5.0, -0.20, 640.0),
    "urgent": (38.0, 12.0, 3.5, -0.32, 480.0),
    "sad": (-34.0, -10.0, -4.5, 0.42, -360.0),
    "calm": (-24.0, -8.0, -3.0, 0.30, -280.0),
    "whisper": (-18.0, -12.0, -6.5, 0.35, -450.0),
    "neutral": (0.0, 0.0, 0.0, 0.0, 0.0),
}
_MOCK_ANCHOR_PHRASES: tuple[str, ...] = (
    "The morning ferry arrived right on schedule.",
    "Please leave the keys on the wooden counter.",
    "We finally finished restoring the old clock tower.",
    "Remember to bring an umbrella before stepping outside.",
    "That new melody stayed in my head all afternoon.",
    "Hold the elevator door for just one second.",
    "Fresh bread from the corner bakery smells wonderful.",
    "Check the pressure gauge before opening the valve.",
    "The mountain trail clears up past the timberline.",
    "Tell me what happened at the station tonight.",
    "Keep your voice low near the sleeping baby.",
    "Every single lantern along the harbor lit up.",
    "Let us review the itinerary before boarding.",
    "Watch out for the wet paint along the railing.",
    "Our team solved the hardest puzzle in record time.",
    "Wait right here until the rain stops pouring.",
    "Could you pass the ceramic bowl beside the stove?",
    "The observatory opens its dome at midnight.",
    "Never leave the glass vials near the edge.",
    "What an unforgettable view across the canyon.",
)
_MOCK_CAUSAL_TEXTS: tuple[str, ...] = (
    "The train pulls into the central platform in two minutes.",
    "Please set the fragile package carefully beside the doorway.",
    "We found the missing notebook tucked inside the drawer.",
    "Everyone gathered around the courtyard fountain before dusk.",
    "Double check the departure gate before heading upstairs.",
    "The autumn wind swept golden leaves across the avenue.",
    "She handed me a warm cup of tea after the hike.",
    "Stand clear of the yellow line while the doors close.",
    "Our neighbors invited us over for dinner this Friday.",
    "He quietly closed the heavy wooden shutters for the night.",
    "The concert hall erupted with applause after the encore.",
    "Keep both hands steady while carrying the soup pot.",
    "Sunlight streamed through the tall arched windows at noon.",
    "I cannot believe how quickly the whole project came together.",
    "Take a slow breath before reading the final announcement.",
    "Grab your coat right now before the ferry pulls away.",
)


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


def _get_field(item: Any, *keys: str, default: Any = "") -> Any:
    """Safely read the first matching field from a dict or object."""
    for key in keys:
        if isinstance(item, Mapping):
            if key in item and item[key] is not None:
                return item[key]
        elif hasattr(item, key):
            val = getattr(item, key)
            if val is not None:
                return val
    return default


def _pair_layer_band(
    layer_band: Sequence[int],
    n_brain_layers: int,
    n_tts_layers: int = TTS_NUM_LAYERS,
) -> list[tuple[int, int]]:
    """Pair TTS middle-band layers with proportional brain layer indices."""
    pairs: list[tuple[int, int]] = []
    seen_tts: set[int] = set()
    denom_tts = float(max(1, n_tts_layers - 1))
    for tts_l_raw in layer_band:
        tts_l = int(tts_l_raw)
        if not (0 <= tts_l < n_tts_layers):
            raise ValueError(f"TTS layer {tts_l} out of range [0, {n_tts_layers})")
        if tts_l in seen_tts:
            continue
        seen_tts.add(tts_l)
        brain_l = int(round(tts_l * (n_brain_layers - 1) / denom_tts))
        brain_l = min(n_brain_layers - 1, max(0, brain_l))
        pairs.append((tts_l, brain_l))
    if not pairs:
        raise ValueError("layer_band must contain at least one valid layer index")
    return pairs


@dataclass
class PCA256PacketMap:
    """Centered Procrustes map with explicit `<= 512-byte bf16` 256-PC wire simulation."""

    pca_map: PlatonicMap
    mu_b: Any
    basis_b: Any
    packet_rank: int
    packet_bytes: int

    @classmethod
    def from_fit(cls, pca_map: PlatonicMap, target_train: Any, rank: int = PCA_PACKET_RANK) -> PCA256PacketMap:
        """Build wire-simulated PCA-256 packet map from fitted `PlatonicMap`."""
        import torch

        t64 = target_train.detach().cpu().to(dtype=torch.float64)
        mu_b = pca_map.mu_b.detach().cpu().to(dtype=torch.float64)
        if pca_map.pca_b is not None:
            basis_b = pca_map.pca_b.detach().cpu().to(dtype=torch.float64)
        else:
            _, _, vh = torch.linalg.svd(t64 - mu_b, full_matrices=False)
            eff_rank = min(rank, int(vh.shape[0]), int(t64.shape[1]))
            basis_b = vh[:eff_rank, :].T.contiguous()
        eff_r = int(basis_b.shape[1])
        return cls(
            pca_map=pca_map,
            mu_b=mu_b,
            basis_b=basis_b,
            packet_rank=eff_r,
            packet_bytes=eff_r * 2,
        )

    def encode_packet_bf16(self, x: Any) -> Any:
        """Project `x` into `<= 256` principal coordinates and quantize to `bfloat16`."""
        import torch

        x64 = x.detach().cpu().to(dtype=torch.float64)
        if self.pca_map.pca_a is not None and self.pca_map.pca_b is not None:
            mu_a = self.pca_map.mu_a.detach().cpu().to(dtype=torch.float64)
            pca_a = self.pca_map.pca_a.detach().cpu().to(dtype=torch.float64)
            rot = self.pca_map.rotation.detach().cpu().to(dtype=torch.float64)
            coords = float(self.pca_map.scale) * (((x64 - mu_a) @ pca_a) @ rot)
        else:
            full_pred = self.pca_map.transform(x64)
            coords = (full_pred - self.mu_b) @ self.basis_b
        return coords.to(dtype=torch.bfloat16)

    def decode_packet(self, packet_bf16: Any) -> Any:
        """Reconstruct `2048-D` TTS residual prediction from quantized `bfloat16` packet."""
        import torch

        coords64 = packet_bf16.detach().cpu().to(dtype=torch.float64)
        return (self.mu_b + coords64 @ self.basis_b.T).to(dtype=torch.float32)

    def transform_via_wire(self, x: Any) -> Any:
        """Simulate `brain -> 512-byte bf16 packet -> TTS` round-trip transformation."""
        return self.decode_packet(self.encode_packet_bf16(x))


def _generate_mock_brain_states(brain_states_path: Path, seed: int = 42) -> Path:
    """Synthesize deterministic mock `brain_qwen3_states.pt` for CPU testing."""
    import torch

    brain_states_path.parent.mkdir(parents=True, exist_ok=True)
    n_layers = 36
    hidden_dim = TTS_HIDDEN_DIM
    latent_dim = 48

    rng = np.random.default_rng(seed)
    n_emotions = len(_MOCK_EMOTIONS)
    emo_vecs: dict[str, np.ndarray] = {}
    q_emo, _ = np.linalg.qr(rng.standard_normal((latent_dim, n_emotions)))
    for idx, emo in enumerate(_MOCK_EMOTIONS):
        emo_vecs[emo] = q_emo[:, idx].astype(np.float32)

    anchors: list[dict[str, Any]] = []
    anchor_latents = np.zeros((120, latent_dim), dtype=np.float32)
    for idx in range(120):
        emo = _MOCK_EMOTIONS[idx % n_emotions]
        phrase = _MOCK_ANCHOR_PHRASES[idx // n_emotions]
        anchors.append(
            {
                "anchor_id": f"anchor_{idx:03d}",
                "emotion": emo,
                "text": phrase,
                "instruct": _MOCK_INSTRUCTS[emo],
            }
        )
        text_vec = rng.standard_normal(latent_dim).astype(np.float32)
        text_vec /= float(np.linalg.norm(text_vec) + 1e-8)
        z = 0.85 * emo_vecs[emo] + 0.35 * text_vec
        anchor_latents[idx] = z / float(np.linalg.norm(z) + 1e-8)

    causal_tests: list[dict[str, Any]] = []
    causal_latents = np.zeros((16, latent_dim), dtype=np.float32)
    token1_latents = np.zeros((16, latent_dim), dtype=np.float32)
    for idx, text in enumerate(_MOCK_CAUSAL_TEXTS):
        emo = _MOCK_EMOTIONS[idx % n_emotions]
        causal_tests.append(
            {
                "case_id": f"case_{idx:02d}_{emo}",
                "emotion": emo,
                "text": text,
                "oracle_instruct": _MOCK_INSTRUCTS[emo],
            }
        )
        text_vec = rng.standard_normal(latent_dim).astype(np.float32)
        text_vec /= float(np.linalg.norm(text_vec) + 1e-8)
        early_noise = rng.standard_normal(latent_dim).astype(np.float32)
        early_noise /= float(np.linalg.norm(early_noise) + 1e-8)

        z_full = 0.88 * emo_vecs[emo] + 0.30 * text_vec
        z_tok1 = 0.72 * emo_vecs[emo] + 0.25 * text_vec + 0.28 * early_noise
        causal_latents[idx] = z_full / float(np.linalg.norm(z_full) + 1e-8)
        token1_latents[idx] = z_tok1 / float(np.linalg.norm(z_tok1) + 1e-8)

    q_base, _ = np.linalg.qr(rng.standard_normal((hidden_dim, latent_dim)))
    q_base = q_base[:, :latent_dim].astype(np.float32)

    anchor_states = np.zeros((120, n_layers, hidden_dim), dtype=np.float32)
    causal_states = np.zeros((16, n_layers, hidden_dim), dtype=np.float32)
    causal_token1_states = np.zeros((16, n_layers, hidden_dim), dtype=np.float32)

    for layer_idx in range(n_layers):
        depth = layer_idx / float(max(1, n_layers - 1))
        gain = 1.0 + 2.2 * float(np.exp(-((depth - 0.50) ** 2) / 0.12))
        noise_scale = 0.04 / float(np.sqrt(hidden_dim))
        l_rng = np.random.default_rng(seed + 500 + layer_idx)
        rot, _ = np.linalg.qr(l_rng.standard_normal((latent_dim, latent_dim)))
        proj = q_base @ rot.astype(np.float32)
        bias = l_rng.normal(0.0, 0.08, size=(1, hidden_dim)).astype(np.float32)

        anchor_states[:, layer_idx, :] = (
            bias + (anchor_latents @ proj.T) * gain + l_rng.normal(0.0, noise_scale, (120, hidden_dim)).astype(np.float32)
        )
        causal_states[:, layer_idx, :] = (
            bias + (causal_latents @ proj.T) * gain + l_rng.normal(0.0, noise_scale, (16, hidden_dim)).astype(np.float32)
        )
        causal_token1_states[:, layer_idx, :] = (
            bias + (token1_latents @ proj.T) * gain + l_rng.normal(0.0, noise_scale * 1.5, (16, hidden_dim)).astype(np.float32)
        )

    payload = {
        "anchor_states": torch.from_numpy(anchor_states),
        "causal_states": torch.from_numpy(causal_states),
        "causal_token1_states": torch.from_numpy(causal_token1_states),
        "anchors": anchors,
        "causal_tests": causal_tests,
        "lead_time_stats": {
            "mean_lead_tokens": 12.4,
            "mean_lead_ms": 420.0,
            "token1_emotion_acc": 0.875,
            "mock": True,
        },
        "mock": True,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
    }
    torch.save(payload, brain_states_path)
    return brain_states_path


def _load_brain_states(brain_states_path: Path, mock: bool, seed: int) -> dict[str, Any]:
    """Load `brain_qwen3_states.pt` (synthesizing mock payload if missing in `--mock`)."""
    import torch

    if not brain_states_path.is_file():
        if not mock:
            raise FileNotFoundError(f"Missing brain states file: {brain_states_path}")
        _generate_mock_brain_states(brain_states_path, seed=seed)

    payload = torch.load(brain_states_path, map_location="cpu", weights_only=False)
    required = ("anchor_states", "causal_states", "causal_token1_states", "anchors", "causal_tests")
    missing = [k for k in required if k not in payload]
    if missing:
        raise KeyError(f"brain_qwen3_states.pt missing keys: {missing}")

    return {
        "anchor_states": torch.as_tensor(payload["anchor_states"]).detach().cpu().float(),
        "causal_states": torch.as_tensor(payload["causal_states"]).detach().cpu().float(),
        "causal_token1_states": torch.as_tensor(payload["causal_token1_states"]).detach().cpu().float(),
        "anchors": list(payload["anchors"]),
        "causal_tests": list(payload["causal_tests"]),
        "lead_time_stats": dict(payload.get("lead_time_stats") or {}),
    }


def prepare_qwen3_tts_instruct_talker_inputs(
    tts: Any,
    text: str,
    instruct: str = "",
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
) -> tuple[Any, Any, Any, int]:
    """Build CustomVoice talker prefill `inputs_embeds` with optional `instruct` prepended.

    Prepends ``text_projection(get_text_embeddings()(instruct_ids))`` before the
    newline-sink assistant prompt embeddings (matching ``modeling_qwen3_tts.py:2102-2106``).
    """
    import torch

    from arcuate.platonic.probe_speech_key import prepare_qwen3_tts_talker_inputs

    sink_text = text if text.startswith("\n") else f"\n{text}"
    base_embeds, base_mask, base_pos, base_target_idx = prepare_qwen3_tts_talker_inputs(
        tts, sink_text, speaker=speaker, language=language
    )
    if not instruct:
        return base_embeds, base_mask, base_pos, base_target_idx

    talker = tts.model.talker
    device = talker.device
    instruct_ids = tts._tokenize_texts([tts._build_instruct_text(instruct)])[0].to(device)
    instruct_embed = talker.text_projection(talker.get_text_embeddings()(instruct_ids))
    talker_input_embeds = torch.cat([instruct_embed, base_embeds], dim=1)
    attention_mask = torch.ones((1, talker_input_embeds.shape[1]), dtype=torch.long, device=device)
    position_ids, _ = talker.get_rope_index(attention_mask)
    target_token_idx = base_target_idx + int(instruct_embed.shape[1])
    return talker_input_embeds, attention_mask, position_ids, target_token_idx


def _fast_orthogonal_matrix(d_in: int, d_out: int, rng: np.random.Generator) -> np.ndarray:
    """Build an exact semi-orthogonal `[d_in, d_out]` matrix via 64x64 QR blocks + permutation."""
    d_max = max(d_in, d_out)
    block = 64
    q_full = np.zeros((d_max, d_max), dtype=np.float32)
    for start in range(0, d_max, block):
        end = min(d_max, start + block)
        q_blk, _ = np.linalg.qr(rng.standard_normal((end - start, end - start)))
        q_full[start:end, start:end] = q_blk.astype(np.float32)
    perm_row = rng.permutation(d_max)
    perm_col = rng.permutation(d_max)
    return q_full[perm_row[:d_in]][:, perm_col[:d_out]]


def _synthesize_mock_tts_anchors(
    anchor_states: Any,
    out_path: Path,
    seed: int = 42,
) -> tuple[Any, float]:
    """Synthesize deterministic `[N, 24, 2048]` TTS anchor states aligned to brain layers."""
    import torch

    n_anchors, n_brain_layers, d_brain = anchor_states.shape
    tts_states = np.zeros((n_anchors, TTS_NUM_LAYERS, TTS_HIDDEN_DIM), dtype=np.float32)
    b_np = anchor_states.detach().cpu().numpy().astype(np.float32)

    for tts_l in range(TTS_NUM_LAYERS):
        brain_l = int(round(tts_l * (n_brain_layers - 1) / float(TTS_NUM_LAYERS - 1)))
        l_rng = np.random.default_rng(seed + 4000 + tts_l)
        rot = _fast_orthogonal_matrix(d_brain, TTS_HIDDEN_DIM, l_rng)

        b_slice = b_np[:, brain_l, :]
        b_mean = b_slice.mean(axis=0, keepdims=True)
        mu_tts = l_rng.normal(0.0, 0.10, size=(1, TTS_HIDDEN_DIM)).astype(np.float32)
        noise = l_rng.normal(0.0, 0.03 / float(np.sqrt(TTS_HIDDEN_DIM)), size=(n_anchors, TTS_HIDDEN_DIM)).astype(np.float32)
        tts_states[:, tts_l, :] = mu_tts + 1.15 * ((b_slice - b_mean) @ rot) + noise

    tensor_out = torch.from_numpy(tts_states)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tts_anchor_states": tensor_out,
            "n_layers": TTS_NUM_LAYERS,
            "hidden_dim": TTS_HIDDEN_DIM,
            "peak_vram_mib": 0.0,
            "mock": True,
        },
        out_path,
    )
    return tensor_out, 0.0


def _load_real_qwen3_tts(mem_fraction: float, device: str = "cuda:0") -> Any:
    """Load Qwen3-TTS-12Hz-1.7B-CustomVoice on GPU 1 with transformers-5 compat patches."""
    _pin_gpu1_env()
    if str(_QWEN3_TTS_DIR) not in sys.path:
        sys.path.insert(0, str(_QWEN3_TTS_DIR))

    from arcuate.backends.beta_expressive import _patch_qwen3_tts_transformers5_compat
    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        DEFAULT_TTS_MODEL_ID,
        device_map=device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    _patch_qwen3_tts_transformers5_compat(tts)
    tts.model.eval()
    return tts


def extract_or_load_tts_anchors(
    anchors: Sequence[Any],
    anchor_states: Any,
    out_dir: Path,
    mock: bool,
    mem_fraction: float,
    speaker: str,
    language: str,
    seed: int = 42,
) -> tuple[Any, Any, float]:
    """Load cached `tts_anchor_states.pt` or extract `[N, 24, 2048]` states from Qwen3-TTS."""
    import torch

    cache_path = out_dir / "tts_anchor_states.pt"
    n_anchors = len(anchors)
    tts: Any = None

    if cache_path.is_file():
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            "tts_anchor_states" in cached
            and tuple(cached["tts_anchor_states"].shape) == (n_anchors, TTS_NUM_LAYERS, TTS_HIDDEN_DIM)
            and bool(cached.get("mock", False)) == bool(mock)
        ):
            logger.info("Loaded cached TTS anchor states from %s", cache_path)
            if not mock:
                tts = _load_real_qwen3_tts(mem_fraction=mem_fraction)
            return cached["tts_anchor_states"].float(), tts, float(cached.get("peak_vram_mib", 0.0))

    if mock:
        tts_tensor, peak_vram = _synthesize_mock_tts_anchors(anchor_states, cache_path, seed=seed)
        return tts_tensor, None, peak_vram

    tts = _load_real_qwen3_tts(mem_fraction=mem_fraction)
    torch.cuda.reset_peak_memory_stats(0)

    layers = tts.model.talker.model.layers
    n_layers = len(layers)
    hidden_dim = int(tts.model.config.talker_config.hidden_size)
    tts_states = torch.empty((n_anchors, n_layers, hidden_dim), dtype=torch.float32)

    current_target_pos = 0
    captured: list[torch.Tensor | None] = [None] * n_layers

    def _make_hook(layer_idx: int):
        def _hook(_mod: Any, _args: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, tuple) else output
            captured[layer_idx] = hs[0, current_target_pos, :].detach().float().cpu()

        return _hook

    handles = [layer.register_forward_hook(_make_hook(i)) for i, layer in enumerate(layers)]
    try:
        with torch.inference_mode():
            for idx, item in enumerate(anchors):
                text = str(_get_field(item, "text", "prompt", "utterance", "phrase", "spoken_text"))
                instruct = str(_get_field(item, "instruct", "oracle_instruct", "style_instruct", "instruction"))
                inputs_embeds, attn_mask, pos_ids, target_pos = prepare_qwen3_tts_instruct_talker_inputs(
                    tts, text=text, instruct=instruct, speaker=speaker, language=language
                )
                current_target_pos = target_pos
                for li in range(n_layers):
                    captured[li] = None
                tts.model.talker.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                )
                for li in range(n_layers):
                    vec = captured[li]
                    if vec is None:
                        raise RuntimeError(f"Missing Qwen3-TTS anchor hook output at layer {li}")
                    tts_states[idx, li, :] = vec
    finally:
        for h in handles:
            h.remove()

    torch.cuda.synchronize()
    peak_vram_mib = float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "tts_anchor_states": tts_states,
            "n_layers": n_layers,
            "hidden_dim": hidden_dim,
            "speaker": speaker,
            "language": language,
            "peak_vram_mib": peak_vram_mib,
            "mock": False,
        },
        cache_path,
    )
    return tts_states, tts, peak_vram_mib


def _stratified_96_24_folds(
    emotions: Sequence[str], n_folds: int = 5, seed: int = 42
) -> list[tuple[list[int], list[int]]]:
    """Create deterministic stratified 5-fold (96 train / 24 val for N=120) splits."""
    rng = np.random.default_rng(seed)
    by_emo: dict[str, list[int]] = defaultdict(list)
    for idx, emo in enumerate(emotions):
        by_emo[str(emo)].append(idx)

    fold_vals: list[list[int]] = [[] for _ in range(n_folds)]
    for emo in sorted(by_emo):
        indices = list(by_emo[emo])
        rng.shuffle(indices)
        for pos, idx in enumerate(indices):
            fold_vals[pos % n_folds].append(idx)

    n_total = len(emotions)
    all_set = set(range(n_total))
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_folds):
        val_idx = sorted(fold_vals[f])
        train_idx = sorted(all_set - set(val_idx))
        folds.append((train_idx, val_idx))
    return folds


def _emotion_retrieval_metrics(
    y_hat: Any,
    y_val: Any,
    y_train: Any,
    train_emotions: Sequence[str],
    val_emotions: Sequence[str],
) -> dict[str, float]:
    """Compute item-level emotion NN Top-1/Top-5 and emotion-centroid Top-1/Top-5 retrieval."""
    import torch
    import torch.nn.functional as F

    yh = F.normalize(y_hat.detach().cpu().to(dtype=torch.float64), dim=-1, eps=1e-12)
    yv = F.normalize(y_val.detach().cpu().to(dtype=torch.float64), dim=-1, eps=1e-12)
    yt = y_train.detach().cpu().to(dtype=torch.float64)

    sim_items = yh @ yv.T
    k_item = min(5, sim_items.shape[1])
    topk_items = sim_items.topk(k_item, dim=1).indices.tolist()

    nn_top1 = 0
    nn_top5 = 0
    for q_idx, neighbors in enumerate(topk_items):
        q_emo = val_emotions[q_idx]
        if val_emotions[neighbors[0]] == q_emo:
            nn_top1 += 1
        if any(val_emotions[n_idx] == q_emo for n_idx in neighbors):
            nn_top5 += 1

    unique_emos = sorted(set(train_emotions) | set(val_emotions))
    centroids = []
    valid_emos = []
    for emo in unique_emos:
        mask = [i for i, e in enumerate(train_emotions) if e == emo]
        if not mask:
            continue
        valid_emos.append(emo)
        centroids.append(yt[mask].mean(dim=0))
    cent_mat = F.normalize(torch.stack(centroids, dim=0), dim=-1, eps=1e-12)
    sim_cent = yh @ cent_mat.T
    k_cent = min(5, len(valid_emos))
    topk_cent = sim_cent.topk(k_cent, dim=1).indices.tolist()

    cent_top1 = 0
    cent_top5 = 0
    for q_idx, c_indices in enumerate(topk_cent):
        q_emo = val_emotions[q_idx]
        if valid_emos[c_indices[0]] == q_emo:
            cent_top1 += 1
        if any(valid_emos[ci] == q_emo for ci in c_indices):
            cent_top5 += 1

    n_val = max(1, len(val_emotions))
    return {
        "emotion_nn_top1": nn_top1 / float(n_val),
        "emotion_nn_top5": nn_top5 / float(n_val),
        "emotion_centroid_top1": cent_top1 / float(n_val),
        "emotion_centroid_top5": cent_top5 / float(n_val),
    }


def _evaluate_96_24_cv(
    anchor_states: Any,
    tts_anchor_states: Any,
    anchors: Sequence[Any],
    layer_pairs: Sequence[tuple[int, int]],
    seed: int = 42,
) -> dict[str, Any]:
    """Run stratified 5-fold (96/24) CV across `layer_pairs` for Whitened and PCA-256 maps."""
    emotions = [str(_get_field(a, "emotion", "label", "tone", "category", default="neutral")) for a in anchors]
    folds = _stratified_96_24_folds(emotions, n_folds=5, seed=seed)

    results: dict[str, list[dict[str, Any]]] = {"whitened_procrustes": [], "pca256_bf16_procrustes": []}
    for tts_l, brain_l in layer_pairs:
        b_all = anchor_states[:, brain_l, :]
        t_all = tts_anchor_states[:, tts_l, :]

        fold_metrics_w: list[dict[str, float]] = []
        fold_metrics_p: list[dict[str, float]] = []
        for train_idx, val_idx in folds:
            b_tr, b_va = b_all[train_idx], b_all[val_idx]
            t_tr, t_va = t_all[train_idx], t_all[val_idx]
            tr_emos = [emotions[i] for i in train_idx]
            va_emos = [emotions[i] for i in val_idx]

            w_map = fit_whitened_procrustes(b_tr, t_tr, alpha=0.5, gamma=1e-2)
            y_hat_w = w_map.transform(b_va)
            m_w = retrieval_metrics(y_hat_w, t_va)
            m_w.update(_emotion_retrieval_metrics(y_hat_w, t_va, t_tr, tr_emos, va_emos))
            fold_metrics_w.append(m_w)

            p_map = fit_centered_procrustes(b_tr, t_tr, rank_pca=PCA_PACKET_RANK)
            pkt_map = PCA256PacketMap.from_fit(p_map, t_tr, rank=PCA_PACKET_RANK)
            y_hat_p = pkt_map.transform_via_wire(b_va)
            m_p = retrieval_metrics(y_hat_p, t_va)
            m_p.update(_emotion_retrieval_metrics(y_hat_p, t_va, t_tr, tr_emos, va_emos))
            fold_metrics_p.append(m_p)

        for key, f_list in (("whitened_procrustes", fold_metrics_w), ("pca256_bf16_procrustes", fold_metrics_p)):
            agg = {m_k: float(np.mean([f[m_k] for f in f_list])) for m_k in f_list[0]}
            agg["tts_layer"] = int(tts_l)
            agg["brain_layer"] = int(brain_l)
            results[key].append(agg)

    metric_keys = [
        "top1",
        "top5",
        "mean_cosine",
        "rel_l2_error",
        "emotion_nn_top1",
        "emotion_nn_top5",
        "emotion_centroid_top1",
        "emotion_centroid_top5",
    ]
    summary: dict[str, Any] = {}
    for method_key, per_layer in results.items():
        summary[method_key] = {
            "mean_across_band": {k: float(np.mean([row[k] for row in per_layer])) for k in metric_keys},
            "per_layer": per_layer,
        }
    summary["pca256_bf16_procrustes"]["packet_rank"] = min(PCA_PACKET_RANK, len(anchors) - 1, TTS_HIDDEN_DIM)
    summary["pca256_bf16_procrustes"]["packet_bytes"] = summary["pca256_bf16_procrustes"]["packet_rank"] * 2
    return summary


class PrefillStyleHookManager:
    """Prefill-only style trajectory hook manager on `talker.model.layers[l]`.

    Perturbs hidden states ONLY when ``hidden_states.shape[1] > 1`` (prompt prefill),
    leaving all single-token autoregressive codec decoding steps (``seq_len == 1``)
    completely untouched.
    """

    def __init__(
        self,
        layers: Sequence[Any],
        layer_vectors: dict[int, tuple[Any, Any]],
        gain: float,
    ) -> None:
        self.layers = layers
        self.layer_vectors = layer_vectors
        self.gain = float(gain)
        self.handles: list[Any] = []
        self.prefill_calls: int = 0
        self.decode_calls: int = 0

    def _make_hook(self, h_hat_l: Any, mu_tts_l: Any):
        import torch

        delta_base = (h_hat_l.detach().cpu().float() - mu_tts_l.detach().cpu().float()).reshape(-1)

        def _hook(_mod: Any, _args: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            hs = output[0] if is_tuple else output
            if hs.ndim != 3 or hs.shape[1] <= 1:
                if hs.ndim == 3 and hs.shape[1] == 1:
                    self.decode_calls += 1
                return output

            self.prefill_calls += 1
            delta = delta_base.to(device=hs.device, dtype=torch.float32)
            hs_std = hs.detach().float().std().clamp_min(1e-6)
            delta_std = delta.std().clamp_min(1e-6)
            norm_scale = hs_std / delta_std
            shift = (self.gain * norm_scale * delta).view(1, 1, -1).to(dtype=hs.dtype)
            hs_mod = hs + shift
            if is_tuple:
                return (hs_mod,) + output[1:]
            return hs_mod

        return _hook

    def __enter__(self) -> PrefillStyleHookManager:
        for layer_idx, (h_hat_l, mu_tts_l) in self.layer_vectors.items():
            handle = self.layers[layer_idx].register_forward_hook(self._make_hook(h_hat_l, mu_tts_l))
            self.handles.append(handle)
        return self

    def __exit__(self, *_: object) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _build_other_emotion_donors(emotions: Sequence[str], seed: int = 42) -> list[int]:
    """Assign each index a deterministic donor index from a different emotion."""
    n = len(emotions)
    if n <= 1:
        return [0] * n
    rng = np.random.default_rng(seed)
    donors: list[int] = []
    for i, emo in enumerate(emotions):
        candidates = [j for j, other in enumerate(emotions) if other != emo]
        if not candidates:
            candidates = [j for j in range(n) if j != i]
        donors.append(int(rng.choice(candidates)))
    return donors


def _is_audio_healthy(wav: np.ndarray, sr: int) -> tuple[bool, dict[str, float]]:
    """Verify generated audio is non-silent, non-clipping, finite, and >= 0.2 s."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sr <= 0 or not bool(np.isfinite(arr).all()):
        return False, {"duration_s": 0.0, "rms_db": -120.0, "peak_amp": 0.0, "clipped_ratio": 1.0}
    duration_s = float(arr.size / float(sr))
    peak_amp = float(np.max(np.abs(arr)))
    clipped_ratio = float(np.mean(np.abs(arr) >= 0.99))
    rms_val = float(np.sqrt(np.mean(arr**2) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))
    healthy = (
        duration_s >= 0.20
        and peak_amp > 1e-3
        and -45.0 < rms_db < -2.0
        and clipped_ratio < 0.05
    )
    return healthy, {
        "duration_s": duration_s,
        "rms_db": rms_db,
        "peak_amp": peak_amp,
        "clipped_ratio": clipped_ratio,
    }


def _mock_prosody_for_emotion(emotion: str) -> np.ndarray:
    """Return deterministic 5-D prosody delta for an emotion label."""
    key = emotion.strip().lower()
    if key in _MOCK_EMOTION_PROSODY:
        return np.array(_MOCK_EMOTION_PROSODY[key], dtype=np.float32)
    h = sum((i + 1) * ord(ch) for i, ch in enumerate(key)) % 360
    rad = math.radians(h)
    return np.array(
        [
            35.0 * math.sin(rad),
            15.0 * math.cos(rad),
            3.5 * math.sin(2.0 * rad),
            -0.25 * math.cos(rad),
            400.0 * math.sin(rad + 0.5),
        ],
        dtype=np.float32,
    )


def _mock_prosody_for_instruct(instruct: str, fallback_emotion: str) -> np.ndarray:
    """Map `oracle_instruct` text to mock prosody shift without peeking if instruct matches."""
    low = (instruct or "").lower()
    for emo in _MOCK_EMOTIONS:
        if low and (emo in low or any(w in low for w in _MOCK_INSTRUCTS[emo].lower().split()[:4])):
            pass
    for emo, tmpl in _MOCK_INSTRUCTS.items():
        if instruct.strip() == tmpl:
            return _mock_prosody_for_emotion(emo)
    return _mock_prosody_for_emotion(fallback_emotion)


class _MockTalkerNet:
    """Lightweight CPU mock talker with PyTorch layers exercising `PrefillStyleHookManager`."""

    def __init__(self, n_layers: int = TTS_NUM_LAYERS, hidden_dim: int = TTS_HIDDEN_DIM) -> None:
        import torch
        import torch.nn as nn

        class _IdLayer(nn.Module):
            def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor]:
                return (hs,)

        self.layers = nn.ModuleList([_IdLayer() for _ in range(n_layers)])
        self.hidden_dim = hidden_dim

    def run_prefill_and_decode_probe(
        self,
        seed: int,
        layer_indices: Sequence[int],
    ) -> tuple[dict[int, Any], int, int]:
        """Run a `[1, 8, D]` prefill pass and `[1, 1, D]` decode pass through layers."""
        import torch

        gen = torch.Generator().manual_seed(seed)
        hs = torch.randn((1, 8, self.hidden_dim), generator=gen, dtype=torch.float32) * 0.5
        residuals: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            cur = hs
            prev = hs.clone()
            for idx, layer in enumerate(self.layers):
                out = layer(cur)[0]
                if idx in layer_indices:
                    residuals[idx] = (out - prev).mean(dim=(0, 1)).detach().cpu()
                cur = out
                prev = cur.clone()
            # Exercise seq_len == 1 decode step to verify hook leaves it unperturbed.
            dec_in = torch.randn((1, 1, self.hidden_dim), generator=gen, dtype=torch.float32) * 0.5
            dec_out = dec_in
            for layer in self.layers:
                dec_out = layer(dec_out)[0]
            decode_unchanged = int(torch.allclose(dec_in, dec_out))
        return residuals, len(layer_indices), decode_unchanged


def _synthesize_mock_waveform(
    text: str,
    prosody_delta: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Synthesize clean 24 kHz harmonic speech-like waveform reflecting `prosody_delta`."""
    rng = np.random.default_rng(seed)
    n_words = max(3, len(text.split()))
    base_dur = 1.0 + 0.08 * n_words
    dur_s = float(np.clip(base_dur + float(prosody_delta[3]), 0.65, 3.8))
    n_samples = int(round(dur_s * TTS_SAMPLE_RATE))

    f0_mean = float(np.clip(165.0 + float(prosody_delta[0]), 85.0, 310.0))
    f0_iqr = float(np.clip(22.0 + float(prosody_delta[1]), 6.0, 80.0))
    target_rms_db = float(np.clip(-18.0 + float(prosody_delta[2]), -32.0, -8.0))
    centroid_shift = float(prosody_delta[4])

    t = np.arange(n_samples, dtype=np.float64) / float(TTS_SAMPLE_RATE)
    f0_amp = f0_iqr / 1.41421356
    phase0 = float(rng.uniform(0.0, 2.0 * math.pi))
    f0_t = f0_mean + f0_amp * np.sin(2.0 * math.pi * 1.6 * t + phase0)
    inst_phase = 2.0 * math.pi * np.cumsum(f0_t) / float(TTS_SAMPLE_RATE)

    # Higher centroid shift reduces harmonic roll-off tilt -> brighter spectrum.
    tilt = float(np.clip(1.35 - centroid_shift / 700.0, 0.45, 2.6))
    wav = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 9):
        amp_k = float(k) ** (-tilt)
        wav += amp_k * np.sin(k * inst_phase)

    syllable_env = 0.65 + 0.35 * np.sin(2.0 * math.pi * 3.2 * t + 0.4)
    fade_n = min(int(0.02 * TTS_SAMPLE_RATE), n_samples // 6)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n)
        syllable_env[:fade_n] *= ramp
        syllable_env[-fade_n:] *= ramp[::-1]

    wav *= syllable_env
    wav += rng.normal(0.0, 0.002, size=n_samples)

    cur_rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    target_rms = 10.0 ** (target_rms_db / 20.0)
    wav = wav * (target_rms / max(cur_rms, 1e-8))
    return np.clip(wav, -0.95, 0.95).astype(np.float32)


def _decode_mock_residual_to_prosody(
    residuals: dict[int, Any],
    emotion_centroids: dict[int, dict[str, Any]],
) -> np.ndarray:
    """Decode injected prefill tensor residual into 5-D prosody delta via anchor centroids."""
    import torch
    import torch.nn.functional as F

    if not residuals or not emotion_centroids:
        return np.zeros(5, dtype=np.float32)

    emos = sorted(next(iter(emotion_centroids.values())).keys())
    sim_scores = torch.zeros(len(emos), dtype=torch.float64)
    n_used = 0
    for layer_idx, res_vec in residuals.items():
        if layer_idx not in emotion_centroids:
            continue
        r_norm = F.normalize(res_vec.detach().cpu().to(dtype=torch.float64).unsqueeze(0), dim=-1, eps=1e-12)
        c_mat = torch.stack(
            [emotion_centroids[layer_idx][e].detach().cpu().to(dtype=torch.float64) for e in emos],
            dim=0,
        )
        c_mat = F.normalize(c_mat, dim=-1, eps=1e-12)
        sim_scores += (r_norm @ c_mat.T).squeeze(0)
        n_used += 1

    if n_used == 0:
        return np.zeros(5, dtype=np.float32)
    sim_scores /= float(n_used)
    weights = torch.softmax(sim_scores * 12.0, dim=0).numpy()
    out = np.zeros(5, dtype=np.float32)
    for w, emo in zip(weights, emos):
        out += float(w) * _mock_prosody_for_emotion(emo)
    return out


def _synthesize_single_case(
    case_idx: int,
    case: Any,
    arm: str,
    layer_vectors: dict[int, tuple[Any, Any]] | None,
    gain: float,
    speaker: str,
    language: str,
    mock: bool,
    tts: Any,
    mock_net: _MockTalkerNet | None,
    emotion_centroids: dict[int, dict[str, Any]] | None,
) -> tuple[np.ndarray, int, float]:
    """Synthesize one `(arm, case)` waveform with pinned `seed = 42 + case_idx`."""
    import torch

    text = str(_get_field(case, "text", "prompt", "utterance", "spoken_text"))
    instruct = str(_get_field(case, "oracle_instruct", "instruct", "style_instruct", "instruction"))
    emotion = str(_get_field(case, "emotion", "label", "tone", "category", default="neutral"))
    case_seed = 42 + case_idx

    t0 = time.perf_counter()
    if mock:
        if arm == "neutral_no_key":
            delta_p = np.zeros(5, dtype=np.float32)
        elif arm == "oracle_text_instruct":
            delta_p = _mock_prosody_for_instruct(instruct, emotion)
        else:
            assert mock_net is not None and layer_vectors is not None and emotion_centroids is not None
            with PrefillStyleHookManager(mock_net.layers, layer_vectors, gain=gain) as hook_mgr:
                residuals, _, dec_ok = mock_net.run_prefill_and_decode_probe(
                    seed=case_seed, layer_indices=list(layer_vectors.keys())
                )
            if hook_mgr.prefill_calls != len(layer_vectors) or dec_ok != 1:
                raise RuntimeError("Prefill-only hook invariant violated during mock synthesis")
            delta_p = _decode_mock_residual_to_prosody(residuals, emotion_centroids)
            gain_scale = float(np.clip(gain / 0.5, 0.4, 1.3))
            delta_p = delta_p * gain_scale
        wav = _synthesize_mock_waveform(text=text, prosody_delta=delta_p, seed=case_seed)
        synth_ms = (time.perf_counter() - t0) * 1000.0
        return wav, TTS_SAMPLE_RATE, synth_ms

    torch.manual_seed(case_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(case_seed)

    use_instruct = instruct if arm == "oracle_text_instruct" else ""
    layers = tts.model.talker.model.layers
    if layer_vectors:
        with PrefillStyleHookManager(layers, layer_vectors, gain=gain):
            wavs, sr = tts.generate_custom_voice(
                text=text,
                speaker=speaker,
                language=language,
                instruct=use_instruct,
                max_new_tokens=160,
            )
    else:
        wavs, sr = tts.generate_custom_voice(
            text=text,
            speaker=speaker,
            language=language,
            instruct=use_instruct,
            max_new_tokens=160,
        )

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    synth_ms = (time.perf_counter() - t0) * 1000.0

    from arcuate.backends.beta_expressive import _resample_to_24k

    pcm = _resample_to_24k(wavs[0], int(sr)) if wavs else np.zeros(0, dtype=np.float32)
    return pcm, TTS_SAMPLE_RATE, synth_ms


def _calibrate_inject_gain(
    requested_gain: float,
    first_case: Any,
    first_layer_vectors: dict[int, tuple[Any, Any]],
    speaker: str,
    language: str,
    mock: bool,
    tts: Any,
    mock_net: _MockTalkerNet | None,
    emotion_centroids: dict[int, dict[str, Any]] | None,
) -> tuple[float, dict[str, Any]]:
    """Run 1-prompt stability calibration across `CALIBRATION_GAINS` if clipping/silence occurs."""
    candidates: list[float] = [float(requested_gain)]
    for g in CALIBRATION_GAINS:
        if all(abs(g - prev) > 1e-6 for prev in candidates):
            candidates.append(float(g))

    trials: list[dict[str, Any]] = []
    chosen = float(requested_gain)
    found = False

    for cand_gain in candidates:
        wav, sr, _ = _synthesize_single_case(
            case_idx=0,
            case=first_case,
            arm="rotated_brain_key",
            layer_vectors=first_layer_vectors,
            gain=cand_gain,
            speaker=speaker,
            language=language,
            mock=mock,
            tts=tts,
            mock_net=mock_net,
            emotion_centroids=emotion_centroids,
        )
        healthy, stats = _is_audio_healthy(wav, sr)
        trials.append({"gain": cand_gain, "healthy": healthy, **stats})
        if healthy:
            chosen = cand_gain
            found = True
            break

    if not found:
        chosen = float(CALIBRATION_GAINS[-1])

    return chosen, {
        "requested_gain": float(requested_gain),
        "calibrated_gain": float(chosen),
        "trials": trials,
    }


def _fast_numpy_acoustics(wav_path: Path) -> dict[str, float]:
    """Compute F0 mean/IQR, RMS dB, duration, and spectral centroid using fast NumPy FFTs."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    n_samples = len(audio)
    duration_s = float(n_samples / float(sr)) if sr > 0 else 0.0
    rms_val = float(np.sqrt(np.mean(audio**2) + 1e-12)) if n_samples > 0 else 0.0
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))

    frame_len = 2048
    hop_len = 240
    if n_samples < frame_len or sr <= 0:
        return {
            "f0_mean_hz": 0.0,
            "f0_iqr_hz": 0.0,
            "rms_db": rms_db,
            "duration_s": duration_s,
            "spectral_centroid_hz": 0.0,
        }

    n_frames = 1 + (n_samples - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len][:n_frames]
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak_rms = float(np.max(frame_rms))
    voiced_idx = np.where(frame_rms >= max(0.15 * peak_rms, 1e-4))[0]

    if voiced_idx.size == 0:
        return {
            "f0_mean_hz": 0.0,
            "f0_iqr_hz": 0.0,
            "rms_db": rms_db,
            "duration_s": duration_s,
            "spectral_centroid_hz": 0.0,
        }

    hann = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / float(sr))
    min_lag = max(2, int(sr / 480.0))
    max_lag = min(frame_len - 2, int(sr / 55.0))

    f0_vals: list[float] = []
    centroids: list[float] = []
    for idx in voiced_idx:
        fr = frames[idx]
        spec = np.abs(np.fft.rfft(fr * hann))
        spec_sum = float(np.sum(spec))
        if spec_sum > 1e-9:
            centroids.append(float(np.sum(freqs * spec) / spec_sum))

        fr_zm = fr - float(np.mean(fr))
        fft_f = np.fft.rfft(fr_zm, n=2 * frame_len)
        ac = np.fft.irfft(fft_f * np.conj(fft_f))[:frame_len]
        if ac[0] <= 1e-9 or max_lag <= min_lag + 2:
            continue
        seg = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(seg))
        lag = float(min_lag + best_rel)
        if 0 < best_rel < len(seg) - 1:
            y0, y1, y2 = float(seg[best_rel - 1]), float(seg[best_rel]), float(seg[best_rel + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                lag += 0.5 * (y0 - y2) / denom
        if lag > 0:
            f0_vals.append(float(sr / lag))

    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    return {
        "f0_mean_hz": float(np.mean(f0_arr)) if f0_arr.size else 0.0,
        "f0_iqr_hz": float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25)) if f0_arr.size else 0.0,
        "rms_db": rms_db,
        "duration_s": duration_s,
        "spectral_centroid_hz": float(np.mean(centroids)) if centroids else 0.0,
    }


def _real_librosa_acoustics(wav_path: Path) -> dict[str, float]:
    """Compute F0, RMS, duration via `arcuate.bench.metrics.score_acoustics` + spectral centroid."""
    import librosa

    from arcuate.bench.metrics import score_acoustics

    base = score_acoustics(wav_path)
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size >= 512 and sr > 0:
        cent = librosa.feature.spectral_centroid(y=audio, sr=int(sr))[0]
        rms = librosa.feature.rms(y=audio)[0]
        n = min(len(cent), len(rms))
        active = rms[:n] >= max(0.05 * float(np.max(rms[:n])), 1e-4)
        sc_hz = float(np.mean(cent[:n][active])) if np.any(active) else float(np.mean(cent))
    else:
        sc_hz = 0.0

    return {
        "f0_mean_hz": float(base["f0_mean_hz"]),
        "f0_iqr_hz": float(base["f0_iqr_hz"]),
        "rms_db": float(base["rms_db"]),
        "duration_s": float(base["duration_s"]),
        "spectral_centroid_hz": sc_hz,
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


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D numpy vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _compute_prosody_shift_metrics(
    per_arm_rows: dict[str, list[dict[str, Any]]],
    emotions: Sequence[str],
) -> tuple[dict[str, Any], list[float]]:
    """Compute Acoustic Prosody Shift Cosine & per-emotion separation accuracy across arms."""
    n_cases = len(emotions)
    feat_by_arm: dict[str, np.ndarray] = {}
    for arm, rows in per_arm_rows.items():
        mat = np.array([[float(row[k]) for k in PROSODY_FEATURE_KEYS] for row in rows], dtype=np.float64)
        feat_by_arm[arm] = mat

    feat_neutral = feat_by_arm["neutral_no_key"]
    feat_oracle = feat_by_arm["oracle_text_instruct"]
    std_oracle = np.maximum(np.std(feat_oracle - feat_neutral, axis=0), 1e-6)
    delta_oracle = (feat_oracle - feat_neutral) / std_oracle
    delta_shuffled = (feat_by_arm["shuffled_key_control"] - feat_neutral) / std_oracle

    unique_emos = sorted(set(emotions))
    emo_centroids: dict[str, np.ndarray] = {}
    for emo in unique_emos:
        idxs = [i for i, e in enumerate(emotions) if e == emo]
        emo_centroids[emo] = np.mean(delta_oracle[idxs], axis=0)

    arm_summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = per_arm_rows[arm]
        delta_arm = (feat_by_arm[arm] - feat_neutral) / std_oracle

        cos_vs_oracle: list[float] = []
        cos_vs_centroid: list[float] = []
        cent_correct = 0
        closer_than_shuf_oracle = 0
        closer_than_shuf_centroid = 0

        for i in range(n_cases):
            emo_i = emotions[i]
            c_oracle = _cosine_np(delta_arm[i], delta_oracle[i])
            c_shuf_oracle = _cosine_np(delta_shuffled[i], delta_oracle[i])
            c_cent = _cosine_np(delta_arm[i], emo_centroids[emo_i])
            c_shuf_cent = _cosine_np(delta_shuffled[i], emo_centroids[emo_i])

            cos_vs_oracle.append(c_oracle)
            cos_vs_centroid.append(c_cent)

            best_emo = max(unique_emos, key=lambda e: _cosine_np(delta_arm[i], emo_centroids[e]))
            if best_emo == emo_i:
                cent_correct += 1
            if c_oracle > c_shuf_oracle:
                closer_than_shuf_oracle += 1
            if c_cent > c_shuf_cent:
                closer_than_shuf_centroid += 1

        summary_row: dict[str, Any] = {
            "n_cases": n_cases,
            "mean_f0_mean_hz": float(np.mean([r["f0_mean_hz"] for r in rows])),
            "mean_f0_iqr_hz": float(np.mean([r["f0_iqr_hz"] for r in rows])),
            "mean_rms_db": float(np.mean([r["rms_db"] for r in rows])),
            "mean_duration_s": float(np.mean([r["duration_s"] for r in rows])),
            "mean_spectral_centroid_hz": float(np.mean([r["spectral_centroid_hz"] for r in rows])),
            "mean_wer_vs_text": float(np.mean([r["wer_vs_text"] for r in rows])),
            "mean_synth_ms": float(np.mean([r["synth_ms"] for r in rows])),
            "prosody_shift_cosine": 0.0 if arm == "neutral_no_key" else float(np.mean(cos_vs_oracle)),
            "prosody_centroid_cosine": 0.0 if arm == "neutral_no_key" else float(np.mean(cos_vs_centroid)),
            "emotion_centroid_top1_acc": 0.0 if arm == "neutral_no_key" else float(cent_correct / max(1, n_cases)),
            "closer_to_oracle_than_shuffled_rate": (
                0.0 if arm in ("neutral_no_key", "shuffled_key_control") else float(closer_than_shuf_oracle / max(1, n_cases))
            ),
            "closer_to_target_centroid_than_shuffled_rate": (
                0.0 if arm in ("neutral_no_key", "shuffled_key_control") else float(closer_than_shuf_centroid / max(1, n_cases))
            ),
            "cases": rows,
        }
        arm_summary[arm] = summary_row

    return arm_summary, [float(v) for v in std_oracle]


def run_brain_to_tts_experiment(
    brain_states_path: str | Path,
    out_dir: str | Path,
    mock: bool = False,
    mem_fraction: float = 0.88,
    layer_band: tuple[int, ...] = DEFAULT_LAYER_BAND,
    inject_gain: float = 0.5,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full Neuralese Brain-to-TTS prosody transfer & evaluation pipeline."""
    if not mock:
        _pin_gpu1_env()
    import torch

    brain_path = Path(brain_states_path)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wavs_root = out_root / "wavs_brain_to_tts"

    # 1. Load brain_qwen3_states.pt
    brain_data = _load_brain_states(brain_path, mock=mock, seed=seed)
    anchor_states = brain_data["anchor_states"]
    causal_states = brain_data["causal_states"]
    causal_token1_states = brain_data["causal_token1_states"]
    anchors = brain_data["anchors"]
    causal_tests = brain_data["causal_tests"]
    lead_time_stats = brain_data["lead_time_stats"]

    n_brain_layers = int(anchor_states.shape[1])

    # 2. Extract or load tts_anchor_states [120, 24, 2048]
    tts_anchor_states, tts, peak_vram_mib = extract_or_load_tts_anchors(
        anchors=anchors,
        anchor_states=anchor_states,
        out_dir=out_root,
        mock=mock,
        mem_fraction=mem_fraction,
        speaker=speaker,
        language=language,
        seed=seed,
    )

    # 3. Map Selection, 96/24 Cross-Validation & Full Procrustes Fitting
    layer_pairs = _pair_layer_band(layer_band, n_brain_layers=n_brain_layers, n_tts_layers=int(tts_anchor_states.shape[1]))
    cv_metrics = _evaluate_96_24_cv(
        anchor_states=anchor_states,
        tts_anchor_states=tts_anchor_states,
        anchors=anchors,
        layer_pairs=layer_pairs,
        seed=seed,
    )

    whitened_maps: dict[int, WhitenedPlatonicMap] = {}
    pca256_maps: dict[int, PCA256PacketMap] = {}
    mu_tts_by_layer: dict[int, Any] = {}
    emotion_centroids: dict[int, dict[str, Any]] = {}
    anchor_emotions = [
        str(_get_field(a, "emotion", "label", "tone", "category", default="neutral")) for a in anchors
    ]

    for tts_l, brain_l in layer_pairs:
        b_l = anchor_states[:, brain_l, :]
        t_l = tts_anchor_states[:, tts_l, :]
        whitened_maps[tts_l] = fit_whitened_procrustes(b_l, t_l, alpha=0.5, gamma=1e-2)
        p_map = fit_centered_procrustes(b_l, t_l, rank_pca=PCA_PACKET_RANK)
        pca256_maps[tts_l] = PCA256PacketMap.from_fit(p_map, t_l, rank=PCA_PACKET_RANK)
        mu_tts_l = t_l.mean(dim=0)
        mu_tts_by_layer[tts_l] = mu_tts_l

        emo_map: dict[str, Any] = {}
        for emo in sorted(set(anchor_emotions)):
            idxs = [i for i, e in enumerate(anchor_emotions) if e == emo]
            emo_map[emo] = (t_l[idxs] - mu_tts_l).mean(dim=0)
        emotion_centroids[tts_l] = emo_map

    # 4. Prepare per-arm, per-case layer vectors & calibrate injection gain
    causal_emotions = [
        str(_get_field(c, "emotion", "label", "tone", "category", default="neutral")) for c in causal_tests
    ]
    donor_indices = _build_other_emotion_donors(causal_emotions, seed=seed)

    arm_case_vectors: dict[str, list[dict[int, tuple[Any, Any]] | None]] = {arm: [] for arm in ARMS}
    for i in range(len(causal_tests)):
        arm_case_vectors["neutral_no_key"].append(None)
        arm_case_vectors["oracle_text_instruct"].append(None)

        shuf_vecs: dict[int, tuple[Any, Any]] = {}
        rot_vecs: dict[int, tuple[Any, Any]] = {}
        pca_vecs: dict[int, tuple[Any, Any]] = {}
        tok1_vecs: dict[int, tuple[Any, Any]] = {}
        d_idx = donor_indices[i]
        for tts_l, brain_l in layer_pairs:
            mu_l = mu_tts_by_layer[tts_l]
            w_m = whitened_maps[tts_l]
            p_m = pca256_maps[tts_l]

            shuf_vecs[tts_l] = (w_m.transform(causal_states[d_idx, brain_l].unsqueeze(0)).squeeze(0), mu_l)
            rot_vecs[tts_l] = (w_m.transform(causal_states[i, brain_l].unsqueeze(0)).squeeze(0), mu_l)
            pca_vecs[tts_l] = (p_m.transform_via_wire(causal_states[i, brain_l].unsqueeze(0)).squeeze(0), mu_l)
            tok1_vecs[tts_l] = (w_m.transform(causal_token1_states[i, brain_l].unsqueeze(0)).squeeze(0), mu_l)

        arm_case_vectors["shuffled_key_control"].append(shuf_vecs)
        arm_case_vectors["rotated_brain_key"].append(rot_vecs)
        arm_case_vectors["pca256_512byte_key"].append(pca_vecs)
        arm_case_vectors["token1_early_key"].append(tok1_vecs)

    mock_net = _MockTalkerNet() if mock else None
    calibrated_gain, calibration_info = _calibrate_inject_gain(
        requested_gain=inject_gain,
        first_case=causal_tests[0],
        first_layer_vectors=arm_case_vectors["rotated_brain_key"][0] or {},
        speaker=speaker,
        language=language,
        mock=mock,
        tts=tts,
        mock_net=mock_net,
        emotion_centroids=emotion_centroids if mock else None,
    )

    # 5. Synthesize all 16 causal_tests across all 6 arms (96 WAVs)
    synthesized_records: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_dir = wavs_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for idx, case in enumerate(causal_tests):
            case_id = str(_get_field(case, "case_id", "id", "item_id", default=f"case_{idx:02d}"))
            case_text = str(_get_field(case, "text", "prompt", "utterance", "spoken_text"))
            wav_path = arm_dir / f"{case_id}.wav"

            pcm, sr, synth_ms = _synthesize_single_case(
                case_idx=idx,
                case=case,
                arm=arm,
                layer_vectors=arm_case_vectors[arm][idx],
                gain=calibrated_gain,
                speaker=speaker,
                language=language,
                mock=mock,
                tts=tts,
                mock_net=mock_net,
                emotion_centroids=emotion_centroids if mock else None,
            )
            sf.write(str(wav_path), pcm, sr)
            synthesized_records.append(
                {
                    "arm": arm,
                    "case_idx": idx,
                    "case_id": case_id,
                    "emotion": causal_emotions[idx],
                    "text": case_text,
                    "wav_path": str(wav_path),
                    "synth_ms": float(synth_ms),
                }
            )

    if not mock:
        if torch.cuda.is_available():
            peak_vram_mib = max(
                peak_vram_mib, float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
            )
        # Free Qwen3-TTS weights before loading WhisperEvaluator on GPU 1.
        del tts
        tts = None
        gc.collect()
        torch.cuda.empty_cache()

    # 6. Score every WAV (real librosa + WhisperEvaluator("tiny.en") on GPU 1; numpy + mock WER in --mock)
    whisper_eval: Any = None
    if not mock:
        from arcuate.turn_ears import WhisperEvaluator

        whisper_eval = WhisperEvaluator("tiny.en")

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    try:
        for rec in synthesized_records:
            wav_path = Path(rec["wav_path"])
            if mock:
                acoustics = _fast_numpy_acoustics(wav_path)
                healthy = acoustics["duration_s"] >= 0.2 and acoustics["rms_db"] > -45.0
                transcript = rec["text"] if healthy else ""
            else:
                acoustics = _real_librosa_acoustics(wav_path)
                transcript = whisper_eval.transcribe_text(wav_path, language="en")

            wer = _compute_word_wer(rec["text"], transcript)
            row = {
                "case_id": rec["case_id"],
                "emotion": rec["emotion"],
                "text": rec["text"],
                "transcript": transcript,
                "wav_path": rec["wav_path"],
                "f0_mean_hz": float(acoustics["f0_mean_hz"]),
                "f0_iqr_hz": float(acoustics["f0_iqr_hz"]),
                "rms_db": float(acoustics["rms_db"]),
                "duration_s": float(acoustics["duration_s"]),
                "spectral_centroid_hz": float(acoustics["spectral_centroid_hz"]),
                "wer_vs_text": float(wer),
                "synth_ms": float(rec["synth_ms"]),
            }
            per_arm_rows[rec["arm"]].append(row)
    finally:
        if whisper_eval is not None:
            whisper_eval.close()

    arm_summary, std_oracle = _compute_prosody_shift_metrics(per_arm_rows, causal_emotions)

    metrics_payload: dict[str, Any] = {
        "mock": bool(mock),
        "brain_states_path": str(brain_path),
        "out_dir": str(out_root),
        "speaker": speaker,
        "language": language,
        "layer_band_tts": [int(l) for l, _ in layer_pairs],
        "layer_pairs": [{"tts_layer": int(tl), "brain_layer": int(bl)} for tl, bl in layer_pairs],
        "calibration": calibration_info,
        "lead_time_stats": lead_time_stats,
        "anchor_cv_96_24": cv_metrics,
        "prosody_shift_feature_keys": list(PROSODY_FEATURE_KEYS),
        "std_oracle": std_oracle,
        "arms": arm_summary,
        "n_wavs_written": len(synthesized_records),
        "peak_vram_mib": float(peak_vram_mib),
    }

    metrics_path = out_root / "brain_to_tts_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def _parse_layer_band(raw: str) -> tuple[int, ...]:
    """Parse comma-separated layer indices into a tuple of ints."""
    vals = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("layer-band must contain at least one integer")
    return tuple(vals)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `arcuate.platonic.brain_to_tts_bridge`."""
    parser = argparse.ArgumentParser(description="Neuralese Brain-to-TTS Prosody Bridge")
    parser.add_argument(
        "--brain-states",
        type=Path,
        default=DEFAULT_OUT_DIR / "brain_qwen3_states.pt",
        help="Path to brain_qwen3_states.pt",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for TTS anchor states, WAVs, and metrics JSON",
    )
    parser.add_argument("--mock", action="store_true", help="Run fast CPU mock mode without loading GPU weights")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 VRAM fraction cap")
    parser.add_argument(
        "--layer-band",
        type=_parse_layer_band,
        default=DEFAULT_LAYER_BAND,
        help="Comma-separated TTS talker layer indices for style hook",
    )
    parser.add_argument("--inject-gain", type=float, default=0.5, help="Initial normalized residual shift gain")
    parser.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER, help="Qwen3-TTS CustomVoice speaker")
    parser.add_argument("--language", type=str, default=DEFAULT_LANGUAGE, help="Language name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_brain_to_tts_experiment(
        brain_states_path=args.brain_states,
        out_dir=args.out_dir,
        mock=bool(args.mock),
        mem_fraction=float(args.mem_fraction),
        layer_band=args.layer_band,
        inject_gain=float(args.inject_gain),
        speaker=str(args.speaker),
        language=str(args.language),
        seed=int(args.seed),
    )
    logger.info(
        "Completed Brain-to-TTS bridge: n_wavs=%d, rotated_cos=%.3f, pca256_cos=%.3f, token1_cos=%.3f, shuffled_cos=%.3f",
        summary["n_wavs_written"],
        summary["arms"]["rotated_brain_key"]["prosody_shift_cosine"],
        summary["arms"]["pca256_512byte_key"]["prosody_shift_cosine"],
        summary["arms"]["token1_early_key"]["prosody_shift_cosine"],
        summary["arms"]["shuffled_key_control"]["prosody_shift_cosine"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
