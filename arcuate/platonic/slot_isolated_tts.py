"""Slot-Isolated Virtual Prefix Bridge on Qwen3-TTS-12Hz-1.7B-CustomVoice (Sprint 6A).

Projects Qwen3-1.7B Brain hidden states (default layer 14) into K=6 fixed-length
virtual style slots wrapped by native `<|im_start|>user\\n` (3 tokens) and
`<|im_end|>\\n` (2 tokens) embeddings, forming an 11-token virtual instruct prefix
`[e_open, V_platonic_scaled, e_close]`.

`VirtualPrefixInjector` prepends the virtual prefix exclusively before prefill
`inputs_embeds` inside `tts.model.talker.generate`, resets `talker.rope_deltas = None`
so 3D RoPE recalculates cleanly from `0..T_total-1`, and leaves every spoken
`text_embed` position (`>= L_PREFIX`), `trailing_text_hidden`, and `tts_pad_embed`
untouched.

CLI:
    python -m arcuate.platonic.slot_isolated_tts \\
        --out-dir results/sprint6_9 \\
        --brain-states results/sprint5_platonic/brain_qwen3_states.pt [--mock]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gc
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import soundfile as sf

from arcuate.platonic.brain_to_tts_bridge import (
    DEFAULT_LANGUAGE,
    DEFAULT_SPEAKER,
    PCA_PACKET_RANK,
    PROSODY_FEATURE_KEYS,
    TTS_HIDDEN_DIM,
    TTS_SAMPLE_RATE,
    PCA256PacketMap,
    _build_other_emotion_donors,
    _compute_word_wer,
    _cosine_np,
    _evaluate_96_24_cv,
    _fast_numpy_acoustics,
    _fast_orthogonal_matrix,
    _get_field,
    _is_audio_healthy,
    _load_brain_states,
    _load_real_qwen3_tts,
    _mock_prosody_for_emotion,
    _mock_prosody_for_instruct,
    _pin_gpu1_env,
    _real_librosa_acoustics,
    _synthesize_mock_waveform,
)
from arcuate.platonic.procrustes import (
    PlatonicMap,
    WhitenedPlatonicMap,
    fit_centered_procrustes,
    fit_whitened_procrustes,
)
from arcuate.platonic.qwen_brain_tap import extract_qwen_brain_states

logger = logging.getLogger(__name__)

K_STYLE_SLOTS = 6
L_OPEN = 3  # <|im_start|>user\n
L_CLOSE = 2  # <|im_end|>\n
L_PREFIX = L_OPEN + K_STYLE_SLOTS + L_CLOSE  # 11

DEFAULT_BRAIN_LAYER = 14
DEFAULT_OUT_DIR = Path("results/sprint6_9")
DEFAULT_BRAIN_STATES_PATH = Path("results/sprint5_platonic/brain_qwen3_states.pt")
CALIBRATION_GAINS: tuple[float, ...] = (1.0, 0.75, 0.5)
MAX_CALIBRATION_WER = 0.10

SLOT_ARMS: tuple[str, ...] = (
    "neutral_no_key",
    "shuffled_prefix_control",
    "slot_isolated_full_key",
    "slot_isolated_512b_key",
    "slot_isolated_token1_early_key",
    "oracle_text_instruct",
)


def pool_style_tokens_to_k(ins_interior: Any, k: int = K_STYLE_SLOTS) -> Any:
    """Adaptively pool `[1, T_style, D]` interior instruct embeddings to `[k, D]`."""
    import torch
    import torch.nn.functional as F

    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    x = ins_interior
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.shape[0] != 1:
        raise ValueError(f"Expected shape [1, T_style, D] or [T_style, D], got {tuple(ins_interior.shape)}")
    if x.shape[1] <= 0:
        raise ValueError("ins_interior must contain at least one token (T_style >= 1)")

    orig_dtype = x.dtype
    pooled = F.adaptive_avg_pool1d(x.to(dtype=torch.float32).transpose(1, 2), output_size=k)
    return pooled.transpose(1, 2).squeeze(0).to(dtype=orig_dtype).contiguous()


class VirtualPrefixInjector:
    """Context manager wrapping `tts.model.talker.generate` to prepend a virtual prefix.

    Prepends `prefix_embeds` (`[1, L_prefix, D]`) onto `inputs_embeds` and `ones([B, L_prefix])`
    onto `attention_mask`, resets `talker.rope_deltas = None` so 3D RoPE recalculates cleanly
    over `0..T_total-1`, and leaves all spoken `text_embed` positions (`>= L_prefix`) untouched.
    """

    def __init__(
        self,
        tts: Any,
        prefix_embeds: Any,
        target_rms: float | None = None,
    ) -> None:
        import torch

        talker = tts.model.talker if hasattr(tts, "model") and hasattr(tts.model, "talker") else tts
        if not hasattr(talker, "generate"):
            raise AttributeError("Target object must expose `.generate` (or `.model.talker.generate`)")

        pref = torch.as_tensor(prefix_embeds).detach().clone()
        if pref.ndim == 2:
            pref = pref.unsqueeze(0)
        if pref.ndim != 3 or pref.shape[0] != 1:
            raise ValueError(f"Expected prefix_embeds shape [1, L_prefix, D], got {tuple(pref.shape)}")

        if target_rms is not None:
            cur_rms = torch.sqrt(torch.mean(pref.float().pow(2)) + 1e-12)
            pref = pref.float() * (float(target_rms) / cur_rms)

        self.talker = talker
        self.prefix_embeds = pref
        self.target_rms = None if target_rms is None else float(target_rms)
        self.l_prefix = int(pref.shape[1])
        self._orig_generate: Any = None
        self._had_instance_generate: bool = False
        self.prefill_calls: int = 0
        self.last_total_len: int = 0

    def __enter__(self) -> VirtualPrefixInjector:
        import torch

        self._had_instance_generate = "generate" in getattr(self.talker, "__dict__", {})
        self._orig_generate = self.talker.generate
        injector = self

        def _wrapped_generate(*args: Any, **kwargs: Any) -> Any:
            new_kwargs = dict(kwargs)
            inp = new_kwargs.get("inputs_embeds")
            if inp is not None and inp.ndim == 3 and inp.shape[1] > 1:
                batch_size = int(inp.shape[0])
                pref_expanded = injector.prefix_embeds.expand(batch_size, -1, -1).to(
                    device=inp.device, dtype=inp.dtype
                )
                new_kwargs["inputs_embeds"] = torch.cat([pref_expanded, inp], dim=1)

                mask = new_kwargs.get("attention_mask")
                if mask is not None:
                    ones = torch.ones((batch_size, injector.l_prefix), dtype=mask.dtype, device=mask.device)
                    new_kwargs["attention_mask"] = torch.cat([ones, mask], dim=1)
                elif "attention_mask" in new_kwargs:
                    new_kwargs["attention_mask"] = torch.ones(
                        (batch_size, int(new_kwargs["inputs_embeds"].shape[1])),
                        dtype=torch.long,
                        device=inp.device,
                    )

                injector.talker.rope_deltas = None
                injector.prefill_calls += 1
                injector.last_total_len = int(new_kwargs["inputs_embeds"].shape[1])

            return injector._orig_generate(*args, **new_kwargs)

        self.talker.generate = _wrapped_generate
        return self

    def __exit__(self, *_: object) -> None:
        if self._orig_generate is not None:
            if self._had_instance_generate:
                self.talker.generate = self._orig_generate
            else:
                self.talker.__dict__.pop("generate", None)
            self._orig_generate = None
        self.talker.rope_deltas = None


@dataclass
class SlotIsolatedPrefixChart:
    """Slot-isolated Brain-to-TTS virtual prefix chart (`[e_open, V_platonic_scaled, e_close]`)."""

    e_open: Any
    e_close: Any
    native_rms: float
    slot_maps_full: tuple[WhitenedPlatonicMap, ...]
    slot_maps_256: tuple[PCA256PacketMap, ...]
    layer_brain: int = DEFAULT_BRAIN_LAYER

    def __post_init__(self) -> None:
        if len(self.slot_maps_full) != K_STYLE_SLOTS:
            raise ValueError(f"Expected {K_STYLE_SLOTS} full slot maps, got {len(self.slot_maps_full)}")
        if len(self.slot_maps_256) != K_STYLE_SLOTS:
            raise ValueError(f"Expected {K_STYLE_SLOTS} 256-PC slot maps, got {len(self.slot_maps_256)}")
        if tuple(self.e_open.shape[:2]) != (1, L_OPEN):
            raise ValueError(f"Expected e_open shape [1, {L_OPEN}, D], got {tuple(self.e_open.shape)}")
        if tuple(self.e_close.shape[:2]) != (1, L_CLOSE):
            raise ValueError(f"Expected e_close shape [1, {L_CLOSE}, D], got {tuple(self.e_close.shape)}")

    @property
    def wire_packet_bytes(self) -> int:
        """Maximum per-slot wire packet size in bytes (`<= 512`)."""
        return max(int(m.packet_bytes) for m in self.slot_maps_256)

    def encode_wire_packets(self, brain_vec: Any) -> list[Any]:
        """Encode `brain_vec` into `K=6` `bfloat16` wire packets (`<= 512` bytes each)."""
        import torch

        x = torch.as_tensor(brain_vec).detach().cpu().to(dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        elif x.ndim != 2 or x.shape[0] != 1:
            raise ValueError(f"Expected brain_vec shape [D] or [1, D], got {tuple(x.shape)}")
        return [slot_map.encode_packet_bf16(x) for slot_map in self.slot_maps_256]

    def predict_prefix(
        self,
        brain_vec: Any,
        use_512b_wire: bool = True,
        gain: float = 1.0,
        contrastive_alpha: float = 0.0,
    ) -> Any:
        """Project `brain_vec` (`[D]` or `[1, D]`) into `[1, 11, D]` virtual prefix embeddings."""
        import torch

        x = torch.as_tensor(brain_vec).detach().cpu().to(dtype=torch.float32)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        elif x.ndim != 2 or x.shape[0] != 1:
            raise ValueError(f"Expected brain_vec shape [D] or [1, D], got {tuple(x.shape)}")

        slots: list[torch.Tensor] = []
        if use_512b_wire:
            for slot_map in self.slot_maps_256:
                slots.append(slot_map.transform_via_wire(x).to(dtype=torch.float32).squeeze(0))
        else:
            for slot_map in self.slot_maps_full:
                slots.append(slot_map.transform(x).to(dtype=torch.float32).squeeze(0))

        v_platonic = torch.stack(slots, dim=0).unsqueeze(0)  # [1, K_STYLE_SLOTS, D]
        alpha = float(contrastive_alpha)
        if alpha > 0.0:
            # Subtract shared across-slot DC baseline to sharpen prosodic style contrast.
            slot_mean = v_platonic.mean(dim=1, keepdim=True)
            v_platonic = v_platonic - min(1.0, alpha) * slot_mean
        cur_rms = torch.sqrt(torch.mean(v_platonic.pow(2)) + 1e-12)
        v_scaled = v_platonic * (float(self.native_rms) * float(gain) / cur_rms)

        e_open = self.e_open.detach().cpu().to(dtype=torch.float32)
        e_close = self.e_close.detach().cpu().to(dtype=torch.float32)
        return torch.cat([e_open, v_scaled, e_close], dim=1)


def save_slot_prefix_chart(chart: SlotIsolatedPrefixChart, path: str | Path) -> Path:
    """Serialize `SlotIsolatedPrefixChart` to disk using plain tensors and metadata."""
    import torch

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "layer_brain": int(chart.layer_brain),
        "e_open": chart.e_open.detach().cpu().float(),
        "e_close": chart.e_close.detach().cpu().float(),
        "native_rms": float(chart.native_rms),
        "k_style_slots": K_STYLE_SLOTS,
        "l_open": L_OPEN,
        "l_close": L_CLOSE,
        "l_prefix": L_PREFIX,
        "slot_maps_full": [
            {
                "mu_a": m.mu_a.detach().cpu(),
                "mu_b": m.mu_b.detach().cpu(),
                "operator": m.operator.detach().cpu(),
                "alpha": float(m.alpha),
                "gamma": float(m.gamma),
                "scale": float(m.scale),
                "rank": m.rank,
            }
            for m in chart.slot_maps_full
        ],
        "slot_maps_256": [
            {
                "mu_a": m.pca_map.mu_a.detach().cpu(),
                "mu_b": m.pca_map.mu_b.detach().cpu(),
                "rotation": m.pca_map.rotation.detach().cpu(),
                "scale": float(m.pca_map.scale),
                "pca_a": None if m.pca_map.pca_a is None else m.pca_map.pca_a.detach().cpu(),
                "pca_b": None if m.pca_map.pca_b is None else m.pca_map.pca_b.detach().cpu(),
                "rank_pca": m.pca_map.rank_pca,
                "pkt_mu_b": m.mu_b.detach().cpu(),
                "basis_b": m.basis_b.detach().cpu(),
                "packet_rank": int(m.packet_rank),
                "packet_bytes": int(m.packet_bytes),
            }
            for m in chart.slot_maps_256
        ],
    }
    torch.save(payload, out_path)
    return out_path


def load_slot_prefix_chart(path: str | Path) -> SlotIsolatedPrefixChart:
    """Load `SlotIsolatedPrefixChart` saved by `save_slot_prefix_chart`."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    slot_maps_full = tuple(
        WhitenedPlatonicMap(
            mu_a=d["mu_a"],
            mu_b=d["mu_b"],
            operator=d["operator"],
            alpha=float(d["alpha"]),
            gamma=float(d["gamma"]),
            scale=float(d["scale"]),
            rank=d.get("rank"),
        )
        for d in payload["slot_maps_full"]
    )
    slot_maps_256 = tuple(
        PCA256PacketMap(
            pca_map=PlatonicMap(
                mu_a=d["mu_a"],
                mu_b=d["mu_b"],
                rotation=d["rotation"],
                scale=float(d["scale"]),
                pca_a=d.get("pca_a"),
                pca_b=d.get("pca_b"),
                rank_pca=d.get("rank_pca"),
            ),
            mu_b=d["pkt_mu_b"],
            basis_b=d["basis_b"],
            packet_rank=int(d["packet_rank"]),
            packet_bytes=int(d["packet_bytes"]),
        )
        for d in payload["slot_maps_256"]
    )
    return SlotIsolatedPrefixChart(
        e_open=payload["e_open"],
        e_close=payload["e_close"],
        native_rms=float(payload["native_rms"]),
        slot_maps_full=slot_maps_full,
        slot_maps_256=slot_maps_256,
        layer_brain=int(payload.get("layer_brain", DEFAULT_BRAIN_LAYER)),
    )


def fit_slot_isolated_prefix_chart(
    brain_anchor_states: Any,
    slot_targets: Any,
    e_open: Any,
    e_close: Any,
    layer_brain: int = DEFAULT_BRAIN_LAYER,
) -> SlotIsolatedPrefixChart:
    """Fit `K=6` Whitened Procrustes & 256-PC wire maps from `[N, D]` brain states."""
    import torch

    x = torch.as_tensor(brain_anchor_states).detach().cpu().float()
    y = torch.as_tensor(slot_targets).detach().cpu().float()
    if x.ndim != 2:
        raise ValueError(f"Expected 2D brain_anchor_states [N, D], got {tuple(x.shape)}")
    if y.ndim != 3 or y.shape[1] != K_STYLE_SLOTS or y.shape[0] != x.shape[0]:
        raise ValueError(
            f"Expected slot_targets [N, {K_STYLE_SLOTS}, D] matching N={x.shape[0]}, got {tuple(y.shape)}"
        )

    native_rms = float(torch.sqrt(torch.mean(y.pow(2)) + 1e-12).item())
    full_maps: list[WhitenedPlatonicMap] = []
    wire_maps: list[PCA256PacketMap] = []
    for k in range(K_STYLE_SLOTS):
        y_k = y[:, k, :]
        full_maps.append(fit_whitened_procrustes(x, y_k, alpha=0.5, gamma=1e-2))
        p_map = fit_centered_procrustes(x, y_k, rank_pca=PCA_PACKET_RANK)
        wire_maps.append(PCA256PacketMap.from_fit(p_map, y_k, rank=PCA_PACKET_RANK))

    return SlotIsolatedPrefixChart(
        e_open=torch.as_tensor(e_open).detach().cpu().float(),
        e_close=torch.as_tensor(e_close).detach().cpu().float(),
        native_rms=native_rms,
        slot_maps_full=tuple(full_maps),
        slot_maps_256=tuple(wire_maps),
        layer_brain=int(layer_brain),
    )


def _extract_real_slot_targets(
    tts: Any,
    anchors: Sequence[Any],
) -> tuple[Any, Any, Any]:
    """Extract `[N, 6, D]` pooled instruct interior embeddings, `e_open`, and `e_close`."""
    import torch

    talker = tts.model.talker
    e_open: torch.Tensor | None = None
    e_close: torch.Tensor | None = None
    pooled_rows: list[torch.Tensor] = []

    with torch.inference_mode():
        for item in anchors:
            instruct = str(_get_field(item, "instruct", "oracle_instruct", "style_instruct", "instruction"))
            ins_ids = tts._tokenize_texts([tts._build_instruct_text(instruct)])[0].to(talker.device)
            ins_embed = talker.text_projection(talker.get_text_embeddings()(ins_ids))
            if ins_embed.shape[1] <= L_OPEN + L_CLOSE:
                raise ValueError(
                    f"Instruct tokenization length {ins_embed.shape[1]} <= {L_OPEN + L_CLOSE} for {instruct!r}"
                )
            if e_open is None:
                e_open = ins_embed[:, :L_OPEN, :].detach().cpu().float()
                e_close = ins_embed[:, -L_CLOSE:, :].detach().cpu().float()
            ins_interior = ins_embed[:, L_OPEN:-L_CLOSE, :].detach().cpu().float()
            pooled_rows.append(pool_style_tokens_to_k(ins_interior, k=K_STYLE_SLOTS))

    assert e_open is not None and e_close is not None
    return torch.stack(pooled_rows, dim=0), e_open, e_close


def _synthesize_mock_slot_targets(
    brain_anchor_layer: Any,
    seed: int = 42,
) -> tuple[Any, Any, Any]:
    """Synthesize deterministic mock `[N, 6, D]` pooled targets, `e_open`, and `e_close`."""
    import torch

    b_np = brain_anchor_layer.detach().cpu().numpy().astype(np.float32)
    n_anchors, hidden_dim = b_np.shape
    b_mean = b_np.mean(axis=0, keepdims=True)
    b_centered = b_np - b_mean

    rng = np.random.default_rng(seed + 7700)
    e_open = torch.from_numpy(rng.normal(0.0, 0.08, size=(1, L_OPEN, hidden_dim)).astype(np.float32))
    e_close = torch.from_numpy(rng.normal(0.0, 0.08, size=(1, L_CLOSE, hidden_dim)).astype(np.float32))

    slot_bases: list[np.ndarray] = []
    for k in range(K_STYLE_SLOTS):
        k_rng = np.random.default_rng(seed + 7800 + k)
        rot = _fast_orthogonal_matrix(hidden_dim, hidden_dim, k_rng)
        mu_k = k_rng.normal(0.0, 0.06, size=(1, hidden_dim)).astype(np.float32)
        noise = k_rng.normal(0.0, 0.02 / float(np.sqrt(hidden_dim)), size=(n_anchors, hidden_dim)).astype(np.float32)
        slot_bases.append(mu_k + 0.85 * (b_centered @ rot) + noise)

    pooled_rows: list[torch.Tensor] = []
    for i in range(n_anchors):
        t_style = 7 + (i % 5)  # Variable instruct lengths across 7..11 tokens
        raw_slots = np.stack([slot_bases[k][i] for k in range(K_STYLE_SLOTS)], axis=0)  # [6, D]
        # Resample smoothly to t_style tokens, then exercise pool_style_tokens_to_k back to K=6
        idx_map = np.linspace(0.0, float(K_STYLE_SLOTS - 1), t_style)
        lo = np.floor(idx_map).astype(np.int64)
        hi = np.minimum(lo + 1, K_STYLE_SLOTS - 1)
        w = (idx_map - lo)[:, None].astype(np.float32)
        interior_np = (1.0 - w) * raw_slots[lo] + w * raw_slots[hi]
        interior_t = torch.from_numpy(interior_np).unsqueeze(0)  # [1, T_style, D]
        pooled_rows.append(pool_style_tokens_to_k(interior_t, k=K_STYLE_SLOTS))

    return torch.stack(pooled_rows, dim=0), e_open, e_close


def _build_slot_emotion_centroids(
    slot_targets: Any,
    anchors: Sequence[Any],
) -> dict[str, Any]:
    """Compute per-emotion mean centered `[K*D]` slot prototypes for mock decoding."""
    import torch

    y = torch.as_tensor(slot_targets).detach().cpu().float()
    flat = y.reshape(y.shape[0], -1)
    mu = flat.mean(dim=0, keepdim=True)
    centered = flat - mu
    emos = [str(_get_field(a, "emotion", "label", "tone", "category", default="neutral")) for a in anchors]
    centroids: dict[str, Any] = {}
    for emo in sorted(set(emos)):
        idxs = [i for i, e in enumerate(emos) if e == emo]
        centroids[emo] = centered[idxs].mean(dim=0)
    return {"mu": mu.squeeze(0), "centroids": centroids}


class _MockSlotTalker:
    """Lightweight CPU mock talker exercising `VirtualPrefixInjector` and slot isolation."""

    def __init__(self, slot_proto_info: dict[str, Any], native_rms: float) -> None:
        import torch

        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.rope_deltas: Any = torch.ones((1, 1), dtype=torch.long)
        self._mu = slot_proto_info["mu"]
        self._centroids = slot_proto_info["centroids"]
        self._native_rms = max(float(native_rms), 1e-6)
        self.last_injected_total_len: int | None = None

    def generate(
        self,
        inputs_embeds: Any,
        attention_mask: Any = None,
        base_embeds_ref: Any = None,
        text: str = "",
        instruct: str = "",
        emotion: str = "neutral",
        seed: int = 42,
        **_: Any,
    ) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        if attention_mask is not None and tuple(attention_mask.shape) != tuple(inputs_embeds.shape[:2]):
            raise AssertionError(
                f"attention_mask shape {tuple(attention_mask.shape)} != inputs_embeds[:2] {tuple(inputs_embeds.shape[:2])}"
            )
        self.last_injected_total_len = int(inputs_embeds.shape[1])

        if base_embeds_ref is not None and inputs_embeds.shape[1] > base_embeds_ref.shape[1]:
            prefix_len = int(inputs_embeds.shape[1] - base_embeds_ref.shape[1])
            if not torch.allclose(inputs_embeds[:, prefix_len:, :], base_embeds_ref):
                raise AssertionError("Slot isolation violated: spoken text embeddings were modified")
            if prefix_len != L_PREFIX:
                raise AssertionError(f"Expected virtual prefix len {L_PREFIX}, got {prefix_len}")

            v_slots = inputs_embeds[:, L_OPEN : L_OPEN + K_STYLE_SLOTS, :].detach().cpu().float()
            slot_rms = float(torch.sqrt(torch.mean(v_slots.pow(2)) + 1e-12).item())
            gain_ratio = float(np.clip(slot_rms / self._native_rms, 0.35, 1.35))

            flat_delta = (v_slots.reshape(-1) - self._mu).to(dtype=torch.float64)
            emos = sorted(self._centroids.keys())
            c_mat = torch.stack([self._centroids[e].to(dtype=torch.float64) for e in emos], dim=0)
            sims = F.cosine_similarity(flat_delta.unsqueeze(0), c_mat, dim=-1)
            weights = torch.softmax(sims * 14.0, dim=0).numpy()
            delta_p = np.zeros(5, dtype=np.float32)
            for w, emo in zip(weights, emos):
                delta_p += float(w) * _mock_prosody_for_emotion(emo)
            delta_p = delta_p * gain_ratio
        elif instruct:
            delta_p = _mock_prosody_for_instruct(instruct, emotion)
        else:
            delta_p = np.zeros(5, dtype=np.float32)

        return _synthesize_mock_waveform(text=text, prosody_delta=delta_p, seed=seed)


class _MockSlotTTSWrapper:
    """Wrapper mimicking `tts.model.talker` for CPU `--mock` verification."""

    def __init__(self, talker: _MockSlotTalker, hidden_dim: int = TTS_HIDDEN_DIM) -> None:
        from types import SimpleNamespace

        self.model = SimpleNamespace(talker=talker)
        self.hidden_dim = hidden_dim

    def synthesize(self, text: str, instruct: str, emotion: str, seed: int) -> tuple[np.ndarray, int]:
        import torch

        gen = torch.Generator().manual_seed(seed)
        base_len = 8
        base_embeds = torch.randn((1, base_len, self.hidden_dim), generator=gen, dtype=torch.float32) * 0.1
        base_mask = torch.ones((1, base_len), dtype=torch.long)
        wav = self.model.talker.generate(
            inputs_embeds=base_embeds,
            attention_mask=base_mask,
            base_embeds_ref=base_embeds.clone(),
            text=text,
            instruct=instruct,
            emotion=emotion,
            seed=seed,
        )
        return wav, TTS_SAMPLE_RATE


def _synthesize_slot_case(
    case_idx: int,
    case: Any,
    arm: str,
    prefix_embeds: Any | None,
    speaker: str,
    language: str,
    mock: bool,
    tts: Any,
) -> tuple[np.ndarray, int, float]:
    """Synthesize one `(arm, case)` waveform using `VirtualPrefixInjector` when `prefix_embeds` is set."""
    import torch

    text = str(_get_field(case, "text", "prompt", "utterance", "spoken_text"))
    oracle_instruct = str(_get_field(case, "oracle_instruct", "instruct", "style_instruct", "instruction"))
    emotion = str(_get_field(case, "emotion", "label", "tone", "category", default="neutral"))
    case_seed = 42 + case_idx
    use_instruct = oracle_instruct if arm == "oracle_text_instruct" else ""

    t0 = time.perf_counter()
    if mock:
        if prefix_embeds is not None:
            with VirtualPrefixInjector(tts, prefix_embeds) as inj:
                pcm, sr = tts.synthesize(text=text, instruct="", emotion=emotion, seed=case_seed)
            if inj.prefill_calls != 1 or tts.model.talker.rope_deltas is not None:
                raise RuntimeError("VirtualPrefixInjector failed to inject or reset rope_deltas in mock mode")
        else:
            pcm, sr = tts.synthesize(text=text, instruct=use_instruct, emotion=emotion, seed=case_seed)
        return pcm, sr, (time.perf_counter() - t0) * 1000.0

    torch.manual_seed(case_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(case_seed)

    if prefix_embeds is not None:
        with VirtualPrefixInjector(tts, prefix_embeds):
            wavs, sr = tts.generate_custom_voice(
                text=text,
                speaker=speaker,
                language=language,
                instruct="",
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


def _calibrate_slot_gain(
    chart: SlotIsolatedPrefixChart,
    first_case: Any,
    first_brain_vec: Any,
    out_dir: Path,
    speaker: str,
    language: str,
    mock: bool,
    tts: Any,
) -> tuple[float, dict[str, Any]]:
    """Auto-calibrate RMS gain over `(1.0, 0.75, 0.5)` on 1 dev case for WER <= 0.10 & zero garbling."""
    case_text = str(_get_field(first_case, "text", "prompt", "utterance", "spoken_text"))
    cal_wav_path = out_dir / "_calibration_dev.wav"
    whisper_cal: Any = None
    if not mock:
        from arcuate.turn_ears import WhisperEvaluator

        # Run calibration ASR on CPU so Qwen3-TTS keeps full GPU-1 VRAM headroom.
        whisper_cal = WhisperEvaluator("tiny.en", device="cpu")

    trials: list[dict[str, Any]] = []
    chosen = float(CALIBRATION_GAINS[-1])
    found = False
    try:
        for cand_gain in CALIBRATION_GAINS:
            prefix = chart.predict_prefix(first_brain_vec, use_512b_wire=False, gain=cand_gain)
            pcm, sr, _ = _synthesize_slot_case(
                case_idx=0,
                case=first_case,
                arm="slot_isolated_full_key",
                prefix_embeds=prefix,
                speaker=speaker,
                language=language,
                mock=mock,
                tts=tts,
            )
            healthy, stats = _is_audio_healthy(pcm, sr)
            sf.write(str(cal_wav_path), pcm, sr)

            if mock:
                transcript = case_text if healthy else ""
            else:
                transcript = whisper_cal.transcribe_text(cal_wav_path, language="en") if healthy else ""
            wer = _compute_word_wer(case_text, transcript)
            passed = bool(healthy and wer <= MAX_CALIBRATION_WER)
            trials.append(
                {
                    "gain": float(cand_gain),
                    "healthy": bool(healthy),
                    "wer": float(wer),
                    "transcript": transcript,
                    "passed": passed,
                    **stats,
                }
            )
            if passed:
                chosen = float(cand_gain)
                found = True
                break
    finally:
        if whisper_cal is not None:
            whisper_cal.close()
        if cal_wav_path.exists():
            cal_wav_path.unlink()

    if not found and trials:
        best_trial = min(trials, key=lambda t: (0 if t["healthy"] else 1, t["wer"]))
        chosen = float(best_trial["gain"])

    return chosen, {
        "candidates": [float(g) for g in CALIBRATION_GAINS],
        "max_wer": MAX_CALIBRATION_WER,
        "calibrated_gain": float(chosen),
        "trials": trials,
    }


def _compute_slot_prosody_metrics(
    per_arm_rows: dict[str, list[dict[str, Any]]],
    emotions: Sequence[str],
) -> tuple[dict[str, Any], list[float]]:
    """Compute Acoustic Prosody Shift Cosine & Emotion Centroid Top-1 across Sprint 6A arms."""
    n_cases = len(emotions)
    feat_by_arm: dict[str, np.ndarray] = {}
    for arm, rows in per_arm_rows.items():
        feat_by_arm[arm] = np.array([[float(row[k]) for k in PROSODY_FEATURE_KEYS] for row in rows], dtype=np.float64)

    feat_neutral = feat_by_arm["neutral_no_key"]
    feat_oracle = feat_by_arm["oracle_text_instruct"]
    std_oracle = np.maximum(np.std(feat_oracle - feat_neutral, axis=0), 1e-6)
    delta_oracle = (feat_oracle - feat_neutral) / std_oracle
    delta_shuffled = (feat_by_arm["shuffled_prefix_control"] - feat_neutral) / std_oracle

    unique_emos = sorted(set(emotions))
    emo_centroids: dict[str, np.ndarray] = {}
    for emo in unique_emos:
        idxs = [i for i, e in enumerate(emotions) if e == emo]
        emo_centroids[emo] = np.mean(delta_oracle[idxs], axis=0)

    arm_summary: dict[str, Any] = {}
    for arm in SLOT_ARMS:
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

        mean_cent_hz = float(np.mean([r["spectral_centroid_hz"] for r in rows]))
        arm_summary[arm] = {
            "n_cases": n_cases,
            "mean_wer": float(np.mean([r["wer_vs_text"] for r in rows])),
            "mean_wer_vs_text": float(np.mean([r["wer_vs_text"] for r in rows])),
            "mean_f0_mean_hz": float(np.mean([r["f0_mean_hz"] for r in rows])),
            "mean_f0_iqr_hz": float(np.mean([r["f0_iqr_hz"] for r in rows])),
            "mean_rms_db": float(np.mean([r["rms_db"] for r in rows])),
            "mean_duration_s": float(np.mean([r["duration_s"] for r in rows])),
            "mean_centroid_hz": mean_cent_hz,
            "mean_spectral_centroid_hz": mean_cent_hz,
            "mean_synth_ms": float(np.mean([r["synth_ms"] for r in rows])),
            "prosody_shift_cosine": 0.0 if arm == "neutral_no_key" else float(np.mean(cos_vs_oracle)),
            "prosody_centroid_cosine": 0.0 if arm == "neutral_no_key" else float(np.mean(cos_vs_centroid)),
            "emotion_centroid_top1_acc": 0.0 if arm == "neutral_no_key" else float(cent_correct / max(1, n_cases)),
            "closer_to_oracle_than_shuffled_rate": (
                0.0
                if arm in ("neutral_no_key", "shuffled_prefix_control")
                else float(closer_than_shuf_oracle / max(1, n_cases))
            ),
            "closer_to_target_centroid_than_shuffled_rate": (
                0.0
                if arm in ("neutral_no_key", "shuffled_prefix_control")
                else float(closer_than_shuf_centroid / max(1, n_cases))
            ),
            "cases": rows,
        }

    return arm_summary, [float(v) for v in std_oracle]


def run_sprint6_slot_isolated_eval(
    out_dir: str | Path,
    brain_states_path: str | Path | None = None,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
    layer_brain: int = DEFAULT_BRAIN_LAYER,
    speaker: str = DEFAULT_SPEAKER,
    language: str = DEFAULT_LANGUAGE,
) -> dict[str, Any]:
    """Run Sprint 6A slot-isolated virtual prefix fitting, calibration, and 6-arm causal eval."""
    if not mock:
        _pin_gpu1_env()
    import torch

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wavs_root = out_root / "wavs_sprint6_slot"

    if brain_states_path is None:
        brain_path = (out_root / "brain_qwen3_states.pt") if mock else DEFAULT_BRAIN_STATES_PATH
    else:
        brain_path = Path(brain_states_path)

    if not brain_path.is_file():
        extract_qwen_brain_states(
            out_path=brain_path,
            mock=mock,
            mem_fraction=mem_fraction,
            seed=seed,
        )

    brain_data = _load_brain_states(brain_path, mock=mock, seed=seed)
    anchor_states = brain_data["anchor_states"]
    causal_states = brain_data["causal_states"]
    causal_token1_states = brain_data["causal_token1_states"]
    anchors = brain_data["anchors"]
    causal_tests = brain_data["causal_tests"]
    lead_time_stats = brain_data["lead_time_stats"]

    n_brain_layers = int(anchor_states.shape[1])
    eff_layer_brain = min(max(0, int(layer_brain)), n_brain_layers - 1)

    tts: Any = None
    peak_vram_mib = 0.0
    if mock:
        slot_targets, e_open, e_close = _synthesize_mock_slot_targets(
            anchor_states[:, eff_layer_brain, :], seed=seed
        )
    else:
        tts = _load_real_qwen3_tts(mem_fraction=mem_fraction)
        torch.cuda.reset_peak_memory_stats(0)
        slot_targets, e_open, e_close = _extract_real_slot_targets(tts=tts, anchors=anchors)

    # Fit SlotIsolatedPrefixChart on the 120 anchors and persist out_dir/slot_prefix_chart.pt.
    chart = fit_slot_isolated_prefix_chart(
        brain_anchor_states=anchor_states[:, eff_layer_brain, :],
        slot_targets=slot_targets,
        e_open=e_open,
        e_close=e_close,
        layer_brain=eff_layer_brain,
    )
    chart_path = save_slot_prefix_chart(chart, out_root / "slot_prefix_chart.pt")

    # Quick 96/24 CV diagnostic across the 6 style slots on layer_brain.
    slot_cv = _evaluate_96_24_cv(
        anchor_states=anchor_states[:, eff_layer_brain : eff_layer_brain + 1, :],
        tts_anchor_states=slot_targets,
        anchors=anchors,
        layer_pairs=[(k, 0) for k in range(K_STYLE_SLOTS)],
        seed=seed,
    )

    if mock:
        proto_info = _build_slot_emotion_centroids(slot_targets=slot_targets, anchors=anchors)
        mock_talker = _MockSlotTalker(proto_info, native_rms=chart.native_rms)
        tts = _MockSlotTTSWrapper(mock_talker, hidden_dim=int(anchor_states.shape[2]))

    # Auto-calibrate RMS gain in (1.0, 0.75, 0.5) on 1 dev case.
    calibrated_gain, calibration_info = _calibrate_slot_gain(
        chart=chart,
        first_case=causal_tests[0],
        first_brain_vec=causal_states[0, eff_layer_brain],
        out_dir=out_root,
        speaker=speaker,
        language=language,
        mock=mock,
        tts=tts,
    )

    # Pre-compute virtual prefixes for every (arm, case).
    causal_emotions = [
        str(_get_field(c, "emotion", "label", "tone", "category", default="neutral")) for c in causal_tests
    ]
    donor_indices = _build_other_emotion_donors(causal_emotions, seed=seed)

    arm_prefixes: dict[str, list[Any | None]] = {arm: [] for arm in SLOT_ARMS}
    for i in range(len(causal_tests)):
        d_idx = donor_indices[i]
        arm_prefixes["neutral_no_key"].append(None)
        arm_prefixes["oracle_text_instruct"].append(None)
        arm_prefixes["shuffled_prefix_control"].append(
            chart.predict_prefix(causal_states[d_idx, eff_layer_brain], use_512b_wire=False, gain=calibrated_gain)
        )
        arm_prefixes["slot_isolated_full_key"].append(
            chart.predict_prefix(causal_states[i, eff_layer_brain], use_512b_wire=False, gain=calibrated_gain)
        )
        arm_prefixes["slot_isolated_512b_key"].append(
            chart.predict_prefix(causal_states[i, eff_layer_brain], use_512b_wire=True, gain=calibrated_gain)
        )
        arm_prefixes["slot_isolated_token1_early_key"].append(
            chart.predict_prefix(causal_token1_states[i, eff_layer_brain], use_512b_wire=False, gain=calibrated_gain)
        )

    # Synthesize all 16 causal_tests across all 6 arms (96 WAVs).
    synthesized_records: list[dict[str, Any]] = []
    for arm in SLOT_ARMS:
        arm_dir = wavs_root / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for idx, case in enumerate(causal_tests):
            case_id = str(_get_field(case, "case_id", "id", "item_id", default=f"case_{idx:02d}"))
            case_text = str(_get_field(case, "text", "prompt", "utterance", "spoken_text"))
            wav_path = arm_dir / f"{case_id}.wav"

            pcm, sr, synth_ms = _synthesize_slot_case(
                case_idx=idx,
                case=case,
                arm=arm,
                prefix_embeds=arm_prefixes[arm][idx],
                speaker=speaker,
                language=language,
                mock=mock,
                tts=tts,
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
        del tts
        tts = None
        gc.collect()
        torch.cuda.empty_cache()

    whisper_eval: Any = None
    if not mock:
        from arcuate.turn_ears import WhisperEvaluator

        whisper_eval = WhisperEvaluator("tiny.en")

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in SLOT_ARMS}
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
            centroid_hz = float(acoustics["spectral_centroid_hz"])
            per_arm_rows[rec["arm"]].append(
                {
                    "case_id": rec["case_id"],
                    "emotion": rec["emotion"],
                    "text": rec["text"],
                    "transcript": transcript,
                    "wav_path": rec["wav_path"],
                    "f0_mean_hz": float(acoustics["f0_mean_hz"]),
                    "f0_iqr_hz": float(acoustics["f0_iqr_hz"]),
                    "rms_db": float(acoustics["rms_db"]),
                    "duration_s": float(acoustics["duration_s"]),
                    "centroid": centroid_hz,
                    "spectral_centroid_hz": centroid_hz,
                    "wer_vs_text": float(wer),
                    "synth_ms": float(rec["synth_ms"]),
                }
            )
    finally:
        if whisper_eval is not None:
            whisper_eval.close()

    arm_summary, std_oracle = _compute_slot_prosody_metrics(per_arm_rows, causal_emotions)

    metrics_payload: dict[str, Any] = {
        "mock": bool(mock),
        "brain_states_path": str(brain_path),
        "out_dir": str(out_root),
        "chart_path": str(chart_path),
        "speaker": speaker,
        "language": language,
        "layer_brain": int(eff_layer_brain),
        "k_style_slots": K_STYLE_SLOTS,
        "l_open": L_OPEN,
        "l_close": L_CLOSE,
        "l_prefix": L_PREFIX,
        "native_rms": float(chart.native_rms),
        "wire_packet_bytes": int(chart.wire_packet_bytes),
        "calibration": calibration_info,
        "lead_time_stats": lead_time_stats,
        "slot_cv_96_24": slot_cv,
        "prosody_shift_feature_keys": list(PROSODY_FEATURE_KEYS),
        "std_oracle": std_oracle,
        "arms": arm_summary,
        "n_wavs_written": len(synthesized_records),
        "peak_vram_mib": float(peak_vram_mib),
    }

    metrics_path = out_root / "sprint6_slot_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `python -m arcuate.platonic.slot_isolated_tts`."""
    parser = argparse.ArgumentParser(description="Sprint 6A Slot-Isolated Virtual Prefix Bridge")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for slot_prefix_chart.pt, WAVs, and sprint6_slot_metrics.json",
    )
    parser.add_argument(
        "--brain-states",
        type=Path,
        default=None,
        help=f"Path to brain_qwen3_states.pt (defaults to {DEFAULT_BRAIN_STATES_PATH} in real mode)",
    )
    parser.add_argument("--mock", action="store_true", help="Run deterministic CPU mock verification")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mem-fraction", type=float, default=0.88, help="GPU-1 VRAM fraction cap")
    parser.add_argument("--layer-brain", type=int, default=DEFAULT_BRAIN_LAYER, help="Qwen3 Brain layer index")
    parser.add_argument("--speaker", type=str, default=DEFAULT_SPEAKER, help="Qwen3-TTS CustomVoice speaker")
    parser.add_argument("--language", type=str, default=DEFAULT_LANGUAGE, help="Language name")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m arcuate.platonic.slot_isolated_tts`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    summary = run_sprint6_slot_isolated_eval(
        out_dir=args.out_dir,
        brain_states_path=args.brain_states,
        mock=bool(args.mock),
        seed=int(args.seed),
        mem_fraction=float(args.mem_fraction),
        layer_brain=int(args.layer_brain),
        speaker=str(args.speaker),
        language=str(args.language),
    )
    logger.info(
        "Completed Sprint 6A Slot-Isolated eval: n_wavs=%d, full_cos=%.3f, wire512_cos=%.3f, tok1_cos=%.3f, shuf_cos=%.3f",
        summary["n_wavs_written"],
        summary["arms"]["slot_isolated_full_key"]["prosody_shift_cosine"],
        summary["arms"]["slot_isolated_512b_key"]["prosody_shift_cosine"],
        summary["arms"]["slot_isolated_token1_early_key"]["prosody_shift_cosine"],
        summary["arms"]["shuffled_prefix_control"]["prosody_shift_cosine"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
