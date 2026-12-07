"""Mimi-SR32 (Proposal 4): Causal 8-CB -> 32-CB Latent & RVQ Super-Resolution Network."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 512
NUM_INPUT_CODEBOOKS = 8
NUM_PRED_CODEBOOKS = 24  # CB8..31
TOTAL_CODEBOOKS = 32
CODEBOOK_CARDINALITY = 2048
DEFAULT_MAX_CONTEXT = 250  # 20 s at 12.5 Hz


@dataclass
class MimiSR32State:
    """Streaming KV-cache state for frame-by-frame causal ``MimiSR32Net.step``."""

    k_caches: list[torch.Tensor | None]
    v_caches: list[torch.Tensor | None]
    offset: int = 0

    def clone(self) -> "MimiSR32State":
        """Return a deep copy of the cached tensors and frame offset."""
        return MimiSR32State(
            k_caches=[k.clone() if k is not None else None for k in self.k_caches],
            v_caches=[v.clone() if v is not None else None for v in self.v_caches],
            offset=self.offset,
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    max_period: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to ``q`` and ``k`` of shape ``[B, H, T, D]``."""
    head_dim = q.shape[-1]
    half_dim = head_dim // 2
    freqs = torch.exp(
        -torch.arange(half_dim, device=q.device, dtype=torch.float32)
        * (torch.log(torch.tensor(max_period, dtype=torch.float32)) / max(1, half_dim))
    )
    angles = positions.to(dtype=torch.float32)[:, None] * freqs[None, :]  # [T, D/2]
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)[None, None, :, :].to(dtype=q.dtype)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)[None, None, :, :].to(dtype=q.dtype)
    q_rot = q * cos + _rotate_half(q) * sin
    k_rot = k * cos + _rotate_half(k) * sin
    return q_rot, k_rot


class _CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with sliding KV-cache support."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_context: int = DEFAULT_MAX_CONTEXT,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.max_context = int(max_context)

        self.qkv_proj = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q_pos = torch.arange(offset, offset + seq_len, device=x.device, dtype=torch.long)
        q, k = _apply_rope(q, k, q_pos)

        if k_cache is not None and v_cache is not None:
            k_full = torch.cat([k_cache, k], dim=2)
            v_full = torch.cat([v_cache, v], dim=2)
        else:
            k_full, v_full = k, v

        max_keep = self.max_context + seq_len - 1
        if k_full.shape[2] > max_keep:
            k_full = k_full[:, :, -max_keep:, :]
            v_full = v_full[:, :, -max_keep:, :]

        total_seen = offset + seq_len
        k_len = k_full.shape[2]
        k_pos = torch.arange(total_seen - k_len, total_seen, device=x.device, dtype=torch.long)
        delta = q_pos[:, None] - k_pos[None, :]
        attn_mask = (delta >= 0) & (delta < self.max_context)  # [T_q, T_k]

        out = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        if k_full.shape[2] > self.max_context:
            k_full = k_full[:, :, -self.max_context :, :]
            v_full = v_full[:, :, -self.max_context :, :]
        return self.out_proj(out), k_full, v_full


class _CausalTransformerBlock(nn.Module):
    """Pre-norm causal transformer block with GELU MLP."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        max_context: int = DEFAULT_MAX_CONTEXT,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, num_heads, max_context=max_context)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward, bias=False),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model, bias=False),
        )

    def forward(
        self,
        x: torch.Tensor,
        offset: int = 0,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, new_k, new_v = self.attn(
            self.norm1(x),
            offset=offset,
            k_cache=k_cache,
            v_cache=v_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_k, new_v


class MimiSR32Net(nn.Module):
    """Causal 6-layer transformer mapping 8-CB Mimi latents to 32-CB latents & CB8..31 logits."""

    def __init__(
        self,
        d_model: int = LATENT_DIM,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        num_pred_codebooks: int = NUM_PRED_CODEBOOKS,
        card: int = CODEBOOK_CARDINALITY,
        max_context: int = DEFAULT_MAX_CONTEXT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dim_feedforward = int(dim_feedforward)
        self.num_pred_codebooks = int(num_pred_codebooks)
        self.card = int(card)
        self.max_context = int(max_context)

        self.in_norm = nn.LayerNorm(self.d_model)
        self.layers = nn.ModuleList(
            [
                _CausalTransformerBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    dim_feedforward=self.dim_feedforward,
                    max_context=self.max_context,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)

        # Zero-initialized residual projection so model starts at exact emb_8 identity.
        self.delta_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        nn.init.zeros_(self.delta_proj.weight)
        nn.init.zeros_(self.delta_proj.bias)

        # Discrete RVQ prediction head for CB8..31 from the transformed latent.
        self.rvq_head = nn.Linear(self.d_model, self.num_pred_codebooks * self.card, bias=True)

    def config_dict(self) -> dict[str, int]:
        """Return constructor hyperparameters for checkpoint serialization."""
        return {
            "d_model": self.d_model,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "dim_feedforward": self.dim_feedforward,
            "num_pred_codebooks": self.num_pred_codebooks,
            "card": self.card,
            "max_context": self.max_context,
        }

    def init_state(self) -> MimiSR32State:
        """Create an empty streaming KV-cache state."""
        return MimiSR32State(
            k_caches=[None for _ in range(self.num_layers)],
            v_caches=[None for _ in range(self.num_layers)],
            offset=0,
        )

    def _resolve_latent_input(
        self,
        emb_or_codes: torch.Tensor,
        mimi: Any | None = None,
    ) -> torch.Tensor:
        if emb_or_codes.ndim != 3:
            raise ValueError(
                f"Expected 3D input [B, 512, T] or [B, 8, T], got shape {tuple(emb_or_codes.shape)}"
            )
        if not emb_or_codes.is_floating_point():
            if mimi is None:
                raise ValueError("Discrete codes_8 input requires `mimi` to call mimi.decode_latent(codes_8).")
            return mimi.decode_latent(emb_or_codes)
        if emb_or_codes.shape[1] != self.d_model:
            raise ValueError(
                f"Expected channel dim {self.d_model}, got shape {tuple(emb_or_codes.shape)}"
            )
        return emb_or_codes

    def _forward_core(
        self,
        emb_8: torch.Tensor,
        state: MimiSR32State | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, MimiSR32State | None]:
        bsz, _, seq_len = emb_8.shape
        x = self.in_norm(emb_8.transpose(1, 2))  # [B, T, 512]
        offset = 0 if state is None else state.offset

        new_k_caches: list[torch.Tensor | None] = []
        new_v_caches: list[torch.Tensor | None] = []
        for idx, layer in enumerate(self.layers):
            k_c = None if state is None else state.k_caches[idx]
            v_c = None if state is None else state.v_caches[idx]
            x, new_k, new_v = layer(x, offset=offset, k_cache=k_c, v_cache=v_c)
            new_k_caches.append(new_k)
            new_v_caches.append(new_v)

        h = self.out_norm(x)
        delta_latent = self.delta_proj(h).transpose(1, 2)  # [B, 512, T]
        emb_hat = emb_8 + delta_latent

        logits_flat = self.rvq_head(h)  # [B, T, 24 * card]
        logits_24 = logits_flat.view(bsz, seq_len, self.num_pred_codebooks, self.card).permute(
            0, 2, 1, 3
        ).contiguous()  # [B, 24, T, card]

        next_state: MimiSR32State | None = None
        if state is not None:
            next_state = MimiSR32State(
                k_caches=new_k_caches,
                v_caches=new_v_caches,
                offset=offset + seq_len,
            )
        return emb_hat, logits_24, next_state

    def forward(
        self,
        emb_8: torch.Tensor,
        cache: MimiSR32State | None = None,
        mimi: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal forward pass over ``emb_8`` ``[B, 512, T]`` (or ``codes_8`` with ``mimi``)."""
        latent = self._resolve_latent_input(emb_8, mimi=mimi)
        emb_hat, logits_24, next_state = self._forward_core(latent, state=cache)
        if cache is not None and next_state is not None:
            cache.k_caches = next_state.k_caches
            cache.v_caches = next_state.v_caches
            cache.offset = next_state.offset
        return emb_hat, logits_24

    def step(
        self,
        emb_8_step: torch.Tensor,
        state: MimiSR32State | None = None,
        mimi: Any | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, MimiSR32State]:
        """Run one causal 12.5 Hz streaming frame (``T=1``) and return ``(emb_hat, logits_24, state)``."""
        if emb_8_step.ndim == 2:
            emb_8_step = emb_8_step.unsqueeze(-1)
        latent = self._resolve_latent_input(emb_8_step, mimi=mimi)
        if latent.shape[-1] != 1:
            raise ValueError(f"MimiSR32Net.step expects T=1 frame, got shape {tuple(latent.shape)}")
        active_state = self.init_state() if state is None else state
        emb_hat, logits_24, next_state = self._forward_core(latent, state=active_state)
        assert next_state is not None
        return emb_hat, logits_24, next_state


def decode_from_latent(mimi: Any, emb_hat: torch.Tensor) -> torch.Tensor:
    """Decode continuous 512-dim latent ``emb_hat`` through Mimi's upsampler, decoder_transformer, and SEANet decoder."""
    emb = mimi._to_encoder_framerate(emb_hat)
    dec_tr = getattr(mimi, "decoder_transformer", None)
    if dec_tr is not None:
        state = getattr(mimi, "_streaming_state", None)
        if state is not None and getattr(state, "graphed_tr_dec", None) is not None:
            res = state.graphed_tr_dec(emb)
        else:
            res = dec_tr(emb)
        emb = res[0] if isinstance(res, (tuple, list)) else res
    ctx = getattr(mimi, "_context_for_encoder_decoder", nullcontext())
    with ctx:
        return mimi.decoder(emb)


def decode_from_discrete(
    mimi: Any,
    codes_8: torch.Tensor,
    logits_24: torch.Tensor,
) -> torch.Tensor:
    """Combine ``codes_8`` ``[B, 8, T]`` with ``argmax(logits_24)`` and decode 32-CB codes via Mimi."""
    pred_24 = logits_24.argmax(dim=-1).to(dtype=codes_8.dtype, device=codes_8.device)
    codes_32 = torch.cat([codes_8, pred_24], dim=1)
    if hasattr(mimi, "set_num_codebooks"):
        mimi.set_num_codebooks(TOTAL_CODEBOOKS)
    return mimi.decode(codes_32)


def save_mimi_sr32(
    model: MimiSR32Net,
    path: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save a ``MimiSR32Net`` checkpoint with config and state_dict."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config_dict(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, str(out_path))
    return out_path


def load_mimi_sr32(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> MimiSR32Net:
    """Load a ``MimiSR32Net`` checkpoint onto ``device`` in eval mode."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model = MimiSR32Net(**cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(device=device)
    model.eval()
    return model


__all__ = [
    "CODEBOOK_CARDINALITY",
    "DEFAULT_MAX_CONTEXT",
    "LATENT_DIM",
    "MimiSR32Net",
    "MimiSR32State",
    "NUM_INPUT_CODEBOOKS",
    "NUM_PRED_CODEBOOKS",
    "TOTAL_CODEBOOKS",
    "decode_from_discrete",
    "decode_from_latent",
    "load_mimi_sr32",
    "save_mimi_sr32",
]
