"""OS-MAPS (Proposal 3): On-the-fly Style-Mapped Acoustic Prototype Spans."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

TARGET_SAMPLE_RATE = 24000
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz
DEFAULT_PROTO_FRAMES = 25  # 2.0 s @ 12.5 Hz
LATENT_DIM = 512
NUM_SEMANTIC_ACOUSTIC_CB = 8

EXPRESSIVE_CATEGORIES: tuple[str, ...] = (
    "happy",
    "sad",
    "whisper",
    "angry",
    "laughing",
    "default",
)

DEFAULT_TEXT_TAG_MAP: dict[str, tuple[str, str]] = {
    "happy": ("happy", "default"),
    "excited": ("happy", "default"),
    "cheerful": ("happy", "default"),
    "warm": ("happy", "default"),
    "sad": ("sad", "default"),
    "empathetic": ("sad", "default"),
    "somber": ("sad", "default"),
    "whisper": ("whisper", "default"),
    "quiet": ("whisper", "default"),
    "soft": ("whisper", "default"),
    "angry": ("angry", "default"),
    "frustrated": ("angry", "default"),
    "urgent": ("angry", "default"),
    "laughing": ("laughing", "default"),
    "amused": ("laughing", "default"),
    "default": ("default", "default"),
    "neutral": ("default", "default"),
    "calm": ("default", "default"),
}


def normalize_style_key(emotion: str | None, style: str | None = None) -> tuple[str, str]:
    """Normalize ``(emotion, style)`` strings to canonical lowercase keys."""
    emo = " ".join(str(emotion or "default").strip().lower().split()) or "default"
    sty = " ".join(str(style or "default").strip().lower().split()) or "default"
    return emo, sty


def extract_expressive_tag(
    sample: Mapping[str, Any],
    default_emotion: str = "default",
) -> tuple[str, str]:
    """Extract canonical ``(emotion, style)`` from an Expresso-like metadata mapping."""
    raw_style = (
        sample.get("style")
        or sample.get("emotion")
        or sample.get("category")
        or sample.get("label")
        or default_emotion
    )
    raw_emo = sample.get("emotion") or raw_style or default_emotion
    emo_norm, sty_norm = normalize_style_key(str(raw_emo), str(raw_style))
    if emo_norm in DEFAULT_TEXT_TAG_MAP and sty_norm == emo_norm:
        return DEFAULT_TEXT_TAG_MAP[emo_norm][0], sty_norm
    return emo_norm, sty_norm


def _waveform_to_fallback_features(
    wav: np.ndarray,
    proto_frames: int = DEFAULT_PROTO_FRAMES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute deterministic fallback ``(codes_8, latent_512)`` when Mimi is unavailable."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        arr = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    # 512-dim spectral + temporal summary vector normalized to unit-scale range.
    n_fft = 1022
    if arr.size < n_fft:
        arr_pad = np.pad(arr, (0, n_fft - arr.size))
    else:
        arr_pad = arr[: n_fft * max(1, arr.size // n_fft)]
    spec = np.abs(np.fft.rfft(arr_pad[:n_fft]))  # 512 bins
    spec_log = np.log1p(spec[:LATENT_DIM]).astype(np.float32)
    norm = float(np.linalg.norm(spec_log))
    if norm > 1e-6:
        spec_log = spec_log / norm
    latent = torch.from_numpy(spec_log)

    # Quantize 8 bands per frame into deterministic [8, proto_frames] token indices.
    frame_len = max(1, arr.size // proto_frames)
    codes = torch.zeros((NUM_SEMANTIC_ACOUSTIC_CB, proto_frames), dtype=torch.long)
    for t in range(proto_frames):
        seg = arr[t * frame_len : (t + 1) * frame_len]
        if seg.size == 0:
            seg = arr[-frame_len:]
        fft_seg = np.abs(np.fft.rfft(seg, n=64))
        bands = fft_seg[:32].reshape(NUM_SEMANTIC_ACOUSTIC_CB, 4).mean(axis=1)
        idx = np.clip((np.log1p(bands) * 400.0).astype(np.int64), 0, 2047)
        codes[:, t] = torch.from_numpy(idx)
    return codes, latent


@dataclass
class OSMAPSPrototypeBank:
    """In-memory and serializable bank of expressive acoustic prototype spans."""

    prototypes: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    text_tag_map: dict[str, tuple[str, str]] = field(
        default_factory=lambda: dict(DEFAULT_TEXT_TAG_MAP)
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_prototype(
        self,
        emotion: str,
        style: str = "default",
        codes_8: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
        count: int = 1,
    ) -> tuple[str, str]:
        """Insert or update a ``(emotion, style)`` prototype entry."""
        key = normalize_style_key(emotion, style)
        entry: dict[str, Any] = {
            "emotion": key[0],
            "style": key[1],
            "codes_8": codes_8.detach().cpu().long() if codes_8 is not None else None,
            "latent": latent.detach().cpu().float().reshape(-1) if latent is not None else None,
            "count": int(count),
        }
        self.prototypes[key] = entry
        self.text_tag_map.setdefault(key[0], key)
        if key[1] != "default":
            self.text_tag_map.setdefault(f"{key[0]}:{key[1]}", key)
            self.text_tag_map.setdefault(key[1], key)
        return key

    @classmethod
    def build_from_audio_dict(
        cls,
        audio_dict: Mapping[str | tuple[str, str], Sequence[np.ndarray | torch.Tensor] | np.ndarray | torch.Tensor],
        mimi: Any | None = None,
        proto_frames: int = DEFAULT_PROTO_FRAMES,
        device: str | torch.device = "cpu",
        text_tag_map: Mapping[str, tuple[str, str]] | None = None,
    ) -> "OSMAPSPrototypeBank":
        """Build an ``OSMAPSPrototypeBank`` from ``{(emotion, style) or emotion: [wavs]}``."""
        bank = cls(
            text_tag_map=dict(text_tag_map) if text_tag_map is not None else dict(DEFAULT_TEXT_TAG_MAP),
            metadata={"proto_frames": int(proto_frames), "used_mimi": mimi is not None},
        )
        target_samples = int(proto_frames) * FRAME_SAMPLES
        if mimi is not None and hasattr(mimi, "set_num_codebooks"):
            mimi.set_num_codebooks(NUM_SEMANTIC_ACOUSTIC_CB)

        for raw_key, wav_or_list in audio_dict.items():
            if isinstance(raw_key, tuple):
                emo, sty = normalize_style_key(raw_key[0], raw_key[1])
            else:
                emo, sty = normalize_style_key(str(raw_key), "default")

            if isinstance(wav_or_list, (np.ndarray, torch.Tensor)):
                clips: list[np.ndarray | torch.Tensor] = [wav_or_list]
            else:
                clips = list(wav_or_list)
            if not clips:
                continue

            clip_codes: list[torch.Tensor] = []
            clip_latents: list[torch.Tensor] = []
            for clip in clips:
                arr = (
                    clip.detach().cpu().numpy()
                    if isinstance(clip, torch.Tensor)
                    else np.asarray(clip, dtype=np.float32)
                )
                arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    continue
                if arr.size < target_samples:
                    reps = int(np.ceil(target_samples / arr.size))
                    arr = np.tile(arr, reps)[:target_samples]
                else:
                    arr = arr[:target_samples]

                if mimi is not None:
                    with torch.no_grad():
                        wav_t = torch.from_numpy(arr).to(device=device, dtype=torch.float32).view(1, 1, -1)
                        codes_all = mimi.encode(wav_t)
                        c8 = codes_all[0, :NUM_SEMANTIC_ACOUSTIC_CB, :proto_frames].detach().cpu().long()
                        lat = mimi.decode_latent(c8.unsqueeze(0).to(device=device))[0].mean(dim=-1).detach().cpu().float()
                        clip_codes.append(c8)
                        clip_latents.append(lat)
                else:
                    c8, lat = _waveform_to_fallback_features(arr, proto_frames=proto_frames)
                    clip_codes.append(c8)
                    clip_latents.append(lat)

            if not clip_latents:
                continue

            mean_latent = torch.stack(clip_latents, dim=0).mean(dim=0)
            # Pick medoid clip closest to the mean prototype latent for representative codes_8.
            dists = [float(torch.norm(lat - mean_latent).item()) for lat in clip_latents]
            best_idx = int(np.argmin(dists))
            bank.add_prototype(
                emotion=emo,
                style=sty,
                codes_8=clip_codes[best_idx],
                latent=mean_latent,
                count=len(clip_latents),
            )
        return bank

    def lookup(
        self,
        emotion: str | None,
        tone: str | None = None,
    ) -> dict[str, Any] | None:
        """Resolve ``(emotion, tone)`` to the best-matching prototype entry."""
        if not self.prototypes:
            return None

        emo_raw = (emotion or "").strip().lower()
        tone_raw = (tone or "").strip().lower()

        candidates: list[tuple[str, str]] = []
        if emo_raw and tone_raw:
            candidates.append(normalize_style_key(emo_raw, tone_raw))
            if f"{emo_raw}:{tone_raw}" in self.text_tag_map:
                candidates.append(self.text_tag_map[f"{emo_raw}:{tone_raw}"])
        if tone_raw:
            candidates.append(normalize_style_key(tone_raw, "default"))
            if tone_raw in self.text_tag_map:
                candidates.append(self.text_tag_map[tone_raw])
        if emo_raw:
            candidates.append(normalize_style_key(emo_raw, "default"))
            if emo_raw in self.text_tag_map:
                candidates.append(self.text_tag_map[emo_raw])

        for cand in candidates:
            if cand in self.prototypes:
                return {"key": cand, **self.prototypes[cand]}

        # Emotion-only partial scan before default fallback.
        for target_emo in (emo_raw, tone_raw):
            if not target_emo:
                continue
            for key, val in self.prototypes.items():
                if key[0] == target_emo or key[1] == target_emo:
                    return {"key": key, **val}

        for fallback in (("default", "default"), ("neutral", "default"), ("neutral", "neutral")):
            if fallback in self.prototypes:
                return {"key": fallback, **self.prototypes[fallback]}

        first_key = next(iter(self.prototypes))
        return {"key": first_key, **self.prototypes[first_key]}

    def save(self, path: str | Path) -> Path:
        """Persist prototype bank and tag mappings to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serializable_protos: dict[tuple[str, str], dict[str, Any]] = {}
        for k, v in self.prototypes.items():
            serializable_protos[k] = {
                "emotion": v["emotion"],
                "style": v["style"],
                "codes_8": v["codes_8"].detach().cpu() if v.get("codes_8") is not None else None,
                "latent": v["latent"].detach().cpu() if v.get("latent") is not None else None,
                "count": int(v.get("count", 1)),
            }
        payload = {
            "prototypes": serializable_protos,
            "text_tag_map": dict(self.text_tag_map),
            "metadata": dict(self.metadata),
        }
        torch.save(payload, str(out_path))
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> "OSMAPSPrototypeBank":
        """Load an ``OSMAPSPrototypeBank`` checkpoint from disk."""
        payload = torch.load(str(path), map_location=map_location, weights_only=False)
        return cls(
            prototypes=dict(payload.get("prototypes", {})),
            text_tag_map=dict(payload.get("text_tag_map", DEFAULT_TEXT_TAG_MAP)),
            metadata=dict(payload.get("metadata", {})),
        )


def _align_prototype_to_tensor(
    target: torch.Tensor,
    proto: torch.Tensor,
    proj: nn.Module | None = None,
) -> torch.Tensor:
    """Align a 1D/ND prototype latent to ``target`` shape ``[B, D, T]``, ``[B, T, D]``, or ``[D]``."""
    p = proto.to(device=target.device, dtype=target.dtype)
    if p.ndim > 1:
        p = p.reshape(-1)
    if proj is not None:
        p = proj(p)

    p_dim = p.shape[-1]
    if target.ndim == 1:
        if target.shape[0] == p_dim:
            return p
        return _resize_dim(p, target.shape[0])

    if target.ndim == 2:
        if target.shape[-1] == p_dim:
            return p.view(1, p_dim)
        return _resize_dim(p, target.shape[-1]).view(1, -1)

    if target.ndim == 3:
        # Handle channel-first Mimi latent [B, 512, T] vs channel-last transformer state [B, T, D].
        if target.shape[1] == p_dim and target.shape[2] != p_dim:
            return p.view(1, p_dim, 1)
        if target.shape[2] == p_dim:
            return p.view(1, 1, p_dim)
        return _resize_dim(p, target.shape[-1]).view(1, 1, -1)

    return _resize_dim(p, target.shape[-1]).view(*([1] * (target.ndim - 1)), -1)


def _resize_dim(vec: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Deterministically project/tile/slice 1D vector to ``target_dim``."""
    cur_dim = vec.shape[0]
    if cur_dim == target_dim:
        return vec
    if target_dim > cur_dim and target_dim % cur_dim == 0:
        return vec.repeat(target_dim // cur_dim) / float(target_dim // cur_dim) ** 0.5
    if target_dim < cur_dim:
        return vec[:target_dim]
    out = torch.zeros(target_dim, device=vec.device, dtype=vec.dtype)
    out[:cur_dim] = vec
    return out


def inject_os_maps_span(
    step_ctx: Any,
    prototype_latent: torch.Tensor | None,
    strength: float = 0.35,
    proj: nn.Module | None = None,
) -> Any:
    """Inject an OS-MAPS style prototype latent into a tensor or step context out-of-place."""
    if prototype_latent is None:
        return step_ctx
    s = float(max(0.0, min(1.0, strength)))
    if s == 0.0:
        return step_ctx

    if isinstance(step_ctx, torch.Tensor):
        aligned = _align_prototype_to_tensor(step_ctx, prototype_latent, proj=proj)
        return (1.0 - s) * step_ctx + s * aligned

    if isinstance(step_ctx, dict):
        updated = dict(step_ctx)
        for field_name in ("latent", "emb", "hidden_state", "transformer_out"):
            val = updated.get(field_name)
            if isinstance(val, torch.Tensor):
                updated[field_name] = inject_os_maps_span(val, prototype_latent, strength=s, proj=proj)
        updated["os_maps_strength"] = s
        return updated

    for attr_name in ("latent", "emb", "hidden_state", "transformer_out"):
        if hasattr(step_ctx, attr_name):
            val = getattr(step_ctx, attr_name)
            if isinstance(val, torch.Tensor):
                setattr(step_ctx, attr_name, inject_os_maps_span(val, prototype_latent, strength=s, proj=proj))
                return step_ctx

    raise TypeError(f"Unsupported step_ctx type for inject_os_maps_span: {type(step_ctx).__name__}")


__all__ = [
    "DEFAULT_PROTO_FRAMES",
    "DEFAULT_TEXT_TAG_MAP",
    "EXPRESSIVE_CATEGORIES",
    "OSMAPSPrototypeBank",
    "extract_expressive_tag",
    "inject_os_maps_span",
    "normalize_style_key",
]
