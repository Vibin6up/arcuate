"""Train OS-MAPS (Proposal 3): Prototype Bank + Memory-Safe Rank-16 LoRA for DuetaSpan-7B."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import io
import json
from math import gcd
import os
from pathlib import Path
import sys
from typing import Any, Iterator

# Pin GPU-1 environment variables BEFORE importing torch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NO_TORCH_COMPILE", "1")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONTEXTSPAN_DIR = _REPO_ROOT / "vendor" / "Context-Spanning"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_CONTEXTSPAN_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTEXTSPAN_DIR))

from contextspan.model import lora as cs_lora  # noqa: E402
from contextspan.moshi.models.lm import _delay_sequence, _undelay_sequence  # noqa: E402

from arcuate.os_maps import (  # noqa: E402
    DEFAULT_PROTO_FRAMES,
    EXPRESSIVE_CATEGORIES,
    FRAME_SAMPLES,
    OSMAPSPrototypeBank,
    TARGET_SAMPLE_RATE,
    extract_expressive_tag,
    inject_os_maps_span,
)

MOSHI_UNGATED_REPO = "kyutai/moshiko-pytorch-bf16"
DUETASPAN_WEIGHTS_REPO = "mindlogicinc/context-spanning-7b"
DUETASPAN_WEIGHTS_FILE = "context_spanning_7b.pt"
MAX_VRAM_BUDGET_GIB = 18.5


def _resample_24k_mono(audio: np.ndarray, src_sr: int) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(src_sr) != TARGET_SAMPLE_RATE and arr.size > 0:
        g = gcd(int(src_sr), TARGET_SAMPLE_RATE)
        arr = resample_poly(arr, TARGET_SAMPLE_RATE // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _infer_sprint2_emotion(wav_path: Path) -> str:
    """Map Sprint-2 audio filename patterns to an expressive category."""
    name = wav_path.stem.lower()
    if "emo_01" in name or "happy" in name:
        return "happy"
    if "emo_02" in name or "sad" in name:
        return "sad"
    if "emo_03" in name or "whisper" in name:
        return "whisper"
    if "emo_04" in name or "angry" in name:
        return "angry"
    if "emo_05" in name or "laugh" in name:
        return "laughing"
    return "default"


def collect_expressive_audio_dict(
    sprint2_dir: Path,
    max_per_category: int = 6,
    use_expresso: bool = True,
    mock: bool = False,
    seed: int = 42,
) -> dict[tuple[str, str], list[np.ndarray]]:
    """Collect bounded expressive 24 kHz audio clips from Expresso + Sprint-2 WAVs."""
    audio_by_key: dict[tuple[str, str], list[np.ndarray]] = {}

    if mock:
        rng = np.random.default_rng(seed)
        t = np.arange(DEFAULT_PROTO_FRAMES * FRAME_SAMPLES, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        freqs = {
            "happy": 240.0,
            "sad": 135.0,
            "whisper": 190.0,
            "angry": 280.0,
            "laughing": 310.0,
            "default": 175.0,
        }
        for cat in EXPRESSIVE_CATEGORIES:
            f0 = freqs.get(cat, 180.0)
            clips: list[np.ndarray] = []
            for _ in range(2):
                phase = float(rng.uniform(0.0, np.pi))
                wav = 0.25 * np.sin(2.0 * np.pi * f0 * t + phase)
                if cat == "whisper":
                    wav = 0.08 * wav + 0.02 * rng.standard_normal(t.size).astype(np.float32)
                elif cat == "laughing":
                    wav = wav * (0.5 + 0.5 * np.sin(2.0 * np.pi * 6.0 * t))
                clips.append(wav.astype(np.float32))
            audio_by_key[(cat, "default")] = clips
        return audio_by_key

    # 1. Stream ylacombe/expresso without downloading full dataset into host RAM.
    expresso_cats = ("happy", "sad", "whisper", "laughing", "default")
    if use_expresso:
        try:
            from datasets import Audio, load_dataset

            ds = load_dataset("ylacombe/expresso", split="train", streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row_idx, row in enumerate(ds):
                emo, sty = extract_expressive_tag(row)
                if emo not in EXPRESSIVE_CATEGORIES:
                    continue
                norm_sty = "default" if sty == emo else sty
                bucket = audio_by_key.setdefault((emo, norm_sty), [])
                if len(bucket) >= max_per_category:
                    if all(len(audio_by_key.get((c, "default"), [])) >= max_per_category for c in expresso_cats):
                        break
                    continue
                audio_obj = row.get("audio")
                if not isinstance(audio_obj, dict):
                    continue
                if "array" in audio_obj and audio_obj["array"] is not None:
                    raw_arr, raw_sr = audio_obj["array"], int(audio_obj.get("sampling_rate", TARGET_SAMPLE_RATE))
                elif audio_obj.get("bytes"):
                    raw_arr, raw_sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
                else:
                    continue
                arr = _resample_24k_mono(raw_arr, int(raw_sr))
                if arr.size >= FRAME_SAMPLES:
                    bucket.append(arr[: DEFAULT_PROTO_FRAMES * FRAME_SAMPLES])
                if all(len(audio_by_key.get((c, "default"), [])) >= max_per_category for c in expresso_cats):
                    break
                if row_idx >= 3000:
                    break
        except Exception:
            pass

    # 2. Supplement with local expressive Sprint-2 WAVs (results/sprint2/).
    if sprint2_dir.exists():
        for wav_path in sorted(sprint2_dir.rglob("*.wav")):
            emo = _infer_sprint2_emotion(wav_path)
            bucket = audio_by_key.setdefault((emo, "default"), [])
            if len(bucket) >= max_per_category:
                continue
            try:
                audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
                arr = _resample_24k_mono(audio, int(sr))
                if arr.size > 0:
                    bucket.append(arr[: DEFAULT_PROTO_FRAMES * FRAME_SAMPLES])
            except Exception:
                continue

    if not audio_by_key:
        # Safe synthetic fallback if offline and no local sprint2 WAVs exist.
        return collect_expressive_audio_dict(
            sprint2_dir=sprint2_dir,
            max_per_category=max_per_category,
            use_expresso=False,
            mock=True,
            seed=seed,
        )
    return audio_by_key


def _fold_existing_lora_if_needed(lm: nn.Module, target_prefixes: tuple[str, ...]) -> None:
    """Fold any pre-existing LoRALinear inside target submodules into plain nn.Linear."""
    for name, mod in list(lm.named_modules()):
        if isinstance(mod, cs_lora.LoRALinear) and name.startswith(target_prefixes):
            parent_name, _, attr = name.rpartition(".")
            parent = lm.get_submodule(parent_name) if parent_name else lm
            base = mod.base
            with torch.no_grad():
                base.weight.data.add_((mod.lora_B @ mod.lora_A).to(base.weight.dtype) * mod.scale)
            setattr(parent, attr, base)


def apply_os_maps_lora(
    lm: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
) -> list[str]:
    """Freeze all weights and attach trainable Rank-``r`` LoRA ONLY to layers[-2:], depformer, and linears."""
    for p in lm.parameters():
        p.requires_grad_(False)

    num_layers = len(lm.transformer.layers)
    split_idx = max(0, num_layers - 2)
    target_prefixes = tuple(
        [f"transformer.layers.{idx}." for idx in range(split_idx, num_layers)]
        + ["depformer.", "linears."]
    )
    _fold_existing_lora_if_needed(lm, target_prefixes)

    target_names: list[str] = []
    for name, mod in lm.named_modules():
        if isinstance(mod, nn.Linear) and name.startswith(target_prefixes):
            target_names.append(name)

    if not target_names:
        raise RuntimeError(f"No target nn.Linear modules found under prefixes {target_prefixes}")

    stub_sd = {f"{name}.lora_A": None for name in target_names}
    cs_lora.wrap(lm, stub_sd, r=int(r), alpha=float(alpha))

    # Freeze everything again, then enable grad ONLY on the newly attached lora_A / lora_B.
    for p in lm.parameters():
        p.requires_grad_(False)

    for name in target_names:
        mod = lm.get_submodule(name)
        assert isinstance(mod, cs_lora.LoRALinear)
        target_dtype = mod.base.weight.dtype
        if mod.lora_A.dtype != target_dtype:
            mod.lora_A.data = mod.lora_A.data.to(dtype=target_dtype)
        if mod.lora_B.dtype != target_dtype:
            mod.lora_B.data = mod.lora_B.data.to(dtype=target_dtype)
        with torch.no_grad():
            nn.init.normal_(mod.lora_A, mean=0.0, std=0.02)
            nn.init.zeros_(mod.lora_B)
        mod.lora_A.requires_grad_(True)
        mod.lora_B.requires_grad_(True)

    return target_names


def extract_lora_state_dict(lm: nn.Module) -> dict[str, torch.Tensor]:
    """Extract only OS-MAPS ``lora_A`` / ``lora_B`` tensors for compact checkpointing."""
    sd: dict[str, torch.Tensor] = {}
    for name, mod in lm.named_modules():
        if isinstance(mod, cs_lora.LoRALinear):
            sd[f"{name}.lora_A"] = mod.lora_A.detach().cpu()
            sd[f"{name}.lora_B"] = mod.lora_B.detach().cpu()
    return sd


def verify_lora_gradient_isolation(lm: nn.Module) -> None:
    """Assert that ONLY layers[-2:], depformer, and linears lora_A/lora_B are trainable."""
    num_layers = len(lm.transformer.layers)
    split_idx = max(0, num_layers - 2)
    allowed_prefixes = tuple(
        [f"transformer.layers.{idx}." for idx in range(split_idx, num_layers)]
        + ["depformer.", "linears."]
    )
    for param_name, param in lm.named_parameters():
        if param.requires_grad:
            if not (param_name.endswith(".lora_A") or param_name.endswith(".lora_B")):
                raise AssertionError(f"Non-LoRA parameter has requires_grad=True: {param_name}")
            if not param_name.startswith(allowed_prefixes):
                raise AssertionError(f"Forbidden layer has trainable LoRA parameter: {param_name}")
    for idx in range(split_idx):
        for p_name, p in lm.transformer.layers[idx].named_parameters():
            if p.requires_grad:
                raise AssertionError(f"Frozen layer {idx} parameter requires_grad=True: {p_name}")


def forward_os_maps_split(
    lm: nn.Module,
    codes: torch.Tensor,
    prototype_latent: torch.Tensor | None = None,
    strength: float = 0.35,
    use_grad_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe split forward: layers[0..-2] in ``no_grad``, grad ONLY in layers[-2:] + depformer + linears."""
    bsz, _, _ = codes.shape
    initial = lm._get_initial_token().expand(bsz, -1, -1)
    delayed_codes = _delay_sequence(lm.delays, codes, initial)
    delayed_codes = torch.cat([initial, delayed_codes], dim=2)

    num_layers = len(lm.transformer.layers)
    split_idx = max(0, num_layers - 2)

    with torch.no_grad():
        x = lm.embed_codes(delayed_codes[:, :, :-1])
        for layer in lm.transformer.layers[:split_idx]:
            x = layer(x)

    # Cut autograd graph before layers[-2:] so zero activations are stored for layers[0..split_idx-1].
    x = x.detach().requires_grad_(True)
    for layer in lm.transformer.layers[split_idx:]:
        if use_grad_checkpoint:
            x = grad_checkpoint(layer, x, use_reentrant=False)
        else:
            x = layer(x)

    if getattr(lm, "out_norm", None) is not None:
        x = lm.out_norm(x)

    if prototype_latent is not None and strength > 0.0:
        x = inject_os_maps_span(x, prototype_latent, strength=strength)

    logits = lm.forward_depformer_training(delayed_codes[:, :, 1:], x)
    audio_delays = lm.delays[lm.audio_offset : lm.audio_offset + lm.dep_q]
    logits_aligned, logits_mask = _undelay_sequence(audio_delays, logits, fill_value=0.0)
    targets = codes[:, lm.audio_offset : lm.audio_offset + lm.dep_q]
    logits_mask = logits_mask & (targets != lm.zero_token_id)

    valid_logits = logits_aligned[logits_mask].float()
    valid_targets = targets[logits_mask].long()
    loss = F.cross_entropy(valid_logits, valid_targets)
    return loss, logits_aligned


class _MockTransformerLayer(nn.Module):
    """Tiny causal block matching StreamingTransformerLayer Linear attribute layout."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.Module()
        self.self_attn.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.linear2 = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn.out_proj(self.norm1(x))
        x = x + h
        x = x + self.linear2(F.silu(self.linear1(self.norm2(x))))
        return x


class MockLM(nn.Module):
    """Tiny CPU/GPU mock LM matching ``LMModel`` (transformer.layers, depformer, linears)."""

    def __init__(
        self,
        dim: int = 64,
        depformer_dim: int = 32,
        num_layers: int = 4,
        n_q: int = 16,
        dep_q: int = 8,
        card: int = 64,
        text_card: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.depformer_dim = int(depformer_dim)
        self.n_q = int(n_q)
        self.dep_q = int(dep_q)
        self.card = int(card)
        self.text_card = int(text_card)
        self.audio_offset = 1
        self.zero_token_id = -1
        self.delays = [0] + [0] + [1] * (self.n_q - 1)

        self.emb = nn.ModuleList(
            [nn.Embedding(self.card + 1, self.dim) for _ in range(self.n_q)]
        )
        self.text_emb = nn.Embedding(self.text_card + 1, self.dim)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(
            [_MockTransformerLayer(self.dim) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(self.dim)

        self.depformer_in = nn.ModuleList(
            [nn.Linear(self.dim, self.depformer_dim, bias=False) for _ in range(self.dep_q)]
        )
        self.depformer_text_emb = nn.Embedding(self.text_card + 1, self.depformer_dim)
        self.depformer_emb = nn.ModuleList(
            [nn.Embedding(self.card + 1, self.depformer_dim) for _ in range(self.dep_q - 1)]
        )
        self.depformer = nn.Module()
        self.depformer.layers = nn.ModuleList([_MockTransformerLayer(self.depformer_dim)])
        self.linears = nn.ModuleList(
            [nn.Linear(self.depformer_dim, self.card, bias=False) for _ in range(self.dep_q)]
        )
        self.to(dtype=dtype)

    @property
    def num_codebooks(self) -> int:
        return self.n_q + 1

    def _get_initial_token(self) -> torch.Tensor:
        dev = next(self.parameters()).device
        text_init = torch.full((1, 1, 1), self.text_card, device=dev, dtype=torch.long)
        aud_init = torch.full((1, self.n_q, 1), self.card, device=dev, dtype=torch.long)
        return torch.cat([text_init, aud_init], dim=1)

    def embed_codes(self, sequence: torch.Tensor) -> torch.Tensor:
        out = self.text_emb(sequence[:, 0].clamp(min=0))
        for cb in range(self.n_q):
            out = out + self.emb[cb](sequence[:, cb + 1].clamp(min=0))
        return out

    def forward_depformer_training(
        self,
        sequence: torch.Tensor,
        transformer_out: torch.Tensor,
    ) -> torch.Tensor:
        bsz, _, seq_len = sequence.shape
        dep_inputs = []
        for cb in range(self.dep_q):
            t_in = self.depformer_in[cb](transformer_out)
            if cb == 0:
                tok_in = self.depformer_text_emb(sequence[:, 0].clamp(min=0))
            else:
                tok_in = self.depformer_emb[cb - 1](sequence[:, cb].clamp(min=0))
            dep_inputs.append(t_in + tok_in)
        dep_in = torch.stack(dep_inputs, dim=2).view(bsz * seq_len, self.dep_q, -1)
        h = dep_in
        for layer in self.depformer.layers:
            h = layer(h)
        all_logits = [
            self.linears[cb](h[:, cb]).view(bsz, seq_len, -1)
            for cb in range(self.dep_q)
        ]
        return torch.stack(all_logits, dim=1)


@dataclass
class _TrainSample:
    codes: torch.Tensor  # [1 + n_q, T]
    prototype_latent: torch.Tensor | None


def _iter_training_samples(
    bank: OSMAPSPrototypeBank,
    mimi: Any | None,
    lm: Any,
    seq_frames: int,
    audio_dict: dict[tuple[str, str], list[np.ndarray]],
    mock: bool,
    device: torch.device,
    seed: int = 42,
) -> Iterator[_TrainSample]:
    """Yield bounded training sequences paired with their OS-MAPS style prototype."""
    rng = np.random.default_rng(seed)
    n_q = int(getattr(lm, "n_q", 16))
    card = int(getattr(lm, "card", 2048))
    text_card = int(getattr(lm, "text_card", 32000))
    keys = sorted(audio_dict.keys())
    if not keys:
        keys = [("default", "default")]

    idx = 0
    while True:
        key = keys[idx % len(keys)]
        idx += 1
        proto_entry = bank.lookup(key[0], key[1])
        proto_latent = proto_entry["latent"] if proto_entry is not None else None
        proto_codes_8 = proto_entry["codes_8"] if proto_entry is not None else None

        if mock or mimi is None:
            codes = torch.zeros((1 + n_q, seq_frames), dtype=torch.long, device=device)
            codes[0, :] = torch.from_numpy(rng.integers(0, min(text_card, 32), size=seq_frames)).to(device)
            codes[1:, :] = torch.from_numpy(rng.integers(0, card, size=(n_q, seq_frames))).to(device)
            if proto_codes_8 is not None:
                p_len = min(4, proto_codes_8.shape[-1], seq_frames)
                codes[1:9, :p_len] = (proto_codes_8[:, :p_len] % card).to(device)
            yield _TrainSample(codes=codes, prototype_latent=proto_latent)
        else:
            clips = audio_dict[key]
            wav_np = clips[idx % len(clips)]
            target_samples = seq_frames * FRAME_SAMPLES
            if wav_np.size < target_samples:
                wav_np = np.tile(wav_np, int(np.ceil(target_samples / wav_np.size)))[:target_samples]
            else:
                wav_np = wav_np[:target_samples]
            with torch.no_grad():
                mimi.set_num_codebooks(8)
                wav_t = torch.from_numpy(wav_np).to(device=device, dtype=torch.float32).view(1, 1, -1)
                a_codes = mimi.encode(wav_t)[0, :8, :seq_frames].long()
            t_len = int(a_codes.shape[-1])
            codes = torch.zeros((1 + n_q, t_len), dtype=torch.long, device=device)
            codes[0, :] = 3  # TEXT_PAD
            codes[1:9, :] = a_codes
            # User audio stream placeholder (silence/neutral).
            codes[9:, :] = a_codes[: n_q - 8, :]
            if proto_codes_8 is not None and t_len > 6:
                p_len = min(4, proto_codes_8.shape[-1], t_len // 4)
                codes[1:9, :p_len] = proto_codes_8[:, :p_len].to(device)
            yield _TrainSample(codes=codes, prototype_latent=proto_latent)


def _load_real_lm_and_mimi(device: torch.device) -> tuple[Any, Any]:
    """Load DuetaSpan-7B + Mimi onto GPU 1 in bf16 for OS-MAPS LoRA training."""
    from huggingface_hub import hf_hub_download
    from contextspan.moshi.models import loaders
    from contextspan.moshi.models.lm import LMModel

    mimi_path = hf_hub_download(MOSHI_UNGATED_REPO, loaders.MIMI_NAME)
    ck_path = hf_hub_download(DUETASPAN_WEIGHTS_REPO, DUETASPAN_WEIGHTS_FILE)
    mimi = loaders.get_mimi(mimi_path, device=device)
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad_(False)

    lm_kwargs = dict(loaders._lm_kwargs)
    lm_kwargs["dep_q"] = 16
    with torch.device("meta"):
        lm = LMModel(device="meta", dtype=torch.bfloat16, **lm_kwargs)

    ckpt = torch.load(ck_path, map_location="cpu", weights_only=False, mmap=True)
    raw_sd = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    clean_keys = {k: k.replace("._orig_mod.", ".") for k in list(raw_sd.keys())}
    if any(ck.endswith(".lora_A") for ck in clean_keys.values()):
        meta = ckpt.get("lora")
        cs_lora.wrap(lm, {ck: None for ck in clean_keys.values()}, int(meta["r"]), float(meta["alpha"]))
    streamed_sd = {
        clean_keys[k]: raw_sd.pop(k).to(device=device, dtype=torch.bfloat16)
        for k in list(clean_keys.keys())
    }
    del raw_sd, ckpt
    gc.collect()
    lm.load_state_dict(streamed_sd, assign=True)
    del streamed_sd
    gc.collect()
    lm.train()
    return lm, mimi


def train_os_maps(args: argparse.Namespace) -> dict[str, Any]:
    """Build OS-MAPS prototype bank and train Rank-16 LoRA on layers[-2:] + depformer + linears."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.mock:
        device = torch.device("cpu" if args.device == "auto" else args.device)
        mimi: Any = None
        lm: Any = MockLM(dtype=torch.bfloat16).to(device)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        device = torch.device("cuda:0" if args.device == "auto" and torch.cuda.is_available() else args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        lm, mimi = _load_real_lm_and_mimi(device=device)

    audio_dict = collect_expressive_audio_dict(
        sprint2_dir=Path(args.sprint2_dir),
        max_per_category=args.max_per_category,
        use_expresso=not args.local_only and not args.mock,
        mock=args.mock,
        seed=args.seed,
    )
    bank = OSMAPSPrototypeBank.build_from_audio_dict(
        audio_dict=audio_dict,
        mimi=mimi,
        proto_frames=args.proto_frames,
        device=device,
    )
    bank.text_tag_map.update(
        {
            "warm_happy": ("happy", "default"),
            "empathetic_calm": ("sad", "default"),
            "urgent_alert": ("angry", "default"),
            "curious_thoughtful": ("default", "default"),
            "serious_measured": ("sad", "default"),
            "neutral_clear": ("default", "default"),
        }
    )
    bank_path = bank.save(args.bank_out)

    wrapped_names = apply_os_maps_lora(lm, r=args.lora_r, alpha=args.lora_alpha)
    verify_lora_gradient_isolation(lm)

    trainable_params = [p for p in lm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    sample_iter = _iter_training_samples(
        bank=bank,
        mimi=mimi,
        lm=lm,
        seq_frames=args.seq_frames,
        audio_dict=audio_dict,
        mock=args.mock,
        device=device,
        seed=args.seed,
    )

    grad_accum = max(1, int(args.grad_accum))
    loss_history: list[dict[str, float]] = []
    grad_norms_verified = False

    lm.train()
    for step_idx in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            batch_samples = [next(sample_iter) for _ in range(args.batch_size)]
            codes = torch.stack([s.codes for s in batch_samples], dim=0)
            proto_lat = batch_samples[0].prototype_latent
            loss, _ = forward_os_maps_split(
                lm=lm,
                codes=codes,
                prototype_latent=proto_lat,
                strength=args.strength,
                use_grad_checkpoint=bool(args.grad_checkpoint),
            )
            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

        if not grad_norms_verified:
            # Verify frozen layers received zero gradients while target LoRA adapters received grads.
            num_layers = len(lm.transformer.layers)
            split_idx = max(0, num_layers - 2)
            for idx in range(split_idx):
                for p in lm.transformer.layers[idx].parameters():
                    assert p.grad is None, f"Frozen layer {idx} unexpectedly received a gradient!"
            has_target_grad = any(p.grad is not None for p in trainable_params)
            assert has_target_grad, "No trainable OS-MAPS LoRA parameter received a gradient!"
            grad_norms_verified = True

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

        if step_idx == 1 or step_idx % max(1, args.log_every) == 0 or step_idx == args.steps:
            loss_history.append({"step": float(step_idx), "loss": step_loss})

    max_vram_gib = (
        float(torch.cuda.max_memory_allocated(0)) / (1024.0 ** 3)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    if device.type == "cuda" and max_vram_gib > MAX_VRAM_BUDGET_GIB:
        raise RuntimeError(
            f"Peak VRAM {max_vram_gib:.2f} GiB exceeded {MAX_VRAM_BUDGET_GIB:.2f} GiB guard!"
        )

    lora_sd = extract_lora_state_dict(lm)
    lora_out = Path(args.lora_out)
    lora_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": lora_sd,
            "lora": {"r": int(args.lora_r), "alpha": float(args.lora_alpha)},
            "meta": {
                "steps": int(args.steps),
                "adapted_layers": wrapped_names,
                "max_vram_gib": max_vram_gib,
                "mock": bool(args.mock),
            },
        },
        str(lora_out),
    )

    report = {
        "bank_path": str(bank_path),
        "lora_path": str(lora_out),
        "num_prototypes": len(bank.prototypes),
        "prototype_keys": [f"{k[0]}:{k[1]}" for k in sorted(bank.prototypes.keys())],
        "num_adapted_linears": len(wrapped_names),
        "trainable_params": sum(p.numel() for p in trainable_params),
        "max_vram_gib": round(max_vram_gib, 4),
        "grad_isolation_verified": grad_norms_verified,
        "loss_history": loss_history,
        "mock": bool(args.mock),
    }
    if args.metrics_out:
        m_path = Path(args.metrics_out)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for OS-MAPS prototype bank + LoRA training."""
    parser = argparse.ArgumentParser(description="Train OS-MAPS prototypes and Rank-16 LoRA.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--seq-frames", type=int, default=32)
    parser.add_argument("--proto-frames", type=int, default=DEFAULT_PROTO_FRAMES)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--max-per-category", type=int, default=6)
    parser.add_argument("--sprint2-dir", type=str, default="results/sprint2")
    parser.add_argument("--bank-out", type=str, default="results/sprint3/os_maps_prototypes.pt")
    parser.add_argument("--lora-out", type=str, default="results/sprint3/os_maps_lora.pt")
    parser.add_argument("--metrics-out", type=str, default="results/sprint3/os_maps_metrics.json")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = train_os_maps(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
