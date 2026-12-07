"""Train Mimi-SR32 (Proposal 4): 8-CB -> 32-CB Mimi latent & RVQ super-resolution."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from math import gcd
import os
from pathlib import Path
import sys
import time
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

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONTEXTSPAN_DIR = _REPO_ROOT / "vendor" / "Context-Spanning"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_CONTEXTSPAN_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTEXTSPAN_DIR))

from arcuate.mimi_sr32 import (  # noqa: E402
    CODEBOOK_CARDINALITY,
    LATENT_DIM,
    MimiSR32Net,
    TOTAL_CODEBOOKS,
    decode_from_discrete,
    decode_from_latent,
    save_mimi_sr32,
)

SAMPLE_RATE = 24000
FRAME_RATE_HZ = 12.5
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz
MOSHI_UNGATED_REPO = "kyutai/moshiko-pytorch-bf16"


def _ensure_gpu1_pinned() -> None:
    """Apply GPU-1 isolation env vars cleanly."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def _resample_to_24k_mono(audio: np.ndarray, src_sr: int) -> np.ndarray:
    """Convert waveform to contiguous 24 kHz mono float32."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(src_sr) != SAMPLE_RATE and arr.size > 0:
        g = gcd(int(src_sr), SAMPLE_RATE)
        arr = resample_poly(arr, SAMPLE_RATE // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def is_val_sample(sample_key: str, val_mod: int = 10) -> bool:
    """Deterministic hash-based 90/10 train/val split preventing any leakage."""
    digest = hashlib.sha256(sample_key.encode("utf-8")).digest()
    return (digest[0] % val_mod) == 0


def _discover_local_wavs(results_dir: Path) -> list[Path]:
    """Collect local WAVs under ``results/`` excluding generated sr32 sample outputs."""
    if not results_dir.exists():
        return []
    wavs = sorted(
        p
        for p in results_dir.rglob("*.wav")
        if "mimi_sr32_samples" not in p.parts
    )
    return wavs


def _synthetic_waveform_stream(
    split: str,
    window_samples: int,
    seed: int = 42,
) -> Iterator[np.ndarray]:
    """Yield deterministic speech-like harmonic waveforms for ``--mock`` mode."""
    rng = np.random.default_rng(seed + (101 if split == "val" else 0))
    t = np.arange(window_samples, dtype=np.float32) / float(SAMPLE_RATE)
    idx = 0
    while True:
        key = f"mock_sr32_{idx}"
        idx += 1
        want_val = split == "val"
        if is_val_sample(key) != want_val:
            continue
        f0 = float(rng.uniform(110.0, 260.0))
        mod = 1.0 + 0.35 * np.sin(2.0 * np.pi * float(rng.uniform(2.0, 5.5)) * t)
        wav = (
            0.25 * np.sin(2.0 * np.pi * f0 * t)
            + 0.14 * np.sin(2.0 * np.pi * 2.0 * f0 * t + 0.4)
            + 0.08 * np.sin(2.0 * np.pi * 3.0 * f0 * t + 0.9)
        ) * mod
        wav = wav.astype(np.float32)
        yield wav


def _decode_hf_audio(audio_obj: Any) -> tuple[np.ndarray, int] | None:
    """Decode HF datasets audio dict whether decoded (`array`) or raw (`bytes`/`path`)."""
    if not isinstance(audio_obj, dict):
        return None
    if "array" in audio_obj and audio_obj["array"] is not None:
        return np.asarray(audio_obj["array"], dtype=np.float32), int(audio_obj.get("sampling_rate", SAMPLE_RATE))
    raw_bytes = audio_obj.get("bytes")
    if raw_bytes:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return np.asarray(arr, dtype=np.float32), int(sr)
    raw_path = audio_obj.get("path")
    if raw_path and Path(raw_path).is_file():
        arr, sr = sf.read(str(raw_path), dtype="float32", always_2d=False)
        return np.asarray(arr, dtype=np.float32), int(sr)
    return None


def _iter_expresso_and_local_windows(
    split: str,
    window_samples: int,
    local_wav_dir: Path,
    use_expresso: bool = True,
    max_buffer_windows: int = 16,
    max_cached_windows: int = 800,
    seed: int = 42,
) -> Iterator[np.ndarray]:
    """Stream 24 kHz mono windows from ``ylacombe/expresso`` + local WAVs with bounded memory."""
    want_val = split == "val"
    ring: deque[np.ndarray] = deque(maxlen=max_buffer_windows)
    rng = np.random.default_rng(seed + (1 if want_val else 0))
    cached_windows: list[np.ndarray] = []

    def _chunk_audio(arr: np.ndarray) -> list[np.ndarray]:
        if arr.size == 0:
            return []
        if arr.size < window_samples:
            reps = int(np.ceil(window_samples / arr.size))
            return [np.tile(arr, reps)[:window_samples].astype(np.float32)]
        windows: list[np.ndarray] = []
        for start in range(0, arr.size - window_samples + 1, window_samples):
            windows.append(np.ascontiguousarray(arr[start : start + window_samples], dtype=np.float32))
        return windows

    local_wavs = _discover_local_wavs(local_wav_dir)
    if not use_expresso and not local_wavs:
        yield from _synthetic_waveform_stream(split=split, window_samples=window_samples, seed=seed)
        return

    # 1. Stream ylacombe/expresso once into bounded cache (avoiding torchcodec requirement).
    if use_expresso:
        try:
            from datasets import Audio, load_dataset

            ds = load_dataset("ylacombe/expresso", split="train", streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for idx, row in enumerate(ds):
                row_id = str(row.get("id") or row.get("file") or f"expresso_{idx}")
                if is_val_sample(f"expresso:{row_id}") != want_val:
                    continue
                decoded = _decode_hf_audio(row.get("audio"))
                if decoded is None:
                    continue
                arr = _resample_to_24k_mono(decoded[0], decoded[1])
                for win in _chunk_audio(arr):
                    cached_windows.append(win)
                    ring.append(win)
                    if len(ring) >= max_buffer_windows:
                        pop_idx = int(rng.integers(0, len(ring)))
                        ring_list = list(ring)
                        chosen = ring_list.pop(pop_idx)
                        ring.clear()
                        ring.extend(ring_list)
                        yield chosen
                if len(cached_windows) >= max_cached_windows:
                    break
            while ring:
                yield ring.popleft()
        except Exception:
            # Graceful fallback to local WAVs when HF streaming is offline/unavailable.
            pass

    # 2. Local 24 kHz WAVs under results/ (bounded read one file at a time).
    for wav_path in local_wavs:
        rel_key = f"local:{wav_path.as_posix()}"
        if is_val_sample(rel_key) != want_val:
            continue
        try:
            audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            arr = _resample_to_24k_mono(audio, int(sr))
            for win in _chunk_audio(arr):
                cached_windows.append(win)
                yield win
        except Exception:
            continue

    if not cached_windows:
        yield from _synthetic_waveform_stream(split=split, window_samples=window_samples, seed=seed)
        return

    while True:
        order = rng.permutation(len(cached_windows))
        for idx in order:
            yield cached_windows[int(idx)]


class MockMimi(nn.Module):
    """Lightweight deterministic Mimi stand-in for fast ``--mock`` CPU/GPU tests."""

    def __init__(
        self,
        num_codebooks: int = TOTAL_CODEBOOKS,
        card: int = CODEBOOK_CARDINALITY,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.sample_rate = SAMPLE_RATE
        self.frame_rate = FRAME_RATE_HZ
        self.total_codebooks = int(num_codebooks)
        self._num_codebooks = int(num_codebooks)
        self.card = int(card)
        self.latent_dim = int(latent_dim)

        # Deterministic codebook embeddings [32, card, 512] kept small via factored table.
        self.cb_emb = nn.Embedding(self.total_codebooks * self.card, self.latent_dim)
        with torch.no_grad():
            nn.init.normal_(self.cb_emb.weight, mean=0.0, std=0.04)
            # First 8 codebooks carry coarser energy, remaining 24 carry finer residual.
            self.cb_emb.weight[8 * self.card :].mul_(0.35)

        self.frame_proj = nn.Linear(FRAME_SAMPLES, self.total_codebooks, bias=False)
        self.decoder_transformer = nn.Identity()
        self.decoder = nn.ConvTranspose1d(
            self.latent_dim,
            1,
            kernel_size=FRAME_SAMPLES // 2,
            stride=FRAME_SAMPLES // 2,
            bias=False,
        )
        with torch.no_grad():
            nn.init.normal_(self.frame_proj.weight, std=0.05)
            nn.init.normal_(self.decoder.weight, std=0.02)

    @property
    def num_codebooks(self) -> int:
        return self._num_codebooks

    def set_num_codebooks(self, n: int) -> None:
        self._num_codebooks = int(n)

    def _to_encoder_framerate(self, x: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False)

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        bsz, _, samples = wav.shape
        n_frames = max(1, samples // FRAME_SAMPLES)
        usable = n_frames * FRAME_SAMPLES
        frames = wav[:, 0, :usable].reshape(bsz, n_frames, FRAME_SAMPLES)
        proj = self.frame_proj(frames)  # [B, T, 32]
        scaled = ((torch.tanh(proj) + 1.0) * 0.5 * (self.card - 1)).long()
        codes = scaled.permute(0, 2, 1).contiguous()
        return codes[:, : self._num_codebooks, :]

    def decode_latent(self, codes: torch.Tensor) -> torch.Tensor:
        bsz, n_q, n_frames = codes.shape
        offsets = (
            torch.arange(n_q, device=codes.device, dtype=torch.long).view(1, n_q, 1) * self.card
        )
        flat_idx = (codes.long() + offsets).reshape(-1)
        embs = self.cb_emb(flat_idx).view(bsz, n_q, n_frames, self.latent_dim)
        return embs.sum(dim=1).permute(0, 2, 1).contiguous()  # [B, 512, T]

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        emb = self.decode_latent(codes)
        return decode_from_latent(self, emb)


def compute_snr_and_sisdr(pred: torch.Tensor, target: torch.Tensor) -> tuple[float, float]:
    """Compute batch-mean SNR (dB) and SI-SDR (dB) for ``[B, 1, S]`` waveforms."""
    min_len = min(pred.shape[-1], target.shape[-1])
    p = pred[..., :min_len].reshape(pred.shape[0], -1).float()
    t = target[..., :min_len].reshape(target.shape[0], -1).float()
    eps = 1e-8

    noise = p - t
    snr = 10.0 * torch.log10((t.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))

    t_zm = t - t.mean(dim=-1, keepdim=True)
    p_zm = p - p.mean(dim=-1, keepdim=True)
    alpha = (p_zm * t_zm).sum(dim=-1, keepdim=True) / (t_zm.pow(2).sum(dim=-1, keepdim=True) + eps)
    proj = alpha * t_zm
    err = p_zm - proj
    si_sdr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + eps) / (err.pow(2).sum(dim=-1) + eps))
    return float(snr.mean().item()), float(si_sdr.mean().item())


def compute_multiscale_log_mel_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: tuple[int, ...] = (512, 1024, 2048),
) -> float:
    """Compute multi-scale log-spectral magnitude L1 distance (Mel/STFT proxy)."""
    min_len = min(pred.shape[-1], target.shape[-1])
    p = pred[..., :min_len].reshape(-1, min_len).float()
    t = target[..., :min_len].reshape(-1, min_len).float()
    losses: list[torch.Tensor] = []
    for n_fft in fft_sizes:
        if min_len < n_fft:
            continue
        win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
        hop = n_fft // 4
        sp_p = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sp_t = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        losses.append(F.l1_loss(torch.log(sp_p + 1e-5), torch.log(sp_t + 1e-5)))
    if not losses:
        return float(F.l1_loss(p, t).item())
    return float(torch.stack(losses).mean().item())


def multi_res_stft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable multi-resolution STFT perceptual loss."""
    min_len = min(pred.shape[-1], target.shape[-1])
    p = pred[..., :min_len].reshape(-1, min_len).float()
    t = target[..., :min_len].reshape(-1, min_len).float()
    total = p.new_zeros(())
    count = 0
    for n_fft in (256, 512, 1024):
        if min_len < n_fft:
            continue
        win = torch.hann_window(n_fft, device=p.device, dtype=p.dtype)
        hop = n_fft // 4
        sp_p = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sp_t = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sc_loss = torch.norm(sp_t - sp_p, p="fro") / (torch.norm(sp_t, p="fro") + 1e-6)
        mag_loss = F.l1_loss(torch.log(sp_p + 1e-5), torch.log(sp_t + 1e-5))
        total = total + sc_loss + mag_loss
        count += 1
    return total / max(1, count)


def _compute_optional_wer(
    ref_wavs: list[np.ndarray],
    cand_wavs: list[np.ndarray],
) -> float | None:
    """Optionally compute Whisper WER if Whisper + jiwer are installed."""
    try:
        import whisper  # type: ignore
    except Exception:
        return None
    try:
        model = whisper.load_model("tiny", device="cpu")
        total_words = 0
        total_errs = 0
        for r, c in zip(ref_wavs, cand_wavs):
            r_16 = resample_poly(r, 2, 3).astype(np.float32)
            c_16 = resample_poly(c, 2, 3).astype(np.float32)
            ref_txt = model.transcribe(r_16, fp16=False).get("text", "").strip().lower().split()
            hyp_txt = model.transcribe(c_16, fp16=False).get("text", "").strip().lower().split()
            if not ref_txt:
                continue
            # Simple Levenshtein word edit distance.
            dp = list(range(len(hyp_txt) + 1))
            for i, rw in enumerate(ref_txt, 1):
                new_dp = [i]
                for j, hw in enumerate(hyp_txt, 1):
                    cost = 0 if rw == hw else 1
                    new_dp.append(min(dp[j] + 1, new_dp[j - 1] + 1, dp[j - 1] + cost))
                dp = new_dp
            total_errs += dp[-1]
            total_words += len(ref_txt)
        return float(total_errs / total_words) if total_words > 0 else 0.0
    except Exception:
        return None


@dataclass
class VariantMetrics:
    """Validation comparison metrics for one Mimi decoding variant."""

    variant: str
    snr_vs_oracle_db: float
    si_sdr_vs_oracle_db: float
    snr_vs_ref_db: float
    si_sdr_vs_ref_db: float
    log_mel_l1_vs_oracle: float
    log_mel_l1_vs_ref: float
    mean_frame_latency_ms: float
    wer_vs_ref: float | None = None


def _next_batch(stream: Iterator[np.ndarray], batch_size: int, device: torch.device) -> torch.Tensor:
    clips = [next(stream) for _ in range(batch_size)]
    arr = np.stack(clips, axis=0)  # [B, samples]
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32).unsqueeze(1)


@torch.no_grad()
def evaluate_variants(
    model: MimiSR32Net,
    mimi: Any,
    val_stream: Iterator[np.ndarray],
    batch_size: int,
    num_batches: int,
    device: torch.device,
    samples_dir: Path,
    eval_wer: bool = False,
) -> dict[str, VariantMetrics]:
    """Compare 8-CB, Mimi-SR32 Latent, Mimi-SR32 Discrete, and 32-CB Oracle on held-out val."""
    model.eval()
    samples_dir.mkdir(parents=True, exist_ok=True)
    variants = ("8-CB", "Mimi-SR32 Latent", "Mimi-SR32 Discrete", "32-CB Oracle")
    accum: dict[str, dict[str, list[float]]] = {
        v: {
            "snr_oracle": [],
            "sisdr_oracle": [],
            "snr_ref": [],
            "sisdr_ref": [],
            "mel_oracle": [],
            "mel_ref": [],
            "lat_ms": [],
        }
        for v in variants
    }
    saved_refs: list[np.ndarray] = []
    saved_by_var: dict[str, list[np.ndarray]] = {v: [] for v in variants}

    for b_idx in range(num_batches):
        wav = _next_batch(val_stream, batch_size=batch_size, device=device)
        mimi.set_num_codebooks(TOTAL_CODEBOOKS)
        codes_32 = mimi.encode(wav)
        codes_8 = codes_32[:, :8, :]
        n_frames = int(codes_8.shape[-1])
        emb_8 = mimi.decode_latent(codes_8)

        # 4. 32-CB Oracle
        t0 = time.perf_counter()
        mimi.set_num_codebooks(TOTAL_CODEBOOKS)
        wav_oracle = mimi.decode(codes_32)
        if device.type == "cuda":
            torch.cuda.synchronize()
        accum["32-CB Oracle"]["lat_ms"].append(((time.perf_counter() - t0) * 1000.0) / max(1, n_frames))

        # 1. 8-CB Baseline
        t0 = time.perf_counter()
        wav_8cb = decode_from_latent(mimi, emb_8)
        if device.type == "cuda":
            torch.cuda.synchronize()
        accum["8-CB"]["lat_ms"].append(((time.perf_counter() - t0) * 1000.0) / max(1, n_frames))

        # 2 & 3. Mimi-SR32 forward + Latent / Discrete decode
        t_net0 = time.perf_counter()
        emb_hat, logits_24 = model(emb_8)
        if device.type == "cuda":
            torch.cuda.synchronize()
        net_ms = (time.perf_counter() - t_net0) * 1000.0

        t0 = time.perf_counter()
        wav_sr_lat = decode_from_latent(mimi, emb_hat)
        if device.type == "cuda":
            torch.cuda.synchronize()
        accum["Mimi-SR32 Latent"]["lat_ms"].append((net_ms + (time.perf_counter() - t0) * 1000.0) / max(1, n_frames))

        t0 = time.perf_counter()
        wav_sr_disc = decode_from_discrete(mimi, codes_8, logits_24)
        if device.type == "cuda":
            torch.cuda.synchronize()
        accum["Mimi-SR32 Discrete"]["lat_ms"].append((net_ms + (time.perf_counter() - t0) * 1000.0) / max(1, n_frames))

        outputs = {
            "8-CB": wav_8cb,
            "Mimi-SR32 Latent": wav_sr_lat,
            "Mimi-SR32 Discrete": wav_sr_disc,
            "32-CB Oracle": wav_oracle,
        }

        for v_name, pred_wav in outputs.items():
            snr_o, sisdr_o = compute_snr_and_sisdr(pred_wav, wav_oracle)
            snr_r, sisdr_r = compute_snr_and_sisdr(pred_wav, wav)
            mel_o = compute_multiscale_log_mel_l1(pred_wav, wav_oracle)
            mel_r = compute_multiscale_log_mel_l1(pred_wav, wav)
            accum[v_name]["snr_oracle"].append(snr_o)
            accum[v_name]["sisdr_oracle"].append(sisdr_o)
            accum[v_name]["snr_ref"].append(snr_r)
            accum[v_name]["sisdr_ref"].append(sisdr_r)
            accum[v_name]["mel_oracle"].append(mel_o)
            accum[v_name]["mel_ref"].append(mel_r)

        if b_idx == 0:
            ref_np = wav[0, 0].detach().cpu().numpy().astype(np.float32)
            sf.write(str(samples_dir / "sample_00_ref.wav"), ref_np, SAMPLE_RATE, subtype="PCM_16")
            saved_refs.append(ref_np)
            slug_map = {
                "8-CB": "8cb",
                "Mimi-SR32 Latent": "sr32_latent",
                "Mimi-SR32 Discrete": "sr32_discrete",
                "32-CB Oracle": "32cb_oracle",
            }
            for v_name, pred_wav in outputs.items():
                pred_np = pred_wav[0, 0].detach().cpu().numpy().astype(np.float32)
                sf.write(
                    str(samples_dir / f"sample_00_{slug_map[v_name]}.wav"),
                    pred_np,
                    SAMPLE_RATE,
                    subtype="PCM_16",
                )
                saved_by_var[v_name].append(pred_np)

    results: dict[str, VariantMetrics] = {}
    for v_name in variants:
        d = accum[v_name]
        wer = _compute_optional_wer(saved_refs, saved_by_var[v_name]) if eval_wer else None
        results[v_name] = VariantMetrics(
            variant=v_name,
            snr_vs_oracle_db=float(np.mean(d["snr_oracle"])),
            si_sdr_vs_oracle_db=float(np.mean(d["sisdr_oracle"])),
            snr_vs_ref_db=float(np.mean(d["snr_ref"])),
            si_sdr_vs_ref_db=float(np.mean(d["sisdr_ref"])),
            log_mel_l1_vs_oracle=float(np.mean(d["mel_oracle"])),
            log_mel_l1_vs_ref=float(np.mean(d["mel_ref"])),
            mean_frame_latency_ms=float(np.mean(d["lat_ms"])),
            wer_vs_ref=wer,
        )
    return results


def _load_real_mimi(device: torch.device) -> Any:
    """Load frozen Mimi tokenizer from ungated HuggingFace repo."""
    from huggingface_hub import hf_hub_download
    from contextspan.moshi.models import loaders

    mimi_path = hf_hub_download(MOSHI_UNGATED_REPO, loaders.MIMI_NAME)
    mimi = loaders.get_mimi(mimi_path, device=device)
    mimi.eval()
    mimi.set_num_codebooks(TOTAL_CODEBOOKS)
    for p in mimi.parameters():
        p.requires_grad_(False)
    return mimi


def train_mimi_sr32(args: argparse.Namespace) -> dict[str, Any]:
    """Run Mimi-SR32 training and held-out validation comparison."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.mock:
        device = torch.device("cpu" if args.device == "auto" else args.device)
        mimi: Any = MockMimi().to(device)
        mimi.eval()
        for p in mimi.parameters():
            p.requires_grad_(False)
    else:
        _ensure_gpu1_pinned()
        if args.device == "auto":
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        mimi = _load_real_mimi(device=device)

    model = MimiSR32Net().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.steps))

    window_samples = int(args.seq_frames) * FRAME_SAMPLES
    if args.mock:
        train_stream = _synthetic_waveform_stream("train", window_samples, seed=args.seed)
        val_stream = _synthetic_waveform_stream("val", window_samples, seed=args.seed)
    else:
        local_dir = Path(args.local_wav_dir)
        train_stream = _iter_expresso_and_local_windows(
            "train",
            window_samples=window_samples,
            local_wav_dir=local_dir,
            use_expresso=not args.local_only,
            seed=args.seed,
        )
        val_stream = _iter_expresso_and_local_windows(
            "val",
            window_samples=window_samples,
            local_wav_dir=local_dir,
            use_expresso=not args.local_only,
            seed=args.seed,
        )

    loss_history: list[dict[str, float]] = []
    model.train()
    for step_idx in range(1, args.steps + 1):
        wav = _next_batch(train_stream, batch_size=args.batch_size, device=device)
        with torch.no_grad():
            mimi.set_num_codebooks(TOTAL_CODEBOOKS)
            codes_32 = mimi.encode(wav)
            codes_8 = codes_32[:, :8, :]
            target_24 = codes_32[:, 8:, :]
            emb_8 = mimi.decode_latent(codes_8)
            emb_32 = mimi.decode_latent(codes_32)

        emb_hat, logits_24 = model(emb_8)
        loss_lat = F.smooth_l1_loss(emb_hat, emb_32)
        loss_ce = F.cross_entropy(
            logits_24.reshape(-1, logits_24.shape[-1]),
            target_24.reshape(-1),
        )
        loss = loss_lat + float(args.lambda_ce) * loss_ce
        if float(args.stft_weight) > 0.0:
            wav_hat = decode_from_latent(mimi, emb_hat)
            loss = loss + float(args.stft_weight) * multi_res_stft_loss(wav_hat, wav)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step_idx == 1 or step_idx % max(1, args.log_every) == 0 or step_idx == args.steps:
            loss_history.append(
                {
                    "step": float(step_idx),
                    "total_loss": float(loss.item()),
                    "latent_loss": float(loss_lat.item()),
                    "ce_loss": float(loss_ce.item()),
                }
            )

    val_metrics = evaluate_variants(
        model=model,
        mimi=mimi,
        val_stream=val_stream,
        batch_size=args.batch_size,
        num_batches=args.val_batches,
        device=device,
        samples_dir=Path(args.samples_dir),
        eval_wer=bool(args.eval_wer),
    )

    ckpt_path = save_mimi_sr32(
        model,
        args.out,
        metadata={
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seq_frames": int(args.seq_frames),
            "lr": float(args.lr),
            "mock": bool(args.mock),
        },
    )

    report = {
        "checkpoint": str(ckpt_path),
        "mock": bool(args.mock),
        "device": str(device),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "seq_frames": int(args.seq_frames),
        "lr": float(args.lr),
        "loss_history": loss_history,
        "validation_variants": {k: asdict(v) for k, v in val_metrics.items()},
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Mimi-SR32 training."""
    parser = argparse.ArgumentParser(description="Train Mimi-SR32 (8-CB -> 32-CB super-resolution).")
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-frames", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda-ce", type=float, default=0.25)
    parser.add_argument("--stft-weight", type=float, default=0.0)
    parser.add_argument("--out", type=str, default="results/sprint3/mimi_sr32.pt")
    parser.add_argument("--metrics-out", type=str, default="results/sprint3/mimi_sr32_metrics.json")
    parser.add_argument("--samples-dir", type=str, default="results/sprint3/mimi_sr32_samples")
    parser.add_argument("--local-wav-dir", type=str, default="results")
    parser.add_argument("--local-only", action="store_true")
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-wer", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = train_mimi_sr32(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
