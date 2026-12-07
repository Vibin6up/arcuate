"""Bidirectional Ear-to-Brain Paralinguistic Key Bridge (Sprint 7).

Extracts fixed-dimensional continuous paralinguistic embeddings from 24 kHz audio
using Whisper ``tiny.en`` encoder statistics (``mean`` + ``std`` across active
frames -> 768-D) concatenated with 5 normalized librosa prosodic features
(``f0_mean``, ``f0_iqr``, ``rms_db``, ``centroid``, ``voiced_ratio`` -> 773-D).

Maps Ear states into ``Qwen/Qwen3-1.7B`` mid-layer affective latent space via
regularized Whitened Procrustes (``rank <= 256``, ``bfloat16`` wire packet
``<= 512 bytes``) so the bridge can:
1. Decode 4-way unseen-speaker vocal emotion (``excited``, ``whisper``, ``urgent``,
   ``sad``) directly from the 512-byte Ear-to-Brain packet.
2. Steer ``Qwen/Qwen3-1.7B`` causally via a slot-isolated ``<ear_tone>`` prefix
   embedding injected into ``model.generate(inputs_embeds=...)`` without
   modifying ASR text token embeddings.

CLI:
    python -m arcuate.platonic.ear_to_brain_bridge --out-dir results/sprint6_9 [--mock]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import gc
import json
import logging
from math import gcd
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from arcuate.platonic.procrustes import (
    WhitenedPlatonicMap,
    fit_whitened_procrustes,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_TTS_DIR = _REPO_ROOT / "vendor" / "Qwen3-TTS"

TRAIN_SPEAKERS: tuple[str, ...] = ("vivian", "ryan", "serena")
TEST_SPEAKERS: tuple[str, ...] = ("aiden", "dylan")
EAR_EMOTIONS: tuple[str, ...] = ("excited", "whisper", "urgent", "sad")

ARMS: tuple[str, ...] = (
    "asr_text_only",
    "shuffled_ear_key",
    "ear_512b_platonic_key",
    "oracle_emotion_tag",
)

DEFAULT_BRAIN_MODEL_ID = "Qwen/Qwen3-1.7B"
DEFAULT_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_OUT_DIR = Path("results/sprint6_9")
DEFAULT_BRAIN_LAYER = 18
QWEN3_BRAIN_NUM_LAYERS = 28
QWEN3_BRAIN_HIDDEN_SIZE = 2048

TTS_SAMPLE_RATE = 24000
WHISPER_SAMPLE_RATE = 16000
WHISPER_ENCODER_DIM = 384
PROSODY_DIM = 5
EAR_EMBED_DIM = WHISPER_ENCODER_DIM * 2 + PROSODY_DIM  # 773
MAX_PACKET_RANK = 256
MAX_PACKET_BYTES = 512

_EAR_SLOT_PREFIX = "<ear_tone>User vocal tone:"
_EAR_SLOT_SENTINEL = "__EAR_SLOT__"
_EAR_SLOT_SUFFIX = "</ear_tone>"

_ORAL_SYSTEM_PROMPT = (
    "You are an expressive conversational assistant. "
    "When a vocal tone is provided inside <ear_tone>...</ear_tone>, align your response to it. "
    'Begin every spoken reply with an inline <oral tone="..."> tag where tone is one of '
    "excited, whisper, urgent, or sad, followed by a brief adaptive spoken reply."
)

_ORAL_TONE_RE = re.compile(r'<oral\b[^>]*\btone=["\']?([a-zA-Z_-]+)["\']?', re.IGNORECASE)

_EAR_EMOTION_INSTRUCTS: dict[str, str] = {
    "excited": "Speak excitedly with bright upbeat energy, lively pitch lift, and joyful enthusiasm!",
    "whisper": "Speak in a very soft, quiet, hushed whisper with minimal vocal volume.",
    "urgent": "Speak crisply with urgent alarm, brisk rapid momentum, and sharp focused intensity.",
    "sad": "Speak slowly in a heavy, quiet, downcast, sorrowful voice.",
}

# 25 neutral calibration sentences repeated across all 4 emotions = 100 train utterances.
_TRAIN_NEUTRAL_TEXTS: tuple[str, ...] = (
    "Please place the signed logbook on the front desk.",
    "The afternoon shuttle stops at platform number two.",
    "Check the battery indicator beside the main switch.",
    "Two boxes of standard envelopes arrived before noon.",
    "The conference room schedule was updated this morning.",
    "Keep the calibration weights inside the padded case.",
    "Turn the brass valve a quarter turn to the right.",
    "The regional train departs at twenty past four.",
    "Write the serial number at the top of the sheet.",
    "Most hardware supplies are stored in aisle seven.",
    "The printer tray holds standard letter paper only.",
    "Wait near the glass doors until the badge clears.",
    "Review the inspection checklist before leaving today.",
    "The weather report predicts light coastal clouds.",
    "Set the thermostat dial to sixty-eight degrees.",
    "Extra cables are coiled inside the second drawer.",
    "The municipal library opens at nine on weekdays.",
    "Attach the shipping label to the upper corner.",
    "Pour two cups of cold water into the beaker.",
    "The maintenance crew painted the hallway benches.",
    "Confirm the meeting link in the shared calendar.",
    "Place the ceramic mug on the wooden coaster.",
    "The inventory count finishes before five o'clock.",
    "Read the reference table at the bottom of page six.",
    "Park the utility cart beside the loading ramp.",
)

# 6 strictly neutral held-out sentences repeated across 4 emotions (3 per test speaker each) = 24 test utterances.
_TEST_NEUTRAL_TEXTS: tuple[str, ...] = (
    "Check the gauge reading on panel four.",
    "Place the blue folder beside the monitor.",
    "Record the current pressure in the logbook.",
    "Open the supply cabinet on the left wall.",
    "Confirm the serial number on the label.",
    "The next courier arrives at three fifteen.",
)

# Speaker base acoustic profiles for deterministic CPU --mock waveform generation:
# (base_f0_hz, spectral_tilt_hz, timbre_seed_offset)
_MOCK_SPEAKER_PROFILES: dict[str, tuple[float, float, int]] = {
    "vivian": (212.0, 260.0, 11),
    "ryan": (124.0, -140.0, 23),
    "serena": (198.0, 190.0, 37),
    "aiden": (132.0, -95.0, 53),
    "dylan": (118.0, -170.0, 71),
}

# Emotion prosody offsets for CPU --mock waveform generation:
# (f0_scale, f0_iqr_hz, rms_amp, centroid_shift_hz, voiced_ratio, duration_s, mod_hz)
_MOCK_EMOTION_ACOUSTICS: dict[str, tuple[float, float, float, float, float, float, float]] = {
    "excited": (1.28, 42.0, 0.24, 580.0, 0.84, 1.55, 6.2),
    "whisper": (0.92, 6.0, 0.032, -480.0, 0.22, 2.25, 2.6),
    "urgent": (1.18, 22.0, 0.21, 430.0, 0.78, 1.30, 8.4),
    "sad": (0.80, 9.0, 0.068, -360.0, 0.60, 2.45, 2.1),
}


def _pin_gpu1_env() -> dict[str, str]:
    """Pin GPU-1 isolation and thread bounds before importing torch."""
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


def _format_brain_user_prompt(text: str, emotion: str | None = None) -> str:
    """Format user turn with optional explicit `<ear_tone>` annotation."""
    if emotion is None:
        return text
    return f"{_EAR_SLOT_PREFIX} {emotion}{_EAR_SLOT_SUFFIX}\n{text}"


def build_sprint7_ear_corpus() -> dict[str, list[dict[str, str]]]:
    """Build deterministic Sprint 7 Ear-to-Brain corpus (100 train + 24 unseen-speaker test)."""
    if set(TRAIN_SPEAKERS) & set(TEST_SPEAKERS):
        raise ValueError("TRAIN_SPEAKERS and TEST_SPEAKERS must be strictly disjoint")
    if set(_TRAIN_NEUTRAL_TEXTS) & set(_TEST_NEUTRAL_TEXTS):
        raise ValueError("Train and test neutral texts must be strictly disjoint")

    train_items: list[dict[str, str]] = []
    for emo_idx, emotion in enumerate(EAR_EMOTIONS):
        instruct = _EAR_EMOTION_INSTRUCTS[emotion]
        for sent_idx, text in enumerate(_TRAIN_NEUTRAL_TEXTS):
            speaker = TRAIN_SPEAKERS[(emo_idx + sent_idx) % len(TRAIN_SPEAKERS)]
            train_items.append(
                {
                    "item_id": f"train_{emotion}_{sent_idx:02d}_{speaker}",
                    "split": "train",
                    "speaker": speaker,
                    "emotion": emotion,
                    "text": text,
                    "instruct": instruct,
                    "brain_prompt": _format_brain_user_prompt(text, emotion=emotion),
                }
            )

    test_items: list[dict[str, str]] = []
    for emo_idx, emotion in enumerate(EAR_EMOTIONS):
        instruct = _EAR_EMOTION_INSTRUCTS[emotion]
        for sent_idx, text in enumerate(_TEST_NEUTRAL_TEXTS):
            speaker = TEST_SPEAKERS[(emo_idx + sent_idx) % len(TEST_SPEAKERS)]
            test_items.append(
                {
                    "item_id": f"test_{emotion}_{sent_idx:02d}_{speaker}",
                    "split": "test",
                    "speaker": speaker,
                    "emotion": emotion,
                    "text": text,
                    "instruct": instruct,
                    "brain_prompt": _format_brain_user_prompt(text, emotion=None),
                }
            )

    assert len(train_items) == 100, f"Expected 100 train items, got {len(train_items)}"
    assert len(test_items) == 24, f"Expected 24 test items, got {len(test_items)}"
    return {"train": train_items, "test": test_items}


def _load_mono_audio(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load a WAV file as contiguous mono float32 PCM and its sample rate."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    return np.ascontiguousarray(audio, dtype=np.float32).reshape(-1), int(sr)


def _resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D float32 audio cleanly without external ffmpeg dependencies."""
    if src_sr <= 0 or src_sr == dst_sr or audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    g = gcd(int(src_sr), int(dst_sr))
    resampled = resample_poly(audio, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _fast_numpy_prosody_and_spectrum(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute raw 5-D prosody + 12-D acoustic descriptor purely from PCM samples."""
    n_samples = int(audio.size)
    rms_val = float(np.sqrt(np.mean(audio**2) + 1e-12)) if n_samples > 0 else 0.0
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))

    frame_len = min(1024, max(256, n_samples))
    hop_len = max(128, int(0.01 * sr)) if sr > 0 else 160
    if n_samples < frame_len or sr <= 0:
        prosody = np.array([0.0, 0.0, rms_db, 0.0, 0.0], dtype=np.float32)
        desc = np.zeros(12, dtype=np.float32)
        return prosody, desc

    n_frames = 1 + (n_samples - frame_len) // hop_len
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len][:n_frames]
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak_rms = float(np.max(frame_rms))
    active_mask = frame_rms >= max(0.08 * peak_rms, 2e-4)

    hann = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / float(sr))
    min_lag = max(2, int(sr / 480.0))
    max_lag = min(frame_len - 2, int(sr / 55.0))

    f0_vals: list[float] = []
    centroids: list[float] = []
    band_energies = np.zeros(4, dtype=np.float64)
    zcr_vals: list[float] = []

    for idx in np.where(active_mask)[0]:
        fr = frames[idx]
        spec = np.abs(np.fft.rfft(fr * hann))
        spec_sum = float(np.sum(spec))
        if spec_sum > 1e-9:
            centroids.append(float(np.sum(freqs * spec) / spec_sum))
            b0 = float(np.sum(spec[(freqs >= 60.0) & (freqs < 400.0)]))
            b1 = float(np.sum(spec[(freqs >= 400.0) & (freqs < 1200.0)]))
            b2 = float(np.sum(spec[(freqs >= 1200.0) & (freqs < 3000.0)]))
            b3 = float(np.sum(spec[freqs >= 3000.0]))
            band_energies += np.array([b0, b1, b2, b3], dtype=np.float64) / spec_sum

        zcr_vals.append(float(np.mean(np.abs(np.diff(np.signbit(fr).astype(np.float32))))))

        fr_zm = fr - float(np.mean(fr))
        fft_f = np.fft.rfft(fr_zm, n=2 * frame_len)
        ac = np.fft.irfft(fft_f * np.conj(fft_f))[:frame_len]
        if ac[0] <= 1e-9 or max_lag <= min_lag + 2:
            continue
        seg = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(seg))
        peak_ac = float(seg[best_rel]) / float(ac[0])
        if peak_ac < 0.30:
            continue
        lag = float(min_lag + best_rel)
        if 0 < best_rel < len(seg) - 1:
            y0, y1, y2 = float(seg[best_rel - 1]), float(seg[best_rel]), float(seg[best_rel + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-9:
                lag += 0.5 * (y0 - y2) / denom
        if lag > 0:
            f0_vals.append(float(sr / lag))

    n_active = max(1, int(np.sum(active_mask)))
    band_ratios = (band_energies / float(n_active)).astype(np.float32)

    f0_arr = np.asarray(f0_vals, dtype=np.float64)
    f0_mean = float(np.mean(f0_arr)) if f0_arr.size else 0.0
    f0_iqr = float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25)) if f0_arr.size else 0.0
    centroid = float(np.mean(centroids)) if centroids else 0.0
    voiced_ratio = float(len(f0_vals) / max(1, int(n_frames)))
    mean_zcr = float(np.mean(zcr_vals)) if zcr_vals else 0.0

    # Envelope modulation rate proxy via zero-crossing / RMS variation
    rms_std = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-8))
    duration_s = float(n_samples / float(sr))

    prosody = np.array([f0_mean, f0_iqr, rms_db, centroid, voiced_ratio], dtype=np.float32)
    desc = np.array(
        [
            (f0_mean - 160.0) / 60.0,
            (f0_iqr - 20.0) / 25.0,
            (rms_db + 25.0) / 10.0,
            (centroid - 1800.0) / 800.0,
            (voiced_ratio - 0.5) / 0.25,
            (duration_s - 1.8) / 0.6,
            (rms_std - 0.35) / 0.25,
            (mean_zcr - 0.12) / 0.08,
            (float(band_ratios[0]) - 0.25) / 0.15,
            (float(band_ratios[1]) - 0.25) / 0.15,
            (float(band_ratios[2]) - 0.25) / 0.15,
            (float(band_ratios[3]) - 0.25) / 0.15,
        ],
        dtype=np.float32,
    )
    return prosody, desc


def _normalize_prosody_vector(raw_prosody: np.ndarray) -> np.ndarray:
    """Scale `[f0_mean, f0_iqr, rms_db, centroid, voiced_ratio]` to O(1) range."""
    centers = np.array([160.0, 20.0, -25.0, 1800.0, 0.5], dtype=np.float32)
    scales = np.array([60.0, 25.0, 10.0, 800.0, 0.25], dtype=np.float32)
    return ((raw_prosody.astype(np.float32) - centers) / scales).astype(np.float32)


def _extract_librosa_prosody(audio: np.ndarray, sr: int) -> np.ndarray:
    """Extract normalized `[f0_mean, f0_iqr, rms_db, centroid, voiced_ratio]` via librosa."""
    import librosa

    n_samples = int(audio.size)
    rms_val = float(np.sqrt(np.mean(audio**2) + 1e-12)) if n_samples > 0 else 0.0
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))

    min_yin_len = int(np.ceil(2.1 * sr / 50.0)) if sr > 0 else 1024
    frame_length = max(1024, min(2048, min_yin_len))
    hop_length = max(128, int(0.01 * sr)) if sr > 0 else 240

    if n_samples < frame_length or sr <= 0:
        return _normalize_prosody_vector(np.array([0.0, 0.0, rms_db, 0.0, 0.0], dtype=np.float32))

    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
    f0 = librosa.yin(audio, fmin=50.0, fmax=500.0, sr=sr, frame_length=frame_length, hop_length=hop_length)
    cent = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    n = min(len(rms), len(f0), len(cent))
    rms, f0, cent = rms[:n], f0[:n], cent[:n]

    peak_rms = float(np.max(rms)) if n > 0 else 0.0
    energy_thr = max(0.05 * peak_rms, 1e-4)
    active_mask = rms >= energy_thr
    voiced_mask = active_mask & (f0 >= 55.0) & (f0 <= 480.0)
    voiced_f0 = f0[voiced_mask]

    if voiced_f0.size > 0:
        f0_mean = float(np.mean(voiced_f0))
        f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
    else:
        f0_mean = 0.0
        f0_iqr = 0.0

    centroid = float(np.mean(cent[active_mask])) if np.any(active_mask) else float(np.mean(cent))
    voiced_ratio = float(np.sum(voiced_mask) / max(1, n))

    raw = np.array([f0_mean, f0_iqr, rms_db, centroid, voiced_ratio], dtype=np.float32)
    return _normalize_prosody_vector(raw)


class EarParalinguisticEncoder:
    """Continuous acoustic encoder combining Whisper ``tiny.en`` stats and librosa prosody."""

    def __init__(
        self,
        model_name: str = "tiny.en",
        device: str | None = None,
        mock: bool = False,
        seed: int = 42,
    ) -> None:
        """Initialize Whisper ``tiny.en`` encoder (or deterministic CPU mock projection)."""
        self.model_name = model_name
        self.mock = bool(mock)
        self.seed = int(seed)
        self._whisper_model: Any = None
        self._torch: Any = None
        self._mock_proj: np.ndarray | None = None

        if self.mock:
            self.device = "cpu"
            rng = np.random.default_rng(self.seed + 707)
            mat = rng.standard_normal((12, WHISPER_ENCODER_DIM * 2)).astype(np.float32)
            q, _ = np.linalg.qr(mat.T)
            self._mock_proj = q[:, :12].T.astype(np.float32)  # [12, 768] orthonormal rows
            return

        _pin_gpu1_env()
        import torch
        import whisper

        self._torch = torch
        self._whisper = whisper
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError("CUDA_VISIBLE_DEVICES must be '1' before loading Whisper on GPU.")
        self.device = device
        self._whisper_model = whisper.load_model(model_name, device=self.device)
        self._whisper_model.eval()

    def encode_wav(self, wav_path: str | Path) -> tuple[Any, float]:
        """Extract `[773]` continuous Ear embedding and extraction time (ms) from a WAV."""
        import torch

        t0 = time.perf_counter()
        audio, sr = _load_mono_audio(wav_path)

        if self.mock:
            raw_prosody, desc = _fast_numpy_prosody_and_spectrum(audio, sr)
            prosody_norm = _normalize_prosody_vector(raw_prosody)
            assert self._mock_proj is not None
            whisper_feats = (desc @ self._mock_proj).astype(np.float32)
            ear_np = np.concatenate([whisper_feats, prosody_norm], axis=0).astype(np.float32)
            extract_ms = (time.perf_counter() - t0) * 1000.0
            return torch.from_numpy(ear_np), float(extract_ms)

        if self._whisper_model is None:
            raise RuntimeError("EarParalinguisticEncoder has been closed.")

        audio_16k = _resample_audio(audio, sr, WHISPER_SAMPLE_RATE)
        mel = self._whisper.log_mel_spectrogram(audio_16k)
        n_mel_frames = int(mel.shape[1])
        mel_pad = self._whisper.pad_or_trim(mel, 3000).unsqueeze(0).to(self.device)
        enc_dtype = self._whisper_model.encoder.conv1.weight.dtype
        mel_pad = mel_pad.to(dtype=enc_dtype)

        with torch.inference_mode():
            enc_out = self._whisper_model.encoder(mel_pad)  # [1, 1500, 384]
        n_active = max(1, min(int(enc_out.shape[1]), (n_mel_frames + 1) // 2))
        active = enc_out[0, :n_active, :].float().cpu()
        mean_vec = active.mean(dim=0)
        std_vec = active.std(dim=0, unbiased=False)
        whisper_vec = torch.cat([mean_vec, std_vec], dim=0)  # [768]

        prosody_norm = torch.from_numpy(_extract_librosa_prosody(audio, sr))
        ear_vec = torch.cat([whisper_vec, prosody_norm], dim=0).to(dtype=torch.float32)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        extract_ms = (time.perf_counter() - t0) * 1000.0
        return ear_vec, float(extract_ms)

    def encode_batch(self, wav_paths: Sequence[str | Path]) -> tuple[Any, float]:
        """Extract stacked `[N, 773]` Ear embeddings and mean extraction time (ms)."""
        import torch

        vecs: list[torch.Tensor] = []
        times_ms: list[float] = []
        for path in wav_paths:
            vec, ms = self.encode_wav(path)
            vecs.append(vec)
            times_ms.append(ms)
        if not vecs:
            return torch.empty((0, EAR_EMBED_DIM), dtype=torch.float32), 0.0
        return torch.stack(vecs, dim=0), float(sum(times_ms) / len(times_ms))

    def transcribe_16k_wav(self, wav_path: str | Path, language: str = "en") -> str:
        """Transcribe a WAV file using the loaded Whisper model (or empty in mock mode)."""
        if self.mock or self._whisper_model is None:
            return ""
        audio, sr = _load_mono_audio(wav_path)
        audio_16k = _resample_audio(audio, sr, WHISPER_SAMPLE_RATE)
        res = self._whisper_model.transcribe(
            audio_16k,
            language=language,
            fp16=self.device.startswith("cuda"),
        )
        return str(res.get("text", "")).strip()

    def close(self) -> None:
        """Release Whisper weights and free GPU 1 memory."""
        if getattr(self, "_whisper_model", None) is not None:
            del self._whisper_model
            self._whisper_model = None
        gc.collect()
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def __enter__(self) -> EarParalinguisticEncoder:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _map_to_state_dict(m: WhitenedPlatonicMap) -> dict[str, Any]:
    """Serialize a `WhitenedPlatonicMap` into plain CPU tensors and primitives."""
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
    """Reconstruct a `WhitenedPlatonicMap` from serialized CPU tensors."""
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
class EarToBrainChart:
    """Bidirectional Ear-to-Brain chart with `<= 512`-byte `bf16` wire packet & prefix steering."""

    ear_to_brain_map: WhitenedPlatonicMap
    basis_b: Any
    enc_proj: Any
    packet_rank: int
    packet_bytes: int
    ear_mean: Any
    ear_std: Any
    emotion_centroids: dict[str, Any]
    brain_to_slot_map: WhitenedPlatonicMap
    brain_layer: int = DEFAULT_BRAIN_LAYER
    brain_model_id: str = DEFAULT_BRAIN_MODEL_ID
    ear_dim: int = EAR_EMBED_DIM
    brain_dim: int = QWEN3_BRAIN_HIDDEN_SIZE
    emotions: tuple[str, ...] = EAR_EMOTIONS

    def __post_init__(self) -> None:
        if self.packet_rank <= 0 or self.packet_rank > MAX_PACKET_RANK:
            raise ValueError(f"packet_rank must be in [1, {MAX_PACKET_RANK}], got {self.packet_rank}")
        if self.packet_bytes != self.packet_rank * 2 or self.packet_bytes > MAX_PACKET_BYTES:
            raise ValueError(
                f"bf16 packet_bytes must equal 2 * packet_rank <= {MAX_PACKET_BYTES}, "
                f"got {self.packet_bytes} (rank={self.packet_rank})"
            )

    @classmethod
    def fit(
        cls,
        ear_train: Any,
        brain_train: Any,
        emotions_train: Sequence[str],
        slot_target_embeds: Any,
        *,
        alpha: float = 0.5,
        gamma: float = 1e-2,
        max_rank: int = MAX_PACKET_RANK,
        brain_layer: int = DEFAULT_BRAIN_LAYER,
        brain_model_id: str = DEFAULT_BRAIN_MODEL_ID,
        emotions: Sequence[str] = EAR_EMOTIONS,
    ) -> EarToBrainChart:
        """Fit `Ear -> Brain` (`<= 512 B bf16`), Brain centroids, and `Brain -> slot` strictly on train."""
        import torch

        if max_rank <= 0 or max_rank > MAX_PACKET_RANK:
            raise ValueError(f"max_rank must be in [1, {MAX_PACKET_RANK}], got {max_rank}")
        n_train, ear_dim = ear_train.shape
        n_brain, brain_dim = brain_train.shape
        if n_train != n_brain or n_train != len(emotions_train):
            raise ValueError("ear_train, brain_train, and emotions_train sample counts must match")

        e32 = ear_train.detach().cpu().to(dtype=torch.float32)
        b32 = brain_train.detach().cpu().to(dtype=torch.float32)
        s32 = slot_target_embeds.detach().cpu().to(dtype=torch.float32)

        ear_mean = e32.mean(dim=0)
        ear_std = e32.std(dim=0, unbiased=False).clamp_min(1e-4)
        e_norm = (e32 - ear_mean) / ear_std

        eff_rank = min(int(max_rank), int(n_train), int(ear_dim), int(brain_dim))
        ear_to_brain_map = fit_whitened_procrustes(
            e_norm, b32, alpha=alpha, gamma=gamma, rank=eff_rank, dtype=torch.float64
        )

        b64 = b32.to(dtype=torch.float64)
        mu_b = b64.mean(dim=0)
        _, _, vh_b = torch.linalg.svd(b64 - mu_b, full_matrices=False)
        basis_b = vh_b[:eff_rank, :].T.contiguous()
        enc_proj = (ear_to_brain_map.operator.to(dtype=torch.float64) @ basis_b).contiguous()

        emo_tuple = tuple(emotions)
        emotion_centroids: dict[str, torch.Tensor] = {}
        emo_list = [str(e) for e in emotions_train]
        for emo in emo_tuple:
            idxs = [i for i, label in enumerate(emo_list) if label == emo]
            if not idxs:
                raise ValueError(f"No training examples found for emotion {emo!r}")
            centroid = (b64[idxs] - mu_b).mean(dim=0).to(dtype=torch.float32)
            emotion_centroids[emo] = centroid

        slot_rank = max(1, min(len(emo_tuple) - 1, int(n_train), int(brain_dim), int(s32.shape[1])))
        brain_to_slot_map = fit_whitened_procrustes(
            b32, s32, alpha=alpha, gamma=gamma, rank=slot_rank, dtype=torch.float64
        )

        return cls(
            ear_to_brain_map=ear_to_brain_map,
            basis_b=basis_b.to(dtype=torch.float32),
            enc_proj=enc_proj.to(dtype=torch.float32),
            packet_rank=eff_rank,
            packet_bytes=eff_rank * 2,
            ear_mean=ear_mean,
            ear_std=ear_std,
            emotion_centroids=emotion_centroids,
            brain_to_slot_map=brain_to_slot_map,
            brain_layer=int(brain_layer),
            brain_model_id=str(brain_model_id),
            ear_dim=int(ear_dim),
            brain_dim=int(brain_dim),
            emotions=emo_tuple,
        )

    def encode_packet_bf16(self, ear_vec: Any) -> Any:
        """Encode Ear state `[..., D_ear]` into a `bfloat16` wire packet (`<= 512 bytes`)."""
        import torch

        x = ear_vec.detach().cpu().to(dtype=torch.float64)
        e_mean = self.ear_mean.to(dtype=torch.float64)
        e_std = self.ear_std.to(dtype=torch.float64)
        x_norm = (x - e_mean) / e_std
        mu_a = self.ear_to_brain_map.mu_a.detach().cpu().to(dtype=torch.float64)
        proj = self.enc_proj.detach().cpu().to(dtype=torch.float64)
        packet = ((x_norm - mu_a) @ proj).to(dtype=torch.bfloat16)
        if int(packet.shape[-1]) * int(packet.element_size()) > MAX_PACKET_BYTES:
            raise AssertionError("Wire packet exceeded 512-byte limit")
        return packet

    def decode_packet(self, packet_bf16: Any) -> Any:
        """Reconstruct Brain latent state `[..., D_brain]` from `bfloat16` wire packet."""
        import torch

        coords64 = packet_bf16.detach().cpu().to(dtype=torch.float64)
        mu_b = self.ear_to_brain_map.mu_b.detach().cpu().to(dtype=torch.float64)
        basis = self.basis_b.detach().cpu().to(dtype=torch.float64)
        return (mu_b + coords64 @ basis.T).to(dtype=torch.float32)

    def decode_emotion_from_packet(self, packet_bf16: Any) -> tuple[str, dict[str, float]]:
        """Decode 4-way vocal emotion purely from the `<= 512`-byte `Ear-to-Brain` packet."""
        import torch
        import torch.nn.functional as F

        b_hat = self.decode_packet(packet_bf16).reshape(-1).to(dtype=torch.float64)
        mu_b = self.ear_to_brain_map.mu_b.detach().cpu().to(dtype=torch.float64)
        delta = b_hat - mu_b

        scores: dict[str, float] = {}
        for emo in self.emotions:
            cent = self.emotion_centroids[emo].detach().cpu().to(dtype=torch.float64)
            sim = float(F.cosine_similarity(delta.unsqueeze(0), cent.unsqueeze(0), dim=-1, eps=1e-12).item())
            scores[emo] = sim
        best_emo = max(self.emotions, key=lambda e: scores[e])
        return best_emo, scores

    def packet_to_slot_embed(self, packet_bf16: Any) -> Any:
        """Map decoded `512`-byte Brain latent continuously into Qwen `<ear_tone>` slot embed."""
        b_hat = self.decode_packet(packet_bf16)
        return self.brain_to_slot_map.transform(b_hat)

    def build_steered_inputs_embeds(
        self,
        model: Any,
        tokenizer: Any,
        asr_text: str,
        packet_bf16: Any | None = None,
        oracle_emotion: str | None = None,
    ) -> tuple[Any, Any]:
        """Build `(inputs_embeds, attention_mask)` leaving ASR text tokens untouched."""
        import torch

        embed_layer = model.get_input_embeddings()
        param = next(embed_layer.parameters())
        dev = param.device
        emb_dtype = param.dtype

        if oracle_emotion is not None:
            prompt_str = _render_chat_prompt(
                tokenizer, _format_brain_user_prompt(asr_text, emotion=oracle_emotion)
            )
            ids = _prepend_sink_nl(tokenizer, tokenizer.encode(prompt_str, add_special_tokens=False))
            id_tensor = torch.tensor([ids], dtype=torch.long, device=dev)
            embeds = embed_layer(id_tensor).to(dtype=emb_dtype)
            mask = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=dev)
            return embeds, mask

        if packet_bf16 is None:
            prompt_str = _render_chat_prompt(tokenizer, _format_brain_user_prompt(asr_text, emotion=None))
            ids = _prepend_sink_nl(tokenizer, tokenizer.encode(prompt_str, add_special_tokens=False))
            id_tensor = torch.tensor([ids], dtype=torch.long, device=dev)
            embeds = embed_layer(id_tensor).to(dtype=emb_dtype)
            mask = torch.ones((1, embeds.shape[1]), dtype=torch.long, device=dev)
            return embeds, mask

        # Slot-isolated <ear_tone> injection: prefix + [1-token ear slot] + untouched ASR suffix.
        templated = _render_chat_prompt(
            tokenizer, f"{_EAR_SLOT_PREFIX} {_EAR_SLOT_SENTINEL}{_EAR_SLOT_SUFFIX}\n{asr_text}"
        )
        split_marker = f" {_EAR_SLOT_SENTINEL}"
        if split_marker not in templated:
            raise RuntimeError("Failed to locate slot sentinel in rendered chat prompt")
        pre_str, post_str = templated.split(split_marker, maxsplit=1)

        pre_ids = _prepend_sink_nl(tokenizer, tokenizer.encode(pre_str, add_special_tokens=False))
        post_ids = list(tokenizer.encode(post_str, add_special_tokens=False))

        pre_embeds = embed_layer(torch.tensor([pre_ids], dtype=torch.long, device=dev)).to(dtype=emb_dtype)
        post_embeds = embed_layer(torch.tensor([post_ids], dtype=torch.long, device=dev)).to(dtype=emb_dtype)
        slot_embed = (
            self.packet_to_slot_embed(packet_bf16)
            .reshape(1, 1, -1)
            .to(device=dev, dtype=emb_dtype)
        )
        inputs_embeds = torch.cat([pre_embeds, slot_embed, post_embeds], dim=1)
        attn_mask = torch.ones((1, int(inputs_embeds.shape[1])), dtype=torch.long, device=dev)
        return inputs_embeds, attn_mask


def save_ear_to_brain_chart(chart: EarToBrainChart, path: str | Path) -> Path:
    """Persist an `EarToBrainChart` cleanly to disk for live Sprint 9 integration."""
    import torch

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ear_to_brain_map": _map_to_state_dict(chart.ear_to_brain_map),
        "basis_b": chart.basis_b.detach().cpu(),
        "enc_proj": chart.enc_proj.detach().cpu(),
        "packet_rank": int(chart.packet_rank),
        "packet_bytes": int(chart.packet_bytes),
        "ear_mean": chart.ear_mean.detach().cpu(),
        "ear_std": chart.ear_std.detach().cpu(),
        "emotion_centroids": {k: v.detach().cpu() for k, v in chart.emotion_centroids.items()},
        "brain_to_slot_map": _map_to_state_dict(chart.brain_to_slot_map),
        "brain_layer": int(chart.brain_layer),
        "brain_model_id": str(chart.brain_model_id),
        "ear_dim": int(chart.ear_dim),
        "brain_dim": int(chart.brain_dim),
        "emotions": tuple(chart.emotions),
    }
    torch.save(payload, out_path)
    return out_path


def load_ear_to_brain_chart(path: str | Path) -> EarToBrainChart:
    """Load an `EarToBrainChart` from a `.pt` checkpoint saved by `save_ear_to_brain_chart`."""
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    return EarToBrainChart(
        ear_to_brain_map=_map_from_state_dict(payload["ear_to_brain_map"]),
        basis_b=payload["basis_b"].detach().cpu(),
        enc_proj=payload["enc_proj"].detach().cpu(),
        packet_rank=int(payload["packet_rank"]),
        packet_bytes=int(payload["packet_bytes"]),
        ear_mean=payload["ear_mean"].detach().cpu(),
        ear_std=payload["ear_std"].detach().cpu(),
        emotion_centroids={k: v.detach().cpu() for k, v in payload["emotion_centroids"].items()},
        brain_to_slot_map=_map_from_state_dict(payload["brain_to_slot_map"]),
        brain_layer=int(payload["brain_layer"]),
        brain_model_id=str(payload["brain_model_id"]),
        ear_dim=int(payload["ear_dim"]),
        brain_dim=int(payload["brain_dim"]),
        emotions=tuple(payload["emotions"]),
    )


def _render_chat_prompt(tokenizer: Any, user_content: str) -> str:
    """Render system + user messages with `enable_thinking=False`."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": _ORAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return f"System: {_ORAL_SYSTEM_PROMPT}\nUser: {user_content}\nAssistant:\n"


def _prepend_sink_nl(tokenizer: Any, prompt_ids: Sequence[int]) -> list[int]:
    """Ensure a leading `'\\n'` attention-sink token consistent with Sprint 5 Brain tap."""
    ids = list(prompt_ids)
    nl_ids = list(tokenizer.encode("\n", add_special_tokens=False))
    if nl_ids and (not ids or ids[0] != nl_ids[0]):
        ids = [nl_ids[0], *ids]
    return ids


def _parse_oral_tone(generated_text: str) -> str | None:
    """Extract normalized tone attribute from generated `<oral tone="...">` XML tag."""
    m = _ORAL_TONE_RE.search(generated_text)
    if m:
        return m.group(1).strip().lower()
    return None


def _synthesize_mock_speaker_wav(
    text: str,
    speaker: str,
    emotion: str,
    seed: int,
    sr: int = TTS_SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a clean 24 kHz speaker+emotion-specific waveform for CPU `--mock` mode."""
    base_f0, spk_tilt, spk_offset = _MOCK_SPEAKER_PROFILES[speaker]
    f0_scale, f0_iqr, rms_amp, emo_tilt, voiced_ratio, duration_s, mod_hz = _MOCK_EMOTION_ACOUSTICS[emotion]

    rng = np.random.default_rng(seed + spk_offset * 101 + abs(hash((text, emotion))) % 10000)
    n_samples = int(round(duration_s * sr))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    f0_center = base_f0 * f0_scale
    f0_inst = f0_center + 0.65 * f0_iqr * np.sin(2.0 * np.pi * (0.9 + 0.25 * mod_hz) * t)
    phase = 2.0 * np.pi * np.cumsum(f0_inst) / float(sr)

    # Rich harmonic tone weighted by speaker + emotion spectral tilt.
    brightness = float(np.clip(1.0 + (spk_tilt + emo_tilt) / 900.0, 0.25, 2.2))
    voiced = (
        0.55 * np.sin(phase)
        + (0.28 * brightness) * np.sin(2.0 * phase)
        + (0.16 * brightness * brightness) * np.sin(3.0 * phase)
        + (0.08 * brightness * brightness) * np.sin(4.0 * phase)
    )

    # Breathiness / unvoiced noise dominates whisper segments according to voiced_ratio.
    noise = rng.normal(0.0, 1.0, size=n_samples)
    if emotion == "whisper":
        # Smooth noise mildly to mimic whispered aspiration.
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        noise = np.convolve(noise, kernel, mode="same")

    # Syllable-like gating producing exact voiced vs silent/unvoiced structure.
    n_slots = max(4, int(round(duration_s * mod_hz)))
    slot_len = max(1, n_samples // n_slots)
    voiced_gate = np.zeros(n_samples, dtype=np.float64)
    for k in range(n_slots):
        s0 = k * slot_len
        s1 = min(n_samples, s0 + int(round(slot_len * min(0.95, max(0.20, voiced_ratio)))))
        if s1 > s0:
            voiced_gate[s0:s1] = 1.0

    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * mod_hz * t)
    fade = min(int(0.02 * sr), n_samples // 8)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        env[:fade] *= ramp
        env[-fade:] *= ramp[::-1]

    voiced_mix = voiced * voiced_gate
    breath_mix = noise * (1.0 - 0.85 * voiced_ratio) * (0.45 if emotion == "whisper" else 0.08)
    raw = (voiced_mix + breath_mix) * env
    cur_rms = float(np.sqrt(np.mean(raw**2) + 1e-12))
    wav = (raw * (rms_amp / max(cur_rms, 1e-8))).astype(np.float32)
    return np.clip(wav, -0.95, 0.95)


def _prepare_corpus_wavs(
    corpus: dict[str, list[dict[str, str]]],
    out_root: Path,
    mock: bool,
    mem_fraction: float,
    seed: int,
) -> tuple[dict[str, list[Path]], float]:
    """Synthesize or load cached 100 train + 24 test WAVs (freeing TTS before Brain)."""
    import torch

    wavs_root = out_root / "wavs_ear_corpus"
    manifest_path = wavs_root / "wavs_manifest.json"
    train_paths = [wavs_root / "train" / f"{item['item_id']}.wav" for item in corpus["train"]]
    test_paths = [wavs_root / "test" / f"{item['item_id']}.wav" for item in corpus["test"]]
    all_paths = train_paths + test_paths

    cache_valid = False
    if manifest_path.is_file() and all(p.is_file() and p.stat().st_size > 1024 for p in all_paths):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if bool(manifest.get("mock", None)) == bool(mock) and int(manifest.get("count", 0)) == len(all_paths):
                cache_valid = True
        except (OSError, ValueError):
            cache_valid = False

    if cache_valid:
        logger.info("Loaded %d cached Sprint 7 corpus WAVs from %s", len(all_paths), wavs_root)
        return {"train": train_paths, "test": test_paths}, 0.0

    (wavs_root / "train").mkdir(parents=True, exist_ok=True)
    (wavs_root / "test").mkdir(parents=True, exist_ok=True)

    peak_vram_mib = 0.0
    all_items = list(corpus["train"]) + list(corpus["test"])

    if mock:
        for item, path in zip(all_items, all_paths):
            wav = _synthesize_mock_speaker_wav(
                text=item["text"],
                speaker=item["speaker"],
                emotion=item["emotion"],
                seed=seed,
                sr=TTS_SAMPLE_RATE,
            )
            sf.write(str(path), wav, TTS_SAMPLE_RATE)
    else:
        from arcuate.backends.beta_expressive import _resample_to_24k
        from arcuate.platonic.brain_to_tts_bridge import _load_real_qwen3_tts

        tts = _load_real_qwen3_tts(mem_fraction=mem_fraction, device="cuda:0")
        torch.cuda.reset_peak_memory_stats(0)
        try:
            for idx, (item, path) in enumerate(zip(all_items, all_paths)):
                torch.manual_seed(seed + idx)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + idx)
                wavs, sr = tts.generate_custom_voice(
                    text=item["text"],
                    speaker=item["speaker"],
                    language="English",
                    instruct=item["instruct"],
                    max_new_tokens=160,
                )
                pcm = _resample_to_24k(wavs[0], int(sr)) if wavs else np.zeros(0, dtype=np.float32)
                sf.write(str(path), pcm, TTS_SAMPLE_RATE)
            torch.cuda.synchronize()
            peak_vram_mib = float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
        finally:
            del tts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    manifest_path.write_text(
        json.dumps({"mock": bool(mock), "count": len(all_paths), "seed": int(seed)}, indent=2),
        encoding="utf-8",
    )
    return {"train": train_paths, "test": test_paths}, peak_vram_mib


class _MockQwenTokenizer:
    """Lightweight deterministic tokenizer mirroring Qwen3 `<ear_tone>` BPE boundaries."""

    chat_template = "mock"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self) -> None:
        self._base_tokens: dict[str, int] = {
            "<unk>": 0,
            "<eos>": 1,
            "\n": 2,
            "System:": 3,
            "User:": 4,
            "Assistant:": 5,
            _EAR_SLOT_PREFIX: 6,
            _EAR_SLOT_SUFFIX: 7,
            _EAR_SLOT_SENTINEL: 8,
            " __EAR_SLOT__": 9,
            " excited": 10,
            " whisper": 11,
            " urgent": 12,
            " sad": 13,
            " neutral": 14,
            '<oral tone="excited">': 20,
            '<oral tone="whisper">': 21,
            '<oral tone="urgent">': 22,
            '<oral tone="sad">': 23,
            '<oral tone="neutral">': 24,
            "Acknowledged,": 30,
            "adjusting": 31,
            "response.": 32,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._base_tokens.items()}
        self._next_id = 100

    def _tok_id(self, tok: str) -> int:
        if tok not in self._base_tokens:
            tid = self._next_id
            self._next_id += 1
            self._base_tokens[tok] = tid
            self._id_to_tok[tid] = tok
        return self._base_tokens[tok]

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        del tokenize, enable_thinking
        parts = [f"{m['role']}: {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("Assistant:")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not text:
            return []
        special_pieces = [
            _EAR_SLOT_PREFIX,
            _EAR_SLOT_SUFFIX,
            " excited",
            " whisper",
            " urgent",
            " sad",
            " __EAR_SLOT__",
            "\n",
        ]
        # Tokenize sequentially preserving exact boundary around special substrings.
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched: str | None = None
            for sp in special_pieces:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._tok_id(matched))
                pos += len(matched)
                continue
            nxt = pos
            while nxt < n and not any(text.startswith(sp, nxt) for sp in special_pieces):
                nxt += 1
            chunk = text[pos:nxt].strip()
            for word in chunk.split():
                ids.append(self._tok_id(word))
            pos = nxt
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for tid in token_ids:
            itid = int(tid)
            if skip_special_tokens and itid in (0, 1):
                continue
            out.append(self._id_to_tok.get(itid, ""))
        return " ".join(part for part in out if part).strip()


class _MockQwenBrainModel:
    """CPU mock Qwen3-1.7B exposing `.model.layers`, `get_input_embeddings`, and `generate`."""

    def __init__(self, tokenizer: _MockQwenTokenizer, seed: int = 42) -> None:
        import torch
        import torch.nn as nn

        self.tokenizer = tokenizer
        self.hidden_size = QWEN3_BRAIN_HIDDEN_SIZE
        self.num_layers = QWEN3_BRAIN_NUM_LAYERS
        self.dtype = torch.float32
        self.device = torch.device("cpu")

        rng = np.random.default_rng(seed + 909)
        q_mat, _ = np.linalg.qr(rng.standard_normal((self.hidden_size, 32)))
        q_mat = q_mat.astype(np.float32)

        embed_table = torch.from_numpy(
            (rng.standard_normal((512, self.hidden_size)) * 0.02).astype(np.float32)
        )
        # Assign distinct orthogonal unit-norm emotion embeddings to tokens 10..13.
        self._tone_token_ids = {emo: tokenizer.encode(f" {emo}", add_special_tokens=False)[0] for emo in EAR_EMOTIONS}
        for idx, emo in enumerate(EAR_EMOTIONS):
            tid = self._tone_token_ids[emo]
            embed_table[tid] = torch.from_numpy(q_mat[:, idx] * 0.85)

        self._embed = nn.Embedding.from_pretrained(embed_table, freeze=True)

        # Build mid-layer Brain emotion prototypes orthogonal to input embeds via a fixed rotation.
        b_mat, _ = np.linalg.qr(rng.standard_normal((self.hidden_size, 16)))
        self._brain_protos = {
            emo: torch.from_numpy((b_mat[:, idx] * 3.5).astype(np.float32))
            for idx, emo in enumerate(EAR_EMOTIONS)
        }
        self._prefix_tok_id = tokenizer.encode(_EAR_SLOT_PREFIX, add_special_tokens=False)[0]
        self._prefix_embed = self._embed(torch.tensor([self._prefix_tok_id]))[0].detach()

        class _MockLayer(nn.Module):
            def __init__(self, layer_idx: int, parent: _MockQwenBrainModel) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.parent = parent

            def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor]:
                if self.layer_idx != DEFAULT_BRAIN_LAYER:
                    return (hidden_states,)
                # Detect emotion solely from prompt embeddings at <ear_tone> slot if present.
                out = hidden_states.clone()
                last_vec = self.parent._infer_brain_state_from_embeds(hidden_states[0])
                out[0, -1, :] = last_vec
                return (out,)

        layers = nn.ModuleList([_MockLayer(i, self) for i in range(self.num_layers)])
        self.model = type("_Inner", (), {"layers": layers})()

    def get_input_embeddings(self) -> Any:
        return self._embed

    def _detect_slot_emotion_from_embeds(self, seq_embeds: Any) -> str | None:
        import torch.nn.functional as F

        # Locate `<ear_tone>User vocal tone:` purely via embedding cosine match.
        sims_prefix = F.cosine_similarity(
            seq_embeds, self._prefix_embed.unsqueeze(0).to(seq_embeds.device), dim=-1
        )
        best_pos = int(sims_prefix.argmax().item())
        if float(sims_prefix[best_pos].item()) < 0.85 or best_pos + 1 >= int(seq_embeds.shape[0]):
            return None

        slot_vec = seq_embeds[best_pos + 1]
        best_emo: str | None = None
        best_sim = -1.0
        for emo, tid in self._tone_token_ids.items():
            ref = self._embed.weight[tid].to(slot_vec.device)
            sim = float(F.cosine_similarity(slot_vec.unsqueeze(0), ref.unsqueeze(0), dim=-1).item())
            if sim > best_sim:
                best_sim = sim
                best_emo = emo
        return best_emo if best_sim > 0.25 else None

    def _infer_brain_state_from_embeds(self, seq_embeds: Any) -> Any:
        import torch

        emo = self._detect_slot_emotion_from_embeds(seq_embeds)
        if emo is None:
            return torch.zeros(self.hidden_size, dtype=seq_embeds.dtype, device=seq_embeds.device)
        # Include tiny residual from context embeddings so train prompts retain realistic lexical variance.
        ctx_jitter = 0.04 * seq_embeds.mean(dim=0)
        return self._brain_protos[emo].to(device=seq_embeds.device, dtype=seq_embeds.dtype) + ctx_jitter

    def __call__(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False) -> Any:
        del attention_mask, use_cache
        hs = self._embed(input_ids)
        for layer in self.model.layers:
            hs = layer(hs)[0]
        return type("_Out", (), {"hidden_states": hs})()

    def generate(
        self,
        inputs_embeds: Any,
        attention_mask: Any = None,
        max_new_tokens: int = 28,
        do_sample: bool = False,
        pad_token_id: int = 0,
    ) -> Any:
        del attention_mask, do_sample, pad_token_id
        import torch

        emo = self._detect_slot_emotion_from_embeds(inputs_embeds[0])
        tag_tok = f'<oral tone="{emo or "neutral"}">'
        gen_ids = self.tokenizer.encode(f"{tag_tok} Acknowledged, adjusting response.")
        gen_ids = gen_ids[:max_new_tokens]
        return torch.tensor([gen_ids], dtype=torch.long, device=inputs_embeds.device)


def _load_brain_model_and_tokenizer(
    brain_model_id: str,
    mock: bool,
    mem_fraction: float,
    seed: int,
) -> tuple[Any, Any]:
    """Load `Qwen/Qwen3-1.7B` on GPU 1 (`use_kernels=False`) or CPU mock counterpart."""
    if mock:
        tok = _MockQwenTokenizer()
        model = _MockQwenBrainModel(tok, seed=seed)
        return model, tok

    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(mem_fraction)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(brain_model_id)
    model = AutoModelForCausalLM.from_pretrained(
        brain_model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        use_kernels=False,
    )
    model.eval()
    return model, tokenizer


def _extract_train_brain_states(
    model: Any,
    tokenizer: Any,
    train_items: Sequence[dict[str, str]],
    brain_layer: int,
) -> tuple[Any, Any]:
    """Extract `[N_train, D_brain]` mid-layer hidden states and `[N_train, D_brain]` slot embeds."""
    import torch

    layers = model.model.layers
    if not (0 <= brain_layer < len(layers)):
        raise ValueError(f"brain_layer={brain_layer} out of range [0, {len(layers)})")

    embed_layer = model.get_input_embeddings()
    model_device = next(embed_layer.parameters()).device
    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", QWEN3_BRAIN_HIDDEN_SIZE))

    brain_states = torch.empty((len(train_items), hidden_size), dtype=torch.float32)
    captured: list[torch.Tensor | None] = [None]

    def _hook(_mod: Any, _args: Any, output: Any) -> None:
        hs = output[0] if isinstance(output, tuple) else output
        captured[0] = hs[0, -1, :].detach().float().cpu()

    handle = layers[brain_layer].register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            for idx, item in enumerate(train_items):
                rendered = _render_chat_prompt(tokenizer, item["brain_prompt"])
                ids = _prepend_sink_nl(tokenizer, tokenizer.encode(rendered, add_special_tokens=False))
                input_ids = torch.tensor([ids], dtype=torch.long, device=model_device)
                attn_mask = torch.ones_like(input_ids)
                captured[0] = None
                model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                if captured[0] is None:
                    raise RuntimeError(f"Hook at brain layer {brain_layer} produced None")
                brain_states[idx] = captured[0]
    finally:
        handle.remove()

    # Extract target slot embeddings for `" excited"`, `" whisper"`, `" urgent"`, `" sad"`.
    tone_embed_by_emo: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for emo in EAR_EMOTIONS:
            tok_ids = tokenizer.encode(f" {emo}", add_special_tokens=False)
            if not tok_ids:
                raise ValueError(f"Empty tokenization for emotion {emo!r}")
            tid_tensor = torch.tensor(tok_ids, dtype=torch.long, device=model_device)
            emb = embed_layer(tid_tensor).detach().float().cpu().mean(dim=0)
            tone_embed_by_emo[emo] = emb

    slot_targets = torch.stack([tone_embed_by_emo[item["emotion"]] for item in train_items], dim=0)
    return brain_states, slot_targets


def _build_other_emotion_donors(emotions: Sequence[str], seed: int = 42) -> list[int]:
    """Choose deterministic permuted donor indices whose emotion differs from each item."""
    rng = np.random.default_rng(seed + 131)
    n = len(emotions)
    donors: list[int] = []
    for i, emo in enumerate(emotions):
        candidates = [j for j, other in enumerate(emotions) if other != emo]
        if not candidates:
            donors.append((i + 1) % max(1, n))
        else:
            donors.append(int(candidates[int(rng.integers(0, len(candidates)))]))
    return donors


def _generate_oral_response(
    model: Any,
    tokenizer: Any,
    inputs_embeds: Any,
    attention_mask: Any,
    max_new_tokens: int = 28,
) -> str:
    """Generate adaptive response from `inputs_embeds` and decode newly generated tokens."""
    import torch

    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else (getattr(tokenizer, "eos_token_id", None) or 0)
    )
    prompt_len = int(inputs_embeds.shape[1])
    with torch.inference_mode():
        gen_ids = model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
    seq = gen_ids[0].tolist()
    if len(seq) > max_new_tokens and len(seq) > prompt_len:
        seq = seq[prompt_len:]
    return str(tokenizer.decode(seq, skip_special_tokens=True)).strip()


def run_sprint7_ear_to_brain_eval(
    out_dir: str | Path,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
    brain_model_id: str = DEFAULT_BRAIN_MODEL_ID,
    brain_layer: int = DEFAULT_BRAIN_LAYER,
) -> dict[str, Any]:
    """Run Sprint 7 Ear-to-Brain calibration, unseen-speaker decoding, and causal steering eval."""
    if not mock:
        _pin_gpu1_env()
    import torch

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    corpus = build_sprint7_ear_corpus()
    train_items = corpus["train"]
    test_items = corpus["test"]

    # 1. Synthesize or load cached WAVs (Qwen3-TTS freed before Whisper/Qwen3-1.7B).
    wav_paths, peak_vram_mib = _prepare_corpus_wavs(
        corpus=corpus,
        out_root=out_root,
        mock=mock,
        mem_fraction=mem_fraction,
        seed=seed,
    )

    # 2. Extract Ear embeddings + transcribe unseen-speaker test WAVs via Whisper tiny.en.
    with EarParalinguisticEncoder(mock=mock, device="cpu" if mock else "cuda:0", seed=seed) as ear_enc:
        ear_train, train_extract_ms = ear_enc.encode_batch(wav_paths["train"])
        ear_test, test_extract_ms = ear_enc.encode_batch(wav_paths["test"])
        mean_ear_extract_ms = float((train_extract_ms * len(train_items) + test_extract_ms * len(test_items)) / 124.0)

        test_asr_texts: list[str] = []
        for item, wpath in zip(test_items, wav_paths["test"]):
            asr = item["text"] if mock else (ear_enc.transcribe_16k_wav(wpath, language="en") or item["text"])
            test_asr_texts.append(asr)

    # 3. Load Qwen/Qwen3-1.7B (or mock) and fit EarToBrainChart strictly on TRAIN_SPEAKERS.
    brain_model, tokenizer = _load_brain_model_and_tokenizer(
        brain_model_id=brain_model_id,
        mock=mock,
        mem_fraction=mem_fraction,
        seed=seed,
    )
    if not mock and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    try:
        brain_train, slot_targets = _extract_train_brain_states(
            model=brain_model,
            tokenizer=tokenizer,
            train_items=train_items,
            brain_layer=brain_layer,
        )
        train_emotions = [item["emotion"] for item in train_items]
        chart = EarToBrainChart.fit(
            ear_train=ear_train,
            brain_train=brain_train,
            emotions_train=train_emotions,
            slot_target_embeds=slot_targets,
            brain_layer=brain_layer,
            brain_model_id=brain_model_id,
            emotions=EAR_EMOTIONS,
        )
        chart_path = save_ear_to_brain_chart(chart, out_root / "ear_to_brain_chart.pt")

        # 4a. Unseen-speaker 4-way emotion decoding purely from <=512-byte bf16 Ear-to-Brain packet.
        test_packets: list[torch.Tensor] = []
        proj_times_ms: list[float] = []
        decode_hits = 0
        per_spk_hits: dict[str, list[int]] = {s: [] for s in TEST_SPEAKERS}
        per_emo_hits: dict[str, list[int]] = {e: [] for e in EAR_EMOTIONS}
        decoded_emotions: list[str] = []

        for idx, item in enumerate(test_items):
            t0 = time.perf_counter()
            pkt = chart.encode_packet_bf16(ear_test[idx])
            pred_emo, _ = chart.decode_emotion_from_packet(pkt)
            proj_ms = (time.perf_counter() - t0) * 1000.0
            proj_times_ms.append(proj_ms)
            test_packets.append(pkt)
            decoded_emotions.append(pred_emo)

            hit = int(pred_emo == item["emotion"])
            decode_hits += hit
            per_spk_hits[item["speaker"]].append(hit)
            per_emo_hits[item["emotion"]].append(hit)

        unseen_top1_acc = float(decode_hits / len(test_items))
        mean_proj_ms = float(sum(proj_times_ms) / max(1, len(proj_times_ms)))
        mean_extract_proj_ms = float(mean_ear_extract_ms + mean_proj_ms)

        # 4b. Evaluate Qwen3-1.7B causal steering across all 4 arms on the 24 unseen TEST_SPEAKERS WAVs.
        test_emotions = [item["emotion"] for item in test_items]
        donor_indices = _build_other_emotion_donors(test_emotions, seed=seed)

        arms_summary: dict[str, dict[str, Any]] = {}
        oral_alignment_rates: dict[str, float] = {}

        for arm in ARMS:
            case_rows: list[dict[str, Any]] = []
            aligned_count = 0
            tag_present_count = 0

            for idx, item in enumerate(test_items):
                asr_text = test_asr_texts[idx]
                true_emo = item["emotion"]

                if arm == "asr_text_only":
                    inputs_embeds, attn_mask = chart.build_steered_inputs_embeds(
                        brain_model, tokenizer, asr_text=asr_text, packet_bf16=None, oracle_emotion=None
                    )
                elif arm == "shuffled_ear_key":
                    shuf_pkt = test_packets[donor_indices[idx]]
                    inputs_embeds, attn_mask = chart.build_steered_inputs_embeds(
                        brain_model, tokenizer, asr_text=asr_text, packet_bf16=shuf_pkt, oracle_emotion=None
                    )
                elif arm == "ear_512b_platonic_key":
                    inputs_embeds, attn_mask = chart.build_steered_inputs_embeds(
                        brain_model, tokenizer, asr_text=asr_text, packet_bf16=test_packets[idx], oracle_emotion=None
                    )
                elif arm == "oracle_emotion_tag":
                    inputs_embeds, attn_mask = chart.build_steered_inputs_embeds(
                        brain_model, tokenizer, asr_text=asr_text, packet_bf16=None, oracle_emotion=true_emo
                    )
                else:
                    raise ValueError(f"Unknown arm: {arm}")

                gen_text = _generate_oral_response(
                    brain_model, tokenizer, inputs_embeds=inputs_embeds, attention_mask=attn_mask, max_new_tokens=28
                )
                pred_oral = _parse_oral_tone(gen_text)
                if pred_oral is not None:
                    tag_present_count += 1
                is_aligned = bool(pred_oral == true_emo)
                if is_aligned:
                    aligned_count += 1

                case_rows.append(
                    {
                        "item_id": item["item_id"],
                        "speaker": item["speaker"],
                        "true_emotion": true_emo,
                        "decoded_packet_emotion": decoded_emotions[idx],
                        "asr_text": asr_text,
                        "generated_text": gen_text,
                        "predicted_oral_tone": pred_oral,
                        "aligned": is_aligned,
                    }
                )

            rate = float(aligned_count / len(test_items))
            oral_alignment_rates[arm] = rate
            arms_summary[arm] = {
                "n_cases": len(test_items),
                "qwen_oral_tone_alignment_rate": rate,
                "oral_tag_present_rate": float(tag_present_count / len(test_items)),
                "cases": case_rows,
            }

        if not mock and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mib = max(
                peak_vram_mib, float(torch.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0)
            )
    finally:
        del brain_model
        del tokenizer
        gc.collect()
        if not mock and torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics: dict[str, Any] = {
        "mock": bool(mock),
        "seed": int(seed),
        "brain_model_id": str(brain_model_id),
        "brain_layer": int(brain_layer),
        "train_speakers": list(TRAIN_SPEAKERS),
        "test_speakers": list(TEST_SPEAKERS),
        "emotions": list(EAR_EMOTIONS),
        "n_train": len(train_items),
        "n_test": len(test_items),
        "ear_dim": int(chart.ear_dim),
        "brain_dim": int(chart.brain_dim),
        "packet_rank": int(chart.packet_rank),
        "packet_bytes": int(chart.packet_bytes),
        "chart_path": str(chart_path),
        "mean_ear_extract_ms": float(mean_ear_extract_ms),
        "mean_proj_ms": float(mean_proj_ms),
        "mean_ear_extract_proj_ms": float(mean_extract_proj_ms),
        "unseen_speaker_emotion_top1_acc": unseen_top1_acc,
        "unseen_speaker_emotion_per_speaker_acc": {
            spk: float(sum(vals) / max(1, len(vals))) for spk, vals in per_spk_hits.items()
        },
        "unseen_speaker_emotion_per_emotion_acc": {
            emo: float(sum(vals) / max(1, len(vals))) for emo, vals in per_emo_hits.items()
        },
        "qwen_oral_tone_alignment_rate": oral_alignment_rates,
        "arms": arms_summary,
        "peak_vram_mib": float(peak_vram_mib),
    }

    metrics_path = out_root / "sprint7_ear_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `python -m arcuate.platonic.ear_to_brain_bridge`."""
    parser = argparse.ArgumentParser(description="Sprint 7 Bidirectional Ear-to-Brain Bridge")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for WAV cache, ear_to_brain_chart.pt, and sprint7_ear_metrics.json.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fast deterministic CPU mock verification without loading 1.7B GPU models.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=0.88,
        help="Per-process GPU-1 VRAM fraction cap.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `python -m arcuate.platonic.ear_to_brain_bridge`."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    run_sprint7_ear_to_brain_eval(
        out_dir=args.out_dir,
        mock=args.mock,
        seed=args.seed,
        mem_fraction=args.mem_fraction,
    )
    return 0


__all__ = [
    "ARMS",
    "DEFAULT_BRAIN_LAYER",
    "DEFAULT_BRAIN_MODEL_ID",
    "DEFAULT_OUT_DIR",
    "EAR_EMBED_DIM",
    "EAR_EMOTIONS",
    "EarParalinguisticEncoder",
    "EarToBrainChart",
    "MAX_PACKET_BYTES",
    "MAX_PACKET_RANK",
    "TEST_SPEAKERS",
    "TRAIN_SPEAKERS",
    "build_sprint7_ear_corpus",
    "load_ear_to_brain_chart",
    "main",
    "run_sprint7_ear_to_brain_eval",
    "save_ear_to_brain_chart",
]


if __name__ == "__main__":
    raise SystemExit(main())
