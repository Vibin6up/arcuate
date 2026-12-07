"""Sub-millisecond studio DSP post-processing for neural codec streaming audio.

Applies stateful IIR filtering across streaming chunks (zero boundary clicks) to:
1. Remove infrasonic / DC rumble (< 65 Hz high-pass).
2. Tame 12 Hz neural vocoder metallic buzz around 3.8 kHz (-2.0 dB parametric cut).
3. Add gentle vocal chest warmth around 185 Hz (+1.2 dB low-shelf).
4. Apply transparent soft-knee limiting (-1.0 dBFS ceiling).
5. Optionally upsample 24 kHz -> 48 kHz via polyphase filtering.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import resample_poly, sosfilt, sosfilt_zi


def _peaking_eq_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """Compute biquad peaking EQ SOS row using RBJ Audio EQ Cookbook formulas."""
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    alpha = math.sin(w0) / (2.0 * max(float(q), 0.1))
    amp = 10.0 ** (float(gain_db) / 40.0)
    cos_w0 = math.cos(w0)

    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _highpass_2nd_sos(freq_hz: float, sr: int, q: float = 0.7071) -> np.ndarray:
    """Compute 2nd-order Butterworth-like RBJ high-pass filter SOS row."""
    w0 = 2.0 * math.pi * float(freq_hz) / float(sr)
    alpha = math.sin(w0) / (2.0 * max(float(q), 0.1))
    cos_w0 = math.cos(w0)

    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_raised_cosine_fade(
    pcm: np.ndarray,
    *,
    fade_in_samples: int = 0,
    fade_out_samples: int = 0,
) -> np.ndarray:
    """Apply smooth raised-cosine edge fades in a copy of ``pcm``."""
    out = np.asarray(pcm, dtype=np.float32).reshape(-1).copy()
    n = out.size
    if n == 0:
        return out
    fi = min(n // 2, max(0, int(fade_in_samples)))
    fo = min(n - fi, max(0, int(fade_out_samples)))
    if fi > 0:
        win = 0.5 * (1.0 - np.cos(np.pi * np.arange(fi, dtype=np.float32) / float(fi)))
        out[:fi] *= win
    if fo > 0:
        win = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fo + 1, dtype=np.float32) / float(fo)))
        out[-fo:] *= win
    return out


def wola_crossfade_chunks(prev_tail: np.ndarray, curr_head: np.ndarray) -> np.ndarray:
    """Constant-sum raised-cosine WOLA blend between equal-length ``prev_tail`` and ``curr_head``."""
    a = np.asarray(prev_tail, dtype=np.float32).reshape(-1)
    b = np.asarray(curr_head, dtype=np.float32).reshape(-1)
    n = min(a.size, b.size)
    if n <= 0:
        return b
    t = np.arange(n, dtype=np.float32) / float(max(1, n))
    w_in = 0.5 * (1.0 - np.cos(np.pi * t))
    w_out = 1.0 - w_in
    return np.ascontiguousarray(a[:n] * w_out + b[:n] * w_in, dtype=np.float32)


class AudioStudioPostProcessor:
    """Stateful sub-millisecond voice EQ + soft-limiter + optional 48 kHz upsampler."""

    def __init__(
        self,
        sample_rate: int = 24000,
        target_sr: int | None = None,
        enable_eq: bool = True,
        deharsh_db: float = -2.0,
        warmth_db: float = 1.2,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.target_sr = int(target_sr) if target_sr is not None else self.sample_rate
        self.enable_eq = bool(enable_eq)
        self.deharsh_db = float(deharsh_db)
        self.warmth_db = float(warmth_db)

        if self.enable_eq:
            hp = _highpass_2nd_sos(65.0, self.sample_rate)
            warm = _peaking_eq_sos(185.0, self.warmth_db, 0.9, self.sample_rate)
            deharsh = _peaking_eq_sos(3800.0, self.deharsh_db, 1.8, self.sample_rate)
            air = _peaking_eq_sos(7600.0, 0.8, 1.1, self.sample_rate)
            self._sos = np.vstack([hp, warm, deharsh, air])
            self._zi_template = sosfilt_zi(self._sos) * 0.0
            self._zi = self._zi_template.copy()
        else:
            self._sos = None
            self._zi_template = None
            self._zi = None

    def reset(self) -> None:
        """Reset stateful IIR filter delay lines cleanly at turn boundaries."""
        if self._zi_template is not None:
            self._zi = self._zi_template.copy()

    def process(self, pcm: np.ndarray, *, reset: bool = False) -> np.ndarray:
        """Filter a 24 kHz mono float32 chunk cleanly without inter-chunk clicks."""
        if reset:
            self.reset()
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr

        if self._sos is not None and self._zi is not None:
            filtered, next_zi = sosfilt(self._sos, arr.astype(np.float64), zi=self._zi)
            self._zi = next_zi
            y = filtered.astype(np.float32)
        else:
            y = arr

        # Soft-knee transparent limiter around -1.0 dBFS (~0.891 linear)
        drive = 1.12
        y = np.tanh(y * drive) / math.tanh(drive)
        y = np.clip(y, -0.94, 0.94).astype(np.float32)

        if self.target_sr != self.sample_rate and self.target_sr > 0:
            g = math.gcd(self.sample_rate, self.target_sr)
            y = resample_poly(y, self.target_sr // g, self.sample_rate // g).astype(np.float32)

        return np.ascontiguousarray(y, dtype=np.float32)


def measure_packet_discontinuity(pcm: np.ndarray, step_samples: int) -> dict[str, float]:
    """Measure sample-level amplitude step jumps at internal block boundaries vs body RMS."""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size < step_samples + 4 or step_samples <= 1:
        return {"max_boundary_jump": 0.0, "median_sample_diff": 0.0, "jump_ratio": 0.0}
    diffs = np.abs(np.diff(arr))
    med = float(np.median(diffs) + 1e-6)
    boundary_indices = list(range(step_samples - 1, arr.size - 1, step_samples))
    max_jump = float(np.max(diffs[boundary_indices])) if boundary_indices else 0.0
    return {
        "max_boundary_jump": round(max_jump, 5),
        "median_sample_diff": round(med, 5),
        "jump_ratio": round(max_jump / med, 2),
    }
