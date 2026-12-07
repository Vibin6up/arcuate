"""Lightweight Kokoro-v1.0 ONNX studio TTS engine (zero GPU VRAM, ~0.11 RTF)."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from arcuate.backends.audio_dsp import AudioStudioPostProcessor, apply_raised_cosine_fade

logger = logging.getLogger(__name__)

DEFAULT_KOKORO_MODEL_PATH = Path.home() / ".arcuate" / "models" / "kokoro" / "kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES_PATH = Path.home() / ".arcuate" / "models" / "kokoro" / "voices-v1.0.bin"
TARGET_SAMPLE_RATE = 24000
FRAME_SAMPLES = 1920

_TONE_SPEED_MAP: dict[str, float] = {
    "warm": 0.98,
    "neutral": 1.00,
    "calm": 0.94,
    "thoughtful": 0.95,
    "curious_thinking": 0.97,
    "excited": 1.07,
    "urgent": 1.08,
    "serious": 0.96,
    "empathetic": 0.93,
    "sad": 0.90,
}

_RATE_MULT_MAP: dict[str, float] = {
    "slow": 0.90,
    "normal": 1.00,
    "fast": 1.12,
}


def _split_subclauses(text: str, max_first_words: int = 10) -> list[str]:
    """Split text into fast opening phrase + natural sentence chunks for low TTFA."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    if not sentences:
        return [cleaned]
    out: list[str] = []
    first = sentences[0]
    words = first.split()
    if len(words) > max_first_words + 4:
        comma_parts = [p.strip() for p in re.split(r"(?<=[,;:\u2014])\s+", first) if p.strip()]
        if len(comma_parts) > 1 and len(comma_parts[0].split()) >= 3:
            out.append(comma_parts[0])
            out.append(" ".join(comma_parts[1:]))
        else:
            out.append(first)
    else:
        out.append(first)
    out.extend(sentences[1:])
    return [c for c in out if c]


class KokoroBackend:
    """Fast studio neural TTS powered by ``kokoro-onnx`` with zero GPU VRAM usage."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        voices_path: str | Path | None = None,
        voice: str = "am_michael",
        lang: str = "en-us",
        enable_studio_dsp: bool = True,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_KOKORO_MODEL_PATH
        self.voices_path = Path(voices_path) if voices_path is not None else DEFAULT_KOKORO_VOICES_PATH
        self.voice = str(voice or "am_michael")
        self.lang = str(lang or "en-us")
        self.enable_studio_dsp = bool(enable_studio_dsp)
        self._kokoro: Any = None
        self._dsp = AudioStudioPostProcessor(
            sample_rate=TARGET_SAMPLE_RATE,
            target_sr=TARGET_SAMPLE_RATE,
            enable_eq=self.enable_studio_dsp,
            deharsh_db=-1.2,
            warmth_db=0.8,
        )

    @property
    def is_loaded(self) -> bool:
        return self._kokoro is not None

    def available_on_disk(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def load(self) -> None:
        """Load Kokoro ONNX session and warm up once."""
        if self._kokoro is not None:
            return
        if not self.available_on_disk():
            raise FileNotFoundError(
                f"Kokoro ONNX assets missing: {self.model_path} / {self.voices_path}"
            )
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        try:
            self._kokoro.create("Ready.", voice=self.voice, speed=1.0, lang=self.lang)
        except Exception as exc:
            logger.debug("Kokoro warmup skipped: %s", exc)

    def available_voices(self) -> list[str]:
        if self._kokoro is not None and hasattr(self._kokoro, "get_voices"):
            return sorted(str(v) for v in self._kokoro.get_voices())
        return []

    def _resolve_speed(self, tone: str, rate: str) -> float:
        base = _TONE_SPEED_MAP.get(str(tone or "warm").strip().lower(), 1.0)
        mult = _RATE_MULT_MAP.get(str(rate or "normal").strip().lower(), 1.0)
        return float(np.clip(base * mult, 0.78, 1.30))

    def stream_clause_audio(
        self,
        text: str,
        tone: str = "warm",
        rate: str = "normal",
        on_pcm_chunk: Callable[[np.ndarray], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        voice_override: str | None = None,
    ) -> dict[str, Any]:
        """Synthesize clause sub-chunks via Kokoro ONNX and emit 24 kHz float32 PCM chunks."""
        if self._kokoro is None:
            self.load()
        cleaned = " ".join((text or "").strip().split())
        if not cleaned:
            return {
                "ttfa_ms": 0.0,
                "elapsed_ms": 0.0,
                "total_frames": 0,
                "emitted_frames": 0,
                "cancelled": False,
            }

        eff_voice = str(voice_override or self.voice or "am_michael")
        if eff_voice not in self.available_voices() and self.available_voices():
            eff_voice = "am_michael" if "am_michael" in self.available_voices() else self.available_voices()[0]

        speed = self._resolve_speed(tone, rate)
        emit_fn = on_pcm_chunk if on_pcm_chunk is not None else (lambda _pcm: None)
        t0 = time.perf_counter()
        ttfa_ms: float | None = None
        total_samples = 0
        self._dsp.reset()

        subclauses = _split_subclauses(cleaned)
        for idx, sub in enumerate(subclauses):
            if cancel_check is not None and cancel_check():
                break
            samples, sr = self._kokoro.create(sub, voice=eff_voice, speed=speed, lang=self.lang)
            pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
            if int(sr) != TARGET_SAMPLE_RATE and pcm.size > 0:
                from math import gcd
                from scipy.signal import resample_poly

                g = gcd(int(sr), TARGET_SAMPLE_RATE)
                pcm = resample_poly(pcm, TARGET_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)

            if self.enable_studio_dsp and pcm.size > 0:
                pcm = self._dsp.process(pcm)
            pcm = apply_raised_cosine_fade(
                pcm,
                fade_in_samples=96 if idx == 0 else 48,
                fade_out_samples=160 if idx == len(subclauses) - 1 else 48,
            )
            if cancel_check is not None and cancel_check():
                break
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            total_samples += int(pcm.size)
            emit_fn(pcm)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        frames = int(np.ceil(total_samples / float(FRAME_SAMPLES))) if total_samples > 0 else 0
        return {
            "ttfa_ms": float(ttfa_ms if ttfa_ms is not None else elapsed_ms),
            "elapsed_ms": float(elapsed_ms),
            "total_frames": frames,
            "emitted_frames": frames,
            "cancelled": bool(cancel_check is not None and cancel_check()),
        }

    def close(self) -> None:
        self._kokoro = None
