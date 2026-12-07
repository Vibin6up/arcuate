"""Hermes Discord Gateway audio daemon bridging GPU-1 Arcuate & C++ Strata TapRing."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Literal

# Respect explicit CUDA_VISIBLE_DEVICES="" for CPU unit tests; otherwise pin GPU 1.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from aiohttp import web
import numpy as np

from arcuate import gpu_guard
from arcuate.backends.beta_expressive import (
    FRAME_SAMPLES,
    TARGET_SAMPLE_RATE,
    BetaExpressiveBackend,
    split_clauses,
)
from arcuate.platonic.ear_to_brain_bridge import (
    EarToBrainChart,
    _fast_numpy_prosody_and_spectrum,
    _normalize_prosody_vector,
    load_ear_to_brain_chart,
)
from arcuate.platonic.nullspace_word_stress import (
    DEFAULT_INJECT_GAIN,
    DEFAULT_TTS_LAYER_BAND,
    LexicalNullspaceProjector,
    TargetedWordStressHookManager,
    compute_qwen3_tts_text_prefix_len,
    locate_focus_word_token_span,
)
from arcuate.platonic.shm_tap_ring import (
    PLATONIC_FLAG_SINK_TOKEN,
    PLATONIC_RANK_K,
    PlatonicTapRing,
)
from arcuate.platonic.sleep_consolidator import (
    VALID_EPISODE_TAGS,
    WakeEpisode,
    WakeSleepWoodburyConsolidator,
)
from arcuate.platonic.slot_isolated_tts import (
    SlotIsolatedPrefixChart,
    load_slot_prefix_chart,
)
from arcuate.psh_pivot import HESITATION_CUES, PSHPivotController, StallAudioBank
from arcuate.shm_bus import (
    PLATONIC_KEY_BYTES,
    PLATONIC_KEY_DIM,
    _bf16_u16_to_f32,
    _f32_to_bf16_u16,
    pack_platonic_key_bf16,
)

logger = logging.getLogger(__name__)

ABBridgeMode = Literal["platonic_lossless", "chained_baseline"]
VALID_AB_MODES: tuple[ABBridgeMode, ...] = ("platonic_lossless", "chained_baseline")

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAP_RING_NAME = "strata_platonic_tap"
DEFAULT_SLOT_CHART_PATH = _REPO_ROOT / "results" / "sprint6_9" / "slot_prefix_chart_35b.pt"
DEFAULT_NULLSPACE_STRESS_PATH = _REPO_ROOT / "results" / "sprint6_9" / "nullspace_stress_35b.pt"
DEFAULT_EAR_CHART_PATH = _REPO_ROOT / "results" / "sprint6_9" / "ear_to_brain_chart.pt"

SAMPLE_RATE_48K = 48000
SAMPLE_RATE_24K = TARGET_SAMPLE_RATE  # 24000
SAMPLE_RATE_16K = 16000

LOSSLESS_EOT_THRESHOLD = 0.65
BASELINE_SILENCE_EOT_SAMPLES = int(1.2 * SAMPLE_RATE_16K)  # 19200 samples (1.2 s)
LOSSLESS_FIRST_CLAUSE_CHARS = 24
LOSSLESS_LAMBDA_V = 0.45
DEFAULT_MAX_VELOCITY_NORM = 64.0
DEFAULT_VELOCITY_CLAMP = 16.0
OVERLAP_BACKCHANNEL_DUCK_GAIN = 0.85

_EMOTION_LABELS: tuple[str, ...] = (
    "warm",
    "empathetic",
    "curious",
    "surprised",
    "serious",
    "neutral",
)

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?!\d)")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_PROTOCOL_TAG_RE = re.compile(r"</?(?:preface|think|oral)(?:\s+[^>]*)?>", re.IGNORECASE)
_MARKDOWN_RE = re.compile(r"[`*_~]+")

# Precomputed 15-tap Blackman-windowed sinc anti-aliasing low-pass FIR for 48k -> 16k (cutoff ~7.2 kHz).
def _build_48k_to_16k_fir(num_taps: int = 15, cutoff_hz: float = 7200.0) -> np.ndarray:
    n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
    fc = cutoff_hz / float(SAMPLE_RATE_48K)
    sinc = 2.0 * fc * np.sinc(2.0 * fc * n)
    win = np.blackman(num_taps)
    kernel = sinc * win
    kernel /= np.sum(kernel)
    return np.ascontiguousarray(kernel, dtype=np.float32)


_FIR_48K_TO_16K = _build_48k_to_16k_fir()
_FIR_48K_HALF = (_FIR_48K_TO_16K.size - 1) // 2


def pcm_48k_stereo_s16_to_16k_mono_f32(pcm_bytes: bytes) -> np.ndarray:
    """Downsample 48 kHz stereo signed-16 PCM bytes to 16 kHz mono float32 in pure NumPy."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)

    stereo = np.frombuffer(pcm_bytes[:usable], dtype="<i2").reshape(-1, 2)
    mono = (stereo[:, 0].astype(np.float32) + stereo[:, 1].astype(np.float32)) * (0.5 / 32768.0)
    if mono.size < 3:
        return np.ascontiguousarray(np.clip(mono[::3], -1.0, 1.0), dtype=np.float32)

    padded = np.pad(mono, (_FIR_48K_HALF, _FIR_48K_HALF), mode="edge")
    filtered = np.convolve(padded, _FIR_48K_TO_16K, mode="valid")
    decimated = filtered[::3]
    return np.ascontiguousarray(np.clip(decimated, -1.0, 1.0), dtype=np.float32)


def pcm_24k_mono_f32_to_48k_stereo_s16(pcm_24k: np.ndarray) -> bytes:
    """Upsample 24 kHz mono float32 PCM to 48 kHz stereo signed-16 bytes in pure NumPy."""
    mono = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
    n = int(mono.size)
    if n == 0:
        return b""

    x = np.clip(mono, -1.0, 1.0)
    if n == 1:
        up = np.repeat(x, 2)
    else:
        xp = np.pad(x, (1, 2), mode="edge")
        # 4-tap cubic Catmull-Rom half-band interpolation preserves DC and passband flatness.
        odd = (
            -0.0625 * xp[:-3]
            + 0.5625 * xp[1:-2]
            + 0.5625 * xp[2:-1]
            - 0.0625 * xp[3:]
        )
        up = np.empty(2 * n, dtype=np.float32)
        up[0::2] = x
        up[1::2] = odd

    np.clip(up, -1.0, 1.0, out=up)
    s16 = np.rint(up * 32767.0).astype("<i2", copy=False)
    stereo = np.empty((up.size, 2), dtype="<i2")
    stereo[:, 0] = s16
    stereo[:, 1] = s16
    return stereo.tobytes()


class MockTurnEars:
    """Lightweight CPU Turn-Ears simulator matching ``TurnEars`` step/barge-in API."""

    SAMPLE_RATE: int = SAMPLE_RATE_16K
    STEP_SAMPLES: int = 2560

    def __init__(self, speech_rms_threshold: float = 0.015) -> None:
        self.speech_rms_threshold = float(speech_rms_threshold)
        self._saw_speech = False
        self._last_vad = 0.0
        self._last_eot = 0.0
        self._last_int = 0.0

    def reset(self) -> None:
        """Reset cached VAD/EOT/INT probabilities."""
        self._saw_speech = False
        self._last_vad = 0.0
        self._last_eot = 0.0
        self._last_int = 0.0

    def step_16k(
        self,
        pcm_16k_f32: np.ndarray,
        rest_activity: np.ndarray | float | None = None,
    ) -> dict[str, float]:
        """Compute deterministic VAD/EOT/INT probabilities from 16 kHz RMS energy."""
        del rest_activity
        t0 = time.perf_counter()
        audio = np.asarray(pcm_16k_f32, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(np.square(audio)))) if audio.size > 0 else 0.0

        if rms >= self.speech_rms_threshold:
            self._saw_speech = True
            self._last_vad = float(min(0.99, 0.72 + rms * 2.0))
            self._last_eot = 0.05
            self._last_int = float(min(0.98, 0.65 + rms * 2.0))
        elif self._saw_speech:
            self._saw_speech = False
            self._last_vad = 0.05
            self._last_eot = 0.92
            self._last_int = 0.02
        else:
            self._last_vad = 0.02
            self._last_eot = 0.08
            self._last_int = 0.01

        step_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "vad": self._last_vad,
            "eot": self._last_eot,
            "int": self._last_int,
            "step_ms": float(step_ms),
        }

    def detect_barge_in(
        self,
        pcm_16k_f32: np.ndarray,
        int_threshold: float = 0.5,
        rest_activity: np.ndarray | float | None = None,
    ) -> tuple[bool, float]:
        """Step 16 kHz audio and return ``(is_barge_in, int_probability)``."""
        res = self.step_16k(pcm_16k_f32, rest_activity=rest_activity)
        int_prob = res["int"]
        return (bool(int_prob >= int_threshold), float(int_prob))


class _MockLiveTTS:
    """Fast deterministic 24 kHz harmonic speech-envelope TTS for ``mock=True`` mode."""

    def processor(self, text: str, return_tensors: str | None = None) -> dict[str, list[int]]:
        del return_tensors
        return {"input_ids": list(range(max(1, len(text.split()))))}

    def generate_custom_voice(
        self,
        text: str,
        speaker: str = "ryan",
        language: str = "English",
        instruct: str = "",
    ) -> tuple[list[np.ndarray], int]:
        del speaker, language, instruct
        words = max(1, len((text or "").split()))
        n_frames = max(3, min(12, words + 1))
        n_samples = n_frames * FRAME_SAMPLES
        t = np.arange(n_samples, dtype=np.float32) / float(SAMPLE_RATE_24K)
        f0 = 138.0 + 14.0 * np.sin(2.0 * np.pi * 1.8 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / float(SAMPLE_RATE_24K)
        carrier = 0.55 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
        syllable_env = 0.45 + 0.55 * np.abs(np.sin(np.pi * 3.5 * t))
        edge = np.minimum(
            1.0,
            np.minimum(t * 40.0, (n_samples / float(SAMPLE_RATE_24K) - t) * 40.0),
        )
        wav = (0.22 * carrier * syllable_env * edge).astype(np.float32)
        return [wav], SAMPLE_RATE_24K


class WhisperEarEngine:
    """Rolling 16 kHz ASR and 512-byte ``bf16`` Ear-to-Brain paralinguistic key extractor."""

    def __init__(
        self,
        mock: bool = False,
        model_name: str = "tiny.en",
        device: str | None = None,
        ear_chart_path: str | Path | None = DEFAULT_EAR_CHART_PATH,
        max_buffer_seconds: float = 15.0,
    ) -> None:
        self.mock = bool(mock)
        self.model_name = model_name
        self.max_buffer_samples = max(SAMPLE_RATE_16K, int(round(max_buffer_seconds * SAMPLE_RATE_16K)))
        self._buffers: dict[str, list[np.ndarray]] = {}
        self._sample_counts: dict[str, int] = {}
        self._whisper_eval: Any = None
        self._ear_chart: EarToBrainChart | dict[str, Any] | None = None
        self.ear_chart_loaded = False

        if ear_chart_path is not None:
            p = Path(ear_chart_path)
            if p.is_file():
                try:
                    self._ear_chart = load_ear_to_brain_chart(p)
                    self.ear_chart_loaded = True
                except Exception as exc:
                    logger.warning("Failed to load ear chart %s: %s", p, exc)

        if not self.mock:
            from arcuate.turn_ears import WhisperEvaluator

            self._whisper_eval = WhisperEvaluator(model_name=model_name, device=device)

    def append_16k(self, stream_id: str, pcm_16k: np.ndarray) -> None:
        """Append 16 kHz mono float32 samples into the rolling stream buffer."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        cur_samples = self._sample_counts.get(stream_id, 0)
        if cur_samples >= self.max_buffer_samples:
            return
        rem = self.max_buffer_samples - cur_samples
        clipped = np.ascontiguousarray(arr[:rem], dtype=np.float32)
        self._buffers.setdefault(stream_id, []).append(clipped)
        self._sample_counts[stream_id] = cur_samples + int(clipped.size)

    def get_buffer_16k(self, stream_id: str) -> np.ndarray:
        """Return concatenated 16 kHz buffer for ``stream_id``."""
        chunks = self._buffers.get(stream_id)
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)

    def clear_stream(self, stream_id: str) -> None:
        """Clear buffered audio for ``stream_id``."""
        self._buffers.pop(stream_id, None)
        self._sample_counts.pop(stream_id, None)

    def extract_affect_packet(self, audio_16k: np.ndarray) -> dict[str, Any]:
        """Extract a 512-B ``bf16`` Ear-to-Brain paralinguistic packet from 16 kHz PCM."""
        t0_ns = time.perf_counter_ns()
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
            return {
                "detected_emotion": "neutral",
                "confidence": 0.0,
                "ear_key_bytes": PLATONIC_KEY_BYTES,
                "ear_key": vec,
                "raw_packet": pack_platonic_key_bf16(vec),
                "affect_hint": None,
                "extract_ms": (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
            }

        if self._ear_chart is not None and isinstance(self._ear_chart, EarToBrainChart):
            try:
                import torch

                raw_prosody, desc = _fast_numpy_prosody_and_spectrum(wav, SAMPLE_RATE_16K)
                prosody_norm = _normalize_prosody_vector(raw_prosody)
                ear_dim = int(self._ear_chart.ear_dim)
                ear_np = np.zeros(ear_dim, dtype=np.float32)
                n_desc = min(desc.size, max(0, ear_dim - prosody_norm.size))
                if n_desc > 0:
                    ear_np[:n_desc] = desc[:n_desc]
                ear_np[ear_dim - prosody_norm.size :] = prosody_norm[: min(prosody_norm.size, ear_dim)]
                pkt_bf16 = self._ear_chart.encode_packet_bf16(torch.from_numpy(ear_np))
                emo, scores = self._ear_chart.decode_emotion_from_packet(pkt_bf16)
                vals = sorted((float(v) for v in scores.values()), reverse=True)
                margin = (vals[0] - vals[1]) if len(vals) >= 2 else 0.5
                conf = float(np.clip(0.55 + margin, 0.35, 0.99))

                key_arr = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
                pkt_f32 = pkt_bf16.detach().cpu().to(dtype=torch.float32).reshape(-1).numpy()
                n_copy = min(pkt_f32.size, PLATONIC_KEY_DIM)
                key_arr[:n_copy] = pkt_f32[:n_copy]
                key_arr = _bf16_u16_to_f32(_f32_to_bf16_u16(key_arr))
                hint = f"[Vocal affect clue: {emo}]" if conf >= 0.55 and emo != "neutral" else None
                return {
                    "detected_emotion": str(emo),
                    "confidence": conf,
                    "ear_key_bytes": PLATONIC_KEY_BYTES,
                    "ear_key": key_arr,
                    "raw_packet": pack_platonic_key_bf16(key_arr),
                    "affect_hint": hint,
                    "extract_ms": (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                }
            except Exception as exc:
                logger.debug("EarToBrainChart fallback triggered: %s", exc)

        rms = float(np.sqrt(np.mean(np.square(wav))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(wav).astype(np.int8))))) if wav.size > 1 else 0.0
        win = min(wav.size, 4096)
        seg = wav[:win] - float(np.mean(wav[:win]))
        f0_hz = 140.0
        if np.any(seg != 0.0) and win >= 320:
            ac = np.correlate(seg, seg, mode="full")[win - 1 :]
            min_lag = max(1, int(SAMPLE_RATE_16K / 400))
            max_lag = min(ac.size - 1, int(SAMPLE_RATE_16K / 70))
            if max_lag > min_lag and ac[0] > 1e-8:
                peak_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
                if ac[peak_lag] > 0.25 * ac[0]:
                    f0_hz = float(SAMPLE_RATE_16K) / float(peak_lag)

        frame_len = min(320, max(1, wav.size))
        n_frames = max(1, wav.size // frame_len)
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
        energy_cv = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-6))

        if rms < 0.015:
            emo, conf = "neutral", 0.25
        elif rms >= 0.22 or (f0_hz >= 260.0 and energy_cv >= 0.25):
            emo, conf = "surprised", 0.78
        elif f0_hz >= 195.0 and zcr >= 0.03:
            emo, conf = "curious", 0.74
        elif rms >= 0.08 and f0_hz >= 135.0:
            emo, conf = "warm", 0.72
        elif energy_cv < 0.22:
            emo, conf = "serious", 0.66
        else:
            emo, conf = "empathetic", 0.64

        vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
        spec = np.abs(np.fft.rfft(seg * np.hanning(win))) if win > 16 else np.zeros(16, dtype=np.float32)
        bins = min(192, spec.size)
        if bins > 0:
            vec[:bins] = np.log1p(spec[:bins]).astype(np.float32)
        emo_idx = _EMOTION_LABELS.index(emo) if emo in _EMOTION_LABELS else 5
        vec[192 + emo_idx] = conf
        vec[200] = rms
        vec[201] = zcr
        vec[202] = f0_hz / 400.0
        vec[203] = energy_cv

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = (vec / norm).astype(np.float32)
        vec = _bf16_u16_to_f32(_f32_to_bf16_u16(vec))
        hint = f"[Vocal affect clue: {emo}]" if conf >= 0.55 and emo != "neutral" else None
        return {
            "detected_emotion": emo,
            "confidence": conf,
            "ear_key_bytes": PLATONIC_KEY_BYTES,
            "ear_key": vec,
            "raw_packet": pack_platonic_key_bf16(vec),
            "affect_hint": hint,
            "extract_ms": (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
        }

    def transcribe(
        self,
        stream_id: str,
        audio_16k: np.ndarray | None = None,
        mock_text: str | None = None,
    ) -> str:
        """Transcribe buffered or supplied 16 kHz audio for ``stream_id``."""
        wav = audio_16k if audio_16k is not None else self.get_buffer_16k(stream_id)
        if wav.size == 0:
            return ""
        if self.mock or self._whisper_eval is None:
            return (mock_text or "Checking live voice status.").strip()
        result = self._whisper_eval._model.transcribe(
            np.ascontiguousarray(wav, dtype=np.float32),
            language="en",
            fp16=bool(self._whisper_eval.fp16),
        )
        return str(result.get("text", "")).strip()

    def close(self) -> None:
        """Release buffered audio and GPU Whisper resources."""
        self._buffers.clear()
        self._sample_counts.clear()
        if self._whisper_eval is not None:
            self._whisper_eval.close()
            self._whisper_eval = None


class StreamingBimodalSplitter:
    """Mode-aware clause splitter separating ``<think>`` from spoken clauses."""

    def __init__(self, min_first_clause_chars: int = LOSSLESS_FIRST_CLAUSE_CHARS) -> None:
        self.min_first_clause_chars = max(1, int(min_first_clause_chars))

    @staticmethod
    def strip_raw_text(text: str) -> str:
        """Strip ``<think>...</think>``, protocol tags, and markdown for baseline synthesis."""
        no_think = _THINK_BLOCK_RE.sub(" ", text or "")
        no_tags = _PROTOCOL_TAG_RE.sub(" ", no_think)
        no_md = _MARKDOWN_RE.sub("", no_tags)
        return " ".join(no_md.split())

    def split(self, text: str, mode: ABBridgeMode) -> list[str]:
        """Split ``text`` according to ``platonic_lossless`` (24-char Clause #1) or ``chained_baseline`` ([.!?])."""
        cleaned = self.strip_raw_text(text)
        if not cleaned:
            return []
        if mode == "chained_baseline":
            parts = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(cleaned) if s.strip()]
            return parts or [cleaned]
        return split_clauses(
            cleaned,
            min_first_clause_chars=self.min_first_clause_chars,
            first_packet_min_words=3,
        )


@dataclass
class _StreamState:
    """Per-Discord-user streaming VAD/EOT/overlap state."""

    stream_id: str
    saw_speech: bool = False
    silence_samples: int = 0
    overlap_speech_chunks: int = 0
    duck_gain: float = 1.0
    last_overlap_action: str = "none"
    last_ear_info: dict[str, Any] | None = None


def _new_mode_telemetry() -> dict[str, Any]:
    return {
        "ear_chunks_processed": 0,
        "eot_triggers": 0,
        "ear_affect_packets": 0,
        "tap_polls": 0,
        "tap_frames_read": 0,
        "tap_prefix_injections": 0,
        "word_stress_applications": 0,
        "overlap_backchannels": 0,
        "overlap_steers": 0,
        "overlap_hard_stops": 0,
        "tts_clauses_synthesized": 0,
        "last_ttfa_ms": None,
        "mean_ttfa_ms": None,
        "_ttfa_sum_ms": 0.0,
        "_ttfa_count": 0,
    }


class ArcuateAudioDaemon:
    """GPU-1 Arcuate audio daemon with live A/B bridge mode switching and Strata TapRing IPC."""

    def __init__(
        self,
        mode: ABBridgeMode = "platonic_lossless",
        mock: bool = False,
        backend: BetaExpressiveBackend | None = None,
        turn_ears: Any | None = None,
        whisper_ear: WhisperEarEngine | None = None,
        tap_ring: PlatonicTapRing | Any | None = None,
        tap_ring_name: str = DEFAULT_TAP_RING_NAME,
        slot_chart: Any | None = None,
        slot_chart_path: str | Path | None = DEFAULT_SLOT_CHART_PATH,
        nullspace_projector: LexicalNullspaceProjector | Any | None = None,
        nullspace_stress_path: str | Path | None = DEFAULT_NULLSPACE_STRESS_PATH,
        ear_chart_path: str | Path | None = DEFAULT_EAR_CHART_PATH,
        sleep_consolidator: WakeSleepWoodburyConsolidator | None = None,
        lm_weights_by_layer: dict[int, Any] | None = None,
        k_bg_by_layer: dict[int, Any] | None = None,
        lambda_v: float = LOSSLESS_LAMBDA_V,
        mem_fraction: float = 0.88,
        default_mock_asr_text: str = "Can you check the live telemetry status?",
    ) -> None:
        if mode not in VALID_AB_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_AB_MODES}")

        self.mock = bool(mock)
        self.mode: ABBridgeMode = mode
        self.tap_ring_name = str(tap_ring_name)
        self.lambda_v = float(lambda_v)
        self.mem_fraction = float(mem_fraction)
        self.default_mock_asr_text = default_mock_asr_text

        if not self.mock:
            gpu_guard.enforce_gpu1(self.mem_fraction)

        self._owns_backend = backend is None
        if backend is not None:
            self.backend = backend
        else:
            stall_bank = StallAudioBank()
            psh_ctrl = PSHPivotController(audio_bank=stall_bank)
            self.backend = BetaExpressiveBackend(
                enable_turn_ears=False,
                streaming=True,
                first_packet_frames=1,
                packet_frames=7,
                oralize=True,
                psh_controller=psh_ctrl,
                warm_stall_bank=not self.mock,
                stall_bank=stall_bank,
            )
            if self.mock:
                self.backend._tts = _MockLiveTTS()
                for cue_key in HESITATION_CUES:
                    stall_bank.get_clip(cue_key, stretch_ratio=0.78)
            else:
                self.backend.load()

        if turn_ears is not None:
            self.turn_ears = turn_ears
        elif self.mock:
            self.turn_ears = MockTurnEars()
        else:
            from arcuate.turn_ears import TurnEars

            self.turn_ears = TurnEars()

        self._owns_whisper_ear = whisper_ear is None
        self.whisper_ear = (
            whisper_ear
            if whisper_ear is not None
            else WhisperEarEngine(mock=self.mock, ear_chart_path=ear_chart_path)
        )

        self.splitter = StreamingBimodalSplitter(min_first_clause_chars=LOSSLESS_FIRST_CLAUSE_CHARS)

        self._owns_tap_ring = tap_ring is None
        self.tap_ring: PlatonicTapRing | Any | None = tap_ring
        if self.tap_ring is None:
            self._try_attach_tap_ring()

        self._slot_chart: Any = slot_chart
        self.slot_chart_loaded = slot_chart is not None
        if self._slot_chart is None and slot_chart_path is not None:
            self._load_slot_chart(Path(slot_chart_path))

        self._nullspace_projector: LexicalNullspaceProjector | None = None
        self._nullspace_stress_deltas: dict[int, Any] | None = None
        self.nullspace_loaded = False
        if nullspace_projector is not None:
            self._ingest_nullspace_artifact(nullspace_projector)
        elif nullspace_stress_path is not None:
            self._load_nullspace_stress(Path(nullspace_stress_path))

        self.sleep_consolidator = (
            sleep_consolidator if sleep_consolidator is not None else WakeSleepWoodburyConsolidator()
        )
        self._lm_weights_by_layer = lm_weights_by_layer
        self._k_bg_by_layer = k_bg_by_layer

        self._streams: dict[str, _StreamState] = {}
        self._next_tap_ring_seq: int = 0
        self._last_tap_barge_epoch: int | None = None
        self._prev_tap_coords: np.ndarray | None = None
        self._active_virtual_prefix: Any = None
        self._last_tap_telemetry: dict[str, Any] = {
            "tap_frames_read": 0,
            "crc_ok": False,
            "tap_rtt_us": 0.0,
            "velocity_norm": 0.0,
            "velocity_pivot": False,
            "barge_epoch": 0,
        }
        self._last_word_stress: dict[str, Any] | None = None
        self._telemetry: dict[ABBridgeMode, dict[str, Any]] = {
            "platonic_lossless": _new_mode_telemetry(),
            "chained_baseline": _new_mode_telemetry(),
        }

        self.set_mode(self.mode)

    def _try_attach_tap_ring(self) -> bool:
        """Attach to existing C++ ``PlatonicTapRing`` without failing if not yet mapped."""
        if self.tap_ring is not None:
            return True
        if not self.tap_ring_name:
            return False
        try:
            self.tap_ring = PlatonicTapRing(name=self.tap_ring_name, create=False)
            self._owns_tap_ring = True
            return True
        except (FileNotFoundError, OSError, RuntimeError):
            return False

    def _load_slot_chart(self, path: Path) -> None:
        if not path.is_file():
            return
        try:
            import torch

            raw = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(raw, dict) and "slot_maps_256" in raw:
                self._slot_chart = load_slot_prefix_chart(path)
            else:
                self._slot_chart = raw
            self.slot_chart_loaded = self._slot_chart is not None
        except Exception as exc:
            logger.warning("Failed to load slot prefix chart %s: %s", path, exc)

    def _ingest_nullspace_artifact(self, obj: Any) -> None:
        if isinstance(obj, LexicalNullspaceProjector):
            self._nullspace_projector = obj
            self.nullspace_loaded = True
            return
        if isinstance(obj, dict):
            proj = obj.get("projector")
            if isinstance(proj, LexicalNullspaceProjector):
                self._nullspace_projector = proj
            elif "U_lex" in obj and "mu_vocab" in obj and "singular_values" in obj:
                self._nullspace_projector = LexicalNullspaceProjector(
                    U_lex=obj["U_lex"],
                    mu_vocab=obj["mu_vocab"],
                    singular_values=obj["singular_values"],
                    rank=int(obj.get("rank", obj["U_lex"].shape[1])),
                    explained_variance_ratio=float(obj.get("explained_variance_ratio", 0.0)),
                )
            deltas = obj.get("layer_deltas") or obj.get("default_layer_deltas")
            if isinstance(deltas, dict):
                self._nullspace_stress_deltas = {int(k): v for k, v in deltas.items()}
            self.nullspace_loaded = self._nullspace_projector is not None

    def _load_nullspace_stress(self, path: Path) -> None:
        if not path.is_file():
            return
        try:
            import torch

            raw = torch.load(path, map_location="cpu", weights_only=False)
            self._ingest_nullspace_artifact(raw)
        except Exception as exc:
            logger.warning("Failed to load nullspace stress chart %s: %s", path, exc)

    def _mode_stats(self, mode: ABBridgeMode | None = None) -> dict[str, Any]:
        return self._telemetry[mode or self.mode]

    def _clear_virtual_prefix(self) -> None:
        self._active_virtual_prefix = None
        clear_fn = getattr(self.backend, "clear_active_platonic_prefix", None)
        if callable(clear_fn):
            clear_fn()

    def _decode_virtual_prefix(self, coords_256: np.ndarray) -> Any | None:
        """Decode ``[1, 11, 2048]`` virtual prefix embeddings from 256-D TapRing coords."""
        if not self.slot_chart_loaded or self._slot_chart is None:
            return None
        import torch

        z = torch.as_tensor(coords_256, dtype=torch.float32).reshape(1, PLATONIC_KEY_DIM)
        chart = self._slot_chart
        try:
            if isinstance(chart, SlotIsolatedPrefixChart) or hasattr(chart, "predict_prefix"):
                slot0 = chart.slot_maps_256[0].pca_map
                d_in = int(slot0.mu_a.shape[0])
                if d_in == PLATONIC_KEY_DIM:
                    brain_in = z
                elif slot0.pca_a is not None and tuple(slot0.pca_a.shape) == (d_in, PLATONIC_KEY_DIM):
                    brain_in = slot0.mu_a.reshape(1, d_in).float() + (
                        z @ slot0.pca_a.detach().cpu().float().T
                    )
                else:
                    brain_in = torch.zeros((1, d_in), dtype=torch.float32)
                    n_copy = min(d_in, PLATONIC_KEY_DIM)
                    brain_in[:, :n_copy] = z[:, :n_copy]
                return chart.predict_prefix(brain_in, use_512b_wire=True)
            if isinstance(chart, dict):
                if "slot_proj" in chart:
                    proj = torch.as_tensor(chart["slot_proj"], dtype=torch.float32)
                    if proj.ndim == 2 and proj.shape[0] == PLATONIC_KEY_DIM:
                        out = z @ proj
                        mu = chart.get("slot_mu")
                        if mu is not None:
                            out = out + torch.as_tensor(mu, dtype=torch.float32).reshape(1, -1)
                        return out.reshape(1, 11, 2048)
                    if proj.ndim == 3 and proj.shape == (11, PLATONIC_KEY_DIM, 2048):
                        out = torch.einsum("bd,sdk->bsk", z, proj)
                        mu = chart.get("slot_mu")
                        if mu is not None:
                            out = out + torch.as_tensor(mu, dtype=torch.float32).reshape(1, 11, 2048)
                        return out
                if "W" in chart:
                    w = torch.as_tensor(chart["W"], dtype=torch.float32)
                    if w.shape == (PLATONIC_KEY_DIM, 11 * 2048):
                        out = z @ w
                        if "bias" in chart:
                            out = out + torch.as_tensor(chart["bias"], dtype=torch.float32).reshape(1, -1)
                        return out.reshape(1, 11, 2048)
            elif isinstance(chart, torch.Tensor):
                if chart.shape == (PLATONIC_KEY_DIM, 11 * 2048):
                    return (z @ chart.to(dtype=torch.float32)).reshape(1, 11, 2048)
                if chart.shape == (11, PLATONIC_KEY_DIM, 2048):
                    return torch.einsum("bd,sdk->bsk", z, chart.to(dtype=torch.float32))
        except Exception as exc:
            logger.warning("Failed to decode virtual prefix from slot chart: %s", exc)
        return None

    def set_mode(self, mode: ABBridgeMode) -> dict[str, Any]:
        """Switch live A/B mode between ``platonic_lossless`` and ``chained_baseline``."""
        if mode not in VALID_AB_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_AB_MODES}")

        prev_mode = self.mode
        self.mode = mode
        if mode == "platonic_lossless":
            cfg = self.backend.set_runtime_config(
                {
                    "first_packet_frames": 1,
                    "packet_frames": 7,
                    "min_first_clause_chars": LOSSLESS_FIRST_CLAUSE_CHARS,
                    "crossfade_ms": 11.0,
                    "enable_stall_bank": True,
                }
            )
        else:
            self._clear_virtual_prefix()
            for st in self._streams.values():
                st.duck_gain = 1.0
                st.last_overlap_action = "none"
            cfg = self.backend.set_runtime_config(
                {
                    "first_packet_frames": 2,
                    "packet_frames": 4,
                    "min_first_clause_chars": 64,
                    "enable_stall_bank": False,
                }
            )
        return {
            "mode": self.mode,
            "previous_mode": prev_mode,
            "config": cfg,
        }

    def _sharpen_velocity(self, z_curr: np.ndarray, z_prev: np.ndarray | None) -> tuple[np.ndarray, float, bool]:
        """Compute inter-frame velocity norm, pivot trigger, and ``z_k + lambda_v*(z_k - z_{k-1})``."""
        if z_prev is None:
            return z_curr, 0.0, False
        delta = (z_curr - z_prev).astype(np.float32, copy=False)
        velocity_norm = float(np.linalg.norm(delta))
        denom = float(np.linalg.norm(z_curr) * np.linalg.norm(z_prev)) + 1e-8
        cos_sim = float(np.dot(z_curr, z_prev) / denom)
        velocity_pivot = bool(velocity_norm >= 0.45 or cos_sim < 0.75)

        if velocity_norm > DEFAULT_MAX_VELOCITY_NORM and velocity_norm > 1e-8:
            delta = delta * (DEFAULT_MAX_VELOCITY_NORM / velocity_norm)
        z_eff = z_curr + self.lambda_v * np.clip(delta, -DEFAULT_VELOCITY_CLAMP, DEFAULT_VELOCITY_CLAMP)
        return z_eff.astype(np.float32, copy=False), velocity_norm, velocity_pivot

    def consume_latest_strata_tap(self, min_seq: int = 0) -> dict[str, Any]:
        """Poll un-consumed non-sink CRC32 frames from ``PlatonicTapRing`` and inject K=6 prefix."""
        t0_ns = time.perf_counter_ns()
        stats = self._mode_stats()
        stats["tap_polls"] += 1

        if self.mode == "chained_baseline":
            self._clear_virtual_prefix()
            telemetry = {
                "tap_frames_read": 0,
                "crc_ok": False,
                "tap_rtt_us": round((time.perf_counter_ns() - t0_ns) / 1_000.0, 3),
                "velocity_norm": 0.0,
                "velocity_pivot": False,
                "barge_epoch": int(self._last_tap_barge_epoch or 0),
                "has_virtual_prefix": False,
                "sink_frames_skipped": 0,
                "crc_errors": 0,
                "ring_attached": self.tap_ring is not None,
                "disabled_by_mode": True,
                "mode": self.mode,
            }
            self._last_tap_telemetry = telemetry
            return telemetry

        if self.tap_ring is None and not self._try_attach_tap_ring():
            telemetry = {
                "tap_frames_read": 0,
                "crc_ok": False,
                "tap_rtt_us": round((time.perf_counter_ns() - t0_ns) / 1_000.0, 3),
                "velocity_norm": 0.0,
                "velocity_pivot": False,
                "barge_epoch": int(self._last_tap_barge_epoch or 0),
                "has_virtual_prefix": False,
                "sink_frames_skipped": 0,
                "crc_errors": 0,
                "ring_attached": False,
                "mode": self.mode,
            }
            self._last_tap_telemetry = telemetry
            return telemetry

        ring = self.tap_ring
        assert ring is not None
        write_seq, epoch, _, valid_floor = ring._read_seq_state()

        barge_invalidated = False
        if self._last_tap_barge_epoch is None or epoch != self._last_tap_barge_epoch:
            if self._last_tap_barge_epoch is not None:
                barge_invalidated = True
                self._prev_tap_coords = None
                self._clear_virtual_prefix()
            self._last_tap_barge_epoch = int(epoch)
            self._next_tap_ring_seq = max(int(valid_floor), 0)

        start_seq = max(
            int(valid_floor),
            int(write_seq) - int(ring.capacity),
            self._next_tap_ring_seq,
            int(min_seq),
            0,
        )

        tap_frames_read = 0
        sink_frames_skipped = 0
        crc_errors = 0
        latest_frame: dict[str, Any] | None = None
        velocity_norm = 0.0
        velocity_pivot = False
        z_eff: np.ndarray | None = None

        for frame_seq in range(start_seq, int(write_seq)):
            decoded = ring._decode_slot(frame_seq, epoch, verify_crc=False)
            if decoded is None:
                break
            self._next_tap_ring_seq = frame_seq + 1
            if not decoded["crc_ok"]:
                crc_errors += 1
                continue
            if int(decoded["flags"]) & PLATONIC_FLAG_SINK_TOKEN:
                sink_frames_skipped += 1
                continue

            coords = np.asarray(decoded["coords"], dtype=np.float32).reshape(PLATONIC_RANK_K)
            z_eff, velocity_norm, velocity_pivot = self._sharpen_velocity(coords, self._prev_tap_coords)
            self._prev_tap_coords = coords
            latest_frame = decoded
            tap_frames_read += 1

        has_virtual_prefix = False
        if latest_frame is not None and z_eff is not None:
            stats["tap_frames_read"] += tap_frames_read
            prefix = self._decode_virtual_prefix(z_eff)
            if prefix is not None:
                self._active_virtual_prefix = prefix
                set_fn = getattr(self.backend, "set_active_platonic_prefix", None)
                if callable(set_fn):
                    set_fn(prefix)
                has_virtual_prefix = True
                stats["tap_prefix_injections"] += 1

        tap_rtt_us = (
            float(latest_frame["latency_us"])
            if latest_frame is not None
            else (time.perf_counter_ns() - t0_ns) / 1_000.0
        )
        crc_ok = bool(tap_frames_read > 0 and crc_errors == 0)

        telemetry = {
            "tap_frames_read": int(tap_frames_read),
            "crc_ok": crc_ok,
            "tap_rtt_us": round(tap_rtt_us, 3),
            "velocity_norm": round(float(velocity_norm), 4),
            "velocity_pivot": bool(velocity_pivot),
            "barge_epoch": int(epoch),
            "barge_invalidated": barge_invalidated,
            "has_virtual_prefix": has_virtual_prefix,
            "sink_frames_skipped": int(sink_frames_skipped),
            "crc_errors": int(crc_errors),
            "latest_seq_id": int(latest_frame["seq_id"]) if latest_frame is not None else None,
            "latest_token_idx": int(latest_frame["token_idx"]) if latest_frame is not None else None,
            "ring_attached": True,
            "mode": self.mode,
        }
        self._last_tap_telemetry = telemetry
        return telemetry

    def _get_stream(self, stream_id: str) -> _StreamState:
        st = self._streams.get(stream_id)
        if st is None:
            st = _StreamState(stream_id=stream_id)
            self._streams[stream_id] = st
        return st

    def _flush_barge_in(self) -> bool:
        """Clear virtual prefix and flush TapRing on hard_stop barge-in."""
        self._clear_virtual_prefix()
        self._prev_tap_coords = None
        if self.tap_ring is None:
            return False
        if hasattr(self.tap_ring, "flush_barge_in"):
            try:
                self.tap_ring.flush_barge_in()
                self._last_tap_barge_epoch = int(self.tap_ring.barge_epoch)
                self._next_tap_ring_seq = int(self.tap_ring.write_seq)
                return True
            except Exception as exc:
                logger.debug("TapRing flush_barge_in skipped: %s", exc)
        return False

    def _classify_overlap(
        self,
        stream: _StreamState,
        vad: float,
        intent: float,
    ) -> tuple[str, float, bool]:
        """Classify 3-way overlap pragmatics in lossless mode vs binary stop in baseline."""
        stats = self._mode_stats()
        if self.mode == "chained_baseline":
            stream.overlap_speech_chunks = 0
            stream.duck_gain = 1.0
            if intent >= 0.65:
                stream.last_overlap_action = "hard_stop"
                stats["overlap_hard_stops"] += 1
                flushed = self._flush_barge_in()
                return "hard_stop", 1.0, flushed
            stream.last_overlap_action = "none"
            return "none", 1.0, False

        if intent < 0.40 and vad < 0.45:
            stream.overlap_speech_chunks = 0
            stream.duck_gain = 1.0
            stream.last_overlap_action = "none"
            return "none", 1.0, False

        stream.overlap_speech_chunks += 1
        if intent >= 0.82 or (stream.overlap_speech_chunks >= 3 and intent >= 0.72):
            stream.overlap_speech_chunks = 0
            stream.duck_gain = 1.0
            stream.last_overlap_action = "hard_stop"
            stats["overlap_hard_stops"] += 1
            flushed = self._flush_barge_in()
            return "hard_stop", 1.0, flushed

        if intent >= 0.72 or stream.overlap_speech_chunks >= 2:
            stream.duck_gain = OVERLAP_BACKCHANNEL_DUCK_GAIN
            stream.last_overlap_action = "steer"
            stats["overlap_steers"] += 1
            return "steer", stream.duck_gain, False

        stream.duck_gain = OVERLAP_BACKCHANNEL_DUCK_GAIN
        stream.last_overlap_action = "backchannel"
        stats["overlap_backchannels"] += 1
        return "backchannel", stream.duck_gain, False

    def process_incoming_48k_chunk(
        self,
        stream_id: str,
        pcm_48k_s16: bytes,
        agent_speaking: bool = False,
        mock_text: str | None = None,
    ) -> dict[str, Any]:
        """Resample 48k stereo s16 -> 16k mono f32, run TurnEars, and update WhisperEarEngine."""
        stats = self._mode_stats()
        stats["ear_chunks_processed"] += 1

        stream = self._get_stream(stream_id)
        pcm_16k = pcm_48k_stereo_s16_to_16k_mono_f32(pcm_48k_s16)
        ears_res = self.turn_ears.step_16k(pcm_16k)
        vad = float(ears_res.get("vad", 0.0))
        eot = float(ears_res.get("eot", 0.0))
        intent = float(ears_res.get("int", 0.0))

        overlap_action = "none"
        duck_gain = 1.0
        barge_in_flushed = False
        finalized_text: str | None = None
        ear_affect_hint: str | None = None
        ear_packet_bytes = 0

        if agent_speaking:
            overlap_action, duck_gain, barge_in_flushed = self._classify_overlap(stream, vad, intent)
            return {
                "vad": vad,
                "eot": eot,
                "intent": intent,
                "overlap_action": overlap_action,
                "finalized_text": finalized_text,
                "ear_affect_hint": ear_affect_hint,
                "ear_packet_bytes": ear_packet_bytes,
                "duck_gain": duck_gain,
                "barge_in_flushed": barge_in_flushed,
                "mode": self.mode,
                "stream_id": stream_id,
            }

        # Reset overlap state when user has the floor.
        stream.overlap_speech_chunks = 0
        stream.duck_gain = 1.0

        speech_active = vad >= 0.45
        if speech_active:
            stream.saw_speech = True
            stream.silence_samples = 0
            self.whisper_ear.append_16k(stream_id, pcm_16k)
        elif stream.saw_speech:
            stream.silence_samples += int(pcm_16k.size)

        if self.mode == "platonic_lossless":
            buf = self.whisper_ear.get_buffer_16k(stream_id)
            if buf.size > 0 and (speech_active or eot >= LOSSLESS_EOT_THRESHOLD):
                ear_info = self.whisper_ear.extract_affect_packet(buf)
                stream.last_ear_info = ear_info
                ear_affect_hint = ear_info.get("affect_hint")
                ear_packet_bytes = int(ear_info.get("ear_key_bytes", PLATONIC_KEY_BYTES))
                stats["ear_affect_packets"] += 1

            if eot >= LOSSLESS_EOT_THRESHOLD and (stream.saw_speech or buf.size > 0):
                finalized_text = self.whisper_ear.transcribe(
                    stream_id,
                    audio_16k=buf,
                    mock_text=mock_text or self.default_mock_asr_text,
                )
                self.whisper_ear.clear_stream(stream_id)
                stream.saw_speech = False
                stream.silence_samples = 0
                if hasattr(self.turn_ears, "reset"):
                    self.turn_ears.reset()
                stats["eot_triggers"] += 1
        else:
            # Baseline: disable Ear-to-Brain affect key and enforce 1.2 s silence EOT.
            eot = 0.0
            if stream.saw_speech and stream.silence_samples >= BASELINE_SILENCE_EOT_SAMPLES:
                eot = 1.0
                buf = self.whisper_ear.get_buffer_16k(stream_id)
                raw_text = self.whisper_ear.transcribe(
                    stream_id,
                    audio_16k=buf,
                    mock_text=mock_text or self.default_mock_asr_text,
                )
                finalized_text = self.splitter.strip_raw_text(raw_text)
                self.whisper_ear.clear_stream(stream_id)
                stream.saw_speech = False
                stream.silence_samples = 0
                if hasattr(self.turn_ears, "reset"):
                    self.turn_ears.reset()
                stats["eot_triggers"] += 1

        return {
            "vad": vad,
            "eot": eot,
            "intent": intent,
            "overlap_action": overlap_action,
            "finalized_text": finalized_text,
            "ear_affect_hint": ear_affect_hint,
            "ear_packet_bytes": ear_packet_bytes,
            "duck_gain": duck_gain,
            "barge_in_flushed": barge_in_flushed,
            "mode": self.mode,
            "stream_id": stream_id,
        }

    def _build_word_stress_context(self, text: str, focus_word: str | None) -> Any:
        """Build ``TargetedWordStressHookManager`` under ``platonic_lossless`` when applicable."""
        if self.mode != "platonic_lossless" or not focus_word:
            return nullcontext()

        projector = self._nullspace_projector
        stats = self._mode_stats()
        proj_info: dict[str, Any] = {
            "focus_word": focus_word,
            "applied": False,
            "projected": False,
            "mode": self.mode,
        }

        if projector is not None:
            import torch

            if self._nullspace_stress_deltas:
                layer_deltas = {
                    int(li): projector.project_stress_delta(delta)
                    for li, delta in self._nullspace_stress_deltas.items()
                }
            else:
                dim = int(projector.U_lex.shape[0])
                seed_val = int.from_bytes(
                    hashlib.blake2b(focus_word.lower().encode("utf-8"), digest_size=4).digest(),
                    "little",
                )
                gen = torch.Generator(device="cpu").manual_seed(seed_val)
                raw_delta = torch.randn(dim, generator=gen, dtype=torch.float32)
                proj_delta = projector.project_stress_delta(raw_delta)
                layer_deltas = {int(li): proj_delta for li in DEFAULT_TTS_LAYER_BAND}

            sample_delta = next(iter(layer_deltas.values())).detach().to(device="cpu", dtype=torch.float64)
            u64 = projector.U_lex.detach().to(device="cpu", dtype=torch.float64)
            lex_leak = float((sample_delta @ u64).norm().item()) / max(float(sample_delta.norm().item()), 1e-12)
            proj_info["projected"] = True
            proj_info["lexical_leakage_norm_ratio"] = round(lex_leak, 8)
            stats["word_stress_applications"] += 1

            tts = getattr(self.backend, "_tts", None)
            talker = getattr(getattr(tts, "model", None), "talker", None)
            layers = getattr(getattr(talker, "model", None), "layers", None)
            tokenizer = getattr(getattr(tts, "processor", None), "tokenizer", None)
            if layers is not None and tokenizer is not None:
                try:
                    text_start, _ = compute_qwen3_tts_text_prefix_len(
                        tts,
                        text=text,
                        speaker=self.backend.speaker,
                        language=self.backend.language,
                    )
                    focus_span = locate_focus_word_token_span(
                        tokenizer,
                        text=text,
                        focus_word=focus_word,
                        prefix_len=text_start,
                    )
                    proj_info["applied"] = True
                    proj_info["focus_span"] = list(focus_span)
                    self._last_word_stress = proj_info
                    return TargetedWordStressHookManager(
                        layers=layers,
                        layer_deltas=layer_deltas,
                        focus_span=focus_span,
                        gain=DEFAULT_INJECT_GAIN,
                    )
                except Exception as exc:
                    logger.debug("Word stress hook fallback for %r: %s", focus_word, exc)

            proj_info["applied"] = True
            self._last_word_stress = proj_info
            return nullcontext()

        self._last_word_stress = proj_info
        return nullcontext()

    def _slice_packets(self, pcm_24k: np.ndarray) -> Iterator[np.ndarray]:
        """Yield ``first_packet_frames`` then ``packet_frames`` sized 24 kHz chunks."""
        arr = np.ascontiguousarray(pcm_24k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        first_n = max(1, int(self.backend.first_packet_frames)) * FRAME_SAMPLES
        step_n = max(1, int(self.backend.packet_frames)) * FRAME_SAMPLES
        if arr.size <= first_n:
            yield arr
            return
        yield np.ascontiguousarray(arr[:first_n], dtype=np.float32)
        pos = first_n
        while pos < arr.size:
            yield np.ascontiguousarray(arr[pos : pos + step_n], dtype=np.float32)
            pos += step_n

    def synthesize_clause_pcm_24k(
        self,
        text: str,
        tone: str = "warm",
        rate: str = "normal",
        focus_word: str | None = None,
        stream_id: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Synthesize clause chunks at 24 kHz float32 with virtual prefix & nullspace word stress."""
        clauses = self.splitter.split(text, mode=self.mode)
        if not clauses:
            return

        stats = self._mode_stats()
        duck_gain = self._streams[stream_id].duck_gain if (stream_id and stream_id in self._streams) else 1.0
        active_prefix = self._active_virtual_prefix if self.mode == "platonic_lossless" else None
        t0 = time.perf_counter()
        first_chunk_emitted = False

        for clause in clauses:
            stats["tts_clauses_synthesized"] += 1
            raw_chunks: list[np.ndarray] = []
            with self._build_word_stress_context(clause, focus_word):
                self.backend.stream_clause_audio(
                    text=clause,
                    tone=tone,
                    rate=rate,
                    on_pcm_chunk=raw_chunks.append,
                    platonic_prefix_embeds=active_prefix,
                )

            for raw in raw_chunks:
                for pkt in self._slice_packets(raw):
                    if pkt.size == 0:
                        continue
                    if duck_gain != 1.0:
                        pkt = np.ascontiguousarray(np.clip(pkt * float(duck_gain), -1.0, 1.0), dtype=np.float32)
                    if not first_chunk_emitted:
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        stats["last_ttfa_ms"] = round(ttfa_ms, 3)
                        stats["_ttfa_sum_ms"] += ttfa_ms
                        stats["_ttfa_count"] += 1
                        stats["mean_ttfa_ms"] = round(stats["_ttfa_sum_ms"] / stats["_ttfa_count"], 3)
                        first_chunk_emitted = True
                    yield pkt

    def synthesize_clause_48k_stereo(
        self,
        text: str,
        tone: str = "warm",
        rate: str = "normal",
        focus_word: str | None = None,
        stream_id: str | None = None,
    ) -> Iterator[bytes]:
        """Synthesize and yield 48 kHz stereo signed-16 PCM chunks for Discord Gateway."""
        for chunk_24k in self.synthesize_clause_pcm_24k(
            text=text,
            tone=tone,
            rate=rate,
            focus_word=focus_word,
            stream_id=stream_id,
        ):
            out = pcm_24k_mono_f32_to_48k_stereo_s16(chunk_24k)
            if out:
                yield out

    def _ensure_sleep_weights(self) -> tuple[dict[int, Any], dict[int, Any]]:
        import torch

        if self._lm_weights_by_layer is not None and self._k_bg_by_layer is not None:
            return self._lm_weights_by_layer, self._k_bg_by_layer

        if self._lm_weights_by_layer is not None:
            layer_idx = next(iter(self._lm_weights_by_layer))
            d_ff = int(self._lm_weights_by_layer[layer_idx].shape[1])
            gen = torch.Generator(device="cpu").manual_seed(42)
            self._k_bg_by_layer = {
                int(li): torch.randn(int(w.shape[1]), 16, generator=gen, dtype=torch.float32) * 0.25
                for li, w in self._lm_weights_by_layer.items()
            }
            return self._lm_weights_by_layer, self._k_bg_by_layer

        d_out, d_ff = 64, 128
        gen = torch.Generator(device="cpu").manual_seed(42)
        self._lm_weights_by_layer = {
            28: torch.randn(d_out, d_ff, generator=gen, dtype=torch.float32) / float(np.sqrt(d_ff))
        }
        self._k_bg_by_layer = {
            28: torch.randn(d_ff, 16, generator=gen, dtype=torch.float32) * 0.25
        }
        return self._lm_weights_by_layer, self._k_bg_by_layer

    def _coerce_wake_episode(self, term: WakeEpisode | dict[str, Any] | str, idx: int) -> WakeEpisode:
        import torch

        if isinstance(term, WakeEpisode):
            return term

        weights, _ = self._ensure_sleep_weights()
        default_layer = next(iter(weights))
        d_out, d_ff = int(weights[default_layer].shape[0]), int(weights[default_layer].shape[1])

        if isinstance(term, str):
            raw_dict: dict[str, Any] = {"term": term}
        elif isinstance(term, dict):
            raw_dict = term
        else:
            raise TypeError(f"Unsupported sleep term type: {type(term).__name__}")

        tag = str(raw_dict.get("tag", "pronunciation")).lower()
        if tag not in VALID_EPISODE_TAGS:
            tag = "pronunciation"

        ep_id = str(
            raw_dict.get("episode_id")
            or raw_dict.get("term")
            or raw_dict.get("text")
            or f"hermes_term_{idx:04d}"
        )
        layer_idx = raw_dict.get("layer_idx")
        resolved_layer = None if layer_idx is None else int(layer_idx)
        target_layer = resolved_layer if resolved_layer in weights else default_layer
        l_out, l_ff = int(weights[target_layer].shape[0]), int(weights[target_layer].shape[1])

        if "k_edit" in raw_dict and "target_residual" in raw_dict:
            k_edit = torch.as_tensor(raw_dict["k_edit"], dtype=torch.float32)
            r_target = torch.as_tensor(raw_dict["target_residual"], dtype=torch.float32)
        else:
            label = f"{ep_id}:{raw_dict.get('pronunciation', '')}:{tag}"
            seed = int.from_bytes(hashlib.blake2b(label.encode("utf-8"), digest_size=8).digest(), "little")
            gen = torch.Generator(device="cpu").manual_seed(seed)
            k_edit = torch.randn(l_ff, generator=gen, dtype=torch.float32)
            k_edit = k_edit / k_edit.norm().clamp_min(1e-6)
            r_target = torch.randn(l_out, generator=gen, dtype=torch.float32) * 0.05

        return WakeEpisode(
            episode_id=ep_id,
            k_edit=k_edit,
            target_residual=r_target,
            tag=tag,
            layer_idx=resolved_layer,
        )

    def run_sleep_consolidation(
        self,
        terms: Sequence[WakeEpisode | dict[str, Any] | str] | None = None,
    ) -> dict[str, Any]:
        """Log ``terms`` into ``WakeSleepWoodburyConsolidator`` and run one Woodbury Sleep cycle."""
        weights, k_bg = self._ensure_sleep_weights()
        if terms:
            for idx, item in enumerate(terms):
                ep = self._coerce_wake_episode(item, idx)
                self.sleep_consolidator.log_wake_episode(ep)

        summary = self.sleep_consolidator.run_sleep_cycle(
            lm_weights_by_layer=weights,
            K_bg_by_layer=k_bg,
        )
        return summary

    def get_status(self) -> dict[str, Any]:
        """Return daemon health, active mode, chart availability, and A/B telemetry."""
        by_mode_clean: dict[str, Any] = {}
        for mode_name, raw_stats in self._telemetry.items():
            by_mode_clean[mode_name] = {
                k: v for k, v in raw_stats.items() if not k.startswith("_")
            }

        return {
            "status": "ok",
            "mode": self.mode,
            "mock": self.mock,
            "tap_ring": {
                "name": self.tap_ring_name,
                "attached": self.tap_ring is not None,
                "barge_epoch": int(self._last_tap_barge_epoch or 0),
                "last": dict(self._last_tap_telemetry),
            },
            "charts": {
                "slot_chart_loaded": self.slot_chart_loaded,
                "nullspace_loaded": self.nullspace_loaded,
                "ear_chart_loaded": self.whisper_ear.ear_chart_loaded,
            },
            "last_word_stress": self._last_word_stress,
            "sleep": {
                "cycle_idx": int(self.sleep_consolidator.cycle_idx),
                "pending_wake_episodes": len(self.sleep_consolidator.wake_buffer),
                "cumulative_rel_fro": float(self.sleep_consolidator._mean_cumulative_rel_fro()),
            },
            "backend_config": self.backend.get_runtime_config(),
            "telemetry": {
                "active_mode": self.mode,
                "by_mode": by_mode_clean,
            },
        }

    def close(self) -> None:
        """Release subscriber handles and local audio engines cleanly."""
        if self._owns_tap_ring and self.tap_ring is not None and hasattr(self.tap_ring, "close"):
            try:
                self.tap_ring.close(unlink=False)
            except TypeError:
                self.tap_ring.close()
        self.tap_ring = None

        if self._owns_whisper_ear:
            self.whisper_ear.close()
        if self._owns_backend:
            self.backend.close()


def register_daemon_routes(app: web.Application, daemon: ArcuateAudioDaemon) -> None:
    """Register Hermes Discord Gateway IPC endpoints onto an ``aiohttp`` application."""

    async def handle_status(request: web.Request) -> web.Response:
        del request
        return web.json_response(daemon.get_status())

    async def handle_get_mode(request: web.Request) -> web.Response:
        del request
        return web.json_response({"mode": daemon.mode})

    async def handle_set_mode(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        mode = payload.get("mode") if isinstance(payload, dict) else None
        if mode not in VALID_AB_MODES:
            return web.json_response(
                {"error": f"Invalid mode {mode!r}; expected one of {VALID_AB_MODES}"},
                status=400,
            )
        return web.json_response(daemon.set_mode(mode))

    async def handle_ear_ingest(request: web.Request) -> web.Response:
        if request.content_type == "application/octet-stream":
            stream_id = request.query.get("stream_id", "default")
            agent_speaking = request.query.get("agent_speaking", "0").lower() in ("1", "true", "yes")
            mock_text = request.query.get("mock_text")
            pcm_bytes = await request.read()
        else:
            try:
                payload = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)
            if not isinstance(payload, dict):
                return web.json_response({"error": "Expected JSON object"}, status=400)
            stream_id = str(payload.get("stream_id", "default"))
            agent_speaking = bool(payload.get("agent_speaking", False))
            mock_text = payload.get("mock_text")
            pcm_b64 = payload.get("pcm_48k_s16_b64") or payload.get("pcm_b64") or ""
            try:
                pcm_bytes = base64.b64decode(str(pcm_b64)) if pcm_b64 else b""
            except Exception:
                return web.json_response({"error": "Invalid base64 PCM payload"}, status=400)

        res = await asyncio.to_thread(
            daemon.process_incoming_48k_chunk,
            stream_id,
            pcm_bytes,
            agent_speaking,
            mock_text,
        )
        return web.json_response(res)

    async def handle_tts_stream(request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(payload, dict):
            return web.json_response({"error": "Expected JSON object"}, status=400)

        text = str(payload.get("text", "")).strip()
        if not text:
            return web.json_response({"error": "Missing non-empty 'text' field"}, status=400)

        tone = str(payload.get("tone", "warm"))
        rate = str(payload.get("rate", "normal"))
        focus_word = payload.get("focus_word")
        stream_id = payload.get("stream_id")
        fmt = str(payload.get("format", "pcm_48k_stereo_s16")).lower()
        consume_tap = bool(payload.get("consume_tap", True))

        tap_info = (
            await asyncio.to_thread(daemon.consume_latest_strata_tap)
            if consume_tap
            else daemon._last_tap_telemetry
        )

        is_24k = fmt in ("pcm_24k_f32", "24k", "float32")
        headers = {
            "X-Arcuate-Mode": daemon.mode,
            "X-Arcuate-Sample-Rate": str(SAMPLE_RATE_24K if is_24k else SAMPLE_RATE_48K),
            "X-Arcuate-Channels": "1" if is_24k else "2",
            "X-Arcuate-Tap-Frames": str(tap_info.get("tap_frames_read", 0)),
            "X-Arcuate-Velocity-Pivot": "1" if tap_info.get("velocity_pivot") else "0",
        }
        resp = web.StreamResponse(
            status=200,
            headers=headers,
            reason="OK",
        )
        resp.content_type = "application/octet-stream"
        await resp.prepare(request)

        def _collect_chunks() -> list[bytes]:
            if is_24k:
                return [
                    np.ascontiguousarray(c, dtype="<f4").tobytes()
                    for c in daemon.synthesize_clause_pcm_24k(
                        text=text,
                        tone=tone,
                        rate=rate,
                        focus_word=focus_word,
                        stream_id=stream_id,
                    )
                ]
            return list(
                daemon.synthesize_clause_48k_stereo(
                    text=text,
                    tone=tone,
                    rate=rate,
                    focus_word=focus_word,
                    stream_id=stream_id,
                )
            )

        chunks = await asyncio.to_thread(_collect_chunks)
        for chunk in chunks:
            await resp.write(chunk)
        await resp.write_eof()
        return resp

    async def handle_sleep_consolidate(request: web.Request) -> web.Response:
        terms: list[Any] = []
        if request.can_read_body:
            raw = await request.read()
            if raw.strip():
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except Exception:
                    return web.json_response({"error": "Invalid JSON body"}, status=400)
                if isinstance(payload, list):
                    terms = payload
                elif isinstance(payload, dict):
                    raw_terms = payload.get("terms", [])
                    if not isinstance(raw_terms, list):
                        return web.json_response({"error": "'terms' must be a list"}, status=400)
                    terms = raw_terms
                else:
                    return web.json_response({"error": "Expected JSON object or list"}, status=400)

        summary = await asyncio.to_thread(daemon.run_sleep_consolidation, terms)
        return web.json_response(summary)

    app.router.add_get("/api/daemon/status", handle_status)
    app.router.add_get("/api/daemon/mode", handle_get_mode)
    app.router.add_post("/api/daemon/mode", handle_set_mode)
    app.router.add_post("/api/ear/ingest", handle_ear_ingest)
    app.router.add_post("/api/tts/stream", handle_tts_stream)
    app.router.add_post("/api/sleep/consolidate", handle_sleep_consolidate)


__all__ = [
    "ABBridgeMode",
    "ArcuateAudioDaemon",
    "DEFAULT_EAR_CHART_PATH",
    "DEFAULT_NULLSPACE_STRESS_PATH",
    "DEFAULT_SLOT_CHART_PATH",
    "DEFAULT_TAP_RING_NAME",
    "MockTurnEars",
    "StreamingBimodalSplitter",
    "VALID_AB_MODES",
    "WhisperEarEngine",
    "pcm_24k_mono_f32_to_48k_stereo_s16",
    "pcm_48k_stereo_s16_to_16k_mono_f32",
    "register_daemon_routes",
]
