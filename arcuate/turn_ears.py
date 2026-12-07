"""Turn-Ears: CPU streaming turn-taking/barge-in detector (turn-1-mini v2) and GPU-1 Whisper ASR evaluator."""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any

import numpy as np


def _enforce_gpu_guard() -> None:
    """Enforce GPU 1 isolation and CPU thread bounds before importing torch or whisper."""
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        from arcuate import gpu_guard  # type: ignore[import-not-found]
    except ImportError:
        return
    for fn_name in ("enforce", "enforce_gpu1", "configure"):
        fn = getattr(gpu_guard, fn_name, None)
        if callable(fn):
            fn()
            break


_enforce_gpu_guard()

_CACHED_TURN_WEIGHTS_PATH: Path | None = None


def _resolve_turn_weights_path(repo_id: str, filename: str, explicit_path: str | Path | None) -> Path:
    """Resolve Turn-1-Mini weights from local cache first so WS connects incur zero HTTP latency."""
    global _CACHED_TURN_WEIGHTS_PATH
    if explicit_path is not None:
        return Path(explicit_path)
    if _CACHED_TURN_WEIGHTS_PATH is not None and _CACHED_TURN_WEIGHTS_PATH.is_file():
        return _CACHED_TURN_WEIGHTS_PATH
    from huggingface_hub import hf_hub_download

    try:
        resolved = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True))
    except Exception:
        resolved = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    _CACHED_TURN_WEIGHTS_PATH = resolved
    return resolved


class TurnEars:
    """Streaming CPU turn-taking and barge-in detector backed by p99lab/turn-1-mini v2."""

    SAMPLE_RATE: int = 16000
    STEP_SAMPLES: int = 2560  # 160 ms per streaming step (8 x 20 ms output frames)

    def __init__(
        self,
        repo_id: str = "p99lab/turn-1-mini",
        filename: str = "turn-1-mini-v2.safetensors",
        weights_path: str | Path | None = None,
        lowpass: bool = True,
        num_threads: int = 4,
        readout: float | None = None,
    ) -> None:
        """Load turn-1-mini v2 strictly on CPU and warm up the streaming graph."""
        _enforce_gpu_guard()
        import torch
        from p99turn import Turn1MiniV2
        from p99turn.mini2 import STEP

        self.STEP_SAMPLES = int(STEP)
        if torch.get_num_threads() != num_threads:
            torch.set_num_threads(num_threads)

        resolved = _resolve_turn_weights_path(repo_id=repo_id, filename=filename, explicit_path=weights_path)
        self.weights_path = resolved
        self._model = Turn1MiniV2(weights=str(resolved), device="cpu")
        self._stream = self._model.stream(n_channels=1, lowpass=lowpass, readout=readout)
        self._last_vad = 0.0
        self._last_eot = 0.0
        self._last_int = 0.0

        # Warm up PyTorch CPU kernels once so live streaming steps stay <10 ms.
        self._stream.push([np.zeros(self.STEP_SAMPLES, dtype=np.float32)])
        self.reset()

    def reset(self) -> None:
        """Reset streaming attention/filter caches and cached output probabilities."""
        self._stream.reset()
        self._last_vad = 0.0
        self._last_eot = 0.0
        self._last_int = 0.0

    def _prepare_rest_activity(
        self, rest_activity: np.ndarray | float | None, n_samples: int
    ) -> np.ndarray | None:
        """Normalize scalar or per-frame rest_activity to the length expected by GroupStream.push."""
        if rest_activity is None:
            return None
        pending_len = len(self._stream.ch[0].pending)
        n_steps = (pending_len + n_samples) // self.STEP_SAMPLES
        if n_steps <= 0:
            return None
        if np.ndim(rest_activity) == 0:
            return np.full(8 * n_steps, float(rest_activity), dtype=np.float32)
        return np.asarray(rest_activity, dtype=np.float32).reshape(-1)

    def step_16k(
        self,
        pcm_16k_f32: np.ndarray,
        rest_activity: np.ndarray | float | None = None,
    ) -> dict[str, float]:
        """Push 16 kHz mono float32 audio through turn-1-mini v2 and return latest probabilities."""
        audio = np.ascontiguousarray(np.asarray(pcm_16k_f32, dtype=np.float32).reshape(-1))
        ra = self._prepare_rest_activity(rest_activity, len(audio))

        t0 = time.perf_counter()
        out = self._stream.push([audio], rest_activity=ra)
        step_ms = (time.perf_counter() - t0) * 1000.0

        eot_arr = out["eot"][0]
        if len(eot_arr) > 0:
            self._last_vad = float(np.clip(out["vad"][0][-1], 0.0, 1.0))
            self._last_eot = float(np.clip(eot_arr[-1], 0.0, 1.0))
            self._last_int = float(np.clip(np.max(out["int"][0]), 0.0, 1.0))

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
        """Step 16 kHz audio and return (is_barge_in, int_probability)."""
        res = self.step_16k(pcm_16k_f32, rest_activity=rest_activity)
        int_prob = res["int"]
        return (bool(int_prob >= int_threshold), float(int_prob))


class WhisperEvaluator:
    """GPU-1 Whisper ASR evaluator for transcribing generated benchmark WAV files."""

    TARGET_SR: int = 16000

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        fp16: bool | None = None,
    ) -> None:
        """Load Whisper (turbo/large-v3-turbo if available, else base.en) onto GPU 1."""
        _enforce_gpu_guard()
        import torch
        import whisper

        self._torch = torch
        cuda_ok = torch.cuda.is_available()
        if device is None:
            device = "cuda:0" if cuda_ok else "cpu"
        if device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
            raise RuntimeError("CUDA_VISIBLE_DEVICES must be set to '1' before loading Whisper on GPU.")

        self.device = device
        self.fp16 = bool(device.startswith("cuda")) if fp16 is None else fp16

        candidates = [model_name] if model_name is not None else ["turbo", "large-v3-turbo", "base.en", "base"]
        last_err: Exception | None = None
        self._model = None
        self.model_name = ""
        for name in candidates:
            try:
                self._model = whisper.load_model(name, device=self.device)
                self.model_name = name
                break
            except Exception as exc:  # pragma: no cover - fallback only on offline/missing model
                last_err = exc
        if self._model is None:
            raise RuntimeError(f"Failed to load any Whisper model from {candidates}: {last_err}")

    def _load_audio_16k(self, wav_path: str | Path) -> np.ndarray:
        """Load WAV via soundfile and resample to 16 kHz mono float32 without ffmpeg."""
        from math import gcd
        import soundfile as sf
        from scipy.signal import resample_poly

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)
        if int(sr) != self.TARGET_SR:
            g = gcd(int(sr), self.TARGET_SR)
            audio = resample_poly(audio, self.TARGET_SR // g, int(sr) // g).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)

    def transcribe(
        self,
        wav_path: str | Path,
        language: str = "en",
        initial_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Transcribe an audio file and return text, detected language, and segments."""
        if self._model is None:
            raise RuntimeError("WhisperEvaluator has been closed.")
        audio_16k = self._load_audio_16k(wav_path)
        result = self._model.transcribe(
            audio_16k,
            language=language,
            fp16=self.fp16,
            initial_prompt=initial_prompt,
        )
        return {
            "text": str(result.get("text", "")).strip(),
            "language": str(result.get("language", language)),
            "segments": list(result.get("segments", [])),
        }

    def transcribe_text(self, wav_path: str | Path, language: str = "en") -> str:
        """Transcribe an audio file and return only the stripped transcript string."""
        return self.transcribe(wav_path, language=language)["text"]

    def close(self) -> None:
        """Unload Whisper model weights and release CUDA VRAM."""
        if getattr(self, "_model", None) is not None:
            del self._model
            self._model = None
        gc.collect()
        if hasattr(self, "_torch") and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
            if hasattr(self._torch.cuda, "ipc_collect"):
                self._torch.cuda.ipc_collect()

    def __enter__(self) -> "WhisperEvaluator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
