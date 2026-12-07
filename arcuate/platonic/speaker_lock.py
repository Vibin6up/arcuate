"""Target-speaker voiceprint lock (ShadowMe-style) & persistent user profile store."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

DEFAULT_USER_PROFILE_PATH = Path.home() / ".arcuate" / "user_profile.pt"


def _spectral_speaker_signature(pcm_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Fast 32-D log-mel-like speaker signature fallback when GPU WavLM is unloaded/mocked."""
    arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
    if arr.size < 320:
        out = np.zeros(32, dtype=np.float32)
        out[0] = 1.0
        return out
    win = np.hanning(min(512, arr.size))
    hop = max(128, win.size // 2)
    frames = [
        np.abs(np.fft.rfft(arr[i : i + win.size] * win, n=512))[:128]
        for i in range(0, max(1, arr.size - win.size + 1), hop)
    ]
    mag = np.mean(frames, axis=0) if frames else np.abs(np.fft.rfft(arr[:512], n=512))[:128]
    bins = np.log1p(mag.reshape(32, 4).mean(axis=1)).astype(np.float32)
    # Include coarse pitch harmonic anchor in lowest bands
    norm = float(np.linalg.norm(bins))
    if norm > 1e-8:
        bins = bins / norm
    return np.ascontiguousarray(bins, dtype=np.float32)


class TargetSpeakerLock:
    """Enrolled target-speaker voiceprint gate rejecting TV/bystander speech.

    Uses ``WavLM-base-plus`` early acoustic layers (layers 1-3 mean pooled) when a
    GPU ``WavLMFeatureExtractor`` is attached (~1.5 ms, 0 extra VRAM), falling back
    to deterministic spectral voiceprints in CPU mock/unit-test environments.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.62,
        wavlm_extractor: Any = None,
    ) -> None:
        self.similarity_threshold = float(similarity_threshold)
        self.wavlm_extractor = wavlm_extractor
        self.enabled: bool = False
        self.enrolled: bool = False
        self._centroid_wavlm: np.ndarray | None = None
        self._centroid_spectral: np.ndarray | None = None
        self.enroll_count: int = 0
        self.last_similarity: float = 1.0
        self.rejected_count: int = 0

    def _extract_vec(self, pcm_16k: np.ndarray, *, sr: int = 16000) -> tuple[np.ndarray | None, np.ndarray]:
        spec = _spectral_speaker_signature(pcm_16k, sr=sr)
        wavlm_vec: np.ndarray | None = None
        if self.wavlm_extractor is not None:
            try:
                wavlm_vec = self._extract_wavlm_speaker_vec(pcm_16k, sr=sr)
            except Exception as exc:
                logger.debug("WavLM speaker extraction skipped: %s", exc)
        return wavlm_vec, spec

    @torch.inference_mode()
    def _extract_wavlm_speaker_vec(self, pcm_16k: np.ndarray, sr: int = 16000) -> np.ndarray:
        """Pool early transformer layers (1..3) carrying strong speaker timbre identity."""
        ext = self.wavlm_extractor
        ext._ensure_loaded()
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if int(sr) != 16000:
            from math import gcd
            from scipy.signal import resample_poly

            g = gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        if arr.size < 800:
            arr = np.pad(arr, (0, 800 - arr.size))
        peak = float(np.max(np.abs(arr)))
        if peak > 1e-6:
            arr = arr / peak
        x = torch.from_numpy(arr).to(device=ext.device, dtype=torch.float32).unsqueeze(0)
        outputs = ext._model(x, output_hidden_states=True)
        hs = outputs.hidden_states
        # Average layers 1, 2, 3 (speaker timbre > phonetic content)
        selected = torch.stack([hs[i][0] for i in (1, 2, 3) if i < len(hs)], dim=0).mean(dim=0)
        # Focus on active higher-energy frames
        norms = selected.norm(dim=-1)
        k = max(1, min(selected.shape[0], int(round(selected.shape[0] * 0.6))))
        top_idx = torch.topk(norms, k=k).indices
        pooled = selected[top_idx].mean(dim=0)
        pooled = F.normalize(pooled, dim=0)
        return pooled.detach().float().cpu().numpy().astype(np.float32)

    def enroll(self, pcm_16k: np.ndarray, *, sr: int = 16000, enable: bool = True) -> dict[str, Any]:
        """Enroll or refine target-speaker centroid from clean user audio."""
        wavlm_vec, spec_vec = self._extract_vec(pcm_16k, sr=sr)
        if wavlm_vec is not None:
            if self._centroid_wavlm is None:
                self._centroid_wavlm = wavlm_vec
            else:
                blended = 0.7 * self._centroid_wavlm + 0.3 * wavlm_vec
                self._centroid_wavlm = blended / max(float(np.linalg.norm(blended)), 1e-8)
        if self._centroid_spectral is None:
            self._centroid_spectral = spec_vec
        else:
            blended_s = 0.7 * self._centroid_spectral + 0.3 * spec_vec
            self._centroid_spectral = blended_s / max(float(np.linalg.norm(blended_s)), 1e-8)

        self.enroll_count += 1
        self.enrolled = True
        if enable:
            self.enabled = True
        return self.status()

    def verify(self, pcm_16k: np.ndarray, *, sr: int = 16000) -> tuple[bool, float]:
        """Return ``(accepted, cosine_similarity)`` for incoming speech segment."""
        if not self.enabled or not self.enrolled:
            self.last_similarity = 1.0
            return True, 1.0
        t0 = time.perf_counter()
        wavlm_vec, spec_vec = self._extract_vec(pcm_16k, sr=sr)
        if wavlm_vec is not None and self._centroid_wavlm is not None:
            sim = float(np.dot(wavlm_vec, self._centroid_wavlm))
        elif self._centroid_spectral is not None:
            sim = float(np.dot(spec_vec, self._centroid_spectral))
        else:
            sim = 1.0
        self.last_similarity = sim
        accepted = bool(sim >= self.similarity_threshold)
        if not accepted:
            self.rejected_count += 1
        _ = (time.perf_counter() - t0) * 1000.0
        return accepted, sim

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "enrolled": bool(self.enrolled),
            "threshold": float(self.similarity_threshold),
            "enroll_count": int(self.enroll_count),
            "last_similarity": round(float(self.last_similarity), 4),
            "rejected_count": int(self.rejected_count),
            "has_wavlm_centroid": bool(self._centroid_wavlm is not None),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "enrolled": bool(self.enrolled),
            "similarity_threshold": float(self.similarity_threshold),
            "enroll_count": int(self.enroll_count),
            "centroid_wavlm": self._centroid_wavlm,
            "centroid_spectral": self._centroid_spectral,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.enabled = bool(state.get("enabled", False))
        self.enrolled = bool(state.get("enrolled", False))
        self.similarity_threshold = float(state.get("similarity_threshold", self.similarity_threshold))
        self.enroll_count = int(state.get("enroll_count", 0))
        if state.get("centroid_wavlm") is not None:
            self._centroid_wavlm = np.asarray(state["centroid_wavlm"], dtype=np.float32)
        if state.get("centroid_spectral") is not None:
            self._centroid_spectral = np.asarray(state["centroid_spectral"], dtype=np.float32)


def save_user_profile(
    profile_path: str | Path | None = None,
    *,
    speaker_lock: TargetSpeakerLock | None = None,
    ear_calibrator_state: dict[str, Any] | None = None,
    active_voice_id: str | None = None,
    engine_mode: str | None = None,
    effort_mode: str | None = None,
) -> Path:
    """Persist voice calibration, speaker lock, and preferred voice/effort state cleanly."""
    path = Path(profile_path) if profile_path is not None else DEFAULT_USER_PROFILE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "active_voice_id": active_voice_id,
        "engine_mode": engine_mode,
        "effort_mode": effort_mode,
        "speaker_lock": speaker_lock.state_dict() if speaker_lock is not None else None,
        "ear_calibrator": ear_calibrator_state,
    }
    torch.save(payload, path)
    return path


def load_user_profile(profile_path: str | Path | None = None) -> dict[str, Any] | None:
    """Load persisted user profile if present on disk."""
    path = Path(profile_path) if profile_path is not None else DEFAULT_USER_PROFILE_PATH
    if not path.is_file():
        return None
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        return loaded if isinstance(loaded, dict) else None
    except Exception as exc:
        logger.warning("Failed loading user profile %s: %s", path, exc)
        return None
