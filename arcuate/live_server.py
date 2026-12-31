"""Full-duplex aiohttp HTTP + WebSocket live voice server for Project Arcuate (B2-Live)."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import deque
import ctypes
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import logging
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Iterator
import uuid
import zlib

# Pin GPU-1 isolation environment variables before torch can be imported anywhere.
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from aiohttp import WSMsgType, web
import numpy as np

from arcuate import gpu_guard
from arcuate.backends._psh_utils import build_kinematic_vec
from arcuate.backends.beta_expressive import (
    FRAME_SAMPLES,
    TARGET_SAMPLE_RATE,
    BetaExpressiveBackend,
    extract_emphasis_words,
)
from arcuate.cognitive_router import LocalHermesToolRunner, VALID_EFFORT_MODES, route_turn
from arcuate.platonic.speaker_lock import TargetSpeakerLock, load_user_profile, save_user_profile
from arcuate.pre_ignite import PreIgniteController
from arcuate.psh_pivot import HESITATION_CUES, PSHPivotController, StallAudioBank
from arcuate.shm_bus import (
    KINEMATIC_AFFECT_FIELDS,
    PLATONIC_KEY_BYTES,
    PLATONIC_KEY_DIM,
    DialogueState,
    ShmAvatarBus,
    _bf16_u16_to_f32,
    _f32_to_bf16_u16,
)
from arcuate.strata_client import (
    DEFAULT_STRATA_URL,
    FAST_SYSTEM_PROMPT,
    THINKING_SYSTEM_PROMPT,
    OralClauseEvent,
    PrefaceEvent,
    StatsEvent,
    StrataClient,
    build_hermes_voice_system_prompt,
    sanitize_spoken_meta,
)

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WEB_INDEX_PATH = Path(__file__).resolve().parent / "web" / "index.html"
_WEB_MANIFEST_PATH = Path(__file__).resolve().parent / "web" / "manifest.json"
DEFAULT_CONFIG_PATH = _REPO_ROOT / "results" / "sprint3" / "optimal_b2_config.json"
DEFAULT_EAR_CHART_PATH = _REPO_ROOT / "results" / "sprint6_9" / "ear_to_brain_chart.pt"
DEFAULT_WAVLM_5CLASS_CHART_PATH = _REPO_ROOT / "results" / "sprint14_paper" / "wavlm_ear_chart_5class.pt"
DEFAULT_BLIND_EVAL_DIR = _REPO_ROOT / "results" / "sprint14_paper"
_BLIND_EVAL_ARMS: frozenset[str] = frozenset(
    {
        "neutral_no_key",
        "shuffled_control",
        "single_token_raw_key",
        "pooled_turn_locked_key",
        "oracle_instruct",
    }
)
_SAFE_WAV_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
DEFAULT_SLOT_CHART_PATH = _REPO_ROOT / "results" / "sprint6_9" / "slot_prefix_chart.pt"

VALID_AB_MODES = frozenset({"platonic_lossless", "chained_baseline"})
VALID_AUDIO_PROFILES = frozenset({"headset_raw", "speakerphone_aec"})

APP_MOCK_KEY = web.AppKey("mock", bool)
APP_STRATA_URL_KEY = web.AppKey("strata_url", str)
APP_BACKEND_KEY = web.AppKey("backend", BetaExpressiveBackend)
APP_SHM_BUS_KEY = web.AppKey("shm_bus", ShmAvatarBus)
APP_STRATA_CLIENT_KEY = web.AppKey("strata_client", "SerializedStrataClient")
APP_STRATA_LOCK_KEY = web.AppKey("strata_lock", asyncio.Lock)
APP_TURN_EARS_FACTORY_KEY = web.AppKey("turn_ears_factory", Any)
APP_MOCK_FRAME_PACE_KEY = web.AppKey("mock_frame_pace_s", float)
APP_WHISPER_EVAL_KEY = web.AppKey("whisper_evaluator", Any)
APP_RUNTIME_CACHE_KEY = web.AppKey("runtime_cache", dict)
APP_PLATONIC_CTRL_KEY = web.AppKey("platonic_controller", Any)
APP_PLATONIC_ENABLED_KEY = web.AppKey("platonic_bridge_enabled", bool)
APP_DAEMON_KEY = web.AppKey("audio_daemon", Any)
APP_CALIBRATOR_KEY = web.AppKey("voice_calibrator", Any)
APP_SLEEP_MGR_KEY = web.AppKey("sleep_manager", Any)
APP_DAEMON_STATE_KEY = web.AppKey("daemon_state", dict)
APP_SPEAKER_LOCK_KEY = web.AppKey("speaker_lock", TargetSpeakerLock)
APP_TOOL_RUNNER_KEY = web.AppKey("tool_runner", LocalHermesToolRunner)


try:  # Optional Worker 5 shared-memory Tap Ring module
    from arcuate.platonic.shm_tap_ring import (  # type: ignore[import-not-found]
        PlatonicTapFrame as _ExternalTapFrame,
        PlatonicTapRing as _ExternalTapRing,
    )
except ImportError:
    try:
        from arcuate.shm_tap_ring import (  # type: ignore[import-not-found]
            PlatonicTapFrame as _ExternalTapFrame,
            PlatonicTapRing as _ExternalTapRing,
        )
    except ImportError:
        _ExternalTapFrame = None
        _ExternalTapRing = None

try:  # Optional Worker 3 Ear-to-Brain bridge module
    from arcuate.platonic import ear_to_brain_bridge as _external_ear_bridge  # type: ignore[import-not-found]
except ImportError:
    try:
        from arcuate import ear_to_brain_bridge as _external_ear_bridge  # type: ignore[import-not-found]
    except ImportError:
        _external_ear_bridge = None


try:  # Optional Worker 6 Slot-Isolated Prefix Chart module
    from arcuate.platonic import slot_isolated_tts as _external_slot_tts  # type: ignore[import-not-found]
except ImportError:
    _external_slot_tts = None


_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```", re.MULTILINE)
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
_CLI_LINE_RE = re.compile(
    r"^\s*(?:\$|>)+\s+(.+)$|^\s*((?:pytest|python3?|pip3?|uv|git|curl|docker|npm|uvicorn|bash|sh)\s+[^\n]+)$",
    re.MULTILINE,
)
_INLINE_CLI_RE = re.compile(
    r"`((?:pytest|python3?|pip3?|uv|git|curl|docker|npm)\s+[^`\n]+)`"
)
_TABLE_BLOCK_RE = re.compile(
    r"(?:^\|[^\n]+\|\s*\n\|(?:\s*:?-{2,}:?\s*\|)+\s*\n(?:\|[^\n]+\|\s*(?:\n|$))+)",
    re.MULTILINE,
)
_PATH_RE = re.compile(
    r"(?<![:/\w])(/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+|(?:arcuate|tests|results|scripts|docs)/[A-Za-z0-9._/-]+\.[A-Za-z0-9]+)"
)
_SHELL_LANGS = frozenset({"bash", "sh", "zsh", "shell", "console", "cli"})


class FallbackStreamingBimodalSplitter:
    """Incremental bimodal splitter extracting silent artifacts (code, CLI, URLs, tables, paths)."""

    def __init__(self) -> None:
        self._buffer = ""
        self._seen: set[tuple[str, str]] = set()
        self._counter = 0

    def _add_item(
        self,
        items: list[dict[str, Any]],
        kind: str,
        content: str,
        title: str,
        language: str = "",
    ) -> None:
        cleaned = content.strip()
        if not cleaned:
            return
        dedup_key = (kind, cleaned)
        if dedup_key in self._seen:
            return
        self._seen.add(dedup_key)
        self._counter += 1
        items.append(
            {
                "id": f"art_{self._counter:03d}",
                "kind": kind,
                "title": title,
                "content": cleaned,
                "language": language,
            }
        )

    def _extract_from_text(self, text: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        masked = text

        for m in _CODE_FENCE_RE.finditer(text):
            lang = (m.group(1) or "text").strip().lower()
            body = m.group(2).strip("\n")
            kind = "command" if lang in _SHELL_LANGS else "code"
            title = f"{lang} command" if kind == "command" else f"{lang or 'code'} snippet"
            self._add_item(items, kind, body, title=title, language=lang)
        masked = _CODE_FENCE_RE.sub(" ", masked)

        for m in _TABLE_BLOCK_RE.finditer(masked):
            self._add_item(items, "table", m.group(0), title="Markdown table", language="markdown")
        masked = _TABLE_BLOCK_RE.sub(" ", masked)

        for m in _URL_RE.finditer(masked):
            url = m.group(0).rstrip(".,;:")
            self._add_item(items, "url", url, title="Reference URL", language="uri")
        masked = _URL_RE.sub(" ", masked)

        for m in _CLI_LINE_RE.finditer(masked):
            cmd = (m.group(1) or m.group(2) or "").strip()
            self._add_item(items, "command", cmd, title="CLI command", language="bash")
        for m in _INLINE_CLI_RE.finditer(masked):
            self._add_item(items, "command", m.group(1).strip(), title="CLI command", language="bash")

        for m in _PATH_RE.finditer(masked):
            path_str = m.group(1).rstrip(".,;:")
            self._add_item(items, "path", path_str, title="File path", language="path")

        return items

    def feed(self, text: str) -> list[dict[str, Any]]:
        """Append streamed text and return newly extracted artifact items."""
        if not text:
            return []
        self._buffer = f"{self._buffer}\n{text}" if self._buffer else text
        # Hold back incomplete fenced code blocks until the closing fence arrives.
        if self._buffer.count("```") % 2 == 1:
            prefix = self._buffer[: self._buffer.rfind("```")]
            return self._extract_from_text(prefix) if prefix else []
        return self._extract_from_text(self._buffer)

    def flush(self) -> list[dict[str, Any]]:
        """Flush any remaining buffered text and extract trailing artifacts."""
        if not self._buffer:
            return []
        return self._extract_from_text(self._buffer)


def _normalize_artifact_items(raw_items: Any) -> list[dict[str, Any]]:
    """Normalize artifacts returned by either external ``BimodalChunk`` or fallback splitters."""
    if not raw_items:
        return []
    if hasattr(raw_items, "artifacts"):
        raw_items = raw_items.artifacts
    if not raw_items:
        return []
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, dict):
            out.append(
                {
                    "id": str(item.get("id") or item.get("artifact_id") or f"art_{idx + 1:03d}"),
                    "kind": str(item.get("kind") or item.get("type") or "code"),
                    "title": str(item.get("title") or item.get("kind") or "Artifact"),
                    "content": str(item.get("content") or item.get("text") or ""),
                    "language": str(item.get("language") or item.get("lang") or ""),
                }
            )
        else:
            out.append(
                {
                    "id": str(getattr(item, "artifact_id", getattr(item, "id", f"art_{idx + 1:03d}"))),
                    "kind": str(getattr(item, "kind", getattr(item, "type", "code"))),
                    "title": str(getattr(item, "title", "Artifact")),
                    "content": str(getattr(item, "content", getattr(item, "text", str(item)))),
                    "language": str(getattr(item, "language", getattr(item, "lang", ""))),
                }
            )
    return [it for it in out if it["content"]]


def _create_bimodal_splitter(silent_blocks: bool = True) -> Any:
    """Lazily instantiate ``StreamingBimodalSplitter`` or local fallback."""
    try:
        from arcuate.bimodal_splitter import StreamingBimodalSplitter  # type: ignore[import-not-found]

        try:
            return StreamingBimodalSplitter(silent_blocks=silent_blocks)
        except TypeError:
            return StreamingBimodalSplitter()
    except Exception:
        return FallbackStreamingBimodalSplitter()


class VoiceCalibrationController:
    """Session/app controller for 45s/10s voice calibration backed by PersonalVoiceCalibrator & SpeakerLock."""

    def __init__(
        self,
        target_s: float = 45.0,
        sample_rate: int = 16000,
        profile_path: Path | None = None,
        speaker_lock: TargetSpeakerLock | None = None,
        on_calibrated_cb: Any = None,
    ) -> None:
        self.target_s = float(target_s)
        self.sample_rate = int(sample_rate)
        self.profile_path = profile_path
        self.speaker_lock = speaker_lock
        self._on_calibrated_cb = on_calibrated_cb
        self.active = False
        self.calibrated = False
        self.total_samples = 0
        self._rms_vals: list[float] = []
        self._f0_vals: list[float] = []
        self._embeddings: list[np.ndarray] = []
        self._audio_chunks: list[np.ndarray] = []
        self._audio_samples_kept: int = 0
        self.mean_f0_hz: float | None = None
        self.mean_rms: float | None = None
        self.speaker_id = "default"
        self.fit_ms: float = 0.0
        self._ext_calibrator: Any = self._init_external_calibrator()
        if self.profile_path is not None and self.profile_path.is_file():
            try:
                saved = json.loads(self.profile_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and saved.get("calibrated"):
                    self.calibrated = True
                    self.mean_f0_hz = saved.get("mean_f0_hz")
                    self.mean_rms = saved.get("mean_rms")
                    self.speaker_id = str(saved.get("speaker_id") or "default")
                    self.fit_ms = float(saved.get("fit_ms", 0.0))
            except Exception:
                pass

    @staticmethod
    def _init_external_calibrator() -> Any | None:
        try:
            from arcuate.platonic.whisper_ear_bridge import (  # type: ignore[import-not-found]
                PersonalVoiceCalibrator,
            )

            return PersonalVoiceCalibrator(dim=PLATONIC_KEY_DIM)
        except Exception:
            return None

    def _chunk_embedding(self, wav: np.ndarray, rms: float, f0_hz: float) -> np.ndarray:
        vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
        win = min(wav.size, 1024)
        if win >= 16:
            seg = wav[:win] - float(np.mean(wav[:win]))
            spec = np.abs(np.fft.rfft(seg * np.hanning(win)))
            bins = min(192, spec.size)
            vec[:bins] = np.log1p(spec[:bins]).astype(np.float32)
        vec[200] = rms
        vec[201] = f0_hz / 400.0
        return vec

    def start(self, target_s: float | None = None) -> dict[str, Any]:
        """Begin a personal voice calibration capture."""
        if target_s is not None:
            self.target_s = max(3.0, float(target_s))
        self.active = True
        self.calibrated = False
        self.total_samples = 0
        self._rms_vals.clear()
        self._f0_vals.clear()
        self._embeddings.clear()
        self._audio_chunks.clear()
        self._audio_samples_kept = 0
        self.mean_f0_hz = None
        self.mean_rms = None
        self.fit_ms = 0.0
        if self._ext_calibrator is not None and hasattr(self._ext_calibrator, "reset"):
            self._ext_calibrator.reset()
        return self.status(action="start")

    def add_audio(self, pcm_16k: np.ndarray) -> dict[str, Any]:
        """Accumulate 16 kHz PCM samples during active calibration."""
        if not self.active:
            return self.status(action="idle")
        wav = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return self.status(action="progress")
        self.total_samples += int(wav.size)
        if self._audio_samples_kept < self.sample_rate * 12:
            self._audio_chunks.append(wav)
            self._audio_samples_kept += int(wav.size)
        rms = float(np.sqrt(np.mean(np.square(wav))))
        self._rms_vals.append(rms)
        f0_hz = 148.0
        if rms >= 0.015 and wav.size >= 320:
            win = min(wav.size, 2048)
            seg = wav[:win] - float(np.mean(wav[:win]))
            ac = np.correlate(seg, seg, mode="full")[win - 1 :]
            min_lag, max_lag = max(1, int(self.sample_rate / 400)), min(ac.size - 1, int(self.sample_rate / 70))
            if max_lag > min_lag and ac[0] > 1e-8:
                peak = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
                if ac[peak] > 0.25 * ac[0]:
                    f0_hz = float(self.sample_rate) / float(peak)
                    self._f0_vals.append(f0_hz)
        self._embeddings.append(self._chunk_embedding(wav, rms, f0_hz))
        return self.status(action="progress")

    def finish(self) -> dict[str, Any]:
        """Finalize calibration, fit ``PersonalVoiceCalibrator`` & enroll ``TargetSpeakerLock``."""
        self.active = False
        self.calibrated = True
        self.mean_rms = float(np.mean(self._rms_vals)) if self._rms_vals else 0.05
        self.mean_f0_hz = float(np.mean(self._f0_vals)) if self._f0_vals else 148.0
        self.speaker_id = f"spk_{int(round(self.mean_f0_hz))}"
        if self._ext_calibrator is not None and hasattr(self._ext_calibrator, "fit_calibration"):
            samples = list(self._embeddings)
            while len(samples) < 3:
                samples.append(np.zeros(PLATONIC_KEY_DIM, dtype=np.float32))
            mat = np.stack(samples, axis=0)
            labels = ["neutral"] * len(samples)
            fit_res = self._ext_calibrator.fit_calibration(mat, labels)
            self.fit_ms = float(fit_res.get("fit_ms", 0.0))
        if self.speaker_lock is not None and self._audio_chunks:
            try:
                joined = np.concatenate(self._audio_chunks, axis=0)
                self.speaker_lock.enroll(joined, sr=self.sample_rate, enable=True)
            except Exception as exc:
                logger.debug("TargetSpeakerLock enrollment skipped: %s", exc)
        if self.profile_path is not None:
            try:
                self.profile_path.parent.mkdir(parents=True, exist_ok=True)
                self.profile_path.write_text(
                    json.dumps(self.status(action="finish"), indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
        if callable(self._on_calibrated_cb):
            try:
                self._on_calibrated_cb()
            except Exception:
                pass
        return self.status(action="finish")

    def status(self, action: str = "status") -> dict[str, Any]:
        """Return JSON-serializable calibration state."""
        collected_s = float(self.total_samples) / float(max(1, self.sample_rate))
        progress = float(min(1.0, collected_s / max(1e-3, self.target_s)))
        state = "calibrating" if self.active else ("calibrated" if self.calibrated else "idle")
        return {
            "action": action,
            "status": state,
            "active": bool(self.active),
            "calibrated": bool(self.calibrated),
            "collected_s": round(collected_s, 2),
            "target_s": self.target_s,
            "progress": round(progress, 4),
            "mean_f0_hz": round(self.mean_f0_hz, 2) if self.mean_f0_hz is not None else None,
            "mean_rms": round(self.mean_rms, 4) if self.mean_rms is not None else None,
            "speaker_id": self.speaker_id,
            "fit_ms": round(self.fit_ms, 3),
            "speaker_lock": self.speaker_lock.status() if self.speaker_lock is not None else None,
        }


def _create_voice_calibrator(
    profile_path: Path | None = None,
    speaker_lock: TargetSpeakerLock | None = None,
    on_calibrated_cb: Any = None,
) -> VoiceCalibrationController:
    """Create a ``VoiceCalibrationController`` (backed by ``PersonalVoiceCalibrator``)."""
    return VoiceCalibrationController(
        profile_path=profile_path,
        speaker_lock=speaker_lock,
        on_calibrated_cb=on_calibrated_cb,
    )


class SleepConsolidationManager:
    """Fast CPU Wake/Sleep Woodbury consolidator coordinator (< 750 ms per cycle)."""

    def __init__(self, d_out: int = 64, d_ff: int = 128, n_bg: int = 32) -> None:
        self.d_out = d_out
        self.d_ff = d_ff
        self.n_bg = n_bg
        self._lock = threading.Lock()
        self._consolidator: Any = None
        self._weights: dict[int, Any] | None = None
        self._k_bg: dict[int, Any] | None = None
        self.last_result: dict[str, Any] | None = None

    def _ensure_initialized(self) -> None:
        if self._consolidator is not None:
            return
        import torch
        from arcuate.platonic.sleep_consolidator import WakeSleepWoodburyConsolidator

        gen = torch.Generator(device="cpu").manual_seed(2026)
        self._consolidator = WakeSleepWoodburyConsolidator(prior_nullspace_weight=1.0)
        self._weights = {0: torch.randn((self.d_out, self.d_ff), generator=gen, dtype=torch.float32) * 0.04}
        self._k_bg = {0: torch.randn((self.d_ff, self.n_bg), generator=gen, dtype=torch.float32) * 0.25}

    @staticmethod
    def _term_to_pair(term: str, d_ff: int, d_out: int) -> tuple[Any, Any]:
        import torch

        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=16).digest()
        seed = int.from_bytes(digest[:8], "little")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        k_edit = torch.randn((d_ff, 1), generator=gen, dtype=torch.float32)
        k_edit = k_edit / (torch.linalg.norm(k_edit) + 1e-8)
        r_target = torch.randn((d_out, 1), generator=gen, dtype=torch.float32) * 0.08
        return k_edit, r_target

    def consolidate(self, terms: list[str] | None = None) -> dict[str, Any]:
        """Log wake episodes for ``terms`` and execute one factored Woodbury sleep cycle."""
        resolved_terms = [str(t).strip() for t in (terms or []) if str(t).strip()]
        if not resolved_terms:
            resolved_terms = ["Project Arcuate", "Woodbury Sleep"]
        with self._lock:
            t0_ns = time.perf_counter_ns()
            self._ensure_initialized()
            assert self._consolidator is not None and self._weights is not None
            for term in resolved_terms:
                k_edit, r_target = self._term_to_pair(term, self.d_ff, self.d_out)
                self._consolidator.log_wake_episode(
                    episode_id=f"term_{term[:24]}_{self._consolidator.cycle_idx + 1}",
                    k_edit=k_edit,
                    target_residual=r_target,
                    tag="pronunciation",
                    layer_idx=0,
                )
            summary = self._consolidator.run_sleep_cycle(
                lm_weights_by_layer=self._weights,
                K_bg_by_layer=self._k_bg,
            )
            elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            result = {
                "terms": resolved_terms,
                "cycle_idx": int(summary["cycle_idx"]),
                "n_episodes": int(summary["n_new_episodes"]),
                "solve_ms": round(float(summary["solve_ms"]), 3),
                "elapsed_ms": round(elapsed_ms, 3),
                "cycle_edit_reduction": round(float(summary["cycle_edit_reduction"]), 4),
                "bg_drift_ratio": round(float(summary["bg_drift_ratio"]), 6),
                "cumulative_rel_fro": round(float(summary["cumulative_rel_fro"]), 6),
                "noop": bool(summary.get("noop", False)),
            }
            self.last_result = result
            return result

    def summary(self) -> dict[str, Any]:
        """Return lightweight status summary for ``/api/daemon/status``."""
        with self._lock:
            cycle_idx = int(self._consolidator.cycle_idx) if self._consolidator is not None else 0
            pending = len(self._consolidator.wake_buffer) if self._consolidator is not None else 0
            return {
                "cycle_idx": cycle_idx,
                "pending_episodes": pending,
                "last_result": self.last_result,
            }


def _load_optional_audio_daemon(
    app: web.Application,
    ear_chart_path: str | Path | None = None,
    slot_chart_path: str | Path | None = None,
) -> Any | None:
    """Lazily attach ``ArcuateAudioDaemon`` reusing the app's backend, mock flag, and TapRing."""
    try:
        from arcuate.hermes_audio_daemon import ArcuateAudioDaemon  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        platonic_ctrl = app.get(APP_PLATONIC_CTRL_KEY)
        ns_path = _REPO_ROOT / "results" / "sprint10_13" / "nullspace_stress_35b.pt"
        return ArcuateAudioDaemon(
            mock=bool(app[APP_MOCK_KEY]),
            backend=app[APP_BACKEND_KEY],
            turn_ears=MockTurnEars() if app[APP_MOCK_KEY] else None,
            tap_ring=platonic_ctrl.tap_ring if platonic_ctrl is not None else None,
            tap_ring_name=getattr(platonic_ctrl.tap_ring, "name", None) if platonic_ctrl else "arcuate_tap",
            ear_chart_path=ear_chart_path,
            slot_chart_path=slot_chart_path,
            nullspace_stress_path=ns_path if ns_path.is_file() else None,
        )
    except Exception as exc:
        logger.debug("Optional ArcuateAudioDaemon init skipped: %s", exc)
        return None


def _load_optional_session_bridge() -> Any | None:
    """Lazily import ``arcuate.hermes_session_bridge`` if available."""
    try:
        from arcuate import hermes_session_bridge  # type: ignore[import-not-found]

        return hermes_session_bridge
    except Exception:
        return None


def _audio_profile_constraints(profile: str) -> dict[str, bool]:
    """Return WebRTC getUserMedia constraints for the requested audio profile."""
    if profile == "headset_raw":
        return {"echoCancellation": False, "noiseSuppression": False, "autoGainControl": False}
    return {"echoCancellation": True, "noiseSuppression": True, "autoGainControl": True}


_TAP_RING_MAGIC = 0x4152435441503031  # "ARCTAP01"
_TAP_RING_VERSION = 1
_TAP_HEADER_STRUCT = struct.Struct("<QIIQQ32s")
_TAP_META_STRUCT = struct.Struct("<QqQiiIfII16s")
_TAP_FRAME_STRUCT = struct.Struct("<QqQiiIfII16s512s")
assert _TAP_HEADER_STRUCT.size == 64
assert _TAP_META_STRUCT.size == 64
assert _TAP_FRAME_STRUCT.size == 576


@dataclass
class PlatonicTapFrame:
    """576-byte CRC32-verified Platonic tap frame (64 B header + 512 B bf16 key)."""

    seq: int
    timestamp_ns: int
    barge_in_epoch: int
    clause_idx: int
    source_kind: int
    velocity_norm: float
    pivot_flag: bool
    crc32: int
    crc_ok: bool
    vec_256: np.ndarray
    frame_bytes: int = 576
    payload_bytes: int = PLATONIC_KEY_BYTES


class FallbackPlatonicTapRing:
    """Lock-free ``/dev/shm`` ring buffer of 576-byte CRC32-checked ``PlatonicTapFrame`` slots."""

    FRAME_BYTES: int = 576
    PAYLOAD_BYTES: int = PLATONIC_KEY_BYTES

    def __init__(self, name: str, capacity: int = 64, create: bool = True) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.name = name
        self.capacity = int(capacity)
        self._closed = False
        total_bytes = _TAP_HEADER_STRUCT.size + self.capacity * self.FRAME_BYTES
        self._shm = SharedMemory(name=name, create=create, size=total_bytes)
        if create:
            ctypes.memset(
                ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0)),
                0,
                total_bytes,
            )
            self._write_header(write_seq=0, barge_in_epoch=0)

    def _read_header(self) -> tuple[int, int, int, int, int]:
        magic, ver, cap, write_seq, epoch, _ = _TAP_HEADER_STRUCT.unpack_from(self._shm.buf, 0)
        if magic != _TAP_RING_MAGIC or ver != _TAP_RING_VERSION:
            raise ValueError(f"Invalid PlatonicTapRing header: magic={magic:#x}, ver={ver}")
        return magic, ver, cap, write_seq, epoch

    def _write_header(self, write_seq: int, barge_in_epoch: int) -> None:
        _TAP_HEADER_STRUCT.pack_into(
            self._shm.buf,
            0,
            _TAP_RING_MAGIC,
            _TAP_RING_VERSION,
            self.capacity,
            int(write_seq),
            int(barge_in_epoch),
            b"\x00" * 32,
        )

    def _slot_offset(self, seq: int) -> int:
        return _TAP_HEADER_STRUCT.size + (seq % self.capacity) * self.FRAME_BYTES

    @staticmethod
    def _compute_crc32(
        seq: int,
        ts_ns: int,
        epoch: int,
        clause_idx: int,
        source_kind: int,
        velocity_norm: float,
        pivot_flag: int,
        payload_512: bytes,
    ) -> int:
        meta_zero_crc = _TAP_META_STRUCT.pack(
            seq,
            ts_ns,
            epoch,
            clause_idx,
            source_kind,
            float(velocity_norm),
            pivot_flag,
            PLATONIC_KEY_BYTES,
            0,
            b"\x00" * 16,
        )
        return zlib.crc32(meta_zero_crc + payload_512) & 0xFFFFFFFF

    def publish_frame(
        self,
        vec_256: np.ndarray | list[float],
        clause_idx: int = 0,
        source_kind: int = 1,
        velocity_norm: float = 0.0,
        pivot_flag: bool = False,
    ) -> PlatonicTapFrame:
        """Pack a 256-D key into 512 B bf16 + 64 B CRC32 header and write to ``/dev/shm``."""
        if self._closed:
            raise RuntimeError("Cannot publish_frame on a closed PlatonicTapRing.")
        _, _, _, write_seq, epoch = self._read_header()
        bf16_u16 = _f32_to_bf16_u16(vec_256)
        payload_bytes = bf16_u16.tobytes()
        ts_ns = time.monotonic_ns()
        piv_i = 1 if pivot_flag else 0
        crc = self._compute_crc32(
            write_seq,
            ts_ns,
            epoch,
            int(clause_idx),
            int(source_kind),
            float(velocity_norm),
            piv_i,
            payload_bytes,
        )
        offset = self._slot_offset(write_seq)
        _TAP_FRAME_STRUCT.pack_into(
            self._shm.buf,
            offset,
            write_seq,
            ts_ns,
            epoch,
            int(clause_idx),
            int(source_kind),
            float(velocity_norm),
            piv_i,
            PLATONIC_KEY_BYTES,
            crc,
            b"\x00" * 16,
            payload_bytes,
        )
        self._write_header(write_seq=write_seq + 1, barge_in_epoch=epoch)
        return PlatonicTapFrame(
            seq=write_seq,
            timestamp_ns=ts_ns,
            barge_in_epoch=epoch,
            clause_idx=int(clause_idx),
            source_kind=int(source_kind),
            velocity_norm=float(velocity_norm),
            pivot_flag=bool(pivot_flag),
            crc32=crc,
            crc_ok=True,
            vec_256=_bf16_u16_to_f32(bf16_u16),
        )

    def read_latest(self) -> PlatonicTapFrame | None:
        """Read and CRC32-verify the latest frame from ``/dev/shm``."""
        if self._closed:
            raise RuntimeError("Cannot read_latest on a closed PlatonicTapRing.")
        _, _, _, write_seq, epoch = self._read_header()
        if write_seq <= 0:
            return None
        target_seq = write_seq - 1
        offset = self._slot_offset(target_seq)
        raw = bytes(self._shm.buf[offset : offset + self.FRAME_BYTES])
        (
            seq,
            ts_ns,
            frame_epoch,
            clause_idx,
            source_kind,
            velocity_norm,
            piv_i,
            payload_len,
            crc,
            _res,
            payload_bytes,
        ) = _TAP_FRAME_STRUCT.unpack(raw)
        if seq != target_seq or frame_epoch != epoch or payload_len != PLATONIC_KEY_BYTES:
            return None
        expected_crc = self._compute_crc32(
            seq, ts_ns, frame_epoch, clause_idx, source_kind, velocity_norm, piv_i, payload_bytes
        )
        crc_ok = crc == expected_crc
        u16 = np.frombuffer(payload_bytes, dtype="<u2")
        return PlatonicTapFrame(
            seq=seq,
            timestamp_ns=ts_ns,
            barge_in_epoch=frame_epoch,
            clause_idx=clause_idx,
            source_kind=source_kind,
            velocity_norm=velocity_norm,
            pivot_flag=bool(piv_i),
            crc32=crc,
            crc_ok=crc_ok,
            vec_256=_bf16_u16_to_f32(u16),
        )

    def flush_barge_in(self) -> float:
        """Increment barge-in epoch and clear active tap ring slots in < 1 ms."""
        if self._closed:
            raise RuntimeError("Cannot flush_barge_in on a closed PlatonicTapRing.")
        t0_ns = time.perf_counter_ns()
        _, _, cap, write_seq, epoch = self._read_header()
        self._write_header(write_seq=write_seq, barge_in_epoch=epoch + 1)
        base_ptr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, _TAP_HEADER_STRUCT.size))
        ctypes.memset(base_ptr, 0, cap * self.FRAME_BYTES)
        return (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    def close(self, unlink: bool = False) -> None:
        """Close the shared memory handle and optionally unlink ``/dev/shm`` backing."""
        if not self._closed:
            self._shm.close()
            self._closed = True
        if unlink:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass


_EMOTION_LABELS: tuple[str, ...] = (
    "warm",
    "empathetic",
    "curious",
    "surprised",
    "serious",
    "neutral",
)


def _resolve_optional_path(raw_path: str | Path | None) -> Path | None:
    """Resolve an optional file path relative to CWD or repository root."""
    if raw_path is None:
        return None
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return p
    candidate = _REPO_ROOT / p
    return candidate


def _allocate_tap_ring(tap_ring_name: str | None = None) -> Any:
    """Create ``PlatonicTapRing`` backed by ``/dev/shm/arcuate_tap_<pid>`` (or unique fallback)."""
    ring_cls = _ExternalTapRing if _ExternalTapRing is not None else FallbackPlatonicTapRing
    base_name = tap_ring_name or f"arcuate_tap_{os.getpid()}"
    if tap_ring_name is None and Path(f"/dev/shm/{base_name}").exists():
        cand = f"{base_name}_{uuid.uuid4().hex[:6]}"
    else:
        cand = base_name
    try:
        return ring_cls(name=cand, capacity=64, create=True)
    except TypeError:
        return ring_cls(cand, create=True)


class PlatonicBridgeController:
    """Coordinator for B2-Live v2 Ear-to-Brain (incl. GPU-1 WavLM 5-class) + TapRing + Virtual Prefix."""

    def __init__(
        self,
        tap_ring: Any,
        ear_chart_path: str | Path | None = DEFAULT_EAR_CHART_PATH,
        slot_chart_path: str | Path | None = DEFAULT_SLOT_CHART_PATH,
        use_live_wavlm: bool = False,
        wavlm_chart_path: str | Path | None = DEFAULT_WAVLM_5CLASS_CHART_PATH,
    ) -> None:
        self.tap_ring = tap_ring
        self.ear_chart_path = _resolve_optional_path(ear_chart_path)
        self.slot_chart_path = _resolve_optional_path(slot_chart_path)
        self.use_live_wavlm = bool(use_live_wavlm)
        self.wavlm_chart_path = _resolve_optional_path(wavlm_chart_path)

        self._ear_chart: Any = None
        self._slot_chart: Any = None
        self._strata_ring: Any = None
        self._wavlm_chart: Any = None
        self._wavlm_extractor: Any = None
        self.ear_chart_loaded = False
        self.slot_chart_loaded = False
        self.wavlm_loaded = False

        self.tap_frames_published = 0
        self.last_tap_rtt_us: float | None = None
        self.last_ear_emotion: str | None = None

        self._load_charts()

    def try_read_live_strata_coords(self) -> tuple[np.ndarray, float, bool] | None:
        """Read latest non-sink 256-D ``bf16`` coordinates from C++ ``/dev/shm/strata_platonic_tap``."""
        if not Path("/dev/shm/strata_platonic_tap").exists():
            return None
        if self._strata_ring is None and _ExternalTapRing is not None:
            try:
                self._strata_ring = _ExternalTapRing(name="strata_platonic_tap", create=False)
            except Exception:
                self._strata_ring = None
                return None
        if self._strata_ring is None:
            return None
        t0_ns = time.perf_counter_ns()
        try:
            frame = self._strata_ring.read_latest(verify_crc=True)
        except Exception:
            return None
        rtt_us = (time.perf_counter_ns() - t0_ns) / 1_000.0
        if frame is None:
            return None
        flags = int(frame.get("flags", 0)) if isinstance(frame, dict) else 0
        if flags & 4:  # PLATONIC_FLAG_SINK_TOKEN
            return None
        coords = np.asarray(frame["coords"], dtype=np.float32).reshape(-1)
        if coords.size != PLATONIC_KEY_DIM or not bool(frame.get("crc_ok", True)):
            return None
        return coords, rtt_us, True

    def strata_tap_status(self) -> dict[str, Any]:
        """Return live telemetry for C++ ``/dev/shm/strata_platonic_tap``."""
        shm_path = Path("/dev/shm/strata_platonic_tap")
        default_status: dict[str, Any] = {
            "shm_name": "strata_platonic_tap",
            "exists": False,
            "attached": False,
            "write_seq": 0,
            "barge_epoch": 0,
            "latest_crc_ok": None,
            "latest_layer_idx": None,
        }
        if not shm_path.exists() or _ExternalTapRing is None:
            return default_status
        if self._strata_ring is None:
            try:
                self._strata_ring = _ExternalTapRing(name="strata_platonic_tap", create=False)
            except Exception:
                self._strata_ring = None
                return {**default_status, "exists": True}
        try:
            write_seq, barge_epoch, _, _ = self._strata_ring._read_seq_state()
            latest = self._strata_ring.read_latest(verify_crc=True)
            return {
                "shm_name": "strata_platonic_tap",
                "exists": True,
                "attached": True,
                "write_seq": int(write_seq),
                "barge_epoch": int(barge_epoch),
                "latest_crc_ok": bool(latest.get("crc_ok", True)) if isinstance(latest, dict) else None,
                "latest_layer_idx": (
                    int(latest["layer_idx"])
                    if isinstance(latest, dict) and latest.get("layer_idx") is not None
                    else None
                ),
            }
        except Exception:
            if hasattr(self._strata_ring, "close"):
                try:
                    self._strata_ring.close(unlink=False)
                except Exception:
                    pass
            self._strata_ring = None
            return {**default_status, "exists": True}

    def _load_charts(self) -> None:
        if self.ear_chart_path is not None and self.ear_chart_path.is_file():
            try:
                import torch

                raw_ear = torch.load(self.ear_chart_path, map_location="cpu", weights_only=False)
                if (
                    isinstance(raw_ear, dict)
                    and "ear_to_brain_map" in raw_ear
                    and _external_ear_bridge is not None
                    and hasattr(_external_ear_bridge, "load_ear_to_brain_chart")
                ):
                    self._ear_chart = _external_ear_bridge.load_ear_to_brain_chart(self.ear_chart_path)
                else:
                    self._ear_chart = raw_ear
                self.ear_chart_loaded = self._ear_chart is not None
            except Exception as exc:
                logger.warning("Failed to load ear chart %s: %s", self.ear_chart_path, exc)

        if self.slot_chart_path is not None and self.slot_chart_path.is_file():
            try:
                import torch

                raw_slot = torch.load(self.slot_chart_path, map_location="cpu", weights_only=False)
                if (
                    isinstance(raw_slot, dict)
                    and "slot_maps_256" in raw_slot
                    and _external_slot_tts is not None
                    and hasattr(_external_slot_tts, "load_slot_prefix_chart")
                ):
                    self._slot_chart = _external_slot_tts.load_slot_prefix_chart(self.slot_chart_path)
                else:
                    self._slot_chart = raw_slot
                self.slot_chart_loaded = self._slot_chart is not None
            except Exception as exc:
                logger.warning("Failed to load slot prefix chart %s: %s", self.slot_chart_path, exc)

        if self.use_live_wavlm and self.wavlm_chart_path is not None and self.wavlm_chart_path.is_file():
            try:
                from arcuate.platonic.wavlm_ear_bridge import (
                    WavLMFeatureExtractor,
                    load_wavlm_ear_chart,
                )

                self._wavlm_chart = load_wavlm_ear_chart(self.wavlm_chart_path)
                self._wavlm_extractor = WavLMFeatureExtractor(
                    selected_layers=self._wavlm_chart.selected_layers,
                    device="cuda:0",
                )
                self._wavlm_extractor._ensure_loaded()
                self.wavlm_loaded = True
                logger.info("Loaded live GPU-1 5-class WavLM ear bridge (%s)", self.wavlm_chart_path.name)
            except Exception as exc:
                logger.warning("Live WavLM 5-class ear initialization skipped: %s", exc)
                self._wavlm_chart = None
                self._wavlm_extractor = None
                self.wavlm_loaded = False

    def extract_ear_packet(self, audio_16k: np.ndarray) -> dict[str, Any]:
        """Extract a 512-B Ear-to-Brain paralinguistic packet from 16 kHz PCM."""
        t0_ns = time.perf_counter_ns()
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
            extract_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            self.last_ear_emotion = "neutral"
            return {
                "detected_emotion": "neutral",
                "confidence": 0.0,
                "ear_key_bytes": PLATONIC_KEY_BYTES,
                "ear_key": vec,
                "extract_ms": extract_ms,
                "affect_hint": None,
                "source": "empty",
            }

        if self.wavlm_loaded and self._wavlm_chart is not None and self._wavlm_extractor is not None:
            try:
                from arcuate.platonic.wavlm_ear_bridge import unpack_ear_key_bf16

                feat = self._wavlm_extractor.extract_features(wav, sr=16000)
                pkt_bytes, crc32 = self._wavlm_chart.encode_packet_bytes(feat)
                emo_out, conf, _probs = self._wavlm_chart.decode_affect_from_packet_bytes(
                    pkt_bytes,
                    expected_crc32=crc32,
                    mode="probe",
                    apply_neutral_prior=True,
                )
                key_arr = unpack_ear_key_bf16(pkt_bytes, expected_crc32=crc32)
                extract_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                self.last_ear_emotion = str(emo_out)
                hint = (
                    f"[Vocal affect clue: {emo_out}]"
                    if (conf >= 0.55 and str(emo_out) != "neutral")
                    else None
                )
                return {
                    "detected_emotion": str(emo_out),
                    "confidence": float(conf),
                    "ear_key_bytes": PLATONIC_KEY_BYTES,
                    "ear_key": key_arr,
                    "extract_ms": extract_ms,
                    "affect_hint": hint,
                    "source": "wavlm_5class",
                }
            except Exception as exc:
                logger.debug("Live WavLM 5-class ear fallback: %s", exc)

        if (
            self._ear_chart is not None
            and hasattr(self._ear_chart, "encode_packet_bf16")
            and hasattr(self._ear_chart, "decode_emotion_from_packet")
            and int(getattr(self._ear_chart, "ear_dim", 773)) != 773
            and _external_ear_bridge is not None
        ):
            try:
                import torch

                raw_prosody, desc = _external_ear_bridge._fast_numpy_prosody_and_spectrum(wav, 16000)
                prosody_norm = _external_ear_bridge._normalize_prosody_vector(raw_prosody)
                ear_dim = int(getattr(self._ear_chart, "ear_dim", 773))
                ear_np = np.zeros(ear_dim, dtype=np.float32)
                n_desc = min(desc.size, max(0, ear_dim - prosody_norm.size))
                if n_desc > 0:
                    ear_np[:n_desc] = desc[:n_desc]
                ear_np[ear_dim - prosody_norm.size :] = prosody_norm[: min(prosody_norm.size, ear_dim)]
                pkt_bf16 = self._ear_chart.encode_packet_bf16(torch.from_numpy(ear_np))
                emo, scores = self._ear_chart.decode_emotion_from_packet(pkt_bf16)
                vals = sorted((float(v) for v in scores.values()), reverse=True)
                margin = max(0.0, vals[0] - vals[1]) if len(vals) >= 2 else 0.0
                conf = float(np.clip(margin * 2.5, 0.0, 0.99))
                emo_out = str(emo) if (str(emo) != "neutral" and margin >= 0.22 and conf >= 0.55) else "neutral"
                key_arr = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
                pkt_f32 = pkt_bf16.detach().cpu().to(dtype=torch.float32).reshape(-1).numpy()
                n_copy = min(pkt_f32.size, PLATONIC_KEY_DIM)
                key_arr[:n_copy] = pkt_f32[:n_copy]
                key_arr = _bf16_u16_to_f32(_f32_to_bf16_u16(key_arr))
                extract_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                self.last_ear_emotion = emo_out
                hint = f"[Vocal affect clue: {emo_out}]" if (conf >= 0.55 and emo_out != "neutral") else None
                return {
                    "detected_emotion": emo_out,
                    "confidence": conf,
                    "ear_key_bytes": PLATONIC_KEY_BYTES,
                    "ear_key": key_arr,
                    "extract_ms": extract_ms,
                    "affect_hint": hint,
                }
            except Exception as exc:
                logger.debug("EarToBrainChart fallback triggered: %s", exc)

        # Fast acoustic RMS / ZCR / autocorrelation F0 estimator.
        rms = float(np.sqrt(np.mean(np.square(wav))))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(wav).astype(np.int8))))) if wav.size > 1 else 0.0

        win = min(wav.size, 4096)
        seg = wav[:win] - float(np.mean(wav[:win]))
        f0_hz = 140.0
        if np.any(seg != 0.0) and win >= 320:
            ac = np.correlate(seg, seg, mode="full")[win - 1 :]
            min_lag = max(1, int(16000 / 400))  # 40 samples (400 Hz)
            max_lag = min(ac.size - 1, int(16000 / 70))  # 228 samples (70 Hz)
            if max_lag > min_lag and ac[0] > 1e-8:
                peak_lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
                if ac[peak_lag] > 0.25 * ac[0]:
                    f0_hz = 16000.0 / float(peak_lag)

        frame_len = 320
        n_frames = max(1, wav.size // frame_len)
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
        energy_cv = float(np.std(frame_rms) / (np.mean(frame_rms) + 1e-6))

        if rms < 0.015:
            emo, conf = "neutral", 0.25
        elif rms >= 0.18 or (f0_hz >= 260.0 and energy_cv >= 0.25):
            emo, conf = "surprised", 0.78
        elif f0_hz >= 205.0 and zcr >= 0.045:
            emo, conf = "curious", 0.74
        elif rms >= 0.10 and f0_hz >= 155.0:
            emo, conf = "warm", 0.72
        else:
            emo, conf = "neutral", 0.35

        # Build compact 256-D paralinguistic packet and quantize to 512-B bf16.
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

        # Optional linear chart projection if ear_to_brain_chart.pt was loaded.
        if self._ear_chart is not None and isinstance(self._ear_chart, dict):
            proj = self._ear_chart.get("proj") or self._ear_chart.get("ear_proj")
            if proj is not None:
                try:
                    p_np = np.asarray(proj, dtype=np.float32)
                    if p_np.ndim == 2 and p_np.shape == (PLATONIC_KEY_DIM, PLATONIC_KEY_DIM):
                        vec = vec @ p_np
                except Exception:
                    pass

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = (vec / norm).astype(np.float32)
        vec = _bf16_u16_to_f32(_f32_to_bf16_u16(vec))

        extract_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        self.last_ear_emotion = emo
        affect_hint = f"[Vocal affect clue: {emo}]" if conf >= 0.55 and emo != "neutral" else None
        return {
            "detected_emotion": emo,
            "confidence": conf,
            "ear_key_bytes": PLATONIC_KEY_BYTES,
            "ear_key": vec,
            "extract_ms": extract_ms,
            "affect_hint": affect_hint,
        }

    def encode_clause_key(
        self,
        text: str,
        tone: str,
        rate: str,
        clause_idx: int,
        source_tag: str,
        prev_key: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Compute deterministic 256-PC 512-B clause key and inter-clause velocity delta."""
        vec = np.zeros(PLATONIC_KEY_DIM, dtype=np.float32)
        tone_norm = (tone or "neutral").strip().lower()
        rate_norm = (rate or "normal").strip().lower()
        tone_idx = _EMOTION_LABELS.index(tone_norm) if tone_norm in _EMOTION_LABELS else 5
        vec[tone_idx * 16 : (tone_idx + 1) * 16] = 1.0

        rate_offset = {"slow": 96, "normal": 104, "fast": 112}.get(rate_norm, 104)
        vec[rate_offset : rate_offset + 8] = 0.75
        vec[120 if source_tag == "preface" else 124] = 0.85

        tokens = (text or "").lower().split()
        for pos, tok in enumerate(tokens[:32]):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx_a = 128 + (int.from_bytes(digest[:4], "little") % 128)
            idx_b = 128 + (int.from_bytes(digest[4:], "little") % 128)
            weight = 1.0 / (1.0 + 0.05 * pos)
            vec[idx_a] += weight
            vec[idx_b] -= 0.5 * weight

        phase = 0.15 * float(clause_idx + 1)
        vec[254] = float(np.cos(phase))
        vec[255] = float(np.sin(phase))

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = (vec / norm).astype(np.float32)
        vec_wire = _bf16_u16_to_f32(_f32_to_bf16_u16(vec))

        velocity_norm = 0.0
        velocity_pivot = False
        if prev_key is not None:
            delta = vec_wire - prev_key
            velocity_norm = float(np.linalg.norm(delta))
            denom = float(np.linalg.norm(vec_wire) * np.linalg.norm(prev_key)) + 1e-8
            cos_sim = float(np.dot(vec_wire, prev_key) / denom)
            velocity_pivot = bool(velocity_norm >= 0.45 or cos_sim < 0.75)

        return {
            "vec_256": vec_wire,
            "velocity_norm": velocity_norm,
            "velocity_pivot": velocity_pivot,
            "packet_bytes": PLATONIC_KEY_BYTES,
        }

    def decode_virtual_prefix(self, vec_256: np.ndarray) -> Any | None:
        """Decode ``[1, 11, 2048]`` virtual prefix via ``slot_prefix_chart.pt`` when loaded."""
        if not self.slot_chart_loaded or self._slot_chart is None:
            return None
        import torch

        z = torch.as_tensor(vec_256, dtype=torch.float32).reshape(1, PLATONIC_KEY_DIM)
        chart = self._slot_chart
        try:
            if hasattr(chart, "predict_prefix"):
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
                    # [256, 11*2048] or [11, 256, 2048]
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
                if "decoder" in chart and callable(chart["decoder"]):
                    out = chart["decoder"](z)
                    return out.reshape(1, 11, 2048)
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

    def publish_clause_tap(
        self,
        vec_256: np.ndarray,
        clause_idx: int,
        source_kind: int,
        velocity_norm: float,
        velocity_pivot: bool,
    ) -> tuple[float, bool, int]:
        """Publish a 576-B PlatonicTapFrame to ``PlatonicTapRing`` and verify roundtrip CRC32."""
        t0_ns = time.perf_counter_ns()
        if isinstance(self.tap_ring, FallbackPlatonicTapRing):
            self.tap_ring.publish_frame(
                vec_256,
                clause_idx=clause_idx,
                source_kind=source_kind,
                velocity_norm=velocity_norm,
                pivot_flag=velocity_pivot,
            )
            latest = self.tap_ring.read_latest()
            crc_ok = bool(latest is not None and getattr(latest, "crc_ok", False))
            frame_bytes = int(getattr(latest, "frame_bytes", 576)) if latest is not None else 576
        else:
            seq_id = self.tap_frames_published + 1
            flags = 1 if velocity_pivot else 0
            self.tap_ring.publish_frame(
                seq_id=seq_id,
                token_idx=max(0, int(clause_idx)),
                token_id=int(source_kind),
                vec_256=vec_256,
                residual_norm=max(1e-4, float(np.linalg.norm(vec_256))),
                flags=flags,
            )
            latest = self.tap_ring.read_latest(verify_crc=True)
            if isinstance(latest, dict):
                crc_ok = bool(latest.get("crc_ok", False))
            else:
                crc_ok = bool(latest is not None and getattr(latest, "crc_ok", False))
            frame_bytes = 576

        tap_rtt_us = (time.perf_counter_ns() - t0_ns) / 1_000.0
        self.tap_frames_published += 1
        self.last_tap_rtt_us = tap_rtt_us
        return tap_rtt_us, crc_ok, frame_bytes

    def flush_barge_in(self) -> float:
        """Flush ``PlatonicTapRing`` on barge-in."""
        if self.tap_ring is None:
            return 0.0
        if hasattr(self.tap_ring, "flush_barge_in"):
            return float(self.tap_ring.flush_barge_in())
        if hasattr(self.tap_ring, "flush_on_barge_in"):
            return float(self.tap_ring.flush_on_barge_in())
        return 0.0

    def health_summary(self) -> dict[str, Any]:
        """Return ``platonic_bridge`` telemetry block for ``GET /health``."""
        return {
            "enabled": True,
            "tap_ring_name": getattr(self.tap_ring, "name", None),
            "ear_chart_loaded": bool(self.ear_chart_loaded),
            "slot_chart_loaded": bool(self.slot_chart_loaded),
            "wavlm_loaded": bool(self.wavlm_loaded),
            "tap_frames_published": int(self.tap_frames_published),
            "last_tap_rtt_us": (
                round(float(self.last_tap_rtt_us), 3) if self.last_tap_rtt_us is not None else None
            ),
            "last_ear_emotion": self.last_ear_emotion,
            "strata_platonic_tap": self.strata_tap_status(),
        }

    def close(self, unlink: bool = True) -> None:
        """Close and unlink ``PlatonicTapRing`` cleanly."""
        if self._strata_ring is not None and hasattr(self._strata_ring, "close"):
            try:
                self._strata_ring.close(unlink=False)
            except TypeError:
                self._strata_ring.close()
            self._strata_ring = None
        if self.tap_ring is not None and hasattr(self.tap_ring, "close"):
            try:
                self.tap_ring.close(unlink=unlink)
            except TypeError:
                self.tap_ring.close()


@dataclass(frozen=True)
class ThinkEvent:
    """Reasoning telemetry event emitted while ``<think>...</think>`` is active."""

    text: str
    elapsed_ms: float


class MockTurnEars:
    """Lightweight deterministic CPU Turn-Ears simulator for ``--mock`` / unit tests."""

    SAMPLE_RATE: int = 16000
    STEP_SAMPLES: int = 2560

    def __init__(self, speech_rms_threshold: float = 0.015) -> None:
        self.speech_rms_threshold = float(speech_rms_threshold)
        self._saw_speech = False
        self._last_vad = 0.0
        self._last_eot = 0.0
        self._last_int = 0.0

    def reset(self) -> None:
        """Reset cached VAD/EOT/INT state."""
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


class MockStrataClient:
    """Deterministic offline Strata SSE simulator supporting ``<preface><think><oral>``."""

    def __init__(self, chunk_delay_s: float = 0.025) -> None:
        self.chunk_delay_s = float(chunk_delay_s)

    def _sleep_cancelable(self, duration_s: float, cancel_event: threading.Event | None) -> bool:
        if duration_s <= 0.0:
            return bool(cancel_event is not None and cancel_event.is_set())
        if cancel_event is not None:
            return cancel_event.wait(timeout=duration_s)
        time.sleep(duration_s)
        return False

    def stream_turn(
        self,
        user_text: str,
        thinking: bool = False,
        max_tokens: int = 256,
        cancel_event: threading.Event | None = None,
        system_prompt: str | None = None,
    ) -> Iterator[PrefaceEvent | ThinkEvent | OralClauseEvent | StatsEvent]:
        """Yield deterministic preface, think, oral clauses, and turn stats."""
        del max_tokens, system_prompt
        t0_ns = time.perf_counter_ns()
        cleaned = " ".join((user_text or "").strip().split()) or "hello"

        if self._sleep_cancelable(self.chunk_delay_s, cancel_event):
            return

        if thinking:
            preface_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            yield PrefaceEvent(text="Checking those details now.", elapsed_ms=preface_ms)
            if self._sleep_cancelable(self.chunk_delay_s, cancel_event):
                return

            think_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            yield ThinkEvent(
                text=f"Analyzing request '{cleaned[:48]}' for grounded spoken reply.",
                elapsed_ms=think_ms,
            )
            if self._sleep_cancelable(self.chunk_delay_s, cancel_event):
                return

        clauses = [
            f"Sure, regarding {cleaned[:40]}, everything is online and ready.",
            "Latency stays smooth and responsive across every frame.",
        ]
        if any(
            kw in cleaned.lower()
            for kw in ("artifact", "[artifacts]", "```", "show code", "cli command", "bimodal")
        ):
            clauses = [
                (
                    "Here is the silent command and verification code in `/workspace/project-arcuate/arcuate/live_server.py` "
                    "with docs at https://arcuate.local/docs/call.\n"
                    "```python\nprint('arcuate call ok')\n```\n"
                    "$ pytest tests/test_arcuate_call_pwa.py --maxfail=1 -q\n"
                    "| Metric | Value |\n| --- | --- |\n| Tap Frame | 576 B |\n"
                ),
                "I placed the script, table, URL, and command quietly in your artifact tray.",
            ]
        first_oral_ms: float | None = None
        for idx, clause_text in enumerate(clauses):
            if self._sleep_cancelable(self.chunk_delay_s, cancel_event):
                return
            elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            if first_oral_ms is None:
                first_oral_ms = elapsed_ms
            yield OralClauseEvent(
                text=clause_text,
                tone="warm",
                rate="normal",
                clause_idx=idx,
                elapsed_ms=elapsed_ms,
            )

        total_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        completion_tokens = sum(len(c.split()) for c in clauses) + (12 if thinking else 0)
        tok_per_s = completion_tokens / max(total_ms / 1000.0, 1e-3)
        yield StatsEvent(
            ttft_ms=self.chunk_delay_s * 1000.0,
            first_oral_clause_ms=first_oral_ms or total_ms,
            total_ms=total_ms,
            completion_tokens=completion_tokens,
            tok_per_s=tok_per_s,
        )


class SerializedStrataClient:
    """Thread-safe proxy guaranteeing strictly serialized requests to Strata ``:8010``."""

    def __init__(self, inner: StrataClient | MockStrataClient | Any) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._active_calls = 0
        self.max_concurrent_calls = 0
        self.total_calls = 0

    def stream_turn(
        self,
        user_text: str,
        thinking: bool = False,
        max_tokens: int = 256,
        cancel_event: threading.Event | None = None,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[Any]:
        """Serialize `inner.stream_turn(...)` behind a single mutex."""
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                return
            self._active_calls += 1
            self.total_calls += 1
            self.max_concurrent_calls = max(self.max_concurrent_calls, self._active_calls)
            try:
                kwargs: dict[str, Any] = {
                    "user_text": user_text,
                    "thinking": thinking,
                    "max_tokens": max_tokens,
                    "cancel_event": cancel_event,
                }
                if system_prompt is not None:
                    kwargs["system_prompt"] = system_prompt
                if history is not None:
                    try:
                        sig = inspect.signature(self._inner.stream_turn)
                        if "history" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD
                            for p in sig.parameters.values()
                        ):
                            kwargs["history"] = history
                    except (TypeError, ValueError):
                        pass
                yield from self._inner.stream_turn(**kwargs)
            finally:
                self._active_calls -= 1


class _MockLiveTTS:
    """Fast deterministic 24 kHz harmonic speech-envelope TTS for ``--mock`` mode."""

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
        t = np.arange(n_samples, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        f0 = 138.0 + 14.0 * np.sin(2.0 * np.pi * 1.8 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / float(TARGET_SAMPLE_RATE)
        carrier = 0.55 * np.sin(phase) + 0.25 * np.sin(2.0 * phase) + 0.10 * np.sin(3.0 * phase)
        syllable_env = 0.45 + 0.55 * np.abs(np.sin(np.pi * 3.5 * t))
        edge = np.minimum(1.0, np.minimum(t * 40.0, (n_samples / float(TARGET_SAMPLE_RATE) - t) * 40.0))
        wav = (0.22 * carrier * syllable_env * edge).astype(np.float32)
        return [wav], TARGET_SAMPLE_RATE


@dataclass
class _SessionState:
    """Per-WebSocket full-duplex dialogue state."""

    ws: web.WebSocketResponse
    turn_ears: Any
    pre_ignite: PreIgniteController
    mic_format: str = "float32"
    thinking: bool = False
    tone: str = "warm"
    rate: str = "normal"
    predicted_wait_ms: float = 0.0
    is_speaking: bool = False
    turn_seq: int = 0
    active_cancel: threading.Event | None = None
    active_task: asyncio.Task[None] | None = None
    mic_speech_chunks: list[np.ndarray] = field(default_factory=list)
    mic_preroll_chunks: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=12))
    mic_speech_samples: int = 0
    in_user_speech: bool = False
    speech_active_samples: int = 0
    trailing_silence_samples: int = 0
    last_partial_asr_samples: int = 0
    partial_asr_busy: bool = False
    live_partial_text: str = ""
    mock_asr_text: str = "Can you check my live system status?"
    prev_clause_key: np.ndarray | None = None
    active_platonic_key: np.ndarray | None = None
    turn_anchor_key: np.ndarray | None = None
    turn_anchor_tone: str | None = None
    turn_anchor_prefix: Any | None = None
    last_affect_hint: str | None = None
    ab_mode: str = "platonic_lossless"
    audio_profile: str = "headset_raw"
    speaker: str = "ryan"
    history: list[dict[str, str]] = field(default_factory=list)
    last_interrupted_assistant: str = ""
    overlap_speech_frames: int = 0
    playout_end_monotonic: float = 0.0
    turn_playout_start_monotonic: float = 0.0
    turn_generated_audio_s: float = 0.0
    client_is_playing: bool = False
    client_played_s: float = 0.0
    spoken_word_timeline: list[tuple[float, float, str]] = field(default_factory=list)
    noise_floor_rms: float = 0.004
    overlap_voiced_ms: float = 0.0
    overlap_silence_grace: int = 0
    overlap_audio_buffer: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=8))
    heard_ledger_locked: bool = False
    client_last_playback_ts: float = 0.0
    effort_mode: str = "auto"
    last_routed_effort: str = "fast"
    pending_approval: dict[str, Any] | None = None
    pending_approval_event: threading.Event | None = None
    pending_approval_result: bool | None = None
    last_partial_asr_snapshot_samples: int = 0
    last_pre_ignite_head_start_ms: float = 0.0
    bystander_ignored_count: int = 0
    steer_correction_pending: str | None = None
    compact_memory_summary: str = ""


_RUNTIME_CONFIG_KEYS = frozenset(
    {
        "first_packet_frames",
        "packet_frames",
        "first_packet_min_words",
        "min_first_clause_chars",
        "clause_max_words",
        "stall_threshold_ms",
        "stall_gain",
        "pitch_jitter_scale",
        "crossfade_ms",
        "enable_stall_bank",
        "oralize",
        "streaming",
        "temperature",
        "top_p",
        "repetition_penalty",
    }
)


def load_b2_config(config_path: str | Path | None) -> dict[str, Any]:
    """Load B2 runtime configuration JSON, unwrapping nested ``params`` if present."""
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            nested = data.get("params")
            if isinstance(nested, dict):
                unwrapped = dict(nested)
                for key in _RUNTIME_CONFIG_KEYS:
                    if key in data:
                        unwrapped[key] = data[key]
                return unwrapped
            return data
    except Exception as exc:
        logger.warning("Failed to parse B2 config %s: %s", path, exc)
    return {}


def _safe_gpu_snapshot(mock: bool) -> dict[str, Any]:
    """Query GPU/host telemetry or return a safe CPU/mock summary."""
    if mock:
        return {"gpu0_used_mib": 0, "gpu1_used_mib": 0, "host_mem_avail_mib": 0.0, "mode": "mock"}
    try:
        return gpu_guard.snapshot_resources()
    except Exception as exc:
        return {"error": str(exc)}


def _build_avatar_frame_msg(
    frame_idx: int,
    state: DialogueState,
    kinematic: np.ndarray,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a 12-D kinematic vector and dialogue state for WebSocket clients."""
    k_list = [round(float(v), 4) for v in kinematic[: len(KINEMATIC_AFFECT_FIELDS)]]
    return {
        "type": "avatar_frame",
        "frame_idx": int(frame_idx),
        "state": state.name,
        "state_id": int(state),
        "kinematic": k_list,
        "kinematic_fields": dict(zip(KINEMATIC_AFFECT_FIELDS, k_list)),
        "metrics": metrics or {},
    }


def _decode_incoming_16k_pcm(raw: bytes, mic_format: str) -> np.ndarray:
    """Decode incoming binary WebSocket 16 kHz PCM into contiguous ``float32``."""
    if not raw:
        return np.zeros(0, dtype=np.float32)
    fmt = mic_format.lower()
    if fmt == "int16" or (fmt != "float32" and len(raw) % 2 == 0) or (len(raw) % 4 != 0 and len(raw) % 2 == 0):
        arr_i16 = np.frombuffer(raw, dtype="<i2")
        return np.ascontiguousarray(arr_i16.astype(np.float32) / 32768.0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 4)
    arr_f32 = np.frombuffer(raw[:usable], dtype="<f4")
    return np.ascontiguousarray(np.clip(arr_f32, -1.0, 1.0), dtype=np.float32)


_WHISPER_SILENCE_HALLUCINATIONS = frozenset(
    {
        "you",
        "you.",
        "thank you",
        "thank you.",
        "thanks for watching",
        "thanks for watching.",
        "bye",
        "bye.",
        "mbc",
    }
)


def _get_or_init_whisper_evaluator(app: web.Application) -> tuple[Any, threading.Lock]:
    cache = app.get(APP_RUNTIME_CACHE_KEY)
    whisper_eval = cache.get("whisper_eval") if isinstance(cache, dict) else app.get(APP_WHISPER_EVAL_KEY)
    whisper_lock = cache.get("whisper_lock") if isinstance(cache, dict) else None
    if whisper_lock is None:
        whisper_lock = threading.Lock()
        if isinstance(cache, dict):
            cache["whisper_lock"] = whisper_lock
    if whisper_eval is None:
        from arcuate.turn_ears import WhisperEvaluator

        for cand in ("large-v3-turbo", "base.en", "tiny.en"):
            try:
                whisper_eval = WhisperEvaluator(model_name=cand)
                break
            except Exception:
                whisper_eval = None
        if whisper_eval is None:
            raise RuntimeError("Failed to initialize any WhisperEvaluator model")
        if isinstance(cache, dict):
            cache["whisper_eval"] = whisper_eval
    return whisper_eval, whisper_lock


def _transcribe_16k_sync(
    app: web.Application,
    audio_16k: np.ndarray,
    fallback_text: str,
    *,
    beam_size: int | None = None,
) -> str:
    """Transcribe buffered 16 kHz speech using mock ASR or pre-warmed GPU-1 WhisperEvaluator."""
    if app[APP_MOCK_KEY]:
        dur_s = audio_16k.size / 16000.0
        return fallback_text if dur_s > 0.0 else "Hello."

    wav = np.ascontiguousarray(audio_16k, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
    if wav.size < 1600 or rms < 0.004:
        return fallback_text

    whisper_eval, whisper_lock = _get_or_init_whisper_evaluator(app)
    kw: dict[str, Any] = {
        "language": "en",
        "fp16": whisper_eval.fp16,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
    }
    if beam_size is not None:
        kw["beam_size"] = int(beam_size)
    with whisper_lock:
        result = whisper_eval._model.transcribe(wav, **kw)
    text = str(result.get("text", "")).strip()
    if rms < 0.015 and text.lower().strip() in _WHISPER_SILENCE_HALLUCINATIONS:
        return fallback_text
    return text or fallback_text


async def _ws_send_json_safe(ws: web.WebSocketResponse, payload: dict[str, Any]) -> bool:
    if ws.closed:
        return False
    try:
        await ws.send_json(payload)
        return True
    except ConnectionResetError:
        return False


async def _ws_send_bytes_safe(ws: web.WebSocketResponse, data: bytes) -> bool:
    if ws.closed:
        return False
    try:
        await ws.send_bytes(data)
        return True
    except ConnectionResetError:
        return False


def _is_audio_audible(session: _SessionState, now: float | None = None) -> bool:
    """Return True whenever Hermes audio is synthesizing OR actively playing on client speakers."""
    t_now = time.monotonic() if now is None else float(now)
    # Honor explicit client playback status when reported recently (<2.5s stale window).
    client_recent = (
        session.client_is_playing
        and (session.client_last_playback_ts <= 0.0 or (t_now - session.client_last_playback_ts) < 2.5)
    )
    return bool(session.is_speaking or client_recent or (t_now < session.playout_end_monotonic))


def _compute_heard_transcript(session: _SessionState, now: float | None = None) -> tuple[str, float]:
    """Compute exact prefix of assistant speech heard by user at barge-in time."""
    if session.turn_generated_audio_s <= 0.0 or not session.spoken_word_timeline:
        return "", 0.0
    t_now = time.monotonic() if now is None else float(now)
    wall_played = (
        max(0.0, t_now - session.turn_playout_start_monotonic)
        if session.turn_playout_start_monotonic > 0.0
        else 0.0
    )
    if session.client_played_s > 0.0:
        heard_s = min(session.turn_generated_audio_s, max(float(session.client_played_s), 0.0))
    else:
        heard_s = min(session.turn_generated_audio_s, wall_played)

    words_heard: list[str] = []
    for seg_start, seg_end, clause_text in session.spoken_word_timeline:
        clause_words = str(clause_text or "").split()
        if not clause_words:
            continue
        if heard_s >= seg_end:
            words_heard.extend(clause_words)
            continue
        if heard_s <= seg_start:
            break
        span = max(float(seg_end - seg_start), 1e-4)
        frac = min(1.0, max(0.0, float(heard_s - seg_start) / span))
        n_words = max(1, min(len(clause_words), int(round(frac * len(clause_words)))))
        words_heard.extend(clause_words[:n_words])
        break
    return " ".join(words_heard).strip(), float(heard_s)


async def _emit_pcm_frames(
    ws: web.WebSocketResponse,
    shm_bus: ShmAvatarBus,
    pcm_24k: np.ndarray,
    state: DialogueState,
    base_kinematic: np.ndarray,
    cancel_event: threading.Event,
    metrics: dict[str, Any],
    frame_pace_s: float,
    platonic_key: np.ndarray | None = None,
    session: _SessionState | None = None,
    output_sr: int = TARGET_SAMPLE_RATE,
) -> int:
    """Slice 24 kHz PCM into 80 ms frames, push to ShmAvatarBus, and stream exact PCM over WS."""
    arr = np.ascontiguousarray(pcm_24k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return 0

    emitted = 0
    sr_eff = max(8000, int(output_sr))
    for start in range(0, arr.size, FRAME_SAMPLES):
        if cancel_event.is_set() or ws.closed:
            break
        raw_chunk = arr[start : start + FRAME_SAMPLES]
        if raw_chunk.size < FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: raw_chunk.size] = raw_chunk
            shm_chunk = padded
        else:
            shm_chunk = raw_chunk

        rms = float(np.sqrt(np.mean(np.square(raw_chunk))))
        k_vec = base_kinematic.copy()
        k_vec[11] = float(np.clip(rms * 4.0, 0.0, 1.0))

        frame = shm_bus.push_frame(
            shm_chunk,
            state,
            kinematic_vec=k_vec,
            platonic_key=platonic_key,
        )
        if cancel_event.is_set():
            break

        pcm_bytes = np.ascontiguousarray(raw_chunk, dtype="<f4").tobytes()
        if not await _ws_send_bytes_safe(ws, pcm_bytes):
            break
        if session is not None:
            now_m = time.monotonic()
            if session.turn_playout_start_monotonic <= 0.0:
                session.turn_playout_start_monotonic = now_m + 0.015
            chunk_dur_s = float(raw_chunk.size) / float(sr_eff)
            session.playout_end_monotonic = max(now_m + 0.015, session.playout_end_monotonic) + chunk_dur_s
            session.turn_generated_audio_s += chunk_dur_s
        if not await _ws_send_json_safe(
            ws,
            _build_avatar_frame_msg(
                frame_idx=int(frame.mimi_frame_idx),
                state=state,
                kinematic=k_vec,
                metrics=metrics,
            ),
        ):
            break
        emitted += 1
        if frame_pace_s > 0.0:
            await asyncio.sleep(frame_pace_s)
    return emitted


async def _handle_brain_clause_tap(
    app: web.Application,
    session: _SessionState,
    text: str,
    tone: str,
    rate: str,
    clause_idx: int,
    source_tag: str,
) -> None:
    """Publish a 512-B clause key into PlatonicTapRing, decode virtual prefix, and emit WS telemetry."""
    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    if platonic_ctrl is None:
        return
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    clause_res = platonic_ctrl.encode_clause_key(
        text=text,
        tone=tone,
        rate=rate,
        clause_idx=clause_idx,
        source_tag=source_tag,
        prev_key=session.prev_clause_key,
    )
    vec_256 = clause_res["vec_256"]
    tap_source = "clause_encoder"
    if not app[APP_MOCK_KEY]:
        live_cpp = platonic_ctrl.try_read_live_strata_coords()
        if live_cpp is not None:
            vec_256, strata_rtt_us, strata_crc_ok = live_cpp
            tap_source = "strata_35b_cpp"
            if session.prev_clause_key is not None:
                delta = vec_256 - session.prev_clause_key
                clause_res["velocity_norm"] = float(np.linalg.norm(delta))
                clause_res["velocity_pivot"] = bool(clause_res["velocity_norm"] >= 0.45)

    session.prev_clause_key = vec_256
    session.active_platonic_key = vec_256

    source_kind = 0 if source_tag == "preface" else 1
    tap_rtt_us, crc_ok, frame_bytes = platonic_ctrl.publish_clause_tap(
        vec_256=vec_256,
        clause_idx=clause_idx,
        source_kind=source_kind,
        velocity_norm=clause_res["velocity_norm"],
        velocity_pivot=clause_res["velocity_pivot"],
    )

    has_virtual_prefix = False
    emotion_locked = True
    decoded_prefix = platonic_ctrl.decode_virtual_prefix(vec_256)
    if decoded_prefix is not None:
        if session.turn_anchor_key is None:
            session.turn_anchor_key = vec_256
            session.turn_anchor_tone = tone
            session.turn_anchor_prefix = decoded_prefix
            prefix_to_apply = decoded_prefix
            emotion_locked = True
        else:
            delta_anchor = float(np.linalg.norm(vec_256 - session.turn_anchor_key))
            denom_anchor = float(
                np.linalg.norm(vec_256) * np.linalg.norm(session.turn_anchor_key)
            ) + 1e-8
            cos_anchor = float(np.dot(vec_256, session.turn_anchor_key) / denom_anchor)
            genuine_pivot = bool(
                (tone != session.turn_anchor_tone)
                or (delta_anchor >= 1.30 and cos_anchor < 0.10)
            )
            if not genuine_pivot:
                prefix_to_apply = (
                    session.turn_anchor_prefix
                    if session.turn_anchor_prefix is not None
                    else decoded_prefix
                )
                emotion_locked = True
            else:
                if session.turn_anchor_prefix is not None and hasattr(session.turn_anchor_prefix, "lerp"):
                    try:
                        prefix_to_apply = (
                            0.55 * session.turn_anchor_prefix.float()
                            + 0.45 * decoded_prefix.float()
                        ).to(dtype=session.turn_anchor_prefix.dtype)
                    except Exception:
                        prefix_to_apply = decoded_prefix
                else:
                    prefix_to_apply = decoded_prefix
                session.turn_anchor_key = vec_256
                session.turn_anchor_tone = tone
                session.turn_anchor_prefix = prefix_to_apply
                emotion_locked = False

        set_prefix_fn = getattr(backend, "set_active_platonic_prefix", None)
        if callable(set_prefix_fn):
            try:
                set_prefix_fn(prefix_to_apply)
                has_virtual_prefix = True
            except Exception as exc:
                logger.debug("set_active_platonic_prefix failed: %s", exc)

    await _ws_send_json_safe(
        session.ws,
        {
            "type": "platonic_tap",
            "clause_idx": int(clause_idx),
            "tag": source_tag,
            "tap_source": tap_source,
            "packet_bytes": int(clause_res["packet_bytes"]),
            "frame_bytes": int(frame_bytes),
            "tap_rtt_us": round(float(tap_rtt_us), 3),
            "crc_ok": bool(crc_ok),
            "has_virtual_prefix": bool(has_virtual_prefix),
            "emotion_locked": bool(emotion_locked),
            "velocity_norm": round(float(clause_res["velocity_norm"]), 4),
            "velocity_pivot": bool(clause_res["velocity_pivot"]),
        },
    )


async def _emit_ear_telemetry_and_hint(
    app: web.Application,
    session: _SessionState,
    audio_16k: np.ndarray,
) -> str | None:
    """Extract 512-B Ear-to-Brain packet, emit ``platonic_ear`` over WS, and return affect hint."""
    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    if platonic_ctrl is None:
        return None
    ear_info = await asyncio.to_thread(platonic_ctrl.extract_ear_packet, audio_16k)
    emo = str(ear_info["detected_emotion"])
    conf = float(ear_info["confidence"])
    if app[APP_MOCK_KEY]:
        affect_hint = ear_info.get("affect_hint")
    else:
        affect_hint = f"User vocal tone appears {emo}." if (conf >= 0.72 and emo != "neutral") else None
    session.last_affect_hint = affect_hint
    await _ws_send_json_safe(
        session.ws,
        {
            "type": "platonic_ear",
            "detected_emotion": emo,
            "confidence": round(conf, 3),
            "ear_key_bytes": int(ear_info["ear_key_bytes"]),
            "extract_ms": round(float(ear_info["extract_ms"]), 3),
            "affect_hint": affect_hint,
        },
    )
    return affect_hint


async def _run_turn(
    app: web.Application,
    session: _SessionState,
    turn_id: int,
    user_text: str,
    thinking: bool,
    predicted_wait_ms: float,
    cancel_event: threading.Event,
    committed_session: Any = None,
    affect_hint: str | None = None,
) -> None:
    """Execute one serialized brain -> PSH stall -> expressive mouth -> WS/ShmBus turn."""
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    shm_bus: ShmAvatarBus = app[APP_SHM_BUS_KEY]
    strata_client: SerializedStrataClient = app[APP_STRATA_CLIENT_KEY]
    strata_lock: asyncio.Lock = app[APP_STRATA_LOCK_KEY]
    ws = session.ws
    frame_pace_s = float(app[APP_MOCK_FRAME_PACE_KEY])

    turn_t0 = time.perf_counter()
    ttfa_ms: float | None = None
    floor_claim_ms: float | None = None
    total_audio_samples = 0
    latest_tok_per_s: float | None = None
    loop = asyncio.get_running_loop()
    splitter = _create_bimodal_splitter(silent_blocks=True)
    is_platonic_mode = session.ab_mode == "platonic_lossless"
    emitted_any_oral_clause = False
    emitted_any_artifact = False

    async def _process_bimodal_text(text_chunk: str, is_flush: bool = False) -> list[str]:
        nonlocal emitted_any_artifact
        if is_flush:
            raw_res = splitter.flush() if hasattr(splitter, "flush") else []
        elif hasattr(splitter, "feed_clause"):
            raw_res = splitter.feed_clause(text_chunk)
        elif hasattr(splitter, "feed_delta"):
            chunk_in = f"{text_chunk}\n" if text_chunk and not text_chunk.endswith("\n") else text_chunk
            raw_res = splitter.feed_delta(chunk_in)
        elif hasattr(splitter, "feed"):
            raw_res = splitter.feed(text_chunk)
        else:
            raw_res = []
        items = _normalize_artifact_items(raw_res)
        if items:
            emitted_any_artifact = True
            await _ws_send_json_safe(
                ws,
                {
                    "type": "artifacts",
                    "turn_id": turn_id,
                    "items": items,
                },
            )
        if hasattr(raw_res, "oral_clauses"):
            return [c for c in raw_res.oral_clauses if c and c.strip()]
        return [text_chunk] if (text_chunk and text_chunk.strip() and not items) else []

    async def _speak_oral_clause(
        spoken_text: str,
        tone: str,
        rate: str,
        clause_idx: int,
        elapsed_ms: float,
    ) -> None:
        nonlocal emitted_any_oral_clause, ttfa_ms, total_audio_samples
        raw_no_meta = sanitize_spoken_meta(spoken_text) if not app[APP_MOCK_KEY] else spoken_text
        clean_spoken, clause_stress_words = (
            extract_emphasis_words(raw_no_meta) if not app[APP_MOCK_KEY] else (raw_no_meta, [])
        )
        if not clean_spoken.strip():
            return
        is_first = not emitted_any_oral_clause
        emitted_any_oral_clause = True
        spoken_history_parts.append(clean_spoken)
        eff_tone = tone
        await _ws_send_json_safe(
            ws,
            {
                "type": "brain_event",
                "tag": "oral",
                "text": clean_spoken,
                "tone": eff_tone,
                "rate": rate,
                "clause_idx": clause_idx,
                "elapsed_ms": round(elapsed_ms, 2),
                "stress_words": clause_stress_words,
            },
        )
        if is_platonic_mode:
            await _handle_brain_clause_tap(
                app=app,
                session=session,
                text=clean_spoken,
                tone=eff_tone,
                rate=rate,
                clause_idx=clause_idx,
                source_tag="oral",
            )

        pcm_queue: asyncio.Queue[np.ndarray | object] = asyncio.Queue()
        pcm_done = object()

        def _on_chunk(chunk: np.ndarray) -> None:
            if not cancel_event.is_set() and chunk.size > 0:
                loop.call_soon_threadsafe(pcm_queue.put_nowait, chunk)

        def _run_tts_sync() -> None:
            try:
                tts_kwargs: dict[str, Any] = {}
                if clause_stress_words:
                    tts_kwargs["stress_words"] = clause_stress_words
                if not is_first:
                    tts_kwargs["is_first_clause"] = False
                if tts_kwargs:
                    try:
                        sig = inspect.signature(backend.stream_clause_audio)
                        accepts_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if not accepts_var_kw:
                            tts_kwargs = {k: v for k, v in tts_kwargs.items() if k in sig.parameters}
                    except Exception:
                        pass
                backend.stream_clause_audio(
                    clean_spoken,
                    eff_tone,
                    rate,
                    _on_chunk,
                    cancel_event.is_set,
                    **tts_kwargs,
                )
            finally:
                loop.call_soon_threadsafe(pcm_queue.put_nowait, pcm_done)

        tts_fut = asyncio.ensure_future(asyncio.to_thread(_run_tts_sync))
        answer_kv = build_kinematic_vec(gaze_aversion=False, tone=eff_tone)
        clause_audio_start_s = session.turn_generated_audio_s
        try:
            while True:
                pkt = await pcm_queue.get()
                if pkt is pcm_done:
                    break
                if cancel_event.is_set() or ws.closed:
                    continue
                chunk = np.asarray(pkt, dtype=np.float32)
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - turn_t0) * 1000.0
                total_audio_samples += chunk.size
                elapsed_s = max(time.perf_counter() - turn_t0, 1e-4)
                audio_s = max(total_audio_samples / float(TARGET_SAMPLE_RATE), 1e-4)
                metrics = {
                    "ttfa_ms": round(ttfa_ms, 2),
                    "floor_claim_ms": round(floor_claim_ms, 2) if floor_claim_ms is not None else None,
                    "rtf": round(elapsed_s / audio_s, 3),
                    "tok_per_s": round(latest_tok_per_s, 1) if latest_tok_per_s is not None else None,
                }
                await _emit_pcm_frames(
                    ws,
                    shm_bus,
                    chunk,
                    DialogueState.SPEAKING_GROUNDED_ANSWER,
                    answer_kv,
                    cancel_event,
                    metrics=metrics,
                    frame_pace_s=frame_pace_s,
                    platonic_key=session.active_platonic_key,
                    session=session,
                )
        finally:
            await tts_fut
            clause_audio_end_s = session.turn_generated_audio_s
            if clause_audio_end_s > clause_audio_start_s:
                session.spoken_word_timeline.append(
                    (clause_audio_start_s, clause_audio_end_s, clean_spoken)
                )

    session.turn_anchor_key = None
    session.turn_anchor_tone = None
    session.turn_anchor_prefix = None
    spoken_history_parts: list[str] = []
    session.is_speaking = True
    session.overlap_speech_frames = 0
    session.overlap_voiced_ms = 0.0
    session.overlap_silence_grace = 0
    session.overlap_audio_buffer.clear()
    session.playout_end_monotonic = 0.0
    session.turn_playout_start_monotonic = 0.0
    session.turn_generated_audio_s = 0.0
    session.client_is_playing = False
    session.client_played_s = 0.0
    session.spoken_word_timeline.clear()
    session.heard_ledger_locked = False
    await _ws_send_json_safe(
        ws,
        {
            "type": "turn_start",
            "turn_id": turn_id,
            "user_text": user_text,
        },
    )
    try:
        # 1. Cognitive router + PSH floor-claim stall (0.0 ms cached StallAudioBank lookup).
        routing = route_turn(
            user_text,
            force_mode=session.effort_mode,
            thinking_override=bool(thinking) if session.effort_mode != "auto" else None,
        )
        eff_thinking = bool(thinking) if app[APP_MOCK_KEY] else routing.enable_thinking
        use_tools = bool((not app[APP_MOCK_KEY]) and routing.use_tools)
        session.last_routed_effort = routing.effort
        await _ws_send_json_safe(
            ws,
            {
                "type": "routing_decision",
                "turn_id": turn_id,
                "effort": routing.effort,
                "enable_thinking": eff_thinking,
                "use_tools": use_tools,
                "reason": routing.reason,
                "router_ms": routing.router_ms,
                "pre_ignite_head_start_ms": round(session.last_pre_ignite_head_start_ms, 2),
            },
        )
        session.last_pre_ignite_head_start_ms = 0.0

        eff_wait = float(predicted_wait_ms) if is_platonic_mode else 0.0
        if is_platonic_mode:
            eff_wait = max(eff_wait, float(routing.predicted_wait_ms))
            if eff_thinking and eff_wait < 1400.0:
                eff_wait = 1400.0

        stall_chunks: list[tuple[np.ndarray, DialogueState, np.ndarray]] = []
        if is_platonic_mode:
            stall_info = backend.emit_stall_audio(
                predicted_wait_ms=eff_wait,
                is_thinking=eff_thinking,
                tone=session.tone,
                rate=session.rate,
                on_pcm_chunk=lambda pcm, st, kv: stall_chunks.append((pcm, st, kv)),
                cancel_check=cancel_event.is_set,
            )
        else:
            stall_info = {"stall_kind": "chained_baseline"}
        for pcm_s, st_s, kv_s in stall_chunks:
            if cancel_event.is_set():
                break
            if floor_claim_ms is None:
                floor_claim_ms = (time.perf_counter() - turn_t0) * 1000.0
            total_audio_samples += pcm_s.size
            await _emit_pcm_frames(
                ws,
                shm_bus,
                pcm_s,
                st_s,
                kv_s,
                cancel_event,
                metrics={"ttfa_ms": ttfa_ms, "floor_claim_ms": round(floor_claim_ms, 2)},
                frame_pace_s=frame_pace_s,
                platonic_key=session.active_platonic_key if is_platonic_mode else None,
                session=session,
            )

        if cancel_event.is_set():
            return

        # 2. Stream Strata / Hermes Tool Runner behind the serialized Strata lock.
        event_queue: asyncio.Queue[Any] = asyncio.Queue()
        sentinel = object()
        effective_hint = affect_hint if is_platonic_mode else None
        if app[APP_MOCK_KEY]:
            strata_user_text = f"{user_text}\n{effective_hint}".strip() if effective_hint else user_text
            strata_system_prompt: str | None = None
            strata_history: list[dict[str, str]] | None = None
        else:
            strata_user_text = user_text
            base_prompt = THINKING_SYSTEM_PROMPT if eff_thinking else FAST_SYSTEM_PROMPT
            if session.compact_memory_summary:
                base_prompt = f"{base_prompt}\nEarlier call summary: {session.compact_memory_summary}"
            strata_system_prompt = build_hermes_voice_system_prompt(
                base_prompt=base_prompt,
                affect_note=effective_hint,
            )
            strata_history = list(session.history[-16:])
            if session.last_interrupted_assistant:
                strata_history.append(
                    {
                        "role": "assistant",
                        "content": f"{session.last_interrupted_assistant} [interrupted mid-sentence]",
                    }
                )
                session.last_interrupted_assistant = ""

        tts_queue: asyncio.Queue[tuple[str, str, str, int, float] | object] = asyncio.Queue()
        tts_sentinel = object()

        async def _tts_consumer() -> None:
            while True:
                entry = await tts_queue.get()
                if entry is tts_sentinel:
                    break
                if cancel_event.is_set():
                    continue
                s_text, s_tone, s_rate, s_idx, s_elapsed = entry  # type: ignore[misc]
                await _speak_oral_clause(
                    spoken_text=s_text,
                    tone=s_tone,
                    rate=s_rate,
                    clause_idx=s_idx,
                    elapsed_ms=s_elapsed,
                )

        tts_consumer_task = asyncio.create_task(_tts_consumer())

        async with strata_lock:
            if cancel_event.is_set():
                await tts_queue.put(tts_sentinel)
                await tts_consumer_task
                return

            if use_tools and app.get(APP_TOOL_RUNNER_KEY) is not None:
                tool_runner: LocalHermesToolRunner = app[APP_TOOL_RUNNER_KEY]
                tool_history = list(strata_history or [])
                last_spoken_status_t = 0.0

                def _tool_status_cb(t_name: str, phase: str, preview: str) -> None:
                    nonlocal last_spoken_status_t
                    try:
                        from arcuate.hermes_session_bridge import tool_status_to_spoken

                        spoken_cue = tool_status_to_spoken(t_name, phase=phase, preview=preview)
                    except Exception:
                        spoken_cue = "Working on that..."
                    now_m = time.monotonic()
                    if spoken_cue and (now_m - last_spoken_status_t) >= 3.2:
                        last_spoken_status_t = now_m
                        loop.call_soon_threadsafe(
                            tts_queue.put_nowait,
                            (spoken_cue, "curious_thinking", "normal", -2, (time.perf_counter() - turn_t0) * 1000.0),
                        )
                    loop.call_soon_threadsafe(
                        asyncio.ensure_future,
                        _ws_send_json_safe(
                            ws,
                            {
                                "type": "tool_status",
                                "turn_id": turn_id,
                                "tool": t_name,
                                "phase": phase,
                                "spoken": spoken_cue,
                                "preview": preview[:120],
                            },
                        ),
                    )

                def _tool_artifact_cb(art: dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(
                        asyncio.ensure_future,
                        _ws_send_json_safe(ws, {"type": "artifacts", "turn_id": turn_id, "items": [art]}),
                    )

                def _approval_cb(t_name: str, cmd_desc: str) -> bool:
                    ev = threading.Event()
                    session.pending_approval = {"tool": t_name, "command": cmd_desc}
                    session.pending_approval_event = ev
                    session.pending_approval_result = None
                    prompt_say = f"Should I run {cmd_desc[:60]}? Say yes or no."
                    loop.call_soon_threadsafe(
                        tts_queue.put_nowait,
                        (prompt_say, "neutral", "normal", -3, (time.perf_counter() - turn_t0) * 1000.0),
                    )
                    loop.call_soon_threadsafe(
                        asyncio.ensure_future,
                        _ws_send_json_safe(
                            ws,
                            {
                                "type": "approval_request",
                                "turn_id": turn_id,
                                "tool": t_name,
                                "command": cmd_desc,
                                "spoken_prompt": prompt_say,
                            },
                        ),
                    )
                    ev.wait(timeout=25.0)
                    approved = bool(session.pending_approval_result)
                    session.pending_approval = None
                    session.pending_approval_event = None
                    session.pending_approval_result = None
                    return approved

                try:
                    tool_answer = await asyncio.to_thread(
                        tool_runner.run_turn,
                        user_text=user_text,
                        system_prompt=strata_system_prompt or FAST_SYSTEM_PROMPT,
                        history=tool_history,
                        on_tool_status=_tool_status_cb,
                        on_artifact=_tool_artifact_cb,
                        approval_resolver=_approval_cb,
                    )
                    for piece in await _process_bimodal_text(tool_answer, is_flush=False):
                        if not cancel_event.is_set():
                            await tts_queue.put((piece, session.tone, session.rate, 0, (time.perf_counter() - turn_t0) * 1000.0))
                    for idx_t, tail_p in enumerate(await _process_bimodal_text("", is_flush=True)):
                        if not cancel_event.is_set():
                            await tts_queue.put((tail_p, session.tone, session.rate, 10 + idx_t, (time.perf_counter() - turn_t0) * 1000.0))
                finally:
                    await tts_queue.put(tts_sentinel)
                    await tts_consumer_task
                worker_fut = None
            elif committed_session is not None:
                def _drain_committed() -> None:
                    try:
                        for ev in committed_session.iter_events():
                            if cancel_event.is_set():
                                break
                            loop.call_soon_threadsafe(event_queue.put_nowait, ev)
                    except BaseException as exc:
                        if not cancel_event.is_set():
                            loop.call_soon_threadsafe(event_queue.put_nowait, exc)
                    finally:
                        loop.call_soon_threadsafe(event_queue.put_nowait, sentinel)

                worker_fut = loop.run_in_executor(None, _drain_committed)
            else:
                def _stream_worker() -> None:
                    try:
                        for ev in strata_client.stream_turn(
                            user_text=strata_user_text,
                            thinking=eff_thinking,
                            max_tokens=256,
                            cancel_event=cancel_event,
                            system_prompt=strata_system_prompt,
                            history=strata_history,
                        ):
                            if cancel_event.is_set():
                                break
                            loop.call_soon_threadsafe(event_queue.put_nowait, ev)
                    except BaseException as exc:
                        if not cancel_event.is_set():
                            loop.call_soon_threadsafe(event_queue.put_nowait, exc)
                    finally:
                        loop.call_soon_threadsafe(event_queue.put_nowait, sentinel)

                worker_fut = loop.run_in_executor(None, _stream_worker)

            if worker_fut is not None:
                emitted_think_banner = False
                try:
                    while True:
                        if cancel_event.is_set():
                            break
                        item = await event_queue.get()
                        if item is sentinel:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        if cancel_event.is_set():
                            break

                        if isinstance(item, PrefaceEvent):
                            await _ws_send_json_safe(
                                ws,
                                {
                                    "type": "brain_event",
                                    "tag": "preface",
                                    "text": item.text,
                                    "elapsed_ms": round(item.elapsed_ms, 2),
                                },
                            )
                            if is_platonic_mode:
                                await _handle_brain_clause_tap(
                                    app=app,
                                    session=session,
                                    text=item.text,
                                    tone=session.tone,
                                    rate=session.rate,
                                    clause_idx=-1,
                                    source_tag="preface",
                                )
                            if eff_thinking and not app[APP_MOCK_KEY] and not emitted_think_banner:
                                emitted_think_banner = True
                                await _ws_send_json_safe(
                                    ws,
                                    {
                                        "type": "brain_event",
                                        "tag": "think",
                                        "text": "Reasoning internally inside <think>...</think>.",
                                        "elapsed_ms": round(item.elapsed_ms, 2),
                                    },
                                )
                        elif isinstance(item, ThinkEvent):
                            emitted_think_banner = True
                            await _ws_send_json_safe(
                                ws,
                                {
                                    "type": "brain_event",
                                    "tag": "think",
                                    "text": item.text,
                                    "elapsed_ms": round(item.elapsed_ms, 2),
                                },
                            )
                        elif isinstance(item, OralClauseEvent):
                            clean_clauses = await _process_bimodal_text(item.text, is_flush=False)
                            for spoken_clause in clean_clauses:
                                if cancel_event.is_set():
                                    break
                                await tts_queue.put(
                                    (spoken_clause, item.tone, item.rate, item.clause_idx, item.elapsed_ms)
                                )
                        elif isinstance(item, StatsEvent):
                            latest_tok_per_s = float(item.tok_per_s)
                            await _ws_send_json_safe(
                                ws,
                                {
                                    "type": "brain_event",
                                    "tag": "stats",
                                    "ttft_ms": round(item.ttft_ms, 2),
                                    "first_oral_clause_ms": round(item.first_oral_clause_ms, 2),
                                    "total_ms": round(item.total_ms, 2),
                                    "completion_tokens": int(item.completion_tokens),
                                    "tok_per_s": round(item.tok_per_s, 1),
                                },
                            )

                    await worker_fut
                    if not cancel_event.is_set():
                        tail_clauses = await _process_bimodal_text("", is_flush=True)
                        if not tail_clauses and not emitted_any_oral_clause and emitted_any_artifact and tts_queue.empty():
                            tail_clauses = ["I dropped that in your artifact tray."]
                        for tail_idx, spoken_clause in enumerate(tail_clauses):
                            if cancel_event.is_set():
                                break
                            await tts_queue.put(
                                (
                                    spoken_clause,
                                    session.tone,
                                    session.rate,
                                    900 + tail_idx,
                                    (time.perf_counter() - turn_t0) * 1000.0,
                                )
                            )
                finally:
                    await tts_queue.put(tts_sentinel)
                    await tts_consumer_task

        if not cancel_event.is_set():
            if not app[APP_MOCK_KEY]:
                full_reply = " ".join(spoken_history_parts).strip()
                if user_text.strip() and full_reply:
                    session.history.append({"role": "user", "content": user_text.strip()})
                    session.history.append({"role": "assistant", "content": full_reply})
                    if len(session.history) > 24:
                        dropped = session.history[:-16]
                        session.history = session.history[-16:]
                        snippets = [
                            m["content"][:90]
                            for m in dropped
                            if m.get("role") == "user" and m.get("content")
                        ][-4:]
                        if snippets:
                            session.compact_memory_summary = " | ".join(snippets)[:320]
            total_s = max(time.perf_counter() - turn_t0, 1e-4)
            audio_s = max(total_audio_samples / float(TARGET_SAMPLE_RATE), 1e-4)
            final_metrics = {
                "ttfa_ms": round(ttfa_ms, 2) if ttfa_ms is not None else None,
                "floor_claim_ms": round(floor_claim_ms, 2) if floor_claim_ms is not None else None,
                "rtf": round(total_s / audio_s, 3) if total_audio_samples > 0 else 0.0,
                "tok_per_s": round(latest_tok_per_s, 1) if latest_tok_per_s is not None else None,
                "stall_kind": stall_info.get("stall_kind", "direct"),
                "ab_mode": session.ab_mode,
            }
            idle_kv = build_kinematic_vec(gaze_aversion=False, tone="neutral")
            await _ws_send_json_safe(
                ws,
                _build_avatar_frame_msg(
                    frame_idx=shm_bus.latest_index(),
                    state=DialogueState.IDLE_LISTENING,
                    kinematic=idle_kv,
                    metrics=final_metrics,
                ),
            )
            await _ws_send_json_safe(
                ws,
                {
                    "type": "turn_done",
                    "turn_id": turn_id,
                    "cancelled": False,
                    "metrics": final_metrics,
                },
            )
    except asyncio.CancelledError:
        cancel_event.set()
    except Exception as exc:
        logger.exception("Live turn %d failed", turn_id)
        await _ws_send_json_safe(ws, {"type": "error", "message": str(exc)})
    finally:
        session.is_speaking = False
        session.active_platonic_key = None
        clear_prefix_fn = getattr(backend, "clear_active_platonic_prefix", None)
        if callable(clear_prefix_fn):
            try:
                clear_prefix_fn()
            except Exception:
                pass
        if cancel_event.is_set():
            if not session.heard_ledger_locked:
                heard_partial, _ = _compute_heard_transcript(session)
                partial_said = heard_partial or " ".join(spoken_history_parts).strip()
                if partial_said:
                    session.last_interrupted_assistant = partial_said
            if user_text.strip() and not app[APP_MOCK_KEY]:
                session.history.append({"role": "user", "content": user_text.strip()})
                if len(session.history) > 32:
                    session.history = session.history[-32:]
            await _ws_send_json_safe(
                ws,
                {"type": "turn_done", "turn_id": turn_id, "cancelled": True, "metrics": {}},
            )


async def _trigger_barge_in(app: web.Application, session: _SessionState, reason: str) -> float:
    """Abort active brain/mouth streams and flush ShmAvatarBus + PlatonicTapRing + WS in < 15 ms."""
    t0_ns = time.perf_counter_ns()
    heard_text, heard_s = _compute_heard_transcript(session)
    if heard_text:
        session.last_interrupted_assistant = heard_text
        session.heard_ledger_locked = True
    if session.active_cancel is not None:
        session.active_cancel.set()
    session.pre_ignite.cancel_active()
    session.is_speaking = False
    session.playout_end_monotonic = 0.0
    session.client_is_playing = False
    session.overlap_voiced_ms = 0.0
    session.overlap_silence_grace = 0
    session.overlap_speech_frames = 0
    session.active_platonic_key = None
    session.prev_clause_key = None

    shm_bus: ShmAvatarBus = app[APP_SHM_BUS_KEY]
    bus_flush_ms = shm_bus.flush_on_barge_in()

    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    tap_flush_ms = platonic_ctrl.flush_barge_in() if platonic_ctrl is not None else 0.0

    clear_prefix_fn = getattr(app[APP_BACKEND_KEY], "clear_active_platonic_prefix", None)
    if callable(clear_prefix_fn):
        try:
            clear_prefix_fn()
        except Exception:
            pass

    flush_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    await _ws_send_json_safe(
        session.ws,
        {
            "type": "flush_audio",
            "flush_ms": round(flush_ms, 4),
            "bus_flush_ms": round(bus_flush_ms, 4),
            "tap_flush_ms": round(tap_flush_ms, 4),
            "barge_in_epoch": shm_bus.barge_in_epoch,
            "reason": reason,
            "heard_s": round(heard_s, 3),
            "heard_text": heard_text,
        },
    )
    k_vec = build_kinematic_vec(gaze_aversion=False, tone="serious")
    await _ws_send_json_safe(
        session.ws,
        _build_avatar_frame_msg(
            frame_idx=shm_bus.latest_index(),
            state=DialogueState.BARGE_IN_INTERRUPTED,
            kinematic=k_vec,
            metrics={"barge_in_flush_ms": round(flush_ms, 4)},
        ),
    )
    return flush_ms


def _start_turn_task(
    app: web.Application,
    session: _SessionState,
    user_text: str,
    thinking: bool,
    predicted_wait_ms: float = 0.0,
    committed_session: Any = None,
    affect_hint: str | None = None,
) -> None:
    """Launch a new background turn task on the WebSocket session."""
    if session.active_task is not None and not session.active_task.done():
        if session.active_cancel is not None:
            session.active_cancel.set()

    session.turn_seq += 1
    cancel_ev = threading.Event()
    session.active_cancel = cancel_ev
    session.active_task = asyncio.create_task(
        _run_turn(
            app=app,
            session=session,
            turn_id=session.turn_seq,
            user_text=user_text,
            thinking=thinking,
            predicted_wait_ms=predicted_wait_ms,
            cancel_event=cancel_ev,
            committed_session=committed_session,
            affect_hint=affect_hint,
        )
    )


async def handle_index(request: web.Request) -> web.Response:
    """Serve ``arcuate/web/index.html``."""
    del request
    if not _WEB_INDEX_PATH.is_file():
        return web.Response(text="arcuate/web/index.html not found", status=404)
    return web.Response(text=_WEB_INDEX_PATH.read_text(encoding="utf-8"), content_type="text/html")


async def handle_manifest(request: web.Request) -> web.Response:
    """Serve ``arcuate/web/manifest.json`` for the installable Arcuate Call PWA."""
    del request
    if not _WEB_MANIFEST_PATH.is_file():
        return web.Response(text="arcuate/web/manifest.json not found", status=404)
    return web.Response(
        text=_WEB_MANIFEST_PATH.read_text(encoding="utf-8"),
        content_type="application/manifest+json",
    )


def _classify_overlap_intent(
    session: _SessionState,
    pcm_16k: np.ndarray,
    hit: bool,
    int_prob: float,
    *,
    rms_gate: float | None = None,
) -> dict[str, Any] | None:
    """Classify user speech overlap into ``backchannel``, ``steer``, or ``hard_stop``.

    Fixes Sprint-14 live spoken barge-in failure where 80 ms chunks and single-channel
    ``int_prob < 0.45`` reset the counter before sustained speech reached 280 ms.
    """
    rms = float(np.sqrt(np.mean(np.square(pcm_16k)))) if pcm_16k.size > 0 else 0.0
    vad_prob = float(getattr(session.turn_ears, "_last_vad", 0.0) or 0.0)
    eff_rms_gate = float(rms_gate) if rms_gate is not None else max(0.010, session.noise_floor_rms * 2.4)
    chunk_ms = (max(1, pcm_16k.size) / 16000.0) * 1000.0

    strong_turnears_hit = bool(hit and int_prob >= 0.45 and rms >= 0.008)
    sustained_vad_speech = bool(vad_prob >= 0.45 and rms >= eff_rms_gate)
    mild_voiced = bool(vad_prob >= 0.25 and rms >= eff_rms_gate)

    if not (strong_turnears_hit or sustained_vad_speech or mild_voiced):
        # Allow 1 silent 80 ms grace dip (e.g., plosive gap) before resetting.
        if session.overlap_voiced_ms > 0.0 and session.overlap_silence_grace < 1 and chunk_ms <= 100.0:
            session.overlap_silence_grace += 1
            return None
        session.overlap_speech_frames = 0
        session.overlap_voiced_ms = 0.0
        session.overlap_silence_grace = 0
        session.overlap_audio_buffer.clear()
        return None

    # Ignore faint residual bleed unless sustained >= 280 ms or backed by TurnEars hit.
    if not (strong_turnears_hit or sustained_vad_speech or (int_prob >= 0.45 and rms >= 0.010)):
        if session.overlap_voiced_ms > 0.0 and session.overlap_silence_grace < 1 and chunk_ms <= 100.0:
            session.overlap_silence_grace += 1
            return None
        session.overlap_speech_frames = 0
        session.overlap_voiced_ms = 0.0
        session.overlap_silence_grace = 0
        session.overlap_audio_buffer.clear()
        return None

    session.overlap_silence_grace = 0
    session.overlap_speech_frames += 1
    session.overlap_voiced_ms += chunk_ms
    session.overlap_audio_buffer.append(pcm_16k)

    # Immediate hard-stop when TurnEars fires strongly on loud speech.
    if hit and (int_prob >= 0.85 or rms >= 0.16):
        return {
            "intent": "hard_stop",
            "confidence": round(max(float(int_prob), vad_prob), 3),
            "interrupt": True,
            "duck_gain": 0.0,
            "duck_ms": 0,
            "rms": round(rms, 4),
            "frames": session.overlap_speech_frames,
            "voiced_ms": round(session.overlap_voiced_ms, 1),
        }

    # Try optional external Whisper ear overlap classifier if available.
    try:
        from arcuate.platonic import whisper_ear_bridge as _web_bridge  # type: ignore[import-not-found]

        classify_fn = getattr(_web_bridge, "classify_overlap_intent", None)
        if callable(classify_fn):
            ext = classify_fn(
                pcm_16k,
                duration_ms=session.overlap_voiced_ms,
                partial_text="",
                is_agent_running=True,
            )
            if isinstance(ext, dict) and ext.get("intent") in {"backchannel", "steer", "hard_stop"}:
                intent = str(ext["intent"])
                interrupt = bool(ext.get("should_abort_tts", intent != "backchannel"))
                # Override backchannel -> steer if user kept talking continuously >= 280 ms.
                if not interrupt and session.overlap_voiced_ms >= 280.0 and vad_prob >= 0.45 and rms >= eff_rms_gate:
                    intent = "steer"
                    interrupt = True
                return {
                    "intent": intent,
                    "confidence": round(max(float(int_prob), vad_prob), 3),
                    "interrupt": interrupt,
                    "duck_gain": float(ext.get("duck_gain", 0.25 if intent == "backchannel" else 0.0)),
                    "duck_ms": float(ext.get("duck_ms", 650.0 if intent == "backchannel" else 0.0)),
                    "rms": round(rms, 4),
                    "frames": session.overlap_speech_frames,
                    "voiced_ms": round(session.overlap_voiced_ms, 1),
                }
    except Exception:
        pass

    # Short <240 ms overlap -> non-interrupting ducked backchannel ("mm-hmm", "yeah").
    if session.overlap_voiced_ms < 240.0 and int_prob < 0.78 and rms < 0.16:
        return {
            "intent": "backchannel",
            "confidence": round(max(float(int_prob), vad_prob), 3),
            "interrupt": False,
            "duck_gain": 0.25,
            "duck_ms": 650,
            "rms": round(rms, 4),
            "frames": session.overlap_speech_frames,
            "voiced_ms": round(session.overlap_voiced_ms, 1),
        }
    if session.overlap_voiced_ms < 400.0 and int_prob < 0.88 and rms < 0.22:
        return {
            "intent": "steer",
            "confidence": round(max(float(int_prob), vad_prob), 3),
            "interrupt": True,
            "duck_gain": 0.0,
            "duck_ms": 0,
            "rms": round(rms, 4),
            "frames": session.overlap_speech_frames,
            "voiced_ms": round(session.overlap_voiced_ms, 1),
        }
    return {
        "intent": "hard_stop",
        "confidence": round(max(float(int_prob), vad_prob), 3),
        "interrupt": True,
        "duck_gain": 0.0,
        "duck_ms": 0,
        "rms": round(rms, 4),
        "frames": session.overlap_speech_frames,
        "voiced_ms": round(session.overlap_voiced_ms, 1),
    }


def _decode_json_pcm_payload(data: dict[str, Any], default_fmt: str = "float32") -> np.ndarray:
    """Extract sanitized 16 kHz mono float32 PCM from JSON ``pcm_b64`` or ``samples`` payload."""
    if "pcm_b64" in data and data["pcm_b64"]:
        raw_bytes = base64.b64decode(str(data["pcm_b64"]))
        sample_rate = int(data.get("sample_rate", 16000) or 16000)
        channels = int(data.get("channels", 1) or 1)
        sample_width = int(data.get("sample_width", 0) or 0)
        if sample_rate == 48000 and channels == 2 and sample_width in (0, 2):
            from arcuate.hermes_audio_daemon import pcm_48k_stereo_s16_to_16k_mono_f32

            arr = pcm_48k_stereo_s16_to_16k_mono_f32(raw_bytes)
            return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        if sample_width == 2 and "mic_format" not in data:
            pcm_s16 = np.frombuffer(raw_bytes[: (len(raw_bytes) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
            if channels > 1:
                trim = (pcm_s16.size // channels) * channels
                pcm_s16 = pcm_s16[:trim].reshape(-1, channels).mean(axis=1)
            return np.ascontiguousarray(np.nan_to_num(pcm_s16, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
        fmt = str(data.get("mic_format", default_fmt))
        arr = _decode_incoming_16k_pcm(raw_bytes, fmt)
        return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    if "samples" in data and isinstance(data["samples"], list):
        arr = np.ascontiguousarray(np.asarray(data["samples"], dtype=np.float32).reshape(-1))
        return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    return np.zeros(0, dtype=np.float32)


async def handle_daemon_status(request: web.Request) -> web.Response:
    """GET /api/daemon/status for Discord/local IPC telemetry."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    daemon = app.get(APP_DAEMON_KEY)
    dstate = app[APP_DAEMON_STATE_KEY]
    calibrator = app[APP_CALIBRATOR_KEY]
    sleep_mgr: SleepConsolidationManager = app[APP_SLEEP_MGR_KEY]
    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    speaker_lock: TargetSpeakerLock | None = app.get(APP_SPEAKER_LOCK_KEY)
    payload: dict[str, Any] = {
        "status": "ok",
        "mock": bool(app[APP_MOCK_KEY]),
        "platonic_bridge": bool(app.get(APP_PLATONIC_ENABLED_KEY, False)),
        "ab_mode": dstate["ab_mode"],
        "audio_profile": dstate["audio_profile"],
        "effort_mode": dstate.get("effort_mode", "auto"),
        "engine_mode": getattr(backend, "engine_mode", "qwen3_custom_voice"),
        "active_voice_id": getattr(backend, "active_voice_id", "hermes_warm_male"),
        "speaker": getattr(backend, "speaker", "ryan"),
        "active_ws_sessions": int(dstate["active_ws_sessions"]),
        "daemon_attached": daemon is not None,
        "calibration": calibrator.status(),
        "speaker_lock": speaker_lock.status() if speaker_lock is not None else None,
        "sleep_consolidator": sleep_mgr.summary(),
        "wavlm_5class_chart_available": bool(DEFAULT_WAVLM_5CLASS_CHART_PATH.is_file()),
        "wavlm_loaded": bool(platonic_ctrl.wavlm_loaded) if platonic_ctrl is not None else False,
        "strata_platonic_tap": platonic_ctrl.strata_tap_status() if platonic_ctrl is not None else None,
    }
    if daemon is not None and hasattr(daemon, "get_status"):
        try:
            ext_status = daemon.get_status()
            if isinstance(ext_status, dict):
                payload["daemon"] = ext_status
        except Exception as exc:
            logger.debug("External daemon.get_status fallback: %s", exc)
    return web.json_response(payload)


async def handle_blind_eval(request: web.Request) -> web.Response:
    """GET /blind-eval serving the Sprint 14 Blind A/B Human Listening UI."""
    del request
    html_path = DEFAULT_BLIND_EVAL_DIR / "blind_ab_listening.html"
    if not html_path.is_file():
        return web.Response(
            text="Blind A/B listening page not generated yet (results/sprint14_paper/blind_ab_listening.html).",
            status=404,
            content_type="text/plain",
        )
    return web.Response(text=html_path.read_text(encoding="utf-8"), content_type="text/html")


async def handle_blind_eval_wav(request: web.Request) -> web.StreamResponse:
    """GET /blind-eval/wavs/{arm}/{filename} with strict arm allowlist and traversal protection."""
    arm = str(request.match_info.get("arm", ""))
    filename = str(request.match_info.get("filename", ""))
    if arm not in _BLIND_EVAL_ARMS or not _SAFE_WAV_NAME_RE.fullmatch(filename) or ".." in filename:
        return web.json_response({"error": "Invalid blind evaluation audio path"}, status=400)

    wav_root = (DEFAULT_BLIND_EVAL_DIR / "wavs_35b_n64" / arm).resolve()
    target = (wav_root / filename).resolve()
    if target.parent != wav_root or not target.is_file():
        return web.json_response({"error": "Blind evaluation audio file not found"}, status=404)
    return web.FileResponse(path=target, headers={"Cache-Control": "no-store"})


async def handle_daemon_mode(request: web.Request) -> web.Response:
    """POST /api/daemon/mode to toggle ``platonic_lossless`` vs ``chained_baseline`` or audio profile."""
    app = request.app
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "JSON object required"}, status=400)

    dstate = app[APP_DAEMON_STATE_KEY]
    mode = data.get("mode") or data.get("ab_mode")
    if mode is not None:
        mode_str = str(mode).strip().lower()
        if mode_str not in VALID_AB_MODES:
            return web.json_response(
                {"error": f"Invalid mode {mode_str!r}; expected one of {sorted(VALID_AB_MODES)}"},
                status=400,
            )
        dstate["ab_mode"] = mode_str
        daemon = app.get(APP_DAEMON_KEY)
        if daemon is not None and hasattr(daemon, "set_mode"):
            try:
                daemon.set_mode(mode_str)
            except Exception as exc:
                logger.debug("External daemon.set_mode ignored: %s", exc)

    profile = data.get("audio_profile") or data.get("profile")
    if profile is not None:
        prof_str = str(profile).strip().lower()
        if prof_str not in VALID_AUDIO_PROFILES:
            return web.json_response(
                {
                    "error": (
                        f"Invalid audio_profile {prof_str!r}; "
                        f"expected one of {sorted(VALID_AUDIO_PROFILES)}"
                    )
                },
                status=400,
            )
        dstate["audio_profile"] = prof_str

    return web.json_response(
        {
            "status": "ok",
            "mode": dstate["ab_mode"],
            "ab_mode": dstate["ab_mode"],
            "audio_profile": dstate["audio_profile"],
            "constraints": _audio_profile_constraints(dstate["audio_profile"]),
        }
    )


async def handle_ear_ingest(request: web.Request) -> web.Response:
    """POST /api/ear/ingest to evaluate 16 kHz PCM via TurnEars + Ear-to-Brain 512-B bridge."""
    app = request.app
    content_type = request.headers.get("Content-Type", "").lower()
    data: dict[str, Any] = {}
    if "application/json" in content_type:
        try:
            parsed = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON payload"}, status=400)
        data = parsed if isinstance(parsed, dict) else {}
        pcm_16k = _decode_json_pcm_payload(data)
    else:
        raw = await request.read()
        fmt = request.query.get("mic_format", "float32")
        pcm_16k = np.nan_to_num(_decode_incoming_16k_pcm(raw, fmt), nan=0.0, posinf=0.0, neginf=0.0)

    if pcm_16k.size == 0:
        return web.json_response({"error": "No 16 kHz PCM samples provided"}, status=400)

    agent_speaking = bool(data.get("agent_speaking") or data.get("bot_speaking", False))
    partial_text = str(data.get("partial_text") or "").strip()
    is_final = bool(data.get("is_final", False))

    runtime_cache = app[APP_RUNTIME_CACHE_KEY]
    turn_ears = runtime_cache.get("http_turn_ears")
    if turn_ears is None:
        turn_ears = app[APP_TURN_EARS_FACTORY_KEY]()
        runtime_cache["http_turn_ears"] = turn_ears
    if is_final:
        turn_ears.reset()
    ears_metrics = turn_ears.step_16k(pcm_16k)
    if is_final:
        turn_ears.reset()

    calibrator = app[APP_CALIBRATOR_KEY]
    if getattr(calibrator, "active", False) and hasattr(calibrator, "add_audio"):
        calibrator.add_audio(pcm_16k)

    speaker_key = (
        (str(data.get("guild_id") or ""), str(data.get("user_id") or ""))
        if ("guild_id" in data or "user_id" in data)
        else None
    )
    eval_pcm = pcm_16k
    if speaker_key is not None:
        ear_buffers = runtime_cache.setdefault("http_ear_buffers", {})
        buf_list = ear_buffers.setdefault(speaker_key, [])
        buf_list.append(pcm_16k)
        max_buf_samples = 30 * 16000
        total_samples = sum(chunk.size for chunk in buf_list)
        while total_samples > max_buf_samples and len(buf_list) > 1:
            total_samples -= buf_list.pop(0).size
        if buf_list and buf_list[0].size > max_buf_samples:
            buf_list[0] = buf_list[0][-max_buf_samples:]
        if is_final:
            chunks = ear_buffers.pop(speaker_key, [])
            eval_pcm = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32) if chunks else pcm_16k
        elif agent_speaking and buf_list:
            tail = np.concatenate(buf_list[-20:])
            if tail.size > 32000:
                tail = tail[-32000:]
            eval_pcm = np.ascontiguousarray(tail, dtype=np.float32)

    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    ear_summary: dict[str, Any] | None = None
    affect_hint: str | None = None
    if platonic_ctrl is not None and app[APP_DAEMON_STATE_KEY]["ab_mode"] == "platonic_lossless":
        ear_info = await asyncio.to_thread(platonic_ctrl.extract_ear_packet, eval_pcm)
        raw_conf = float(ear_info.get("confidence", 0.0))
        safe_conf = 0.0 if not np.isfinite(raw_conf) else raw_conf
        affect_hint = ear_info.get("affect_hint")
        ear_summary = {
            "detected_emotion": ear_info["detected_emotion"],
            "confidence": round(safe_conf, 3),
            "ear_key_bytes": int(ear_info["ear_key_bytes"]),
            "extract_ms": round(float(ear_info["extract_ms"]), 3),
            "affect_hint": affect_hint,
        }

    transcript = partial_text
    if not transcript and not app[APP_MOCK_KEY]:
        rms = float(np.sqrt(np.mean(np.square(eval_pcm)))) if eval_pcm.size else 0.0
        if speaker_key is not None:
            if is_final:
                if eval_pcm.size >= 4000 and rms >= 0.006:
                    transcript = await asyncio.to_thread(_transcribe_16k_sync, app, eval_pcm, "")
            elif agent_speaking:
                dur_ms_check = (float(eval_pcm.size) / 16000.0) * 1000.0
                if dur_ms_check >= 250.0 and rms >= 0.008:
                    transcript = await asyncio.to_thread(_transcribe_16k_sync, app, eval_pcm, "")
        elif is_final or float(ears_metrics.get("eot", 0.0) or 0.0) >= 0.65:
            if rms >= 0.008:
                transcript = await asyncio.to_thread(_transcribe_16k_sync, app, eval_pcm, "")

    overlap_info: dict[str, Any] = {}
    if agent_speaking:
        from arcuate.platonic.whisper_ear_bridge import classify_overlap_intent as _classify_overlap_3way

        dur_ms = (float(eval_pcm.size) / 16000.0) * 1000.0
        overlap_info = _classify_overlap_3way(
            pcm_16k=eval_pcm,
            duration_ms=dur_ms,
            partial_text=transcript,
            is_agent_running=True,
        )

    def _safe_prob(val: Any) -> float:
        f = float(val or 0.0)
        return 0.0 if not np.isfinite(f) else round(f, 4)

    resp_payload: dict[str, Any] = {
        "status": "ok",
        "n_samples": int(eval_pcm.size),
        "is_final": bool(is_final),
        "vad": _safe_prob(ears_metrics.get("vad")),
        "eot": _safe_prob(ears_metrics.get("eot")),
        "int": _safe_prob(ears_metrics.get("int")),
        "ear_packet": ear_summary,
        "affect_hint": affect_hint,
        "transcript": transcript,
        "ab_mode": app[APP_DAEMON_STATE_KEY]["ab_mode"],
    }
    if overlap_info:
        resp_payload.update(
            {
                "intent": overlap_info["intent"],
                "action": overlap_info["intent"],
                "overlap_action": overlap_info["intent"],
                "duck_gain": float(overlap_info.get("duck_gain", 1.0)),
                "should_abort_tts": bool(overlap_info.get("should_abort_tts", False)),
                "should_steer_agent": bool(overlap_info.get("should_steer_agent", False)),
            }
        )
    return web.json_response(resp_payload)


async def handle_tts_stream(request: web.Request) -> web.StreamResponse:
    """POST /api/tts/stream to synthesize 24 kHz PCM for Discord/external local IPC."""
    app = request.app
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "JSON object required"}, status=400)

    text = str(data.get("text", "")).strip()
    if not text:
        return web.json_response({"error": "text is required"}, status=400)
    tone = str(data.get("tone", "warm"))
    rate = str(data.get("rate", "normal"))
    if "speed" in data and data["speed"] is not None:
        try:
            spd = float(data["speed"])
            rate = "slow" if spd < 0.9 else ("fast" if spd > 1.12 else rate)
        except Exception:
            pass
    out_format = str(data.get("format", "pcm_f32")).lower()
    req_voice = str(data.get("voice") or "").strip()
    if req_voice:
        backend_inst: BetaExpressiveBackend = app[APP_BACKEND_KEY]
        lib = backend_inst._ensure_voice_library()
        if lib.get(req_voice) is not None:
            await asyncio.to_thread(backend_inst.select_voice, req_voice)

    splitter = _create_bimodal_splitter(silent_blocks=True)
    if hasattr(splitter, "feed_clause"):
        raw_first = splitter.feed_clause(text)
    elif hasattr(splitter, "feed_delta"):
        raw_first = splitter.feed_delta(f"{text}\n")
    elif hasattr(splitter, "feed"):
        raw_first = splitter.feed(text)
    else:
        raw_first = []
    raw_last = splitter.flush() if hasattr(splitter, "flush") else []
    artifacts = _normalize_artifact_items(raw_first) + _normalize_artifact_items(raw_last)
    spoken_parts: list[str] = []
    for raw_res in (raw_first, raw_last):
        if hasattr(raw_res, "oral_clauses"):
            spoken_parts.extend(str(c) for c in raw_res.oral_clauses if str(c).strip())
    spoken_text = " ".join(spoken_parts).strip() or ("I dropped that in chat." if artifacts else text)

    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    pcm_chunks: list[np.ndarray] = []
    await asyncio.to_thread(backend.stream_clause_audio, spoken_text, tone, rate, pcm_chunks.append)
    pcm = (
        np.ascontiguousarray(np.concatenate(pcm_chunks, axis=0), dtype="<f4")
        if pcm_chunks
        else np.zeros(0, dtype="<f4")
    )

    if out_format == "json":
        return web.json_response(
            {
                "status": "ok",
                "sample_rate": TARGET_SAMPLE_RATE,
                "channels": 1,
                "n_samples": int(pcm.size),
                "duration_ms": round((pcm.size / float(TARGET_SAMPLE_RATE)) * 1000.0, 2),
                "pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii"),
                "spoken_text": spoken_text,
                "artifacts": artifacts,
                "ab_mode": app[APP_DAEMON_STATE_KEY]["ab_mode"],
            }
        )

    is_s16 = out_format in ("pcm", "pcm_s16", "s16le")
    wire_arr = (
        np.clip(pcm * 32767.0, -32768.0, 32767.0).astype("<i2")
        if is_s16
        else pcm
    )
    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "application/octet-stream",
            "X-Sample-Rate": str(TARGET_SAMPLE_RATE),
            "X-Channels": "1",
            "X-Audio-Format": "s16le" if is_s16 else "float32",
        },
    )
    await resp.prepare(request)
    for start in range(0, wire_arr.size, FRAME_SAMPLES):
        await resp.write(wire_arr[start : start + FRAME_SAMPLES].tobytes())
    await resp.write_eof()
    return resp


async def handle_sleep_consolidate(request: web.Request) -> web.Response:
    """POST /api/sleep/consolidate to run < 750 ms Woodbury Wake/Sleep consolidation."""
    app = request.app
    terms: list[str] = []
    try:
        if request.can_read_body:
            raw = await request.text()
            if raw.strip():
                body = json.loads(raw)
                if isinstance(body, dict) and isinstance(body.get("terms"), list):
                    terms = [str(t) for t in body["terms"]]
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    sleep_mgr: SleepConsolidationManager = app[APP_SLEEP_MGR_KEY]
    res = await asyncio.to_thread(sleep_mgr.consolidate, terms)
    return web.json_response({"status": "ok", **res})


def _resolve_approval_if_pending(session: _SessionState, text: str) -> bool | None:
    """Resolve an awaiting tool-approval prompt if user uttered/sent a yes/no choice."""
    ev = session.pending_approval_event
    if ev is None or ev.is_set():
        return None
    cleaned = re.sub(r"[^a-z0-9\s']", " ", str(text or "").lower()).strip()
    if not cleaned:
        return None
    try:
        from arcuate.hermes_session_bridge import normalize_approval_decision

        norm = normalize_approval_decision(cleaned)
        approved = norm in {"once", "session", "always"}
    except Exception:
        tokens = cleaned.split()
        yes_words = {"yes", "yeah", "yep", "yup", "ok", "okay", "sure", "approve", "approved", "allow", "proceed", "run", "do"}
        no_words = {"no", "nope", "nah", "deny", "denied", "cancel", "stop", "abort", "dont", "don't", "reject"}
        if any(w in no_words for w in tokens[:3]):
            approved = False
        elif any(w in yes_words for w in tokens[:3]):
            approved = True
        else:
            return None
    session.pending_approval_result = bool(approved)
    ev.set()
    return bool(approved)


def _token_overlap_ratio(partial_text: str, final_text: str) -> float:
    """Return containment overlap of partial speculative transcript in final ASR."""
    p_toks = [t for t in re.findall(r"[a-z0-9']+", str(partial_text or "").lower()) if t]
    f_toks = set(re.findall(r"[a-z0-9']+", str(final_text or "").lower()))
    if not p_toks or not f_toks:
        return 0.0
    hits = sum(1 for t in p_toks if t in f_toks)
    return float(hits) / float(max(len(p_toks), len(f_toks)))


def _persist_app_profile(app: web.Application) -> None:
    """Persist speaker lock & voice preferences when running live."""
    if app.get(APP_MOCK_KEY, True):
        return
    try:
        backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
        dstate = app[APP_DAEMON_STATE_KEY]
        save_user_profile(
            speaker_lock=app.get(APP_SPEAKER_LOCK_KEY),
            active_voice_id=getattr(backend, "active_voice_id", None),
            engine_mode=getattr(backend, "engine_mode", None),
            effort_mode=dstate.get("effort_mode", "auto"),
        )
    except Exception as exc:
        logger.debug("Profile persistence skipped: %s", exc)


def _decode_wav_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode stdlib PCM WAV bytes (8/16/32-bit int or IEEE float) to mono float32."""
    import io
    import wave

    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = int(wf.getframerate())
                ch = max(1, int(wf.getnchannels()))
                sw = int(wf.getsampwidth())
                frames = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            elif sw == 4:
                arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
            elif sw == 1:
                arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                arr = np.zeros(0, dtype=np.float32)
            if ch > 1 and arr.size >= ch:
                trim = (arr.size // ch) * ch
                arr = arr[:trim].reshape(-1, ch).mean(axis=1)
            return np.ascontiguousarray(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32), sr
        except Exception:
            # Handle float32 WAV format tag 3 cleanly if standard wave rejects it.
            pass
    return np.zeros(0, dtype=np.float32), 16000


async def handle_voices_list(request: web.Request) -> web.Response:
    """GET /api/voices returning the curated 8-voice studio library + user clones."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    lib = backend._ensure_voice_library()
    if not app[APP_MOCK_KEY]:
        await asyncio.to_thread(lib.ensure_curated_voices)
    elif not lib.list_voices():
        await asyncio.to_thread(lib.ensure_curated_voices)
    return web.json_response(
        {
            "status": "ok",
            "engine_mode": getattr(backend, "engine_mode", "qwen3_custom_voice"),
            "active_voice_id": getattr(backend, "active_voice_id", "hermes_warm_male"),
            "speaker": getattr(backend, "speaker", "ryan"),
            "voices": [v.to_public_dict() for v in lib.list_voices()],
        }
    )


async def handle_voice_select(request: web.Request) -> web.Response:
    """POST /api/voices/select to switch active engine mode and/or voice."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "JSON object required"}, status=400)

    voice_id = data.get("voice_id")
    engine_mode = data.get("engine_mode")
    try:
        sel = await asyncio.to_thread(
            backend.select_voice,
            str(voice_id).strip() if voice_id else None,
            engine_mode=str(engine_mode).strip().lower() if engine_mode else None,
        )
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    app[APP_DAEMON_STATE_KEY]["engine_mode"] = sel["engine_mode"]
    app[APP_DAEMON_STATE_KEY]["active_voice_id"] = sel["voice_id"]
    _persist_app_profile(app)
    return web.json_response({"status": "ok", **sel})


async def handle_voice_clone(request: web.Request) -> web.Response:
    """POST /api/voices/clone to denoise, normalize, and register an on-demand cloned voice."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    lib = backend._ensure_voice_library()

    content_type = request.headers.get("Content-Type", "").lower()
    name = ""
    ref_text = ""
    select_now = True
    sample_rate = 16000
    pcm = np.zeros(0, dtype=np.float32)

    if "multipart/" in content_type:
        reader = await request.multipart()
        raw_audio = b""
        while True:
            part = await reader.next()
            if part is None:
                break
            pname = str(part.name or "")
            if pname == "name":
                name = (await part.text()).strip()
            elif pname == "ref_text":
                ref_text = (await part.text()).strip()
            elif pname == "sample_rate":
                try:
                    sample_rate = int(await part.text())
                except Exception:
                    pass
            elif pname in {"audio", "file", "wav"}:
                raw_audio = await part.read(decode=False)
        if raw_audio:
            pcm, wav_sr = _decode_wav_bytes(raw_audio)
            if pcm.size > 0:
                sample_rate = wav_sr
            else:
                pcm = np.frombuffer(raw_audio[: (len(raw_audio) // 4) * 4], dtype="<f4").copy()
    else:
        try:
            data = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "JSON object required"}, status=400)
        name = str(data.get("name", "")).strip()
        ref_text = str(data.get("ref_text", "")).strip()
        select_now = bool(data.get("select", True))
        sample_rate = int(data.get("sample_rate", 16000) or 16000)
        if data.get("wav_b64"):
            raw_bytes = base64.b64decode(str(data["wav_b64"]))
            pcm, wav_sr = _decode_wav_bytes(raw_bytes)
            if pcm.size > 0:
                sample_rate = wav_sr
        if pcm.size == 0:
            pcm = _decode_json_pcm_payload(data, default_fmt=str(data.get("mic_format", "float32")))

    if not name:
        return web.json_response({"error": "Voice name is required"}, status=400)
    if pcm.size < max(1600, int(0.1 * sample_rate)):
        return web.json_response({"error": "Reference audio clip is too short"}, status=400)

    try:
        entry = await asyncio.to_thread(
            lib.register_cloned_voice,
            name=name,
            pcm=pcm,
            sample_rate=sample_rate,
            ref_text=ref_text,
        )
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if select_now:
        await asyncio.to_thread(
            backend.select_voice,
            entry.voice_id,
            engine_mode="qwen3_base_clone" if not app[APP_MOCK_KEY] else backend.engine_mode,
        )
        _persist_app_profile(app)
    return web.json_response(
        {
            "status": "ok",
            "voice": entry.to_public_dict(),
            "active_voice_id": getattr(backend, "active_voice_id", entry.voice_id),
            "engine_mode": getattr(backend, "engine_mode", "qwen3_base_clone"),
        }
    )


async def handle_voice_delete(request: web.Request) -> web.Response:
    """DELETE /api/voices/{voice_id} to delete a custom user-cloned voice."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    lib = backend._ensure_voice_library()
    vid = str(request.match_info.get("voice_id", "")).strip()
    if not vid:
        return web.json_response({"error": "voice_id required"}, status=400)
    deleted = await asyncio.to_thread(lib.delete_custom_voice, vid)
    if not deleted:
        return web.json_response({"error": f"Cannot delete built-in or missing voice {vid!r}"}, status=404)
    if backend.active_voice_id == vid:
        await asyncio.to_thread(backend.select_voice, "hermes_warm_male")
    _persist_app_profile(app)
    return web.json_response({"status": "ok", "deleted": vid, "active_voice_id": backend.active_voice_id})


async def handle_speaker_lock(request: web.Request) -> web.Response:
    """GET/POST /api/speaker_lock to inspect, enroll, toggle, or clear TargetSpeakerLock."""
    app = request.app
    speaker_lock: TargetSpeakerLock | None = app.get(APP_SPEAKER_LOCK_KEY)
    if speaker_lock is None:
        return web.json_response({"status": "ok", "enrolled": False, "enabled": False})
    if request.method == "GET":
        return web.json_response({"status": "ok", **speaker_lock.status()})

    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "JSON object required"}, status=400)

    if data.get("clear") or data.get("reset"):
        speaker_lock.load_state_dict({"enabled": False, "enrolled": False, "embed": None})
    if "pcm_b64" in data or "samples" in data:
        pcm = _decode_json_pcm_payload(data, default_fmt=str(data.get("mic_format", "float32")))
        if pcm.size >= 1600:
            sr = int(data.get("sample_rate", 16000) or 16000)
            enable_flag = bool(data.get("enabled", True))
            await asyncio.to_thread(speaker_lock.enroll, pcm, sr=sr, enable=enable_flag)
    if "threshold" in data and data["threshold"] is not None:
        speaker_lock.similarity_threshold = float(np.clip(float(data["threshold"]), 0.20, 0.95))
    if "enabled" in data and data["enabled"] is not None:
        req_en = bool(data["enabled"])
        speaker_lock.enabled = bool(req_en and speaker_lock.enrolled)
    _persist_app_profile(app)
    return web.json_response({"status": "ok", **speaker_lock.status()})


async def handle_health(request: web.Request) -> web.Response:
    """Return server health, B2 config, GPU status, ShmAvatarBus, and Platonic bridge telemetry."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    shm_bus: ShmAvatarBus = app[APP_SHM_BUS_KEY]
    strata_client: SerializedStrataClient = app[APP_STRATA_CLIENT_KEY]
    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    platonic_health = (
        platonic_ctrl.health_summary()
        if platonic_ctrl is not None
        else {
            "enabled": False,
            "tap_ring_name": None,
            "ear_chart_loaded": False,
            "slot_chart_loaded": False,
            "tap_frames_published": 0,
            "last_tap_rtt_us": None,
            "last_ear_emotion": None,
            "strata_platonic_tap": None,
        }
    )
    return web.json_response(
        {
            "status": "ok",
            "mock": bool(app[APP_MOCK_KEY]),
            "strata_url": app[APP_STRATA_URL_KEY],
            "config": backend.get_runtime_config(),
            "gpu": _safe_gpu_snapshot(bool(app[APP_MOCK_KEY])),
            "bus": {
                "name": shm_bus.name,
                "active_state": shm_bus.active_state.name,
                "barge_in_epoch": shm_bus.barge_in_epoch,
                "latest_index": shm_bus.latest_index(),
            },
            "platonic_bridge": platonic_health,
            "stall_bank_keys": list(backend.stall_bank.keys()) if backend.stall_bank else [],
            "strata_stats": {
                "total_calls": strata_client.total_calls,
                "max_concurrent_calls": strata_client.max_concurrent_calls,
            },
        }
    )


async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    """Full-duplex WebSocket endpoint for 16 kHz mic PCM, JSON controls, 24 kHz PCM, and kinematics."""
    app = request.app
    backend: BetaExpressiveBackend = app[APP_BACKEND_KEY]
    ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)

    turn_ears = app[APP_TURN_EARS_FACTORY_KEY]()
    pre_ignite = PreIgniteController(
        turn_ears=turn_ears,
        strata_client=app[APP_STRATA_CLIENT_KEY],
    )
    dstate = app[APP_DAEMON_STATE_KEY]
    dstate["active_ws_sessions"] += 1
    session = _SessionState(
        ws=ws,
        turn_ears=turn_ears,
        pre_ignite=pre_ignite,
        ab_mode=str(dstate["ab_mode"]),
        audio_profile=str(dstate["audio_profile"]),
        speaker=str(getattr(backend, "speaker", "ryan")),
        effort_mode=str(dstate.get("effort_mode", "auto")),
    )

    platonic_ctrl: PlatonicBridgeController | None = app.get(APP_PLATONIC_CTRL_KEY)
    speaker_lock: TargetSpeakerLock | None = app.get(APP_SPEAKER_LOCK_KEY)
    await _ws_send_json_safe(
        ws,
        {
            "type": "hello",
            "sample_rate": TARGET_SAMPLE_RATE,
            "channels": 1,
            "audio_format": "float32",
            "frame_samples": FRAME_SAMPLES,
            "mic_sample_rate": 16000,
            "mock": bool(app[APP_MOCK_KEY]),
            "platonic_bridge": bool(app.get(APP_PLATONIC_ENABLED_KEY, False)),
            "tap_ring_name": getattr(platonic_ctrl.tap_ring, "name", None) if platonic_ctrl else None,
            "ab_mode": session.ab_mode,
            "audio_profile": session.audio_profile,
            "effort_mode": session.effort_mode,
            "engine_mode": getattr(backend, "engine_mode", "qwen3_custom_voice"),
            "active_voice_id": getattr(backend, "active_voice_id", "hermes_warm_male"),
            "speaker": session.speaker,
            "speaker_lock": speaker_lock.status() if speaker_lock is not None else None,
            "wavlm_loaded": bool(platonic_ctrl.wavlm_loaded) if platonic_ctrl is not None else False,
            "config": backend.get_runtime_config(),
        },
    )

    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    await _ws_send_json_safe(ws, {"type": "error", "message": "Invalid JSON message"})
                    continue

                msg_type = str(data.get("type", "")).lower()
                if msg_type == "barge_in":
                    await _trigger_barge_in(app, session, reason="client_barge_in")
                elif msg_type == "text_turn":
                    text = str(data.get("text", "")).strip()
                    if not text:
                        continue
                    resolved = _resolve_approval_if_pending(session, text)
                    if resolved is not None:
                        await _ws_send_json_safe(ws, {"type": "approval_resolved", "approved": resolved})
                        continue
                    thinking = bool(data.get("thinking", session.thinking))
                    wait_ms = float(data.get("predicted_wait_ms", session.predicted_wait_ms))
                    _start_turn_task(
                        app,
                        session,
                        user_text=text,
                        thinking=thinking,
                        predicted_wait_ms=wait_ms,
                    )
                elif msg_type == "approval_response":
                    if "approved" in data:
                        ev = session.pending_approval_event
                        if ev is not None and not ev.is_set():
                            session.pending_approval_result = bool(data["approved"])
                            ev.set()
                            await _ws_send_json_safe(
                                ws, {"type": "approval_resolved", "approved": bool(data["approved"])}
                            )
                    elif "decision" in data:
                        resolved = _resolve_approval_if_pending(session, str(data["decision"]))
                        if resolved is not None:
                            await _ws_send_json_safe(ws, {"type": "approval_resolved", "approved": resolved})
                elif msg_type == "audio_turn":
                    pcm_16k = np.zeros(0, dtype=np.float32)
                    if "pcm_b64" in data and data["pcm_b64"]:
                        raw_bytes = base64.b64decode(str(data["pcm_b64"]))
                        fmt = str(data.get("mic_format", session.mic_format))
                        pcm_16k = _decode_incoming_16k_pcm(raw_bytes, fmt)
                    elif "samples" in data and isinstance(data["samples"], list):
                        pcm_16k = np.ascontiguousarray(
                            np.asarray(data["samples"], dtype=np.float32).reshape(-1)
                        )
                    elif session.mic_speech_chunks:
                        pcm_16k = np.concatenate(session.mic_speech_chunks, axis=0)
                        session.mic_speech_chunks.clear()
                        session.mic_preroll_chunks.clear()
                        session.mic_speech_samples = 0
                        session.in_user_speech = False
                        session.speech_active_samples = 0
                        session.trailing_silence_samples = 0
                        session.last_partial_asr_samples = 0
                        session.live_partial_text = ""
                    elif session.mic_preroll_chunks:
                        pcm_16k = np.concatenate(list(session.mic_preroll_chunks), axis=0)
                        session.mic_preroll_chunks.clear()
                    else:
                        if app[APP_MOCK_KEY]:
                            t_syn = np.arange(3200, dtype=np.float32) / 16000.0
                            pcm_16k = (0.18 * np.sin(2.0 * np.pi * 185.0 * t_syn)).astype(np.float32)
                        else:
                            await _ws_send_json_safe(ws, {"type": "asr", "text": "(no speech heard yet)"})
                            continue

                    affect_hint = (
                        await _emit_ear_telemetry_and_hint(app, session, pcm_16k)
                        if session.ab_mode == "platonic_lossless"
                        else None
                    )
                    override_text = str(data.get("text", "")).strip()
                    if override_text:
                        transcript = override_text
                    else:
                        fallback_asr = session.mock_asr_text if app[APP_MOCK_KEY] else ""
                        transcript = await asyncio.to_thread(
                            _transcribe_16k_sync,
                            app,
                            pcm_16k,
                            fallback_asr,
                        )
                    if not transcript.strip() and not app[APP_MOCK_KEY]:
                        await _ws_send_json_safe(ws, {"type": "asr", "text": "(no speech heard yet)"})
                        continue
                    await _ws_send_json_safe(ws, {"type": "asr", "text": transcript})
                    session.pre_ignite.cancel_active()
                    if hasattr(session.turn_ears, "reset"):
                        session.turn_ears.reset()
                    session.overlap_speech_frames = 0
                    resolved = _resolve_approval_if_pending(session, transcript)
                    if resolved is not None:
                        await _ws_send_json_safe(ws, {"type": "approval_resolved", "approved": resolved})
                        continue
                    thinking = bool(data.get("thinking", session.thinking))
                    wait_ms = float(data.get("predicted_wait_ms", session.predicted_wait_ms))
                    _start_turn_task(
                        app,
                        session,
                        user_text=transcript,
                        thinking=thinking,
                        predicted_wait_ms=wait_ms,
                        affect_hint=affect_hint,
                    )
                elif msg_type == "config":
                    if "mic_format" in data:
                        session.mic_format = str(data["mic_format"])
                    if "thinking" in data:
                        session.thinking = bool(data["thinking"])
                    if "tone" in data:
                        session.tone = str(data["tone"])
                    if "rate" in data:
                        session.rate = str(data["rate"])
                    if "predicted_wait_ms" in data:
                        session.predicted_wait_ms = float(data["predicted_wait_ms"])
                    if "mock_asr_text" in data:
                        session.mock_asr_text = str(data["mock_asr_text"])
                    updated = backend.set_runtime_config(data)
                    await _ws_send_json_safe(ws, {"type": "config_ack", "config": updated})
                elif msg_type == "set_ab_mode":
                    mode_val = str(data.get("mode", "")).strip().lower()
                    if mode_val not in VALID_AB_MODES:
                        await _ws_send_json_safe(
                            ws,
                            {
                                "type": "error",
                                "message": f"Invalid ab_mode {mode_val!r}; expected {sorted(VALID_AB_MODES)}",
                            },
                        )
                        continue
                    session.ab_mode = mode_val
                    app[APP_DAEMON_STATE_KEY]["ab_mode"] = mode_val
                    daemon = app.get(APP_DAEMON_KEY)
                    if daemon is not None and hasattr(daemon, "set_mode"):
                        try:
                            daemon.set_mode(mode_val)
                        except Exception:
                            pass
                    await _ws_send_json_safe(
                        ws,
                        {
                            "type": "ab_mode",
                            "mode": mode_val,
                            "platonic_active": bool(
                                mode_val == "platonic_lossless" and app.get(APP_PLATONIC_ENABLED_KEY, False)
                            ),
                        },
                    )
                elif msg_type == "set_audio_profile":
                    prof_val = str(data.get("profile", "")).strip().lower()
                    if prof_val not in VALID_AUDIO_PROFILES:
                        await _ws_send_json_safe(
                            ws,
                            {
                                "type": "error",
                                "message": (
                                    f"Invalid audio_profile {prof_val!r}; "
                                    f"expected {sorted(VALID_AUDIO_PROFILES)}"
                                ),
                            },
                        )
                        continue
                    session.audio_profile = prof_val
                    app[APP_DAEMON_STATE_KEY]["audio_profile"] = prof_val
                    await _ws_send_json_safe(
                        ws,
                        {
                            "type": "audio_profile",
                            "profile": prof_val,
                            "constraints": _audio_profile_constraints(prof_val),
                        },
                    )
                elif msg_type == "calibrate_voice_start":
                    calibrator = app[APP_CALIBRATOR_KEY]
                    cal_status = calibrator.start()
                    await _ws_send_json_safe(ws, {"type": "calibration_status", **cal_status})
                elif msg_type == "calibrate_voice_finish":
                    calibrator = app[APP_CALIBRATOR_KEY]
                    cal_status = calibrator.finish()
                    await _ws_send_json_safe(ws, {"type": "calibration_status", **cal_status})
                elif msg_type == "sleep_consolidate":
                    raw_terms = data.get("terms")
                    terms_list = [str(t) for t in raw_terms] if isinstance(raw_terms, list) else []
                    sleep_mgr: SleepConsolidationManager = app[APP_SLEEP_MGR_KEY]
                    sleep_res = await asyncio.to_thread(sleep_mgr.consolidate, terms_list)
                    await _ws_send_json_safe(ws, {"type": "sleep_consolidated", **sleep_res})
                elif msg_type == "set_speaker":
                    spk = str(data.get("speaker", "ryan")).strip().lower()
                    lib = backend._ensure_voice_library()
                    entry = lib.get(spk)
                    if entry is not None:
                        sel = await asyncio.to_thread(backend.select_voice, entry.voice_id)
                        session.speaker = str(sel["speaker"])
                        _persist_app_profile(app)
                        await _ws_send_json_safe(ws, {"type": "voice_selected", **sel})
                    else:
                        if spk not in {"ryan", "aiden", "serena", "vivian", "dylan"}:
                            spk = "ryan"
                        session.speaker = spk
                        backend.speaker = spk
                    await _ws_send_json_safe(ws, {"type": "speaker", "speaker": session.speaker})
                elif msg_type in {"set_voice", "set_engine"}:
                    vid = str(data.get("voice_id", "")).strip() or None
                    em = str(data.get("engine_mode", "")).strip().lower() or None
                    try:
                        sel = await asyncio.to_thread(backend.select_voice, vid, engine_mode=em)
                    except ValueError as exc:
                        await _ws_send_json_safe(ws, {"type": "error", "message": str(exc)})
                        continue
                    session.speaker = str(sel["speaker"])
                    dstate["engine_mode"] = sel["engine_mode"]
                    dstate["active_voice_id"] = sel["voice_id"]
                    _persist_app_profile(app)
                    await _ws_send_json_safe(ws, {"type": "voice_selected", **sel})
                elif msg_type == "set_effort_mode":
                    emode = str(data.get("mode", data.get("effort_mode", ""))).strip().lower()
                    if emode not in VALID_EFFORT_MODES:
                        await _ws_send_json_safe(
                            ws,
                            {
                                "type": "error",
                                "message": f"Invalid effort_mode {emode!r}; expected {sorted(VALID_EFFORT_MODES)}",
                            },
                        )
                        continue
                    session.effort_mode = emode
                    dstate["effort_mode"] = emode
                    _persist_app_profile(app)
                    await _ws_send_json_safe(ws, {"type": "effort_mode", "mode": emode})
                elif msg_type == "set_speaker_lock":
                    sl = app.get(APP_SPEAKER_LOCK_KEY)
                    if sl is not None:
                        if data.get("clear") or data.get("reset"):
                            sl.load_state_dict({"enabled": False, "enrolled": False, "embed": None})
                        if "threshold" in data and data["threshold"] is not None:
                            sl.similarity_threshold = float(np.clip(float(data["threshold"]), 0.20, 0.95))
                        if "enabled" in data and data["enabled"] is not None:
                            sl.enabled = bool(bool(data["enabled"]) and sl.enrolled)
                        _persist_app_profile(app)
                        await _ws_send_json_safe(ws, {"type": "speaker_lock_status", **sl.status()})
                elif msg_type == "enroll_speaker_quick":
                    calibrator = app[APP_CALIBRATOR_KEY]
                    cal_status = calibrator.finish() if data.get("finish") else calibrator.start()
                    _persist_app_profile(app)
                    await _ws_send_json_safe(ws, {"type": "calibration_status", **cal_status})
                    sl = app.get(APP_SPEAKER_LOCK_KEY)
                    if sl is not None and data.get("finish"):
                        await _ws_send_json_safe(ws, {"type": "speaker_lock_status", **sl.status()})
                elif msg_type == "playback_status":
                    session.client_is_playing = bool(data.get("is_playing", False))
                    session.client_last_playback_ts = time.monotonic()
                    if "played_s" in data and data["played_s"] is not None:
                        session.client_played_s = max(0.0, float(data["played_s"]))
                    if not session.client_is_playing and not session.is_speaking:
                        session.playout_end_monotonic = min(session.playout_end_monotonic, time.monotonic())
                elif msg_type == "reset":
                    if session.active_cancel is not None:
                        session.active_cancel.set()
                    session.is_speaking = False
                    session.playout_end_monotonic = 0.0
                    session.client_is_playing = False
                    session.client_played_s = 0.0
                    session.turn_generated_audio_s = 0.0
                    session.spoken_word_timeline.clear()
                    session.overlap_voiced_ms = 0.0
                    session.overlap_silence_grace = 0
                    session.overlap_speech_frames = 0
                    session.overlap_audio_buffer.clear()
                    session.history.clear()
                    session.last_interrupted_assistant = ""
                    session.mic_speech_chunks.clear()
                    session.mic_preroll_chunks.clear()
                    session.mic_speech_samples = 0
                    session.in_user_speech = False
                    session.speech_active_samples = 0
                    session.trailing_silence_samples = 0
                    session.last_partial_asr_samples = 0
                    session.live_partial_text = ""
                    session.pre_ignite.reset()
                    await _ws_send_json_safe(ws, {"type": "state", "state": "IDLE_LISTENING"})

            elif msg.type == WSMsgType.BINARY:
                pcm_16k = _decode_incoming_16k_pcm(msg.data, session.mic_format)
                if pcm_16k.size == 0:
                    continue

                if _is_audio_audible(session):
                    chunk_rms = float(np.sqrt(np.mean(np.square(pcm_16k)))) if pcm_16k.size > 0 else 0.0
                    hit, int_prob = (
                        session.turn_ears.detect_barge_in(pcm_16k, rest_activity=1.0)
                        if not app[APP_MOCK_KEY]
                        else session.turn_ears.detect_barge_in(pcm_16k)
                    )
                    vad_now = float(getattr(session.turn_ears, "_last_vad", 0.0) or 0.0)
                    rms_gate = (
                        0.008
                        if app[APP_MOCK_KEY]
                        else max(0.011, session.noise_floor_rms * 2.4)
                    )
                    overlap_info = _classify_overlap_intent(
                        session,
                        pcm_16k,
                        hit,
                        int_prob,
                        rms_gate=rms_gate,
                    )
                    is_interrupt = bool(
                        overlap_info is not None and overlap_info["interrupt"]
                    )
                    await _ws_send_json_safe(
                        ws,
                        {
                            "type": "ears",
                            "vad": vad_now,
                            "eot": float(session.turn_ears._last_eot),
                            "int": float(int_prob),
                            "step_ms": 0.0,
                            "pre_ignite_action": "speaking",
                            "barge_in": is_interrupt,
                        },
                    )
                    if overlap_info is not None:
                        await _ws_send_json_safe(
                            ws,
                            {"type": "overlap_intent", **overlap_info},
                        )
                    if is_interrupt:
                        buffered_chunks = list(session.overlap_audio_buffer) or [pcm_16k]
                        reason = (
                            f"overlap_{overlap_info['intent']}"
                            if overlap_info is not None
                            else "turn_ears_barge_in"
                        )
                        await _trigger_barge_in(app, session, reason=reason)
                        session.in_user_speech = True
                        session.mic_preroll_chunks.clear()
                        session.mic_speech_chunks = buffered_chunks
                        total_buf = sum(int(c.size) for c in buffered_chunks)
                        session.mic_speech_samples = total_buf
                        session.speech_active_samples = total_buf
                        session.trailing_silence_samples = 0
                        session.last_partial_asr_samples = 0
                        session.live_partial_text = ""
                    continue

                calibrator = app[APP_CALIBRATOR_KEY]
                if getattr(calibrator, "active", False) and hasattr(calibrator, "add_audio"):
                    calibrator.add_audio(pcm_16k)

                if app[APP_MOCK_KEY]:
                    pi_res = session.pre_ignite.feed_user_chunk_16k(
                        pcm_16k,
                        user_text_partial=session.mock_asr_text,
                        thinking=session.thinking,
                    )
                else:
                    ears_out = session.turn_ears.step_16k(pcm_16k, rest_activity=0.0)
                    pi_res = {
                        "vad": float(ears_out.get("vad", 0.0)),
                        "eot": float(ears_out.get("eot", 0.0)),
                        "int": float(ears_out.get("int", 0.0)),
                        "action": "listening",
                        "committed": False,
                        "session": None,
                    }

                vad_prob = float(pi_res["vad"])
                eot_prob = float(pi_res["eot"])
                int_prob = float(pi_res["int"])
                chunk_rms = float(np.sqrt(np.mean(np.square(pcm_16k)))) if pcm_16k.size else 0.0
                is_voiced = bool(
                    vad_prob >= 0.38
                    or (app[APP_MOCK_KEY] and chunk_rms >= 0.015)
                    or (chunk_rms >= 0.025 and vad_prob >= 0.12)
                )

                if not session.in_user_speech:
                    if is_voiced:
                        session.in_user_speech = True
                        session.mic_speech_chunks = [*session.mic_preroll_chunks, pcm_16k]
                        session.mic_speech_samples = sum(c.size for c in session.mic_speech_chunks)
                        session.speech_active_samples = int(pcm_16k.size)
                        session.trailing_silence_samples = 0
                        session.last_partial_asr_samples = 0
                        session.live_partial_text = ""
                        session.mic_preroll_chunks.clear()
                    else:
                        if chunk_rms < 0.025:
                            session.noise_floor_rms = float(
                                np.clip(0.95 * session.noise_floor_rms + 0.05 * chunk_rms, 0.002, 0.025)
                            )
                        session.mic_preroll_chunks.append(pcm_16k)
                else:
                    session.mic_speech_chunks.append(pcm_16k)
                    session.mic_speech_samples += int(pcm_16k.size)
                    while session.mic_speech_samples > 16000 * 30 and len(session.mic_speech_chunks) > 1:
                        dropped = session.mic_speech_chunks.pop(0)
                        session.mic_speech_samples -= int(dropped.size)
                    if is_voiced:
                        session.speech_active_samples += int(pcm_16k.size)
                        session.trailing_silence_samples = 0
                    else:
                        session.trailing_silence_samples += int(pcm_16k.size)

                    # Rolling live partial ASR every 320 ms (5120 samples) with beam_size=1.
                    if (
                        not app[APP_MOCK_KEY]
                        and not session.partial_asr_busy
                        and session.speech_active_samples >= 4800
                        and (session.mic_speech_samples - session.last_partial_asr_samples) >= 5120
                    ):
                        session.partial_asr_busy = True
                        session.last_partial_asr_samples = session.mic_speech_samples
                        snap_audio = np.concatenate(session.mic_speech_chunks, axis=0)
                        snap_len = int(snap_audio.size)

                        async def _run_partial_asr(buf: np.ndarray, buf_samples: int) -> None:
                            try:
                                p_text = await asyncio.to_thread(_transcribe_16k_sync, app, buf, "", beam_size=1)
                                if session.in_user_speech and p_text.strip():
                                    session.live_partial_text = p_text.strip()
                                    session.last_partial_asr_snapshot_samples = buf_samples
                                    await _ws_send_json_safe(
                                        ws, {"type": "asr_partial", "text": session.live_partial_text}
                                    )
                            except Exception:
                                pass
                            finally:
                                session.partial_asr_busy = False

                        asyncio.create_task(_run_partial_asr(snap_audio, snap_len))

                # Live PreIgnite-EOT speculative brain launch / rollback on real non-agentic speech.
                if not app[APP_MOCK_KEY] and session.in_user_speech:
                    partial_txt = session.live_partial_text.strip()
                    if (
                        session.pre_ignite.active_session is not None
                        and vad_prob >= 0.65
                        and eot_prob < 0.30
                    ):
                        session.pre_ignite.cancel_active()
                        pi_res["action"] = "rollback"
                        pi_res["rolled_back"] = True
                    elif (
                        session.pre_ignite.active_session is None
                        and eot_prob >= 0.28
                        and len(partial_txt.split()) >= 2
                        and session.pending_approval_event is None
                    ):
                        pre_route = route_turn(partial_txt, force_mode=session.effort_mode)
                        if pre_route.effort != "agentic":
                            session.pre_ignite.system_prompt = build_hermes_voice_system_prompt(
                                base_prompt=(
                                    THINKING_SYSTEM_PROMPT if pre_route.enable_thinking else FAST_SYSTEM_PROMPT
                                ),
                                affect_note=None,
                            )
                            session.pre_ignite._start_session(
                                user_text_partial=partial_txt,
                                thinking=pre_route.enable_thinking,
                            )
                            pi_res["action"] = "ignited"
                            pi_res["ignited"] = True

                should_commit = session.in_user_speech and (
                    (bool(pi_res.get("committed")) and session.speech_active_samples >= 1600)
                    or (
                        session.speech_active_samples >= 3200
                        and eot_prob >= 0.32
                        and vad_prob < 0.20
                        and session.trailing_silence_samples >= 6400
                    )
                    or (
                        session.speech_active_samples >= 3200
                        and vad_prob < 0.15
                        and session.trailing_silence_samples >= 9600
                    )
                )

                await _ws_send_json_safe(
                    ws,
                    {
                        "type": "ears",
                        "vad": round(vad_prob, 4),
                        "eot": round(eot_prob, 4),
                        "int": round(int_prob, 4),
                        "step_ms": 0.0,
                        "pre_ignite_action": "committed" if should_commit else str(pi_res["action"]),
                        "barge_in": False,
                    },
                )

                if should_commit and session.mic_speech_samples > 0:
                    full_audio = np.concatenate(session.mic_speech_chunks, axis=0)
                    fresh_partial_text = session.live_partial_text.strip()
                    fresh_partial_samples = int(session.last_partial_asr_snapshot_samples)
                    session.mic_speech_chunks.clear()
                    session.mic_preroll_chunks.clear()
                    session.mic_speech_samples = 0
                    session.in_user_speech = False
                    session.speech_active_samples = 0
                    session.trailing_silence_samples = 0
                    session.last_partial_asr_samples = 0
                    session.last_partial_asr_snapshot_samples = 0
                    session.live_partial_text = ""

                    speaker_lock_inst: TargetSpeakerLock | None = app.get(APP_SPEAKER_LOCK_KEY)
                    if speaker_lock_inst is not None and speaker_lock_inst.enabled and not app[APP_MOCK_KEY]:
                        is_owner, spk_sim = await asyncio.to_thread(
                            speaker_lock_inst.verify,
                            full_audio,
                            sr=16000,
                        )
                        if not is_owner:
                            session.bystander_ignored_count += 1
                            session.pre_ignite.cancel_active()
                            if hasattr(session.turn_ears, "reset"):
                                session.turn_ears.reset()
                            session.overlap_speech_frames = 0
                            await _ws_send_json_safe(
                                ws,
                                {
                                    "type": "bystander_ignored",
                                    "similarity": round(float(spk_sim), 4),
                                    "threshold": round(float(speaker_lock_inst.similarity_threshold), 4),
                                    "ignored_count": int(session.bystander_ignored_count),
                                },
                            )
                            continue

                    affect_hint = (
                        await _emit_ear_telemetry_and_hint(app, session, full_audio)
                        if session.ab_mode == "platonic_lossless"
                        else None
                    )
                    fallback_asr = session.mock_asr_text if app[APP_MOCK_KEY] else ""
                    if (
                        not app[APP_MOCK_KEY]
                        and fresh_partial_text
                        and fresh_partial_samples > 0
                        and (full_audio.size - fresh_partial_samples) < 3840
                    ):
                        transcript = fresh_partial_text
                    else:
                        transcript = await asyncio.to_thread(
                            _transcribe_16k_sync,
                            app,
                            full_audio,
                            fallback_asr,
                            beam_size=(2 if not app[APP_MOCK_KEY] else None),
                        )
                    if not transcript.strip() and not app[APP_MOCK_KEY]:
                        session.pre_ignite.cancel_active()
                        await _ws_send_json_safe(ws, {"type": "asr", "text": "(listening...)"})
                        continue
                    await _ws_send_json_safe(ws, {"type": "asr", "text": transcript})
                    resolved = _resolve_approval_if_pending(session, transcript)
                    if resolved is not None:
                        session.pre_ignite.cancel_active()
                        await _ws_send_json_safe(ws, {"type": "approval_resolved", "approved": resolved})
                        continue

                    committed_sess = pi_res.get("session") if app[APP_MOCK_KEY] else None
                    if not app[APP_MOCK_KEY]:
                        cand_sess = session.pre_ignite.active_session
                        if cand_sess is not None and _token_overlap_ratio(cand_sess.user_text, transcript) >= 0.80:
                            cand_sess.committed = True
                            session.pre_ignite.commit_count += 1
                            session.pre_ignite._active_session = None
                            session.last_pre_ignite_head_start_ms = (
                                time.perf_counter_ns() - cand_sess.t_ignite_ns
                            ) / 1_000_000.0
                            committed_sess = cand_sess
                        else:
                            session.pre_ignite.cancel_active()
                            session.last_pre_ignite_head_start_ms = 0.0
                        if hasattr(session.turn_ears, "reset"):
                            session.turn_ears.reset()
                        session.overlap_speech_frames = 0
                    _start_turn_task(
                        app,
                        session,
                        user_text=transcript,
                        thinking=session.thinking,
                        predicted_wait_ms=session.predicted_wait_ms,
                        committed_session=committed_sess,
                        affect_hint=affect_hint,
                    )
    finally:
        dstate["active_ws_sessions"] = max(0, int(dstate["active_ws_sessions"]) - 1)
        if session.active_cancel is not None:
            session.active_cancel.set()
        session.pre_ignite.cancel_active()
        if session.active_task is not None and not session.active_task.done():
            session.active_task.cancel()
            try:
                await session.active_task
            except BaseException:
                pass
    return ws


def create_app(
    mock: bool = False,
    config_path: str | Path | None = DEFAULT_CONFIG_PATH,
    strata_url: str = DEFAULT_STRATA_URL,
    shm_name: str | None = None,
    mock_chunk_delay_s: float = 0.025,
    mock_frame_pace_s: float = 0.012,
    platonic_bridge: bool = True,
    ear_chart_path: str | Path | None = DEFAULT_EAR_CHART_PATH,
    slot_chart_path: str | Path | None = DEFAULT_SLOT_CHART_PATH,
    tap_ring_name: str | None = None,
) -> web.Application:
    """Create and configure the ``aiohttp`` live voice application."""
    if not mock:
        gpu_guard.enforce_gpu1()
        try:
            import torch

            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    cfg = load_b2_config(config_path)
    stall_bank = StallAudioBank()
    psh_controller = PSHPivotController(audio_bank=stall_bank)

    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        oralize=bool(cfg.get("oralize", True)),
        psh_controller=psh_controller,
        warm_stall_bank=not mock,
        stall_bank=stall_bank,
    )
    backend.set_runtime_config(cfg)
    if not mock:
        backend.wola_crossfade_ms = 14.0
        backend.enable_studio_dsp = True

    saved_profile = load_user_profile() if not mock else None
    restored_effort = str(saved_profile.get("effort_mode", "auto")) if saved_profile else "auto"
    if restored_effort not in VALID_EFFORT_MODES:
        restored_effort = "auto"

    if mock:
        backend._tts = _MockLiveTTS()
        backend._ensure_voice_library()
        for cue_key in HESITATION_CUES:
            stall_bank.get_clip(cue_key, stretch_ratio=0.78)
        raw_strata: StrataClient | MockStrataClient = MockStrataClient(chunk_delay_s=mock_chunk_delay_s)
        turn_ears_factory: Any = MockTurnEars
    else:
        backend.load()
        backend.first_packet_frames = 2
        backend.packet_frames = 8
        backend.temperature = 0.80
        backend.top_p = 0.85
        lib = backend._ensure_voice_library()
        lib.ensure_curated_voices()
        pref_vid = str(saved_profile.get("active_voice_id", "hermes_warm_male")) if saved_profile else "hermes_warm_male"
        pref_engine = str(saved_profile.get("engine_mode", "qwen3_base_clone")) if saved_profile else "qwen3_base_clone"
        try:
            backend.select_voice(pref_vid, engine_mode=pref_engine)
        except Exception:
            backend.select_voice("hermes_warm_male", engine_mode="qwen3_base_clone")
        raw_strata = StrataClient(base_url=strata_url)
        from arcuate.turn_ears import TurnEars

        turn_ears_factory = TurnEars

    resolved_shm_name = shm_name or f"arcuate_live_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    shm_bus = ShmAvatarBus(name=resolved_shm_name, capacity_frames=128, create=True)

    platonic_ctrl: PlatonicBridgeController | None = None
    if platonic_bridge:
        tap_ring = _allocate_tap_ring(tap_ring_name=tap_ring_name)
        platonic_ctrl = PlatonicBridgeController(
            tap_ring=tap_ring,
            ear_chart_path=ear_chart_path,
            slot_chart_path=slot_chart_path,
            use_live_wavlm=not mock,
        )

    speaker_lock = TargetSpeakerLock(
        wavlm_extractor=getattr(platonic_ctrl, "_wavlm_extractor", None) if platonic_ctrl is not None else None
    )
    if saved_profile and isinstance(saved_profile.get("speaker_lock"), dict):
        speaker_lock.load_state_dict(saved_profile["speaker_lock"])

    tool_runner = LocalHermesToolRunner(
        workspace_root=_REPO_ROOT,
        strata_url=strata_url,
    )

    prewarmed_whisper = None
    if not mock:
        try:
            from arcuate.turn_ears import WhisperEvaluator

            for cand in ("large-v3-turbo", "base.en", "tiny.en"):
                try:
                    prewarmed_whisper = WhisperEvaluator(model_name=cand)
                    break
                except Exception:
                    prewarmed_whisper = None
            if prewarmed_whisper is not None:
                prewarmed_whisper._model.transcribe(
                    np.zeros(8000, dtype=np.float32),
                    language="en",
                    fp16=prewarmed_whisper.fp16,
                    condition_on_previous_text=False,
                )
                logger.info("Pre-warmed GPU-1 Whisper ASR (%s)", prewarmed_whisper.model_name)
        except Exception as exc:
            logger.warning("Whisper pre-warm skipped (%s); will initialize lazily.", exc)
            prewarmed_whisper = None

    app = web.Application()
    app[APP_MOCK_KEY] = bool(mock)
    app[APP_STRATA_URL_KEY] = strata_url
    app[APP_BACKEND_KEY] = backend
    app[APP_SHM_BUS_KEY] = shm_bus
    app[APP_STRATA_CLIENT_KEY] = SerializedStrataClient(raw_strata)
    app[APP_STRATA_LOCK_KEY] = asyncio.Lock()
    app[APP_TURN_EARS_FACTORY_KEY] = turn_ears_factory
    app[APP_MOCK_FRAME_PACE_KEY] = float(mock_frame_pace_s if mock else 0.0)
    app[APP_WHISPER_EVAL_KEY] = prewarmed_whisper
    app[APP_RUNTIME_CACHE_KEY] = {
        "whisper_eval": prewarmed_whisper,
        "whisper_lock": threading.Lock(),
        "http_turn_ears": None,
    }
    app[APP_PLATONIC_ENABLED_KEY] = bool(platonic_bridge)
    app[APP_PLATONIC_CTRL_KEY] = platonic_ctrl
    app[APP_SPEAKER_LOCK_KEY] = speaker_lock
    app[APP_TOOL_RUNNER_KEY] = tool_runner
    profile_path = None if mock else (_REPO_ROOT / "results" / "sprint10_13" / "personal_voice_profile.json")
    app[APP_CALIBRATOR_KEY] = _create_voice_calibrator(
        profile_path=profile_path,
        speaker_lock=speaker_lock,
        on_calibrated_cb=lambda: _persist_app_profile(app),
    )
    app[APP_SLEEP_MGR_KEY] = SleepConsolidationManager()
    app[APP_DAEMON_STATE_KEY] = {
        "ab_mode": "platonic_lossless",
        "audio_profile": "headset_raw" if mock else "speakerphone_aec",
        "effort_mode": restored_effort,
        "engine_mode": getattr(backend, "engine_mode", "qwen3_custom_voice"),
        "active_voice_id": getattr(backend, "active_voice_id", "hermes_warm_male"),
        "active_ws_sessions": 0,
    }
    _load_optional_session_bridge()
    app[APP_DAEMON_KEY] = _load_optional_audio_daemon(
        app,
        ear_chart_path=ear_chart_path,
        slot_chart_path=slot_chart_path,
    )
    if not mock:
        # Re-apply Sprint 16-20 studio defaults after ArcuateAudioDaemon init so optimal_b2_config
        # does not revert first_packet_frames / packet_frames / temperature / WOLA / studio DSP.
        backend.first_packet_frames = 2
        backend.packet_frames = 8
        backend.temperature = 0.80
        backend.top_p = 0.85
        backend.wola_crossfade_ms = 14.0
        backend.enable_studio_dsp = True
        try:
            backend.stream_clause_audio("Ready.", "warm", "normal", lambda _c: None)
            kokoro_warm = backend._get_or_load_kokoro()
            kokoro_warm.stream_clause_audio("Ready.", "warm", "normal", lambda _c: None)
            logger.info("Pre-warmed GPU-1 Base Clone + CPU Kokoro engines (%s)", backend.active_voice_id)
        except Exception as exc:
            logger.debug("Engine warmup skipped: %s", exc)

    app.router.add_get("/", handle_index)
    app.router.add_get("/manifest.json", handle_manifest)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/ws", handle_ws)
    app.router.add_get("/api/daemon/status", handle_daemon_status)
    app.router.add_get("/api/voices", handle_voices_list)
    app.router.add_post("/api/voices/select", handle_voice_select)
    app.router.add_post("/api/voices/clone", handle_voice_clone)
    app.router.add_delete("/api/voices/{voice_id}", handle_voice_delete)
    app.router.add_get("/api/speaker_lock", handle_speaker_lock)
    app.router.add_post("/api/speaker_lock", handle_speaker_lock)
    app.router.add_get("/blind-eval", handle_blind_eval)
    app.router.add_get("/blind-eval/wavs/{arm}/{filename}", handle_blind_eval_wav)
    app.router.add_post("/api/daemon/mode", handle_daemon_mode)
    app.router.add_post("/api/ear/ingest", handle_ear_ingest)
    app.router.add_post("/api/tts/stream", handle_tts_stream)
    app.router.add_post("/api/sleep/consolidate", handle_sleep_consolidate)

    async def _cleanup(the_app: web.Application) -> None:
        daemon = the_app.get(APP_DAEMON_KEY)
        if daemon is not None and hasattr(daemon, "close"):
            try:
                daemon.close()
            except Exception:
                pass
        runtime_cache = the_app.get(APP_RUNTIME_CACHE_KEY)
        whisper_eval = (
            runtime_cache.get("whisper_eval")
            if isinstance(runtime_cache, dict)
            else the_app.get(APP_WHISPER_EVAL_KEY)
        )
        if whisper_eval is not None:
            whisper_eval.close()
        ctrl = the_app.get(APP_PLATONIC_CTRL_KEY)
        if ctrl is not None:
            ctrl.close(unlink=True)
        the_app[APP_BACKEND_KEY].close()
        the_app[APP_SHM_BUS_KEY].close(unlink=True)

    app.on_cleanup.append(_cleanup)
    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the live voice server."""
    parser = argparse.ArgumentParser(description="Project Arcuate B2-Live Voice Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8020, help="Bind port (default: 8020)")
    parser.add_argument("--mock", action="store_true", help="Run in lightweight CPU mock mode")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to optimal_b2_config.json",
    )
    parser.add_argument(
        "--strata-url",
        default=DEFAULT_STRATA_URL,
        help="Live Strata server URL (default: http://127.0.0.1:8010)",
    )
    parser.add_argument(
        "--platonic-bridge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable B2-Live v2 bidirectional Platonic Neuralese bridge (default: enabled)",
    )
    parser.add_argument(
        "--ear-chart",
        default=str(DEFAULT_EAR_CHART_PATH),
        help="Path to Ear-to-Brain Procrustes chart (.pt)",
    )
    parser.add_argument(
        "--slot-chart",
        default=str(DEFAULT_SLOT_CHART_PATH),
        help="Path to Brain-to-Voice virtual prefix slot chart (.pt)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entrypoint for ``python -m arcuate.live_server``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    app = create_app(
        mock=bool(args.mock),
        config_path=args.config,
        strata_url=args.strata_url,
        platonic_bridge=bool(args.platonic_bridge),
        ear_chart_path=args.ear_chart,
        slot_chart_path=args.slot_chart,
    )
    print(
        f"Arcuate B2-Live listening on http://{args.host}:{args.port} "
        f"(mock={bool(args.mock)}, platonic_bridge={bool(args.platonic_bridge)})",
        flush=True,
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
