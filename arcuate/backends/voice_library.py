"""Curated studio voice library + on-demand local reference voice cloner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import glob
import io
import json
import logging
from math import gcd
from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

logger = logging.getLogger(__name__)

DEFAULT_VOICES_DIR = Path.home() / ".arcuate" / "voices"
TARGET_CLONE_SR = 24000
_SAFE_VOICE_ID_RE = re.compile(r"[^a-z0-9_]+")

# 8 open-license studio human voices & theatrical character archetypes mapped to:
#   - RAVDESS cached real studio human actor reference (for Qwen3-TTS-1.7B-Base ICL cloning)
#   - Kokoro-v1.0 paired studio voice (for sub-150 ms ultra-fast ONNX mode)
#   - Qwen3-TTS-CustomVoice fallback speaker (for native 1.7B preset compatibility)
CURATED_VOICE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "voice_id": "hermes_warm_male",
        "display_name": "Hermes Warm Male",
        "category": "studio",
        "description": "Default warm, natural conversational male baritone.",
        "ravdess_actor": "Actor17",
        "ravdess_emotion": "calm",
        "kokoro_voice": "am_michael",
        "custom_speaker": "ryan",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "aria_warm_female",
        "display_name": "Aria Studio Female",
        "category": "studio",
        "description": "Warm, articulate studio alto for natural conversation.",
        "ravdess_actor": "Actor16",
        "ravdess_emotion": "calm",
        "kokoro_voice": "af_heart",
        "custom_speaker": "serena",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "atlas_crisp_male",
        "display_name": "Atlas Crisp Engineer",
        "category": "studio",
        "description": "Clear, focused analytical male voice for technical work.",
        "ravdess_actor": "Actor15",
        "ravdess_emotion": "neutral",
        "kokoro_voice": "am_adam",
        "custom_speaker": "aiden",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "clara_storyteller",
        "display_name": "Clara Cozy Storyteller",
        "category": "character",
        "description": "Warm theatrical storyteller with gentle narrative cadence.",
        "ravdess_actor": "Actor18",
        "ravdess_emotion": "calm",
        "kokoro_voice": "bf_emma",
        "custom_speaker": "vivian",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "sterling_suave",
        "display_name": "Sterling Suave Gentleman",
        "category": "character",
        "description": "Smooth, poised British-inspired conversational charm.",
        "ravdess_actor": "Actor05",
        "ravdess_emotion": "calm",
        "kokoro_voice": "bm_george",
        "custom_speaker": "ryan",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "grit_action",
        "display_name": "Grit Bold Action",
        "category": "character",
        "description": "Deep resonant gravelly delivery with strong presence.",
        "ravdess_actor": "Actor21",
        "ravdess_emotion": "calm",
        "kokoro_voice": "am_fenrir",
        "custom_speaker": "dylan",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "spark_host",
        "display_name": "Spark Upbeat Host",
        "category": "character",
        "description": "Bright, energetic conversational host.",
        "ravdess_actor": "Actor08",
        "ravdess_emotion": "happy",
        "kokoro_voice": "af_bella",
        "custom_speaker": "serena",
        "engine_preference": "qwen3_base_clone",
    },
    {
        "voice_id": "zen_calm",
        "display_name": "Zen Grounded Calm",
        "category": "studio",
        "description": "Soft, low-arousal calm voice ideal for long focus sessions.",
        "ravdess_actor": "Actor09",
        "ravdess_emotion": "calm",
        "kokoro_voice": "bm_lewis",
        "custom_speaker": "aiden",
        "engine_preference": "qwen3_base_clone",
    },
)


@dataclass
class VoiceEntry:
    """Metadata and file pointers for one curated or user-cloned voice."""

    voice_id: str
    display_name: str
    category: str
    description: str
    ref_wav_path: str
    ref_text: str
    kokoro_voice: str
    custom_speaker: str
    engine_preference: str = "qwen3_base_clone"
    prompt_cache_path: str = ""
    duration_s: float = 0.0
    is_custom_clone: bool = False

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["has_ref_wav"] = bool(self.ref_wav_path and Path(self.ref_wav_path).is_file())
        d["has_prompt_cache"] = bool(
            self.prompt_cache_path and Path(self.prompt_cache_path).is_file()
        )
        return d


def sanitize_voice_id(name: str) -> str:
    """Normalize arbitrary user voice name into a safe filesystem ID."""
    low = (name or "custom_voice").strip().lower().replace("-", "_").replace(" ", "_")
    slug = _SAFE_VOICE_ID_RE.sub("", low).strip("_")
    return slug[:48] or "custom_voice"


def clean_reference_pcm(
    pcm: np.ndarray,
    src_sr: int,
    *,
    target_sr: int = TARGET_CLONE_SR,
    target_dbfs: float = -20.0,
    min_s: float = 1.2,
    max_s: float = 9.5,
) -> tuple[np.ndarray, int]:
    """Convert to mono 24 kHz float32, trim edge silence, clip duration, and RMS-normalize."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    arr = np.ascontiguousarray(np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32), target_sr

    if int(src_sr) != target_sr and int(src_sr) > 0:
        g = gcd(int(src_sr), target_sr)
        arr = resample_poly(arr, target_sr // g, int(src_sr) // g).astype(np.float32)

    # Remove DC offset
    arr = (arr - float(np.mean(arr))).astype(np.float32)

    # Energy-based silence trim using 20 ms frames so Qwen3-TTS ICL gets crisp speech onset.
    hop = max(1, target_sr // 50)
    n_frames = max(1, arr.size // hop)
    frames_rms = np.array(
        [
            float(np.sqrt(np.mean(np.square(arr[i * hop : (i + 1) * hop]))))
            for i in range(n_frames)
        ],
        dtype=np.float32,
    )
    peak_rms = float(np.max(frames_rms)) if frames_rms.size else 0.0
    thresh = max(0.004, peak_rms * 0.08)
    voiced = np.where(frames_rms >= thresh)[0]
    if voiced.size > 0:
        pad_frames = 4  # ~80 ms breathing margin around speech
        f_start = max(0, int(voiced[0]) - pad_frames)
        f_end = min(n_frames, int(voiced[-1]) + 1 + pad_frames)
        trimmed = arr[f_start * hop : min(arr.size, f_end * hop)]
        if trimmed.size >= int(min_s * target_sr):
            arr = trimmed

    max_samples = int(max_s * target_sr)
    if arr.size > max_samples:
        arr = arr[:max_samples]

    rms = float(np.sqrt(np.mean(np.square(arr)))) if arr.size else 0.0
    if rms > 1e-6:
        target_rms = 10.0 ** (target_dbfs / 20.0)
        arr = np.clip(arr * (target_rms / rms), -0.92, 0.92).astype(np.float32)

    # 8 ms clean raised-cosine edges
    fade_n = min(arr.size // 4, int(round(0.008 * target_sr)))
    if fade_n > 0:
        win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n, dtype=np.float32) / float(fade_n)))
        win_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, fade_n + 1, dtype=np.float32) / float(fade_n)))
        arr[:fade_n] *= win_in
        arr[-fade_n:] *= win_out

    return np.ascontiguousarray(arr, dtype=np.float32), target_sr


def _find_cached_ravdess_parquet() -> Path | None:
    patterns = [
        str(Path.home() / ".cache/huggingface/hub/datasets--AbstractTTS--RAVDESS/snapshots/*/**/*.parquet"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat, recursive=True))
        if matches:
            return Path(matches[0])
    return None


class VoiceLibrary:
    """Persistent registry of curated studio voices and user-cloned voice prompts."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_VOICES_DIR
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._voices: dict[str, VoiceEntry] = {}
        self.load_existing()

    def load_existing(self) -> None:
        """Scan ``self.root_dir`` for saved voice JSON manifests."""
        self._voices.clear()
        for meta_path in sorted(self.root_dir.glob("*.json")):
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                entry = VoiceEntry(
                    voice_id=str(raw["voice_id"]),
                    display_name=str(raw.get("display_name") or raw["voice_id"]),
                    category=str(raw.get("category") or "custom"),
                    description=str(raw.get("description") or ""),
                    ref_wav_path=str(raw.get("ref_wav_path") or ""),
                    ref_text=str(raw.get("ref_text") or ""),
                    kokoro_voice=str(raw.get("kokoro_voice") or "am_michael"),
                    custom_speaker=str(raw.get("custom_speaker") or "ryan"),
                    engine_preference=str(raw.get("engine_preference") or "qwen3_base_clone"),
                    prompt_cache_path=str(raw.get("prompt_cache_path") or ""),
                    duration_s=float(raw.get("duration_s") or 0.0),
                    is_custom_clone=bool(raw.get("is_custom_clone", False)),
                )
                self._voices[entry.voice_id] = entry
            except Exception as exc:
                logger.warning("Skipping corrupt voice manifest %s: %s", meta_path, exc)

    def _save_entry(self, entry: VoiceEntry) -> None:
        meta_path = self.root_dir / f"{entry.voice_id}.json"
        meta_path.write_text(json.dumps(asdict(entry), indent=2), encoding="utf-8")
        self._voices[entry.voice_id] = entry

    def ensure_curated_voices(self, *, force_rebuild: bool = False) -> list[VoiceEntry]:
        """Materialize the 8 curated studio/character voices using local RAVDESS cache."""
        missing_specs = (
            list(CURATED_VOICE_SPECS)
            if force_rebuild
            else [s for s in CURATED_VOICE_SPECS if s["voice_id"] not in self._voices]
        )
        if not missing_specs:
            return self.list_voices()

        parquet_path = _find_cached_ravdess_parquet()
        actor_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
        actor_fallback: dict[str, list[dict[str, Any]]] = {}
        if parquet_path is not None:
            try:
                import pyarrow.parquet as pq

                table = pq.read_table(
                    parquet_path,
                    columns=["file", "audio", "emotion", "intensity", "transcription"],
                )
                for row in table.to_pylist():
                    actor = str(row["file"]).split("-")[0]
                    emo = str(row.get("emotion") or "neutral").lower()
                    key = (actor, emo)
                    bucket = actor_rows.setdefault(key, [])
                    if str(row.get("intensity")) == "normal":
                        bucket.insert(0, row)
                    else:
                        bucket.append(row)
                    if emo in {"neutral", "calm"}:
                        actor_fallback.setdefault(actor, []).append(row)
            except Exception as exc:
                logger.warning("Failed reading local RAVDESS cache %s: %s", parquet_path, exc)

        for spec in missing_specs:
            vid = spec["voice_id"]
            wav_path = self.root_dir / f"{vid}.wav"
            prompt_path = self.root_dir / f"{vid}.prompt.pt"
            cand_rows = actor_rows.get((spec["ravdess_actor"], spec["ravdess_emotion"])) or actor_fallback.get(
                spec["ravdess_actor"], []
            )
            # Pick distinct transcription takes so stitched reference spans ~3.2-4.2s naturally.
            picked: list[dict[str, Any]] = []
            seen_tx: set[str] = set()
            for r in cand_rows:
                tx = str(r.get("transcription") or "").strip()
                if tx not in seen_tx:
                    seen_tx.add(tx)
                    picked.append(r)
                if len(picked) >= 2:
                    break
            if not picked and cand_rows:
                picked = [cand_rows[0]]

            pcm_parts: list[np.ndarray] = []
            tx_parts: list[str] = []
            gap = np.zeros(int(0.18 * TARGET_CLONE_SR), dtype=np.float32)
            for idx_r, row in enumerate(picked):
                if isinstance(row.get("audio"), dict) and row["audio"].get("bytes"):
                    raw_wav, raw_sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                    cleaned, sr_out = clean_reference_pcm(raw_wav, int(raw_sr))
                    if cleaned.size > 0:
                        if idx_r > 0:
                            pcm_parts.append(gap)
                        pcm_parts.append(cleaned)
                        tx_parts.append(str(row.get("transcription") or "").strip())

            ref_text = " ".join(t for t in tx_parts if t).strip() or "Kids are talking by the door."
            duration_s = 0.0
            if pcm_parts:
                combined, sr_out = clean_reference_pcm(
                    np.concatenate(pcm_parts, axis=0),
                    TARGET_CLONE_SR,
                )
                sf.write(str(wav_path), combined, sr_out, subtype="PCM_16")
                if prompt_path.is_file():
                    prompt_path.unlink(missing_ok=True)
                duration_s = round(float(combined.size) / float(sr_out), 2)

            entry = VoiceEntry(
                voice_id=vid,
                display_name=spec["display_name"],
                category=spec["category"],
                description=spec["description"],
                ref_wav_path=str(wav_path) if wav_path.is_file() else "",
                ref_text=ref_text,
                kokoro_voice=spec["kokoro_voice"],
                custom_speaker=spec["custom_speaker"],
                engine_preference=spec["engine_preference"],
                prompt_cache_path=str(prompt_path),
                duration_s=duration_s,
                is_custom_clone=False,
            )
            self._save_entry(entry)

        return self.list_voices()

    def list_voices(self) -> list[VoiceEntry]:
        curated_order = {s["voice_id"]: idx for idx, s in enumerate(CURATED_VOICE_SPECS)}
        return sorted(
            self._voices.values(),
            key=lambda v: (0 if not v.is_custom_clone else 1, curated_order.get(v.voice_id, 999), v.voice_id),
        )

    def get(self, voice_id: str) -> VoiceEntry | None:
        return self._voices.get(voice_id)

    def delete_custom_voice(self, voice_id: str) -> bool:
        entry = self._voices.get(voice_id)
        if entry is None or not entry.is_custom_clone:
            return False
        for path_str in (
            entry.ref_wav_path,
            entry.prompt_cache_path,
            str(self.root_dir / f"{voice_id}.json"),
        ):
            if path_str:
                p = Path(path_str)
                if p.is_file():
                    p.unlink(missing_ok=True)
        self._voices.pop(voice_id, None)
        return True

    def register_cloned_voice(
        self,
        *,
        name: str,
        pcm: np.ndarray,
        sample_rate: int,
        ref_text: str = "",
        description: str = "On-demand cloned reference voice.",
        kokoro_voice: str = "am_michael",
        custom_speaker: str = "ryan",
    ) -> VoiceEntry:
        """Clean, save, and register an on-demand cloned voice from user audio."""
        base_id = sanitize_voice_id(name)
        vid = base_id
        suffix = 2
        while vid in self._voices and not self._voices[vid].is_custom_clone:
            vid = f"{base_id}_{suffix}"
            suffix += 1

        cleaned, sr_out = clean_reference_pcm(pcm, int(sample_rate))
        if cleaned.size < int(0.6 * sr_out):
            raise ValueError("Reference audio clip is too short or silent (< 0.6s of voiced speech).")

        wav_path = self.root_dir / f"{vid}.wav"
        prompt_path = self.root_dir / f"{vid}.prompt.pt"
        sf.write(str(wav_path), cleaned, sr_out, subtype="PCM_16")
        if prompt_path.is_file():
            prompt_path.unlink(missing_ok=True)

        entry = VoiceEntry(
            voice_id=vid,
            display_name=(name or vid).strip()[:64],
            category="cloned",
            description=description,
            ref_wav_path=str(wav_path),
            ref_text=" ".join((ref_text or "").strip().split()),
            kokoro_voice=kokoro_voice,
            custom_speaker=custom_speaker,
            engine_preference="qwen3_base_clone",
            prompt_cache_path=str(prompt_path),
            duration_s=round(float(cleaned.size) / float(sr_out), 2),
            is_custom_clone=True,
        )
        self._save_entry(entry)
        return entry
