"""Architecture Beta voice backend: TurnEars + Qwen3-TTS-12Hz-1.7B-CustomVoice."""

from __future__ import annotations

import functools
import gc
import inspect
import logging
import math
from math import gcd
import os
from pathlib import Path
import re
import sys
import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from arcuate.backends._psh_utils import (
    build_kinematic_vec,
    oralize_text,
    plan_psh_turn,
    push_pcm_frames_to_bus,
    synthesize_in_breath_frames,
)
from arcuate.backends.audio_dsp import (
    AudioStudioPostProcessor,
    apply_raised_cosine_fade,
    wola_crossfade_chunks,
)
from arcuate.backends.base import TurnResult, VoiceBackend
from arcuate.gpu_guard import enforce_gpu1, snapshot_resources
from arcuate.psh_pivot import HESITATION_CUES, HESITATION_CUE_TEXTS, StallAudioBank

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from arcuate.shm_bus import ShmAvatarBus

_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_TTS_DIR = _REPO_ROOT / "vendor" / "Qwen3-TTS"
if str(_QWEN3_TTS_DIR) not in sys.path:
    sys.path.insert(0, str(_QWEN3_TTS_DIR))

DEFAULT_QWEN3_TTS_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_QWEN3_BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
VALID_ENGINE_MODES = ("qwen3_custom_voice", "qwen3_base_clone", "kokoro_onnx")
DEFAULT_SPEAKER = "ryan"
DEFAULT_LANGUAGE = "English"

TARGET_SAMPLE_RATE = 24000
FRAME_RATE_HZ = 12.5
FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz
FRAME_DURATION_S = FRAME_SAMPLES / float(TARGET_SAMPLE_RATE)
DECODER_LEFT_CONTEXT_FRAMES = 25

_TONE_PROMPTS: dict[str, str] = {
    "warm_happy": "Speak in a warm, upbeat, natural conversational tone.",
    "warm": "Speak in a warm, upbeat, natural conversational tone.",
    "happy": "Speak in a warm, upbeat, natural conversational tone.",
    "empathetic_calm": "Speak gently with calm empathy and a measured, reassuring pace.",
    "empathetic": "Speak gently with calm empathy and a measured, reassuring pace.",
    "calm": "Speak gently with calm empathy and a measured, reassuring pace.",
    "urgent_alert": "Speak crisply with alert energy and clear urgency.",
    "urgent": "Speak crisply with alert energy and clear urgency.",
    "alert": "Speak crisply with alert energy and clear urgency.",
    "serious": "Speak in a steady, composed, authoritative tone.",
    "serious_measured": "Speak in a steady, composed, authoritative tone at a measured pace.",
    "curious": "Speak with natural curiosity and attentive conversational inflection.",
    "curious_thinking": "Speak thoughtfully with light conversational curiosity.",
    "curious_thoughtful": "Speak thoughtfully with natural curiosity and attentive conversational inflection.",
    "thoughtful": "Speak thoughtfully with clear, unhurried articulation.",
    "excited": "Speak with lively enthusiasm and bright vocal energy.",
    "apologetic": "Speak softly with sincere, polite regret.",
    "neutral": "Speak in a clear, natural, balanced conversational tone.",
    "neutral_clear": "Speak in a clear, natural, balanced conversational tone.",
}

_RATE_MODIFIERS: dict[str, str] = {
    "slow": "Deliver at a slower, unhurried pace.",
    "measured": "Deliver at a steady, measured pace.",
    "normal": "",
    "medium": "",
    "fast": "Deliver at a brisk, energetic pace.",
    "brisk": "Deliver at a brisk, energetic pace.",
    "urgent": "Deliver crisply with brisk momentum.",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?!\d)")
_CLAUSE_BREAK_RE = re.compile(r"[,;:]\s+")


def _pin_gpu1_env() -> None:
    """Set GPU-1 isolation environment variables before torch is imported."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def map_tone_rate_to_instruct(tone: str, rate: str = "normal") -> str:
    """Map `(tone, rate)` directives to a natural-language Qwen3-TTS `instruct` prompt."""
    tone_key = (tone or "neutral").strip().lower().replace("-", "_").replace(" ", "_")
    rate_key = (rate or "normal").strip().lower().replace("-", "_").replace(" ", "_")

    base_prompt = _TONE_PROMPTS.get(
        tone_key,
        f"Speak in a natural, conversational {tone_key.replace('_', ' ')} tone.",
    )
    rate_mod = _RATE_MODIFIERS.get(rate_key, "")
    if not rate_mod:
        return base_prompt
    # Avoid duplicating pace guidance if base_prompt already specifies measured pace for measured rate.
    if rate_key == "measured" and "measured" in base_prompt.lower():
        return base_prompt
    return f"{base_prompt} {rate_mod}"


def _wrap_clause_words(clause: str, max_words: int) -> list[str]:
    """Split an overly long clause into chunks of at most `max_words` words."""
    words = clause.split()
    if max_words <= 0 or len(words) <= max_words:
        return [clause]
    out: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        if end < len(words):
            comma_split = None
            for idx in range(end - 1, start + max(1, max_words // 2) - 1, -1):
                if words[idx].endswith((",", ";", ":")):
                    comma_split = idx + 1
                    break
            if comma_split is not None:
                end = comma_split
        out.append(" ".join(words[start:end]))
        start = end
    return out


def split_clauses(
    text: str,
    min_first_clause_chars: int = 12,
    first_packet_min_words: int = 3,
    clause_max_words: int | None = None,
) -> list[str]:
    """Split `text` at the Clause #1 boundary first, then at sentence boundaries.

    Splitting Clause #1 early allows the expressive mouth to emit first audio with
    minimal TTFA while preserving natural prosody across remaining sentences.
    """
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    if not sentences:
        return [cleaned]

    first_sentence = sentences[0]
    rest_sentences = sentences[1:]

    # Look for a clean mid-sentence clause delimiter inside Clause #1 when it is long enough.
    clauses: list[str] = []
    split_done = False
    min_words = max(1, int(first_packet_min_words))
    for match in _CLAUSE_BREAK_RE.finditer(first_sentence):
        head = first_sentence[: match.start() + 1].strip()
        tail = first_sentence[match.end() :].strip()
        if len(head) >= min_first_clause_chars and len(head.split()) >= min_words and tail:
            clauses.append(head)
            clauses.append(tail)
            split_done = True
            break
    if not split_done:
        clauses.append(first_sentence)

    clauses.extend(rest_sentences)
    if clause_max_words is not None and clause_max_words > 0:
        bounded: list[str] = []
        for clause in clauses:
            bounded.extend(_wrap_clause_words(clause, int(clause_max_words)))
        return bounded
    return clauses


def _safe_snapshot() -> dict[str, Any]:
    """Read live resource telemetry without crashing if nvidia-smi is unavailable."""
    try:
        return snapshot_resources()
    except Exception:
        return {"gpu0_used_mib": 0, "gpu1_used_mib": 0, "host_mem_avail_mib": 0.0}


def _resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Convert waveform to mono float32 at `dst_sr`."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(src_sr) != int(dst_sr) and arr.size > 0:
        g = gcd(int(src_sr), int(dst_sr))
        arr = resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _resample_to_24k(wav: np.ndarray, src_sr: int) -> np.ndarray:
    """Convert waveform to mono float32 at 24 kHz."""
    return _resample_audio(wav, src_sr, TARGET_SAMPLE_RATE)


def _filter_accepted_kwargs(
    fn: Callable[..., Any], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """Return only keyword arguments accepted by ``fn`` (or all if ``**kwargs`` is present)."""
    if not kwargs:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(kwargs)
    return {
        k: v
        for k, v in kwargs.items()
        if k in params
        and params[k].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def _concat_with_crossfade(chunks: list[np.ndarray], fade_samples: int = 120) -> np.ndarray:
    """Concatenate synthesized clause waveforms with a 5 ms crossfade to avoid clicks."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]

    out = chunks[0]
    for nxt in chunks[1:]:
        if nxt.size == 0:
            continue
        if out.size == 0:
            out = nxt
            continue
        ov = min(fade_samples, out.size // 4, nxt.size // 4)
        if ov > 1:
            fade_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)
            fade_in = 1.0 - fade_out
            blended = out[-ov:] * fade_out + nxt[:ov] * fade_in
            out = np.concatenate([out[:-ov], blended, nxt[ov:]], axis=0)
        else:
            out = np.concatenate([out, nxt], axis=0)
    return np.ascontiguousarray(out, dtype=np.float32)


def _patch_qwen3_tts_transformers5_compat(tts: Any) -> None:
    """Repair transformers 5.x non-persistent RoPE buffers and `cache` -> `past_key_values`."""
    roots = [tts.model]
    speech_tok = getattr(tts.model, "speech_tokenizer", None)
    if speech_tok is not None and getattr(speech_tok, "model", None) is not None:
        roots.append(speech_tok.model)

    for root in roots:
        for mod in root.modules():
            if hasattr(mod, "inv_freq") and hasattr(mod, "rope_init_fn"):
                inv_freq, attn_scale = mod.rope_init_fn(mod.config, mod.inv_freq.device)
                mod.inv_freq.data.copy_(inv_freq)
                if hasattr(mod, "original_inv_freq"):
                    mod.original_inv_freq = mod.inv_freq
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scale

    talker = getattr(tts.model, "talker", None)
    targets = [m for m in (talker, getattr(talker, "code_predictor", None)) if m is not None]
    for mod in targets:
        if getattr(mod, "_arcuate_cache_patched", False):
            continue
        orig_forward = mod.forward

        @functools.wraps(orig_forward)
        def _wrapped_forward(*args: Any, _orig: Any = orig_forward, **kwargs: Any) -> Any:
            if kwargs.get("past_key_values") is None and "cache" in kwargs:
                kwargs["past_key_values"] = kwargs.pop("cache")
            else:
                kwargs.pop("cache", None)
            return _orig(*args, **kwargs)

        mod.forward = _wrapped_forward
        mod._arcuate_cache_patched = True


def _normalize_platonic_prefix(prefix_embeds: Any | None) -> Any | None:
    """Normalize a 2D `[L, D]` or 3D `[1, L, D]` prefix tensor/array to float32 `[1, L, D]`."""
    if prefix_embeds is None:
        return None
    import torch

    if torch.is_tensor(prefix_embeds):
        tensor = prefix_embeds.detach().to(dtype=torch.float32)
    else:
        arr = np.ascontiguousarray(prefix_embeds, dtype=np.float32)
        tensor = torch.from_numpy(arr)

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 3:
        raise ValueError(
            f"Expected 2D [L, D] or 3D [1, L, D] platonic prefix, got shape {tuple(tensor.shape)}"
        )

    if tensor.shape[0] != 1:
        raise ValueError(
            f"Expected batch size 1 for platonic prefix, got shape {tuple(tensor.shape)}"
        )
    if tensor.shape[1] == 0:
        return None
    return tensor


def extract_emphasis_words(text: str) -> tuple[str, list[str]]:
    """Extract ``*word*`` / ``**word**`` focus tokens and return ``(clean_text, stress_words)``."""
    if not text or "*" not in text:
        return text, []
    found: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        inner = (match.group(1) or match.group(2) or "").strip()
        if inner:
            for tok in inner.split():
                clean_tok = tok.strip(".,!?;:\"'()[]{}")
                if clean_tok and clean_tok not in found:
                    found.append(clean_tok)
        return inner

    cleaned = re.sub(r"\*\*([^\*\n]+?)\*\*|\*([^\*\n]+?)\*", _repl, text)
    return " ".join(cleaned.split()), found


class _TalkerVirtualPrefixContext:
    """Context manager that prepends virtual platonic prefix & optional null-space word stress."""

    def __init__(
        self,
        tts: Any,
        prefix_embeds: Any | None,
        *,
        stress_shift: Any | None = None,
        stress_indices: list[int] | None = None,
    ) -> None:
        self._tts = tts
        self._prefix_embeds = _normalize_platonic_prefix(prefix_embeds)
        self._stress_shift = stress_shift
        self._stress_indices = list(stress_indices or [])
        self._talker: Any = None
        self._orig_generate: Callable[..., Any] | None = None
        self._had_instance_generate: bool = False

    def __enter__(self) -> _TalkerVirtualPrefixContext:
        if self._prefix_embeds is None and (self._stress_shift is None or not self._stress_indices):
            return self
        talker = getattr(getattr(self._tts, "model", None), "talker", None)
        orig_generate = getattr(talker, "generate", None)
        if talker is None or not callable(orig_generate):
            return self

        import torch

        self._talker = talker
        self._had_instance_generate = "generate" in getattr(talker, "__dict__", {})
        self._orig_generate = orig_generate
        prefix_ref = self._prefix_embeds
        stress_shift = self._stress_shift
        stress_indices = self._stress_indices

        @functools.wraps(orig_generate)
        def _prefixed_generate(*args: Any, **kwargs: Any) -> Any:
            inputs_embeds = kwargs.get("inputs_embeds")
            if inputs_embeds is not None and inputs_embeds.ndim == 3 and inputs_embeds.shape[1] > 1:
                bsz = inputs_embeds.shape[0]
                if stress_shift is not None and stress_indices:
                    shifted = inputs_embeds.clone()
                    s_vec = stress_shift.to(device=shifted.device, dtype=shifted.dtype).view(1, -1)
                    seq_len = int(shifted.shape[1])
                    for idx in stress_indices:
                        if 0 <= idx < seq_len and s_vec.shape[-1] == shifted.shape[-1]:
                            shifted[:, idx, :] = shifted[:, idx, :] + s_vec
                    inputs_embeds = shifted
                    kwargs["inputs_embeds"] = inputs_embeds
                if prefix_ref is not None:
                    prefix_len = prefix_ref.shape[1]
                    prefix_b = prefix_ref.expand(bsz, -1, -1).to(
                        device=inputs_embeds.device,
                        dtype=inputs_embeds.dtype,
                    )
                    kwargs["inputs_embeds"] = torch.cat([prefix_b, inputs_embeds], dim=1)
                    attention_mask = kwargs.get("attention_mask")
                    if attention_mask is not None:
                        prefix_mask = torch.ones(
                            (bsz, prefix_len),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        )
                        kwargs["attention_mask"] = torch.cat([prefix_mask, attention_mask], dim=1)
                    talker.rope_deltas = None
            return orig_generate(*args, **kwargs)

        talker.generate = _prefixed_generate
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        if self._talker is not None and self._orig_generate is not None:
            if self._had_instance_generate:
                self._talker.generate = self._orig_generate
            elif "generate" in getattr(self._talker, "__dict__", {}):
                delattr(self._talker, "generate")
        self._talker = None
        self._orig_generate = None
        self._had_instance_generate = False


def _build_stopping_criteria(cancel_check: Callable[[], bool] | None) -> Any:
    """Build a `transformers.StoppingCriteriaList` polling `cancel_check()`."""
    if cancel_check is None:
        return None
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _CancelStoppingCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            del input_ids, scores, kwargs
            return bool(cancel_check())

    return StoppingCriteriaList([_CancelStoppingCriteria()])


class BetaExpressiveBackend(VoiceBackend):
    """Architecture Beta: TurnEars + Qwen3-TTS-12Hz-1.7B-CustomVoice on GPU 1."""

    def __init__(
        self,
        model_id: str = DEFAULT_QWEN3_TTS_MODEL_ID,
        speaker: str = DEFAULT_SPEAKER,
        language: str = DEFAULT_LANGUAGE,
        mem_fraction: float = 0.88,
        enable_turn_ears: bool = True,
        streaming: bool = True,
        first_packet_frames: int = 2,
        packet_frames: int = 4,
        oralize: bool = False,
        psh_controller: Any = None,
        warm_stall_bank: bool = True,
        stall_bank: StallAudioBank | None = None,
    ) -> None:
        if first_packet_frames < 1:
            raise ValueError(f"first_packet_frames must be >= 1, got {first_packet_frames}")
        if packet_frames < 1:
            raise ValueError(f"packet_frames must be >= 1, got {packet_frames}")

        self.model_id = model_id
        self.speaker = speaker
        self.language = language
        self.mem_fraction = mem_fraction
        self.enable_turn_ears = enable_turn_ears
        self.streaming = streaming
        self.first_packet_frames = int(first_packet_frames)
        self.packet_frames = int(packet_frames)
        self.oralize = oralize
        self.psh_controller = psh_controller
        self.warm_stall_bank = bool(warm_stall_bank)

        if stall_bank is not None:
            self.stall_bank: StallAudioBank | None = stall_bank
        elif psh_controller is not None and hasattr(psh_controller, "audio_bank"):
            self.stall_bank = psh_controller.audio_bank
        else:
            self.stall_bank = StallAudioBank()

        # Configurable B2 runtime tuning parameters (compatible with optimal_b2_config.json).
        self.first_packet_min_words: int = 3
        self.min_first_clause_chars: int = 12
        self.clause_max_words: int | None = None
        self.stall_threshold_ms: float = 180.0
        self.stall_gain: float = 1.0
        self.pitch_jitter_scale: float = 0.0
        self.crossfade_ms: float = 5.0
        self.wola_crossfade_ms: float = 0.0
        self.enable_studio_dsp: bool = False
        self.allow_dual_instruct: bool = False
        self.enable_stall_bank: bool = True
        self.temperature: float | None = None
        self.top_p: float | None = None
        self.repetition_penalty: float | None = None

        self.base_model_id: str = DEFAULT_QWEN3_BASE_MODEL_ID
        self.engine_mode: str = "qwen3_custom_voice"
        self.active_voice_id: str = "hermes_warm_male"
        self.clone_x_vector_only: bool = True
        self.stress_gain: float = 0.55
        self._nullspace_u_lex: Any = None
        self._nullspace_proj_checked: bool = False

        self.device = "cuda:0"
        self._tts: Any = None
        self._tts_base: Any = None
        self._kokoro_backend: Any = None
        self._voice_library: Any = None
        self._clone_prompt_cache: dict[str, list[Any]] = {}
        self._active_clone_prompt: list[Any] | None = None
        self._dsp = AudioStudioPostProcessor(
            sample_rate=TARGET_SAMPLE_RATE,
            target_sr=TARGET_SAMPLE_RATE,
            enable_eq=True,
            deharsh_db=-2.0,
            warmth_db=1.2,
        )
        self._turn_ears: Any = None
        self._unemitted_stream_frames: int = 0
        self._stall_bank_warmed: bool = False
        self._active_platonic_prefix: Any = None

    @property
    def name(self) -> str:
        return "beta_qwen3_tts"

    def set_active_platonic_prefix(self, prefix_embeds: Any | None) -> None:
        """Set or clear the active `[1, L, D]` platonic prefix tensor for talker prefill."""
        self._active_platonic_prefix = _normalize_platonic_prefix(prefix_embeds)

    def clear_active_platonic_prefix(self) -> None:
        """Clear any active platonic prefix tensor."""
        self._active_platonic_prefix = None

    def _resolve_platonic_prefix(self, platonic_prefix_embeds: Any | None = None) -> Any | None:
        """Return explicit per-call prefix when provided, else the active backend prefix."""
        return (
            platonic_prefix_embeds
            if platonic_prefix_embeds is not None
            else self._active_platonic_prefix
        )

    def set_runtime_config(self, cfg: dict[str, Any] | None) -> dict[str, Any]:
        """Apply B2 streaming/PSH tuning parameters from a config dictionary."""
        if not cfg:
            return self.get_runtime_config()

        if "first_packet_frames" in cfg and cfg["first_packet_frames"] is not None:
            val = int(cfg["first_packet_frames"])
            if val < 1:
                raise ValueError(f"first_packet_frames must be >= 1, got {val}")
            self.first_packet_frames = val
        if "packet_frames" in cfg and cfg["packet_frames"] is not None:
            val = int(cfg["packet_frames"])
            if val < 1:
                raise ValueError(f"packet_frames must be >= 1, got {val}")
            self.packet_frames = val
        if "first_packet_min_words" in cfg and cfg["first_packet_min_words"] is not None:
            self.first_packet_min_words = max(1, int(cfg["first_packet_min_words"]))
        if "min_first_clause_chars" in cfg and cfg["min_first_clause_chars"] is not None:
            self.min_first_clause_chars = max(1, int(cfg["min_first_clause_chars"]))
        if "clause_max_words" in cfg:
            raw_max = cfg["clause_max_words"]
            self.clause_max_words = None if raw_max is None else max(1, int(raw_max))
        if "stall_threshold_ms" in cfg and cfg["stall_threshold_ms"] is not None:
            self.stall_threshold_ms = max(0.0, float(cfg["stall_threshold_ms"]))
        if "stall_gain" in cfg and cfg["stall_gain"] is not None:
            self.stall_gain = max(0.0, float(cfg["stall_gain"]))
        if "pitch_jitter_scale" in cfg and cfg["pitch_jitter_scale"] is not None:
            self.pitch_jitter_scale = max(0.0, float(cfg["pitch_jitter_scale"]))
        if "crossfade_ms" in cfg and cfg["crossfade_ms"] is not None:
            self.crossfade_ms = max(0.0, float(cfg["crossfade_ms"]))
        if "wola_crossfade_ms" in cfg and cfg["wola_crossfade_ms"] is not None:
            self.wola_crossfade_ms = max(0.0, float(cfg["wola_crossfade_ms"]))
        if "enable_studio_dsp" in cfg and cfg["enable_studio_dsp"] is not None:
            self.enable_studio_dsp = bool(cfg["enable_studio_dsp"])
        if "allow_dual_instruct" in cfg and cfg["allow_dual_instruct"] is not None:
            self.allow_dual_instruct = bool(cfg["allow_dual_instruct"])
        if "engine_mode" in cfg and cfg["engine_mode"] is not None:
            cand_mode = str(cfg["engine_mode"]).strip().lower()
            if cand_mode in VALID_ENGINE_MODES:
                self.engine_mode = cand_mode
        if "enable_stall_bank" in cfg and cfg["enable_stall_bank"] is not None:
            self.enable_stall_bank = bool(cfg["enable_stall_bank"])
        if "oralize" in cfg and cfg["oralize"] is not None:
            self.oralize = bool(cfg["oralize"])
        if "streaming" in cfg and cfg["streaming"] is not None:
            self.streaming = bool(cfg["streaming"])
        if "temperature" in cfg:
            raw_temp = cfg["temperature"]
            self.temperature = None if raw_temp is None else max(0.0, float(raw_temp))
        if "top_p" in cfg:
            raw_top_p = cfg["top_p"]
            self.top_p = None if raw_top_p is None else min(1.0, max(0.0, float(raw_top_p)))
        if "repetition_penalty" in cfg:
            raw_rep = cfg["repetition_penalty"]
            self.repetition_penalty = None if raw_rep is None else max(0.0, float(raw_rep))
        return self.get_runtime_config()

    def get_runtime_config(self) -> dict[str, Any]:
        """Return active B2 streaming and PSH runtime configuration."""
        return {
            "first_packet_frames": self.first_packet_frames,
            "packet_frames": self.packet_frames,
            "first_packet_min_words": self.first_packet_min_words,
            "min_first_clause_chars": self.min_first_clause_chars,
            "clause_max_words": self.clause_max_words,
            "stall_threshold_ms": self.stall_threshold_ms,
            "stall_gain": self.stall_gain,
            "pitch_jitter_scale": self.pitch_jitter_scale,
            "crossfade_ms": self.crossfade_ms,
            "wola_crossfade_ms": self.wola_crossfade_ms,
            "enable_studio_dsp": self.enable_studio_dsp,
            "engine_mode": self.engine_mode,
            "active_voice_id": self.active_voice_id,
            "enable_stall_bank": self.enable_stall_bank,
            "oralize": self.oralize,
            "streaming": self.streaming,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repetition_penalty": self.repetition_penalty,
            "stall_bank_warmed": self._stall_bank_warmed,
        }

    def warm_stall_bank_clips(self) -> dict[str, int]:
        """Pre-warm `self.stall_bank` with speaker-matched clips from the active backend."""
        if self.stall_bank is None:
            self.stall_bank = StallAudioBank()
        if self._tts is None:
            raise RuntimeError("Cannot warm stall bank before model load.")

        instruct = map_tone_rate_to_instruct("curious_thinking", "normal")

        def _synth_cue(cue_text: str) -> tuple[np.ndarray, int]:
            if hasattr(self._tts, "generate_custom_voice"):
                pcm, _ = self._synthesize_clause(cue_text, instruct)
                return pcm, TARGET_SAMPLE_RATE
            chunks: list[np.ndarray] = []
            self._stream_custom_voice_packets(
                text=cue_text,
                speaker=self.speaker,
                language=self.language,
                instruct=instruct,
                on_pcm_chunk=chunks.append,
            )
            pcm = (
                np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
                if chunks
                else np.zeros(0, dtype=np.float32)
            )
            return pcm, TARGET_SAMPLE_RATE

        counts = self.stall_bank.warm_from_backend(_synth_cue)
        # Pre-populate Tier-2 stretched cache (0.78x) so runtime lookup is 0.0 ms.
        for cue_key in HESITATION_CUES:
            if self.stall_bank.has_clip(cue_key):
                self.stall_bank.get_clip(cue_key, stretch_ratio=0.78)
        self._stall_bank_warmed = True
        return counts

    def _ensure_voice_library(self) -> Any:
        if self._voice_library is None:
            from arcuate.backends.voice_library import VoiceLibrary

            lib = VoiceLibrary()
            lib.ensure_curated_voices()
            self._voice_library = lib
        return self._voice_library

    def load_base_model(self, model_id: str | None = None) -> Any:
        """Load ``Qwen3-TTS-12Hz-1.7B-Base`` onto GPU 1 for real-human zero-shot voice cloning."""
        if self._tts_base is not None:
            return self._tts_base
        _pin_gpu1_env()
        enforce_gpu1(self.mem_fraction)
        import torch
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

        target_id = model_id or self.base_model_id
        self.base_model_id = target_id
        self._tts_base = Qwen3TTSModel.from_pretrained(
            target_id,
            device_map=self.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        _patch_qwen3_tts_transformers5_compat(self._tts_base)
        return self._tts_base

    def _move_clone_prompt_to_gpu(self, items: list[Any], target_tts: Any) -> list[Any]:
        import torch
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

        model = getattr(target_tts, "model", None)
        dev = getattr(model, "device", torch.device(self.device))
        spk_dtype = getattr(model, "dtype", torch.bfloat16)
        moved: list[Any] = []
        for it in items:
            ref_code = (
                it.ref_code.to(device=dev, dtype=torch.long)
                if getattr(it, "ref_code", None) is not None
                else None
            )
            spk_emb = (
                it.ref_spk_embedding.to(device=dev, dtype=spk_dtype)
                if getattr(it, "ref_spk_embedding", None) is not None
                else None
            )
            moved.append(
                VoiceClonePromptItem(
                    ref_code=ref_code,
                    ref_spk_embedding=spk_emb,
                    x_vector_only_mode=bool(getattr(it, "x_vector_only_mode", False)),
                    icl_mode=bool(getattr(it, "icl_mode", True)),
                    ref_text=getattr(it, "ref_text", None),
                )
            )
        return moved

    def prepare_voice_clone_prompt(self, voice_entry: Any, *, force: bool = False) -> list[Any]:
        """Load cached or extract GPU-resident ``VoiceClonePromptItem`` for ``voice_entry``."""
        import torch

        vid = str(getattr(voice_entry, "voice_id", ""))
        xvec_flag = bool(self.clone_x_vector_only)
        cache_key = f"{vid}:xvec={int(xvec_flag)}"
        if not force and cache_key in self._clone_prompt_cache:
            return self._clone_prompt_cache[cache_key]

        tts_base = self.load_base_model()
        prompt_suffix = ".xvec.prompt.pt" if xvec_flag else ".prompt.pt"
        raw_p = str(getattr(voice_entry, "prompt_cache_path", "") or "")
        prompt_path = Path(raw_p.replace(".prompt.pt", prompt_suffix)) if raw_p else Path("")
        if not force and prompt_path.is_file():
            try:
                loaded = torch.load(prompt_path, map_location="cpu", weights_only=False)
                if isinstance(loaded, list) and loaded:
                    items = self._move_clone_prompt_to_gpu(loaded, tts_base)
                    self._clone_prompt_cache[cache_key] = items
                    return items
            except Exception as exc:
                logger.debug("Reloading clone prompt for %s after cache error: %s", vid, exc)

        ref_wav = str(getattr(voice_entry, "ref_wav_path", "") or "")
        ref_text = str(getattr(voice_entry, "ref_text", "") or "").strip()
        if not ref_wav or not Path(ref_wav).is_file():
            raise FileNotFoundError(f"Reference WAV missing for voice {vid!r}: {ref_wav}")
        use_xvec = bool(xvec_flag or not ref_text)
        raw_items = tts_base.create_voice_clone_prompt(
            ref_audio=ref_wav,
            ref_text=None if use_xvec else ref_text,
            x_vector_only_mode=use_xvec,
        )
        if prompt_path:
            try:
                prompt_path.parent.mkdir(parents=True, exist_ok=True)
                cpu_items = []
                from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

                for it in raw_items:
                    cpu_items.append(
                        VoiceClonePromptItem(
                            ref_code=None if it.ref_code is None else it.ref_code.detach().cpu(),
                            ref_spk_embedding=it.ref_spk_embedding.detach().cpu(),
                            x_vector_only_mode=bool(it.x_vector_only_mode),
                            icl_mode=bool(it.icl_mode),
                            ref_text=it.ref_text,
                        )
                    )
                torch.save(cpu_items, prompt_path)
            except Exception as exc:
                logger.debug("Failed saving prompt cache %s: %s", prompt_path, exc)

        items = self._move_clone_prompt_to_gpu(raw_items, tts_base)
        self._clone_prompt_cache[cache_key] = items
        return items

    def select_voice(
        self,
        voice_id: str | None = None,
        *,
        engine_mode: str | None = None,
    ) -> dict[str, Any]:
        """Hot-swap active engine and curated/cloned voice in < 5 ms once cached."""
        lib = self._ensure_voice_library()
        target_vid = voice_id or self.active_voice_id
        entry = lib.get(target_vid)
        if engine_mode is not None:
            em = str(engine_mode).strip().lower()
            if em not in VALID_ENGINE_MODES:
                raise ValueError(f"Unsupported engine_mode {em!r}; expected {VALID_ENGINE_MODES}")
            self.engine_mode = em
        if entry is not None:
            self.active_voice_id = entry.voice_id
            self.speaker = entry.custom_speaker or self.speaker
            if self._kokoro_backend is not None:
                self._kokoro_backend.voice = entry.kokoro_voice or "am_michael"
            is_mock_tts = self._tts is not None and type(self._tts).__name__ == "_MockLiveTTS"
            if self.engine_mode == "qwen3_base_clone" and not is_mock_tts:
                self._active_clone_prompt = self.prepare_voice_clone_prompt(entry)
        return {
            "voice_id": self.active_voice_id,
            "engine_mode": self.engine_mode,
            "speaker": self.speaker,
            "kokoro_voice": entry.kokoro_voice if entry else "am_michael",
            "display_name": entry.display_name if entry else self.speaker,
        }

    def _get_or_load_kokoro(self) -> Any:
        if self._kokoro_backend is None:
            from arcuate.backends.kokoro_backend import KokoroBackend

            lib = self._ensure_voice_library()
            entry = lib.get(self.active_voice_id)
            k_voice = entry.kokoro_voice if entry is not None else "am_michael"
            self._kokoro_backend = KokoroBackend(
                voice=k_voice,
                enable_studio_dsp=self.enable_studio_dsp,
            )
            self._kokoro_backend.load()
        return self._kokoro_backend

    def load(self) -> None:
        """Load Qwen3-TTS-12Hz-1.7B-CustomVoice (sdpa, bf16) onto GPU 1 and warm up."""
        _pin_gpu1_env()
        enforce_gpu1(self.mem_fraction)
        import torch

        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

        self._tts = Qwen3TTSModel.from_pretrained(
            self.model_id,
            device_map=self.device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        _patch_qwen3_tts_transformers5_compat(self._tts)
        if self.enable_turn_ears:
            from arcuate.turn_ears import TurnEars

            self._turn_ears = TurnEars()

        # Warm up SDPA + tokenizer decoder kernels so first turn TTFA is clean.
        self._tts.generate_custom_voice(
            text="Ready.",
            speaker=self.speaker,
            language=self.language,
            instruct=map_tone_rate_to_instruct("neutral", "normal"),
            max_new_tokens=16,
        )
        if self.warm_stall_bank and self.enable_stall_bank:
            try:
                self.warm_stall_bank_clips()
            except Exception as exc:
                logger.warning("StallAudioBank warmup failed; degrading to fallback clips: %s", exc)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        self.reset()

    def reset(self) -> None:
        """Reset TurnEars streaming filter/attention caches between turns."""
        if self._turn_ears is not None:
            self._turn_ears.reset()

    def _supports_packet_streaming(self, tts_obj: Any = None) -> bool:
        """Return True when ``tts_obj`` (or ``_tts``) exposes `talker` and `decoder`."""
        target = tts_obj if tts_obj is not None else self._tts
        model = getattr(target, "model", None)
        talker = getattr(model, "talker", None)
        speech_tok = getattr(model, "speech_tokenizer", None)
        tok_model = getattr(speech_tok, "model", None)
        decoder = getattr(tok_model, "decoder", None)
        return talker is not None and decoder is not None

    def _generation_sampling_kwargs(self) -> dict[str, Any]:
        """Return explicitly configured sampling kwargs without altering defaults when unset."""
        kwargs: dict[str, Any] = {}
        if self.temperature is not None:
            kwargs["temperature"] = float(self.temperature)
        if self.top_p is not None:
            kwargs["top_p"] = float(self.top_p)
        if self.repetition_penalty is not None:
            kwargs["repetition_penalty"] = float(self.repetition_penalty)
        return kwargs

    def _synthesize_clause(
        self,
        clause_text: str,
        instruct: str,
        platonic_prefix_embeds: Any = None,
    ) -> tuple[np.ndarray, float]:
        """Synthesize a single clause and return `(pcm_24k_f32, synth_ms)`."""
        import torch

        t0 = time.perf_counter()
        active_prefix = self._resolve_platonic_prefix(platonic_prefix_embeds)
        eff_instruct = (
            "" if (active_prefix is not None and not self.allow_dual_instruct) else instruct
        )

        if self.engine_mode == "qwen3_base_clone" and self._tts_base is not None:
            clone_prompt = self._active_clone_prompt
            if clone_prompt is None:
                entry = self._ensure_voice_library().get(self.active_voice_id)
                if entry is not None:
                    clone_prompt = self.prepare_voice_clone_prompt(entry)
                    self._active_clone_prompt = clone_prompt
            if (
                not self.clone_x_vector_only
                and self.engine_mode == "qwen3_base_clone"
                and self._tts_base is not None
                and active_prefix is None
            ):
                pass
            if clone_prompt is not None:
                gen_fn = self._tts_base.generate_voice_clone
                call_kwargs = _filter_accepted_kwargs(gen_fn, self._generation_sampling_kwargs())
                use_xvec = bool(getattr(clone_prompt[0], "x_vector_only_mode", True))
                ref_texts = [getattr(it, "ref_text", None) for it in clone_prompt]
                with _TalkerVirtualPrefixContext(self._tts_base, active_prefix):
                    wavs, sr = gen_fn(
                        text=clause_text,
                        language=self.language,
                        ref_text=None if use_xvec else (ref_texts[0] if ref_texts else None),
                        x_vector_only_mode=use_xvec,
                        voice_clone_prompt=clone_prompt,
                        non_streaming_mode=True,
                        **call_kwargs,
                    )
                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pcm = _resample_to_24k(wavs[0], int(sr)) if wavs else np.zeros(0, dtype=np.float32)
                if self.enable_studio_dsp and pcm.size > 0:
                    pcm = self._dsp.process(pcm, reset=True)
                return pcm, elapsed_ms

        gen_fn = self._tts.generate_custom_voice
        call_kwargs = _filter_accepted_kwargs(gen_fn, self._generation_sampling_kwargs())
        with _TalkerVirtualPrefixContext(self._tts, active_prefix):
            wavs, sr = gen_fn(
                text=clause_text,
                speaker=self.speaker,
                language=self.language,
                instruct=eff_instruct,
                **call_kwargs,
            )
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pcm = _resample_to_24k(wavs[0], int(sr)) if wavs else np.zeros(0, dtype=np.float32)
        if self.enable_studio_dsp and pcm.size > 0:
            pcm = self._dsp.process(pcm, reset=True)
        return pcm, elapsed_ms

    def _stream_qwen3_packets(
        self,
        *,
        tts_obj: Any,
        call_kind: str,
        text: str,
        speaker: str,
        language: str,
        instruct: str,
        on_pcm_chunk: Callable[[np.ndarray], None],
        cancel_check: Callable[[], bool] | None = None,
        platonic_prefix_embeds: Any = None,
        clone_prompt: list[Any] | None = None,
        is_first_clause: bool = True,
        stress_words: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run causal codec-packet streaming with optional WOLA crossfade and studio DSP."""
        import torch

        model = tts_obj.model
        talker = model.talker
        speech_tok_model = model.speech_tokenizer.model
        decoder = speech_tok_model.decoder

        total_upsample = int(getattr(decoder, "total_upsample", FRAME_SAMPLES))
        output_sr = int(getattr(speech_tok_model, "output_sample_rate", TARGET_SAMPLE_RATE))

        talker_cfg = getattr(getattr(model, "config", None), "talker_config", None) or getattr(
            talker, "config", None
        )
        vocab_size = int(getattr(talker_cfg, "vocab_size", 4300))
        codec_eos_id = int(getattr(talker_cfg, "codec_eos_token_id", 4198))
        valid_codec_limit = vocab_size - 1024

        overlap_samples = int(round(max(0.0, float(self.wola_crossfade_ms)) * TARGET_SAMPLE_RATE / 1000.0))
        overlap_samples = min(overlap_samples, total_upsample // 2)

        left_ref_bqt: torch.Tensor | None = None
        if call_kind == "voice_clone" and clone_prompt:
            rc = getattr(clone_prompt[0], "ref_code", None)
            if rc is not None and rc.ndim == 2 and rc.shape[0] > 0:
                n_ref = min(4, int(rc.shape[0]))
                left_ref_bqt = (
                    rc[-n_ref:].detach().to(device=decoder.device if hasattr(decoder, "device") else model.device)
                    .transpose(0, 1)
                    .unsqueeze(0)
                )

        if self.enable_studio_dsp and is_first_clause:
            self._dsp.reset()

        frames_codes: list[torch.Tensor] = []
        emitted_frames = 0
        ttfa_ms: float | None = None
        t_stream0 = time.perf_counter()
        self._unemitted_stream_frames = 0
        prev_tail: np.ndarray | None = None
        first_chunk_emitted = False

        def _emit_processed(pcm_piece: np.ndarray, *, fade_in: bool = False) -> None:
            nonlocal ttfa_ms, first_chunk_emitted
            if pcm_piece.size == 0:
                return
            out = pcm_piece
            if self.enable_studio_dsp:
                out = self._dsp.process(out)
            if fade_in and not first_chunk_emitted and overlap_samples > 0:
                out = apply_raised_cosine_fade(out, fade_in_samples=min(120, out.size // 4))
            first_chunk_emitted = True
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t_stream0) * 1000.0
            on_pcm_chunk(out)

        def _decode_and_emit(start_frame: int, end_frame: int, accum_btq: torch.Tensor) -> None:
            nonlocal emitted_frames, prev_tail
            ctx_start = max(0, start_frame - DECODER_LEFT_CONTEXT_FRAMES)
            ctx = start_frame - ctx_start
            # Qwen3TTSTokenizerV2Decoder.forward expects [B, Q, T].
            codes_bqt = accum_btq.transpose(1, 2)
            if ctx_start == 0 and left_ref_bqt is not None:
                ref_cat = left_ref_bqt.to(device=codes_bqt.device, dtype=codes_bqt.dtype)
                window_bqt = torch.cat([ref_cat, codes_bqt[:, :, :end_frame]], dim=-1)
                ctx_offset = int(ref_cat.shape[-1]) * total_upsample
            else:
                window_bqt = (
                    codes_bqt
                    if ctx_start == 0 and end_frame == codes_bqt.shape[-1]
                    else codes_bqt[:, :, ctx_start:end_frame]
                )
                ctx_offset = ctx * total_upsample

            with torch.no_grad():
                wav_chunk = decoder(window_bqt)

            use_wola = overlap_samples > 0 and ctx_offset >= overlap_samples
            slice_idx = (ctx_offset - overlap_samples) if (use_wola and prev_tail is not None) else ctx_offset
            pcm_t = wav_chunk[0, 0, slice_idx:]
            pcm = pcm_t.detach().float().cpu().numpy()
            if output_sr != TARGET_SAMPLE_RATE:
                pcm = _resample_to_24k(pcm, output_sr)
            else:
                pcm = np.ascontiguousarray(pcm, dtype=np.float32)

            emitted_frames = end_frame
            self._unemitted_stream_frames = max(0, len(frames_codes) - emitted_frames)

            if overlap_samples > 0 and pcm.size > overlap_samples * 2:
                if prev_tail is not None and slice_idx == ctx_offset - overlap_samples:
                    blended = wola_crossfade_chunks(prev_tail, pcm[:overlap_samples])
                    body = pcm[overlap_samples:-overlap_samples]
                    prev_tail = pcm[-overlap_samples:].copy()
                    to_emit = np.concatenate([blended, body], axis=0) if body.size > 0 else blended
                    _emit_processed(to_emit, fade_in=False)
                else:
                    prev_tail = pcm[-overlap_samples:].copy()
                    _emit_processed(pcm[:-overlap_samples], fade_in=(start_frame == 0))
            else:
                if prev_tail is not None:
                    pcm = np.concatenate([prev_tail, pcm], axis=0) if pcm.size > 0 else prev_tail
                    prev_tail = None
                _emit_processed(pcm, fade_in=(start_frame == 0 and overlap_samples > 0))

        def _talker_hook(_module: Any, _args: Any, outputs: Any) -> None:
            hs = getattr(outputs, "hidden_states", None)
            if hs is None and isinstance(outputs, tuple) and len(outputs) > 3:
                hs = outputs[3]
            if not (isinstance(hs, tuple) and len(hs) == 2):
                return
            codec_ids = hs[1]
            if codec_ids is None or codec_ids.ndim != 2 or codec_ids.shape[0] < 1:
                return
            cb0 = int(codec_ids[0, 0].item())
            if cb0 == codec_eos_id or cb0 >= valid_codec_limit:
                return

            frames_codes.append(codec_ids[:1].detach())
            total_frames = len(frames_codes)
            self._unemitted_stream_frames = total_frames - emitted_frames
            if emitted_frames == 0 and total_frames == self.first_packet_frames:
                accum_btq = torch.stack(frames_codes, dim=1)
                _decode_and_emit(0, total_frames, accum_btq)
            elif emitted_frames > 0 and (total_frames - emitted_frames) >= self.packet_frames:
                accum_btq = torch.stack(frames_codes, dim=1)
                _decode_and_emit(emitted_frames, total_frames, accum_btq)

        if cancel_check is not None and cancel_check():
            return {
                "ttfa_ms": 0.0,
                "elapsed_ms": 0.0,
                "total_frames": 0,
                "emitted_frames": 0,
                "cancelled": True,
            }

        stopping_criteria = _build_stopping_criteria(cancel_check)
        hook_handle = talker.register_forward_hook(_talker_hook)
        orig_talker_generate = getattr(talker, "generate", None)

        if callable(orig_talker_generate) and stopping_criteria is not None:
            from transformers import StoppingCriteriaList

            def _wrapped_talker_generate(*args: Any, **kwargs: Any) -> Any:
                existing = kwargs.get("stopping_criteria")
                if existing is not None:
                    kwargs["stopping_criteria"] = StoppingCriteriaList(
                        list(existing) + list(stopping_criteria)
                    )
                else:
                    kwargs["stopping_criteria"] = stopping_criteria
                return orig_talker_generate(*args, **kwargs)

            talker.generate = _wrapped_talker_generate

        active_prefix = self._resolve_platonic_prefix(platonic_prefix_embeds)
        stress_shift, stress_indices = self._build_stress_context_args(tts_obj, text, stress_words)
        eff_instruct = (
            "" if (active_prefix is not None and not self.allow_dual_instruct) else instruct
        )
        try:
            with (
                torch.no_grad(),
                _TalkerVirtualPrefixContext(
                    tts_obj,
                    active_prefix,
                    stress_shift=stress_shift,
                    stress_indices=stress_indices,
                ),
            ):
                if call_kind == "voice_clone" and clone_prompt is not None:
                    tts_obj._validate_languages([language])
                    input_ids = tts_obj._tokenize_texts([tts_obj._build_assistant_text(text)])
                    voice_clone_prompt_dict = tts_obj._prompt_items_to_voice_clone_prompt(clone_prompt)
                    ref_ids_list = []
                    for it in clone_prompt:
                        rt = getattr(it, "ref_text", None)
                        if getattr(it, "x_vector_only_mode", False) or not rt:
                            ref_ids_list.append(None)
                        else:
                            ref_ids_list.append(tts_obj._tokenize_texts([tts_obj._build_ref_text(rt)])[0])
                    ref_ids = None if all(r is None for r in ref_ids_list) else ref_ids_list
                    sampling_kwargs = self._generation_sampling_kwargs()
                    gen_kwargs = (
                        tts_obj._merge_generate_kwargs(
                            **_filter_accepted_kwargs(tts_obj._merge_generate_kwargs, sampling_kwargs)
                        )
                        if hasattr(tts_obj, "_merge_generate_kwargs")
                        else sampling_kwargs
                    )
                    model.generate(
                        input_ids=input_ids,
                        ref_ids=ref_ids,
                        voice_clone_prompt=voice_clone_prompt_dict,
                        languages=[language],
                        non_streaming_mode=True,
                        **gen_kwargs,
                    )
                elif hasattr(tts_obj, "_tokenize_texts") and hasattr(model, "generate"):
                    if hasattr(tts_obj, "_validate_languages"):
                        tts_obj._validate_languages([language])
                    if hasattr(tts_obj, "_validate_speakers"):
                        tts_obj._validate_speakers([speaker])
                    input_ids = tts_obj._tokenize_texts([tts_obj._build_assistant_text(text)])
                    instruct_ids = (
                        [tts_obj._tokenize_texts([tts_obj._build_instruct_text(eff_instruct)])[0]]
                        if eff_instruct
                        else [None]
                    )
                    sampling_kwargs = self._generation_sampling_kwargs()
                    gen_kwargs = (
                        tts_obj._merge_generate_kwargs(
                            **_filter_accepted_kwargs(tts_obj._merge_generate_kwargs, sampling_kwargs)
                        )
                        if hasattr(tts_obj, "_merge_generate_kwargs")
                        else sampling_kwargs
                    )
                    model.generate(
                        input_ids=input_ids,
                        instruct_ids=instruct_ids,
                        languages=[language],
                        speakers=[speaker],
                        non_streaming_mode=True,
                        **gen_kwargs,
                    )
                elif hasattr(tts_obj, "generate_custom_voice"):
                    gen_fn = tts_obj.generate_custom_voice
                    call_kwargs = _filter_accepted_kwargs(gen_fn, self._generation_sampling_kwargs())
                    gen_fn(
                        text=text,
                        speaker=speaker,
                        language=language,
                        instruct=eff_instruct,
                        **call_kwargs,
                    )
                elif callable(orig_talker_generate):
                    orig_talker_generate(stopping_criteria=stopping_criteria)
        except RuntimeError as exc:
            if not ("non-empty TensorList" in str(exc) and cancel_check is not None and cancel_check()):
                raise
        finally:
            if callable(orig_talker_generate):
                talker.generate = orig_talker_generate
            hook_handle.remove()

        total_frames = len(frames_codes)
        if total_frames > emitted_frames:
            accum_btq = torch.stack(frames_codes, dim=1)
            _decode_and_emit(emitted_frames, total_frames, accum_btq)
        if prev_tail is not None and prev_tail.size > 0:
            faded_tail = apply_raised_cosine_fade(prev_tail, fade_out_samples=min(140, prev_tail.size // 2))
            _emit_processed(faded_tail, fade_in=False)
            prev_tail = None
        self._unemitted_stream_frames = 0

        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_stream0) * 1000.0
        if ttfa_ms is None:
            ttfa_ms = elapsed_ms

        return {
            "ttfa_ms": float(ttfa_ms),
            "elapsed_ms": float(elapsed_ms),
            "total_frames": total_frames,
            "emitted_frames": emitted_frames,
            "cancelled": bool(cancel_check is not None and cancel_check()),
        }

    def _stream_custom_voice_packets(
        self,
        text: str,
        speaker: str,
        language: str,
        instruct: str,
        on_pcm_chunk: Callable[[np.ndarray], None],
        cancel_check: Callable[[], bool] | None = None,
        platonic_prefix_embeds: Any = None,
        is_first_clause: bool = True,
        stress_words: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run packet streaming against CustomVoice ``self._tts``."""
        return self._stream_qwen3_packets(
            tts_obj=self._tts,
            call_kind="custom_voice",
            text=text,
            speaker=speaker,
            language=language,
            instruct=instruct,
            on_pcm_chunk=on_pcm_chunk,
            cancel_check=cancel_check,
            platonic_prefix_embeds=platonic_prefix_embeds,
            is_first_clause=is_first_clause,
            stress_words=stress_words,
        )

    def _stream_voice_clone_packets(
        self,
        text: str,
        language: str,
        clone_prompt: list[Any],
        on_pcm_chunk: Callable[[np.ndarray], None],
        cancel_check: Callable[[], bool] | None = None,
        platonic_prefix_embeds: Any = None,
        is_first_clause: bool = True,
        stress_words: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run packet streaming against Base zero-shot clone ``self._tts_base``."""
        tts_base = self.load_base_model()
        return self._stream_qwen3_packets(
            tts_obj=tts_base,
            call_kind="voice_clone",
            text=text,
            speaker=self.speaker,
            language=language,
            instruct="",
            on_pcm_chunk=on_pcm_chunk,
            cancel_check=cancel_check,
            platonic_prefix_embeds=platonic_prefix_embeds,
            clone_prompt=clone_prompt,
            is_first_clause=is_first_clause,
            stress_words=stress_words,
        )

    def _count_text_tokens(self, text: str) -> int:
        """Count spoken text tokens using Qwen3-TTS processor when available."""
        if not text:
            return 0
        try:
            encoded = self._tts.processor(text=text, return_tensors=None)
            ids = encoded["input_ids"]
            if ids and isinstance(ids[0], list):
                return len(ids[0])
            return len(ids)
        except Exception:
            return len(text.split())

    def _resolve_stall_cue(self, plan: Any, stall_text: str) -> tuple[str, float] | None:
        """Map a planned PSH hesitation cue to `(cue_key, stretch_ratio)` for 0-ms bank lookup."""
        if not self.enable_stall_bank or self.stall_bank is None:
            return None
        if getattr(plan, "self_repair_triggered", False):
            return None
        stall_kind = str(getattr(plan, "stall_kind", ""))
        if stall_kind in ("direct", "speculative_lead"):
            return None
        if stall_kind in ("breath_plus_preface", "micro_preface"):
            for fb_key in ("so_lets_check", "hmm_lets_see", "um_well"):
                if self.stall_bank.has_clip(fb_key):
                    return fb_key, 1.0
            return None

        stretch_ratio = 0.78 if stall_kind == "um_lengthened" else 1.0
        if self.stall_bank.has_clip(stall_kind):
            return stall_kind, stretch_ratio

        norm_text = re.sub(r"[^a-z0-9\s]", "", (stall_text or "").lower()).strip()
        norm_text = re.sub(r"\s+", " ", norm_text)
        for key, text_val in HESITATION_CUE_TEXTS.items():
            norm_cue = re.sub(r"[^a-z0-9\s]", "", text_val.lower()).strip()
            norm_cue = re.sub(r"\s+", " ", norm_cue)
            if norm_text == norm_cue and self.stall_bank.has_clip(key):
                return key, stretch_ratio

        if norm_text in ("ummm well", "um well", "umm well") and self.stall_bank.has_clip("um_well"):
            return "um_well", 0.78
        if norm_text in ("uh", "uh well") and self.stall_bank.has_clip("uh_well"):
            return "uh_well", stretch_ratio
        return None

    def _lookup_cached_stall_pcm(self, plan: Any, stall_text: str) -> tuple[np.ndarray, float] | None:
        """Look up cached speaker-matched PCM in `self.stall_bank`; return None to fall back."""
        resolved = self._resolve_stall_cue(plan, stall_text)
        if resolved is None or self.stall_bank is None:
            return None
        cue_key, stretch_ratio = resolved
        t0 = time.perf_counter()
        try:
            clip = np.asarray(self.stall_bank.get_clip(cue_key, stretch_ratio), dtype=np.float32)
        except Exception as exc:
            logger.debug("Stall bank lookup failed for %r; falling back to TTS: %s", cue_key, exc)
            return None
        if self.stall_gain != 1.0:
            clip = np.clip(clip * float(self.stall_gain), -0.95, 0.95).astype(np.float32)
        if clip.size >= FRAME_SAMPLES and (clip.size % FRAME_SAMPLES) != 0:
            aligned_n = (clip.size // FRAME_SAMPLES) * FRAME_SAMPLES
            clip = apply_raised_cosine_fade(clip[:aligned_n], fade_out_samples=min(192, aligned_n // 8))
        lookup_ms = (time.perf_counter() - t0) * 1000.0
        return np.ascontiguousarray(clip, dtype=np.float32), lookup_ms

    def _resolve_effective_wait_ms(
        self,
        predicted_wait_ms: float,
        is_thinking: bool,
        speculative_lead: str | None,
        force_self_repair: bool,
    ) -> float:
        """Apply `self.stall_threshold_ms` while preserving default 180 ms PSH behavior."""
        if is_thinking or speculative_lead or force_self_repair:
            return predicted_wait_ms
        if predicted_wait_ms < self.stall_threshold_ms:
            return 0.0
        if self.stall_threshold_ms < 180.0 and predicted_wait_ms < 180.0:
            return 180.0
        return predicted_wait_ms

    def emit_stall_audio(
        self,
        predicted_wait_ms: float = 0.0,
        is_thinking: bool = False,
        tone: str = "warm",
        rate: str = "normal",
        on_pcm_chunk: Callable[[np.ndarray, Any, np.ndarray], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Emit PSH `[in-breath]` + cached 0-ms stall PCM (with TTS fallback) for live turns."""
        from arcuate.shm_bus import DialogueState

        effective_wait = self._resolve_effective_wait_ms(
            predicted_wait_ms=predicted_wait_ms,
            is_thinking=is_thinking,
            speculative_lead=None,
            force_self_repair=False,
        )
        plan = plan_psh_turn(
            self.psh_controller,
            predicted_wait_ms=effective_wait,
            is_thinking=is_thinking,
        )
        gaze_vec = build_kinematic_vec(gaze_aversion=plan.use_gaze_aversion, tone=tone)
        t0 = time.perf_counter()
        floor_claim_ms: float | None = None

        if plan.stall_kind != "direct":
            for breath_frame in synthesize_in_breath_frames(
                plan.in_breath_frames, psh_controller=self.psh_controller
            ):
                if cancel_check is not None and cancel_check():
                    break
                if self.stall_gain != 1.0:
                    breath_frame = np.clip(
                        breath_frame * float(self.stall_gain), -0.95, 0.95
                    ).astype(np.float32)
                if floor_claim_ms is None:
                    floor_claim_ms = (time.perf_counter() - t0) * 1000.0
                if on_pcm_chunk is not None:
                    on_pcm_chunk(breath_frame, DialogueState.THINKING_RETRIEVING, gaze_vec)

            stall_text = (
                oralize_text(plan.stall_text) if (self.oralize and plan.stall_text) else plan.stall_text
            )
            if stall_text and not (cancel_check is not None and cancel_check()):
                cached = self._lookup_cached_stall_pcm(plan, stall_text)
                if cached is not None:
                    pcm_stall, _ = cached
                    if floor_claim_ms is None:
                        floor_claim_ms = (time.perf_counter() - t0) * 1000.0
                    if on_pcm_chunk is not None and pcm_stall.size > 0:
                        on_pcm_chunk(pcm_stall, DialogueState.SPEAKING_FILLER_BACKCHANNEL, gaze_vec)
                elif self._tts is not None:
                    self.stream_clause_audio(
                        text=stall_text,
                        tone="curious_thinking",
                        rate=rate,
                        on_pcm_chunk=(
                            (lambda c: on_pcm_chunk(c, DialogueState.SPEAKING_FILLER_BACKCHANNEL, gaze_vec))
                            if on_pcm_chunk is not None
                            else None
                        ),
                        cancel_check=cancel_check,
                    )

        return {
            "stall_kind": plan.stall_kind,
            "stall_text": plan.stall_text,
            "floor_claim_ms": floor_claim_ms,
            "use_gaze_aversion": plan.use_gaze_aversion,
        }

    def _build_stress_context_args(
        self,
        tts_obj: Any,
        text: str,
        stress_words: list[str] | None,
    ) -> tuple[Any | None, list[int]]:
        """Build orthogonal lexical-null-space emphasis vector and matching token indices."""
        if not stress_words or not text:
            return None, []
        import torch

        if not self._nullspace_proj_checked:
            self._nullspace_proj_checked = True
            ns_path = _REPO_ROOT / "results" / "sprint10_13" / "nullspace_stress_35b.pt"
            if ns_path.is_file():
                try:
                    data = torch.load(ns_path, map_location="cpu", weights_only=False)
                    if isinstance(data, dict) and "U_lex" in data:
                        self._nullspace_u_lex = torch.as_tensor(data["U_lex"], dtype=torch.float32)
                except Exception:
                    self._nullspace_u_lex = None

        # Find token positions inside assistant text prompt matching emphasis words.
        proc = getattr(tts_obj, "processor", None)
        tok = getattr(proc, "tokenizer", None)
        indices: list[int] = []
        hidden_dim = 2048
        talker = getattr(getattr(tts_obj, "model", None), "talker", None)
        if talker is not None and hasattr(talker, "config"):
            hidden_dim = int(getattr(talker.config, "hidden_size", 2048))

        if tok is not None and hasattr(tok, "__call__"):
            try:
                enc = tok(text, return_tensors=None)
                ids = enc["input_ids"]
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                target_low = {w.lower() for w in stress_words if w}
                for pos, tid in enumerate(ids):
                    dec = str(tok.decode([tid])).strip(" .,!?;:\"'").lower()
                    if dec and any(dec == tw or (len(dec) >= 3 and dec in tw) for tw in target_low):
                        # Assistant prompt prefix typically starts around token offset 3
                        indices.append(3 + pos)
            except Exception:
                indices = []
        if not indices:
            # Deterministic fallback span on content tokens
            words = text.split()
            target_low = {w.lower() for w in stress_words if w}
            for w_i, w in enumerate(words):
                if w.strip(".,!?;:\"'").lower() in target_low:
                    indices.append(3 + w_i)
        if not indices:
            return None, []

        # Build unit-norm direction orthogonal to lexical subspace U_lex.
        gen = torch.Generator(device="cpu").manual_seed(1024)
        raw_dir = torch.randn(hidden_dim, generator=gen, dtype=torch.float32)
        if self._nullspace_u_lex is not None and self._nullspace_u_lex.shape[0] == hidden_dim:
            u = self._nullspace_u_lex
            raw_dir = raw_dir - u @ (u.T @ raw_dir)
        norm = float(torch.linalg.norm(raw_dir))
        if norm > 1e-8:
            raw_dir = raw_dir / norm
        stress_shift = raw_dir * (0.04 * float(self.stress_gain))
        return stress_shift, indices

    def stream_clause_audio(
        self,
        text: str,
        tone: str = "warm",
        rate: str = "normal",
        on_pcm_chunk: Callable[[np.ndarray], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        platonic_prefix_embeds: Any = None,
        stress_words: list[str] | None = None,
        is_first_clause: bool = True,
    ) -> dict[str, Any]:
        """Stream 24 kHz float32 PCM chunks for a single clause via selected voice engine."""
        cleaned_raw = " ".join((text or "").strip().split())
        if not cleaned_raw:
            return {"ttfa_ms": 0.0, "elapsed_ms": 0.0, "total_frames": 0, "emitted_frames": 0, "cancelled": False}

        cleaned, inline_stress = extract_emphasis_words(cleaned_raw)
        all_stress = list(dict.fromkeys([*(stress_words or []), *inline_stress]))
        spoken = oralize_text(cleaned) if self.oralize else cleaned
        emit_fn = on_pcm_chunk if on_pcm_chunk is not None else (lambda _pcm: None)

        if self.engine_mode == "kokoro_onnx":
            kokoro = self._get_or_load_kokoro()
            return kokoro.stream_clause_audio(
                text=spoken,
                tone=tone,
                rate=rate,
                on_pcm_chunk=emit_fn,
                cancel_check=cancel_check,
            )

        if self._tts is None and self._tts_base is None:
            raise RuntimeError("BetaExpressiveBackend.load() must be called before stream_clause_audio().")

        instruct = map_tone_rate_to_instruct(tone=tone, rate=rate)
        active_prefix = self._resolve_platonic_prefix(platonic_prefix_embeds)

        is_mock_tts = self._tts is not None and type(self._tts).__name__ == "_MockLiveTTS"
        if self.engine_mode == "qwen3_base_clone" and not is_mock_tts:
            clone_prompt = self._active_clone_prompt
            if clone_prompt is None:
                entry = self._ensure_voice_library().get(self.active_voice_id)
                if entry is not None:
                    clone_prompt = self.prepare_voice_clone_prompt(entry)
                    self._active_clone_prompt = clone_prompt
            if clone_prompt is not None:
                tts_base = self.load_base_model()
                if self.streaming and self._supports_packet_streaming(tts_base):
                    return self._stream_voice_clone_packets(
                        text=spoken,
                        language=self.language,
                        clone_prompt=clone_prompt,
                        on_pcm_chunk=emit_fn,
                        cancel_check=cancel_check,
                        platonic_prefix_embeds=active_prefix,
                        is_first_clause=is_first_clause,
                        stress_words=all_stress,
                    )

        if self.streaming and self._supports_packet_streaming():
            return self._stream_custom_voice_packets(
                text=spoken,
                speaker=self.speaker,
                language=self.language,
                instruct=instruct,
                on_pcm_chunk=emit_fn,
                cancel_check=cancel_check,
                platonic_prefix_embeds=active_prefix,
                is_first_clause=is_first_clause,
                stress_words=all_stress,
            )

        pcm, elapsed_ms = self._synthesize_clause(
            spoken,
            instruct,
            platonic_prefix_embeds=active_prefix,
        )
        if cancel_check is None or not cancel_check():
            emit_fn(pcm)
        frames = int(math.ceil(pcm.size / float(FRAME_SAMPLES))) if pcm.size > 0 else 0
        return {
            "ttfa_ms": float(elapsed_ms),
            "elapsed_ms": float(elapsed_ms),
            "total_frames": frames,
            "emitted_frames": frames,
            "cancelled": bool(cancel_check is not None and cancel_check()),
        }

    def synthesize_span_turn(
        self,
        case_id: str,
        user_prompt_wav: str | Path | None,
        brain_oral_text: str,
        tone: str,
        rate: str,
        out_wav_path: str | Path,
        shm_bus: ShmAvatarBus | None = None,
        barge_in_at_s: float | None = None,
        barge_in_wav: str | Path | None = None,
        predicted_wait_ms: float = 0.0,
        is_thinking: bool = False,
        speculative_lead: str | None = None,
        user_addendum: str | None = None,
        force_self_repair: bool = False,
        platonic_prefix_embeds: Any = None,
    ) -> TurnResult:
        """Synthesize a grounded turn via packet streaming (or clause fallback) with PSH & barge-in."""
        del user_prompt_wav  # Beta's expressive mouth conditions directly on oral text + instruct.
        if self._tts is None:
            raise RuntimeError("BetaExpressiveBackend.load() must be called before synthesize_span_turn().")

        import torch
        from arcuate.shm_bus import DialogueState

        snap_before = _safe_snapshot()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats(0)

        turn_t0 = time.perf_counter()
        self.reset()

        barge_16k = np.zeros(0, dtype=np.float32)
        if barge_in_wav is not None:
            try:
                wav_raw, wav_sr = sf.read(str(barge_in_wav), dtype="float32", always_2d=False)
                barge_16k = _resample_audio(wav_raw, int(wav_sr), 16000)
            except Exception:
                barge_16k = np.zeros(0, dtype=np.float32)

        cut_samples: int | None = None
        if barge_in_at_s is not None:
            cut_frames = max(1, math.ceil(max(0.0, float(barge_in_at_s)) / FRAME_DURATION_S))
            cut_samples = cut_frames * FRAME_SAMPLES

        raw_text = " ".join((brain_oral_text or "").strip().split())
        source_text = oralize_text(raw_text) if self.oralize else raw_text
        instruct = map_tone_rate_to_instruct(tone=tone, rate=rate)
        effective_wait_ms = self._resolve_effective_wait_ms(
            predicted_wait_ms=predicted_wait_ms,
            is_thinking=is_thinking,
            speculative_lead=speculative_lead,
            force_self_repair=force_self_repair,
        )
        plan = plan_psh_turn(
            self.psh_controller,
            predicted_wait_ms=effective_wait_ms,
            is_thinking=is_thinking,
            speculative_lead=speculative_lead,
            user_addendum=user_addendum,
            force_self_repair=force_self_repair,
            brain_oral_text=raw_text,
        )
        stall_text_spoken = (
            oralize_text(plan.stall_text) if (self.oralize and plan.stall_text) else plan.stall_text
        )

        audio_chunks: list[np.ndarray] = []
        frame_latencies_ms: list[float] = []
        clause_latencies_ms: list[float] = []
        cumulative_samples = 0
        ttfa_ms: float | None = None
        floor_claim_ms: float | None = None
        barge_trigger_t: float | None = None
        barge_in_triggered = False
        barge_turn_ears_cursor = 0

        def _check_barge_in() -> bool:
            nonlocal barge_in_triggered, barge_trigger_t, barge_turn_ears_cursor
            if barge_in_triggered:
                return True
            effective_samples = cumulative_samples + self._unemitted_stream_frames * FRAME_SAMPLES
            if cut_samples is not None and effective_samples >= cut_samples:
                barge_in_triggered = True
                barge_trigger_t = time.perf_counter()
                return True
            if (
                barge_in_at_s is None
                and self._turn_ears is not None
                and barge_16k.size >= barge_turn_ears_cursor + self._turn_ears.STEP_SAMPLES
            ):
                step = self._turn_ears.STEP_SAMPLES
                seg = barge_16k[barge_turn_ears_cursor : barge_turn_ears_cursor + step]
                barge_turn_ears_cursor += step
                hit, _ = self._turn_ears.detect_barge_in(seg)
                if hit:
                    barge_in_triggered = True
                    barge_trigger_t = time.perf_counter()
                    return True
            return False

        def _emit_audio(
            pcm_chunk: np.ndarray,
            dialogue_state: DialogueState,
            kinematic_vec: np.ndarray | None,
            is_stall: bool = False,
        ) -> int:
            nonlocal cumulative_samples, floor_claim_ms
            if pcm_chunk.size == 0:
                return 0
            if cut_samples is not None:
                rem = cut_samples - cumulative_samples
                if rem <= 0:
                    return 0
                if pcm_chunk.size > rem:
                    pcm_chunk = np.ascontiguousarray(pcm_chunk[:rem], dtype=np.float32)
            if is_stall and floor_claim_ms is None:
                floor_claim_ms = (time.perf_counter() - turn_t0) * 1000.0
            audio_chunks.append(pcm_chunk)
            cumulative_samples += pcm_chunk.size
            frame_latencies_ms.extend(
                push_pcm_frames_to_bus(
                    pcm_chunk,
                    shm_bus=shm_bus,
                    dialogue_state=dialogue_state,
                    kinematic_vec=kinematic_vec,
                )
            )
            return int(math.ceil(pcm_chunk.size / float(FRAME_SAMPLES)))

        use_streaming = bool(self.streaming and self._supports_packet_streaming())
        active_prefix = self._resolve_platonic_prefix(platonic_prefix_embeds)
        gaze_vec = build_kinematic_vec(gaze_aversion=plan.use_gaze_aversion, tone=tone)
        answer_k_vec = build_kinematic_vec(gaze_aversion=False, tone=tone)

        # 1. PSH stall / [in-breath] / Levelt self-repair pivot frames (when attached & active).
        stall_spoken_parts: list[str] = []
        if plan.stall_kind != "direct":
            for breath_frame in synthesize_in_breath_frames(
                plan.in_breath_frames, psh_controller=self.psh_controller
            ):
                if _check_barge_in():
                    break
                _emit_audio(
                    breath_frame,
                    DialogueState.THINKING_RETRIEVING,
                    gaze_vec,
                    is_stall=True,
                )
            if stall_text_spoken and not _check_barge_in():
                cached_stall = self._lookup_cached_stall_pcm(plan, stall_text_spoken)
                if cached_stall is not None:
                    wav_cached, lookup_ms = cached_stall
                    clause_latencies_ms.append(lookup_ms)
                    _emit_audio(
                        wav_cached, DialogueState.SPEAKING_FILLER_BACKCHANNEL, gaze_vec, is_stall=True
                    )
                elif use_streaming:
                    _stream_res = self._stream_custom_voice_packets(
                        text=stall_text_spoken,
                        speaker=self.speaker,
                        language=self.language,
                        instruct=map_tone_rate_to_instruct("curious_thinking", rate),
                        on_pcm_chunk=lambda c: _emit_audio(
                            c, DialogueState.SPEAKING_FILLER_BACKCHANNEL, gaze_vec, is_stall=True
                        ),
                        cancel_check=_check_barge_in,
                        platonic_prefix_embeds=active_prefix,
                    )
                    clause_latencies_ms.append(_stream_res["elapsed_ms"])
                else:
                    wav_s, synth_ms = self._synthesize_clause(
                        stall_text_spoken,
                        map_tone_rate_to_instruct("curious_thinking", rate),
                        platonic_prefix_embeds=active_prefix,
                    )
                    clause_latencies_ms.append(synth_ms)
                    _emit_audio(
                        wav_s, DialogueState.SPEAKING_FILLER_BACKCHANNEL, gaze_vec, is_stall=True
                    )
                stall_spoken_parts.append(stall_text_spoken)

        # 2. Grounded answer clauses.
        clauses = split_clauses(
            source_text,
            min_first_clause_chars=self.min_first_clause_chars,
            first_packet_min_words=self.first_packet_min_words,
            clause_max_words=self.clause_max_words,
        )
        crossfade_samples = max(0, int(round(self.crossfade_ms * TARGET_SAMPLE_RATE / 1000.0)))
        spoken_clauses: list[str] = list(stall_spoken_parts)
        unread_clauses: list[str] = []

        if use_streaming:
            for c_idx, clause in enumerate(clauses):
                if _check_barge_in():
                    unread_clauses.extend(clauses[c_idx:])
                    break

                clause_emitted_frames = 0

                def _on_answer_chunk(chunk: np.ndarray) -> None:
                    nonlocal ttfa_ms, clause_emitted_frames
                    if ttfa_ms is None:
                        ttfa_ms = (time.perf_counter() - turn_t0) * 1000.0
                    clause_emitted_frames += _emit_audio(
                        chunk, DialogueState.SPEAKING_GROUNDED_ANSWER, answer_k_vec
                    )

                stream_info = self._stream_custom_voice_packets(
                    text=clause,
                    speaker=self.speaker,
                    language=self.language,
                    instruct=instruct,
                    on_pcm_chunk=_on_answer_chunk,
                    cancel_check=_check_barge_in,
                    platonic_prefix_embeds=active_prefix,
                )
                clause_latencies_ms.append(stream_info["elapsed_ms"])
                if stream_info["cancelled"]:
                    # Attribute spoken prefix of interrupted clause proportionally.
                    words = clause.split()
                    if clause_emitted_frames <= 0 or not words:
                        unread_clauses.extend(clauses[c_idx:])
                    else:
                        est_words = max(1, min(len(words), round((clause_emitted_frames / FRAME_RATE_HZ) * 2.5)))
                        spoken_clauses.append(" ".join(words[:est_words]))
                        if est_words < len(words):
                            unread_clauses.append(" ".join(words[est_words:]))
                        unread_clauses.extend(clauses[c_idx + 1 :])
                    break
                spoken_clauses.append(clause)
            audio_out = (
                np.concatenate(audio_chunks, axis=0).astype(np.float32, copy=False)
                if audio_chunks
                else np.zeros(0, dtype=np.float32)
            )
        else:
            # Sprint-1 compatible non-streaming clause synthesis + crossfade path.
            answer_wavs: list[np.ndarray] = []
            for c_idx, clause in enumerate(clauses):
                if cut_samples is not None and cumulative_samples >= cut_samples:
                    unread_clauses.extend(clauses[c_idx:])
                    break
                wav_c, synth_ms = self._synthesize_clause(
                    clause,
                    instruct,
                    platonic_prefix_embeds=active_prefix,
                )
                clause_latencies_ms.append(synth_ms)
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - turn_t0) * 1000.0
                answer_wavs.append(wav_c)
                spoken_clauses.append(clause)
                cumulative_samples += wav_c.size
                if cut_samples is not None and cumulative_samples >= cut_samples:
                    unread_clauses.extend(clauses[c_idx + 1 :])
                    break

            answer_audio = _concat_with_crossfade(answer_wavs, fade_samples=crossfade_samples)
            if cut_samples is not None:
                stall_samples = sum(c.size for c in audio_chunks)
                rem_samples = max(0, cut_samples - stall_samples)
                if answer_audio.size > rem_samples:
                    answer_audio = np.ascontiguousarray(answer_audio[:rem_samples], dtype=np.float32)

            if answer_audio.size > 0:
                frame_latencies_ms.extend(
                    push_pcm_frames_to_bus(
                        answer_audio,
                        shm_bus=shm_bus,
                        dialogue_state=DialogueState.SPEAKING_GROUNDED_ANSWER,
                        kinematic_vec=answer_k_vec if self.psh_controller is not None else None,
                    )
                )

            all_parts = [*audio_chunks, answer_audio] if answer_audio.size > 0 else list(audio_chunks)
            audio_out = _concat_with_crossfade(all_parts, fade_samples=crossfade_samples) if len(all_parts) > 1 else (all_parts[0] if all_parts else np.zeros(0, dtype=np.float32))

        if cut_samples is not None and audio_out.size > cut_samples:
            audio_out = np.ascontiguousarray(audio_out[:cut_samples], dtype=np.float32)

        barge_in_stop_latency_ms: float | None = None
        if barge_in_at_s is not None or barge_in_triggered:
            t_barge = barge_trigger_t if barge_trigger_t is not None else time.perf_counter()
            if shm_bus is not None:
                shm_bus.flush_on_barge_in()
            barge_in_stop_latency_ms = (time.perf_counter() - t_barge) * 1000.0

        total_synth_ms = (time.perf_counter() - turn_t0) * 1000.0
        out_path = Path(out_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio_out, TARGET_SAMPLE_RATE, subtype="PCM_16")

        duration_s = float(audio_out.size) / float(TARGET_SAMPLE_RATE)
        if ttfa_ms is None:
            ttfa_ms = total_synth_ms
        rtf = (total_synth_ms / 1000.0) / duration_s if duration_s > 0.0 else 0.0
        spoken_ledger_text = " ".join(s for s in spoken_clauses if s).strip()
        unread_remainder = " ".join(u for u in unread_clauses if u).strip()

        snap_after = _safe_snapshot()
        torch_peak_mib = (
            torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
            if torch.cuda.is_available() and torch.cuda.is_initialized()
            else 0.0
        )
        peak_gpu1_vram_mib = max(torch_peak_mib, float(snap_after.get("gpu1_used_mib", 0.0)))
        host_ram_delta_mib = round(
            float(snap_before.get("host_mem_avail_mib", 0.0))
            - float(snap_after.get("host_mem_avail_mib", 0.0)),
            2,
        )

        return TurnResult(
            case_id=case_id,
            backend=self.name,
            wav_path=str(out_path),
            sample_rate=TARGET_SAMPLE_RATE,
            duration_s=duration_s,
            ttfa_ms=float(ttfa_ms),
            total_synth_ms=float(total_synth_ms),
            rtf=float(rtf),
            frame_latencies_ms=frame_latencies_ms,
            span_prefill_latencies_ms=clause_latencies_ms,
            barge_in_stop_latency_ms=barge_in_stop_latency_ms,
            spoken_ledger_text=spoken_ledger_text,
            model_text_tokens=self._count_text_tokens(spoken_ledger_text),
            peak_gpu1_vram_mib=float(peak_gpu1_vram_mib),
            host_ram_delta_mib=float(host_ram_delta_mib),
            floor_claim_ms=floor_claim_ms,
            stall_kind=plan.stall_kind,
            self_repair_triggered=plan.self_repair_triggered,
            unread_remainder=unread_remainder,
        )

    def close(self) -> None:
        """Release Qwen3-TTS, Kokoro, clone prompts, and TurnEars resources idempotently."""
        self._tts = None
        self._tts_base = None
        if self._kokoro_backend is not None:
            try:
                self._kokoro_backend.close()
            except Exception:
                pass
            self._kokoro_backend = None
        self._clone_prompt_cache.clear()
        self._active_clone_prompt = None
        self._turn_ears = None
        self._unemitted_stream_frames = 0
        self._stall_bank_warmed = False
        self._active_platonic_prefix = None
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()


__all__ = [
    "BetaExpressiveBackend",
    "DEFAULT_LANGUAGE",
    "DEFAULT_QWEN3_TTS_MODEL_ID",
    "DEFAULT_SPEAKER",
    "map_tone_rate_to_instruct",
    "oralize_text",
    "split_clauses",
]
