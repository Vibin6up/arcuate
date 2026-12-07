"""Proposal 2 (PSH-Pivot): Human stall, gaze aversion, and Levelt self-repair controller."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
import re
from typing import Any, Callable

import librosa
import numpy as np
from scipy.signal import resample_poly

from arcuate.shm_bus import KINEMATIC_VEC_DIM, DialogueState

SAMPLE_RATE_24K = 24000
GLOTTAL_CUTOFF_TAPER_MS = 8.0

HESITATION_CUES: tuple[str, ...] = (
    "um_well",
    "hmm_lets_see",
    "uh_well",
    "so_lets_check",
)

HESITATION_CUE_TEXTS: dict[str, str] = {
    "um_well": "Um, well...",
    "hmm_lets_see": "Hmm, let's see...",
    "uh_well": "Uh, well...",
    "so_lets_check": "So, let's check...",
}

_STALL_ONLY_RE = re.compile(
    r"^(?:(?:um+|uh+|er+|ah+|hmm+|hm+|well|so|okay|ok|alright|sure|"
    r"let\s+me\s+(?:check|see|look)(?:\s+(?:on\s+that|into\s+that|that))?|"
    r"let['’]?s\s+(?:see|check)|one\s+moment|just\s+a\s+second)[,.\s…\u2014-]*)+$",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|nothing|neither|nowhere|cannot|can't|won't|"
    r"don't|doesn't|didn't|isn't|aren't|wasn't|weren't|haven't|hasn't|"
    r"couldn't|shouldn't|wouldn't|unavailable|closed|denied|rejected|"
    r"false|incorrect|wrong|out\s+of\s+stock|unable|impossible|sold\s+out)\b",
    re.IGNORECASE,
)

_AFFIRMATION_RE = re.compile(
    r"\b(?:yes|yeah|yep|available|open|approved|accepted|true|correct|"
    r"enabled|active|in\s+stock|confirmed|ready|valid|will|can|is|are)\b",
    re.IGNORECASE,
)

_HEDGE_RE = re.compile(
    r"\b(?:about|around|roughly|approximately|approx|maybe|probably|"
    r"possibly|looks\s+like|seems\s+like|might|several|some|a\s+few|"
    r"(?:this|tomorrow)\s+(?:morning|afternoon|evening|week)|tomorrow|later|soon|usually|normally|"
    r"typically|generally|options?|standard|something\s+like)\b",
    re.IGNORECASE,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9-])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9-])")
_CODE_TOKEN_RE = re.compile(r"\b[A-Z]{1,5}-\d{1,6}(?:-[A-Z0-9]+)*\b")
_DAY_OR_MONTH_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class StallPlan:
    """Scheduled human-like stall action and cognitive gaze aversion targets."""

    tier: int
    kind: str
    cue_key: str
    cue_text: str
    target_onset_ms: float
    gaze_yaw: float
    gaze_pitch: float
    stretch_ratio: float


@dataclass(frozen=True)
class SelfRepairPlan:
    """Levelt overt self-repair plan when grounded output diverges from a lead."""

    triggered: bool
    repair_type: str
    pivot_text: str
    reparandum_text: str
    full_repair_text: str
    cutoff_pause_ms: float


def _apply_edge_taper(pcm: np.ndarray, fade_in_ms: float, fade_out_ms: float, sr: int) -> np.ndarray:
    """Apply smooth raised-cosine edge tapers to eliminate click discontinuities."""
    out = np.asarray(pcm, dtype=np.float32).copy()
    n = out.size
    if n == 0:
        return out

    n_in = min(n // 2, int(round(max(0.0, fade_in_ms) * sr / 1000.0)))
    n_out = min(n - n_in, int(round(max(0.0, fade_out_ms) * sr / 1000.0)))

    if n_in > 0:
        win_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_in, dtype=np.float32) / float(n_in)))
        out[:n_in] *= win_in
    if n_out > 0:
        win_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, n_out + 1, dtype=np.float32) / float(n_out)))
        out[-n_out:] *= win_out
    return out


def apply_glottal_cutoff_pcm(pcm_24k: np.ndarray, pause_ms: float = 100.0) -> np.ndarray:
    """Apply an 8 ms raised-cosine glottal cutoff taper and append a clean micro-pause."""
    audio = np.asarray(pcm_24k, dtype=np.float32).reshape(-1).copy()
    taper_samples = min(audio.size, int(round(GLOTTAL_CUTOFF_TAPER_MS * SAMPLE_RATE_24K / 1000.0)))
    if taper_samples > 0:
        fade = 0.5 * (
            1.0 + np.cos(np.pi * np.arange(1, taper_samples + 1, dtype=np.float32) / float(taper_samples))
        )
        audio[-taper_samples:] *= fade

    pause_samples = int(round(max(0.0, pause_ms) * SAMPLE_RATE_24K / 1000.0))
    if pause_samples <= 0:
        return audio
    return np.concatenate((audio, np.zeros(pause_samples, dtype=np.float32)))


class StallAudioBank:
    """24 kHz mono float32 cache for [in-breath] and speaker-matched hesitation clips."""

    def __init__(self, sample_rate: int = SAMPLE_RATE_24K, seed: int = 42) -> None:
        self.sample_rate = int(sample_rate)
        self._rng = np.random.default_rng(seed)
        self._clips: dict[str, np.ndarray] = {}
        self._stretched_cache: dict[tuple[str, float], np.ndarray] = {}

        self._clips["in_breath"] = self._generate_in_breath()
        for cue_key in HESITATION_CUES:
            self._clips[cue_key] = self._generate_fallback_hesitation(cue_key)

    def _normalize_dbfs(self, audio: np.ndarray, target_dbfs: float) -> np.ndarray:
        """Scale float32 audio to target RMS dBFS with zero DC offset."""
        centered = audio.astype(np.float64) - float(np.mean(audio))
        rms = float(np.sqrt(np.mean(centered**2)))
        if rms <= 1e-9:
            return np.zeros_like(audio, dtype=np.float32)
        target_rms = 10.0 ** (target_dbfs / 20.0)
        scaled = centered * (target_rms / rms)
        return np.clip(scaled, -0.95, 0.95).astype(np.float32)

    def _generate_in_breath(self, duration_ms: float = 320.0, target_dbfs: float = -26.0) -> np.ndarray:
        """Generate a natural ~320 ms vocal-tract aspiration [in-breath] clip around -26 dBFS."""
        n_samples = int(round(duration_ms * self.sample_rate / 1000.0))
        white = self._rng.standard_normal(n_samples)

        freqs = np.fft.rfftfreq(n_samples, d=1.0 / self.sample_rate)
        spec = np.fft.rfft(white)
        # 1/f pink rolloff + soft vocal-tract aspiration formants (~750 Hz and ~1850 Hz)
        pink = 1.0 / np.sqrt(np.maximum(freqs, 45.0))
        hp = np.clip((freqs - 90.0) / 140.0, 0.0, 1.0)
        formant1 = np.exp(-0.5 * ((freqs - 750.0) / 380.0) ** 2)
        formant2 = 0.65 * np.exp(-0.5 * ((freqs - 1850.0) / 520.0) ** 2)
        lp = 1.0 / (1.0 + (freqs / 3600.0) ** 4)
        shaped_spec = spec * pink * hp * (0.35 + formant1 + formant2) * lp
        aspiration = np.fft.irfft(shaped_spec, n=n_samples)

        # Gentle inhalation contour with 50 ms cosine attack and 80 ms cosine decay
        t = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
        swell = 0.72 + 0.28 * np.sin(np.pi * t)
        env = _apply_edge_taper(
            swell.astype(np.float32),
            fade_in_ms=50.0,
            fade_out_ms=80.0,
            sr=self.sample_rate,
        )
        shaped = aspiration * env.astype(np.float64)
        normalized = self._normalize_dbfs(shaped, target_dbfs=target_dbfs)
        return _apply_edge_taper(normalized, fade_in_ms=12.0, fade_out_ms=18.0, sr=self.sample_rate)

    def _generate_fallback_hesitation(self, cue_key: str) -> np.ndarray:
        """Synthesize a clean fallback voiced hesitation murmur until backend warming."""
        durations_ms = {
            "um_well": 420.0,
            "hmm_lets_see": 460.0,
            "uh_well": 380.0,
            "so_lets_check": 440.0,
        }
        f0_map = {
            "um_well": 122.0,
            "hmm_lets_see": 118.0,
            "uh_well": 126.0,
            "so_lets_check": 130.0,
        }
        dur_ms = durations_ms.get(cue_key, 420.0)
        f0 = f0_map.get(cue_key, 124.0)
        n_samples = int(round(dur_ms * self.sample_rate / 1000.0))
        t = np.arange(n_samples, dtype=np.float64) / self.sample_rate

        # Subtle falling pitch contour typical of reflective hesitation
        freq_t = f0 * (1.0 - 0.06 * (t / (dur_ms / 1000.0)))
        phase = 2.0 * np.pi * np.cumsum(freq_t) / self.sample_rate
        voiced = (
            0.55 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase)
            + 0.14 * np.sin(3.0 * phase)
            + 0.05 * np.sin(4.0 * phase)
        )
        breath = 0.03 * self._rng.standard_normal(n_samples)
        raw = voiced + breath
        tapered = _apply_edge_taper(raw.astype(np.float32), fade_in_ms=25.0, fade_out_ms=45.0, sr=self.sample_rate)
        return self._normalize_dbfs(tapered, target_dbfs=-22.0)

    def warm_from_backend(self, synthesize_fn: Callable[[str], Any]) -> dict[str, int]:
        """Warm hesitation clips from the active voice backend for 0.0 ms runtime lookup."""
        sample_counts: dict[str, int] = {}
        for cue_key, text in HESITATION_CUE_TEXTS.items():
            raw = synthesize_fn(text)
            if isinstance(raw, tuple) and len(raw) == 2:
                audio, src_sr = raw
                src_sr = int(src_sr)
            else:
                audio, src_sr = raw, self.sample_rate

            arr = np.asarray(audio)
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            arr = arr.reshape(-1)
            if np.issubdtype(arr.dtype, np.integer):
                arr_f32 = (arr.astype(np.float32) / 32768.0).astype(np.float32)
            else:
                arr_f32 = np.clip(arr.astype(np.float32), -1.0, 1.0)

            if src_sr != self.sample_rate and arr_f32.size > 0:
                g = gcd(src_sr, self.sample_rate)
                arr_f32 = resample_poly(arr_f32, self.sample_rate // g, src_sr // g).astype(np.float32)

            arr_f32 = _apply_edge_taper(arr_f32, fade_in_ms=5.0, fade_out_ms=8.0, sr=self.sample_rate)
            self._clips[cue_key] = np.ascontiguousarray(arr_f32, dtype=np.float32)
            for key in [k for k in self._stretched_cache if k[0] == cue_key]:
                del self._stretched_cache[key]
            sample_counts[cue_key] = int(self._clips[cue_key].size)
        return sample_counts

    def has_clip(self, cue_key: str) -> bool:
        """Return whether ``cue_key`` is cached in the bank."""
        return cue_key in self._clips

    def keys(self) -> tuple[str, ...]:
        """Return cached cue keys."""
        return tuple(self._clips.keys())

    def get_clip(self, cue_key: str, stretch_ratio: float = 1.0) -> np.ndarray:
        """Return cached 24 kHz mono float32 clip, optionally time-stretched via librosa."""
        if cue_key not in self._clips:
            raise KeyError(f"Unknown stall cue key: {cue_key!r}")
        base = self._clips[cue_key]
        if stretch_ratio <= 0.0:
            raise ValueError(f"stretch_ratio must be positive, got {stretch_ratio}")
        if abs(stretch_ratio - 1.0) < 1e-3:
            return base

        cache_key = (cue_key, round(float(stretch_ratio), 3))
        if cache_key not in self._stretched_cache:
            stretched = librosa.effects.time_stretch(
                base.astype(np.float32, copy=False),
                rate=float(stretch_ratio),
            )
            stretched_f32 = _apply_edge_taper(
                np.clip(stretched, -1.0, 1.0).astype(np.float32),
                fade_in_ms=3.0,
                fade_out_ms=5.0,
                sr=self.sample_rate,
            )
            self._stretched_cache[cache_key] = np.ascontiguousarray(stretched_f32, dtype=np.float32)
        return self._stretched_cache[cache_key]


def _extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for tok in _NUMBER_RE.findall(text):
        try:
            nums.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    if nums:
        return nums

    # Also extract English number-word spans (e.g. "three hundred sixty") when digits are absent.
    from word2number import w2n

    num_words = {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
        "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million", "billion",
    }
    tokens = re.findall(r"[a-z]+", text.lower())
    span: list[str] = []

    def _flush() -> None:
        if not span:
            return
        if len(span) == 1 and span[0] == "one":
            span.clear()
            return
        try:
            nums.append(float(w2n.word_to_num(" ".join(span))))
        except ValueError:
            pass
        span.clear()

    for tok in tokens:
        if tok in num_words or (tok == "and" and span):
            span.append(tok)
        else:
            _flush()
    _flush()
    return nums


def _polarity_sign(text: str) -> int:
    """Return -1 for negated polarity, +1 for affirmative polarity, 0 if ambiguous."""
    has_neg = bool(_NEGATION_RE.search(text))
    has_aff = bool(_AFFIRMATION_RE.search(text))
    if has_neg and not has_aff:
        return -1
    if has_aff and not has_neg:
        return 1
    if has_neg:
        return -1
    return 0


class PSHPivotController:
    """Controller for 4-tier human stalls, cognitive gaze aversion, and Levelt self-repairs."""

    HESITATION_CUES: tuple[str, ...] = HESITATION_CUES

    def __init__(self, audio_bank: StallAudioBank | None = None) -> None:
        self.audio_bank = audio_bank or StallAudioBank()
        self._last_cue_key: str | None = None
        self._turn_counter: int = 0

    def _next_hesitation_cue(self, turn_idx: int | None) -> str:
        idx = self._turn_counter if turn_idx is None else int(turn_idx)
        self._turn_counter += 1
        cue_key = self.HESITATION_CUES[idx % len(self.HESITATION_CUES)]
        if cue_key == self._last_cue_key:
            cue_key = self.HESITATION_CUES[(idx + 1) % len(self.HESITATION_CUES)]
        self._last_cue_key = cue_key
        return cue_key

    def plan_stall(
        self,
        predicted_wait_ms: float,
        is_thinking: bool = False,
        turn_idx: int | None = None,
    ) -> StallPlan:
        """Select a latency-adaptive PSH-Pivot stall tier and cognitive gaze target."""
        if is_thinking or predicted_wait_ms > 1300.0:
            return StallPlan(
                tier=3,
                kind="breath_plus_preface",
                cue_key="in_breath",
                cue_text="",
                target_onset_ms=20.0,
                gaze_yaw=8.5,
                gaze_pitch=5.0,
                stretch_ratio=1.0,
            )

        if predicted_wait_ms < 180.0:
            return StallPlan(
                tier=0,
                kind="direct",
                cue_key="",
                cue_text="",
                target_onset_ms=0.0,
                gaze_yaw=0.0,
                gaze_pitch=0.0,
                stretch_ratio=1.0,
            )

        if predicted_wait_ms <= 550.0:
            return StallPlan(
                tier=1,
                kind="in_breath",
                cue_key="in_breath",
                cue_text="",
                target_onset_ms=20.0,
                gaze_yaw=2.0,
                gaze_pitch=1.5,
                stretch_ratio=1.0,
            )

        cue_key = self._next_hesitation_cue(turn_idx)
        return StallPlan(
            tier=2,
            kind="um_lengthened",
            cue_key=cue_key,
            cue_text=HESITATION_CUE_TEXTS[cue_key],
            target_onset_ms=40.0,
            gaze_yaw=8.5,
            gaze_pitch=5.0,
            stretch_ratio=0.78,
        )

    def build_kinematic_vec(
        self,
        gaze_yaw: float,
        gaze_pitch: float,
        dialogue_state: int | DialogueState,
        arousal_rms: float = 0.0,
    ) -> np.ndarray:
        """Build float32[12] matching ``AvatarConditioningFrame.kinematic_affect_vec``."""
        state = DialogueState(int(dialogue_state))
        vec = np.zeros(KINEMATIC_VEC_DIM, dtype=np.float32)

        # Indices match arcuate.shm_bus.KINEMATIC_AFFECT_FIELDS:
        # 0:gaze_yaw_deg, 1:gaze_pitch_deg, 2:head_nod_amp, 3:head_nod_hz,
        # 4:emo_neutral, 5:emo_warm_happy, 6:emo_empathetic, 7:emo_curious,
        # 8:emo_surprised, 9:emo_serious, 10:blink_impulse, 11:arousal_rms
        vec[0] = float(gaze_yaw)
        vec[1] = float(gaze_pitch)

        if state == DialogueState.THINKING_RETRIEVING:
            vec[2] = 0.0
            vec[3] = 0.0
            vec[7] = 0.85  # emo_curious
            vec[4] = 0.15  # emo_neutral
        elif state == DialogueState.SPEAKING_FILLER_BACKCHANNEL:
            vec[2] = 0.18
            vec[3] = 0.80
            vec[5] = 0.65  # emo_warm_happy
            vec[7] = 0.35  # emo_curious
        elif state == DialogueState.SPEAKING_GROUNDED_ANSWER:
            vec[2] = 0.25
            vec[3] = 1.10
            vec[5] = 0.80  # emo_warm_happy
            vec[4] = 0.20  # emo_neutral
        elif state == DialogueState.BARGE_IN_INTERRUPTED:
            vec[2] = 0.0
            vec[3] = 0.0
            vec[9] = 0.70  # emo_serious
            vec[8] = 0.30  # emo_surprised
        else:  # IDLE_LISTENING / USER_SPEAKING
            vec[2] = 0.12 if state == DialogueState.USER_SPEAKING else 0.05
            vec[3] = 0.60 if state == DialogueState.USER_SPEAKING else 0.30
            vec[4] = 0.75  # emo_neutral
            vec[5] = 0.25  # emo_warm_happy

        vec[10] = 0.0
        vec[11] = float(arousal_rms)
        return vec

    def check_and_build_self_repair(
        self,
        speculative_lead: str,
        grounded_body: str,
        user_addendum: str | None = None,
        force_override: bool = False,
    ) -> SelfRepairPlan:
        """Detect lead-to-body divergence and construct a Levelt overt self-repair pivot."""
        lead = (speculative_lead or "").strip()
        body = (grounded_body or "").strip()

        if force_override:
            pivot = "Actually, wait, scratch that — "
            return SelfRepairPlan(
                triggered=True,
                repair_type="contradiction",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=100.0,
            )

        if user_addendum is not None and user_addendum.strip():
            pivot = "— oh, got it, factoring that in, "
            return SelfRepairPlan(
                triggered=True,
                repair_type="user_addendum",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=60.0,
            )

        if not lead or not body or _STALL_ONLY_RE.match(lead):
            return SelfRepairPlan(
                triggered=False,
                repair_type="none",
                pivot_text="",
                reparandum_text="",
                full_repair_text=body,
                cutoff_pause_ms=0.0,
            )

        # 1. Polarity divergence -> Contradiction / Override
        lead_pol = _polarity_sign(lead)
        body_pol = _polarity_sign(body)
        if lead_pol != 0 and body_pol != 0 and lead_pol != body_pol:
            pivot = "Actually, wait, scratch that — "
            return SelfRepairPlan(
                triggered=True,
                repair_type="contradiction",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=100.0,
            )

        # 2. Entity / code / weekday / numeric conflicts
        lead_codes = set(_CODE_TOKEN_RE.findall(lead))
        body_codes = set(_CODE_TOKEN_RE.findall(body))
        if lead_codes and body_codes and lead_codes != body_codes:
            pivot = "Actually, wait, scratch that — "
            return SelfRepairPlan(
                triggered=True,
                repair_type="contradiction",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=100.0,
            )

        lead_days = {d.lower() for d in _DAY_OR_MONTH_RE.findall(lead)}
        body_days = {d.lower() for d in _DAY_OR_MONTH_RE.findall(body)}
        if lead_days and body_days and not (lead_days & body_days):
            pivot = "Actually, wait, scratch that — "
            return SelfRepairPlan(
                triggered=True,
                repair_type="contradiction",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=100.0,
            )

        lead_nums = _extract_numbers(lead)
        body_nums = _extract_numbers(body)
        lead_hedged = bool(_HEDGE_RE.search(lead))

        if lead_nums and body_nums:
            lead_set = set(lead_nums)
            body_set = set(body_nums)
            if not (lead_set <= body_set):
                # Check if hedged coarse estimate is being narrowed closely vs contradicted
                close_narrowing = False
                if lead_hedged and len(lead_nums) == 1 and len(body_nums) >= 1:
                    l_val = lead_nums[0]
                    b_val = body_nums[0]
                    if l_val > 0 and abs(b_val - l_val) / l_val <= 0.15:
                        close_narrowing = True

                if close_narrowing:
                    pivot = "— or more specifically, "
                    return SelfRepairPlan(
                        triggered=True,
                        repair_type="specification",
                        pivot_text=pivot,
                        reparandum_text=lead,
                        full_repair_text=f"{pivot}{body}",
                        cutoff_pause_ms=40.0,
                    )

                pivot = "Actually, wait, scratch that — "
                return SelfRepairPlan(
                    triggered=True,
                    repair_type="contradiction",
                    pivot_text=pivot,
                    reparandum_text=lead,
                    full_repair_text=f"{pivot}{body}",
                    cutoff_pause_ms=100.0,
                )

        # 3. Broad / hedged speculative lead narrowed by concrete grounded body -> Specification
        body_has_concrete_detail = bool(body_nums or body_codes or ":" in body)
        if (lead_hedged or (lead_days and lead_days <= body_days)) and body_has_concrete_detail:
            pivot = "— or more specifically, "
            return SelfRepairPlan(
                triggered=True,
                repair_type="specification",
                pivot_text=pivot,
                reparandum_text=lead,
                full_repair_text=f"{pivot}{body}",
                cutoff_pause_ms=40.0,
            )

        return SelfRepairPlan(
            triggered=False,
            repair_type="none",
            pivot_text="",
            reparandum_text="",
            full_repair_text=body,
            cutoff_pause_ms=0.0,
        )

    def apply_glottal_cutoff_pcm(self, pcm_24k: np.ndarray, pause_ms: float = 100.0) -> np.ndarray:
        """Apply an 8 ms raised-cosine glottal cutoff taper and micro-pause to 24 kHz PCM."""
        return apply_glottal_cutoff_pcm(pcm_24k, pause_ms=pause_ms)
