"""Shared oralization, PSH stall/self-repair planning, and avatar gaze utilities."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from arcuate.shm_bus import DialogueState, ShmAvatarBus

FRAME_SAMPLES = 1920  # 80 ms @ 24 kHz
KINEMATIC_VEC_DIM = 12

_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

_CURRENCY_RE = re.compile(r"\$(\d[\d,]*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_HYPHEN_CODE_RE = re.compile(r"\b([A-Za-z]+)-(\d+)\b")
_DECIMAL_RE = re.compile(r"\b(\d[\d,]*)\.(\d+)\b")
_INT_RE = re.compile(r"\b(\d[\d,]*)\b")


def _int_to_words(n: int) -> str:
    """Convert a non-negative integer (< 1,000,000,000) into spoken English words."""
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        base = f"{_ONES[hundreds]} hundred"
        return base if rem == 0 else f"{base} {_int_to_words(rem)}"
    for scale, label in ((1_000_000, "million"), (1_000, "thousand")):
        if n >= scale:
            major, rem = divmod(n, scale)
            base = f"{_int_to_words(major)} {label}"
            return base if rem == 0 else f"{base} {_int_to_words(rem)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def _digits_to_words(digits: str) -> str:
    """Spell a digit string one digit at a time."""
    return " ".join(_ONES[int(ch)] for ch in digits if ch.isdigit())


def oralize_text(text: str) -> str:
    """Convert written numerals, currencies, times, titles, and codes into spoken English."""
    s = " ".join((text or "").strip().split())
    if not s:
        return ""

    for abbr, full in (
        (r"\bDr\.", "Doctor"),
        (r"\bProf\.", "Professor"),
        (r"\bCapt\.", "Captain"),
        (r"\bMx\.", "Mix"),
        (r"\bEng\.", "Engineer"),
    ):
        s = re.sub(abbr, full, s)

    s = _CURRENCY_RE.sub(lambda m: f"{m.group(1)} dollars", s)
    s = _PERCENT_RE.sub(lambda m: f"{m.group(1)} percent", s)

    def _replace_time(match: re.Match[str]) -> str:
        hr = int(match.group(1))
        mn = int(match.group(2))
        hr_w = _int_to_words(hr)
        if mn == 0:
            return f"{hr_w} o'clock"
        if mn < 10:
            return f"{hr_w} oh {_ONES[mn]}"
        return f"{hr_w} {_int_to_words(mn)}"

    s = _TIME_RE.sub(_replace_time, s)

    def _replace_code(match: re.Match[str]) -> str:
        prefix, num_str = match.group(1), match.group(2)
        spoken_prefix = " ".join(prefix) if prefix.isupper() and len(prefix) <= 4 else prefix
        spoken_num = _digits_to_words(num_str) if len(num_str) >= 3 else _int_to_words(int(num_str))
        return f"{spoken_prefix} {spoken_num}"

    s = _HYPHEN_CODE_RE.sub(_replace_code, s)

    def _replace_decimal(match: re.Match[str]) -> str:
        whole = int(match.group(1).replace(",", ""))
        frac = _digits_to_words(match.group(2))
        return f"{_int_to_words(whole)} point {frac}"

    s = _DECIMAL_RE.sub(_replace_decimal, s)

    def _replace_int(match: re.Match[str]) -> str:
        raw = match.group(1)
        clean = raw.replace(",", "")
        if "," not in raw and len(clean) == 4:
            return _digits_to_words(clean)
        return _int_to_words(int(clean))

    s = _INT_RE.sub(_replace_int, s)
    return " ".join(s.split())


def build_kinematic_vec(
    gaze_aversion: bool = False,
    tone: str = "neutral",
    arousal_rms: float = 0.0,
) -> np.ndarray:
    """Build a 12-D `kinematic_affect_vec` matching `KINEMATIC_AFFECT_FIELDS`."""
    vec = np.zeros(KINEMATIC_VEC_DIM, dtype=np.float32)
    if gaze_aversion:
        vec[0] = 8.0  # gaze_yaw_deg
        vec[1] = 5.0  # gaze_pitch_deg
        vec[7] = 1.0  # emo_curious
    else:
        t = (tone or "neutral").strip().lower()
        if any(k in t for k in ("warm", "happy", "excited")):
            vec[5] = 1.0  # emo_warm_happy
        elif any(k in t for k in ("empath", "calm", "apologetic")):
            vec[6] = 1.0  # emo_empathetic
        elif any(k in t for k in ("curious", "thoughtful")):
            vec[7] = 1.0  # emo_curious
        elif any(k in t for k in ("surpris", "alert")):
            vec[8] = 1.0  # emo_surprised
        elif any(k in t for k in ("serious", "urgent")):
            vec[9] = 1.0  # emo_serious
        else:
            vec[4] = 1.0  # emo_neutral
    vec[11] = float(np.clip(arousal_rms, 0.0, 1.0))
    return vec


def synthesize_in_breath_frames(
    n_frames: int = 1,
    frame_samples: int = FRAME_SAMPLES,
    psh_controller: Any = None,
) -> list[np.ndarray]:
    """Generate soft deterministic `[in-breath]` 24 kHz float32 frames (80 ms each)."""
    if n_frames <= 0:
        return []
    if psh_controller is not None and hasattr(psh_controller, "audio_bank"):
        bank = psh_controller.audio_bank
        if hasattr(bank, "has_clip") and bank.has_clip("in_breath"):
            clip = np.asarray(bank.get_clip("in_breath"), dtype=np.float32).reshape(-1)
            need = n_frames * frame_samples
            if clip.size >= need:
                seg = clip[:need]
            else:
                seg = np.pad(clip, (0, need - clip.size))
            return [
                np.ascontiguousarray(seg[i : i + frame_samples], dtype=np.float32)
                for i in range(0, need, frame_samples)
            ]
    total = n_frames * frame_samples
    rng = np.random.default_rng(1337)
    noise = rng.normal(0.0, 0.008, size=total).astype(np.float32)
    # Smooth breath envelope: gentle rise and fall.
    env = np.sin(np.linspace(0.0, np.pi, total, dtype=np.float32))
    # Simple one-pole lowpass shaping for natural soft breath spectrum.
    shaped = np.empty_like(noise)
    acc = np.float32(0.0)
    for i in range(total):
        acc = np.float32(0.75) * acc + np.float32(0.25) * noise[i]
        shaped[i] = acc * env[i]
    return [np.ascontiguousarray(shaped[i : i + frame_samples], dtype=np.float32) for i in range(0, total, frame_samples)]


@dataclass(frozen=True)
class PSHPlan:
    """Resolved psycholinguistic hesitation / speculative lead / self-repair plan."""

    stall_kind: str = "direct"
    in_breath_frames: int = 0
    stall_text: str = ""
    self_repair_triggered: bool = False
    use_gaze_aversion: bool = False


def plan_psh_turn(
    psh_controller: Any,
    predicted_wait_ms: float = 0.0,
    is_thinking: bool = False,
    speculative_lead: str | None = None,
    user_addendum: str | None = None,
    force_self_repair: bool = False,
    brain_oral_text: str = "",
) -> PSHPlan:
    """Plan `[in-breath]`, stall device, or Levelt self-repair pivot using `psh_controller`."""
    if psh_controller is None:
        return PSHPlan()

    # Integrate directly with `arcuate.psh_pivot.PSHPivotController` when supplied.
    if hasattr(psh_controller, "plan_stall") and hasattr(psh_controller, "check_and_build_self_repair"):
        repair = psh_controller.check_and_build_self_repair(
            speculative_lead or "",
            brain_oral_text,
            user_addendum=user_addendum,
            force_override=force_self_repair,
        )
        lead_clean = (speculative_lead or "").strip()
        if repair.triggered:
            stall_text = f"{lead_clean} {repair.pivot_text}".strip() if lead_clean else repair.pivot_text.strip()
            return PSHPlan(
                stall_kind=f"self_repair_{repair.repair_type}",
                in_breath_frames=1,
                stall_text=stall_text,
                self_repair_triggered=True,
                use_gaze_aversion=True,
            )
        if lead_clean:
            return PSHPlan(
                stall_kind="speculative_lead",
                in_breath_frames=1,
                stall_text=lead_clean,
                self_repair_triggered=False,
                use_gaze_aversion=predicted_wait_ms >= 180.0,
            )
        stall = psh_controller.plan_stall(predicted_wait_ms=predicted_wait_ms, is_thinking=is_thinking)
        if stall.tier == 0:
            return PSHPlan()
        if stall.tier == 3:
            preface = (
                "Hmm, let me think through those details carefully."
                if is_thinking
                else "Hmm, let me check that exact detail for you."
            )
            return PSHPlan(
                stall_kind=stall.kind,
                in_breath_frames=2,
                stall_text=preface,
                self_repair_triggered=False,
                use_gaze_aversion=True,
            )
        return PSHPlan(
            stall_kind=stall.kind,
            in_breath_frames=2 if stall.tier == 1 else 1,
            stall_text=stall.cue_text,
            self_repair_triggered=False,
            use_gaze_aversion=(stall.gaze_yaw != 0.0 or stall.gaze_pitch != 0.0),
        )

    # Allow a custom controller to provide a full plan directly.
    if hasattr(psh_controller, "plan_turn") and callable(psh_controller.plan_turn):
        raw = psh_controller.plan_turn(
            predicted_wait_ms=predicted_wait_ms,
            is_thinking=is_thinking,
            speculative_lead=speculative_lead,
            user_addendum=user_addendum,
            force_self_repair=force_self_repair,
            brain_oral_text=brain_oral_text,
        )
        if isinstance(raw, PSHPlan):
            return raw
        if isinstance(raw, dict):
            return PSHPlan(
                stall_kind=str(raw.get("stall_kind", "direct")),
                in_breath_frames=int(raw.get("in_breath_frames", 0)),
                stall_text=str(raw.get("stall_text", "")).strip(),
                self_repair_triggered=bool(raw.get("self_repair_triggered", False)),
                use_gaze_aversion=bool(raw.get("use_gaze_aversion", False)),
            )

    should_repair = bool(force_self_repair or (user_addendum and user_addendum.strip()))
    if hasattr(psh_controller, "should_self_repair") and callable(psh_controller.should_self_repair):
        should_repair = bool(
            psh_controller.should_self_repair(
                speculative_lead=speculative_lead,
                brain_oral_text=brain_oral_text,
                user_addendum=user_addendum,
                force_self_repair=force_self_repair,
            )
        )

    lead_clean = (speculative_lead or "").strip()
    if lead_clean and should_repair:
        if hasattr(psh_controller, "build_repair_pivot") and callable(psh_controller.build_repair_pivot):
            pivot = str(psh_controller.build_repair_pivot(lead_clean, brain_oral_text)).strip()
        else:
            pivot = "Actually, wait—let me correct that—"
        stall_text = f"{lead_clean} {pivot}".strip()
        return PSHPlan(
            stall_kind="self_repair_pivot",
            in_breath_frames=1,
            stall_text=stall_text,
            self_repair_triggered=True,
            use_gaze_aversion=True,
        )

    if lead_clean:
        return PSHPlan(
            stall_kind="speculative_lead",
            in_breath_frames=1,
            stall_text=lead_clean,
            self_repair_triggered=False,
            use_gaze_aversion=predicted_wait_ms >= 180.0,
        )

    if should_repair:
        return PSHPlan(
            stall_kind="self_repair_pivot",
            in_breath_frames=1,
            stall_text="Actually, wait—let me update that—",
            self_repair_triggered=True,
            use_gaze_aversion=True,
        )

    if predicted_wait_ms < 180.0:
        return PSHPlan()

    if hasattr(psh_controller, "select_stall") and callable(psh_controller.select_stall):
        sel = psh_controller.select_stall(predicted_wait_ms=predicted_wait_ms, is_thinking=is_thinking)
        if isinstance(sel, tuple) and len(sel) >= 2:
            return PSHPlan(
                stall_kind=str(sel[0]),
                in_breath_frames=int(sel[2]) if len(sel) > 2 else 1,
                stall_text=str(sel[1]).strip(),
                self_repair_triggered=False,
                use_gaze_aversion=True,
            )

    if predicted_wait_ms >= 1400.0:
        preface = (
            "Hmm, let me think through those details carefully."
            if is_thinking
            else "Hmm, let me check that exact detail for you."
        )
        return PSHPlan(
            stall_kind="micro_preface",
            in_breath_frames=1,
            stall_text=preface,
            use_gaze_aversion=True,
        )
    if predicted_wait_ms >= 550.0:
        return PSHPlan(
            stall_kind="um_well",
            in_breath_frames=1,
            stall_text="Ummm, well...",
            use_gaze_aversion=True,
        )
    return PSHPlan(
        stall_kind="in_breath_uh",
        in_breath_frames=1,
        stall_text="Uh...",
        use_gaze_aversion=True,
    )


def push_pcm_frames_to_bus(
    pcm: np.ndarray,
    shm_bus: ShmAvatarBus | None,
    dialogue_state: DialogueState,
    kinematic_vec: np.ndarray | None = None,
    mimi_codes: np.ndarray | None = None,
) -> list[float]:
    """Slice 24 kHz mono PCM into 80 ms frames and push to `shm_bus` with latencies in ms."""
    import time

    latencies: list[float] = []
    if pcm.size == 0:
        return latencies
    arr = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
    for start in range(0, arr.size, FRAME_SAMPLES):
        t0 = time.perf_counter()
        chunk = arr[start : start + FRAME_SAMPLES]
        if chunk.size < FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: chunk.size] = chunk
            chunk = padded
        if shm_bus is not None:
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            k_vec = kinematic_vec
            if k_vec is not None:
                k_vec = k_vec.copy()
                k_vec[11] = float(np.clip(rms * 4.0, 0.0, 1.0))
            shm_bus.push_frame(
                chunk,
                dialogue_state,
                kinematic_vec=k_vec,
                mimi_codes=mimi_codes,
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return latencies
