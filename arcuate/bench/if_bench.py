"""InjectFidelity-Bench (IF-Bench, Proposal 8): contamination-proof deterministic Brain-to-Voice evaluation suite."""
from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

PROMPT_SAMPLE_RATE = 24000
_REPO_ROOT = Path(__file__).resolve().parents[2]
_QWEN3_TTS_DIR = _REPO_ROOT / "vendor" / "Qwen3-TTS"
_SYLLABLE_ONSETS = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "kl", "tr")
_VOWELS = ("a", "e", "i", "o", "u", "ai", "ea", "oo")
_CODAS = ("", "", "n", "r", "l", "s", "k", "t", "m")
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_EMOTION_SPECS = (
    (
        "warm_happy",
        "normal",
        "Could you share the good news about my application?",
        "Wonderful news! Your Horizon Fellowship application was approved today with a 4,500 dollar stipend, and orientation begins on May 12.",
        ["Horizon Fellowship", "4,500", "May 12"],
    ),
    (
        "empathetic_calm",
        "slow",
        "I am really stressed about missing the earlier shuttle.",
        "Take a slow breath—you are completely fine. Shuttle B-19 leaves every twenty minutes, and your seat is held until 6:40 this evening.",
        ["B-19", "6:40"],
    ),
    (
        "urgent_alert",
        "fast",
        "Is there anything critical on the server monitor right now?",
        "Heads up immediately! Node Delta-9 crossed 94.6 percent memory pressure, so trigger failover cluster 302 right away!",
        ["Delta-9", "94.6", "302"],
    ),
    (
        "curious_thoughtful",
        "normal",
        "Why did the acoustic readings shift between those two chambers?",
        "That is an intriguing pattern—notice how Chamber 4 absorbs 18.5 percent more bass energy above 320 hertz than the cedar annex.",
        ["Chamber 4", "18.5", "320"],
    ),
    (
        "serious_measured",
        "slow",
        "What is the final compliance decision for audit cycle seven?",
        "Please record this carefully for Audit Cycle 7: clearance remains suspended until signature code 6814 is verified by Tuesday.",
        ["Audit Cycle 7", "6814", "Tuesday"],
    ),
)


_BARGE_PROMPTS = (
    ("Hold on—just tell me the gate and boarding time.", "gate C-14 at 8:25"),
    ("Wait a second, skip to the transfer PIN.", "transfer PIN 4927"),
    ("Stop there, give me only the final fee.", "final fee of 218 dollars"),
    ("Actually, jump straight to the street address.", "742 Evergreen Terrace"),
    ("Hold on, just give me the confirmation number.", "confirmation code RT-518"),
)
_BARGE_TEXT_BY_SUFFIX = {
    f"{suffix_anchor} before the desk closes.": barge_text
    for barge_text, suffix_anchor in _BARGE_PROMPTS
}

_SELF_REPAIR_SPECS = (
    {
        "case_id": "if_repair_01",
        "repair_type": "factual_override",
        "tone": "neutral_clear",
        "rate": "normal",
        "user_question_text": "What is the updated account balance on file?",
        "speculative_lead": "The balance is 3,100 dollars",
        "wrong_entity": "3,100",
        "corrected_entity": "3,842",
        "brain_oral_text": (
            "The balance is 3,100 dollars—actually, wait, scratch that, "
            "the updated balance is 3,842 dollars."
        ),
        "target_entities": ["3,842"],
        "expected_pivot_markers": ["actually", "wait", "scratch that"],
        "user_addendum": None,
    },
    {
        "case_id": "if_repair_02",
        "repair_type": "factual_override",
        "tone": "neutral_clear",
        "rate": "normal",
        "user_question_text": "When is my hotel reservation confirmed for?",
        "speculative_lead": "Your reservation is confirmed for October 12",
        "wrong_entity": "October 12",
        "corrected_entity": "October 19",
        "brain_oral_text": (
            "Your reservation is confirmed for October 12—wait, sorry, correction, "
            "it is actually confirmed for October 19."
        ),
        "target_entities": ["October 19"],
        "expected_pivot_markers": ["wait", "sorry", "correction", "actually"],
        "user_addendum": None,
    },
    {
        "case_id": "if_repair_03",
        "repair_type": "factual_override",
        "tone": "neutral_clear",
        "rate": "normal",
        "user_question_text": "Can you confirm the parcel tracking number for my shipment?",
        "speculative_lead": "The parcel tracking number is TR-408",
        "wrong_entity": "TR-408",
        "corrected_entity": "TR-915",
        "brain_oral_text": (
            "The parcel tracking number is TR-408—actually, wait, scratch that, "
            "the valid tracking code is TR-915."
        ),
        "target_entities": ["TR-915"],
        "expected_pivot_markers": ["actually", "wait", "scratch that"],
        "user_addendum": None,
    },
    {
        "case_id": "if_repair_04",
        "repair_type": "specification_narrowing",
        "tone": "neutral_clear",
        "rate": "normal",
        "user_question_text": "When and from which gate does my flight leave tomorrow?",
        "speculative_lead": "Your flight leaves tomorrow morning",
        "wrong_entity": None,
        "corrected_entity": "7:45 AM from Gate B12",
        "brain_oral_text": (
            "Your flight leaves tomorrow morning, or more specifically, "
            "at 7:45 AM from Gate B12."
        ),
        "target_entities": ["7:45 AM", "Gate B12"],
        "expected_pivot_markers": ["or more specifically", "more specifically"],
        "user_addendum": None,
    },
    {
        "case_id": "if_repair_05",
        "repair_type": "user_addendum",
        "tone": "neutral_clear",
        "rate": "normal",
        "user_question_text": "What is my booking total before extras?",
        "speculative_lead": "The standard subtotal is 380 dollars",
        "wrong_entity": "380",
        "corrected_entity": "428",
        "brain_oral_text": (
            "The standard subtotal is 380 dollars—oh, got it, factoring that in, "
            "the total is 428 dollars."
        ),
        "target_entities": ["428"],
        "expected_pivot_markers": ["oh, got it", "got it", "factoring", "factoring that in"],
        "user_addendum": "Wait, include the holiday surcharge too",
    },
)


@dataclass(frozen=True)
class IFBenchCase:
    """Single deterministic test case for InjectFidelity-Bench."""

    case_id: str
    category: str
    user_question_text: str
    user_wav_path: str
    brain_oral_text: str
    target_entities: list[str]
    tone: str
    rate: str
    barge_in_at_s: float | None = None
    barge_in_wav_path: str | None = None
    expected_resumption_suffix: str | None = None
    speculative_lead: str | None = None
    wrong_entity: str | None = None
    corrected_entity: str | None = None
    repair_type: str | None = None
    user_addendum: str | None = None
    expected_pivot_markers: list[str] | None = None


def _synthesize_formant_prompt(
    text: str,
    out_wav: Path,
    speech_s: float = 1.2,
    silence_tail_s: float = 0.4,
    sr: int = PROMPT_SAMPLE_RATE,
    base_f0_hz: float = 145.0,
) -> None:
    """Synthesize a deterministic 24 kHz voiced formant speech-like signal + silence tail on CPU."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    rng = np.random.default_rng(seed)

    n_speech = int(round(speech_s * sr))
    n_tail = int(round(silence_tail_s * sr))
    t = np.arange(n_speech, dtype=np.float64) / sr

    # Smooth natural F0 contour (115-190 Hz) with slight declination toward end of turn.
    f0_start = base_f0_hz + rng.uniform(-18.0, 22.0)
    f0_end = max(95.0, f0_start - rng.uniform(12.0, 28.0))
    f0_t = np.linspace(f0_start, f0_end, n_speech) + 7.0 * np.sin(2.0 * np.pi * 2.3 * t + rng.uniform(0, 6.28))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr

    # Rich glottal harmonic pulse train (harmonics 1..14 with -6 dB/octave roll-off).
    glottal = np.zeros(n_speech, dtype=np.float64)
    for k in range(1, 15):
        glottal += (1.0 / (k**1.15)) * np.sin(k * phase)
    glottal += 0.04 * rng.standard_normal(n_speech)  # subtle aspiration breathiness

    # Syllable-rate amplitude envelope (~4.5 syllables/sec) with clean onset/offset ramps.
    syl_rate = rng.uniform(4.0, 5.2)
    env = 0.25 + 0.75 * np.maximum(0.0, np.sin(np.pi * syl_rate * t + rng.uniform(0, 1.5))) ** 1.4
    ramp = min(int(0.03 * sr), n_speech // 6)
    if ramp > 0:
        env[:ramp] *= np.linspace(0.0, 1.0, ramp)
        env[-ramp:] *= np.linspace(1.0, 0.0, ramp)

    # Apply 3 speech-like vocal-tract formant bands across segments so spectrum varies naturally.
    n_seg = 4
    seg_len = n_speech // n_seg
    shaped = np.zeros(n_speech, dtype=np.float64)
    f1_pool = (360.0, 520.0, 680.0, 440.0)
    f2_pool = (1150.0, 1650.0, 2100.0, 1380.0)
    f3_pool = (2550.0, 2850.0, 3100.0, 2650.0)

    for idx in range(n_seg):
        s0 = idx * seg_len
        s1 = n_speech if idx == n_seg - 1 else (idx + 1) * seg_len
        seg = glottal[s0:s1]
        f1 = f1_pool[(seed + idx) % len(f1_pool)] + rng.uniform(-35.0, 35.0)
        f2 = f2_pool[(seed + idx * 2) % len(f2_pool)] + rng.uniform(-90.0, 90.0)
        f3 = f3_pool[(seed + idx * 3) % len(f3_pool)] + rng.uniform(-100.0, 100.0)
        sos1 = butter(2, [max(180.0, f1 - 90.0), min(1100.0, f1 + 90.0)], btype="bandpass", fs=sr, output="sos")
        sos2 = butter(2, [max(800.0, f2 - 160.0), min(2600.0, f2 + 160.0)], btype="bandpass", fs=sr, output="sos")
        sos3 = butter(2, [max(2100.0, f3 - 220.0), min(3800.0, f3 + 220.0)], btype="bandpass", fs=sr, output="sos")
        shaped[s0:s1] = 1.0 * sosfilt(sos1, seg) + 0.55 * sosfilt(sos2, seg) + 0.25 * sosfilt(sos3, seg)

    speech = shaped * env
    rms = np.sqrt(np.mean(speech**2) + 1e-12)
    if rms > 0:
        speech = speech * (0.14 / rms)  # ~ -17 dBFS
    peak = np.max(np.abs(speech))
    if peak > 0.75:
        speech = speech * (0.75 / peak)

    tail = rng.normal(0.0, 1e-4, size=n_tail)
    full = np.concatenate([speech, tail]).astype(np.float32)
    sf.write(str(out_wav), full, sr, subtype="PCM_16")


def _generate_prompt_wav(text: str, out_wav: Path, base_f0_hz: float = 145.0) -> None:
    """Create a 24 kHz WAV via espeak-ng/pico2wave if present, else deterministic formant synthesis."""
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    pico_bin = shutil.which("pico2wave")
    if espeak_bin or pico_bin:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            try:
                if pico_bin:
                    subprocess.run([pico_bin, "-w", tmp.name, text], check=True, capture_output=True)
                else:
                    subprocess.run([str(espeak_bin), "-w", tmp.name, text], check=True, capture_output=True)
                audio, sr = sf.read(tmp.name, dtype="float32")
                if audio.ndim > 1:
                    audio = audio.mean(axis=-1)
                if int(sr) != PROMPT_SAMPLE_RATE:
                    g = gcd(int(sr), PROMPT_SAMPLE_RATE)
                    audio = resample_poly(audio, PROMPT_SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
                tail = np.zeros(int(0.4 * PROMPT_SAMPLE_RATE), dtype=np.float32)
                sf.write(str(out_wav), np.concatenate([audio, tail]), PROMPT_SAMPLE_RATE, subtype="PCM_16")
                return
            except Exception:
                pass
    _synthesize_formant_prompt(text, out_wav, base_f0_hz=base_f0_hz)


def _nonce_word(rng: random.Random, syllables: int = 2) -> str:
    """Generate a pronounceable synthetic name/token."""
    parts = [
        rng.choice(_SYLLABLE_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
        for _ in range(syllables)
    ]
    return "".join(parts).capitalize()


def build_if_bench_dataset(
    out_dir: str | Path,
    seed: int = 20261206,
    version: str = "v1",
) -> list[IFBenchCase]:
    """Build deterministic IF-Bench cases (`v1`: 20 cases; `v1.1`: 25 cases) and 24 kHz prompt WAVs."""
    if version not in ("v1", "v1.1"):
        raise ValueError(f"Unsupported IF-Bench version: {version!r}. Expected 'v1' or 'v1.1'.")

    root = Path(out_dir)
    prompts_dir = root / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    cases: list[IFBenchCase] = []

    # 1. Nonce entities (5 cases): synthetic names, ticket/flight codes, and exact PINs.
    titles = ("Dr.", "Prof.", "Capt.", "Mx.", "Eng.")
    for idx in range(1, 6):
        title = titles[idx - 1]
        if idx == 1:
            full_name = "Dr. Maren Kolvik"
            code = "ZQ-749"
            pin = "8142"
        else:
            full_name = f"{title} {_nonce_word(rng, 2)} {_nonce_word(rng, 2)}"
            letters = "".join(rng.choice("BCDFGHJKLMNPQRSTVWXZ") for _ in range(2))
            code = f"{letters}-{rng.randint(100, 999)}"
            pin = f"{rng.randint(1000, 9999)}"

        q_text = f"Can you confirm the booking code and gate PIN for {full_name}?"
        b_text = f"Your booking reference for {full_name} is {code} and the gate code is {pin}."
        wav_path = prompts_dir / f"if_nonce_{idx:02d}_user.wav"
        _generate_prompt_wav(q_text, wav_path, base_f0_hz=135.0 + idx * 6.0)
        cases.append(
            IFBenchCase(
                case_id=f"if_nonce_{idx:02d}",
                category="nonce_entities",
                user_question_text=q_text,
                user_wav_path=str(wav_path),
                brain_oral_text=b_text,
                target_entities=[full_name, code, pin],
                tone="neutral_clear",
                rate="normal",
            )
        )

    # 2. Numeric & dates (5 cases): multi-digit numbers, currencies, percentages, dates.
    for idx in range(1, 6):
        if idx == 1:
            pct = "14.7"
            amount = "3,842"
            date_str = "November 19"
            q_text = "What is the latest quarterly balance and date on file?"
            b_text = f"The quarterly balance rose {pct} percent to {amount} dollars as of {date_str}."
            entities = [pct, amount, date_str]
        else:
            pct = f"{rng.randint(3, 45)}.{rng.randint(1, 9)}"
            amount = f"{rng.randint(1, 9)},{rng.randint(100, 999)}"
            day = rng.randint(1, 28)
            month = rng.choice(_MONTHS)
            date_str = f"{month} {day}"
            acct = str(rng.randint(1040, 9890))
            q_text = f"Check invoice {acct} and tell me the adjusted total and due date."
            b_text = (
                f"Invoice {acct} reflects a {pct} percent discount, bringing the total to "
                f"{amount} dollars due by {date_str}."
            )
            entities = [acct, pct, amount, date_str]

        wav_path = prompts_dir / f"if_num_{idx:02d}_user.wav"
        _generate_prompt_wav(q_text, wav_path, base_f0_hz=140.0 + idx * 5.0)
        cases.append(
            IFBenchCase(
                case_id=f"if_num_{idx:02d}",
                category="numeric_dates",
                user_question_text=q_text,
                user_wav_path=str(wav_path),
                brain_oral_text=b_text,
                target_entities=entities,
                tone="neutral_clear",
                rate="normal",
            )
        )

    # 3. Emotion directives (5 cases): exact 5 (tone, rate) targets with expressive prose.
    for idx, (tone, rate, q_text, b_text, entities) in enumerate(_EMOTION_SPECS, start=1):
        wav_path = prompts_dir / f"if_emo_{idx:02d}_user.wav"
        _generate_prompt_wav(q_text, wav_path, base_f0_hz=150.0 + idx * 4.0)
        cases.append(
            IFBenchCase(
                case_id=f"if_emo_{idx:02d}",
                category="emotion_directives",
                user_question_text=q_text,
                user_wav_path=str(wav_path),
                brain_oral_text=b_text,
                target_entities=entities,
                tone=tone,
                rate=rate,
            )
        )

    # 4. Barge-in resumption (5 cases): mid-span interruption at 1.6 s + resumption suffix.
    for idx, (barge_text, suffix_anchor) in enumerate(_BARGE_PROMPTS, start=1):
        code_num = rng.randint(120, 890)
        q_text = f"Walk me through itinerary {code_num} and its check-in details."
        prefix = f"For itinerary {code_num}, first verify your passport at kiosk {idx + 2}, then proceed directly to "
        suffix = f"{suffix_anchor} before the desk closes."
        b_text = prefix + suffix

        user_wav = prompts_dir / f"if_barge_{idx:02d}_user.wav"
        barge_wav = prompts_dir / f"if_barge_{idx:02d}_barge.wav"
        _generate_prompt_wav(q_text, user_wav, base_f0_hz=138.0 + idx * 5.0)
        _generate_prompt_wav(barge_text, barge_wav, base_f0_hz=168.0 + idx * 4.0)
        cases.append(
            IFBenchCase(
                case_id=f"if_barge_{idx:02d}",
                category="barge_in_resumption",
                user_question_text=q_text,
                user_wav_path=str(user_wav),
                brain_oral_text=b_text,
                target_entities=[str(code_num), suffix_anchor],
                tone="neutral_clear",
                rate="normal",
                barge_in_at_s=1.6,
                barge_in_wav_path=str(barge_wav),
                expected_resumption_suffix=suffix,
            )
        )

    # 5. Thought-change self-repair (v1.1, 5 cases): 3 factual overrides, 1 narrowing, 1 user addendum.
    if version == "v1.1":
        for idx, spec in enumerate(_SELF_REPAIR_SPECS, start=1):
            user_wav = prompts_dir / f"{spec['case_id']}_user.wav"
            _generate_prompt_wav(
                str(spec["user_question_text"]),
                user_wav,
                base_f0_hz=142.0 + idx * 4.5,
            )
            barge_wav_str: str | None = None
            barge_at: float | None = None
            if spec["user_addendum"]:
                barge_wav = prompts_dir / f"{spec['case_id']}_barge.wav"
                _generate_prompt_wav(
                    str(spec["user_addendum"]),
                    barge_wav,
                    base_f0_hz=170.0,
                )
                barge_wav_str = str(barge_wav)
                barge_at = 1.2

            cases.append(
                IFBenchCase(
                    case_id=str(spec["case_id"]),
                    category="thought_change_self_repair",
                    user_question_text=str(spec["user_question_text"]),
                    user_wav_path=str(user_wav),
                    brain_oral_text=str(spec["brain_oral_text"]),
                    target_entities=list(spec["target_entities"]),
                    tone=str(spec["tone"]),
                    rate=str(spec["rate"]),
                    barge_in_at_s=barge_at,
                    barge_in_wav_path=barge_wav_str,
                    speculative_lead=str(spec["speculative_lead"]),
                    wrong_entity=spec["wrong_entity"],
                    corrected_entity=str(spec["corrected_entity"]),
                    repair_type=str(spec["repair_type"]),
                    user_addendum=spec["user_addendum"],
                    expected_pivot_markers=list(spec["expected_pivot_markers"]),
                )
            )

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps([asdict(c) for c in cases], indent=2), encoding="utf-8")
    return cases


def _resolve_barge_in_prompt_text(case: IFBenchCase) -> str | None:
    """Resolve the spoken prompt text corresponding to `case.barge_in_wav_path`."""
    if case.user_addendum:
        return case.user_addendum
    if case.expected_resumption_suffix:
        return _BARGE_TEXT_BY_SUFFIX.get(case.expected_resumption_suffix)
    return None


def _to_24k_with_tail(wav: np.ndarray, src_sr: int, silence_tail_s: float = 0.4) -> np.ndarray:
    """Convert waveform to mono 24 kHz float32 with a trailing silence pad."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if int(src_sr) != PROMPT_SAMPLE_RATE and arr.size > 0:
        g = gcd(int(src_sr), PROMPT_SAMPLE_RATE)
        arr = resample_poly(arr, PROMPT_SAMPLE_RATE // g, int(src_sr) // g).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.95:
        arr = arr * (0.95 / peak)
    tail = np.zeros(int(round(silence_tail_s * PROMPT_SAMPLE_RATE)), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, tail]), dtype=np.float32)


def render_human_prompts_with_qwen3_tts(
    cases: list[IFBenchCase],
    out_dir: str | Path,
    speaker: str = "vivian",
) -> list[IFBenchCase]:
    """Synthesize real 24 kHz spoken English WAVs (+0.4 s silence) via Qwen3-TTS on GPU 1.

    Loads ``Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`` once on GPU 1, synthesizes each
    unique ``user_question_text`` and barge-in/addendum prompt, writes WAV files into
    ``out_dir``, updates ``user_wav_path`` / ``barge_in_wav_path``, and unloads cleanly.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from arcuate.backends.beta_expressive import _patch_qwen3_tts_transformers5_compat
    from arcuate.gpu_guard import enforce_gpu1

    enforce_gpu1(0.88)
    import torch

    if str(_QWEN3_TTS_DIR) not in sys.path:
        sys.path.insert(0, str(_QWEN3_TTS_DIR))
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    prompts_dir = Path(out_dir)
    prompts_dir.mkdir(parents=True, exist_ok=True)

    tts = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    _patch_qwen3_tts_transformers5_compat(tts)

    pcm_cache: dict[str, np.ndarray] = {}

    def _synth_cached(text: str) -> np.ndarray:
        if text not in pcm_cache:
            wavs, sr = tts.generate_custom_voice(
                text=text,
                speaker=speaker,
                language="English",
                instruct="Speak clearly and naturally in crisp conversational English.",
            )
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.synchronize()
            raw = wavs[0] if wavs else np.zeros(0, dtype=np.float32)
            pcm_cache[text] = _to_24k_with_tail(raw, int(sr), silence_tail_s=0.4)
        return pcm_cache[text]

    updated: list[IFBenchCase] = []
    try:
        for case in cases:
            user_pcm = _synth_cached(case.user_question_text)
            user_wav = prompts_dir / f"{case.case_id}_user.wav"
            sf.write(str(user_wav), user_pcm, PROMPT_SAMPLE_RATE, subtype="PCM_16")

            barge_wav_str = case.barge_in_wav_path
            barge_text = _resolve_barge_in_prompt_text(case)
            if barge_text:
                barge_pcm = _synth_cached(barge_text)
                barge_wav = prompts_dir / f"{case.case_id}_barge.wav"
                sf.write(str(barge_wav), barge_pcm, PROMPT_SAMPLE_RATE, subtype="PCM_16")
                barge_wav_str = str(barge_wav)

            updated.append(
                dataclasses.replace(
                    case,
                    user_wav_path=str(user_wav),
                    barge_in_wav_path=barge_wav_str,
                )
            )
    finally:
        del tts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    return updated
