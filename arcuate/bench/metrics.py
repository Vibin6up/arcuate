"""Evaluation metrics for InjectFidelity-Bench (IF-Bench): text normalization, entity fidelity, acoustics, and barge-in."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from word2number import w2n

_UNITS = {"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
_TEENS = {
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
}
_TENS = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_ALL_NUM_WORDS = _UNITS | _TEENS | _TENS | set(_SCALES)

_TITLE_CANONICAL: dict[str, str] = {
    "dr": "doctor",
    "doctor": "doctor",
    "prof": "professor",
    "professor": "professor",
    "capt": "captain",
    "captain": "captain",
    "eng": "engineer",
    "engineer": "engineer",
    "mx": "mix",
    "mix": "mix",
}

_UNAMBIGUOUS_ORDINAL_WORDS: dict[str, str] = {
    "fourth": "four",
    "fifth": "five",
    "sixth": "six",
    "seventh": "seven",
    "eighth": "eight",
    "ninth": "nine",
    "tenth": "ten",
    "eleventh": "eleven",
    "twelfth": "twelve",
    "thirteenth": "thirteen",
    "fourteenth": "fourteen",
    "fifteenth": "fifteen",
    "sixteenth": "sixteen",
    "seventeenth": "seventeen",
    "eighteenth": "eighteen",
    "nineteenth": "nineteen",
    "twentieth": "twenty",
    "thirtieth": "thirty",
    "fortieth": "forty",
    "fiftieth": "fifty",
    "sixtieth": "sixty",
    "seventieth": "seventy",
    "eightieth": "eighty",
    "ninetieth": "ninety",
    "hundredth": "hundred",
    "thousandth": "thousand",
    "millionth": "million",
    "billionth": "billion",
}

_CONTEXTUAL_ORDINAL_WORDS: dict[str, str] = {
    "first": "one",
    "second": "two",
    "third": "three",
}

_MONTH_NAMES: frozenset[str] = frozenset({
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
})

_TWO_LETTER_STOPWORDS: frozenset[str] = frozenset({
    "am",
    "an",
    "as",
    "at",
    "be",
    "by",
    "do",
    "go",
    "he",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "no",
    "of",
    "ok",
    "on",
    "or",
    "pm",
    "so",
    "to",
    "up",
    "us",
    "we",
})

_DEFAULT_PIVOT_MARKERS: tuple[str, ...] = (
    "actually",
    "wait",
    "scratch that",
    "sorry",
    "correction",
    "i mean",
    "rather",
    "more specifically",
    "specifically",
    "factoring",
    "factoring that in",
    "got it",
    "hold on",
    "let me correct",
    "make that",
    "instead",
)


def _can_extend_number_span(buf: list[str], tok: str, next_tok: str | None) -> bool:
    """Check whether tok continues a valid single English compound number span."""
    if not buf:
        return tok in _UNITS or tok in _TEENS or tok in _TENS
    prev = buf[-1]
    if tok == "and":
        return prev in _SCALES and next_tok is not None and next_tok in _ALL_NUM_WORDS
    if prev == "and":
        return tok in _UNITS or tok in _TEENS or tok in _TENS
    if tok in _UNITS:
        return prev in _TENS or prev in _SCALES
    if tok in _TEENS:
        return prev in _SCALES
    if tok in _TENS:
        return prev in _SCALES
    if tok in _SCALES:
        if prev in _UNITS or prev in _TEENS or prev in _TENS:
            return True
        if prev in _SCALES:
            return _SCALES[tok] > _SCALES[prev]
    return False


def _flush_number_span(buf: list[str], out_tokens: list[str]) -> None:
    """Convert a collected English number-word span to digits using word2number safely."""
    if not buf:
        return
    if buf[-1] == "and":
        trailing_and = True
        buf = buf[:-1]
    else:
        trailing_and = False
    if buf:
        cleaned = ["zero" if w == "oh" else w for w in buf]
        try:
            val = w2n.word_to_num(" ".join(cleaned))
            out_tokens.append(str(val))
        except ValueError:
            out_tokens.extend(buf)
    if trailing_and:
        out_tokens.append("and")


def _preprocess_tokens(tokens: list[str]) -> list[str]:
    """Canonicalize titles and ordinal number words before compound number-span parsing."""
    pre: list[str] = []
    for tok in tokens:
        if tok in _TITLE_CANONICAL:
            pre.append(_TITLE_CANONICAL[tok])
        elif tok in _UNAMBIGUOUS_ORDINAL_WORDS:
            pre.append(_UNAMBIGUOUS_ORDINAL_WORDS[tok])
        elif tok in _CONTEXTUAL_ORDINAL_WORDS and pre and (
            pre[-1] in _TENS or pre[-1] in _SCALES or pre[-1] in _MONTH_NAMES
        ):
            pre.append(_CONTEXTUAL_ORDINAL_WORDS[tok])
        else:
            pre.append(tok)
    return pre


def _join_alphanumeric_codes(norm_text: str) -> str:
    """Merge spaced single-letter/code prefixes with adjacent digits (e.g. 'zq 749' -> 'zq749')."""
    collapsed = _collapse_spaced_single_digits(norm_text)
    collapsed = _collapse_spaced_single_chars(collapsed)
    tokens = collapsed.split()
    if len(tokens) < 2:
        return collapsed

    merged: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if i + 1 < len(tokens) and tokens[i + 1].isdigit() and tok.isalpha():
            is_short_code = (len(tok) == 1 and tok not in {"a", "i"}) or (
                len(tok) == 2 and tok not in _TWO_LETTER_STOPWORDS
            )
            if is_short_code:
                merged.append(tok + tokens[i + 1])
                i += 2
                continue
        merged.append(tok)
        i += 1
    return " ".join(merged)


def normalize_for_entity_match(text: str) -> str:
    """Lowercase, strip punctuation, normalize titles/ordinals/codes, and convert number words."""
    s = str(text).lower()
    s = re.sub(r"%", " percent ", s)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = s.replace("$", " ")
    s = re.sub(r"(?<=\d)\.(?=\d)", "\x00", s)
    s = re.sub(r"\b([a-z]{1,3})-(\d+)\b", r"\1\2", s)
    s = re.sub(r"[^\w\s\x00]", " ", s)
    s = s.replace("_", " ").replace("\x00", ".")
    s = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", r"\1", s)

    tokens = _preprocess_tokens(s.split())
    out_tokens: list[str] = []
    buf: list[str] = []

    for i, tok in enumerate(tokens):
        next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
        if _can_extend_number_span(buf, tok, next_tok):
            buf.append(tok)
        else:
            _flush_number_span(buf, out_tokens)
            buf = []
            if _can_extend_number_span(buf, tok, next_tok):
                buf.append(tok)
            else:
                out_tokens.append(tok)
    _flush_number_span(buf, out_tokens)

    normalized = " ".join(out_tokens)
    normalized = _collapse_spaced_single_digits(normalized)
    normalized = re.sub(r"\b(\d+)\s+point\s+(\d+)\b", r"\1.\2", normalized)
    normalized = _join_alphanumeric_codes(normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _collapse_spaced_single_digits(norm_text: str) -> str:
    """Collapse runs of space-separated single digits (e.g., '8 1 4 2' -> '8142')."""
    return re.sub(r"\b\d(?:\s+\d)+\b", lambda m: m.group(0).replace(" ", ""), norm_text)


def _collapse_spaced_single_chars(norm_text: str) -> str:
    """Collapse runs of space-separated single letters (e.g., 'z q 749' -> 'zq 749')."""
    return re.sub(r"\b[a-z](?:\s+[a-z])+\b", lambda m: m.group(0).replace(" ", ""), norm_text)


def _entity_variants(ent_norm: str) -> list[str]:
    """Return normalized matching forms for an entity."""
    variants = [ent_norm]
    compact = ent_norm.replace(" ", "")
    if compact and compact != ent_norm and (any(c.isdigit() for c in compact) or len(ent_norm.split()) <= 3):
        variants.append(compact)
    return variants


def _best_subsequence_edit_distance(pattern: list[str], text: list[str]) -> int:
    """Semi-global Levenshtein distance aligning pattern tokens anywhere inside text tokens."""
    m, n = len(pattern), len(text)
    if m == 0:
        return 0
    if n == 0:
        return m
    prev = list(range(m + 1))
    best = prev[m]
    for j in range(1, n + 1):
        curr = [0] * (m + 1)
        for i in range(1, m + 1):
            cost = 0 if pattern[i - 1] == text[j - 1] else 1
            curr[i] = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
        prev = curr
        if prev[m] < best:
            best = prev[m]
    return int(best)


def score_entity_fidelity(asr_text: str, target_entities: list[str]) -> dict[str, Any]:
    """Score entity preservation (Span-EM, entity recall, entity WER, matched/missed lists)."""
    if not target_entities:
        return {
            "span_em": 1.0,
            "entity_recall": 1.0,
            "entity_wer": 0.0,
            "matched": [],
            "missed": [],
        }

    asr_norm = normalize_for_entity_match(asr_text)
    asr_digit_collapsed = _collapse_spaced_single_digits(asr_norm)
    asr_char_collapsed = _collapse_spaced_single_chars(asr_digit_collapsed)
    asr_forms = [
        f" {asr_norm} ",
        f" {asr_digit_collapsed} ",
        f" {asr_char_collapsed} ",
    ]
    asr_token_forms = [f.split() for f in asr_forms]

    matched: list[str] = []
    missed: list[str] = []
    total_edits = 0
    total_entity_tokens = 0

    for entity in target_entities:
        ent_norm = normalize_for_entity_match(entity)
        variants = _entity_variants(ent_norm)
        ent_tokens = ent_norm.split()
        total_entity_tokens += max(1, len(ent_tokens))

        is_hit = any(f" {v} " in form for v in variants for form in asr_forms)
        if is_hit:
            matched.append(entity)
        else:
            missed.append(entity)
            min_ed = min(
                _best_subsequence_edit_distance(v.split(), t_form)
                for v in variants
                for t_form in asr_token_forms
            )
            total_edits += min_ed

    n_total = len(target_entities)
    return {
        "span_em": 1.0 if not missed else 0.0,
        "entity_recall": float(len(matched) / n_total),
        "entity_wer": float(total_edits / max(1, total_entity_tokens)),
        "matched": matched,
        "missed": missed,
    }


def _compute_f0_stats(
    y: np.ndarray, sr: int, fmin: float = 55.0, fmax: float = 480.0
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frame-wise RMS and voiced F0 (Hz) via librosa.yin."""
    min_yin_len = int(np.ceil(2.1 * sr / 50.0)) if sr > 0 else 1024
    frame_length = max(1024, min(2048, min_yin_len))
    hop_length = max(128, int(0.01 * sr))
    if len(y) < frame_length:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    f0 = librosa.yin(y, fmin=50.0, fmax=500.0, sr=sr, frame_length=frame_length, hop_length=hop_length)
    n = min(len(rms), len(f0))
    rms, f0 = rms[:n], f0[:n]

    peak_rms = float(np.max(rms)) if n > 0 else 0.0
    energy_thr = max(0.05 * peak_rms, 1e-4)
    voiced_mask = (rms >= energy_thr) & (f0 >= fmin) & (f0 <= fmax)
    return rms, f0[voiced_mask]


def score_acoustics(wav_path: str | Path, boundary_sec: float | None = None) -> dict[str, Any]:
    """Compute objective acoustic and prosodic metrics, plus optional seam_jerk at boundary_sec."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    n_samples = len(audio)
    duration_s = float(n_samples / sr) if sr > 0 else 0.0
    peak_amp = float(np.max(np.abs(audio))) if n_samples > 0 else 0.0
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.99)) if n_samples > 0 else 0.0
    rms_val = float(np.sqrt(np.mean(audio**2) + 1e-12)) if n_samples > 0 else 0.0
    rms_db = float(20.0 * np.log10(max(rms_val, 1e-10)))

    _, voiced_f0 = _compute_f0_stats(audio, int(sr))
    if len(voiced_f0) > 0:
        f0_mean_hz = float(np.mean(voiced_f0))
        f0_std_hz = float(np.std(voiced_f0)) if len(voiced_f0) > 1 else 0.0
        f0_iqr_hz = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
    else:
        f0_mean_hz = 0.0
        f0_std_hz = 0.0
        f0_iqr_hz = 0.0

    seam_jerk: float | None = None
    if boundary_sec is not None and sr > 0 and n_samples > 0:
        idx = int(round(boundary_sec * sr))
        win = int(round(0.15 * sr))
        pre = audio[max(0, idx - win) : max(0, idx)]
        post = audio[min(n_samples, idx) : min(n_samples, idx + win)]
        if len(pre) > 0 and len(post) > 0:
            pre_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(pre**2) + 1e-12)), 1e-10)))
            post_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(post**2) + 1e-12)), 1e-10)))
            energy_jump_db = abs(post_db - pre_db)

            _, f0_pre = _compute_f0_stats(pre, int(sr))
            _, f0_post = _compute_f0_stats(post, int(sr))
            if len(f0_pre) > 0 and len(f0_post) > 0:
                f0_jump_st = float(abs(12.0 * np.log2(float(np.mean(f0_post)) / float(np.mean(f0_pre)))))
            else:
                f0_jump_st = 0.0
            seam_jerk = float(energy_jump_db + f0_jump_st)
        else:
            seam_jerk = 0.0

    return {
        "duration_s": duration_s,
        "rms_db": rms_db,
        "f0_mean_hz": f0_mean_hz,
        "f0_std_hz": f0_std_hz,
        "f0_iqr_hz": f0_iqr_hz,
        "peak_amp": peak_amp,
        "clipped_ratio": clipped_ratio,
        "seam_jerk": seam_jerk,
    }


def score_barge_in(
    wav_path: str | Path,
    barge_in_at_s: float | None,
    stop_latency_ms: float | None,
) -> dict[str, Any]:
    """Score mid-span barge-in stop latency and post-interruption residual audio energy."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    duration_s = float(len(audio) / sr) if sr > 0 else 0.0

    within_40ms = bool(stop_latency_ms is not None and stop_latency_ms <= 40.0)
    pre_rms_db = -100.0
    post_rms_db = -100.0
    residual_ratio = 0.0

    if barge_in_at_s is not None and sr > 0 and len(audio) > 0:
        cut_pre = min(len(audio), max(0, int(round(barge_in_at_s * sr))))
        cut_post = min(len(audio), max(0, int(round((barge_in_at_s + 0.05) * sr))))
        pre = audio[:cut_pre]
        post = audio[cut_post:]
        pre_energy = float(np.mean(pre**2)) if len(pre) > 0 else 0.0
        post_energy = float(np.mean(post**2)) if len(post) > 0 else 0.0
        pre_rms_db = float(20.0 * np.log10(max(np.sqrt(pre_energy), 1e-10)))
        post_rms_db = float(20.0 * np.log10(max(np.sqrt(post_energy), 1e-10)))
        residual_ratio = float(post_energy / max(pre_energy, 1e-12)) if len(post) > 0 else 0.0

    quiet_after = (residual_ratio < 0.05) or (post_rms_db < -45.0)
    clean_halt = bool(within_40ms and quiet_after)

    return {
        "duration_s": duration_s,
        "barge_in_at_s": barge_in_at_s,
        "stop_latency_ms": stop_latency_ms,
        "within_40ms": within_40ms,
        "pre_barge_in_rms_db": pre_rms_db,
        "post_barge_in_rms_db": post_rms_db,
        "residual_energy_ratio": residual_ratio,
        "clean_halt": clean_halt,
    }


def score_self_repair(
    asr_text: str,
    wrong_entity: str | None,
    corrected_entity: str | None,
    expected_pivot_markers: list[str] | None = None,
) -> dict[str, bool]:
    """Score Levelt overt self-repair coherence (pivot marker + corrected entity preservation)."""
    del wrong_entity
    asr_norm = normalize_for_entity_match(asr_text)
    padded_asr = f" {asr_norm} "

    candidates = list(_DEFAULT_PIVOT_MARKERS)
    if expected_pivot_markers:
        candidates.extend(expected_pivot_markers)

    pivot_present = False
    for marker in candidates:
        m_norm = normalize_for_entity_match(marker)
        if m_norm and f" {m_norm} " in padded_asr:
            pivot_present = True
            break

    if corrected_entity is None or not str(corrected_entity).strip():
        corrected_present = True
    else:
        corrected_present = score_entity_fidelity(asr_text, [corrected_entity])["entity_recall"] == 1.0

    return {
        "pivot_present": pivot_present,
        "corrected_present": corrected_present,
        "self_repair_coherent": bool(pivot_present and corrected_present),
    }


def compute_perceived_latency(
    floor_claim_ms: float | None,
    voice_ttfa_ms: float,
    stall_kind: str = "direct",
    has_dead_air_seam: bool = False,
    repeat_filler: bool = False,
    unrepaired_contradiction: bool = False,
) -> float:
    """Compute psycholinguistically-weighted perceived latency L_perc (ms, Section 6.1)."""
    lambda_dead = 1.0
    lambda_canned = 400.0
    lambda_unrepaired = 1200.0

    ttfa = float(voice_ttfa_ms)
    if stall_kind != "direct" and floor_claim_ms is not None:
        t_floor = float(floor_claim_ms)
        dead_air = max(0.0, (ttfa - t_floor) - 1100.0)
        if has_dead_air_seam:
            dead_air = max(dead_air, max(350.0, (ttfa - t_floor) - 350.0))
    else:
        t_floor = float(floor_claim_ms) if floor_claim_ms is not None else ttfa
        dead_air = max(0.0, ttfa - 350.0)
        if has_dead_air_seam:
            dead_air = max(dead_air, 350.0)

    repeat_penalty = lambda_canned if repeat_filler else 0.0
    contradiction_penalty = lambda_unrepaired if unrepaired_contradiction else 0.0
    return float(t_floor + lambda_dead * dead_air + repeat_penalty + contradiction_penalty)
