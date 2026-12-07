"""Unit tests for TurnEars (turn-1-mini v2 + WhisperEvaluator), IF-Bench dataset, and metrics."""
from __future__ import annotations

import os
from math import gcd
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from arcuate.bench import (
    IFBenchCase,
    build_if_bench_dataset,
    compute_perceived_latency,
    normalize_for_entity_match,
    render_human_prompts_with_qwen3_tts,
    score_acoustics,
    score_barge_in,
    score_entity_fidelity,
    score_self_repair,
)
from arcuate.turn_ears import TurnEars, WhisperEvaluator


def test_turn_ears_cpu_streaming_and_barge_in(tmp_path: Path) -> None:
    ears = TurnEars()
    # Verify weights reside strictly on CPU.
    assert all(p.device.type == "cpu" for p in ears._model.parameters())

    cases = build_if_bench_dataset(tmp_path / "bench_data")
    audio_24k, sr = sf.read(cases[0].user_wav_path, dtype="float32")
    assert sr == 24000
    g = gcd(sr, ears.SAMPLE_RATE)
    audio_16k = resample_poly(audio_24k, ears.SAMPLE_RATE // g, sr // g).astype(np.float32)

    step_times: list[float] = []
    outputs: list[dict[str, float]] = []
    for start in range(0, len(audio_16k) - ears.STEP_SAMPLES + 1, ears.STEP_SAMPLES):
        chunk = audio_16k[start : start + ears.STEP_SAMPLES]
        out = ears.step_16k(chunk, rest_activity=0.0)
        assert set(out.keys()) == {"vad", "eot", "int", "step_ms"}
        for key in ("vad", "eot", "int"):
            assert 0.0 <= out[key] <= 1.0
        assert out["step_ms"] > 0.0
        step_times.append(out["step_ms"])
        outputs.append(out)

    assert len(outputs) >= 8
    mean_step_ms = float(np.mean(step_times))
    assert mean_step_ms < 10.0, f"Expected <10 ms mean CPU step, got {mean_step_ms:.2f} ms"

    # Barge-in helper returns (bool, float in [0, 1]).
    ears.reset()
    is_bi, int_prob = ears.detect_barge_in(audio_16k[: ears.STEP_SAMPLES * 2], int_threshold=0.5, rest_activity=1.0)
    assert isinstance(is_bi, bool)
    assert 0.0 <= int_prob <= 1.0
    assert is_bi == (int_prob >= 0.5)

    ears.reset()
    sub = ears.step_16k(np.zeros(400, dtype=np.float32))
    assert sub["vad"] == 0.0 and sub["eot"] == 0.0 and sub["int"] == 0.0


def test_build_if_bench_dataset_20_cases_and_determinism(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    cases_a = build_if_bench_dataset(dir_a, seed=20261206)
    cases_b = build_if_bench_dataset(dir_b, seed=20261206)

    assert len(cases_a) == 20
    assert all(isinstance(c, IFBenchCase) for c in cases_a)

    by_cat: dict[str, list[IFBenchCase]] = {}
    for c in cases_a:
        by_cat.setdefault(c.category, []).append(c)

    assert set(by_cat.keys()) == {
        "nonce_entities",
        "numeric_dates",
        "emotion_directives",
        "barge_in_resumption",
    }
    for cat, items in by_cat.items():
        assert len(items) == 5, f"Category {cat} expected 5 cases, got {len(items)}"

    emo_pairs = [(c.tone, c.rate) for c in by_cat["emotion_directives"]]
    assert emo_pairs == [
        ("warm_happy", "normal"),
        ("empathetic_calm", "slow"),
        ("urgent_alert", "fast"),
        ("curious_thoughtful", "normal"),
        ("serious_measured", "slow"),
    ]

    for c in cases_a:
        wav_p = Path(c.user_wav_path)
        assert wav_p.is_file()
        audio, sr = sf.read(str(wav_p), dtype="float32")
        assert sr == 24000
        assert audio.ndim == 1
        assert 1.4 <= len(audio) / sr <= 1.8
        assert np.max(np.abs(audio)) < 0.99
        # Tail 0.3 s should be near-silent compared to spoken body.
        body_rms = float(np.sqrt(np.mean(audio[: int(1.0 * sr)] ** 2)))
        tail_rms = float(np.sqrt(np.mean(audio[-int(0.3 * sr) :] ** 2)))
        assert body_rms > 10.0 * tail_rms

    for c in by_cat["barge_in_resumption"]:
        assert c.barge_in_at_s == 1.6
        assert c.barge_in_wav_path is not None and Path(c.barge_in_wav_path).is_file()
        assert c.expected_resumption_suffix

    # Deterministic fields and WAV bytes across runs with same seed.
    for ca, cb in zip(cases_a, cases_b):
        assert ca.case_id == cb.case_id
        assert ca.brain_oral_text == cb.brain_oral_text
        assert ca.target_entities == cb.target_entities
        wa, _ = sf.read(ca.user_wav_path, dtype="float32")
        wb, _ = sf.read(cb.user_wav_path, dtype="float32")
        assert np.allclose(wa, wb)


def test_normalize_and_entity_fidelity() -> None:
    spoken = (
        "Your booking reference for Dr. Maren Kolvik is ZQ 749, "
        "gate code eight one four two, and balance three thousand eight hundred forty two dollars "
        "up fourteen point seven percent as of November nineteenth."
    )
    norm = normalize_for_entity_match(spoken)
    assert "3842" in norm
    assert "14.7 percent" in norm
    assert "doctor maren kolvik" in norm

    # Check exact number-word match.
    assert normalize_for_entity_match("three thousand eight hundred forty two") == "3842"
    assert normalize_for_entity_match("$3,842 rose 14.7%!") == "3842 rose 14.7 percent"

    targets = ["Dr. Maren Kolvik", "ZQ-749", "8142", "3,842", "14.7"]
    res_ok = score_entity_fidelity(spoken, targets)
    assert res_ok["span_em"] == 1.0
    assert res_ok["entity_recall"] == 1.0
    assert res_ok["entity_wer"] == 0.0
    assert res_ok["missed"] == []

    # Partial failure when PIN and amount are corrupted.
    asr_bad = "Your booking reference for Dr. Maren Kolvik is ZQ-749, gate code 9999, balance 1200, up 14.7%."
    res_bad = score_entity_fidelity(asr_bad, targets)
    assert res_bad["span_em"] == 0.0
    assert 0.5 <= res_bad["entity_recall"] < 1.0
    assert res_bad["entity_wer"] > 0.0
    assert set(res_bad["missed"]) == {"8142", "3,842"}


def test_score_acoustics_and_barge_in(tmp_path: Path) -> None:
    cases = build_if_bench_dataset(tmp_path / "bench_acoustics")
    ac = score_acoustics(cases[0].user_wav_path)
    assert set(ac.keys()) == {
        "duration_s",
        "rms_db",
        "f0_mean_hz",
        "f0_std_hz",
        "f0_iqr_hz",
        "peak_amp",
        "clipped_ratio",
        "seam_jerk",
    }
    assert ac["duration_s"] > 1.4
    assert -40.0 < ac["rms_db"] < -5.0
    assert 80.0 < ac["f0_mean_hz"] < 260.0
    assert ac["f0_std_hz"] > 0.0
    assert ac["f0_iqr_hz"] > 0.0
    assert 0.0 < ac["peak_amp"] < 0.99
    assert ac["clipped_ratio"] == 0.0
    assert ac["seam_jerk"] is None

    # Compare continuous vs spliced waveform with pitch + energy jump at 0.5 s.
    sr = 24000
    t = np.arange(sr, dtype=np.float32) / sr
    cont = 0.2 * np.sin(2 * np.pi * 150.0 * t)
    spliced = np.concatenate([
        0.08 * np.sin(2 * np.pi * 130.0 * t[: sr // 2]),
        0.40 * np.sin(2 * np.pi * 240.0 * t[sr // 2 :]),
    ]).astype(np.float32)
    cont_wav = tmp_path / "cont.wav"
    spliced_wav = tmp_path / "spliced.wav"
    sf.write(str(cont_wav), cont, sr)
    sf.write(str(spliced_wav), spliced, sr)

    ac_cont = score_acoustics(cont_wav, boundary_sec=0.5)
    ac_spliced = score_acoustics(spliced_wav, boundary_sec=0.5)
    assert ac_cont["seam_jerk"] is not None and ac_spliced["seam_jerk"] is not None
    assert ac_spliced["seam_jerk"] > ac_cont["seam_jerk"] + 10.0

    # Barge-in scoring: clean halt at 1.6 s vs late stop.
    t2 = np.arange(int(2.2 * sr), dtype=np.float32) / sr
    halted = np.where(t2 < 1.62, 0.2 * np.sin(2 * np.pi * 160.0 * t2), 0.0).astype(np.float32)
    halted_wav = tmp_path / "halted.wav"
    sf.write(str(halted_wav), halted, sr)

    bi_ok = score_barge_in(halted_wav, barge_in_at_s=1.6, stop_latency_ms=25.0)
    assert bi_ok["within_40ms"] is True
    assert bi_ok["clean_halt"] is True
    assert bi_ok["residual_energy_ratio"] < 0.01

    bi_slow = score_barge_in(halted_wav, barge_in_at_s=1.6, stop_latency_ms=85.0)
    assert bi_slow["within_40ms"] is False
    assert bi_slow["clean_halt"] is False


def test_whisper_evaluator_gpu1_and_close(tmp_path: Path) -> None:
    import torch

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    ev = WhisperEvaluator(model_name="base")
    try:
        assert ev.device == ("cuda:0" if torch.cuda.is_available() else "cpu")
        wav_path = tmp_path / "silence.wav"
        sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)
        res = ev.transcribe(wav_path)
        assert isinstance(res["text"], str)
        assert res["language"] == "en"
    finally:
        ev.close()
        assert ev._model is None


def test_normalize_titles_ordinals_and_alphanumeric_codes() -> None:
    # Canonical title normalization.
    assert normalize_for_entity_match("Dr.") == normalize_for_entity_match("Doctor") == "doctor"
    assert normalize_for_entity_match("Prof. Smith") == normalize_for_entity_match("Professor Smith")
    assert normalize_for_entity_match("Capt. Lee") == normalize_for_entity_match("Captain Lee")
    assert normalize_for_entity_match("Eng. Patel") == normalize_for_entity_match("Engineer Patel")
    assert normalize_for_entity_match("Mx. Rivera") == normalize_for_entity_match("Mix Rivera")

    # Ordinal normalization (numeric + word ordinals).
    assert normalize_for_entity_match("January 24th") == normalize_for_entity_match("January 24")
    assert normalize_for_entity_match("January twenty fourth") == "january 24"
    assert normalize_for_entity_match("November 19th") == normalize_for_entity_match("November nineteenth")
    assert normalize_for_entity_match("May 1st") == normalize_for_entity_match("May first") == "may 1"
    assert normalize_for_entity_match("2nd") == "2"
    assert normalize_for_entity_match("3rd") == "3"
    # Non-ordinal 'second' in prose must remain untouched.
    assert normalize_for_entity_match("wait a second") == "wait a second"

    # Alphanumeric code normalization while preserving genuine errors as mismatches.
    assert normalize_for_entity_match("Z Q seven four nine") == normalize_for_entity_match("ZQ-749") == "zq749"
    assert normalize_for_entity_match("zq 749") == "zq749"
    assert normalize_for_entity_match("z q 749") == "zq749"
    assert normalize_for_entity_match("df5wonders39") == "df5wonders39"
    err_score = score_entity_fidelity("The booking code is df5wonders39.", ["ZQ-749"])
    assert err_score["span_em"] == 0.0
    assert err_score["missed"] == ["ZQ-749"]


def test_build_if_bench_dataset_v1_1_25_cases_and_self_repair(tmp_path: Path) -> None:
    v1_cases = build_if_bench_dataset(tmp_path / "v1", seed=20261206, version="v1")
    v11_cases = build_if_bench_dataset(tmp_path / "v1_1", seed=20261206, version="v1.1")

    assert len(v1_cases) == 20
    assert len(v11_cases) == 25

    # First 20 cases match v1 identically.
    for c1, c11 in zip(v1_cases, v11_cases[:20]):
        assert c1.case_id == c11.case_id
        assert c1.brain_oral_text == c11.brain_oral_text
        assert c1.target_entities == c11.target_entities

    repair_cases = [c for c in v11_cases if c.category == "thought_change_self_repair"]
    assert len(repair_cases) == 5
    assert sum(1 for c in repair_cases if c.repair_type == "factual_override") == 3
    assert sum(1 for c in repair_cases if c.repair_type == "specification_narrowing") == 1
    assert sum(1 for c in repair_cases if c.repair_type == "user_addendum") == 1

    for c in repair_cases:
        assert Path(c.user_wav_path).is_file()
        assert c.speculative_lead
        assert c.corrected_entity
        assert c.expected_pivot_markers
        res = score_self_repair(
            c.brain_oral_text,
            c.wrong_entity,
            c.corrected_entity,
            c.expected_pivot_markers,
        )
        assert res["pivot_present"] is True
        assert res["corrected_present"] is True
        assert res["self_repair_coherent"] is True

    addendum_case = next(c for c in repair_cases if c.repair_type == "user_addendum")
    assert addendum_case.user_addendum == "Wait, include the holiday surcharge too"
    assert addendum_case.barge_in_wav_path is not None and Path(addendum_case.barge_in_wav_path).is_file()


def test_score_self_repair_and_perceived_latency() -> None:
    # Coherent factual override.
    ok = score_self_repair(
        "The balance is 3,100 dollars—actually, wait, scratch that, it is 3,842 dollars.",
        wrong_entity="3,100",
        corrected_entity="3,842",
        expected_pivot_markers=["actually", "wait", "scratch that"],
    )
    assert ok == {"pivot_present": True, "corrected_present": True, "self_repair_coherent": True}

    # Unrepaired contradiction (missing pivot marker).
    no_pivot = score_self_repair(
        "The balance is 3,100 dollars. The balance is 3,842 dollars.",
        wrong_entity="3,100",
        corrected_entity="3,842",
    )
    assert no_pivot == {"pivot_present": False, "corrected_present": True, "self_repair_coherent": False}

    # Pivot present, but corrected entity dropped.
    no_corr = score_self_repair(
        "Actually, wait, scratch that, the balance is 3,100 dollars.",
        wrong_entity="3,100",
        corrected_entity="3,842",
    )
    assert no_corr == {"pivot_present": True, "corrected_present": False, "self_repair_coherent": False}

    # L_perc checks matching Section 6.1.
    # Stalled turn claiming floor at 120 ms while main answer arrives at 900 ms (<1100 ms gap -> 0 dead air).
    assert compute_perceived_latency(120.0, 900.0, stall_kind="breath_pref") == 120.0
    # Stalled turn exceeding 1100 ms mask window (1500 - 120 - 1100 = 280 ms dead air).
    assert compute_perceived_latency(120.0, 1500.0, stall_kind="breath_pref") == 400.0
    # Direct turn with 900 ms silence (>350 ms threshold -> 550 ms dead air penalty).
    assert compute_perceived_latency(None, 900.0, stall_kind="direct") == 1450.0
    # Fast direct turn under 350 ms threshold -> 0 dead air penalty.
    assert compute_perceived_latency(None, 220.0, stall_kind="direct") == 220.0
    # Canned filler + unrepaired contradiction penalties (+400, +1200).
    assert (
        compute_perceived_latency(
            120.0,
            900.0,
            stall_kind="filler",
            repeat_filler=True,
            unrepaired_contradiction=True,
        )
        == 1720.0
    )
    # Dead-air seam increases L_perc over seamless stall.
    assert compute_perceived_latency(120.0, 900.0, stall_kind="breath_pref", has_dead_air_seam=True) > 120.0


def test_render_human_prompts_with_qwen3_tts_mocked(tmp_path: Path, monkeypatch: object) -> None:
    import sys
    import types

    cases = build_if_bench_dataset(tmp_path / "ds", version="v1.1")
    calls: list[str] = []

    class _FakeQwen3TTS:
        @classmethod
        def from_pretrained(cls, *args: object, **kwargs: object) -> "_FakeQwen3TTS":
            del args, kwargs
            return cls()

        def generate_custom_voice(
            self,
            text: str,
            speaker: str,
            language: str,
            instruct: str,
        ) -> tuple[list[np.ndarray], int]:
            del speaker, language, instruct
            calls.append(text)
            sr = 24000
            t = np.arange(int(0.5 * sr), dtype=np.float32) / sr
            return [0.2 * np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32)], sr

    fake_pkg = types.ModuleType("qwen_tts")
    fake_inf = types.ModuleType("qwen_tts.inference")
    fake_mod = types.ModuleType("qwen_tts.inference.qwen3_tts_model")
    fake_mod.Qwen3TTSModel = _FakeQwen3TTS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_pkg)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts.inference", fake_inf)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwen_tts.inference.qwen3_tts_model", fake_mod)  # type: ignore[attr-defined]

    import arcuate.backends.beta_expressive as beta_mod

    monkeypatch.setattr(beta_mod, "_patch_qwen3_tts_transformers5_compat", lambda tts: None)  # type: ignore[attr-defined]

    out_prompts = tmp_path / "human_prompts"
    updated = render_human_prompts_with_qwen3_tts(cases, out_prompts, speaker="vivian")
    assert len(updated) == 25
    assert len(calls) == len(set(calls))
    assert len(calls) == 31  # 25 unique user questions + 5 barge-in + 1 user addendum

    for c in updated:
        p = Path(c.user_wav_path)
        assert p.is_file() and p.parent == out_prompts
        wav, sr = sf.read(str(p), dtype="float32")
        assert sr == 24000
        assert abs(len(wav) / sr - 0.9) < 1e-3  # 0.5 s speech + 0.4 s silence
        assert float(np.max(np.abs(wav[-int(0.35 * sr) :]))) == 0.0

    barge_cases = [c for c in updated if c.barge_in_wav_path is not None]
    assert len(barge_cases) == 6
    for c in barge_cases:
        bp = Path(str(c.barge_in_wav_path))
        assert bp.is_file() and bp.parent == out_prompts
