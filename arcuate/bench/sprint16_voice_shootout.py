"""Sprint 16 GPU-1 4-Arm Voice Naturalness, Speed & Fidelity Shootout.

Compares:
  Arm A: legacy_custom_voice (pre-Sprint-16: temp=0.65, first_pkt=1, no WOLA/DSP)
  Arm B: upgraded_custom_voice (WOLA 14 ms + Studio DSP + temp=0.80 + single-prefix)
  Arm C: qwen3_base_human_clone_icl (Qwen3-TTS-1.7B-Base cached human ICL + WOLA + DSP)
  Arm D: kokoro_studio_onnx (Kokoro-v1.0 ONNX am_michael + sub-clause + Studio DSP)

Outputs:
  - results/overnight_s15_20/sprint16_voice_shootout.json
  - results/overnight_demos/voice_shootout/{arm}/*.wav
  - results/overnight_demos/curated_library/*.wav (all 8 curated voices speaking the same line)
"""

from __future__ import annotations

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
from pathlib import Path
import re
import statistics
import time
from typing import Any

import numpy as np
import soundfile as sf

from arcuate.backends.audio_dsp import measure_packet_discontinuity
from arcuate.backends.beta_expressive import (
    FRAME_SAMPLES,
    TARGET_SAMPLE_RATE,
    BetaExpressiveBackend,
)
from arcuate.backends.voice_library import VoiceLibrary
from arcuate.turn_ears import WhisperEvaluator

SHOOTOUT_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "p01_greeting",
        "tone": "warm",
        "text": "Hey! Everything is online on both graphics cards and running super smoothly.",
    },
    {
        "id": "p02_technical",
        "tone": "neutral",
        "text": "I checked the benchmark logs on port eight zero two zero and all latency targets passed cleanly.",
    },
    {
        "id": "p03_reasoning",
        "tone": "thoughtful",
        "text": "Notice how widening the first packet and blending boundaries removes the metallic buzz completely.",
    },
    {
        "id": "p04_excited",
        "tone": "excited",
        "text": "Wait until you hear the cloned human voice running alongside real time barge in.",
    },
    {
        "id": "p05_calm",
        "tone": "calm",
        "text": "Take your time, just say what you want built and I will handle the rest quietly.",
    },
    {
        "id": "p06_tool_summary",
        "tone": "warm",
        "text": "The whole test suite finished with zero failures, and I dropped the diff into your tray.",
    },
)


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_words(ref)
    h = _normalize_words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, start=1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, start=1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[-1]) / float(len(r))


def _acoustic_metrics(pcm: np.ndarray, packet_boundaries: list[int], sr: int = TARGET_SAMPLE_RATE) -> dict[str, float]:
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size < 256:
        return {"f0_iqr_hz": 0.0, "buzz_band_ratio": 0.0, "max_boundary_jump": 0.0, "jump_ratio": 0.0}

    diffs = np.abs(np.diff(arr))
    med_diff = float(np.median(diffs) + 1e-6)
    valid_b = [b - 1 for b in packet_boundaries if 0 < b < arr.size]
    max_jump = float(np.max(diffs[valid_b])) if valid_b else 0.0

    # Spectrum energy ratio in 3.2-4.8 kHz (typical neural vocoder metallic buzz band)
    spec = np.abs(np.fft.rfft(arr)) ** 2
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sr))
    total_e = float(np.sum(spec) + 1e-12)
    buzz_mask = (freqs >= 3200.0) & (freqs <= 4800.0)
    buzz_ratio = float(np.sum(spec[buzz_mask]) / total_e)

    # Lightweight F0 IQR via librosa.yin if speech long enough
    f0_iqr = 0.0
    try:
        import librosa

        f0 = librosa.yin(arr, fmin=65.0, fmax=360.0, sr=sr, frame_length=1024, hop_length=256)
        rms = librosa.feature.rms(y=arr, frame_length=1024, hop_length=256)[0]
        n_m = min(len(f0), len(rms))
        voiced_f0 = f0[:n_m][rms[:n_m] > np.percentile(rms[:n_m], 35)]
        voiced_f0 = voiced_f0[(voiced_f0 > 70.0) & (voiced_f0 < 340.0)]
        if voiced_f0.size >= 5:
            f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
    except Exception:
        f0_iqr = 0.0

    return {
        "f0_iqr_hz": round(f0_iqr, 2),
        "buzz_band_ratio": round(buzz_ratio, 5),
        "max_boundary_jump": round(max_jump, 5),
        "jump_ratio": round(max_jump / med_diff, 2),
    }


def main() -> None:
    import torch

    out_json = Path("results/overnight_s15_20/sprint16_voice_shootout.json")
    demo_dir = Path("results/overnight_demos/voice_shootout")
    lib_demo_dir = Path("results/overnight_demos/curated_library")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)
    lib_demo_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True

    lib = VoiceLibrary()
    voices = lib.ensure_curated_voices()

    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        oralize=True,
        warm_stall_bank=False,
    )
    backend.load()
    backend.load_base_model()

    # Pre-warm voice clone cache for hermes_warm_male
    hermes_voice = lib.get("hermes_warm_male")
    assert hermes_voice is not None
    backend.prepare_voice_clone_prompt(hermes_voice)

    # Warm Whisper for WER evaluation
    whisper_eval = None
    for cand in ("base.en", "large-v3-turbo"):
        try:
            whisper_eval = WhisperEvaluator(model_name=cand)
            break
        except Exception:
            whisper_eval = None

    arms = [
        {
            "arm": "A_legacy_custom_voice",
            "cfg": {
                "engine_mode": "qwen3_custom_voice",
                "first_packet_frames": 1,
                "packet_frames": 7,
                "temperature": 0.65,
                "top_p": 0.75,
                "repetition_penalty": 1.05,
                "wola_crossfade_ms": 0.0,
                "enable_studio_dsp": False,
                "allow_dual_instruct": True,
            },
            "voice_id": "hermes_warm_male",
        },
        {
            "arm": "B_upgraded_custom_voice",
            "cfg": {
                "engine_mode": "qwen3_custom_voice",
                "first_packet_frames": 2,
                "packet_frames": 8,
                "temperature": 0.80,
                "top_p": 0.85,
                "repetition_penalty": 1.05,
                "wola_crossfade_ms": 14.0,
                "enable_studio_dsp": True,
                "allow_dual_instruct": False,
            },
            "voice_id": "hermes_warm_male",
        },
        {
            "arm": "C_qwen3_base_human_clone",
            "cfg": {
                "engine_mode": "qwen3_base_clone",
                "first_packet_frames": 2,
                "packet_frames": 8,
                "temperature": 0.80,
                "top_p": 0.85,
                "repetition_penalty": 1.05,
                "wola_crossfade_ms": 14.0,
                "enable_studio_dsp": True,
                "allow_dual_instruct": False,
            },
            "voice_id": "hermes_warm_male",
        },
        {
            "arm": "D_kokoro_studio_onnx",
            "cfg": {
                "engine_mode": "kokoro_onnx",
                "enable_studio_dsp": True,
            },
            "voice_id": "hermes_warm_male",
        },
    ]

    summary: dict[str, Any] = {"prompts": list(SHOOTOUT_PROMPTS), "arms": {}}
    for arm_spec in arms:
        arm_name = arm_spec["arm"]
        arm_dir = demo_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        backend.set_runtime_config(arm_spec["cfg"])
        backend.select_voice(arm_spec["voice_id"], engine_mode=arm_spec["cfg"]["engine_mode"])

        # Warmup once per arm
        backend.stream_clause_audio("Warming up now.", tone="warm", rate="normal", on_pcm_chunk=lambda _c: None)

        rows = []
        for p in SHOOTOUT_PROMPTS:
            chunks: list[np.ndarray] = []
            boundaries: list[int] = []
            sample_cursor = 0

            def _collect(c: np.ndarray) -> None:
                nonlocal sample_cursor
                if sample_cursor > 0:
                    boundaries.append(sample_cursor)
                chunks.append(c)
                sample_cursor += int(c.size)

            stats = backend.stream_clause_audio(
                text=p["text"],
                tone=p["tone"],
                rate="normal",
                on_pcm_chunk=_collect,
            )
            pcm = np.concatenate(chunks, axis=0) if chunks else np.zeros(0, dtype=np.float32)
            dur_s = float(pcm.size) / float(TARGET_SAMPLE_RATE)
            rtf = (stats["elapsed_ms"] / 1000.0) / max(dur_s, 1e-4)
            wav_path = arm_dir / f"{p['id']}.wav"
            sf.write(str(wav_path), pcm, TARGET_SAMPLE_RATE, subtype="PCM_16")

            wer = 0.0
            hyp = ""
            if whisper_eval is not None and pcm.size > 0:
                res_asr = whisper_eval.transcribe(wav_path)
                hyp = str(res_asr.get("text", "") if isinstance(res_asr, dict) else res_asr).strip()
                wer = _word_error_rate(p["text"], hyp)

            ac = _acoustic_metrics(pcm, boundaries)
            rows.append(
                {
                    "id": p["id"],
                    "ttfa_ms": round(float(stats["ttfa_ms"]), 2),
                    "elapsed_ms": round(float(stats["elapsed_ms"]), 2),
                    "duration_s": round(dur_s, 3),
                    "rtf": round(rtf, 3),
                    "wer": round(wer, 4),
                    "asr_hyp": hyp,
                    **ac,
                }
            )

        summary["arms"][arm_name] = {
            "ttfa_ms_mean": round(statistics.mean(r["ttfa_ms"] for r in rows), 2),
            "ttfa_ms_median": round(statistics.median(r["ttfa_ms"] for r in rows), 2),
            "rtf_mean": round(statistics.mean(r["rtf"] for r in rows), 3),
            "wer_mean": round(statistics.mean(r["wer"] for r in rows), 4),
            "jump_ratio_mean": round(statistics.mean(r["jump_ratio"] for r in rows), 2),
            "buzz_band_ratio_mean": round(statistics.mean(r["buzz_band_ratio"] for r in rows), 5),
            "f0_iqr_hz_mean": round(statistics.mean(r["f0_iqr_hz"] for r in rows), 2),
            "per_prompt": rows,
        }
        print(f"ARM {arm_name}: {json.dumps({k: v for k, v in summary['arms'][arm_name].items() if k != 'per_prompt'})}")

    # Generate 1 demo clip per curated voice across BOTH Qwen3-Base Clone AND Kokoro for easy listening!
    sample_line = "Hey there! I am ready whenever you want to dive into the codebase."
    for v in voices:
        for eng in ("qwen3_base_clone", "kokoro_onnx"):
            backend.set_runtime_config(
                {
                    "engine_mode": eng,
                    "first_packet_frames": 2,
                    "packet_frames": 8,
                    "temperature": 0.80,
                    "top_p": 0.85,
                    "wola_crossfade_ms": 14.0,
                    "enable_studio_dsp": True,
                }
            )
            backend.select_voice(v.voice_id, engine_mode=eng)
            chunks_v: list[np.ndarray] = []
            backend.stream_clause_audio(sample_line, tone="warm", rate="normal", on_pcm_chunk=chunks_v.append)
            wav_v = np.concatenate(chunks_v, axis=0) if chunks_v else np.zeros(0, dtype=np.float32)
            sf.write(str(lib_demo_dir / f"{v.voice_id}__{eng}.wav"), wav_v, TARGET_SAMPLE_RATE, subtype="PCM_16")

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        summary["gpu1_peak_vram_mib"] = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 1)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if whisper_eval is not None:
        whisper_eval.close()
    backend.close()
    print(f"Saved shootout report -> {out_json}")


if __name__ == "__main__":
    main()
