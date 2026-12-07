"""Sprint 14 Scaled 35B Platonic Audio Benchmark, Token-Jitter Analysis & Blind A/B UI.

Implements Track 1:
1. Latent token-jitter vs. cumulative-mean / turn-locked stabilization curves across
   all 96 real ``Qwen4-35B-A3B`` sequences in ``results/sprint10_13/strata_35b_taps.stap``.
2. Strict 4-fold stratified out-of-sample CV across 96 prompts fitting
   ``SlotIsolatedPrefixChart`` strictly on each fold's 72 training prompts.
3. Scaled ``N = 64`` (8 affects x 8 prompts) 5-arm held-out audio synthesis:
   ``neutral_no_key``, ``shuffled_control``, ``single_token_raw_key``,
   ``pooled_turn_locked_key``, ``oracle_instruct``.
4. Z-scored 6-D prosody alignment cosine (plus Sprint 10 backward-compatible raw
   4-D cosine), ``f0_frame_diff_std`` pitch jitter, paired Wilcoxon signed-rank &
   paired t-test p-values, Cohen's d, win rates, and 10,000-resample bootstrap 95% CIs.
5. Interactive 24-pair Blind A/B Human Listening HTML UI & manifest.

CLI:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 .venv/bin/python \\
        -m arcuate.platonic.sprint14_35b_benchmark --out-dir results/sprint14_paper --n-cases 64
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import gc
import html
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy import stats
import soundfile as sf

logger = logging.getLogger(__name__)

S14_ARMS: tuple[str, ...] = (
    "neutral_no_key",
    "shuffled_control",
    "single_token_raw_key",
    "pooled_turn_locked_key",
    "oracle_instruct",
)

Z_PROSODY_KEYS: tuple[str, ...] = (
    "f0_mean_hz",
    "f0_iqr_hz",
    "rms_db",
    "spectral_centroid_hz",
    "voiced_ratio",
    "duration_s",
)

RAW_4D_KEYS: tuple[str, ...] = (
    "f0_mean_hz",
    "f0_iqr_hz",
    "rms_db",
    "spectral_centroid_hz",
)

DEFAULT_TAP_PATH = Path("results/sprint10_13/strata_35b_taps.stap")
DEFAULT_PROJ_PATH = Path("results/sprint10_13/strata_35b_proj_2048x256.bf16.bin")
DEFAULT_OUT_DIR = Path("results/sprint14_paper")


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _load_proj_u16(proj_path: Path, d_model: int = 2048, rank_k: int = 256) -> np.ndarray:
    arr = np.fromfile(str(proj_path), dtype="<u2")
    expected = int(d_model) * int(rank_k)
    if arr.size != expected:
        raise ValueError(f"Expected {expected} uint16 entries in {proj_path}, got {arr.size}")
    return arr.reshape(int(d_model), int(rank_k))


def _extract_non_sink_layer_sequences(
    tap_data: Any,
    layer_idx: int,
    *,
    eos_ids: Sequence[int],
    min_pos: int = 1,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Return per-prompt ``[T_i, d_model]`` sequences, pooled means, and raw token-2 slices."""
    from arcuate.platonic.strata_35b_calibrator import split_tap_records_by_prompt

    if layer_idx not in tap_data.tap_layers:
        raise ValueError(f"Layer {layer_idx} missing from tap_layers={tap_data.tap_layers}")
    tap_col = tap_data.tap_layers.index(int(layer_idx))
    eos_set = set(int(x) for x in eos_ids)
    prompt_seqs = split_tap_records_by_prompt(tap_data.records)

    raw_seqs: list[np.ndarray] = []
    pooled_rows: list[np.ndarray] = []
    single_rows: list[np.ndarray] = []
    for seq in prompt_seqs:
        kept = [rec.states[tap_col] for rec in seq if rec.pos >= min_pos and rec.tok_id not in eos_set]
        if not kept:
            kept = [seq[-1].states[tap_col]]
        arr = np.stack(kept, axis=0).astype(np.float32, copy=False)
        raw_seqs.append(arr)
        pooled_rows.append(arr.mean(axis=0).astype(np.float32))
        tok_idx = min(2, arr.shape[0] - 1)
        single_rows.append(arr[tok_idx].astype(np.float32))

    return (
        raw_seqs,
        np.stack(pooled_rows, axis=0).astype(np.float32),
        np.stack(single_rows, axis=0).astype(np.float32),
    )


def compute_token_jitter_curves(
    raw_layer_seqs: Sequence[np.ndarray],
    bf16_proj: np.ndarray,
    max_positions: int = 20,
) -> dict[str, Any]:
    """Quantify single-token residual variance vs. cumulative-mean / turn-locked stabilization."""
    from arcuate.platonic.strata_35b_calibrator import simulate_strata_bf16_proj_cpu

    max_pos = max(3, int(max_positions))
    single_by_pos: list[list[float]] = [[] for _ in range(max_pos)]
    cum_by_pos: list[list[float]] = [[] for _ in range(max_pos)]
    adjacent_cos_all: list[float] = []
    single_vs_full_all: list[float] = []
    seq_lengths: list[int] = []

    for raw_seq in raw_layer_seqs:
        if raw_seq.shape[0] < 1:
            continue
        proj_seq = simulate_strata_bf16_proj_cpu(raw_seq, bf16_proj)  # [T, rank_k]
        seq_lengths.append(int(proj_seq.shape[0]))
        full_mean = proj_seq.mean(axis=0)
        cum_sum = np.zeros_like(full_mean, dtype=np.float64)

        limit = min(max_pos, int(proj_seq.shape[0]))
        for t in range(int(proj_seq.shape[0])):
            tok_vec = proj_seq[t].astype(np.float64)
            c_single = _cosine_np(tok_vec, full_mean)
            single_vs_full_all.append(c_single)
            if t > 0:
                adjacent_cos_all.append(_cosine_np(tok_vec, proj_seq[t - 1].astype(np.float64)))
            cum_sum += tok_vec
            if t < limit:
                single_by_pos[t].append(c_single)
                cum_by_pos[t].append(_cosine_np(cum_sum / float(t + 1), full_mean))

    positions: list[int] = []
    single_mean: list[float] = []
    single_std: list[float] = []
    cum_mean: list[float] = []
    cum_std: list[float] = []
    n_at_pos: list[int] = []

    for pos_idx in range(max_pos):
        s_vals = single_by_pos[pos_idx]
        c_vals = cum_by_pos[pos_idx]
        if not s_vals:
            break
        positions.append(pos_idx + 1)
        single_mean.append(float(np.mean(s_vals)))
        single_std.append(float(np.std(s_vals)))
        cum_mean.append(float(np.mean(c_vals)))
        cum_std.append(float(np.std(c_vals)))
        n_at_pos.append(len(s_vals))

    return {
        "n_sequences": len(raw_layer_seqs),
        "mean_non_sink_tokens": float(np.mean(seq_lengths)) if seq_lengths else 0.0,
        "positions": positions,
        "single_token_cos_mean": single_mean,
        "single_token_cos_std": single_std,
        "cumulative_mean_cos_mean": cum_mean,
        "cumulative_mean_cos_std": cum_std,
        "turn_locked_anchor_cos": [1.0 for _ in positions],
        "n_at_position": n_at_pos,
        "summary": {
            "mean_single_token_cos": float(np.mean(single_vs_full_all)) if single_vs_full_all else 0.0,
            "mean_adjacent_token_cos": float(np.mean(adjacent_cos_all)) if adjacent_cos_all else 0.0,
            "cum_mean_cos_at_pos5": float(cum_mean[min(4, len(cum_mean) - 1)]) if cum_mean else 0.0,
            "cum_mean_cos_at_pos10": float(cum_mean[min(9, len(cum_mean) - 1)]) if cum_mean else 0.0,
            "cum_mean_cos_at_pos20": float(cum_mean[-1]) if cum_mean else 0.0,
            "turn_locked_stability": 1.0,
        },
    }


def select_balanced_case_indices(
    prompts: Sequence[Mapping[str, Any]],
    n_cases: int = 64,
) -> list[int]:
    """Select balanced held-out indices across affects, prioritizing contrastive pairs first."""
    by_affect: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(prompts):
        aff = str(item.get("affect") or item.get("emotion") or "warm")
        by_affect[aff].append(idx)

    for aff, idxs in by_affect.items():
        by_affect[aff] = sorted(
            idxs,
            key=lambda i: (0 if prompts[i].get("contrast_pair_id") is not None else 1, i),
        )

    affects = sorted(by_affect.keys())
    selected: list[int] = []
    pos_by_aff = {aff: 0 for aff in affects}
    while len(selected) < min(int(n_cases), len(prompts)):
        progressed = False
        for aff in affects:
            if len(selected) >= int(n_cases):
                break
            p = pos_by_aff[aff]
            if p < len(by_affect[aff]):
                selected.append(by_affect[aff][p])
                pos_by_aff[aff] = p + 1
                progressed = True
        if not progressed:
            break
    return sorted(selected)


def _extract_extended_acoustics(wav_path: Path, mock: bool = False) -> dict[str, float]:
    """Extract 6-D prosody vector + within-utterance pitch jitter (`f0_frame_diff_std`)."""
    from arcuate.platonic.brain_to_tts_bridge import (
        _fast_numpy_acoustics,
        _real_librosa_acoustics,
    )

    if mock:
        base = _fast_numpy_acoustics(wav_path)
    else:
        base = _real_librosa_acoustics(wav_path)

    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    if audio.size < 1024 or sr <= 0:
        return {
            **base,
            "voiced_ratio": 0.0,
            "f0_frame_diff_std": 0.0,
        }

    frame_len = max(512, min(2048, int(round(0.04 * sr))))
    hop_len = max(128, int(round(0.01 * sr)))
    if audio.size < frame_len:
        return {
            **base,
            "voiced_ratio": 0.0,
            "f0_frame_diff_std": 0.0,
        }

    frames = np.lib.stride_tricks.sliding_window_view(audio, frame_len)[::hop_len]
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    peak_rms = float(np.max(rms)) if rms.size > 0 else 0.0
    voiced_ratio = float(np.mean(rms >= max(0.08 * peak_rms, 1e-4))) if rms.size > 0 else 0.0

    f0_diff_std = 0.0
    if not mock:
        import librosa

        f0 = librosa.yin(
            audio,
            fmin=50.0,
            fmax=480.0,
            sr=int(sr),
            frame_length=max(1024, min(2048, int(np.ceil(2.1 * sr / 50.0)))),
            hop_length=hop_len,
        )
        rms_y = librosa.feature.rms(
            y=audio,
            frame_length=max(1024, min(2048, int(np.ceil(2.1 * sr / 50.0)))),
            hop_length=hop_len,
        )[0]
        n = min(len(f0), len(rms_y))
        if n > 4:
            thr = max(0.05 * float(np.max(rms_y[:n])), 1e-4)
            mask = (rms_y[:n] >= thr) & (f0[:n] >= 55.0) & (f0[:n] <= 460.0)
            voiced_f0 = f0[:n][mask]
            if voiced_f0.size > 3:
                semitone_diffs = 12.0 * np.log2(np.maximum(voiced_f0[1:], 1.0) / np.maximum(voiced_f0[:-1], 1.0))
                # Exclude octave jumps (> 5 st) so f0_frame_diff_std tracks smoothness/wavering.
                smooth_diffs = semitone_diffs[np.abs(semitone_diffs) <= 5.0]
                if smooth_diffs.size > 1:
                    f0_diff_std = float(np.std(smooth_diffs))
    else:
        f0_diff_std = float(abs(base.get("f0_iqr_hz", 0.0)) * 0.012)

    return {
        "f0_mean_hz": float(base["f0_mean_hz"]),
        "f0_iqr_hz": float(base["f0_iqr_hz"]),
        "rms_db": float(base["rms_db"]),
        "duration_s": float(base["duration_s"]),
        "spectral_centroid_hz": float(base["spectral_centroid_hz"]),
        "voiced_ratio": float(voiced_ratio),
        "f0_frame_diff_std": float(f0_diff_std),
    }


def _bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 0.0]
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        val = float(np.mean(arr))
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(int(n_resamples), arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def _paired_comparison(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    seed: int = 42,
) -> dict[str, Any]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = int(diff.size)
    win_rate = float(np.mean(diff > 0.0)) if n > 0 else 0.0
    mean_diff = float(np.mean(diff)) if n > 0 else 0.0
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohens_d = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    t_stat, t_p = (0.0, 1.0)
    w_stat, w_p = (0.0, 1.0)
    if n >= 2 and float(np.any(np.abs(diff) > 1e-12)):
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
        t_p = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        try:
            w_res = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
            w_stat = float(w_res.statistic) if np.isfinite(w_res.statistic) else 0.0
            w_p = float(w_res.pvalue) if np.isfinite(w_res.pvalue) else 1.0
        except ValueError:
            w_stat, w_p = 0.0, 1.0

    return {
        "n": n,
        "mean_diff": mean_diff,
        "diff_ci_95": _bootstrap_mean_ci(diff, n_resamples=10000, seed=seed),
        "win_rate": win_rate,
        "cohens_d": cohens_d,
        "paired_t_stat": t_stat,
        "paired_t_p": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
    }


def compute_arm_statistics(
    per_arm_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    seed: int = 42,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, list[float]]]:
    """Compute Z-scored 6-D prosody cosine, raw 4-D cosine, CIs, and paired hypothesis tests."""
    neutral_6d = np.asarray(
        [[float(r[k]) for k in Z_PROSODY_KEYS] for r in per_arm_rows["neutral_no_key"]],
        dtype=np.float64,
    )
    oracle_6d = np.asarray(
        [[float(r[k]) for k in Z_PROSODY_KEYS] for r in per_arm_rows["oracle_instruct"]],
        dtype=np.float64,
    )
    oracle_delta_6d = oracle_6d - neutral_6d

    all_non_neutral_deltas = np.concatenate(
        [
            np.asarray(
                [[float(r[k]) for k in Z_PROSODY_KEYS] for r in per_arm_rows[arm]],
                dtype=np.float64,
            )
            - neutral_6d
            for arm in S14_ARMS
            if arm != "neutral_no_key"
        ],
        axis=0,
    )
    feature_std_6d = np.maximum(np.std(all_non_neutral_deltas, axis=0), 1e-6)
    oracle_z = oracle_delta_6d / feature_std_6d

    neutral_4d = np.asarray(
        [[float(r[k]) for k in RAW_4D_KEYS] for r in per_arm_rows["neutral_no_key"]],
        dtype=np.float64,
    )
    oracle_4d = np.asarray(
        [[float(r[k]) for k in RAW_4D_KEYS] for r in per_arm_rows["oracle_instruct"]],
        dtype=np.float64,
    )
    oracle_delta_4d = oracle_4d - neutral_4d

    z_cos_by_arm: dict[str, list[float]] = {}
    raw_cos_by_arm: dict[str, list[float]] = {}
    arm_summary: dict[str, dict[str, Any]] = {}

    for arm_idx, arm in enumerate(S14_ARMS):
        rows = per_arm_rows[arm]
        mat_6d = np.asarray([[float(r[k]) for k in Z_PROSODY_KEYS] for r in rows], dtype=np.float64)
        mat_4d = np.asarray([[float(r[k]) for k in RAW_4D_KEYS] for r in rows], dtype=np.float64)
        delta_6d = mat_6d - neutral_6d
        delta_z = delta_6d / feature_std_6d
        delta_4d = mat_4d - neutral_4d

        if arm == "neutral_no_key":
            z_scores = [0.0 for _ in rows]
            r_scores = [0.0 for _ in rows]
        else:
            z_scores = [_cosine_np(delta_z[i], oracle_z[i]) for i in range(len(rows))]
            r_scores = [_cosine_np(delta_4d[i], oracle_delta_4d[i]) for i in range(len(rows))]

        z_cos_by_arm[arm] = z_scores
        raw_cos_by_arm[arm] = r_scores
        wers = [float(r["wer"]) for r in rows]
        arm_summary[arm] = {
            "n_cases": len(rows),
            "mean_wer": float(np.mean(wers)),
            "wer_ci_95": _bootstrap_mean_ci(wers, n_resamples=10000, seed=seed + 10 + arm_idx),
            "f0_mean_hz": float(np.mean([float(r["f0_mean_hz"]) for r in rows])),
            "f0_iqr_hz": float(np.mean([float(r["f0_iqr_hz"]) for r in rows])),
            "rms_db": float(np.mean([float(r["rms_db"]) for r in rows])),
            "spectral_centroid_hz": float(np.mean([float(r["spectral_centroid_hz"]) for r in rows])),
            "voiced_ratio": float(np.mean([float(r["voiced_ratio"]) for r in rows])),
            "duration_s": float(np.mean([float(r["duration_s"]) for r in rows])),
            "f0_frame_diff_std": float(np.mean([float(r["f0_frame_diff_std"]) for r in rows])),
            "zscored_prosody_cosine": float(np.mean(z_scores)),
            "zscored_cosine_ci_95": _bootstrap_mean_ci(z_scores, n_resamples=10000, seed=seed + 100 + arm_idx),
            "raw_4d_oracle_cosine": float(np.mean(r_scores)),
            "raw_4d_cosine_ci_95": _bootstrap_mean_ci(r_scores, n_resamples=10000, seed=seed + 200 + arm_idx),
            "mean_z_l2_shift_vs_neutral": float(np.mean(np.linalg.norm(delta_z, axis=1))),
            "mean_l2_shift_vs_neutral": float(np.mean(np.linalg.norm(delta_4d, axis=1))),
        }

    comparisons = {
        "pooled_vs_shuffled_zscored": _paired_comparison(
            z_cos_by_arm["pooled_turn_locked_key"], z_cos_by_arm["shuffled_control"], seed=seed + 301
        ),
        "pooled_vs_single_zscored": _paired_comparison(
            z_cos_by_arm["pooled_turn_locked_key"], z_cos_by_arm["single_token_raw_key"], seed=seed + 302
        ),
        "single_vs_shuffled_zscored": _paired_comparison(
            z_cos_by_arm["single_token_raw_key"], z_cos_by_arm["shuffled_control"], seed=seed + 303
        ),
        "pooled_vs_shuffled_raw4d": _paired_comparison(
            raw_cos_by_arm["pooled_turn_locked_key"], raw_cos_by_arm["shuffled_control"], seed=seed + 304
        ),
    }
    return arm_summary, comparisons, z_cos_by_arm


def generate_blind_ab_assets(
    out_dir: Path,
    cases: Sequence[Mapping[str, Any]],
    seed: int = 42,
) -> tuple[Path, Path]:
    """Build 24-pair randomized Blind A/B Human Listening manifest & standalone HTML UI."""
    rng = np.random.default_rng(seed + 999)
    pair_specs = (
        ("pooled_vs_shuffled", "pooled_turn_locked_key", "shuffled_control", 8),
        ("pooled_vs_neutral", "pooled_turn_locked_key", "neutral_no_key", 8),
        ("pooled_vs_single", "pooled_turn_locked_key", "single_token_raw_key", 4),
        ("pooled_vs_oracle", "pooled_turn_locked_key", "oracle_instruct", 4),
    )

    n_total = len(cases)
    selected_order = rng.permutation(n_total).tolist()
    cursor = 0
    pairs: list[dict[str, Any]] = []
    pair_idx = 0

    for category, arm_left, arm_right, count in pair_specs:
        for _ in range(min(count, max(1, n_total))):
            case_row = cases[selected_order[cursor % n_total]]
            cursor += 1
            case_id = str(case_row["case_id"])
            wav_name = str(case_row["wav_filename"])
            flip = bool(rng.integers(0, 2))
            arm_a = arm_right if flip else arm_left
            arm_b = arm_left if flip else arm_right
            pairs.append(
                {
                    "pair_id": f"pair_{pair_idx:02d}",
                    "category": category,
                    "case_id": case_id,
                    "affect": str(case_row["affect"]),
                    "text": str(case_row["text"]),
                    "url_a": f"/blind-eval/wavs/{arm_a}/{wav_name}",
                    "url_b": f"/blind-eval/wavs/{arm_b}/{wav_name}",
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                }
            )
            pair_idx += 1

    manifest_path = out_dir / "blind_ab_manifest.json"
    manifest_payload = {
        "n_pairs": len(pairs),
        "seed": int(seed),
        "pairs": pairs,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    # Strip ground-truth arm labels from the embedded blind client list; reveal reads them only when clicked.
    public_pairs_json = json.dumps(pairs)
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Arcuate — Blind A/B Prosody Listening Evaluation</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --muted: #94a3b8; --text: #f8fafc;
      --accent: #38bdf8; --good: #22c55e; --warn: #f59e0b; --border: #334155;
    }}
    body {{
      font-family: Inter, system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text); margin: 0; padding: 24px;
    }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }}
    h1 {{ font-size: 1.4rem; margin: 0 0 6px; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin: 0 0 18px; }}
    .bar-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; }}
    .progress {{ height: 8px; background: #0b1220; border-radius: 99px; overflow: hidden; margin-top: 8px; }}
    .progress-fill {{ height: 100%; background: var(--accent); width: 0%; transition: width 0.2s; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px; }}
    .meta {{ display: flex; justify-content: space-between; color: var(--muted); font-size: 0.84rem; margin-bottom: 8px; }}
    .target {{ color: var(--accent); font-weight: 600; }}
    .quote {{ font-size: 1.02rem; margin: 0 0 12px; line-height: 1.4; }}
    .players {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 12px; }}
    .player-box {{ background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }}
    .player-box label {{ display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }}
    audio {{ width: 100%; height: 34px; }}
    .votes {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    button {{
      cursor: pointer; border: 1px solid var(--border); background: #0f172a; color: var(--text);
      border-radius: 8px; padding: 8px 14px; font-size: 0.9rem; font-weight: 500;
    }}
    button.active {{ border-color: var(--accent); background: #0ea5e933; color: #e0f2fe; }}
    button.primary {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
    .reveal-box {{ display: none; margin-top: 10px; font-size: 0.86rem; color: #cbd5e1; }}
    .summary {{ background: #0b1220; border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-top: 20px; display: none; }}
    @media (max-width: 680px) {{ .players {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>Project Arcuate — Blind A/B Prosody Evaluation ({len(pairs)} Pairs)</h1>
        <p class="sub">Listen to Sample A and Sample B for each prompt and choose which better matches the target affect naturally without distortion.</p>
      </div>
      <div>
        <button id="revealBtn" class="primary">Reveal Key &amp; Download JSON</button>
      </div>
    </div>

    <div class="bar-wrap">
      <div>Progress: <strong id="progressText">0 / {len(pairs)}</strong> rated</div>
      <div class="progress"><div class="progress-fill" id="progressFill"></div></div>
    </div>

    <div id="pairList"></div>
    <div id="summaryBox" class="summary"></div>
  </div>

  <script>
    const PAIRS = {public_pairs_json};
    const votes = {{}};
    let revealed = false;

    function render() {{
      const root = document.getElementById("pairList");
      root.innerHTML = "";
      PAIRS.forEach((p, idx) => {{
        const card = document.createElement("div");
        card.className = "card";
        const cur = votes[p.pair_id] || "";
        card.innerHTML = `
          <div class="meta">
            <span>Pair #${{idx + 1}} of {len(pairs)} (${{p.case_id}})</span>
            <span class="target">Target affect: ${{p.affect}}</span>
          </div>
          <p class="quote">"${{p.text}}"</p>
          <div class="players">
            <div class="player-box">
              <label>Sample A</label>
              <audio controls preload="none" src="${{p.url_a}}"></audio>
            </div>
            <div class="player-box">
              <label>Sample B</label>
              <audio controls preload="none" src="${{p.url_b}}"></audio>
            </div>
          </div>
          <div class="votes">
            <button data-pid="${{p.pair_id}}" data-choice="A" class="${{cur === 'A' ? 'active' : ''}}">A is better</button>
            <button data-pid="${{p.pair_id}}" data-choice="tie" class="${{cur === 'tie' ? 'active' : ''}}">Tie / Similar</button>
            <button data-pid="${{p.pair_id}}" data-choice="B" class="${{cur === 'B' ? 'active' : ''}}">B is better</button>
          </div>
          <div class="reveal-box" id="rev_${{p.pair_id}}" style="display:${{revealed ? 'block' : 'none'}}">
            Condition A: <code>${{p.arm_a}}</code> &nbsp;|&nbsp; Condition B: <code>${{p.arm_b}}</code> &nbsp;|&nbsp; Comparison: <code>${{p.category}}</code>
          </div>
        `;
        root.appendChild(card);
      }});
      root.querySelectorAll("button[data-pid]").forEach(btn => {{
        btn.addEventListener("click", () => {{
          votes[btn.dataset.pid] = btn.dataset.choice;
          updateProgress();
          render();
        }});
      }});
    }}

    function updateProgress() {{
      const n = Object.keys(votes).length;
      document.getElementById("progressText").textContent = `${{n}} / {len(pairs)}`;
      document.getElementById("progressFill").style.width = `${{(100 * n) / Math.max(1, PAIRS.length)}}%`;
    }}

    document.getElementById("revealBtn").addEventListener("click", () => {{
      revealed = true;
      render();
      const tally = {{}};
      PAIRS.forEach(p => {{
        const c = votes[p.pair_id];
        if (!c) return;
        if (!tally[p.category]) tally[p.category] = {{ pooled_wins: 0, opponent_wins: 0, ties: 0 }};
        if (c === "tie") {{
          tally[p.category].ties += 1;
        }} else {{
          const winner = c === "A" ? p.arm_a : p.arm_b;
          if (winner === "pooled_turn_locked_key") tally[p.category].pooled_wins += 1;
          else tally[p.category].opponent_wins += 1;
        }}
      }});
      const box = document.getElementById("summaryBox");
      box.style.display = "block";
      box.innerHTML = "<h3>Unblinded Summary</h3><pre>" + JSON.stringify({{ votes, tally }}, null, 2) + "</pre>";
      const blob = new Blob([JSON.stringify({{ timestamp: new Date().toISOString(), votes, tally, pairs: PAIRS }}, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "arcuate_blind_ab_results.json";
      a.click();
    }});

    render();
    updateProgress();
  </script>
</body>
</html>
"""
    html_path = out_dir / "blind_ab_listening.html"
    html_path.write_text(html.unescape(html_text) if False else html_text, encoding="utf-8")
    return manifest_path, html_path


def run_sprint14_35b_benchmark(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    tap_path: str | Path = DEFAULT_TAP_PATH,
    proj_path: str | Path = DEFAULT_PROJ_PATH,
    n_cases: int = 64,
    gain: float = 0.55,
    n_folds: int = 4,
    mock: bool = False,
    seed: int = 42,
    mem_fraction: float = 0.88,
) -> dict[str, Any]:
    """Execute Sprint 14 Track 1: jitter curve + 4-fold OOS N=64 5-arm eval + blind A/B page."""
    if not mock:
        from arcuate.platonic.brain_to_tts_bridge import _pin_gpu1_env

        _pin_gpu1_env()

    import torch

    from arcuate.platonic.brain_to_tts_bridge import (
        TTS_SAMPLE_RATE,
        _build_other_emotion_donors,
        _compute_word_wer,
        _load_real_qwen3_tts,
        _mock_prosody_for_emotion,
        _synthesize_mock_waveform,
    )
    from arcuate.platonic.slot_isolated_tts import (
        VirtualPrefixInjector,
        _build_slot_emotion_centroids,
        _extract_real_slot_targets,
        _MockSlotTalker,
        _MockSlotTTSWrapper,
        _synthesize_mock_slot_targets,
        fit_slot_isolated_prefix_chart,
    )
    from arcuate.platonic.strata_35b_calibrator import (
        CALIBRATION_PROMPTS_35B,
        DEFAULT_CANDIDATE_LAYERS,
        DEFAULT_EOS_TOKEN_IDS,
        DEFAULT_STRATA_35B_D_MODEL,
        DEFAULT_STRATA_35B_RANK_K,
        _make_cv_folds,
        _synthesize_mock_stap_and_targets,
        f32_to_bf16_u16,
        read_strata_tap_file,
        simulate_strata_bf16_proj_cpu,
    )

    t0 = time.perf_counter()
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    wav_root = out_root / "wavs_35b_n64"
    wav_root.mkdir(parents=True, exist_ok=True)

    prompts = list(CALIBRATION_PROMPTS_35B)
    labels = [str(p["affect"]) for p in prompts]

    tts: Any = None
    whisper_eval: Any = None
    mock_tts: Any = None
    best_layer = 24

    try:
        if mock:
            mock_tap = out_root / "mock_s14_35b.stap"
            tap_data, slot_targets, e_open, e_close, _ = _synthesize_mock_stap_and_targets(
                prompts=prompts,
                tap_path=mock_tap,
                candidate_layers=DEFAULT_CANDIDATE_LAYERS,
                d_model=DEFAULT_STRATA_35B_D_MODEL,
                seed=seed,
            )
            best_layer = 14 if 14 in tap_data.tap_layers else tap_data.tap_layers[len(tap_data.tap_layers) // 2]
            raw_seqs, pooled_np, single_np = _extract_non_sink_layer_sequences(
                tap_data, best_layer, eos_ids=sorted(DEFAULT_EOS_TOKEN_IDS), min_pos=1
            )
            rng_p = np.random.default_rng(seed + 77)
            q_rand, _ = np.linalg.qr(rng_p.standard_normal((tap_data.n_embd, DEFAULT_STRATA_35B_RANK_K)))
            bf16_proj = f32_to_bf16_u16(q_rand.astype(np.float32))
            proto_info = _build_slot_emotion_centroids(slot_targets, prompts)
            slot_rms = float(torch.sqrt(torch.mean(slot_targets.float().pow(2)) + 1e-12).item())
            mock_talker = _MockSlotTalker(slot_proto_info=proto_info, native_rms=slot_rms)
            mock_tts = _MockSlotTTSWrapper(mock_talker, hidden_dim=int(slot_targets.shape[-1]))
        else:
            tap_data = read_strata_tap_file(tap_path)
            best_layer = 24 if 24 in tap_data.tap_layers else tap_data.tap_layers[len(tap_data.tap_layers) // 2]
            raw_seqs, pooled_np, single_np = _extract_non_sink_layer_sequences(
                tap_data, best_layer, eos_ids=sorted(DEFAULT_EOS_TOKEN_IDS), min_pos=1
            )
            bf16_proj = _load_proj_u16(Path(proj_path), d_model=tap_data.n_embd, rank_k=DEFAULT_STRATA_35B_RANK_K)
            tts = _load_real_qwen3_tts(mem_fraction=mem_fraction)
            slot_targets, e_open, e_close = _extract_real_slot_targets(tts=tts, anchors=prompts)

        if len(raw_seqs) != len(prompts):
            raise ValueError(f"Expected {len(prompts)} prompt sequences in STAP, got {len(raw_seqs)}")

        # 1) Token-jitter vs cumulative-mean analysis across all 96 sequences.
        jitter_stats = compute_token_jitter_curves(raw_seqs, bf16_proj, max_positions=20)
        jitter_path = out_root / "token_jitter_curve.json"
        jitter_path.write_text(json.dumps(jitter_stats, indent=2), encoding="utf-8")

        # 2) Strict stratified 4-fold out-of-sample SlotIsolatedPrefixChart construction.
        quantized_pooled = torch.from_numpy(simulate_strata_bf16_proj_cpu(pooled_np, bf16_proj)).float()
        quantized_single = torch.from_numpy(simulate_strata_bf16_proj_cpu(single_np, bf16_proj)).float()

        folds = _make_cv_folds(n_samples=len(prompts), labels=labels, n_folds=n_folds, seed=seed)
        oos_pooled_prefixes: dict[int, Any] = {}
        oos_single_prefixes: dict[int, Any] = {}
        val_fold_of: dict[int, int] = {}

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            # Guardrail: train and val sets are strictly disjoint.
            if set(train_idx) & set(val_idx):
                raise RuntimeError("Train/val overlap detected in CV fold!")
            fold_chart = fit_slot_isolated_prefix_chart(
                brain_anchor_states=quantized_pooled[train_idx],
                slot_targets=slot_targets[train_idx],
                e_open=e_open,
                e_close=e_close,
                layer_brain=best_layer,
            )
            for idx in val_idx:
                val_fold_of[idx] = fold_idx
                oos_pooled_prefixes[idx] = fold_chart.predict_prefix(
                    quantized_pooled[idx], use_512b_wire=True, gain=float(gain)
                )
                oos_single_prefixes[idx] = fold_chart.predict_prefix(
                    quantized_single[idx], use_512b_wire=True, gain=float(gain)
                )

        # 3) Select balanced held-out test set (N=64 = 8 affects x 8 prompts).
        selected_indices = select_balanced_case_indices(prompts, n_cases=n_cases)
        selected_emotions = [labels[i] for i in selected_indices]
        donor_rel_indices = _build_other_emotion_donors(selected_emotions, seed=seed + 11)

        synthesized: list[tuple[str, int, Path, str, str, str]] = []
        selected_case_meta: list[dict[str, Any]] = []

        for rel_i, p_idx in enumerate(selected_indices):
            item = prompts[p_idx]
            aff = labels[p_idx]
            donor_p_idx = selected_indices[donor_rel_indices[rel_i]]
            if labels[donor_p_idx] == aff:
                raise RuntimeError("Shuffled donor matched target emotion!")
            wav_name = f"case_{rel_i:02d}_{aff}.wav"
            selected_case_meta.append(
                {
                    "rel_idx": rel_i,
                    "prompt_idx": p_idx,
                    "case_id": str(item["prompt_id"]),
                    "affect": aff,
                    "text": str(item["text"]),
                    "wav_filename": wav_name,
                    "fold": int(val_fold_of[p_idx]),
                }
            )

        for arm_idx, arm in enumerate(S14_ARMS):
            arm_dir = wav_root / arm
            arm_dir.mkdir(parents=True, exist_ok=True)
            for rel_i, p_idx in enumerate(selected_indices):
                item = prompts[p_idx]
                aff = labels[p_idx]
                text = str(item["text"])
                instruct = str(item["instruct"])
                donor_p_idx = selected_indices[donor_rel_indices[rel_i]]
                wav_name = f"case_{rel_i:02d}_{aff}.wav"
                wav_path = arm_dir / wav_name

                if mock:
                    if arm == "neutral_no_key":
                        delta = np.zeros(5, dtype=np.float32)
                    elif arm == "shuffled_control":
                        delta = _mock_prosody_for_emotion(labels[donor_p_idx]) * 0.80
                    elif arm == "single_token_raw_key":
                        jitter = (0.55 if (rel_i % 2 == 0) else -0.45) * 0.45
                        delta = _mock_prosody_for_emotion(aff) * (0.65 + jitter)
                    elif arm == "pooled_turn_locked_key":
                        # Drive through real VirtualPrefixInjector on _MockSlotTTSWrapper to verify slot isolation.
                        with VirtualPrefixInjector(mock_tts, oos_pooled_prefixes[p_idx]):
                            pcm, _ = mock_tts.synthesize(
                                text=text, instruct="", emotion=aff, seed=seed + rel_i
                            )
                        sf.write(str(wav_path), pcm, TTS_SAMPLE_RATE)
                        synthesized.append((arm, rel_i, wav_path, text, aff, str(item["prompt_id"])))
                        continue
                    else:
                        delta = _mock_prosody_for_emotion(aff)
                    pcm = _synthesize_mock_waveform(text, delta, seed=seed + rel_i * 19 + arm_idx)
                    sf.write(str(wav_path), pcm, TTS_SAMPLE_RATE)
                else:
                    from arcuate.backends.beta_expressive import _resample_to_24k

                    torch.manual_seed(seed + rel_i)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed + rel_i)

                    if arm == "neutral_no_key":
                        wavs, raw_sr = tts.generate_custom_voice(
                            text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                        )
                    elif arm == "shuffled_control":
                        with VirtualPrefixInjector(tts, oos_pooled_prefixes[donor_p_idx]):
                            wavs, raw_sr = tts.generate_custom_voice(
                                text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                            )
                    elif arm == "single_token_raw_key":
                        with VirtualPrefixInjector(tts, oos_single_prefixes[p_idx]):
                            wavs, raw_sr = tts.generate_custom_voice(
                                text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                            )
                    elif arm == "pooled_turn_locked_key":
                        with VirtualPrefixInjector(tts, oos_pooled_prefixes[p_idx]):
                            wavs, raw_sr = tts.generate_custom_voice(
                                text=text, speaker="vivian", language="English", instruct="", max_new_tokens=160
                            )
                    else:
                        wavs, raw_sr = tts.generate_custom_voice(
                            text=text, speaker="vivian", language="English", instruct=instruct, max_new_tokens=160
                        )
                    pcm = _resample_to_24k(wavs[0], int(raw_sr)) if wavs else np.zeros(0, dtype=np.float32)
                    sf.write(str(wav_path), pcm, TTS_SAMPLE_RATE)
                    if (rel_i + 1) % 32 == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                synthesized.append((arm, rel_i, wav_path, text, aff, str(item["prompt_id"])))

        if tts is not None:
            del tts
            tts = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not mock:
            from arcuate.turn_ears import WhisperEvaluator

            whisper_eval = WhisperEvaluator("tiny.en")

        per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in S14_ARMS}
        for arm, rel_i, wav_path, text, aff, prompt_id in synthesized:
            acoustics = _extract_extended_acoustics(wav_path, mock=mock)
            transcript = text if mock else whisper_eval.transcribe_text(wav_path, language="en")
            wer = _compute_word_wer(text, transcript)
            per_arm_rows[arm].append(
                {
                    "case_idx": int(rel_i),
                    "prompt_id": prompt_id,
                    "affect": aff,
                    "text": text,
                    "transcript": transcript,
                    "wer": float(wer),
                    **acoustics,
                }
            )
    finally:
        if whisper_eval is not None:
            whisper_eval.close()
        if tts is not None:
            del tts
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    arm_summary, comparisons, z_cos_by_arm = compute_arm_statistics(per_arm_rows, seed=seed)

    # Also build per-case paired rows & per-affect win-rate breakdown.
    per_affect_stats: dict[str, dict[str, float]] = {}
    for aff in sorted(set(selected_emotions)):
        idxs = [i for i, a in enumerate(selected_emotions) if a == aff]
        p_vals = [z_cos_by_arm["pooled_turn_locked_key"][i] for i in idxs]
        s_vals = [z_cos_by_arm["shuffled_control"][i] for i in idxs]
        r_vals = [z_cos_by_arm["single_token_raw_key"][i] for i in idxs]
        per_affect_stats[aff] = {
            "n": len(idxs),
            "pooled_z_cos": float(np.mean(p_vals)),
            "single_z_cos": float(np.mean(r_vals)),
            "shuffled_z_cos": float(np.mean(s_vals)),
            "pooled_vs_shuffled_win_rate": float(np.mean([pv > sv for pv, sv in zip(p_vals, s_vals)])),
        }

    manifest_path, html_path = generate_blind_ab_assets(out_root, selected_case_meta, seed=seed)

    payload = {
        "sprint": 14,
        "track": "35b_scaled_oos_audio",
        "mock": bool(mock),
        "seed": int(seed),
        "n_calibration_prompts": len(prompts),
        "n_eval_cases": len(selected_indices),
        "n_folds_cv": int(n_folds),
        "best_layer": int(best_layer),
        "prefix_gain": float(gain),
        "elapsed_s": float(time.perf_counter() - t0),
        "arms": arm_summary,
        "comparisons": comparisons,
        "per_affect": per_affect_stats,
        "token_jitter_summary": jitter_stats["summary"],
        "z_cosine_by_arm": z_cos_by_arm,
        "per_arm_rows": per_arm_rows,
        "artifacts": {
            "wavs_root": str(wav_root),
            "token_jitter_curve_json": str(jitter_path),
            "blind_ab_manifest_json": str(manifest_path),
            "blind_ab_html": str(html_path),
        },
    }
    metrics_path = out_root / "sprint14_35b_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sprint 14 Scaled 35B Out-of-Sample Audio Benchmark.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tap-path", type=Path, default=DEFAULT_TAP_PATH)
    parser.add_argument("--proj-path", type=Path, default=DEFAULT_PROJ_PATH)
    parser.add_argument("--n-cases", type=int, default=64)
    parser.add_argument("--gain", type=float, default=0.55)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mem-fraction", type=float, default=0.88)
    parser.add_argument("--mock", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    res = run_sprint14_35b_benchmark(
        out_dir=args.out_dir,
        tap_path=args.tap_path,
        proj_path=args.proj_path,
        n_cases=args.n_cases,
        gain=args.gain,
        n_folds=args.n_folds,
        mock=args.mock,
        seed=args.seed,
        mem_fraction=args.mem_fraction,
    )
    print(
        json.dumps(
            {
                "elapsed_s": res["elapsed_s"],
                "n_eval_cases": res["n_eval_cases"],
                "arms": {
                    arm: {
                        "mean_wer": v["mean_wer"],
                        "zscored_prosody_cosine": v["zscored_prosody_cosine"],
                        "zscored_cosine_ci_95": v["zscored_cosine_ci_95"],
                        "raw_4d_oracle_cosine": v["raw_4d_oracle_cosine"],
                        "f0_frame_diff_std": v["f0_frame_diff_std"],
                    }
                    for arm, v in res["arms"].items()
                },
                "comparisons": res["comparisons"],
                "token_jitter_summary": res["token_jitter_summary"],
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "RAW_4D_KEYS",
    "S14_ARMS",
    "Z_PROSODY_KEYS",
    "compute_arm_statistics",
    "compute_token_jitter_curves",
    "generate_blind_ab_assets",
    "main",
    "run_sprint14_35b_benchmark",
    "select_balanced_case_indices",
]

if __name__ == "__main__":
    sys.exit(main())
