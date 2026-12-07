"""Verify every numeric & statistical claim in ``paper/main.tex`` against ``results/**/*.json``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any


@dataclass(frozen=True)
class ClaimSpec:
    name: str
    tex_pattern: str
    json_file: str
    json_path: tuple[str, ...]
    expected_scale: float = 1.0
    tol: float = 0.06


def _extract_nested(obj: Any, path: tuple[str, ...]) -> Any:
    cur = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(f"Missing key {key!r} along {path}")
        cur = cur[key]
    return cur


DEFAULT_CLAIMS: tuple[ClaimSpec, ...] = (
    # Sprint 3 B2-Optimal Pareto
    ClaimSpec("B2-Optimal TTFA p50 (ms)", r"(\\textbf\{57\.2\}|57\.2\\,ms)", "results/sprint3/b2_optimal_ifbench25.json", ("overall", "ttfa_ms_p50"), 1.0, 0.05),
    ClaimSpec("B2-Optimal Entity-WER", r"0\.1400", "results/sprint3/b2_optimal_ifbench25.json", ("overall", "entity_wer_mean"), 1.0, 0.002),
    ClaimSpec("B2-Optimal Span-EM (%)", r"56\.0\\%", "results/sprint3/b2_optimal_ifbench25.json", ("overall", "span_em_rate"), 100.0, 0.2),
    ClaimSpec("B2-Optimal RTF", r"0\.438", "results/sprint3/optimal_b2_config.json", ("metrics", "rtf"), 1.0, 0.002),
    # Sprint 4 Woodbury Layer 28
    ClaimSpec("Woodbury L28 solve (ms)", r"68\.11\\,ms", "results/sprint4_platonic/platonic_probe_metrics.json", ("woodbury_layer28", "woodbury_lam10", "solve_ms"), 1.0, 0.05),
    ClaimSpec("Woodbury L28 drift ratio", r"3\.92\\times 10\^\{-2\}", "results/sprint4_platonic/platonic_probe_metrics.json", ("woodbury_layer28", "woodbury_lam10", "bg_drift_ratio"), 100.0, 0.05),
    # Sprint 5 3-way hub
    ClaimSpec("3-way Shm RTT (us)", r"8\.76\\,\\textmu s", "results/sprint5_platonic/hub_3way_metrics.json", ("shm_platonic_key_bench", "rtt_us", "mean"), 1.0, 0.02),
    # Sprint 10 Strata Layer 24 C++ Tap
    ClaimSpec("35B Layer 24 Linear CKA", r"0\.6947", "results/sprint14_paper/layer_sweep_35b.json", ("per_layer_metrics", "24", "linear_cka"), 1.0, 0.001),
    ClaimSpec("35B Layer 24 Pred CKA", r"0\.6759", "results/sprint14_paper/layer_sweep_35b.json", ("per_layer_metrics", "24", "pred_cka"), 1.0, 0.001),
    ClaimSpec("35B Layer 24 Centroid Top-1 (%)", r"84\.58\\%", "results/sprint14_paper/layer_sweep_35b.json", ("per_layer_metrics", "24", "centroid_top1"), 100.0, 0.05),
    ClaimSpec("35B Layer 24 Top-5 (%)", r"93\.33\\%", "results/sprint14_paper/layer_sweep_35b.json", ("per_layer_metrics", "24", "top5"), 100.0, 0.05),
    ClaimSpec("35B Layer 24 Mean Cos", r"0\.9426", "results/sprint14_paper/layer_sweep_35b.json", ("per_layer_metrics", "24", "mean_cosine"), 1.0, 0.001),
    ClaimSpec("Strata Tap RTT (us)", r"4\.12\\,\\textmu s", "results/sprint10_13/sprint10_metrics.json", ("shm_tap_validation", "mean_read_rtt_us"), 1.0, 0.02),
    ClaimSpec("Strata Tap p95 RTT (us)", r"4\.94\\,\\textmu s", "results/sprint10_13/sprint10_metrics.json", ("shm_tap_validation", "p95_read_rtt_us"), 1.0, 0.02),
    ClaimSpec("Strata Tap Chunks/s", r"146\.2\\,tok/s", "results/sprint10_13/sprint10_metrics.json", ("shm_tap_validation", "mean_stream_chunks_per_s"), 1.0, 0.1),
    # Sprint 14 Scaled N=64 OOS 35B Audio
    ClaimSpec("S14 neutral WER", r"0\.0511", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "neutral_no_key", "mean_wer"), 1.0, 0.001),
    ClaimSpec("S14 shuffled WER", r"0\.0366", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "shuffled_control", "mean_wer"), 1.0, 0.001),
    ClaimSpec("S14 shuffled Z-cos", r"0\.3457", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "shuffled_control", "zscored_prosody_cosine"), 1.0, 0.001),
    ClaimSpec("S14 token1 WER", r"0\.0547", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "single_token_raw_key", "mean_wer"), 1.0, 0.001),
    ClaimSpec("S14 token1 Z-cos", r"0\.3253", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "single_token_raw_key", "zscored_prosody_cosine"), 1.0, 0.001),
    ClaimSpec("S14 pooled WER", r"0\.0419", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "pooled_turn_locked_key", "mean_wer"), 1.0, 0.001),
    ClaimSpec("S14 pooled Z-cos", r"0\.3985", "results/sprint14_paper/sprint14_35b_metrics.json", ("arms", "pooled_turn_locked_key", "zscored_prosody_cosine"), 1.0, 0.001),
    ClaimSpec("S14 token jitter mean cos", r"0\.6223", "results/sprint14_paper/token_jitter_curve.json", ("summary", "mean_single_token_cos"), 1.0, 0.001),
    ClaimSpec("S14 token adj cos", r"0\.7017", "results/sprint14_paper/token_jitter_curve.json", ("summary", "mean_adjacent_token_cos"), 1.0, 0.001),
    ClaimSpec("S14 cum cos pos5", r"0\.7947", "results/sprint14_paper/token_jitter_curve.json", ("summary", "cum_mean_cos_at_pos5"), 1.0, 0.001),
    ClaimSpec("S14 cum cos pos10", r"0\.8077", "results/sprint14_paper/token_jitter_curve.json", ("summary", "cum_mean_cos_at_pos10"), 1.0, 0.001),
    ClaimSpec("S14 cum cos pos20", r"0\.8939", "results/sprint14_paper/token_jitter_curve.json", ("summary", "cum_mean_cos_at_pos20"), 1.0, 0.001),
    # Sprint 14 WavLM 5-Class Ear
    ClaimSpec("WavLM ZS Top-1 (%)", r"77\.31\\%", "results/sprint14_paper/wavlm_ear_metrics.json", ("zero_shot", "top1_accuracy"), 100.0, 0.05),
    ClaimSpec("WavLM ZS Neutral Spec (%)", r"95\.83\\%", "results/sprint14_paper/wavlm_ear_metrics.json", ("zero_shot", "neutral_recall_specificity"), 100.0, 0.05),
    ClaimSpec("WavLM ZS False Sad (%)", r"4\.17\\%", "results/sprint14_paper/wavlm_ear_metrics.json", ("zero_shot", "neutral_false_sad_rate"), 100.0, 0.05),
    ClaimSpec("WavLM 3-shot Top-1 (%)", r"83\.33\\%", "results/sprint14_paper/wavlm_ear_metrics.json", ("personal_3shot", "top1_accuracy"), 100.0, 0.05),
    ClaimSpec("WavLM 3-shot Macro F1", r"0\.8275", "results/sprint14_paper/wavlm_ear_metrics.json", ("personal_3shot", "macro_f1"), 1.0, 0.001),
    ClaimSpec("WavLM Mean Ear Lat (ms)", r"14\.41\\,ms", "results/sprint14_paper/wavlm_ear_metrics.json", ("mean_total_ear_ms",), 1.0, 0.05),
)


def audit_paper(
    tex_path: str | Path = "paper/main.tex",
    repo_root: str | Path = ".",
    out_path: str | Path | None = "results/overnight_s15_20/paper_claim_audit.json",
) -> dict[str, Any]:
    root = Path(repo_root)
    tex_text = Path(root / tex_path).read_text(encoding="utf-8")
    loaded_cache: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    n_passed = 0
    n_failed = 0

    for spec in DEFAULT_CLAIMS:
        fpath = root / spec.json_file
        if spec.json_file not in loaded_cache:
            if not fpath.is_file():
                results.append({"name": spec.name, "passed": False, "error": f"Missing {spec.json_file}"})
                n_failed += 1
                continue
            loaded_cache[spec.json_file] = json.loads(fpath.read_text(encoding="utf-8"))

        data = loaded_cache[spec.json_file]
        try:
            raw_val = float(_extract_nested(data, spec.json_path)) * spec.expected_scale
        except Exception as exc:
            results.append({"name": spec.name, "passed": False, "error": str(exc)})
            n_failed += 1
            continue

        m = re.search(spec.tex_pattern, tex_text)
        if not m:
            results.append({"name": spec.name, "passed": False, "error": f"Pattern {spec.tex_pattern!r} not found in TeX"})
            n_failed += 1
            continue

        num_m = re.search(r"[-+]?\d+(?:\.\d+)?", m.group(0))
        tex_val = float(num_m.group(0)) if num_m else float("nan")
        diff = abs(tex_val - raw_val)
        ok = diff <= spec.tol
        if ok:
            n_passed += 1
        else:
            n_failed += 1
        results.append(
            {
                "name": spec.name,
                "passed": ok,
                "tex_value": tex_val,
                "json_value": round(raw_val, 6),
                "abs_diff": round(diff, 6),
                "tol": spec.tol,
                "source": f"{spec.json_file}::{'.'.join(spec.json_path)}",
            }
        )

    # Check Sprint 16 / DFlash-2 / Duet E2E claims if added to paper/main.tex.
    optional_checks: list[tuple[str, str, str, tuple[str, ...], float]] = [
        ("S16 Legacy TTFA", r"53\.83", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "A_legacy_custom_voice", "ttfa_ms_mean"), 0.05),
        ("S16 Upgraded TTFA", r"89\.69", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "B_upgraded_custom_voice", "ttfa_ms_mean"), 0.05),
        ("S16 Upgraded Jump Ratio", r"7\.43", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "B_upgraded_custom_voice", "jump_ratio_mean"), 0.05),
        ("S16 Base Clone WER", r"0\.0511", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "C_qwen3_base_human_clone", "wer_mean"), 0.002),
        ("S16 Base Clone Jump Ratio", r"10\.84", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "C_qwen3_base_human_clone", "jump_ratio_mean"), 0.05),
        ("S16 Base Clone F0 IQR", r"17\.26", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "C_qwen3_base_human_clone", "f0_iqr_hz_mean"), 0.05),
        ("S16 Kokoro RTF", r"0\.124", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "D_kokoro_studio_onnx", "rtf_mean"), 0.005),
        ("S16 Kokoro F0 IQR", r"35\.10", "results/overnight_s15_20/sprint16_voice_shootout.json", ("arms", "D_kokoro_studio_onnx", "f0_iqr_hz_mean"), 0.05),
        ("DFlash-2 Fast tok/s", r"140\.4", "results/overnight_s15_20/dflash2_brain_bench.json", ("fast_mode", "mean_tok_per_s"), 0.5),
        ("DFlash-2 Deep tok/s", r"174\.9", "results/overnight_s15_20/dflash2_brain_bench.json", ("deep_mode", "mean_tok_per_s"), 0.5),
        ("Live DFlash-2 Deep Floor Claim", r"0\.24", "results/overnight_s15_20/duet_stress_report.json", ("checks", "deep_turn", "metrics", "floor_claim_ms"), 0.05),
        ("Live DFlash-2 Barge Flush", r"0\.1553", "results/overnight_s15_20/duet_stress_report.json", ("checks", "spoken_barge_in", "flush_event", "flush_ms"), 0.01),
    ]
    for name, pat, jf, jpath, tol in optional_checks:
        p = root / jf
        if p.is_file() and re.search(pat, tex_text):
            d = json.loads(p.read_text(encoding="utf-8"))
            val = float(_extract_nested(d, jpath))
            num_m = re.search(r"[-+]?\d+(?:\.\d+)?", re.search(pat, tex_text).group(0))  # type: ignore[union-attr]
            tv = float(num_m.group(0))
            ok = abs(tv - val) <= tol
            n_passed += int(ok)
            n_failed += int(not ok)
            results.append({"name": name, "passed": ok, "tex_value": tv, "json_value": round(val, 6), "abs_diff": round(abs(tv - val), 6), "tol": tol, "source": jf})

    report = {
        "tex_path": str(tex_path),
        "n_claims_checked": n_passed + n_failed,
        "n_passed": n_passed,
        "n_failed": n_failed,
        "all_passed": n_failed == 0,
        "claims": results,
    }
    if out_path is not None:
        op = root / out_path
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit numeric claims in paper/main.tex against results JSONs.")
    parser.add_argument("--tex", default="paper/main.tex")
    parser.add_argument("--out", default="results/overnight_s15_20/paper_claim_audit.json")
    args = parser.parse_args()
    rep = audit_paper(tex_path=args.tex, out_path=args.out)
    print(json.dumps({"n_claims_checked": rep["n_claims_checked"], "n_passed": rep["n_passed"], "n_failed": rep["n_failed"], "all_passed": rep["all_passed"]}, indent=2))
    if not rep["all_passed"]:
        for c in rep["claims"]:
            if not c["passed"]:
                print("FAIL:", c)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
