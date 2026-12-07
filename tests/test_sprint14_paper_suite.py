"""Unit & offline integration tests for Sprint 14 Research & Paper Suite (Track 1, 2, 3)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import soundfile as sf

import arcuate.live_server as live_server_mod
from arcuate.platonic.sprint14_35b_benchmark import (
    compute_arm_statistics,
    run_sprint14_35b_benchmark,
)
from arcuate.platonic.wavlm_ear_bridge import (
    WAVLM_AFFECT_LABELS,
    WavLMEarChart,
    load_wavlm_ear_chart,
    run_wavlm_ear_bridge,
    save_wavlm_ear_chart,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "paper") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "paper"))
import validate_latex  # noqa: E402


def test_track1_35b_benchmark_mock_cv_and_blind_ui(tmp_path: Path) -> None:
    res = run_sprint14_35b_benchmark(out_dir=tmp_path, n_cases=16, mock=True, seed=42)
    assert res["n_eval_cases"] == 16
    assert res["n_folds_cv"] == 4
    assert "pooled_turn_locked_key" in res["arms"]
    assert "single_token_raw_key" in res["arms"]
    assert "shuffled_control" in res["arms"]

    pooled_z = res["arms"]["pooled_turn_locked_key"]["zscored_prosody_cosine"]
    shuf_z = res["arms"]["shuffled_control"]["zscored_prosody_cosine"]
    assert pooled_z > shuf_z + 0.30

    cmp_shuf = res["comparisons"]["pooled_vs_shuffled_zscored"]
    assert cmp_shuf["n"] == 16
    assert cmp_shuf["wilcoxon_p"] < 0.05
    assert len(cmp_shuf["diff_ci_95"]) == 2

    html_path = tmp_path / "blind_ab_listening.html"
    manifest_path = tmp_path / "blind_ab_manifest.json"
    jitter_path = tmp_path / "token_jitter_curve.json"
    assert html_path.is_file() and html_path.stat().st_size > 1000
    assert manifest_path.is_file()
    assert jitter_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["n_pairs"] >= 16


def test_compute_arm_statistics_wilcoxon_and_ci() -> None:
    n = 12
    neutral = [
        {
            "wer": 0.0,
            "f0_mean_hz": 200.0,
            "f0_iqr_hz": 40.0,
            "rms_db": -22.0,
            "spectral_centroid_hz": 2200.0,
            "voiced_ratio": 0.70,
            "duration_s": 2.0,
            "f0_frame_diff_std": 0.2,
        }
        for _ in range(n)
    ]
    oracle = [
        {
            "wer": 0.0,
            "f0_mean_hz": 240.0 if i % 2 == 0 else 160.0,
            "f0_iqr_hz": 75.0 if i % 2 == 0 else 25.0,
            "rms_db": -18.0 if i % 2 == 0 else -26.0,
            "spectral_centroid_hz": 2600.0 if i % 2 == 0 else 1800.0,
            "voiced_ratio": 0.85 if i % 2 == 0 else 0.55,
            "duration_s": 1.6 if i % 2 == 0 else 2.5,
            "f0_frame_diff_std": 0.3,
        }
        for i in range(n)
    ]
    pooled = [
        {
            **oracle[i],
            "f0_mean_hz": 0.8 * oracle[i]["f0_mean_hz"] + 0.2 * neutral[i]["f0_mean_hz"],
            "rms_db": 0.8 * oracle[i]["rms_db"] + 0.2 * neutral[i]["rms_db"],
        }
        for i in range(n)
    ]
    shuffled = [
        {
            **oracle[(i + 1) % n],
        }
        for i in range(n)
    ]
    rows = {
        "neutral_no_key": neutral,
        "oracle_instruct": oracle,
        "pooled_turn_locked_key": pooled,
        "single_token_raw_key": pooled,
        "shuffled_control": shuffled,
    }
    summary, comps, _ = compute_arm_statistics(rows, seed=7)
    assert summary["pooled_turn_locked_key"]["zscored_prosody_cosine"] > 0.90
    assert summary["shuffled_control"]["zscored_prosody_cosine"] < 0.0
    assert comps["pooled_vs_shuffled_zscored"]["wilcoxon_p"] < 0.01


def test_track2_wavlm_ear_bridge_mock_5class_and_crc32(tmp_path: Path) -> None:
    res = run_wavlm_ear_bridge(out_dir=tmp_path, mock=True, seed=42)
    assert res["affect_labels"] == list(WAVLM_AFFECT_LABELS)
    assert set(res["train_actors"]).isdisjoint(set(res["test_actors"]))
    assert res["wire_packet_bytes"] == 512
    assert res["crc32_pass_rate"] == 1.0
    assert res["zero_shot"]["top1_accuracy"] >= 0.80
    assert res["zero_shot"]["neutral_recall_specificity"] >= 0.80
    assert res["zero_shot"]["neutral_false_sad_rate"] <= 0.10
    assert res["personal_3shot"]["top1_accuracy"] >= res["shuffled_control"]["top1_accuracy"]

    chart_path = tmp_path / "wavlm_ear_chart_5class.pt"
    assert chart_path.is_file()
    chart: WavLMEarChart = load_wavlm_ear_chart(chart_path)
    save_copy = save_wavlm_ear_chart(chart, tmp_path / "copy.pt")
    chart2 = load_wavlm_ear_chart(save_copy)
    vec = np.zeros(chart2.feat_dim, dtype=np.float32)
    pkt, crc = chart2.encode_packet_bytes(vec)
    assert len(pkt) == 512
    pred, conf, probs = chart2.decode_affect_from_packet_bytes(pkt, expected_crc32=crc)
    assert pred in WAVLM_AFFECT_LABELS
    assert 0.0 <= conf <= 1.0
    assert abs(sum(probs.values()) - 1.0) < 1e-4


def test_live_server_blind_eval_routes_and_traversal_guard(tmp_path: Path) -> None:
    blind_dir = tmp_path / "sprint14_paper"
    wav_dir = blind_dir / "wavs_35b_n64" / "pooled_turn_locked_key"
    wav_dir.mkdir(parents=True, exist_ok=True)
    html_file = blind_dir / "blind_ab_listening.html"
    html_file.write_text("<html><body>Blind Eval UI</body></html>", encoding="utf-8")
    wav_file = wav_dir / "case_00_warm.wav"
    sf.write(str(wav_file), np.zeros(2400, dtype=np.float32), 24000)

    async def _run() -> None:
        with patch.object(live_server_mod, "DEFAULT_BLIND_EVAL_DIR", blind_dir):
            app = live_server_mod.create_app(mock=True, platonic_bridge=False)
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/blind-eval")
                assert resp.status == 200
                assert "Blind Eval UI" in await resp.text()

                ok_wav = await client.get("/blind-eval/wavs/pooled_turn_locked_key/case_00_warm.wav")
                assert ok_wav.status == 200

                bad_arm = await client.get("/blind-eval/wavs/invalid_arm/case_00_warm.wav")
                assert bad_arm.status == 400

                bad_trav = await client.get("/blind-eval/wavs/pooled_turn_locked_key/..secret.wav")
                assert bad_trav.status == 400

                miss_wav = await client.get("/blind-eval/wavs/pooled_turn_locked_key/missing.wav")
                assert miss_wav.status == 404

    asyncio.run(_run())


def test_paper_figures_and_latex_validation() -> None:
    tex_path = REPO_ROOT / "paper" / "main.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"
    fig_dir = REPO_ROOT / "paper" / "figures"

    expected_stems = (
        "fig1_system_architecture",
        "fig2_pareto_and_woodbury",
        "fig3_platonic_hub_and_layer_sweep",
        "fig4_35b_scaled_audio_eval",
        "fig5_ear_to_brain_comparison",
        "fig6_live_e2e_latency_breakdown",
    )
    for stem in expected_stems:
        pdf_p = fig_dir / f"{stem}.pdf"
        png_p = fig_dir / f"{stem}.png"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 5000, f"Missing/empty figure {pdf_p}"
        assert png_p.is_file() and png_p.stat().st_size > 10000, f"Missing/empty figure {png_p}"

    errs = validate_latex.validate_manuscript(tex_path, bib_path)
    assert errs == [], f"LaTeX validation errors: {errs}"
