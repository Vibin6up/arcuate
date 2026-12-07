"""Mock E2E, lazy-import, and GPU-1 subprocess-isolation tests for `arcuate.bench.run_sprints10_to_13`."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from arcuate.bench import run_sprints10_to_13 as s1013


def test_lazy_imports_at_module_load() -> None:
    """Importing `run_sprints10_to_13` must not eagerly import `torch` or heavy sprint modules."""
    code = (
        "import sys; "
        "import arcuate.bench.run_sprints10_to_13 as m; "
        "assert 'torch' not in sys.modules; "
        "assert 'arcuate.platonic.strata_35b_calibrator' not in sys.modules; "
        "assert 'arcuate.platonic.whisper_ear_bridge' not in sys.modules; "
        "assert 'arcuate.bimodal_splitter' not in sys.modules; "
        "assert 'arcuate.hermes_audio_daemon' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_resolve_report_path_default_vs_custom(tmp_path: Path) -> None:
    """Verify report placement uses `results/` for default out-dir and `out_dir/` otherwise."""
    assert s1013._resolve_report_path(s1013.DEFAULT_OUT_DIR, "SPRINT10_REPORT.md") == (
        s1013.DEFAULT_REPORT_DIR / "SPRINT10_REPORT.md"
    )
    assert s1013._resolve_report_path(tmp_path, "SPRINT13_FINAL_REPORT.md") == (
        tmp_path / "SPRINT13_FINAL_REPORT.md"
    )


def test_gpu1_env_and_isolated_subprocess_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify GPU-1 env pinning, <100 MiB guard, and isolated subprocess dispatch in real mode."""
    env = s1013._build_child_env()
    for key, expected in (
        ("CUDA_VISIBLE_DEVICES", "1"),
        ("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        ("OMP_NUM_THREADS", "4"),
        ("MKL_NUM_THREADS", "4"),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        ("NO_TORCH_COMPILE", "1"),
        ("PYTHONUNBUFFERED", "1"),
    ):
        assert env[key] == expected

    snaps = iter(
        [
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 14, "host_mem_avail_mib": 26000.0},
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 25950.0},
        ]
    )
    seen_envs: list[dict[str, str]] = []

    def _fake_subproc_run(
        cmd: list[str], env: dict[str, str], check: bool, cwd: str
    ) -> SimpleNamespace:
        del cmd, cwd
        assert check is True
        seen_envs.append(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(s1013, "snapshot_resources", lambda: next(snaps))
    monkeypatch.setattr(s1013.subprocess, "run", _fake_subproc_run)

    tel = s1013._run_child(["python", "-c", "pass"], label="unit_stage")
    assert tel["gpu0_delta_mib"] == 0
    assert tel["after"]["gpu1_used_mib"] == 11
    assert seen_envs[0]["CUDA_VISIBLE_DEVICES"] == "1"
    assert seen_envs[0]["NO_TORCH_COMPILE"] == "1"

    leaked_snaps = iter(
        [
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 14, "host_mem_avail_mib": 26000.0},
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 192, "host_mem_avail_mib": 25000.0},
        ]
    )
    monkeypatch.setattr(s1013, "snapshot_resources", lambda: next(leaked_snaps))
    with pytest.raises(RuntimeError, match="GPU 1 did not return to idle"):
        s1013._run_child(["python", "-c", "pass"], label="leaked_stage")

    out_dir = tmp_path / "real_plan_out"
    dispatched: list[tuple[str, list[str]]] = []

    def _fake_run_child(cmd: list[str], label: str) -> dict[str, Any]:
        dispatched.append((label, list(cmd)))
        step_file = s1013._step_json_path(out_dir, label)
        step_payload: dict[str, Any] = {"step": label, "mock": False}
        if label == "s10_strata_35b_calibration":
            step_payload.update({"optimal_layer": 24, "arms": {}, "shm_tap_validation": {"crc_ok": True}})
        elif label == "s11_whisper_ear_and_overlap":
            step_payload.update(
                {
                    "whisper_ear_eval": {"unseen_speaker_top1_acc": 0.79},
                    "rolling_asr_latency": {"post_eot_latency_ms": 40.0},
                    "overlap_intent_24": {"total_cases": 24, "backchannel_false_cut_rate": 0.0},
                }
            )
        elif label == "s13_e2e_ab_benchmark":
            step_payload.update(
                {
                    "arms": {"chained_baseline": {}, "platonic_lossless": {}},
                    "ab_comparison": {},
                    "bimodal_splitter": {},
                    "pcm_resampling": {},
                    "sleep_consolidation": {"domain_terms": list(s1013.S13_DOMAIN_TERMS)},
                }
            )
        s1013._write_json(step_file, step_payload)
        return {"stage": label, "elapsed_s": 0.1, "gpu0_delta_mib": 0}

    monkeypatch.setattr(s1013, "_run_child", _fake_run_child)
    monkeypatch.setattr(
        s1013,
        "snapshot_resources",
        lambda: {"gpu0_used_mib": 23571, "gpu1_used_mib": 12, "host_mem_avail_mib": 26000.0},
    )

    rc = s1013.main(["--sprint", "all", "--out-dir", str(out_dir)])
    assert rc == 0

    expected_steps = [
        "s10_strata_35b_calibration",
        "s11_whisper_ear_and_overlap",
        "s13_e2e_ab_benchmark",
    ]
    assert [label for label, _ in dispatched] == expected_steps
    for label, cmd in dispatched:
        assert "--step" in cmd
        assert cmd[cmd.index("--step") + 1] == label
        assert "--mock" not in cmd


def test_sprints10_to_13_all_mock_end_to_end(tmp_path: Path) -> None:
    """Run `--sprint all --mock` into `tmp_path` and verify all JSONs, artifacts, and reports."""
    out_dir = tmp_path / "sprint10_13_mock"
    tap_file = tmp_path / "harvested_35b_taps.stap"

    rc = s1013.main(
        [
            "--sprint",
            "all",
            "--mock",
            "--out-dir",
            str(out_dir),
            "--tap-file",
            str(tap_file),
            "--strata-url",
            "http://127.0.0.1:8010",
            "--live-url",
            "http://127.0.0.1:8020",
            "--seed",
            "42",
        ]
    )
    assert rc == 0

    # 1. Verify all 3 JSON metric files exist and share expected base telemetry.
    docs: dict[str, dict[str, Any]] = {}
    for fname in ("sprint10_metrics.json", "sprint11_metrics.json", "sprint13_metrics.json"):
        jpath = out_dir / fname
        assert jpath.is_file(), f"Missing JSON artifact: {jpath}"
        docs[fname] = json.loads(jpath.read_text(encoding="utf-8"))
        assert docs[fname]["mock"] is True
        assert docs[fname]["seed"] == 42

    # Sprint 10 checks
    s10 = docs["sprint10_metrics.json"]
    assert s10["sprint"] == 10
    assert isinstance(s10["optimal_layer"], int)
    assert tap_file.is_file()
    proj_path = out_dir / "strata_35b_proj_2048x256.bf16.bin"
    assert proj_path.is_file()
    assert proj_path.stat().st_size == 2048 * 256 * 2
    assert (out_dir / "slot_prefix_chart_35b.pt").is_file()
    assert (out_dir / "nullspace_stress_35b.pt").is_file()
    assert s10["shm_tap_validation"]["crc_ok"] is True
    for arm in ("neutral_no_key", "shuffled_control", "slot_35b_live_key", "oracle_instruct"):
        assert arm in s10["arms"]
        assert s10["arms"][arm]["n_cases"] > 0

    # Sprint 11 checks
    s11 = docs["sprint11_metrics.json"]
    assert s11["sprint"] == 11
    assert (out_dir / "whisper_ear_chart.pt").is_file()
    assert s11["train_speakers"] == ["vivian", "ryan", "serena"]
    assert s11["test_speakers"] == ["aiden", "dylan"]
    assert float(s11["whisper_ear_eval"]["sprint7_fft_baseline_acc"]) == pytest.approx(0.4583, abs=1e-3)
    assert float(s11["whisper_ear_eval"]["unseen_speaker_top1_acc"]) > 0.4583
    assert float(s11["whisper_ear_eval"]["personal_calibrated_top1_acc"]) >= float(
        s11["whisper_ear_eval"]["unseen_speaker_top1_acc"]
    )
    assert float(s11["rolling_asr_latency"]["rolling_window_ms"]) == 250.0
    assert float(s11["rolling_asr_latency"]["legacy_post_eot_latency_ms"]) == 1500.0
    assert float(s11["rolling_asr_latency"]["post_eot_latency_ms"]) < 250.0
    ov = s11["overlap_intent_24"]
    assert ov["total_cases"] == 24
    assert ov["backchannel_cases"] == 8
    assert ov["hard_stop_cases"] == 8
    assert ov["mid_turn_steer_cases"] == 8
    assert float(ov["backchannel_false_cut_rate"]) == 0.0
    assert float(ov["overall_accuracy"]) >= 0.9

    # Sprint 13 checks
    s13 = docs["sprint13_metrics.json"]
    assert s13["sprint"] == 13
    assert "chained_baseline" in s13["arms"]
    assert "platonic_lossless" in s13["arms"]
    assert s13["ab_comparison"]["ttfa_speedup_ms"] > 0.0
    assert s13["ab_comparison"]["hard_stop_under_15ms"] is True
    assert s13["ab_comparison"]["tool_preface_under_250ms"] is True
    assert float(s13["ab_comparison"]["backchannel_false_cut_rate"]) == 0.0
    assert float(s13["bimodal_splitter"]["artifact_extraction_acc"]) == pytest.approx(1.0)
    assert float(s13["bimodal_splitter"]["spoken_leakage_rate"]) == 0.0
    assert s13["pcm_resampling"]["roundtrip_ok"] is True
    assert s13["sleep_consolidation"]["domain_terms"] == ["6upLabs", "Strata", "Hermes", "Arcuate"]
    assert s13["sleep_consolidation"]["n_episodes"] == 4
    assert float(s13["sleep_consolidation"]["edit_reduction"]) > 0.0

    # 2. Verify all 3 Markdown reports exist in out_dir with expected headings & domain terms.
    expected_reports = (
        ("SPRINT10_REPORT.md", "Sprint 10 Strata 35B Calibration Report"),
        ("SPRINT11_REPORT.md", "Sprint 11 Whisper-Ear & 3-Way Overlap Report"),
        ("SPRINT13_FINAL_REPORT.md", "Sprint 13 E2E A/B & Wake-Sleep Final Report"),
    )
    for rname, expected_heading in expected_reports:
        rpath = out_dir / rname
        assert rpath.is_file(), f"Missing Markdown report: {rpath}"
        content = rpath.read_text(encoding="utf-8")
        assert expected_heading in content

    s13_report = (out_dir / "SPRINT13_FINAL_REPORT.md").read_text(encoding="utf-8")
    for term in ("6upLabs", "Strata", "Hermes", "Arcuate"):
        assert term in s13_report


def test_single_sprint_flags_mock(tmp_path: Path) -> None:
    """Verify `--sprint 10`, `--sprint 11`, and `--sprint 13` execute independently."""
    for sprint_id, expected_json in (
        ("10", "sprint10_metrics.json"),
        ("11", "sprint11_metrics.json"),
        ("13", "sprint13_metrics.json"),
    ):
        sub_out = tmp_path / f"only_{sprint_id}"
        tap_file = sub_out / "taps.stap"
        assert (
            s1013.main(
                [
                    "--sprint",
                    sprint_id,
                    "--mock",
                    "--out-dir",
                    str(sub_out),
                    "--tap-file",
                    str(tap_file),
                ]
            )
            == 0
        )
        assert (sub_out / expected_json).is_file()
