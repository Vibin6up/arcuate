"""CPU end-to-end mock & isolation tests for `arcuate.bench.run_sprint5_platonic`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from arcuate.bench import run_sprint5_platonic as s5


def test_gpu1_env_and_subprocess_guard_enforces_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify GPU-1 env pinning, 3-subprocess dispatch for real `--stage all`, and <100 MiB guard."""
    env = s5._build_child_env()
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

    # Verify _run_child succeeds when GPU 1 < 100 MiB and GPU 0 delta is 0.
    snaps = iter(
        [
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 14, "host_mem_avail_mib": 26000.0},
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 25950.0},
        ]
    )
    seen_envs: list[dict[str, str]] = []

    def _fake_subproc_run(cmd: list[str], env: dict[str, str], check: bool, cwd: str) -> SimpleNamespace:
        del cmd, cwd
        assert check is True
        seen_envs.append(env)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(s5, "snapshot_resources", lambda: next(snaps))
    monkeypatch.setattr(s5.subprocess, "run", _fake_subproc_run)

    tel = s5._run_child(["python", "-c", "pass"], label="unit_stage")
    assert tel["gpu0_delta_mib"] == 0
    assert tel["after"]["gpu1_used_mib"] == 11
    assert seen_envs[0]["CUDA_VISIBLE_DEVICES"] == "1"
    assert seen_envs[0]["NO_TORCH_COMPILE"] == "1"

    # Verify _run_child raises if GPU 1 remains >= 100 MiB.
    leaked_snaps = iter(
        [
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 14, "host_mem_avail_mib": 26000.0},
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 256, "host_mem_avail_mib": 25000.0},
        ]
    )
    monkeypatch.setattr(s5, "snapshot_resources", lambda: next(leaked_snaps))
    with pytest.raises(RuntimeError, match="GPU 1 did not return to idle"):
        s5._run_child(["python", "-c", "pass"], label="leaked_stage")

    # Verify real `--stage all` dispatches 3 isolated child stages before Stage 4 & report.
    dispatched: list[str] = []

    def _fake_run_child(cmd: list[str], label: str) -> dict[str, Any]:
        del cmd
        dispatched.append(label)
        return {"stage": label}

    monkeypatch.setattr(s5, "_run_child", _fake_run_child)
    monkeypatch.setattr(s5, "run_stage4_hub_eval", lambda **kw: dispatched.append("stage4_hub_eval") or {})
    monkeypatch.setattr(
        s5,
        "generate_sprint5_report",
        lambda **kw: dispatched.append("report") or (tmp_path / "SPRINT5_REPORT.md"),
    )

    rc = s5.main(["--stage", "all", "--out-dir", str(tmp_path)])
    assert rc == 0
    assert dispatched == [
        "stage1_brain_extract",
        "stage2_brain_to_tts",
        "stage3_woodbury_imprint",
        "stage4_hub_eval",
        "report",
    ]


def test_sprint5_all_mock_end_to_end(tmp_path: Path) -> None:
    """Run `--stage all --mock` end-to-end into `tmp_path` and verify all artifacts & report."""
    out_dir = tmp_path / "sprint5_out"
    rc = s5.main(["--stage", "all", "--mock", "--out-dir", str(out_dir)])
    assert rc == 0

    # 1. Verify .pt state & imprint artifacts.
    brain_pt = out_dir / "brain_qwen3_states.pt"
    tts_pt = out_dir / "tts_anchor_states.pt"
    imprint_pt = out_dir / "duetaspan_woodbury_imprint.pt"
    alpha_pt = out_dir / "alpha_sprint5_states.pt"
    for p in (brain_pt, tts_pt, imprint_pt, alpha_pt):
        assert p.is_file(), f"Missing artifact: {p}"

    brain_data = torch.load(brain_pt, map_location="cpu", weights_only=False)
    tts_data = torch.load(tts_pt, map_location="cpu", weights_only=False)
    alpha_data = torch.load(alpha_pt, map_location="cpu", weights_only=False)
    imprint_data = torch.load(imprint_pt, map_location="cpu", weights_only=False)

    assert tuple(brain_data["anchor_states"].shape) == (120, 28, 2048)
    assert tuple(tts_data["tts_anchor_states"].shape) == (120, 24, 2048)
    assert tuple(alpha_data["sink_states"].shape) == (120, 32, 4096)
    assert sorted(int(k) for k in imprint_data["layers"].keys()) == [12, 16, 20, 24, 28]

    # 2. Verify Stage 2 metrics JSON and 96 WAVs.
    b2t_json = out_dir / "brain_to_tts_metrics.json"
    assert b2t_json.is_file()
    b2t_doc = json.loads(b2t_json.read_text(encoding="utf-8"))
    assert b2t_doc["mock"] is True
    assert b2t_doc["n_wavs_written"] == 96
    assert len(b2t_doc["arms"]) == 6
    b2t_wavs = sorted((out_dir / "wavs_brain_to_tts").rglob("*.wav"))
    assert len(b2t_wavs) == 96

    # 3. Verify Stage 3 metrics JSON and Woodbury WAVs.
    wb_json = out_dir / "woodbury_ifbench10.json"
    assert wb_json.is_file()
    wb_doc = json.loads(wb_json.read_text(encoding="utf-8"))
    assert wb_doc["mock"] is True
    assert len(wb_doc["case_ids"]) == 10
    assert wb_doc["woodbury_layers"] == [12, 16, 20, 24, 28]
    assert wb_doc["stability_check"]["selected_scale"] in (1.0, 0.5)
    assert set(wb_doc["arms"].keys()) == {"A1_Woodbury", "A1_Woodbury_OS_MAPS"}
    for arm_id in ("A1_Woodbury", "A1_Woodbury_OS_MAPS"):
        assert wb_doc["arms"][arm_id]["overall"]["count"] == 10
        arm_wavs = sorted((out_dir / "wavs_woodbury" / arm_id).glob("*.wav"))
        assert len(arm_wavs) == 10
    sanity_wavs = sorted((out_dir / "wavs_woodbury" / "_sanity").glob("*.wav"))
    assert len(sanity_wavs) == 4  # 2 prompts x 2 scales

    # 4. Verify Stage 4 3-Way Hub JSON & ShmAvatarBus 512-byte key benchmark.
    hub_json = out_dir / "hub_3way_metrics.json"
    assert hub_json.is_file()
    hub_doc = json.loads(hub_json.read_text(encoding="utf-8"))
    assert hub_doc["split"]["n_train"] == 90
    assert hub_doc["split"]["n_test"] == 30
    assert hub_doc["modalities"]["qwen3_brain"]["shape"] == [120, 2048]
    assert hub_doc["modalities"]["qwen3_tts"]["shape"] == [120, 2048]
    assert hub_doc["modalities"]["duetaspan"]["shape"] == [120, 4096]
    assert len(hub_doc["mesh_eval"]["per_pair"]) == 6
    assert hub_doc["shm_platonic_key_bench"]["payload_bytes"] == 512
    assert hub_doc["shm_platonic_key_bench"]["rtt_us"]["count"] == s5.SHM_LATENCY_ITERS

    # 5. Verify SPRINT5_REPORT.md sections and tables.
    report_path = out_dir / "SPRINT5_REPORT.md"
    assert report_path.is_file()
    report_text = report_path.read_text(encoding="utf-8")
    for required_heading in (
        "# Project Arcuate — Sprint 5 Platonic Neuralese, Woodbury Imprinting & 3-Way Hub Report",
        "## 1. Stage 1 — Qwen3-1.7B Brain Latent Tap",
        "## 2. Stage 2 — Brain-to-TTS Semantic & Affective Bridge (`6` Arms)",
        "## 3. Stage 3 — DuetaSpan-7B Multi-Layer Factored Woodbury Imprint & `IF-Bench v1.1` (10 Cases)",
        "### Sprint 3 vs. Sprint 5 (`10` Cases: `emotion_directives` + `numeric_dates`)",
        "## 4. Stage 4 — 3-Way Canonical 512-D Platonic Hub & `ShmAvatarBus` `512`-Byte Key",
    ):
        assert required_heading in report_text
    assert "`rotated_brain_key`" in report_text
    assert "Sprint 5 `A1_Woodbury`" in report_text
    assert "Sprint 5 `A1_Woodbury_OS_MAPS`" in report_text
    assert "`qwen3_brain->duetaspan`" in report_text


def test_sprint5_stage_by_stage_mock_cli(tmp_path: Path) -> None:
    """Verify each individual CLI `--stage` executes cleanly in sequence in `--mock` mode."""
    out_dir = tmp_path / "staged"
    report_path = tmp_path / "CUSTOM_SPRINT5.md"
    for stage in ("brain_extract", "brain_to_tts", "woodbury_imprint", "hub_eval"):
        rc = s5.main(["--stage", stage, "--mock", "--out-dir", str(out_dir)])
        assert rc == 0
    rc_rep = s5.main(
        ["--stage", "report", "--mock", "--out-dir", str(out_dir), "--report-path", str(report_path)]
    )
    assert rc_rep == 0
    assert report_path.is_file()
    assert "Stage 4 — 3-Way Canonical 512-D Platonic Hub" in report_path.read_text(encoding="utf-8")
