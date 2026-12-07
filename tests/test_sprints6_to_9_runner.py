"""Mock E2E and GPU-1 subprocess-isolation tests for `arcuate.bench.run_sprints6_to_9`."""

from __future__ import annotations

import json
from pathlib import Path
import socket
from types import SimpleNamespace
from typing import Any

import pytest

from arcuate.bench import run_sprints6_to_9 as s69


def _pick_free_port() -> int:
    """Bind an ephemeral localhost TCP port and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_resolve_report_path_default_vs_custom(tmp_path: Path) -> None:
    """Verify report placement uses `results/` for default out-dir and `out_dir/` otherwise."""
    assert s69._resolve_report_path(s69.DEFAULT_OUT_DIR, "SPRINT6_REPORT.md") == (
        s69.DEFAULT_REPORT_DIR / "SPRINT6_REPORT.md"
    )
    assert s69._resolve_report_path(tmp_path, "SPRINT9_FINAL_REPORT.md") == (
        tmp_path / "SPRINT9_FINAL_REPORT.md"
    )


def test_gpu1_env_and_100pct_isolated_subprocess_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify GPU-1 env pinning, <100 MiB guard, and 100% isolated subprocess dispatch in real mode."""
    env = s69._build_child_env()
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

    # Verify _run_child succeeds when GPU 1 < 100 MiB before & after and GPU 0 delta is 0.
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

    monkeypatch.setattr(s69, "snapshot_resources", lambda: next(snaps))
    monkeypatch.setattr(s69.subprocess, "run", _fake_subproc_run)

    tel = s69._run_child(["python", "-c", "pass"], label="unit_stage")
    assert tel["gpu0_delta_mib"] == 0
    assert tel["after"]["gpu1_used_mib"] == 11
    assert seen_envs[0]["CUDA_VISIBLE_DEVICES"] == "1"
    assert seen_envs[0]["NO_TORCH_COMPILE"] == "1"

    # Verify _run_child raises if GPU 1 remains >= 100 MiB post-step.
    leaked_snaps = iter(
        [
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 14, "host_mem_avail_mib": 26000.0},
            {"gpu0_used_mib": 23571, "gpu1_used_mib": 192, "host_mem_avail_mib": 25000.0},
        ]
    )
    monkeypatch.setattr(s69, "snapshot_resources", lambda: next(leaked_snaps))
    with pytest.raises(RuntimeError, match="GPU 1 did not return to idle"):
        s69._run_child(["python", "-c", "pass"], label="leaked_stage")

    # Verify real `--sprint all` dispatches 100% of heavy GPU-1 steps via `_run_child` sequentially.
    out_dir = tmp_path / "real_plan_out"
    dispatched: list[tuple[str, list[str]]] = []

    def _fake_run_child(cmd: list[str], label: str) -> dict[str, Any]:
        dispatched.append((label, list(cmd)))
        step_file = s69._step_json_path(out_dir, label)
        step_payload: dict[str, Any] = {"step": label, "mock": False}
        if label == "s9_live_e2e":
            step_payload.update(
                {
                    "server_url": "http://127.0.0.1:8020",
                    "platonic_tap_crc_ok": True,
                    "turns": [],
                }
            )
        s69._write_json(step_file, step_payload)
        return {"stage": label, "elapsed_s": 0.1, "gpu0_delta_mib": 0}

    monkeypatch.setattr(s69, "_run_child", _fake_run_child)
    monkeypatch.setattr(
        s69,
        "snapshot_resources",
        lambda: {"gpu0_used_mib": 23571, "gpu1_used_mib": 12, "host_mem_avail_mib": 26000.0},
    )
    monkeypatch.setattr(
        s69,
        "_run_s9_ring_benchmark",
        lambda n_frames=1000, seed=42: {
            "n_frames": float(n_frames),
            "mean_us": 3.0,
            "p50_us": 2.8,
            "p95_us": 4.5,
            "crc_pass_rate": 1.0,
            "crc_ok": True,
        },
    )

    rc = s69.main(["--sprint", "all", "--out-dir", str(out_dir)])
    assert rc == 0

    expected_steps = [
        "s6_slot_isolated",
        "s6_word_stress",
        "s7_ear_to_brain",
        "s8_trajectory",
        "s9_sleep_consolidator",
        "s9_live_e2e",
    ]
    assert [label for label, _ in dispatched] == expected_steps
    for label, cmd in dispatched:
        assert "--step" in cmd
        assert cmd[cmd.index("--step") + 1] == label
        assert "--mock" not in cmd

    # Verify live_server v2 command construction includes --platonic-bridge, --ear-chart, --slot-chart.
    v2_cmd = s69.build_live_server_v2_cmd(
        host="127.0.0.1",
        port=8020,
        config_path=s69.DEFAULT_B2_CONFIG_PATH,
        strata_url=s69.DEFAULT_STRATA_URL,
        ear_chart_path=out_dir / "ear_to_brain_chart.pt",
        slot_chart_path=out_dir / "slot_prefix_chart.pt",
        mock=False,
    )
    assert "arcuate.live_server" in v2_cmd
    assert "--platonic-bridge" in v2_cmd
    assert "--ear-chart" in v2_cmd
    assert "--slot-chart" in v2_cmd
    assert "--mock" not in v2_cmd


def test_sprints6_to_9_all_mock_end_to_end(tmp_path: Path) -> None:
    """Run `--sprint all --mock` into `tmp_path` and verify all 4 JSONs + all 4 reports."""
    out_dir = tmp_path / "sprint6_9_mock"
    port = _pick_free_port()

    rc = s69.main(
        [
            "--sprint",
            "all",
            "--mock",
            "--out-dir",
            str(out_dir),
            "--seed",
            "42",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
    )
    assert rc == 0

    # 1. Verify all 4 JSON metric files exist.
    expected_jsons = (
        "sprint6_metrics.json",
        "sprint7_metrics.json",
        "sprint8_metrics.json",
        "sprint9_metrics.json",
    )
    docs: dict[str, dict[str, Any]] = {}
    for fname in expected_jsons:
        jpath = out_dir / fname
        assert jpath.is_file(), f"Missing JSON artifact: {jpath}"
        docs[fname] = json.loads(jpath.read_text(encoding="utf-8"))
        assert docs[fname]["mock"] is True

    # Sprint 6 checks
    s6 = docs["sprint6_metrics.json"]
    assert s6["sprint"] == 6
    assert isinstance(s6["slot_isolated_tts"], dict) and s6["slot_isolated_tts"]
    assert isinstance(s6["nullspace_word_stress"], dict) and s6["nullspace_word_stress"]
    assert (out_dir / "slot_prefix_chart.pt").is_file()

    # Sprint 7 checks
    s7 = docs["sprint7_metrics.json"]
    assert s7["sprint"] == 7
    assert isinstance(s7["ear_to_brain_bridge"], dict) and s7["ear_to_brain_bridge"]
    assert (out_dir / "ear_to_brain_chart.pt").is_file()

    # Sprint 8 checks
    s8 = docs["sprint8_metrics.json"]
    assert s8["sprint"] == 8
    assert isinstance(s8["streaming_trajectory"], dict) and s8["streaming_trajectory"]

    # Sprint 9 checks
    s9 = docs["sprint9_metrics.json"]
    assert s9["sprint"] == 9
    ring = s9["platonic_tap_ring_bench"]
    assert int(ring["n_frames"]) == 1000
    assert ring["crc_ok"] is True
    assert float(ring.get("crc_pass_rate", 1.0)) == pytest.approx(1.0)

    sleep = s9["wake_sleep_woodbury"]
    assert int(sleep["n_cycles"]) == 3

    live = s9["live_e2e"]
    assert live["platonic_tap_crc_ok"] is True
    assert live["platonic_tap"]["crc_ok"] is True
    assert "--platonic-bridge" in live["command"]
    assert "--mock" in live["command"]
    assert len(live["turns"]) == 4

    t1, t2, t3, t4 = live["turns"]
    assert t1["turn_name"] == "turn_1_mic_16k_eot_platonic_ear"
    assert t1["platonic_ear_triggered"] is True
    assert t1["asr_texts"]
    assert t1["audio_frames"] > 0
    assert t1["cancelled"] is False

    assert t2["turn_name"] == "turn_2_fast_direct"
    assert t2["thinking"] is False
    assert t2["audio_frames"] > 0
    assert t2["cancelled"] is False

    assert t3["turn_name"] == "turn_3_complex_thinking"
    assert t3["thinking"] is True
    assert "preface" in t3["brain_tags"]
    assert "think" in t3["brain_tags"]
    assert t3["audio_frames"] > 0
    assert t3["cancelled"] is False

    assert t4["turn_name"] == "turn_4_barge_in_flush"
    assert t4["barge_sent"] is True
    assert float(t4["server_flush_ms"]) < 15.0
    assert t4["barge_avatar_state"] == "BARGE_IN_INTERRUPTED"
    assert t4["cancelled"] is True

    # 2. Verify all 4 Markdown reports exist in out_dir with expected headings.
    expected_reports = (
        ("SPRINT6_REPORT.md", "Sprint 6 Slot-Isolated TTS & Null-Space Word Stress Report"),
        ("SPRINT7_REPORT.md", "Sprint 7 Ear-to-Brain Bridge Report"),
        ("SPRINT8_REPORT.md", "Sprint 8 Streaming Trajectory Steering Report"),
        ("SPRINT9_FINAL_REPORT.md", "Sprint 9 Platonic Tap, Wake-Sleep & B2-Live v2 Final Report"),
    )
    for rname, expected_heading in expected_reports:
        rpath = out_dir / rname
        assert rpath.is_file(), f"Missing Markdown report: {rpath}"
        content = rpath.read_text(encoding="utf-8")
        assert expected_heading in content
