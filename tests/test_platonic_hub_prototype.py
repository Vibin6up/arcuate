"""Unit tests for the Canonical 512-D Platonic Hub O(M) routing prototype."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HUB_PATH = _REPO_ROOT / "side-projects" / "Platonic-Sensory-Mesh" / "hub_prototype.py"


def _load_hub_module() -> ModuleType:
    """Load ``side-projects/Platonic-Sensory-Mesh/hub_prototype.py`` via importlib."""
    module_name = "platonic_hub_prototype"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _HUB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


_hub_mod = _load_hub_module()
CanonicalPlatonicHub = _hub_mod.CanonicalPlatonicHub
generate_synthetic_multimodal_states = _hub_mod.generate_synthetic_multimodal_states
load_hub = _hub_mod.load_hub
save_hub = _hub_mod.save_hub


def test_three_modality_canonical_hub_and_late_fourth_registration() -> None:
    """3-modality Hub (2048, 2048, 4096) hits >=0.90 top1, >=95% bf16 retention, and O(M) 4th join."""
    train_4, test_4 = generate_synthetic_multimodal_states(
        n_train=600,
        n_test=150,
        dims={"brain": 2048, "tts": 2048, "alpha": 4096, "vision": 1536},
        latent_rank=512,
        noise_std=0.02,
        seed=42,
    )
    train_3 = {k: train_4[k] for k in ("brain", "tts", "alpha")}
    test_3 = {k: test_4[k] for k in ("brain", "tts", "alpha")}

    hub = CanonicalPlatonicHub(hub_dim=512, alpha=0.5, gamma=1e-2, wire_rank=256)
    hub.fit_from_modalities(train_3)

    assert len(hub.modalities) == 3
    assert hub.z_hub is not None and hub.z_hub.shape == (600, 512)

    metrics_3 = hub.evaluate_hub_mesh(test_states=test_3, train_anchors=train_3, seed=42)
    assert metrics_3["num_modalities"] == 3
    assert metrics_3["num_charts_om"] == 6
    assert metrics_3["num_pairwise_om2"] == 6
    assert metrics_3["wire_packet_bytes"] == 512

    macro_3 = metrics_3["macro_mean"]
    assert macro_3["hub_route_f32"]["top1"] >= 0.90
    assert macro_3["hub_route_bf16_wire"]["top1"] >= 0.90
    assert macro_3["shuffled_control"]["top1"] <= 0.15
    assert metrics_3["hub_retention_pct"]["f32_top1_pct"] >= 95.0
    assert metrics_3["hub_retention_pct"]["bf16_wire_top1_pct"] >= 95.0
    assert metrics_3["hub_retention_pct"]["bf16_wire_top5_pct"] >= 95.0

    # Verify wire bottleneck actually quantizes/truncates relative to full f32 hub route
    routed_f32 = hub.route("brain", "alpha", test_3["brain"], quantize_bf16=False, wire_rank=512)
    routed_wire = hub.route("brain", "alpha", test_3["brain"], quantize_bf16=True, wire_rank=256)
    assert routed_f32.shape == test_3["alpha"].shape
    assert routed_f32.dtype == test_3["brain"].dtype
    assert routed_wire.dtype == test_3["brain"].dtype
    assert not torch.allclose(routed_f32, routed_wire, atol=1e-4)

    # Snapshot existing charts & reference hub before registering a late 4th modality
    z_hub_before = hub.z_hub.clone()
    existing_snapshots = {
        name: (
            hub.modalities[name]["to_hub"].operator.clone(),
            hub.modalities[name]["to_hub"].mu_a.clone(),
            hub.modalities[name]["to_hub"].mu_b.clone(),
            hub.modalities[name]["from_hub"].operator.clone(),
            hub.modalities[name]["from_hub"].mu_a.clone(),
            hub.modalities[name]["from_hub"].mu_b.clone(),
        )
        for name in ("brain", "tts", "alpha")
    }

    hub.register_modality("vision", train_4["vision"])
    assert len(hub.modalities) == 4
    assert torch.equal(hub.z_hub, z_hub_before)

    for name, snap in existing_snapshots.items():
        entry = hub.modalities[name]
        assert torch.equal(entry["to_hub"].operator, snap[0])
        assert torch.equal(entry["to_hub"].mu_a, snap[1])
        assert torch.equal(entry["to_hub"].mu_b, snap[2])
        assert torch.equal(entry["from_hub"].operator, snap[3])
        assert torch.equal(entry["from_hub"].mu_a, snap[4])
        assert torch.equal(entry["from_hub"].mu_b, snap[5])

    metrics_4 = hub.evaluate_hub_mesh(test_states=test_4, train_anchors=train_4, seed=42)
    assert metrics_4["num_modalities"] == 4
    assert metrics_4["num_charts_om"] == 8
    assert metrics_4["num_pairwise_om2"] == 12
    assert len(metrics_4["per_pair"]) == 12
    assert metrics_4["macro_mean"]["hub_route_f32"]["top1"] >= 0.90
    assert metrics_4["macro_mean"]["hub_route_bf16_wire"]["top1"] >= 0.90
    assert metrics_4["macro_mean"]["shuffled_control"]["top1"] <= 0.15
    assert metrics_4["hub_retention_pct"]["bf16_wire_top1_pct"] >= 95.0
    assert metrics_4["per_pair"]["vision->alpha"]["hub_route_bf16_wire"]["top1"] >= 0.90
    assert metrics_4["per_pair"]["tts->vision"]["hub_route_bf16_wire"]["top1"] >= 0.90


def test_sequential_first_modality_registration_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Hub initializes Z_hub from 1st modality, supports 3D tensors, and save/load roundtrips."""
    train_4, test_4 = generate_synthetic_multimodal_states(
        n_train=550,
        n_test=64,
        dims={"brain": 2048, "tts": 2048, "alpha": 4096, "late": 1024},
        latent_rank=384,
        noise_std=0.02,
        seed=7,
    )

    hub = CanonicalPlatonicHub(hub_dim=512, alpha=0.5, gamma=1e-2, wire_rank=256)
    hub.register_modality("brain", train_4["brain"])
    assert hub.reference_modalities == ["brain"]
    hub.register_modality("tts", train_4["tts"])
    hub.register_modality("alpha", train_4["alpha"])

    # 3D sequence routing [B, T, d_src] -> [B, T, d_dst]
    seq_in = test_4["brain"].view(8, 8, 2048)
    seq_out = hub.route("brain", "alpha", seq_in, quantize_bf16=True)
    assert seq_out.shape == (8, 8, 4096)
    assert seq_out.dtype == torch.float32

    ckpt_path = tmp_path / "canonical_hub.pt"
    saved = save_hub(hub, ckpt_path)
    assert saved.exists()

    reloaded = load_hub(ckpt_path)
    assert reloaded.hub_dim == 512
    assert reloaded.wire_rank == 256
    assert set(reloaded.modalities) == {"brain", "tts", "alpha"}

    out_orig = hub.route("tts", "alpha", test_4["tts"], quantize_bf16=True)
    out_reload = reloaded.route("tts", "alpha", test_4["tts"], quantize_bf16=True)
    assert torch.allclose(out_orig, out_reload, atol=1e-6)

    # Late modality can still join after checkpoint reload
    reloaded.register_modality("late", train_4["late"])
    out_late = reloaded.route("late", "brain", test_4["late"], quantize_bf16=True)
    assert out_late.shape == test_4["brain"].shape


def test_mock_cli_and_state_file_cli(tmp_path: Path) -> None:
    """--mock CLI and .pt state-file CLI both run cleanly and emit valid JSON metrics."""
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "1")
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")

    mock_json = tmp_path / "mock_metrics.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(_HUB_PATH),
            "--mock",
            "--out",
            str(mock_json),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    stdout_data = json.loads(proc.stdout)
    file_data = json.loads(mock_json.read_text(encoding="utf-8"))
    assert stdout_data == file_data
    assert stdout_data["num_modalities"] == 3
    assert stdout_data["num_charts_om"] == 6
    assert stdout_data["num_pairwise_om2"] == 6
    assert stdout_data["macro_mean"]["hub_route_f32"]["top1"] >= 0.90
    assert stdout_data["macro_mean"]["hub_route_bf16_wire"]["top1"] >= 0.90
    assert stdout_data["macro_mean"]["shuffled_control"]["top1"] <= 0.15
    assert stdout_data["hub_retention_pct"]["bf16_wire_top1_pct"] >= 95.0

    # Verify loading explicit --brain-states / --tts-states / --alpha-states .pt files
    train_3, test_3 = generate_synthetic_multimodal_states(
        n_train=300,
        n_test=80,
        dims={"brain": 1024, "tts": 1024, "alpha": 1536},
        latent_rank=256,
        noise_std=0.02,
        seed=19,
    )
    brain_pt = tmp_path / "brain.pt"
    tts_pt = tmp_path / "tts.pt"
    alpha_pt = tmp_path / "alpha.pt"
    torch.save({"train": train_3["brain"], "test": test_3["brain"]}, brain_pt)
    torch.save({"train": train_3["tts"], "test": test_3["tts"]}, tts_pt)
    torch.save({"train": train_3["alpha"], "test": test_3["alpha"]}, alpha_pt)

    real_json = tmp_path / "state_metrics.json"
    hub_ckpt = tmp_path / "hub_cli.pt"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(_HUB_PATH),
            "--brain-states",
            str(brain_pt),
            "--tts-states",
            str(tts_pt),
            "--alpha-states",
            str(alpha_pt),
            "--out",
            str(real_json),
            "--save-hub",
            str(hub_ckpt),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc2.returncode == 0, f"stderr: {proc2.stderr}"
    parsed = json.loads(proc2.stdout)
    assert parsed["num_modalities"] == 3
    assert parsed["macro_mean"]["hub_route_bf16_wire"]["top1"] >= 0.90
    assert hub_ckpt.exists()
