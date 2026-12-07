"""CPU-only unit tests for AlphaDuetaSpanBackend Woodbury imprint & OS-MAPS toggle wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

# Import alpha_duetaspan before torch so GPU-1 isolation env vars are pinned consistently.
from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
from arcuate.os_maps import OSMAPSPrototypeBank
from arcuate.platonic.woodbury_speech_imprint import (
    FactoredWoodburyLayer,
    save_woodbury_imprint,
)


def _build_mock_lm(
    layer_indices: tuple[int, ...] = (20, 24, 28, 30),
    d_model: int = 16,
    d_ff: int = 32,
) -> Any:
    import torch
    import torch.nn as nn

    class _Gating(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear_out = nn.Linear(d_ff, d_model, bias=False)

    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gating = _Gating()

    class _Transformer(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block() for _ in range(n_layers)])

    class _MockLM(nn.Module):
        def __init__(self, n_layers: int) -> None:
            super().__init__()
            self.transformer = _Transformer(n_layers)

    torch.manual_seed(42)
    return _MockLM(max(layer_indices) + 1)


def _make_sample_layers(
    indices: tuple[int, ...] = (20, 28),
    d_model: int = 16,
    d_ff: int = 32,
    rank: int = 4,
) -> dict[int, FactoredWoodburyLayer]:
    import torch

    torch.manual_seed(7)
    out: dict[int, FactoredWoodburyLayer] = {}
    for pos, idx in enumerate(indices):
        left = (torch.randn(d_model, rank, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        right = (torch.randn(d_ff, rank, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        out[idx] = FactoredWoodburyLayer(
            layer_idx=idx,
            left=left,
            right=right,
            edit_reduction=0.60 + 0.05 * pos,
            bg_drift_ratio=0.02 * (pos + 1),
            fro_ratio=0.015,
            solve_ms=1.25,
        )
    return out


def test_alpha_init_woodbury_defaults_and_custom_args() -> None:
    """Verify backward-compatible defaults and optional Woodbury constructor kwargs."""
    default_backend = AlphaDuetaSpanBackend()
    assert default_backend.woodbury_imprint_path is None
    assert default_backend.woodbury_scale == 1.0
    assert default_backend._woodbury_unfuse is None
    assert default_backend._woodbury_layers is None

    custom_backend = AlphaDuetaSpanBackend(
        "f0",
        "Prompt",
        0.5,
        0.6,
        10.0,
        8,
        0.01,
        0.80,
        True,
        True,
        True,
        2.5,
        3,
        None,
        None,
        "bank.pt",
        None,
        0.4,
        woodbury_imprint_path="imprint.pt",
        woodbury_scale=0.65,
    )
    assert custom_backend.os_maps_bank_path == "bank.pt"
    assert custom_backend.os_maps_strength == pytest.approx(0.4)
    assert custom_backend.woodbury_imprint_path == "imprint.pt"
    assert custom_backend.woodbury_scale == pytest.approx(0.65)


def test_load_sprint3_modules_applies_woodbury_imprint_pt(tmp_path: Path) -> None:
    """Verify _load_sprint3_modules loads a real .pt Woodbury imprint and fuses it."""
    import torch

    layers_map = _make_sample_layers((20, 28))
    imprint_path = save_woodbury_imprint(
        tmp_path / "woodbury.pt",
        layers_map,
        metadata={"tag": "unit_test"},
    )

    backend = AlphaDuetaSpanBackend(
        woodbury_imprint_path=str(imprint_path),
        woodbury_scale=0.75,
    )
    backend.lm = _build_mock_lm((20, 28))
    orig_20 = backend.lm.transformer.layers[20].gating.linear_out.weight.detach().clone()
    orig_28 = backend.lm.transformer.layers[28].gating.linear_out.weight.detach().clone()

    backend._load_sprint3_modules()

    assert backend._woodbury_unfuse is not None
    assert backend._woodbury_layers is not None
    assert sorted(backend._woodbury_layers.keys()) == [20, 28]
    assert torch.allclose(
        backend.lm.transformer.layers[20].gating.linear_out.weight,
        orig_20 + layers_map[20].dense_delta(scale=0.75, dtype=torch.float32),
        atol=1e-6,
    )
    assert torch.allclose(
        backend.lm.transformer.layers[28].gating.linear_out.weight,
        orig_28 + layers_map[28].dense_delta(scale=0.75, dtype=torch.float32),
        atol=1e-6,
    )


def test_apply_woodbury_imprint_toggle_scales_and_clear_exact_restore(tmp_path: Path) -> None:
    """Verify toggling scales never stacks updates and clear/close restore weights cleanly."""
    import torch

    layers_map = _make_sample_layers((20, 28))
    imprint_path = save_woodbury_imprint(tmp_path / "woodbury_toggle.pt", layers_map)

    backend = AlphaDuetaSpanBackend()
    backend.lm = _build_mock_lm((20, 28))
    orig_weights = {
        idx: backend.lm.transformer.layers[idx].gating.linear_out.weight.detach().clone()
        for idx in (20, 28)
    }

    # Apply from in-memory dict at scale=0.5.
    stats_a = backend.apply_woodbury_imprint(layers_map, scale=0.5)
    assert stats_a["num_layers"] == 2
    assert stats_a["layer_indices"] == [20, 28]
    assert stats_a["scale"] == pytest.approx(0.5)
    assert stats_a["mean_bg_drift_ratio"] == pytest.approx(0.03)
    assert stats_a["mean_edit_reduction"] == pytest.approx(0.625)

    for idx in (20, 28):
        expected = orig_weights[idx] + layers_map[idx].dense_delta(scale=0.5, dtype=torch.float32)
        assert torch.allclose(
            backend.lm.transformer.layers[idx].gating.linear_out.weight,
            expected,
            atol=1e-6,
        )

    # Toggle from .pt path at scale=1.25 without manual clear: zero cumulative stacking.
    stats_b = backend.apply_woodbury_imprint(imprint_path, scale=1.25)
    assert stats_b["scale"] == pytest.approx(1.25)
    for idx in (20, 28):
        expected = orig_weights[idx] + layers_map[idx].dense_delta(scale=1.25, dtype=torch.float32)
        assert torch.allclose(
            backend.lm.transformer.layers[idx].gating.linear_out.weight,
            expected,
            atol=1e-6,
        )

    backend.clear_woodbury_imprint()
    assert backend._woodbury_unfuse is None
    assert backend._woodbury_layers is None
    for idx in (20, 28):
        assert torch.allclose(
            backend.lm.transformer.layers[idx].gating.linear_out.weight,
            orig_weights[idx],
            atol=1e-6,
            rtol=1e-6,
        )

    # Idempotent clear and close() also unfuses cleanly before dropping lm reference.
    backend.clear_woodbury_imprint()
    backend.apply_woodbury_imprint(layers_map, scale=0.9)
    lm_ref = backend.lm
    backend.close()
    assert backend.lm is None
    assert backend._woodbury_unfuse is None
    for idx in (20, 28):
        assert torch.allclose(
            lm_ref.transformer.layers[idx].gating.linear_out.weight,
            orig_weights[idx],
            atol=1e-6,
            rtol=1e-6,
        )


def test_apply_woodbury_imprint_requires_loaded_lm() -> None:
    """Verify apply_woodbury_imprint raises clearly if lm has not been loaded."""
    backend = AlphaDuetaSpanBackend()
    with pytest.raises(RuntimeError, match="lm must be loaded"):
        backend.apply_woodbury_imprint({}, scale=1.0)


def test_set_os_maps_enabled_toggle_without_reload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify set_os_maps_enabled toggles OS-MAPS cleanly on one backend instance."""
    import torch

    bank = OSMAPSPrototypeBank.build_from_audio_dict(
        {
            ("happy", "default"): [np.sin(np.linspace(0.0, 40.0, 24000, dtype=np.float32))],
            ("default", "default"): [np.zeros(24000, dtype=np.float32)],
        }
    )
    bank_path = tmp_path / "os_maps_prototypes.pt"
    bank.save(bank_path)

    backend = AlphaDuetaSpanBackend(os_maps_strength=0.35)
    # Disabling when already disabled is safe.
    backend.set_os_maps_enabled(False)
    assert backend.os_maps_bank is None

    # Enabling without any bank_path or prior bank raises cleanly.
    with pytest.raises(ValueError, match="bank_path"):
        backend.set_os_maps_enabled(True)

    # Enable with bank_path + strength.
    backend.set_os_maps_enabled(True, bank_path=str(bank_path), strength=0.45)
    assert backend.os_maps_bank is not None
    assert backend.os_maps_strength == pytest.approx(0.45)
    proto = backend.os_maps_bank.lookup("happy", tone="happy")
    assert proto is not None
    backend._active_os_maps_proto = proto

    class _MockMimi:
        def decode(self, ac: Any) -> torch.Tensor:
            return torch.full((1, 1, 1920), 0.1, dtype=torch.float32)

        def decode_latent(self, ac: Any) -> torch.Tensor:
            return torch.ones((1, 512, 1), dtype=torch.float32)

        def encode_to_latent(self, x: Any, quantize: bool = False) -> torch.Tensor:
            return x

    inject_calls: list[float] = []
    monkeypatch.setattr(
        "arcuate.backends.alpha_duetaspan.inject_os_maps_span",
        lambda emb, proto_lat, strength: (inject_calls.append(float(strength)) or emb),
    )
    monkeypatch.setattr(
        "arcuate.backends.alpha_duetaspan.decode_from_latent",
        lambda mimi, emb: torch.full((1, 1, 1920), 0.2, dtype=torch.float32),
    )
    backend.mimi = _MockMimi()
    dummy_codes = torch.zeros((1, 8, 1), dtype=torch.long)

    pcm_enabled = backend._decode_agent_audio(dummy_codes)
    assert len(inject_calls) == 1
    assert inject_calls[0] == pytest.approx(0.45)
    assert float(pcm_enabled.mean()) == pytest.approx(0.2)

    # Toggle OFF -> bypasses OS-MAPS without touching model weights.
    backend.set_os_maps_enabled(False)
    assert backend.os_maps_bank is None
    assert backend._active_os_maps_proto is None
    pcm_disabled = backend._decode_agent_audio(dummy_codes)
    assert len(inject_calls) == 1
    assert float(pcm_disabled.mean()) == pytest.approx(0.1)

    # Toggle ON without re-passing bank_path -> restores cached bank and updates strength.
    backend.set_os_maps_enabled(True, strength=0.25)
    assert backend.os_maps_bank is not None
    assert backend.os_maps_strength == pytest.approx(0.25)
    backend._active_os_maps_proto = backend.os_maps_bank.lookup("happy", tone="happy")
    pcm_reenabled = backend._decode_agent_audio(dummy_codes)
    assert len(inject_calls) == 2
    assert inject_calls[1] == pytest.approx(0.25)
    assert float(pcm_reenabled.mean()) == pytest.approx(0.2)

    backend.close()
    assert backend.os_maps_bank is None
    assert backend._cached_os_maps_bank is None
