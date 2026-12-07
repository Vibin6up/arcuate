"""CPU unit tests for Mimi-SR32 (Proposal 4), OS-MAPS (Proposal 3), and AlphaDuetaSpanBackend wiring."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CONTEXTSPAN_DIR = _REPO_ROOT / "vendor" / "Context-Spanning"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_CONTEXTSPAN_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTEXTSPAN_DIR))

from arcuate.backends.alpha_duetaspan import AlphaDuetaSpanBackend
from arcuate.mimi_sr32 import (
    MimiSR32Net,
    decode_from_discrete,
    decode_from_latent,
    load_mimi_sr32,
    save_mimi_sr32,
)
from arcuate.os_maps import OSMAPSPrototypeBank, inject_os_maps_span
from arcuate.train.train_mimi_sr32 import MockMimi, main as train_mimi_sr32_main
from arcuate.train.train_os_maps import (
    MockLM,
    apply_os_maps_lora,
    forward_os_maps_split,
    main as train_os_maps_main,
    verify_lora_gradient_isolation,
)


def test_mimi_sr32_shapes_zero_init_causality_and_streaming_equivalence(tmp_path: Path) -> None:
    """Verify MimiSR32Net shapes, zero-init identity, causal masking, and step()==forward()."""
    torch.manual_seed(7)
    net = MimiSR32Net(
        d_model=512,
        num_layers=6,
        num_heads=8,
        dim_feedforward=2048,
        num_pred_codebooks=24,
        card=2048,
        max_context=8,
    )
    net.eval()

    emb_8 = torch.randn(2, 512, 12, dtype=torch.float32)
    with torch.no_grad():
        emb_hat_init, logits_init = net(emb_8)

    assert emb_hat_init.shape == (2, 512, 12)
    assert logits_init.shape == (2, 24, 12, 2048)
    # Zero-initialized delta_proj starts at exact emb_8 identity.
    assert torch.allclose(emb_hat_init, emb_8, atol=1e-6)

    # Perturb delta_proj weights so residual branch is active for causality & streaming checks.
    with torch.no_grad():
        torch.nn.init.normal_(net.delta_proj.weight, std=0.05)
        torch.nn.init.normal_(net.delta_proj.bias, std=0.01)

    # 1. Causal mask check: altering future frames t >= 6 must not alter outputs at t < 6.
    emb_future_perturbed = emb_8.clone()
    emb_future_perturbed[:, :, 6:] += 5.0
    with torch.no_grad():
        emb_a, log_a = net(emb_8)
        emb_b, log_b = net(emb_future_perturbed)
    assert torch.allclose(emb_a[:, :, :6], emb_b[:, :, :6], atol=1e-5)
    assert torch.allclose(log_a[:, :, :6, :], log_b[:, :, :6, :], atol=1e-5)

    # 2. Causal step() streaming equivalence across sliding max_context=8 boundary (T=12).
    state = net.init_state()
    step_embs = []
    step_logits = []
    with torch.no_grad():
        for t in range(emb_8.shape[-1]):
            e_t, l_t, state = net.step(emb_8[:, :, t : t + 1], state=state)
            step_embs.append(e_t)
            step_logits.append(l_t)
    cat_emb = torch.cat(step_embs, dim=2)
    cat_logits = torch.cat(step_logits, dim=2)

    assert torch.allclose(cat_emb, emb_a, atol=1e-4)
    assert torch.allclose(cat_logits, log_a, atol=1e-4)

    # 3. Checkpoint save/load + MockMimi latent/discrete decoding helpers.
    ckpt_path = save_mimi_sr32(net, tmp_path / "sr32.pt")
    loaded = load_mimi_sr32(ckpt_path, device="cpu")
    with torch.no_grad():
        emb_loaded, _ = loaded(emb_8)
    assert torch.allclose(emb_loaded, emb_a, atol=1e-6)

    mimi = MockMimi()
    codes_8 = torch.randint(0, 2048, (1, 8, 4), dtype=torch.long)
    with torch.no_grad():
        emb_from_codes, logits_from_codes = loaded(codes_8, mimi=mimi)
        wav_lat = decode_from_latent(mimi, emb_from_codes)
        wav_disc = decode_from_discrete(mimi, codes_8, logits_from_codes)
    assert wav_lat.shape == (1, 1, 4 * 1920)
    assert wav_disc.shape == (1, 1, 4 * 1920)
    assert mimi.num_codebooks == 32


def test_os_maps_prototype_bank_and_injection(tmp_path: Path) -> None:
    """Verify OSMAPSPrototypeBank build/save/load/lookup and inject_os_maps_span."""
    t = np.linspace(0.0, 2.0, 25 * 1920, endpoint=False, dtype=np.float32)
    audio_dict = {
        ("happy", "default"): [0.25 * np.sin(2.0 * np.pi * 240.0 * t)],
        ("sad", "default"): [0.20 * np.sin(2.0 * np.pi * 130.0 * t)],
        ("whisper", "default"): [0.05 * np.sin(2.0 * np.pi * 180.0 * t)],
    }

    mimi = MockMimi()
    bank = OSMAPSPrototypeBank.build_from_audio_dict(audio_dict, mimi=mimi, proto_frames=25)
    assert ("happy", "default") in bank.prototypes
    assert bank.prototypes[("happy", "default")]["codes_8"].shape == (8, 25)
    assert bank.prototypes[("happy", "default")]["latent"].shape == (512,)

    saved_path = bank.save(tmp_path / "os_maps_bank.pt")
    reloaded = OSMAPSPrototypeBank.load(saved_path)

    happy_entry = reloaded.lookup("excited")  # resolves via text_tag_map -> ("happy", "default")
    assert happy_entry is not None
    assert happy_entry["key"] == ("happy", "default")
    assert happy_entry["codes_8"].shape == (8, 25)

    # Injection on [B, 512, T] Mimi latent.
    lat = torch.zeros(1, 512, 6, dtype=torch.float32)
    proto_lat = happy_entry["latent"]
    cond_lat = inject_os_maps_span(lat, proto_lat, strength=0.35)
    assert cond_lat.shape == (1, 512, 6)
    expected = 0.35 * proto_lat.view(1, 512, 1).expand_as(lat)
    assert torch.allclose(cond_lat, expected, atol=1e-6)

    # Injection on dict step_ctx.
    ctx = {"hidden_state": torch.zeros(1, 3, 512, dtype=torch.float32)}
    out_ctx = inject_os_maps_span(ctx, proto_lat, strength=0.5)
    assert torch.allclose(out_ctx["hidden_state"], 0.5 * proto_lat.view(1, 1, 512).expand(1, 3, 512))


def test_train_mimi_sr32_mock_end_to_end(tmp_path: Path) -> None:
    """Run train_mimi_sr32.py --mock on CPU and verify ckpt, 4-variant metrics, and WAVs."""
    ckpt_out = tmp_path / "mimi_sr32.pt"
    metrics_out = tmp_path / "mimi_sr32_metrics.json"
    samples_dir = tmp_path / "samples"

    train_mimi_sr32_main(
        [
            "--mock",
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--seq-frames",
            "6",
            "--val-batches",
            "2",
            "--out",
            str(ckpt_out),
            "--metrics-out",
            str(metrics_out),
            "--samples-dir",
            str(samples_dir),
        ]
    )

    assert ckpt_out.exists()
    assert metrics_out.exists()
    metrics = json.loads(metrics_out.read_text(encoding="utf-8"))
    variants = metrics["validation_variants"]
    for name in ("8-CB", "Mimi-SR32 Latent", "Mimi-SR32 Discrete", "32-CB Oracle"):
        assert name in variants
        assert "snr_vs_oracle_db" in variants[name]
        assert "log_mel_l1_vs_oracle" in variants[name]
        assert "mean_frame_latency_ms" in variants[name]

    for fname in (
        "sample_00_ref.wav",
        "sample_00_8cb.wav",
        "sample_00_sr32_latent.wav",
        "sample_00_sr32_discrete.wav",
        "sample_00_32cb_oracle.wav",
    ):
        assert (samples_dir / fname).exists()


def test_train_os_maps_mock_and_lora_gradient_isolation(tmp_path: Path) -> None:
    """Verify train_os_maps --mock freezes layers[:-2] and trains ONLY layers[-2:], depformer, linears LoRA."""
    from contextspan.model import lora as cs_lora

    # Direct isolation test on MockLM.
    lm = MockLM(dim=64, depformer_dim=32, num_layers=4, n_q=16, dep_q=8, card=64, dtype=torch.bfloat16)
    adapted = apply_os_maps_lora(lm, r=16, alpha=32.0)
    assert any(n.startswith("transformer.layers.2.") for n in adapted)
    assert any(n.startswith("transformer.layers.3.") for n in adapted)
    assert any(n.startswith("depformer.") for n in adapted)
    assert any(n.startswith("linears.") for n in adapted)
    assert not any(n.startswith("transformer.layers.0.") for n in adapted)
    assert not any(n.startswith("transformer.layers.1.") for n in adapted)
    verify_lora_gradient_isolation(lm)

    codes = torch.randint(0, 64, (2, 17, 6), dtype=torch.long)
    proto = torch.randn(512, dtype=torch.float32)
    loss, _ = forward_os_maps_split(lm, codes, prototype_latent=proto, strength=0.35)
    loss.backward()

    for idx in (0, 1):
        for p in lm.transformer.layers[idx].parameters():
            assert p.requires_grad is False
            assert p.grad is None
    for idx in (2, 3):
        layer_grads = [
            p.grad for n, p in lm.transformer.layers[idx].named_parameters() if n.endswith((".lora_A", ".lora_B"))
        ]
        assert layer_grads and all(g is not None for g in layer_grads)

    # Full CLI --mock run + reload with contextspan.model.lora.wrap.
    bank_out = tmp_path / "os_maps_prototypes.pt"
    lora_out = tmp_path / "os_maps_lora.pt"
    metrics_out = tmp_path / "os_maps_metrics.json"
    train_os_maps_main(
        [
            "--mock",
            "--steps",
            "3",
            "--batch-size",
            "2",
            "--grad-accum",
            "1",
            "--seq-frames",
            "8",
            "--bank-out",
            str(bank_out),
            "--lora-out",
            str(lora_out),
            "--metrics-out",
            str(metrics_out),
        ]
    )

    assert bank_out.exists()
    assert lora_out.exists()
    ckpt = torch.load(str(lora_out), map_location="cpu", weights_only=False)
    assert ckpt["lora"] == {"r": 16, "alpha": 32.0}
    adapted_names = cs_lora.adapted_layers(ckpt["model"])
    assert len(adapted_names) > 0

    fresh_lm = MockLM(dim=64, depformer_dim=32, num_layers=4, n_q=16, dep_q=8, card=64, dtype=torch.bfloat16)
    wrapped_count = cs_lora.wrap(fresh_lm, ckpt["model"], ckpt["lora"]["r"], ckpt["lora"]["alpha"])
    assert wrapped_count == len(adapted_names)
    fresh_lm.load_state_dict(ckpt["model"], strict=False)


def test_alpha_duetaspan_backend_sprint3_wiring(tmp_path: Path) -> None:
    """Verify AlphaDuetaSpanBackend optional Mimi-SR32 + OS-MAPS wiring and default preservation."""
    # Default Sprint 1/2 attributes preserved when optional Sprint-3 paths are None.
    default_backend = AlphaDuetaSpanBackend()
    assert default_backend.mimi_sr32_ckpt is None
    assert default_backend.os_maps_bank_path is None
    assert default_backend.os_maps_lora_path is None
    assert default_backend.os_maps_strength == pytest.approx(0.35)

    # Save mock Mimi-SR32 checkpoint + OS-MAPS bank + OS-MAPS LoRA.
    sr32 = MimiSR32Net()
    sr32_path = save_mimi_sr32(sr32, tmp_path / "mimi_sr32.pt")

    t = np.linspace(0.0, 1.0, 25 * 1920, endpoint=False, dtype=np.float32)
    bank = OSMAPSPrototypeBank.build_from_audio_dict(
        {("happy", "default"): [0.2 * np.sin(2.0 * np.pi * 220.0 * t)]},
        proto_frames=25,
    )
    bank_path = bank.save(tmp_path / "os_maps_bank.pt")

    lora_lm = MockLM(dim=64, depformer_dim=32, num_layers=4, dtype=torch.bfloat16)
    apply_os_maps_lora(lora_lm, r=16, alpha=32.0)
    from arcuate.train.train_os_maps import extract_lora_state_dict

    lora_path = tmp_path / "os_maps_lora.pt"
    torch.save(
        {"model": extract_lora_state_dict(lora_lm), "lora": {"r": 16, "alpha": 32.0}},
        str(lora_path),
    )

    backend = AlphaDuetaSpanBackend(
        mimi_sr32_ckpt=str(sr32_path),
        os_maps_bank_path=str(bank_path),
        os_maps_lora_path=str(lora_path),
        os_maps_strength=0.4,
    )
    backend.device = "cpu"
    backend.lm = MockLM(dim=64, depformer_dim=32, num_layers=4, dtype=torch.bfloat16)
    backend.mimi = MockMimi()
    backend._load_sprint3_modules()

    assert backend.mimi_sr32 is not None
    assert backend.os_maps_bank is not None

    backend._active_os_maps_proto = backend.os_maps_bank.lookup("excited")
    ac = torch.randint(0, 2048, (1, 8, 1), dtype=torch.long)
    pcm1 = backend._decode_agent_audio(ac)
    pcm2 = backend._decode_agent_audio(ac)
    assert pcm1.shape == (1920,)
    assert pcm2.shape == (1920,)
    assert backend._mimi_sr32_state is not None
    assert backend._mimi_sr32_state.offset == 2

    backend.reset()
    assert backend._mimi_sr32_state is None
    assert backend._active_os_maps_proto is None
