"""CPU unit and end-to-end mock tests for `arcuate.platonic.strata_35b_calibrator`."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from arcuate.platonic.nullspace_word_stress import LexicalNullspaceProjector
from arcuate.platonic.slot_isolated_tts import (
    K_STYLE_SLOTS,
    L_PREFIX,
    SlotIsolatedPrefixChart,
    fit_slot_isolated_prefix_chart,
    load_slot_prefix_chart,
    save_slot_prefix_chart,
)
from arcuate.platonic.strata_35b_calibrator import (
    AFFECT_LABELS_35B,
    CALIBRATION_PROMPTS_35B,
    DEFAULT_EOS_TOKEN_IDS,
    STRATA_TAP_MAGIC,
    StrataTapRecord,
    bf16_u16_to_f32,
    extract_layer_states_from_tap,
    f32_to_bf16_u16,
    fit_35b_nullspace_stress_chart,
    harvest_strata_taps_from_server,
    load_35b_bundle,
    main,
    pool_strata_tap_sequences,
    read_strata_tap_file,
    save_35b_bundle,
    select_best_35b_layer_and_export_proj,
    simulate_strata_bf16_proj_cpu,
    split_tap_records_by_prompt,
    write_strata_tap_file,
)


def _reference_k_platonic_project_bf16_row(x_row: np.ndarray, proj_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Literal scalar IEEE-754 replica of `k_platonic_project_bf16` for bit-exact verification."""
    d_model, rank_k = proj_u16.shape
    out_u16 = np.zeros(rank_k, dtype=np.uint16)
    out_f32 = np.zeros(rank_k, dtype=np.float32)

    proj_u32 = proj_u16.astype(np.uint32) << np.uint32(16)
    proj_f32 = proj_u32.view(np.float32)

    for k in range(rank_k):
        acc = np.float32(0.0)
        for i in range(d_model):
            acc = np.float32(acc + np.float32(x_row[i]) * proj_f32[i, k])
        bits = int(np.asarray(acc, dtype=np.float32).view(np.uint32))
        if (bits & 0x7FFFFFFF) > 0x7F800000:
            bf16 = ((bits >> 16) | 0x0040) & 0xFFFF
        else:
            bias = 0x7FFF + ((bits >> 16) & 1)
            bf16 = ((bits + bias) >> 16) & 0xFFFF
        out_u16[k] = bf16
        out_f32[k] = np.asarray(np.uint32(bf16 << 16), dtype=np.uint32).view(np.float32)
    return out_f32, out_u16


def test_stap_binary_roundtrip_and_truncated_tail(tmp_path: Path) -> None:
    """Verify STAP header/records binary parity and graceful handling of truncated tails."""
    tap_path = tmp_path / "sample.stap"
    n_embd = 16
    tap_layers = [8, 14, 24, 32]
    rng = np.random.default_rng(7)

    records = [
        StrataTapRecord(pos=0, tok_id=248045, states=rng.standard_normal((4, n_embd)).astype(np.float32)),
        StrataTapRecord(pos=1, tok_id=101, states=rng.standard_normal((4, n_embd)).astype(np.float32)),
        StrataTapRecord(pos=2, tok_id=202, states=rng.standard_normal((4, n_embd)).astype(np.float32)),
    ]
    write_strata_tap_file(tap_path, n_embd=n_embd, tap_layers=tap_layers, records=records)

    raw = tap_path.read_bytes()
    magic, version, got_embd, got_taps = struct.unpack_from("<IIII", raw, 0)
    assert magic == STRATA_TAP_MAGIC == 0x50415453
    assert version == 1
    assert got_embd == n_embd
    assert got_taps == 4
    assert list(struct.unpack_from("<4i", raw, 16)) == tap_layers

    parsed = read_strata_tap_file(tap_path)
    assert parsed.tap_layers == tap_layers
    assert parsed.n_taps == 4
    assert parsed.n_embd == n_embd
    assert parsed.truncated_bytes == 0
    assert len(parsed.records) == 3
    for orig, got in zip(records, parsed.records):
        assert got.pos == orig.pos
        assert got.tok_id == orig.tok_id
        np.testing.assert_allclose(got.states, orig.states, atol=0.0, rtol=0.0)

    # Append a half-written trailing record and verify clean recovery.
    trunc_path = tmp_path / "truncated.stap"
    trunc_path.write_bytes(raw + b"\x03\x00\x00\x00\x99\x00\x00\x00" + b"\x00" * 37)
    parsed_trunc = read_strata_tap_file(trunc_path)
    assert len(parsed_trunc.records) == 3
    assert parsed_trunc.truncated_bytes == 45

    bad_path = tmp_path / "bad_magic.stap"
    bad_path.write_bytes(b"NOPE" + raw[4:])
    with pytest.raises(ValueError, match="magic"):
        read_strata_tap_file(bad_path)


def test_calibration_corpus_and_sink_guarded_pooling() -> None:
    """Verify 8-affect balanced corpus with contrastive pairs and sink/EOS token filtering."""
    assert 48 <= len(CALIBRATION_PROMPTS_35B) <= 144
    affects = {p["affect"] for p in CALIBRATION_PROMPTS_35B}
    assert affects == set(AFFECT_LABELS_35B)

    counts = {aff: sum(1 for p in CALIBRATION_PROMPTS_35B if p["affect"] == aff) for aff in AFFECT_LABELS_35B}
    assert len(set(counts.values())) == 1
    contrast_pairs = [p for p in CALIBRATION_PROMPTS_35B if p["contrast_pair_id"] is not None]
    assert len(contrast_pairs) >= 16

    n_embd = 32
    n_taps = 2
    seq_a_tok1 = np.ones((n_taps, n_embd), dtype=np.float32) * 2.0
    seq_a_tok2 = np.ones((n_taps, n_embd), dtype=np.float32) * 4.0
    seq_b_tok1 = np.ones((n_taps, n_embd), dtype=np.float32) * -3.0

    eos_id = next(iter(DEFAULT_EOS_TOKEN_IDS))
    stream = [
        StrataTapRecord(pos=0, tok_id=248045, states=np.full((n_taps, n_embd), 999.0, dtype=np.float32)),
        StrataTapRecord(pos=1, tok_id=501, states=seq_a_tok1),
        StrataTapRecord(pos=2, tok_id=502, states=seq_a_tok2),
        StrataTapRecord(pos=3, tok_id=eos_id, states=np.full((n_taps, n_embd), -999.0, dtype=np.float32)),
        StrataTapRecord(pos=0, tok_id=248045, states=np.full((n_taps, n_embd), 777.0, dtype=np.float32)),
        StrataTapRecord(pos=1, tok_id=601, states=seq_b_tok1),
    ]
    seqs = split_tap_records_by_prompt(stream)
    assert len(seqs) == 2

    pooled = pool_strata_tap_sequences(seqs)
    assert pooled.shape == (2, n_taps, n_embd)
    torch.testing.assert_close(pooled[0], torch.full((n_taps, n_embd), 3.0))
    torch.testing.assert_close(pooled[1], torch.full((n_taps, n_embd), -3.0))


def test_bf16_proj_export_1mb_and_cpu_kernel_equivalence(tmp_path: Path) -> None:
    """Verify 2048x256 -> 1,048,576-byte row-major bf16 export and exact CPU kernel parity."""
    rng = np.random.default_rng(123)
    n_samples = 48
    d_model = 2048
    rank_k = 256
    latent_dim = 16

    z = rng.standard_normal((n_samples, latent_dim)).astype(np.float32)
    labels = [AFFECT_LABELS_35B[i % len(AFFECT_LABELS_35B)] for i in range(n_samples)]
    q_y, _ = np.linalg.qr(rng.standard_normal((d_model, latent_dim)))
    target_states = torch.from_numpy((z @ q_y.T).astype(np.float32))

    layer_states: dict[int, torch.Tensor] = {}
    for layer_idx in (8, 14, 24, 32):
        q_x, _ = np.linalg.qr(rng.standard_normal((d_model, latent_dim)))
        if layer_idx == 14:
            x_np = z @ q_x.T + 0.005 * rng.standard_normal((n_samples, d_model))
        else:
            x_np = 0.25 * (z @ q_x.T) + 0.35 * rng.standard_normal((n_samples, d_model))
        layer_states[layer_idx] = torch.from_numpy(x_np.astype(np.float32))

    proj_path = tmp_path / "strata_35b_proj_bf16.bin"
    res = select_best_35b_layer_and_export_proj(
        layer_states=layer_states,
        target_states=target_states,
        out_proj_path=proj_path,
        rank_k=rank_k,
        labels=labels,
        seed=42,
    )

    assert res["best_layer"] == 14
    assert proj_path.is_file()
    assert proj_path.stat().st_size == 1_048_576
    assert res["n_bytes"] == 1_048_576
    assert res["bf16_proj"].shape == (d_model, rank_k)
    assert res["bf16_proj"].dtype == np.uint16

    # Check row-major IEEE bf16 bit identity against PyTorch torch.bfloat16.view(torch.uint16).
    expected_u16 = res["proj_matrix"].to(dtype=torch.bfloat16).view(torch.uint16).numpy()
    np.testing.assert_array_equal(res["bf16_proj"], expected_u16)
    disk_u16 = np.frombuffer(proj_path.read_bytes(), dtype="<u2").reshape(d_model, rank_k)
    np.testing.assert_array_equal(disk_u16, expected_u16)

    # Check column orthonormality of exported float32 proj_matrix.
    p_mat = res["proj_matrix"].double()
    gram = p_mat.T @ p_mat
    assert float((gram - torch.eye(rank_k, dtype=torch.float64)).abs().max().item()) < 1e-5

    # Compare vectorized simulate_strata_bf16_proj_cpu against scalar CUDA-kernel replica.
    x_probe = layer_states[14][:2]
    sim_f32, sim_u16 = simulate_strata_bf16_proj_cpu(x_probe, disk_u16, return_u16=True)
    assert sim_f32.shape == (2, rank_k)
    assert sim_f32.dtype == np.float32
    assert sim_u16.dtype == np.uint16

    # Verify exact IEEE bf16 quantization against PyTorch bfloat16 matmul with unpacked bf16 weights.
    w_bf16_as_f32 = torch.from_numpy(bf16_u16_to_f32(disk_u16))
    acc_f32 = x_probe.float() @ w_bf16_as_f32
    acc_torch_bf16 = acc_f32.to(dtype=torch.bfloat16)
    torch_u16 = acc_torch_bf16.view(torch.uint16).numpy()

    # Exact bit-for-bit IEEE RNE match on the same float32 pre-quantization tensor.
    np.testing.assert_array_equal(f32_to_bf16_u16(acc_f32), torch_u16)

    # Across OpenBLAS vs PyTorch GEMM accumulation orders, float values match within bf16 rounding.
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            torch.from_numpy(sim_f32), acc_torch_bf16.float(), dim=-1
        ).mean().item()
    )
    assert cos_sim > 0.99999
    assert float(np.max(np.abs(sim_f32 - acc_torch_bf16.float().numpy()))) < 1e-2

    small_x = rng.standard_normal(64).astype(np.float32)
    small_proj_u16 = f32_to_bf16_u16(rng.standard_normal((64, 16)).astype(np.float32))
    ref_f32, ref_u16 = _reference_k_platonic_project_bf16_row(small_x, small_proj_u16)
    got_f32, got_u16 = simulate_strata_bf16_proj_cpu(small_x, small_proj_u16, return_u16=True)
    np.testing.assert_allclose(got_f32, ref_f32, atol=1e-3, rtol=1e-3)
    assert np.max(np.abs(got_u16.astype(np.int32) - ref_u16.astype(np.int32))) <= 1


def test_slot_isolated_chart_fit_from_quantized_bf16_and_bundle_roundtrip(tmp_path: Path) -> None:
    """Verify fitting K=6 SlotIsolatedPrefixChart from quantized 256-D bf16 coords & bundle I/O."""
    rng = np.random.default_rng(99)
    n_samples = 32
    d_model = 512
    rank_k = 256

    x_raw = torch.from_numpy(rng.standard_normal((n_samples, d_model)).astype(np.float32))
    q_mat, _ = np.linalg.qr(rng.standard_normal((d_model, rank_k)))
    proj_u16 = f32_to_bf16_u16(q_mat.astype(np.float32))
    coords_256 = simulate_strata_bf16_proj_cpu(x_raw, proj_u16)
    assert coords_256.shape == (n_samples, rank_k)

    # Build synthetic K=6 TTS slot targets aligned with the quantized 256-D coordinates.
    slot_targets = torch.zeros((n_samples, K_STYLE_SLOTS, d_model), dtype=torch.float32)
    for k in range(K_STYLE_SLOTS):
        rot_k, _ = np.linalg.qr(rng.standard_normal((d_model, rank_k)))
        slot_targets[:, k, :] = torch.from_numpy((coords_256 @ rot_k.T).astype(np.float32))

    e_open = torch.randn((1, 3, d_model), dtype=torch.float32)
    e_close = torch.randn((1, 2, d_model), dtype=torch.float32)

    chart = fit_slot_isolated_prefix_chart(
        brain_anchor_states=torch.from_numpy(coords_256),
        slot_targets=slot_targets,
        e_open=e_open,
        e_close=e_close,
        layer_brain=14,
    )
    assert isinstance(chart, SlotIsolatedPrefixChart)
    assert chart.wire_packet_bytes <= 512

    pred_prefix = chart.predict_prefix(coords_256[0], use_512b_wire=True)
    assert pred_prefix.shape == (1, L_PREFIX, d_model)

    chart_path = save_slot_prefix_chart(chart, tmp_path / "slot_prefix_chart_35b.pt")
    loaded_chart = load_slot_prefix_chart(chart_path)
    pred_loaded = loaded_chart.predict_prefix(coords_256[0], use_512b_wire=True)
    torch.testing.assert_close(pred_prefix, pred_loaded, atol=1e-5, rtol=1e-5)

    # Fit nullspace projector and test save_35b_bundle / load_35b_bundle.
    vocab_emb = torch.from_numpy(rng.standard_normal((128, d_model)).astype(np.float32))
    null_chart = fit_35b_nullspace_stress_chart(vocab_emb, rank=32)
    assert isinstance(null_chart["projector"], LexicalNullspaceProjector)
    assert null_chart["rank"] == 32

    delta = torch.randn(d_model, dtype=torch.float32)
    delta_proj = null_chart["projector"].project_stress_delta(delta)
    leak = float((delta_proj.double() @ null_chart["U_lex"].double()).abs().max().item())
    assert leak < 1e-6

    bundle_path = save_35b_bundle(
        tmp_path / "strata_35b_bundle.pt",
        best_layer=14,
        bf16_proj=proj_u16,
        slot_chart=chart,
        nullspace_chart=null_chart,
        layer_metrics={14: {"linear_cka": 0.91}},
        metadata={"mock": True},
    )
    loaded_bundle = load_35b_bundle(bundle_path)
    assert loaded_bundle["best_layer"] == 14
    np.testing.assert_array_equal(loaded_bundle["bf16_proj"], proj_u16)
    torch.testing.assert_close(
        loaded_bundle["slot_chart"].predict_prefix(coords_256[0]),
        pred_prefix,
        atol=1e-5,
        rtol=1e-5,
    )
    delta_proj_loaded = loaded_bundle["nullspace_chart"]["projector"].project_stress_delta(delta)
    torch.testing.assert_close(delta_proj_loaded, delta_proj, atol=1e-6, rtol=1e-6)


def test_cli_mock_end_to_end_and_8010_guardrail(tmp_path: Path) -> None:
    """Run CLI `--mock` end-to-end and verify :8010 safety guard."""
    out_dir = tmp_path / "sprint10_13_mock"
    rc = main(
        [
            "--mock",
            "--out-dir",
            str(out_dir),
            "--max-prompts",
            "24",
            "--candidate-layers",
            "8",
            "14",
            "24",
            "32",
        ]
    )
    assert rc == 0

    proj_bin = out_dir / "strata_35b_proj_bf16.bin"
    slot_pt = out_dir / "slot_prefix_chart_35b.pt"
    null_pt = out_dir / "nullspace_stress_chart_35b.pt"
    bundle_pt = out_dir / "strata_35b_bundle.pt"
    metrics_json = out_dir / "calibration_metrics_35b.json"

    for artifact in (proj_bin, slot_pt, null_pt, bundle_pt, metrics_json):
        assert artifact.is_file(), f"Missing expected artifact: {artifact}"

    assert proj_bin.stat().st_size == 1_048_576
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert metrics["mock"] is True
    assert metrics["best_layer"] == 14
    assert metrics["proj_bytes"] == 1_048_576
    assert metrics["slot_chart_wire_bytes"] <= 512
    assert set(metrics["per_layer_metrics"].keys()) == {"8", "14", "24", "32"}

    loaded_bundle = load_35b_bundle(bundle_pt)
    assert loaded_bundle["best_layer"] == 14
    tap_data = read_strata_tap_file(out_dir / "mock_calib_35b.stap")
    pooled = extract_layer_states_from_tap(tap_data)
    q_coords = simulate_strata_bf16_proj_cpu(pooled[14][:1], loaded_bundle["bf16_proj"])
    prefix = loaded_bundle["slot_chart"].predict_prefix(q_coords[0])
    assert prefix.shape == (1, L_PREFIX, 2048)

    with pytest.raises(ValueError, match="8010"):
        harvest_strata_taps_from_server(
            "http://127.0.0.1:8010",
            prompts=CALIBRATION_PROMPTS_35B[:2],
            tap_file=tmp_path / "never.stap",
        )
