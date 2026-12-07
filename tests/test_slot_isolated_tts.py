"""CPU unit and end-to-end mock tests for `arcuate.platonic.slot_isolated_tts`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import soundfile as sf
import torch
import torch.nn as nn

from arcuate.platonic import slot_isolated_tts as slot_tts


def test_pool_style_tokens_to_k_shapes_and_validation() -> None:
    """Verify adaptive pooling handles variable T_style lengths and rejects invalid inputs."""
    dim = 64
    for t_style in (1, 3, 6, 12, 21):
        interior = torch.randn((1, t_style, dim), dtype=torch.float32)
        pooled = slot_tts.pool_style_tokens_to_k(interior, k=slot_tts.K_STYLE_SLOTS)
        assert pooled.shape == (slot_tts.K_STYLE_SLOTS, dim)
        assert pooled.dtype == torch.float32

    interior_2d = torch.randn((5, dim), dtype=torch.bfloat16)
    pooled_2d = slot_tts.pool_style_tokens_to_k(interior_2d, k=6)
    assert pooled_2d.shape == (6, dim)
    assert pooled_2d.dtype == torch.bfloat16

    with pytest.raises(ValueError):
        slot_tts.pool_style_tokens_to_k(torch.empty((1, 0, dim)), k=6)
    with pytest.raises(ValueError):
        slot_tts.pool_style_tokens_to_k(torch.randn((1, 4, dim)), k=0)


def test_virtual_prefix_injector_concat_rope_reset_and_restore() -> None:
    """Verify prefix concatenation, rope_deltas reset, slot isolation, and clean restoration."""
    dim = 32
    l_prefix = slot_tts.L_PREFIX
    base_len = 7
    batch = 2

    captured: dict[str, Any] = {}

    class _MockTalker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rope_deltas = torch.ones((batch, 1), dtype=torch.long)

        def generate(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            trailing_text_hidden: torch.Tensor,
            tts_pad_embed: torch.Tensor,
        ) -> str:
            captured["inputs_embeds"] = inputs_embeds.clone()
            captured["attention_mask"] = attention_mask.clone()
            captured["trailing_text_hidden"] = trailing_text_hidden.clone()
            captured["tts_pad_embed"] = tts_pad_embed.clone()
            captured["rope_deltas_inside"] = self.rope_deltas
            return "ok"

    talker = _MockTalker()
    tts = SimpleNamespace(model=SimpleNamespace(talker=talker))
    orig_cls_generate = _MockTalker.generate

    prefix = torch.randn((1, l_prefix, dim), dtype=torch.float32)
    base_embeds = torch.randn((batch, base_len, dim), dtype=torch.bfloat16)
    base_mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    trailing = torch.randn((batch, 4, dim), dtype=torch.bfloat16)
    pad_emb = torch.randn((1, 1, dim), dtype=torch.bfloat16)

    with slot_tts.VirtualPrefixInjector(tts, prefix, target_rms=0.25) as inj:
        res = talker.generate(
            inputs_embeds=base_embeds,
            attention_mask=base_mask,
            trailing_text_hidden=trailing,
            tts_pad_embed=pad_emb,
        )
        assert res == "ok"
        assert inj.prefill_calls == 1
        assert inj.last_total_len == l_prefix + base_len

    # Original generate restored cleanly (not stuck in instance __dict__) and rope_deltas cleared.
    assert "generate" not in talker.__dict__
    assert talker.generate.__func__ is orig_cls_generate
    assert talker.rope_deltas is None

    # Verify prepended prefix, mask, rope_deltas=None inside call, and untouched spoken tokens.
    assert captured["rope_deltas_inside"] is None
    inj_embeds = captured["inputs_embeds"]
    inj_mask = captured["attention_mask"]
    assert inj_embeds.shape == (batch, l_prefix + base_len, dim)
    assert inj_embeds.dtype == torch.bfloat16
    assert inj_mask.shape == (batch, l_prefix + base_len)
    assert torch.equal(inj_mask[:, :l_prefix], torch.ones((batch, l_prefix), dtype=torch.long))
    assert torch.equal(inj_mask[:, l_prefix:], base_mask)
    assert torch.equal(inj_embeds[:, l_prefix:, :], base_embeds)
    assert torch.equal(captured["trailing_text_hidden"], trailing)
    assert torch.equal(captured["tts_pad_embed"], pad_emb)

    # Check target_rms scaling applied to injected prefix.
    inj_prefix_rms = float(torch.sqrt(torch.mean(inj_embeds[0, :l_prefix, :].float().pow(2))).item())
    assert inj_prefix_rms == pytest.approx(0.25, abs=5e-3)

    # Verify exception inside context still restores original generate on SimpleNamespace.
    def _orig_ns_generate(**_: Any) -> None:
        raise RuntimeError("boom")

    ns_talker = SimpleNamespace(generate=_orig_ns_generate, rope_deltas=torch.zeros(1))
    with pytest.raises(RuntimeError, match="boom"):
        with slot_tts.VirtualPrefixInjector(ns_talker, prefix):
            ns_talker.generate(inputs_embeds=base_embeds, attention_mask=base_mask)
    assert ns_talker.generate is _orig_ns_generate
    assert ns_talker.rope_deltas is None


def test_slot_isolated_prefix_chart_save_load_and_512b_wire(tmp_path: Path) -> None:
    """Verify SlotIsolatedPrefixChart assembly, RMS scaling, 512B bf16 wire, and save/load."""
    torch.manual_seed(42)
    n_anchors, dim = 40, 256
    x_brain = torch.randn((n_anchors, dim), dtype=torch.float32)
    y_slots = torch.randn((n_anchors, slot_tts.K_STYLE_SLOTS, dim), dtype=torch.float32) * 0.2
    e_open = torch.randn((1, slot_tts.L_OPEN, dim), dtype=torch.float32) * 0.1
    e_close = torch.randn((1, slot_tts.L_CLOSE, dim), dtype=torch.float32) * 0.1

    chart = slot_tts.fit_slot_isolated_prefix_chart(
        brain_anchor_states=x_brain,
        slot_targets=y_slots,
        e_open=e_open,
        e_close=e_close,
        layer_brain=14,
    )
    assert chart.layer_brain == 14
    assert chart.wire_packet_bytes <= 512

    query = x_brain[0]
    packets = chart.encode_wire_packets(query)
    assert len(packets) == slot_tts.K_STYLE_SLOTS
    for pkt in packets:
        assert pkt.dtype == torch.bfloat16
        assert pkt.numel() * pkt.element_size() <= 512

    pref_wire = chart.predict_prefix(query, use_512b_wire=True, gain=0.75)
    pref_full = chart.predict_prefix(query, use_512b_wire=False, gain=1.0)
    assert pref_wire.shape == (1, slot_tts.L_PREFIX, dim)
    assert pref_full.shape == (1, slot_tts.L_PREFIX, dim)

    # e_open and e_close remain unmodified regardless of gain.
    assert torch.allclose(pref_wire[:, : slot_tts.L_OPEN, :], e_open)
    assert torch.allclose(pref_wire[:, -slot_tts.L_CLOSE :, :], e_close)
    assert torch.allclose(pref_full[:, : slot_tts.L_OPEN, :], e_open)
    assert torch.allclose(pref_full[:, -slot_tts.L_CLOSE :, :], e_close)

    # Interior slots match native_rms * gain.
    v_wire_rms = float(
        torch.sqrt(torch.mean(pref_wire[:, slot_tts.L_OPEN : -slot_tts.L_CLOSE, :].pow(2))).item()
    )
    assert v_wire_rms == pytest.approx(chart.native_rms * 0.75, rel=1e-4)

    chart_path = tmp_path / "slot_prefix_chart.pt"
    slot_tts.save_slot_prefix_chart(chart, chart_path)
    assert chart_path.is_file()
    loaded = slot_tts.load_slot_prefix_chart(chart_path)

    assert loaded.layer_brain == chart.layer_brain
    assert loaded.native_rms == pytest.approx(chart.native_rms)
    assert loaded.wire_packet_bytes == chart.wire_packet_bytes
    assert torch.allclose(loaded.predict_prefix(query, use_512b_wire=True, gain=0.75), pref_wire)
    assert torch.allclose(loaded.predict_prefix(query, use_512b_wire=False, gain=1.0), pref_full)


def test_mock_run_sprint6_slot_isolated_eval(tmp_path: Path) -> None:
    """Verify end-to-end `--mock` run produces valid chart, 96 WAVs, <=0.10 WER, and prosody lift."""
    out_dir = tmp_path / "sprint6_9_mock"
    rc = slot_tts.main(["--out-dir", str(out_dir), "--mock"])
    assert rc == 0

    chart_path = out_dir / "slot_prefix_chart.pt"
    metrics_path = out_dir / "sprint6_slot_metrics.json"
    assert chart_path.is_file()
    assert metrics_path.is_file()

    chart = slot_tts.load_slot_prefix_chart(chart_path)
    assert chart.layer_brain == 14
    assert chart.wire_packet_bytes <= 512

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["mock"] is True
    assert metrics["layer_brain"] == 14
    assert metrics["k_style_slots"] == 6
    assert metrics["l_open"] == 3
    assert metrics["l_close"] == 2
    assert metrics["l_prefix"] == 11
    assert metrics["n_wavs_written"] == 96
    assert metrics["wire_packet_bytes"] <= 512
    assert metrics["calibration"]["calibrated_gain"] in (1.0, 0.75, 0.5)

    arms = metrics["arms"]
    expected_arms = {
        "neutral_no_key",
        "shuffled_prefix_control",
        "slot_isolated_full_key",
        "slot_isolated_512b_key",
        "slot_isolated_token1_early_key",
        "oracle_text_instruct",
    }
    assert set(arms.keys()) == expected_arms

    total_wavs = 0
    for arm_name in expected_arms:
        wav_files = sorted((out_dir / "wavs_sprint6_slot" / arm_name).glob("*.wav"))
        assert len(wav_files) == 16
        total_wavs += len(wav_files)
        arm_row = arms[arm_name]
        assert arm_row["n_cases"] == 16
        assert arm_row["mean_wer"] <= 0.10
        for case_row in arm_row["cases"]:
            for key in ("f0_mean_hz", "f0_iqr_hz", "rms_db", "duration_s", "centroid", "wer_vs_text"):
                assert key in case_row
            audio, sr = sf.read(case_row["wav_path"], dtype="float32")
            assert sr == 24000
            assert len(audio) > int(0.2 * sr)
    assert total_wavs == 96

    shuf_cos = arms["shuffled_prefix_control"]["prosody_shift_cosine"]
    shuf_top1 = arms["shuffled_prefix_control"]["emotion_centroid_top1_acc"]
    for key_arm in (
        "slot_isolated_full_key",
        "slot_isolated_512b_key",
        "slot_isolated_token1_early_key",
    ):
        assert arms[key_arm]["prosody_shift_cosine"] > shuf_cos + 0.30
        assert arms[key_arm]["emotion_centroid_top1_acc"] > shuf_top1
        assert arms[key_arm]["closer_to_oracle_than_shuffled_rate"] > 0.75
