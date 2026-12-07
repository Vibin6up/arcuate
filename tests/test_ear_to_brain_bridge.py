"""CPU unit and end-to-end mock tests for `arcuate.platonic.ear_to_brain_bridge`."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from arcuate.platonic import ear_to_brain_bridge as e2b


def test_speaker_splits_disjoint_and_corpus_counts() -> None:
    """Verify zero speaker/text overlap and exact 100 train / 24 neutral test corpus sizes."""
    assert set(e2b.TRAIN_SPEAKERS) == {"vivian", "ryan", "serena"}
    assert set(e2b.TEST_SPEAKERS) == {"aiden", "dylan"}
    assert set(e2b.TRAIN_SPEAKERS).isdisjoint(e2b.TEST_SPEAKERS)
    assert set(e2b.EAR_EMOTIONS) == {"excited", "whisper", "urgent", "sad"}

    corpus = e2b.build_sprint7_ear_corpus()
    train = corpus["train"]
    test = corpus["test"]

    assert len(train) == 100
    assert len(test) == 24

    assert {item["speaker"] for item in train} == set(e2b.TRAIN_SPEAKERS)
    assert {item["speaker"] for item in test} == set(e2b.TEST_SPEAKERS)

    for emo in e2b.EAR_EMOTIONS:
        assert sum(1 for item in train if item["emotion"] == emo) == 25
        assert sum(1 for item in test if item["emotion"] == emo) == 6

    train_texts = {item["text"] for item in train}
    test_texts = {item["text"] for item in test}
    assert train_texts.isdisjoint(test_texts)

    # Same neutral test texts appear across all 4 emotions so ASR text alone leaks zero emotion.
    for emo in e2b.EAR_EMOTIONS:
        emo_texts = {item["text"] for item in test if item["emotion"] == emo}
        assert emo_texts == test_texts


def test_bf16_packet_contract_and_chart_roundtrip(tmp_path: Path) -> None:
    """Verify `<= 512`-byte `bf16` wire packet contract and `ear_to_brain_chart.pt` roundtrip."""
    rng = np.random.default_rng(7)
    n_train = 100
    d_ear = e2b.EAR_EMBED_DIM
    d_brain = 128

    emo_ear = torch.from_numpy(rng.normal(0.0, 1.0, size=(4, d_ear)).astype(np.float32))
    emo_brain = torch.from_numpy(rng.normal(0.0, 1.0, size=(4, d_brain)).astype(np.float32))
    emo_slot = torch.from_numpy(rng.normal(0.0, 0.2, size=(4, d_brain)).astype(np.float32))

    y_idx = [i % 4 for i in range(n_train)]
    emotions_train = [e2b.EAR_EMOTIONS[k] for k in y_idx]
    ear_train = emo_ear[y_idx] + 0.08 * torch.randn(n_train, d_ear)
    brain_train = emo_brain[y_idx] + 0.08 * torch.randn(n_train, d_brain)
    slot_targets = emo_slot[y_idx]

    chart = e2b.EarToBrainChart.fit(
        ear_train=ear_train,
        brain_train=brain_train,
        emotions_train=emotions_train,
        slot_target_embeds=slot_targets,
        max_rank=256,
        brain_layer=18,
    )

    assert chart.packet_rank <= 256
    assert chart.packet_bytes == chart.packet_rank * 2
    assert chart.packet_bytes <= 512

    probe_ear = emo_ear[2] + 0.05 * torch.randn(d_ear)
    pkt = chart.encode_packet_bf16(probe_ear)
    assert pkt.dtype == torch.bfloat16
    assert pkt.ndim == 1
    assert pkt.shape[0] <= 256
    assert pkt.nelement() * pkt.element_size() <= 512

    decoded_b = chart.decode_packet(pkt)
    assert decoded_b.shape == (d_brain,)
    pred_emo, scores = chart.decode_emotion_from_packet(pkt)
    assert pred_emo == e2b.EAR_EMOTIONS[2]
    assert set(scores.keys()) == set(e2b.EAR_EMOTIONS)

    chart_file = tmp_path / "ear_to_brain_chart.pt"
    saved = e2b.save_ear_to_brain_chart(chart, chart_file)
    assert saved == chart_file
    assert chart_file.is_file()

    loaded = e2b.load_ear_to_brain_chart(chart_file)
    assert loaded.packet_rank == chart.packet_rank
    assert loaded.packet_bytes == chart.packet_bytes
    assert loaded.brain_layer == chart.brain_layer
    assert loaded.emotions == chart.emotions

    pkt_loaded = loaded.encode_packet_bf16(probe_ear)
    assert torch.equal(pkt, pkt_loaded)
    assert torch.allclose(loaded.decode_packet(pkt_loaded), decoded_b, atol=1e-6)
    assert torch.allclose(loaded.packet_to_slot_embed(pkt_loaded), chart.packet_to_slot_embed(pkt), atol=1e-6)
    pred_emo_loaded, _ = loaded.decode_emotion_from_packet(pkt_loaded)
    assert pred_emo_loaded == pred_emo


def test_slot_isolated_prefix_and_tiny_qwen3_inputs_embeds_generate() -> None:
    """Verify `<ear_tone>` slot isolation leaves ASR text embeddings untouched on Qwen3."""
    tok = e2b._MockQwenTokenizer()
    cfg = Qwen3Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()

    n_train = 20
    y_idx = [i % 4 for i in range(n_train)]
    emotions_train = [e2b.EAR_EMOTIONS[k] for k in y_idx]
    ear_train = torch.randn(n_train, e2b.EAR_EMBED_DIM)
    brain_train = torch.randn(n_train, 64)
    slot_targets = torch.randn(n_train, 64) * 0.05

    chart = e2b.EarToBrainChart.fit(
        ear_train=ear_train,
        brain_train=brain_train,
        emotions_train=emotions_train,
        slot_target_embeds=slot_targets,
        brain_layer=1,
    )
    pkt_a = chart.encode_packet_bf16(ear_train[0])
    pkt_b = chart.encode_packet_bf16(ear_train[1])

    asr_text = "Check the gauge reading on panel four."
    emb_a, mask_a = chart.build_steered_inputs_embeds(model, tok, asr_text=asr_text, packet_bf16=pkt_a)
    emb_b, mask_b = chart.build_steered_inputs_embeds(model, tok, asr_text=asr_text, packet_bf16=pkt_b)

    assert emb_a.shape == emb_b.shape
    assert mask_a.shape == (1, emb_a.shape[1])
    assert torch.equal(mask_a, mask_b)

    # Only the 1-token `<ear_tone>` slot differs; all prefix and ASR text suffix embeddings match identically.
    diff_per_pos = (emb_a[0] - emb_b[0]).abs().sum(dim=-1)
    changed_positions = torch.nonzero(diff_per_pos > 1e-6, as_tuple=False).reshape(-1).tolist()
    assert len(changed_positions) == 1

    # Verify Qwen3ForCausalLM.generate(inputs_embeds=...) executes cleanly with max_new_tokens=28.
    out_text = e2b._generate_oral_response(model, tok, emb_a, mask_a, max_new_tokens=8)
    assert isinstance(out_text, str)


def test_mock_encoder_reads_wav_acoustics(tmp_path: Path) -> None:
    """Verify `EarParalinguisticEncoder(mock=True)` extracts 773-D acoustic features from WAV."""
    wav_exc = tmp_path / "excited.wav"
    wav_whi = tmp_path / "whisper.wav"
    sf.write(
        str(wav_exc),
        e2b._synthesize_mock_speaker_wav("Check the gauge.", "aiden", "excited", seed=42),
        e2b.TTS_SAMPLE_RATE,
    )
    sf.write(
        str(wav_whi),
        e2b._synthesize_mock_speaker_wav("Check the gauge.", "aiden", "whisper", seed=42),
        e2b.TTS_SAMPLE_RATE,
    )

    with e2b.EarParalinguisticEncoder(mock=True, seed=42) as enc:
        e_exc, ms1 = enc.encode_wav(wav_exc)
        e_whi, ms2 = enc.encode_wav(wav_whi)

    assert e_exc.shape == (e2b.EAR_EMBED_DIM,)
    assert e_whi.shape == (e2b.EAR_EMBED_DIM,)
    assert e_exc.dtype == torch.float32
    assert ms1 >= 0.0 and ms2 >= 0.0
    assert float(torch.linalg.norm(e_exc - e_whi).item()) > 1.0


def test_run_sprint7_ear_to_brain_eval_mock_end_to_end(tmp_path: Path) -> None:
    """Run `--mock` CLI end-to-end and verify chart, unseen-speaker accuracy, and 4 steering arms."""
    out_dir = tmp_path / "sprint7_out"
    rc = e2b.main(["--out-dir", str(out_dir), "--mock"])
    assert rc == 0

    chart_path = out_dir / "ear_to_brain_chart.pt"
    metrics_path = out_dir / "sprint7_ear_metrics.json"
    assert chart_path.is_file()
    assert metrics_path.is_file()

    # Verify cached WAVs: 100 train + 24 test
    train_wavs = list((out_dir / "wavs_ear_corpus" / "train").glob("*.wav"))
    test_wavs = list((out_dir / "wavs_ear_corpus" / "test").glob("*.wav"))
    assert len(train_wavs) == 100
    assert len(test_wavs) == 24

    loaded_chart = e2b.load_ear_to_brain_chart(chart_path)
    assert loaded_chart.packet_bytes <= 512

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["mock"] is True
    assert metrics["train_speakers"] == ["vivian", "ryan", "serena"]
    assert metrics["test_speakers"] == ["aiden", "dylan"]
    assert metrics["n_train"] == 100
    assert metrics["n_test"] == 24
    assert metrics["packet_rank"] <= 256
    assert metrics["packet_bytes"] <= 512
    assert metrics["mean_ear_extract_proj_ms"] > 0.0

    # Unseen-speaker 4-way emotion accuracy must comfortably beat 25% chance.
    assert metrics["unseen_speaker_emotion_top1_acc"] >= 0.75

    # All 4 arms evaluated on the 24 unseen TEST_SPEAKERS WAVs.
    rates = metrics["qwen_oral_tone_alignment_rate"]
    assert set(rates.keys()) == set(e2b.ARMS)
    assert rates["oracle_emotion_tag"] == pytest.approx(1.0)
    assert rates["ear_512b_platonic_key"] >= 0.75
    assert rates["ear_512b_platonic_key"] > rates["asr_text_only"] + 0.50
    assert rates["ear_512b_platonic_key"] > rates["shuffled_ear_key"] + 0.50

    for arm_name in e2b.ARMS:
        arm_block = metrics["arms"][arm_name]
        assert arm_block["n_cases"] == 24
        assert len(arm_block["cases"]) == 24
        for row in arm_block["cases"]:
            assert row["speaker"] in e2b.TEST_SPEAKERS
            assert row["true_emotion"] in e2b.EAR_EMOTIONS
