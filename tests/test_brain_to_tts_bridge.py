"""CPU unit and end-to-end mock tests for `arcuate.platonic.brain_to_tts_bridge`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn

from arcuate.platonic import brain_to_tts_bridge as bridge
from arcuate.platonic.procrustes import fit_centered_procrustes


def test_mock_end_to_end_pipeline_96_wavs_and_prosody_cosine(tmp_path: Path) -> None:
    """Run `--mock` CLI end-to-end into `tmp_path` and verify 6 arms, 96 WAVs, schema, and scores."""
    brain_path = tmp_path / "brain_qwen3_states.pt"
    out_dir = tmp_path / "out_sprint5"

    rc = bridge.main(
        [
            "--brain-states",
            str(brain_path),
            "--out-dir",
            str(out_dir),
            "--mock",
        ]
    )
    assert rc == 0

    tts_anchors_path = out_dir / "tts_anchor_states.pt"
    metrics_path = out_dir / "brain_to_tts_metrics.json"
    assert brain_path.is_file()
    assert tts_anchors_path.is_file()
    assert metrics_path.is_file()

    tts_pt = torch.load(tts_anchors_path, map_location="cpu", weights_only=False)
    assert tuple(tts_pt["tts_anchor_states"].shape) == (120, 24, 2048)

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["mock"] is True
    assert metrics["speaker"] == "vivian"
    assert metrics["language"] == "English"
    assert metrics["n_wavs_written"] == 96
    assert metrics["layer_band_tts"] == [4, 8, 12, 16]
    assert len(metrics["layer_pairs"]) == 4
    assert "calibration" in metrics
    assert "calibrated_gain" in metrics["calibration"]
    assert "lead_time_stats" in metrics

    # Verify 96/24 anchor CV schema and non-trivial retrieval accuracy
    cv = metrics["anchor_cv_96_24"]
    assert "whitened_procrustes" in cv
    assert "pca256_bf16_procrustes" in cv
    assert cv["pca256_bf16_procrustes"]["packet_bytes"] <= 512
    for key in ("whitened_procrustes", "pca256_bf16_procrustes"):
        mean_cv = cv[key]["mean_across_band"]
        for metric_name in (
            "top1",
            "top5",
            "mean_cosine",
            "rel_l2_error",
            "emotion_nn_top1",
            "emotion_nn_top5",
            "emotion_centroid_top1",
            "emotion_centroid_top5",
        ):
            assert metric_name in mean_cv
        assert mean_cv["emotion_centroid_top1"] > 0.70
        assert mean_cv["top1"] > 0.50

    # Verify all 6 arms and 16 WAVs per arm = 96 WAV files on disk
    expected_arms = {
        "neutral_no_key",
        "shuffled_key_control",
        "rotated_brain_key",
        "pca256_512byte_key",
        "token1_early_key",
        "oracle_text_instruct",
    }
    arms = metrics["arms"]
    assert set(arms.keys()) == expected_arms

    total_wavs = 0
    required_case_fields = {
        "case_id",
        "emotion",
        "text",
        "wav_path",
        "f0_mean_hz",
        "f0_iqr_hz",
        "rms_db",
        "duration_s",
        "spectral_centroid_hz",
        "wer_vs_text",
        "synth_ms",
    }
    for arm_name in expected_arms:
        arm_dir = out_dir / "wavs_brain_to_tts" / arm_name
        wav_files = sorted(arm_dir.glob("*.wav"))
        assert len(wav_files) == 16
        total_wavs += len(wav_files)

        arm_row = arms[arm_name]
        assert arm_row["n_cases"] == 16
        assert len(arm_row["cases"]) == 16
        for case_row in arm_row["cases"]:
            assert required_case_fields.issubset(case_row.keys())
            wav_p = Path(case_row["wav_path"])
            assert wav_p.is_file()
            audio, sr = sf.read(str(wav_p), dtype="float32")
            assert sr == 24000
            assert len(audio) > int(0.5 * sr)
            assert case_row["wer_vs_text"] == 0.0
    assert total_wavs == 96

    # Key causal hypothesis check: all three mapped brain-key arms outscore shuffled control
    shuffled_cos = arms["shuffled_key_control"]["prosody_shift_cosine"]
    assert arms["oracle_text_instruct"]["prosody_shift_cosine"] == pytest.approx(1.0, abs=1e-6)
    for key_arm in ("rotated_brain_key", "pca256_512byte_key", "token1_early_key"):
        assert arms[key_arm]["prosody_shift_cosine"] > shuffled_cos + 0.30
        assert arms[key_arm]["emotion_centroid_top1_acc"] > arms["shuffled_key_control"]["emotion_centroid_top1_acc"]
        assert arms[key_arm]["closer_to_oracle_than_shuffled_rate"] > 0.75


def test_instruct_prefill_preparation_preserves_sink_and_target_idx() -> None:
    """Verify `prepare_qwen3_tts_instruct_talker_inputs` prepends instruct cleanly."""
    dim = 16
    text_emb = nn.Embedding(200, dim)
    codec_emb = nn.Embedding(50, dim)

    talker = SimpleNamespace(
        device=torch.device("cpu"),
        get_text_embeddings=lambda: text_emb,
        get_input_embeddings=lambda: codec_emb,
        text_projection=nn.Identity(),
        get_rope_index=lambda attn: (torch.zeros((3, 1, attn.shape[1]), dtype=torch.long), None),
    )
    tcfg = SimpleNamespace(
        spk_id={"vivian": 5},
        codec_language_id={"english": 11},
        spk_is_dialect={"vivian": False},
        codec_think_id=1,
        codec_think_bos_id=2,
        codec_think_eos_id=3,
        codec_pad_id=4,
        codec_bos_id=5,
    )
    cfg = SimpleNamespace(
        tts_bos_token_id=10,
        tts_eos_token_id=11,
        tts_pad_token_id=12,
        talker_config=tcfg,
    )

    def _mock_tokenize(texts: list[str]) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for t in texts:
            if t.startswith("<|im_start|>user"):
                out.append(torch.tensor([[20, 21, 22, 23]], dtype=torch.long))
            elif t.startswith("<|im_start|>assistant"):
                out.append(torch.tensor([[1, 2, 3, 99, 98, 97]], dtype=torch.long))
            elif t.startswith("\n"):
                out.append(torch.tensor([[3, 42, 43]], dtype=torch.long))
            else:
                out.append(torch.tensor([[42, 43]], dtype=torch.long))
        return out

    mock_tts = SimpleNamespace(
        model=SimpleNamespace(talker=talker, config=cfg),
        _build_assistant_text=lambda t: f"<|im_start|>assistant\n{t}<|im_end|>\n<|im_start|>assistant\n",
        _build_instruct_text=lambda ins: f"<|im_start|>user\n{ins}<|im_end|>\n",
        _tokenize_texts=_mock_tokenize,
    )

    emb_no_ins, _, _, tgt_no_ins = bridge.prepare_qwen3_tts_instruct_talker_inputs(
        mock_tts, text="Hello world", instruct="", speaker="vivian", language="English"
    )
    emb_ins, mask_ins, pos_ins, tgt_ins = bridge.prepare_qwen3_tts_instruct_talker_inputs(
        mock_tts,
        text="Hello world",
        instruct="Speak warmly.",
        speaker="vivian",
        language="English",
    )

    assert emb_ins.shape[1] == emb_no_ins.shape[1] + 4
    assert tgt_ins == tgt_no_ins + 4
    assert tgt_ins == emb_ins.shape[1] - 3
    assert mask_ins.shape[1] == emb_ins.shape[1]
    assert pos_ins.shape == (3, 1, emb_ins.shape[1])


def test_prefill_only_hook_and_gain_calibration_cpu() -> None:
    """Verify hook perturbs prefill (`seq_len > 1`) only and skips decode (`seq_len == 1`)."""
    dim = 64
    layer = nn.Linear(dim, dim, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(dim))

    layers = nn.ModuleList([layer])
    h_hat = torch.randn(dim)
    mu_tts = torch.zeros(dim)

    prefill_x = torch.randn(1, 6, dim)
    decode_x = torch.randn(1, 1, dim)

    with bridge.PrefillStyleHookManager(layers, {0: (h_hat, mu_tts)}, gain=0.5) as mgr:
        prefill_y = layers[0](prefill_x)
        decode_y = layers[0](decode_x)

    assert mgr.prefill_calls == 1
    assert mgr.decode_calls == 1
    assert not torch.allclose(prefill_y, prefill_x)
    assert torch.allclose(decode_y, decode_x)

    # Verify calibration steps down across (0.65, 0.45, 0.25) when higher gains clip/silence.
    calls: list[float] = []

    def _fake_synth(**kwargs: Any) -> tuple[np.ndarray, int, float]:
        g = float(kwargs["gain"])
        calls.append(g)
        sr = 24000
        n = sr // 2
        if g >= 0.5:
            # Clipping failure
            return np.ones(n, dtype=np.float32), sr, 1.0
        # Healthy 0.15-RMS sine wave at lower gain
        t = np.arange(n, dtype=np.float32) / float(sr)
        return 0.15 * np.sin(2.0 * np.pi * 180.0 * t).astype(np.float32), sr, 1.0

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(bridge, "_synthesize_single_case", _fake_synth)
    try:
        chosen, info = bridge._calibrate_inject_gain(
            requested_gain=0.5,
            first_case={"case_id": "c0", "text": "hello", "emotion": "happy"},
            first_layer_vectors={4: (h_hat, mu_tts)},
            speaker="vivian",
            language="English",
            mock=True,
            tts=None,
            mock_net=None,
            emotion_centroids=None,
        )
    finally:
        monkeypatch.undo()

    assert chosen == pytest.approx(0.45)
    assert info["calibrated_gain"] == pytest.approx(0.45)
    assert calls == [0.5, 0.65, 0.45]


def test_pca256_bf16_wire_packet_quantization() -> None:
    """Verify `PCA256PacketMap` quantizes intermediate packets to `bfloat16` (`<= 512 bytes`)."""
    torch.manual_seed(7)
    x = torch.randn(120, 2048)
    q, _ = torch.linalg.qr(torch.randn(2048, 2048))
    y = x @ q

    pca_map = fit_centered_procrustes(x, y, rank_pca=256)
    pkt_map = bridge.PCA256PacketMap.from_fit(pca_map, y, rank=256)
    assert pkt_map.packet_rank <= 256
    assert pkt_map.packet_bytes <= 512

    packet = pkt_map.encode_packet_bf16(x[:4])
    assert packet.dtype == torch.bfloat16
    assert packet.shape == (4, pkt_map.packet_rank)
    assert packet.numel() // 4 * 2 <= 512

    recon = pkt_map.transform_via_wire(x[:4])
    assert recon.shape == (4, 2048)
    cos = torch.nn.functional.cosine_similarity(recon, y[:4], dim=-1).mean().item()
    assert cos > 0.99
