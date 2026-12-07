"""CPU unit tests for `arcuate.platonic.whisper_ear_bridge`."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import torch

from arcuate.platonic import whisper_ear_bridge as web


def _make_sine_pcm_16k(
    duration_ms: float,
    freq_hz: float = 180.0,
    amp: float = 0.05,
    sr: int = web.WHISPER_SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a deterministic 16 kHz mono float32 sine wave."""
    n = max(1, int(round(sr * (duration_ms / 1000.0))))
    t = np.arange(n, dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_overlap_intent_backchannels_never_abort_tts() -> None:
    """All cooperative backchannels and short low-energy acks yield 0% false cuts."""
    low_pcm = _make_sine_pcm_16k(240.0, freq_hz=175.0, amp=0.03)
    for phrase in sorted(web.BACKCHANNEL_PHRASES):
        for text in (phrase, f"{phrase.title()}!"):
            res = web.classify_overlap_intent(
                low_pcm, duration_ms=280.0, partial_text=text, is_agent_running=True
            )
            assert res["intent"] == "backchannel", f"Failed on {text!r}: {res}"
            assert res["should_abort_tts"] is False
            assert res["should_steer_agent"] is False
            assert res["duck_gain"] == pytest.approx(0.85)
            assert res["duck_ms"] > 0.0

    # Short low-energy < 360 ms voiced ack with empty partial transcript
    short_ack = _make_sine_pcm_16k(220.0, freq_hz=190.0, amp=0.03)
    res_empty = web.classify_overlap_intent(
        short_ack, duration_ms=220.0, partial_text="", is_agent_running=True
    )
    assert res_empty["intent"] == "backchannel"
    assert res_empty["should_abort_tts"] is False
    assert res_empty["duck_gain"] == pytest.approx(0.85)


def test_overlap_intent_hard_stops_abort_tts() -> None:
    """Imperative stop phrases and sudden high-RMS short stops trigger hard_stop."""
    mod_pcm = _make_sine_pcm_16k(300.0, freq_hz=210.0, amp=0.08)
    for phrase in sorted(web.HARD_STOP_PHRASES):
        res = web.classify_overlap_intent(
            mod_pcm, duration_ms=320.0, partial_text=phrase, is_agent_running=True
        )
        assert res["intent"] == "hard_stop", f"Failed on {phrase!r}: {res}"
        assert res["should_abort_tts"] is True
        assert res["should_steer_agent"] is False
        assert res["duck_gain"] == pytest.approx(0.0)
        assert res["duck_ms"] == pytest.approx(0.0)

    # Sudden high-RMS short stop without steering clause or text
    loud_stop = _make_sine_pcm_16k(180.0, freq_hz=260.0, amp=0.40)
    res_loud = web.classify_overlap_intent(
        loud_stop, duration_ms=180.0, partial_text="", is_agent_running=True
    )
    assert res_loud["intent"] == "hard_stop"
    assert res_loud["should_abort_tts"] is True
    assert res_loud["should_steer_agent"] is False
    assert res_loud["duck_gain"] == pytest.approx(0.0)


def test_overlap_intent_steer_triggers_abort_and_steer() -> None:
    """Multi-word corrective/redirecting utterances classify cleanly as steer."""
    steer_pcm = _make_sine_pcm_16k(900.0, freq_hz=185.0, amp=0.10)
    steer_utterances = (
        "wait check port 8020 instead",
        "actually use the second gpu",
        "change that response to bullet points",
        "no check the latency numbers first",
        "hold on compare the baseline numbers",
    )
    for text in steer_utterances:
        res = web.classify_overlap_intent(
            steer_pcm, duration_ms=850.0, partial_text=text, is_agent_running=True
        )
        assert res["intent"] == "steer", f"Failed on {text!r}: {res}"
        assert res["should_abort_tts"] is True
        assert res["should_steer_agent"] is True
        assert res["duck_gain"] == pytest.approx(0.0)


def test_personal_voice_calibrator_speed_and_accuracy_improvement() -> None:
    """PersonalVoiceCalibrator adapts unseen speaker shift+scale in <50 ms and boosts accuracy."""
    rng = np.random.default_rng(17)
    dim = 512
    n_classes = len(web.WHISPER_AFFECT_LABELS)
    centers = torch.from_numpy(
        rng.normal(0.0, 1.0, size=(n_classes, dim)).astype(np.float32)
    )
    centers = centers - centers.mean(dim=0, keepdim=True)
    base_mean = torch.zeros(dim, dtype=torch.float32)
    base_std = torch.ones(dim, dtype=torch.float32)
    offsets = {lbl: centers[idx] for idx, lbl in enumerate(web.WHISPER_AFFECT_LABELS)}

    # Unseen speaker has a directional voice baseline (sounds sad/low-energy by default)
    # plus narrowed dynamic range.
    spk_bias = (
        1.4 * offsets["sad"]
        + torch.from_numpy(rng.normal(0.0, 0.8, size=dim).astype(np.float32))
    )
    spk_scale = 0.55

    cal_labels = ["urgent", "warm", "sad", "calm"]
    cal_embeds = torch.stack(
        [
            spk_bias
            + spk_scale * offsets[lbl]
            + 0.10 * torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
            for lbl in cal_labels
        ],
        dim=0,
    )

    calibrator = web.PersonalVoiceCalibrator(
        dim=dim,
        base_mean=base_mean,
        base_std=base_std,
        base_emotion_offsets=offsets,
    )
    # Identity before fitting.
    probe_raw = spk_bias + spk_scale * offsets["excited"]
    assert torch.allclose(calibrator.transform(probe_raw), probe_raw, atol=1e-6)

    fit_stats = calibrator.fit_calibration(cal_embeds, cal_labels)
    assert fit_stats["calibrated"] is True
    assert fit_stats["num_utterances"] == 4
    assert fit_stats["fit_ms"] < 50.0

    # Evaluate classification against base centroids on held-out utterances (including unseen labels).
    def _nearest_label(vec: torch.Tensor) -> str:
        sims = {
            lbl: float(torch.nn.functional.cosine_similarity(vec, c, dim=0).item())
            for lbl, c in offsets.items()
        }
        return max(sims, key=lambda k: sims[k])

    raw_correct = 0
    cal_correct = 0
    total = 0
    for lbl in web.WHISPER_AFFECT_LABELS:
        for _ in range(5):
            test_vec = (
                spk_bias
                + spk_scale * offsets[lbl]
                + 0.12 * torch.from_numpy(rng.standard_normal(dim).astype(np.float32))
            )
            if _nearest_label(test_vec) == lbl:
                raw_correct += 1
            adapted = calibrator.transform(test_vec)
            assert isinstance(adapted, torch.Tensor)
            if _nearest_label(adapted) == lbl:
                cal_correct += 1
            total += 1

    assert cal_correct > raw_correct
    assert cal_correct / total >= 0.90

    # State dict roundtrip & reset behavior.
    restored = web.PersonalVoiceCalibrator.from_state_dict(calibrator.state_dict())
    assert torch.allclose(restored.transform(probe_raw), calibrator.transform(probe_raw), atol=1e-6)
    calibrator.reset()
    assert calibrator.is_calibrated is False
    assert torch.allclose(calibrator.transform(probe_raw), probe_raw, atol=1e-6)


def test_whisper_encoder_dims_and_forward_hooks_cpu() -> None:
    """Verify mock 384/512/1280-D specs, GPU-1 guard, and real AudioEncoder 25/50/75% hooks."""
    from whisper.model import AudioEncoder

    for name, expected_dim in (("tiny", 384), ("base", 512), ("large-v3-turbo", 1280)):
        eng = web.WhisperEarEngine(model_name=name, mock=True)
        assert eng.encoder_dim == expected_dim
        assert len(eng.hook_block_indices) == 3
        assert eng.feat_dim == 6 * expected_dim
        eng.close()

    with pytest.raises(ValueError, match="cuda:1"):
        web.WhisperEarEngine(model_name="tiny", device="cuda:1", mock=False)

    # Exercise real Whisper AudioEncoder residual-block forward hooks on CPU without downloads.
    n_layers = 8
    n_state = 64
    encoder = AudioEncoder(n_mels=80, n_ctx=1500, n_state=n_state, n_head=2, n_layer=n_layers)
    encoder.eval()

    hook_indices = web._compute_hook_indices(n_layers)
    assert hook_indices == (2, 4, 6)

    captured: dict[int, torch.Tensor] = {}
    handles = []
    for slot, idx in enumerate(hook_indices):
        def _mk(s: int):
            return lambda _m, _in, out: captured.__setitem__(s, out.detach())
        handles.append(encoder.blocks[idx].register_forward_hook(_mk(slot)))

    try:
        mel = torch.randn(1, 80, 3000, dtype=torch.float32)
        with torch.inference_mode():
            _ = encoder(mel)
        assert set(captured.keys()) == {0, 1, 2}
        voiced_mask = torch.zeros(100, dtype=torch.bool)
        voiced_mask[10:60] = True
        summary = web.summarize_hooked_blocks(
            [captured[0], captured[1], captured[2]],
            voiced_enc_mask=voiced_mask,
            n_active_enc=100,
        )
        assert summary.shape == (6 * n_state,)
        assert torch.isfinite(summary).all()
    finally:
        for h in handles:
            h.remove()


def test_crc32_and_bf16_packet_roundtrip() -> None:
    """Verify exact 512-byte bf16 packet packing, CRC-32 validation, and corruption detection."""
    rng = np.random.default_rng(101)
    vec = rng.normal(0.0, 1.0, size=256).astype(np.float32)
    pkt_bytes, crc = web.pack_ear_key_bf16(vec)
    assert isinstance(pkt_bytes, bytes)
    assert len(pkt_bytes) == 512

    unpacked = web.unpack_ear_key_bf16(pkt_bytes, expected_crc32=crc)
    assert unpacked.shape == (256,)
    assert unpacked.dtype == np.float32
    assert np.allclose(unpacked, vec, rtol=1e-2, atol=1e-2)

    corrupted = bytearray(pkt_bytes)
    corrupted[17] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-32 mismatch"):
        web.unpack_ear_key_bf16(bytes(corrupted), expected_crc32=crc)


def test_rolling_250ms_streaming_eot_latency_and_chart_persistence(tmp_path: Path) -> None:
    """Verify rolling 250 ms feed, EOT < 60 ms, 512-B Ear key, calibration, and chart save/load."""
    engine = web.WhisperEarEngine(model_name="large-v3-turbo", mock=True, seed=42)

    # Feed 3 chunks of 250 ms (4000 samples each) + 125 ms tail (2000 samples).
    chunk_250ms = _make_sine_pcm_16k(250.0, freq_hz=240.0, amp=0.12)
    tail_125ms = _make_sine_pcm_16k(125.0, freq_hz=260.0, amp=0.10)

    # Small sub-250 ms chunk does not trigger rolling decode yet.
    half_chunk = chunk_250ms[:2000]
    feed_half = engine.feed_pcm_16k(half_chunk)
    assert feed_half["ready_for_step"] is False
    step_half = engine.step_rolling_decode()
    assert step_half["updated"] is False

    engine.feed_pcm_16k(chunk_250ms[2000:])
    step1 = engine.step_rolling_decode()
    assert step1["updated"] is True
    assert len(step1["partial_text"].split()) >= 1

    engine.feed_pcm_16k(chunk_250ms)
    step2 = engine.step_rolling_decode()
    assert step2["updated"] is True
    assert len(step2["partial_text"].split()) >= len(step1["partial_text"].split())

    engine.feed_pcm_16k(tail_125ms)
    t0 = time.perf_counter()
    eot_res = engine.finalize_on_eot()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    assert wall_ms < 60.0
    assert eot_res["total_eot_ms"] < 60.0
    assert eot_res["extract_ms"] < 60.0
    assert eot_res["ear_key_bytes"] == 512
    assert len(eot_res["packet_bytes"]) == 512
    assert eot_res["emotion"] in web.WHISPER_AFFECT_LABELS
    assert 0.0 < eot_res["confidence"] <= 1.0
    assert set(eot_res["affect_probs"].keys()) == set(web.WHISPER_AFFECT_LABELS)
    assert sum(eot_res["affect_probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert isinstance(eot_res["transcript"], str) and len(eot_res["transcript"]) > 0

    # CRC-32 roundtrip on emitted packet
    coords = web.unpack_ear_key_bf16(
        eot_res["packet_bytes"], expected_crc32=eot_res["packet_crc32"]
    )
    assert coords.shape == (256,)

    # Stream must have reset cleanly on EOT.
    assert engine._total_samples == 0
    assert engine._partial_transcript == ""

    # Personal voice calibration via engine PCM helper runs in < 50 ms.
    cal_pcm = [
        _make_sine_pcm_16k(400.0, freq_hz=250.0, amp=0.14),
        _make_sine_pcm_16k(500.0, freq_hz=150.0, amp=0.05),
        _make_sine_pcm_16k(450.0, freq_hz=180.0, amp=0.08),
    ]
    cal_info = engine.fit_personal_voice_calibration(cal_pcm, ["urgent", "sad", "calm"])
    assert cal_info["calibrated"] is True
    assert cal_info["fit_ms"] < 50.0

    # Save & load WhisperEarChart roundtrip.
    chart_path = tmp_path / "whisper_ear_chart.pt"
    saved = web.save_whisper_ear_chart(engine.chart, chart_path)
    assert saved == chart_path
    assert chart_path.is_file()

    loaded_chart = web.load_whisper_ear_chart(chart_path)
    assert loaded_chart.model_name == engine.chart.model_name
    assert loaded_chart.encoder_dim == engine.chart.encoder_dim
    assert loaded_chart.packet_rank == engine.chart.packet_rank
    assert loaded_chart.wire_bytes == 512

    engine2 = web.WhisperEarEngine(
        model_name="large-v3-turbo", mock=True, chart=loaded_chart, seed=42
    )
    probe = _make_sine_pcm_16k(600.0, freq_hz=235.0, amp=0.15)
    engine.calibrator.reset()
    out1 = engine.extract_ear_key(probe)
    out2 = engine2.extract_ear_key(probe)
    assert out1["packet_bytes"] == out2["packet_bytes"]
    assert out1["packet_crc32"] == out2["packet_crc32"]
    assert out1["emotion"] == out2["emotion"]
    assert out1["confidence"] == pytest.approx(out2["confidence"], abs=1e-6)
    engine.close()
    engine2.close()
