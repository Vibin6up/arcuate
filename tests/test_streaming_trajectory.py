"""CPU unit and end-to-end mock tests for ``arcuate.platonic.streaming_trajectory``."""

from __future__ import annotations

import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch

from arcuate.backends.beta_expressive import split_clauses
from arcuate.platonic import streaming_trajectory as st


def test_two_clause_pivot_cases_structure_and_lexical_neutrality() -> None:
    """Verify 16 balanced pivot cases with strictly neutral lexical clauses and B2 splitting."""
    cases = st.TWO_CLAUSE_PIVOT_CASES
    assert len(cases) == 16

    counts: dict[str, int] = {}
    forbidden_emotion_words = {
        "calm",
        "urgent",
        "urgently",
        "hurry",
        "emergency",
        "sad",
        "sorrow",
        "excited",
        "thrilled",
        "happy",
        "whisper",
        "quietly",
        "hush",
        "confident",
        "hesitant",
        "uncertain",
        "sorry",
        "afraid",
        "wonderful",
        "terrible",
    }

    required_keys = {
        "case_id",
        "transition",
        "emotion_1",
        "emotion_2",
        "clause_1",
        "clause_2",
        "full_text",
        "brain_context_1",
        "brain_context_2",
        "oracle_instruct_1",
        "oracle_instruct_2",
    }
    for case in cases:
        assert required_keys.issubset(case.keys())
        counts[case["transition"]] = counts.get(case["transition"], 0) + 1
        assert case["oracle_instruct_1"] != case["oracle_instruct_2"]
        assert case["brain_context_1"] != case["brain_context_2"]

        for clause in (case["clause_1"], case["clause_2"]):
            tokens = set(re.findall(r"[a-z]+", clause.lower()))
            assert not (tokens & forbidden_emotion_words), f"Non-neutral token in: {clause}"

        clauses = split_clauses(case["full_text"], min_first_clause_chars=24)
        assert clauses == [case["clause_1"], case["clause_2"]]

    assert counts == {t: 4 for t in st.TRANSITION_TYPES}


def test_velocity_trajectory_mapper_sharpening_and_512b_wire_packing() -> None:
    """Verify 512-B bf16 wire packing, z_k + lambda_v * (z_k - z_{k-1}), clamping, and [1, 11, 2048] projection."""
    torch.manual_seed(42)
    anchors = torch.randn(48, 2048, dtype=torch.float32)
    emotions = ["calm", "urgent", "sad", "excited", "whisper", "confident"] * 8
    mapper = st.VelocityTrajectoryMapper.from_brain_states(
        anchor_states=anchors,
        anchor_emotions=emotions,
        lambda_v=0.45,
        seed=42,
    )

    # 1. Verify exact 512-byte bf16 packet packing (256 * 2 bytes).
    h1 = torch.randn(2048, dtype=torch.float32)
    h2 = torch.randn(2048, dtype=torch.float32)
    pkt1 = mapper.encode_key_512b(h1)
    assert pkt1.dtype == torch.bfloat16
    assert tuple(pkt1.shape) == (256,)
    assert pkt1.numel() * pkt1.element_size() == 512

    # 2. Verify exact velocity sharpening formula: z_k + lambda_v * (z_k - z_{k-1}).
    z1 = torch.linspace(-0.5, 0.5, 256, dtype=torch.float32)
    z2 = torch.linspace(0.8, -0.4, 256, dtype=torch.float32)
    expected_z2_sharp = z2 + 0.45 * (z2 - z1)
    actual_z2_sharp = mapper.sharpen_key(z2, z1)
    assert torch.allclose(mapper.sharpen_key(z1, None), z1, atol=1e-6)
    assert torch.allclose(actual_z2_sharp, expected_z2_sharp, atol=1e-5)

    # 3. Verify outlier deltas are cleanly clamped.
    huge_z2 = torch.full((256,), 500.0, dtype=torch.float32)
    clamped = mapper.sharpen_key(huge_z2, torch.zeros(256, dtype=torch.float32))
    vel_applied = clamped - huge_z2
    assert float(torch.linalg.norm(vel_applied).item()) <= st.DEFAULT_MAX_VELOCITY_NORM + 1e-4
    assert float(torch.max(torch.abs(vel_applied)).item()) <= st.DEFAULT_VELOCITY_CLAMP + 1e-4

    # 4. Verify clause trajectory streaming output shapes and 512-B packets.
    traj = mapper.map_clause_trajectory([h1, h2], velocity_boost=True)
    assert len(traj) == 2
    for step in traj:
        assert step["packet_bytes"] == 512
        assert step["packet_bf16"].dtype == torch.bfloat16
        assert tuple(step["packet_bf16"].shape) == (256,)
        assert tuple(step["prefix_embeds"].shape) == (1, 11, 2048)

    expected_traj_sharp = traj[1]["z_static"] + 0.45 * (traj[1]["z_static"] - traj[0]["z_static"])
    assert torch.allclose(traj[1]["z_sharpened"], expected_traj_sharp, atol=2e-2)


def test_duck_typed_backend_prefix_integration() -> None:
    """Verify `_synthesize_clause_with_backend` uses `set_active_platonic_prefix` and resets to None."""
    seen_prefixes: list[Any] = []
    seen_instructs: list[str] = []

    class _FakeBackend:
        speaker = "ryan"
        language = "English"
        streaming = True

        def set_active_platonic_prefix(self, prefix: Any) -> None:
            seen_prefixes.append(prefix)

        def _supports_packet_streaming(self) -> bool:
            return True

        def _stream_custom_voice_packets(
            self,
            text: str,
            speaker: str,
            language: str,
            instruct: str,
            on_pcm_chunk: Any,
        ) -> dict[str, Any]:
            del text, speaker, language
            seen_instructs.append(instruct)
            on_pcm_chunk(np.ones(1920, dtype=np.float32) * 0.1)
            return {"ttfa_ms": 42.0, "elapsed_ms": 80.0}

    prefix = torch.randn(1, 11, 2048)
    pcm, ttfa_ms, elapsed_ms = st._synthesize_clause_with_backend(
        _FakeBackend(),
        clause_text="Check the eastern corridor sensors.",
        instruct="",
        prefix_embeds=prefix,
    )
    assert pcm.shape == (1920,)
    assert ttfa_ms == pytest.approx(42.0)
    assert elapsed_ms >= 0.0
    assert seen_instructs == [""]
    assert len(seen_prefixes) == 2
    assert seen_prefixes[0] is prefix
    assert seen_prefixes[1] is None


def test_slot_isolated_chart_file_and_beta_backend_integration(tmp_path: Path) -> None:
    """Verify loading Worker 1's `SlotIsolatedPrefixChart` `.pt` and Worker 7's `BetaExpressiveBackend`."""
    from arcuate.backends.beta_expressive import BetaExpressiveBackend
    from arcuate.platonic.slot_isolated_tts import (
        fit_slot_isolated_prefix_chart,
        save_slot_prefix_chart,
    )

    torch.manual_seed(7)
    n_anchors, dim = 40, 2048
    brain_anchors = torch.randn(n_anchors, dim, dtype=torch.float32)
    slot_targets = torch.randn(n_anchors, 6, dim, dtype=torch.float32) * 0.1
    e_open = torch.randn(1, 3, dim, dtype=torch.float32) * 0.1
    e_close = torch.randn(1, 2, dim, dtype=torch.float32) * 0.1
    chart = fit_slot_isolated_prefix_chart(
        brain_anchor_states=brain_anchors,
        slot_targets=slot_targets,
        e_open=e_open,
        e_close=e_close,
        layer_brain=14,
    )
    chart_path = save_slot_prefix_chart(chart, tmp_path / "slot_prefix_chart.pt")

    loaded_chart = st._try_load_external_slot_chart(chart_path)
    mapper = st.VelocityTrajectoryMapper.from_brain_states(
        anchor_states=brain_anchors,
        slot_chart=loaded_chart,
        lambda_v=0.45,
        seed=7,
    )
    traj = mapper.map_clause_trajectory([brain_anchors[0], brain_anchors[1]], velocity_boost=True)
    assert len(traj) == 2
    assert tuple(traj[0]["prefix_embeds"].shape) == (1, 11, 2048)
    assert tuple(traj[1]["prefix_embeds"].shape) == (1, 11, 2048)

    backend = BetaExpressiveBackend(warm_stall_bank=False, enable_turn_ears=False, streaming=False)
    cfg = backend.set_runtime_config(st.B2_OPTIMAL_CONFIG)
    assert cfg["first_packet_frames"] == 1
    assert cfg["packet_frames"] == 7
    assert cfg["min_first_clause_chars"] == 24
    assert cfg["crossfade_ms"] == pytest.approx(11.0)

    backend._tts = SimpleNamespace(
        generate_custom_voice=lambda **_kw: ([np.zeros(2400, dtype=np.float32)], 24000)
    )
    pcm, ttfa_ms, _ = st._synthesize_clause_with_backend(
        backend,
        clause_text="Check the eastern corridor sensors.",
        instruct="",
        prefix_embeds=traj[1]["prefix_embeds"],
    )
    assert pcm.shape == (2400,)
    assert ttfa_ms >= 0.0
    assert backend._resolve_platonic_prefix() is None


def test_mock_run_sprint8_trajectory_eval_end_to_end(tmp_path: Path) -> None:
    """Run `--mock` Sprint 8 CLI and verify 80 WAVs and streaming > static & shuffled."""
    out_dir = tmp_path / "sprint6_9_mock"
    slot_chart = out_dir / "slot_prefix_chart.pt"

    rc = st.main(
        [
            "--out-dir",
            str(out_dir),
            "--slot-chart",
            str(slot_chart),
            "--mock",
        ]
    )
    assert rc == 0

    metrics_path = out_dir / "sprint8_trajectory_metrics.json"
    assert metrics_path.is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    assert metrics["mock"] is True
    assert metrics["n_cases"] == 16
    assert metrics["n_wavs_written"] == 80
    assert metrics["warm_stall_bank"] is False
    assert metrics["packet_bytes_per_clause"] == 512
    assert metrics["prefix_shape"] == [1, 11, 2048]

    b2_cfg = metrics["b2_optimal_config"]
    assert b2_cfg["first_packet_frames"] == 1
    assert b2_cfg["packet_frames"] == 7
    assert b2_cfg["min_first_clause_chars"] == 24
    assert b2_cfg["crossfade_ms"] == pytest.approx(11.0)

    expected_arms = {
        "flat_neutral",
        "static_turn_key",
        "shuffled_trajectory_control",
        "streaming_trajectory_512b",
        "oracle_clause_instruct",
    }
    arms = metrics["arms"]
    assert set(arms.keys()) == expected_arms

    required_case_fields = {
        "case_id",
        "transition",
        "delta_f0",
        "delta_rms",
        "delta_iqr",
        "delta_centroid",
        "boundary_seam_jerk",
        "ttfa_ms",
        "wer_vs_text",
        "wav_path",
    }
    total_wavs = 0
    for arm_name in expected_arms:
        arm_dir = out_dir / "wavs_sprint8_traj" / arm_name
        wavs = sorted(arm_dir.glob("*.wav"))
        assert len(wavs) == 16
        total_wavs += len(wavs)

        arm_row = arms[arm_name]
        assert arm_row["n_cases"] == 16
        assert len(arm_row["cases"]) == 16
        for row in arm_row["cases"]:
            assert required_case_fields.issubset(row.keys())
            wav_p = Path(row["wav_path"])
            assert wav_p.is_file()
            audio, sr = sf.read(str(wav_p), dtype="float32")
            assert sr == 24000
            assert len(audio) > 24000
            assert row["wer_vs_text"] == 0.0
    assert total_wavs == 80

    stream_cos = arms["streaming_trajectory_512b"]["intra_turn_contrast_cosine"]
    static_cos = arms["static_turn_key"]["intra_turn_contrast_cosine"]
    shuf_cos = arms["shuffled_trajectory_control"]["intra_turn_contrast_cosine"]
    oracle_cos = arms["oracle_clause_instruct"]["intra_turn_contrast_cosine"]

    assert oracle_cos == pytest.approx(1.0, abs=1e-6)
    assert stream_cos > static_cos + 0.35
    assert stream_cos > shuf_cos + 0.50
    assert arms["streaming_trajectory_512b"]["pivot_flip_accuracy_pct"] >= 75.0
