"""CPU unit tests for Sprint-1 Shootout aggregation, reporting, and Qwen3-TTS compat helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from arcuate.backends.beta_expressive import (
    _patch_qwen3_tts_transformers5_compat,
    map_tone_rate_to_instruct,
)
from arcuate.bench.run_sprint1_shootout import (
    E2E_TURNS,
    _aggregate_backend_summary,
    _render_report,
    _summarize_series,
    aggregate_and_report,
)


def test_summarize_series_percentiles() -> None:
    """Verify percentile interpolation and summary statistics."""
    empty = _summarize_series([])
    assert empty["count"] == 0
    assert empty["p99"] == 0.0

    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    s = _summarize_series(vals)
    assert s["count"] == 5
    assert s["mean"] == 30.0
    assert s["p50"] == 30.0
    assert s["min"] == 10.0
    assert s["max"] == 50.0
    assert s["p95"] > s["p50"]
    assert s["p99"] >= s["p95"]


def test_patch_qwen3_tts_transformers5_compat_repairs_rope_and_cache() -> None:
    """Verify compat patch recomputes zeroed inv_freq and forwards `cache` as `past_key_values`."""

    class _DummyRope(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(rope_theta=10000.0)
            self.register_buffer("inv_freq", torch.zeros(4), persistent=False)
            self.original_inv_freq = self.inv_freq
            self.attention_scaling = 0.0

        def rope_init_fn(self, config: Any, device: torch.device) -> tuple[torch.Tensor, float]:
            del config
            return torch.tensor([1.0, 0.5, 0.25, 0.125], device=device), 1.0

    class _DummyTalker(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rotary_emb = _DummyRope()
            self.code_predictor = _DummyCodePred()
            self.seen_past_kv: Any = None

        def forward(self, past_key_values: Any = None, **kwargs: Any) -> Any:
            del kwargs
            self.seen_past_kv = past_key_values
            return past_key_values

    class _DummyCodePred(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rotary_emb = _DummyRope()
            self.seen_past_kv: Any = None

        def forward(self, past_key_values: Any = None, **kwargs: Any) -> Any:
            del kwargs
            self.seen_past_kv = past_key_values
            return past_key_values

    class _DummySpeechTok:
        def __init__(self) -> None:
            self.model = _DummyRope()

    tts = SimpleNamespace(
        model=SimpleNamespace(
            modules=lambda: [talker, talker.rotary_emb, talker.code_predictor, talker.code_predictor.rotary_emb],
            talker=(talker := _DummyTalker()),
            speech_tokenizer=_DummySpeechTok(),
        )
    )
    # Give tts.model a proper modules() returning all talker submodules.
    tts.model = torch.nn.Module()
    tts.model.talker = talker
    tts.model.speech_tokenizer = _DummySpeechTok()

    _patch_qwen3_tts_transformers5_compat(tts)
    assert torch.allclose(talker.rotary_emb.inv_freq, torch.tensor([1.0, 0.5, 0.25, 0.125]))
    assert torch.allclose(talker.code_predictor.rotary_emb.inv_freq, torch.tensor([1.0, 0.5, 0.25, 0.125]))
    assert torch.allclose(tts.model.speech_tokenizer.model.inv_freq, torch.tensor([1.0, 0.5, 0.25, 0.125]))
    assert talker.rotary_emb.attention_scaling == 1.0

    sentinel_cache = object()
    assert talker.forward(cache=sentinel_cache) is sentinel_cache
    assert talker.code_predictor.forward(cache=sentinel_cache) is sentinel_cache


def test_tone_aliases_for_if_bench() -> None:
    """Verify IF-Bench tone keys map cleanly without falling back to raw key names."""
    assert map_tone_rate_to_instruct("neutral_clear", "normal") == map_tone_rate_to_instruct("neutral", "normal")
    assert "measured" in map_tone_rate_to_instruct("serious_measured", "slow").lower()
    assert "curiosity" in map_tone_rate_to_instruct("curious_thoughtful", "normal").lower()


def test_aggregate_and_render_report_synthetic(tmp_path: Path) -> None:
    """Verify JSON aggregation and Markdown report rendering with synthetic stage outputs."""
    import json

    assert len(E2E_TURNS) == 5
    assert sum(1 for t in E2E_TURNS if not t["thinking"]) == 3
    assert sum(1 for t in E2E_TURNS if t["thinking"]) == 2

    cats = ("nonce_entities", "numeric_dates", "emotion_directives", "barge_in_resumption")
    beta_cases = []
    alpha_cases = []
    scored_beta = []
    scored_alpha = []
    for idx, cat in enumerate(cats):
        cid = f"case_{idx}"
        is_barge = cat == "barge_in_resumption"
        base_raw = {
            "case_id": cid,
            "category": cat,
            "tone": "warm_happy",
            "rate": "normal",
            "duration_s": 2.0,
            "ttfa_ms": 200.0 + idx * 10.0,
            "total_synth_ms": 900.0,
            "rtf": 0.45,
            "frame_latencies_ms": [0.1, 0.2, 0.3],
            "span_prefill_latencies_ms": [25.0],
            "barge_in_stop_latency_ms": 12.0 if is_barge else None,
            "spoken_ledger_text": "hello world",
            "model_text_tokens": 2,
            "peak_gpu1_vram_mib": 4500.0,
            "host_ram_delta_mib": 120.0,
        }
        beta_cases.append(base_raw)
        alpha_cases.append({**base_raw, "peak_gpu1_vram_mib": 18800.0})
        scored_row = {
            "case_id": cid,
            "category": cat,
            "tone": "warm_happy",
            "rate": "normal",
            "brain_oral_text": "hello world",
            "target_entities": ["hello"],
            "spoken_ledger_text": "hello world",
            "asr_text": "hello world" if idx != 0 else "goodbye",
            "fidelity": {
                "entity_wer": 0.0 if idx != 0 else 1.0,
                "span_em": 1.0 if idx != 0 else 0.0,
                "entity_recall": 1.0 if idx != 0 else 0.0,
                "matched": ["hello"] if idx != 0 else [],
                "missed": [] if idx != 0 else ["hello"],
            },
            "acoustics": {
                "f0_mean_hz": 140.0,
                "f0_std_hz": 20.0,
                "f0_iqr_hz": 25.0,
                "rms_db": -18.0,
                "seam_jerk": 1.5,
            },
            "barge_in": (
                {
                    "stop_latency_ms": 12.0,
                    "within_40ms": True,
                    "clean_halt": True,
                    "residual_energy_ratio": 0.0,
                }
                if is_barge
                else None
            ),
        }
        scored_beta.append(scored_row)
        scored_alpha.append(scored_row)

    (tmp_path / "beta_raw.json").write_text(
        json.dumps(
            {
                "backend_name": "beta_qwen3_tts",
                "load_ms": 2000.0,
                "load_gpu1_vram_mib": 4500,
                "load_torch_alloc_mib": 4100.0,
                "cases": beta_cases,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "alpha_raw.json").write_text(
        json.dumps(
            {
                "backend_name": "alpha_duetaspan",
                "load_ms": 8000.0,
                "load_gpu1_vram_mib": 18700,
                "load_torch_alloc_mib": 17500.0,
                "cases": alpha_cases,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "scorer_raw.json").write_text(
        json.dumps({"whisper_model": "turbo", "scored": {"beta": scored_beta, "alpha": scored_alpha}}),
        encoding="utf-8",
    )
    (tmp_path / "e2e_beta_raw.json").write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "turn_id": "e2e_fast_01",
                        "thinking": False,
                        "strata_ttft_ms": 180.0,
                        "preface_ms": None,
                        "first_oral_clause_ms": 290.0,
                        "strata_tok_per_s": 130.0,
                        "voice_ttfa_ms": 400.0,
                        "total_brain_to_voice_ms": 690.0,
                        "first_oral_brain_to_voice_ms": 690.0,
                        "duration_s": 2.4,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report_path = tmp_path / "SPRINT1_REPORT.md"
    doc = aggregate_and_report(
        out_dir=tmp_path,
        report_path=report_path,
        stage_telemetry=[
            {
                "stage": "beta",
                "elapsed_s": 10.0,
                "before": {"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 25000.0},
                "after": {"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 24900.0},
            }
        ],
        initial_snap={"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 25000.0},
        final_snap={"gpu0_used_mib": 23571, "gpu1_used_mib": 11, "host_mem_avail_mib": 24900.0},
    )
    assert (tmp_path / "shootout_metrics.json").is_file()
    assert report_path.is_file()
    md = report_path.read_text(encoding="utf-8")
    assert "Architecture Beta" in md
    assert "Architecture Alpha" in md
    assert "e2e_fast_01" in md
    assert doc["gpu0_guardrail"]["delta_mib"] == 0
