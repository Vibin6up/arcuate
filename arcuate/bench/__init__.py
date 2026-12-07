"""Benchmark suite and objective metrics for InjectFidelity-Bench (IF-Bench)."""
from __future__ import annotations

from .if_bench import (
    IFBenchCase,
    build_if_bench_dataset,
    render_human_prompts_with_qwen3_tts,
)
from .metrics import (
    compute_perceived_latency,
    normalize_for_entity_match,
    score_acoustics,
    score_barge_in,
    score_entity_fidelity,
    score_self_repair,
)

__all__ = [
    "IFBenchCase",
    "build_if_bench_dataset",
    "compute_perceived_latency",
    "normalize_for_entity_match",
    "render_human_prompts_with_qwen3_tts",
    "score_entity_fidelity",
    "score_acoustics",
    "score_barge_in",
    "score_self_repair",
]
