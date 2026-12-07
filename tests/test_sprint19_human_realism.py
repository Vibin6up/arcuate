"""CPU tests for Sprint 19: Emphasis Extraction, Null-Space Word Stress, & Seam Realism."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from arcuate.backends.audio_dsp import (
    AudioStudioPostProcessor,
    measure_packet_discontinuity,
    wola_crossfade_chunks,
)
from arcuate.backends.beta_expressive import (
    BetaExpressiveBackend,
    _TalkerVirtualPrefixContext,
    extract_emphasis_words,
)
from arcuate.live_server import _MockLiveTTS
from arcuate.psh_pivot import StallAudioBank, apply_glottal_cutoff_pcm


def test_extract_emphasis_words_strips_markdown_and_collects_focus_tokens() -> None:
    """Focus markers `*word*` / `**word**` produce clean spoken text and de-duped focus words."""
    clean, words = extract_emphasis_words(
        "The *critical* fix reduced **packet jitter** by *half*!"
    )
    assert "*" not in clean
    assert clean == "The critical fix reduced packet jitter by half!"
    assert words == ["critical", "packet", "jitter", "half"]

    plain, none_words = extract_emphasis_words("Already plain speech.")
    assert plain == "Already plain speech."
    assert none_words == []


def test_talker_virtual_prefix_applies_nullspace_stress_and_restores_generate() -> None:
    """_TalkerVirtualPrefixContext injects stress_shift only at stress_indices and cleans up."""
    captured: dict[str, torch.Tensor] = {}

    class _FakeTalker:
        def __init__(self) -> None:
            self.rope_deltas = 42

        def generate(self, **kwargs: Any) -> str:
            captured["inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()
            captured["attention_mask"] = kwargs["attention_mask"].detach().clone()
            return "ok"

    class _FakeModel:
        def __init__(self) -> None:
            self.talker = _FakeTalker()

    class _FakeTTS:
        def __init__(self) -> None:
            self.model = _FakeModel()

    tts = _FakeTTS()
    orig_gen = tts.model.talker.generate
    prefix = torch.full((1, 11, 8), 2.0, dtype=torch.float32)
    stress_shift = torch.ones((8,), dtype=torch.float32) * 0.5
    inp = torch.zeros((1, 5, 8), dtype=torch.float32)
    mask = torch.ones((1, 5), dtype=torch.long)

    with _TalkerVirtualPrefixContext(
        tts,
        prefix,
        stress_shift=stress_shift,
        stress_indices=[2, 4],
    ):
        res = tts.model.talker.generate(inputs_embeds=inp, attention_mask=mask)
        assert res == "ok"

    assert tts.model.talker.generate == orig_gen
    out_embeds = captured["inputs_embeds"]
    assert out_embeds.shape == (1, 16, 8)
    assert captured["attention_mask"].shape == (1, 16)
    # Tokens at prefix [0..10] == 2.0, non-stressed text token (11+1) == 0.0, stressed (11+2, 11+4) == 0.5
    assert torch.allclose(out_embeds[0, 0], torch.full((8,), 2.0))
    assert torch.allclose(out_embeds[0, 12], torch.zeros(8))
    assert torch.allclose(out_embeds[0, 13], torch.full((8,), 0.5))
    assert torch.allclose(out_embeds[0, 15], torch.full((8,), 0.5))


def test_wola_dsp_glottal_cutoff_and_stall_bank_seam_realism() -> None:
    """Verify glottal cutoff, StallAudioBank zero-ms lookup, and WOLA + DSP stability."""
    t = np.arange(4800, dtype=np.float32) / 24000.0
    a = 0.25 * np.sin(2.0 * np.pi * 190.0 * t)
    b = 0.25 * np.sin(2.0 * np.pi * 190.0 * (t + 0.002))  # phase mismatch jump

    seam = wola_crossfade_chunks(a[-336:], b[:336])
    joined_raw = np.concatenate([a, b])
    joined_wola = np.concatenate([a[:-336], seam, b[336:]])
    disc_raw = measure_packet_discontinuity(joined_raw, 4800)
    disc_wola = measure_packet_discontinuity(joined_wola, 4800 - 336)
    assert disc_raw["max_boundary_jump"] > 0.01
    assert disc_wola["max_boundary_jump"] <= disc_raw["max_boundary_jump"]
    assert np.all(np.isfinite(joined_raw)) and np.all(np.isfinite(joined_wola))

    dsp = AudioStudioPostProcessor(sample_rate=24000, target_sr=24000)
    processed = dsp.process(joined_wola)
    assert processed.shape == joined_wola.shape
    assert np.all(np.isfinite(processed))

    cut = apply_glottal_cutoff_pcm(a, pause_ms=80.0)
    assert cut.size > a.size and abs(float(cut[-1])) < 1e-3

    bank = StallAudioBank()
    first_cue = next(iter(bank.keys()))
    clip = bank.get_clip(first_cue, stretch_ratio=0.8)
    assert clip.size >= 480 and np.all(np.isfinite(clip))

    backend = BetaExpressiveBackend(enable_turn_ears=False, warm_stall_bank=False, stall_bank=bank)
    backend._tts = _MockLiveTTS()
    chunks: list[np.ndarray] = []
    backend.stream_clause_audio("Let's double check that!", "warm", "normal", chunks.append)
    assert sum(c.size for c in chunks) > 0
