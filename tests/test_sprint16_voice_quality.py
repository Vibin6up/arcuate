"""Sprint 16 tests: WOLA crossfade, Studio DSP, curated 8-voice library, cloner, and Kokoro backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from arcuate.backends.audio_dsp import (
    AudioStudioPostProcessor,
    measure_packet_discontinuity,
    wola_crossfade_chunks,
)
from arcuate.backends.beta_expressive import BetaExpressiveBackend
from arcuate.backends.kokoro_backend import KokoroBackend
from arcuate.backends.voice_library import VoiceLibrary, sanitize_voice_id
from arcuate.platonic.slot_isolated_tts import (
    DEFAULT_BRAIN_LAYER,
    SlotIsolatedPrefixChart,
)
from arcuate.platonic.brain_to_tts_bridge import PCA256PacketMap
from arcuate.platonic.procrustes import PlatonicMap, WhitenedPlatonicMap


def test_wola_crossfade_and_studio_dsp_remove_discontinuity_clicks() -> None:
    """Verify raised-cosine WOLA eliminates packet seam jumps and DSP runs cleanly."""
    t = np.arange(1920, dtype=np.float32) / 24000.0
    a = 0.35 * np.sin(2.0 * np.pi * 220.0 * t)
    b = 0.35 * np.sin(2.0 * np.pi * 220.0 * t + 1.8)  # sudden phase jump!

    hard_joined = np.concatenate([a, b])
    hard_stats = measure_packet_discontinuity(hard_joined, 1920)

    overlap = 336  # 14 ms
    blended = wola_crossfade_chunks(a[-overlap:], b[:overlap])
    smooth_joined = np.concatenate([a[:-overlap], blended, b[overlap:]])
    # Boundary center lies near 1920 - overlap//2, or compare max diff across transition region
    trans_diff = float(np.max(np.abs(np.diff(smooth_joined[1920 - overlap - 2 : 1920 + 2]))))
    assert hard_stats["max_boundary_jump"] > 0.25
    assert trans_diff < hard_stats["max_boundary_jump"] * 0.25

    dsp = AudioStudioPostProcessor(sample_rate=24000, target_sr=48000, enable_eq=True)
    y_48k = dsp.process(smooth_joined)
    assert y_48k.dtype == np.float32
    assert y_48k.size == smooth_joined.size * 2
    assert float(np.max(np.abs(y_48k))) <= 0.941


def test_voice_library_curates_eight_voices_and_clones_on_demand(tmp_path: Path) -> None:
    """Verify 8 curated voices build cleanly and on-demand custom cloning registers & deletes."""
    lib = VoiceLibrary(root_dir=tmp_path)
    voices = lib.ensure_curated_voices()
    assert len(voices) == 8
    ids = {v.voice_id for v in voices}
    assert {"hermes_warm_male", "aria_warm_female", "grit_action", "sterling_suave"}.issubset(ids)

    # Create a clean 1.5s 16 kHz voiced test clip and register as an on-demand clone.
    t = np.arange(24000, dtype=np.float32) / 16000.0
    pcm = (0.15 * np.sin(2.0 * np.pi * 145.0 * t) + 0.05 * np.sin(2.0 * np.pi * 290.0 * t)).astype(np.float32)
    cloned = lib.register_cloned_voice(
        name="Test Custom Clone",
        pcm=pcm,
        sample_rate=16000,
        ref_text="Testing on-demand custom voice cloning.",
    )
    assert cloned.voice_id == sanitize_voice_id("Test Custom Clone")
    assert cloned.is_custom_clone is True
    assert Path(cloned.ref_wav_path).is_file()
    assert cloned.duration_s >= 0.8

    assert lib.delete_custom_voice(cloned.voice_id) is True
    assert lib.get(cloned.voice_id) is None
    assert lib.delete_custom_voice("hermes_warm_male") is False


def test_kokoro_backend_streams_clean_audio_if_weights_present() -> None:
    """Verify Kokoro-v1.0 ONNX backend synthesizes clean 24 kHz audio."""
    k = KokoroBackend(voice="am_michael", enable_studio_dsp=True)
    if not k.available_on_disk():
        return
    chunks: list[np.ndarray] = []
    stats = k.stream_clause_audio(
        "Hello! Testing Kokoro streaming quality.",
        tone="warm",
        rate="normal",
        on_pcm_chunk=chunks.append,
    )
    assert len(chunks) >= 1
    assert stats["ttfa_ms"] > 0.0
    joined = np.concatenate(chunks, axis=0)
    assert joined.size > 8000
    k.close()


def test_double_instruct_suppressed_with_platonic_prefix_and_contrastive_alpha() -> None:
    """Verify active Platonic prefix suppresses duplicate text instruct and contrastive centering works."""
    recorded_instruct_ids: list[object] = []

    class _MockHookTalker(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rope_deltas = None

        def generate(self, **kwargs: object) -> None:
            pass

    class _MockModel:
        def __init__(self) -> None:
            self.talker = _MockHookTalker()
            self.speech_tokenizer = type("ST", (), {"model": type("M", (), {"decoder": lambda _x: None, "output_sample_rate": 24000})()})()

        def generate(self, **kwargs: object) -> None:
            recorded_instruct_ids.append(kwargs.get("instruct_ids"))

    class _MockTTS:
        def __init__(self) -> None:
            self.model = _MockModel()

        def _tokenize_texts(self, texts: list[str]) -> list[torch.Tensor]:
            return [torch.ones((1, max(1, len(t))), dtype=torch.long) for t in texts]

        def _build_assistant_text(self, text: str) -> str:
            return text

        def _build_instruct_text(self, instruct: str) -> str:
            return instruct

        def _validate_languages(self, _l: list[str]) -> None:
            pass

        def _validate_speakers(self, _s: list[str]) -> None:
            pass

        def _merge_generate_kwargs(self, **kw: object) -> dict[str, object]:
            return dict(kw)

    backend = BetaExpressiveBackend(enable_turn_ears=False, streaming=True, warm_stall_bank=False)
    backend._tts = _MockTTS()

    # With Platonic prefix active and allow_dual_instruct=False -> instruct_ids MUST be [None]!
    prefix = torch.zeros((1, 4, 8), dtype=torch.float32)
    backend.stream_clause_audio("Hi there.", tone="warm", platonic_prefix_embeds=prefix)
    assert recorded_instruct_ids[-1] == [None]

    # Without Platonic prefix -> normal instruct prompt is tokenized.
    backend.stream_clause_audio("Hi there.", tone="warm", platonic_prefix_embeds=None)
    assert recorded_instruct_ids[-1] != [None]

    # Contrastive slot centering alters normalized output relative to alpha=0.0 cleanly.
    wm = WhitenedPlatonicMap(
        mu_a=torch.zeros(4),
        mu_b=torch.zeros(8),
        operator=torch.eye(4, 8),
        alpha=0.0,
        gamma=1.0,
        scale=1.0,
    )
    slot_256_tuple = tuple(
        PCA256PacketMap(
            pca_map=PlatonicMap(
                mu_a=torch.zeros(4, dtype=torch.float64),
                mu_b=torch.linspace(0.0, 0.5 + 0.2 * idx, 8, dtype=torch.float64),
                rotation=torch.eye(4, 8, dtype=torch.float64),
                scale=1.0,
            ),
            mu_b=torch.linspace(0.0, 0.5 + 0.2 * idx, 8, dtype=torch.float64),
            basis_b=torch.eye(8, 4, dtype=torch.float64),
            packet_rank=4,
            packet_bytes=8,
        )
        for idx in range(6)
    )
    chart = SlotIsolatedPrefixChart(
        e_open=torch.zeros((1, 3, 8)),
        e_close=torch.zeros((1, 2, 8)),
        native_rms=0.05,
        slot_maps_full=tuple(wm for _ in range(6)),
        slot_maps_256=slot_256_tuple,
        layer_brain=DEFAULT_BRAIN_LAYER,
    )
    p0 = chart.predict_prefix(torch.ones(4), use_512b_wire=True, contrastive_alpha=0.0)
    p1 = chart.predict_prefix(torch.ones(4), use_512b_wire=True, contrastive_alpha=0.4)
    assert not torch.allclose(p0, p1)
