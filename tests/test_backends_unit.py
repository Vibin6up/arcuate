"""Lightweight unit tests for Architecture Alpha and Architecture Beta backends."""

from __future__ import annotations

from pathlib import Path
import sys
import uuid

import numpy as np
import pytest
import soundfile as sf

# Import backends first so GPU-1 environment variables are pinned before torch loads.
from arcuate.backends import alpha_duetaspan, beta_expressive
from arcuate.backends.alpha_duetaspan import (
    DUETASPAN_WEIGHTS_REPO,
    MOSHI_UNGATED_REPO,
    AlphaDuetaSpanBackend,
    build_duetaspan_lm_kwargs,
    chunk_span_token_ids,
)
from arcuate.backends.base import TurnResult, VoiceBackend
from arcuate.backends.beta_expressive import (
    BetaExpressiveBackend,
    map_tone_rate_to_instruct,
    split_clauses,
)
from arcuate.shm_bus import DialogueState, ShmAvatarBus


def test_alpha_module_and_lm_kwargs() -> None:
    """Verify alpha_duetaspan exports, ungated repos, and dep_q=16 meta LMModel."""
    import torch
    from contextspan.moshi.models.lm import LMModel

    assert issubclass(AlphaDuetaSpanBackend, VoiceBackend)
    backend = AlphaDuetaSpanBackend()
    assert backend.name == "alpha_duetaspan"
    assert MOSHI_UNGATED_REPO == "kyutai/moshiko-pytorch-bf16"
    assert DUETASPAN_WEIGHTS_REPO == "mindlogicinc/context-spanning-7b"
    assert "personaplex" not in MOSHI_UNGATED_REPO.lower()
    assert "personaplex" not in DUETASPAN_WEIGHTS_REPO.lower()

    lm_kwargs = build_duetaspan_lm_kwargs(dep_q=16)
    assert lm_kwargs["dep_q"] == 16
    assert lm_kwargs["n_q"] == 16
    assert len(lm_kwargs["delays"]) == 17

    with torch.device("meta"):
        lm = LMModel(device="meta", dtype=torch.bfloat16, **lm_kwargs)
    assert len(lm.linears) == 16
    assert next(lm.parameters()).device.type == "meta"


def test_alpha_span_chunking() -> None:
    """Verify Context Span token chunking caps each block at <= 64 tokens."""
    assert chunk_span_token_ids([]) == []
    chunks = chunk_span_token_ids(list(range(130)))
    assert [len(c) for c in chunks] == [62, 62, 6]
    assert all(len(c) + 2 <= 64 for c in chunks)


def test_beta_module_and_qwen3_tts_transformers5_compat() -> None:
    """Verify beta_expressive and Qwen3-TTS class/meta compatibility under transformers 5.26.0."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoModel, AutoProcessor, MimiConfig
    from qwen_tts.core.models import (
        Qwen3TTSConfig,
        Qwen3TTSForConditionalGeneration,
        Qwen3TTSProcessor,
    )
    from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Config,
        Qwen3TTSTokenizerV2DecoderConfig,
    )
    from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
        Qwen3TTSTokenizerV2Model,
    )
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    assert transformers.__version__.startswith("5.")
    assert issubclass(BetaExpressiveBackend, VoiceBackend)
    assert BetaExpressiveBackend(enable_turn_ears=False).name == "beta_qwen3_tts"

    AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    AutoModel.register(Qwen3TTSConfig, Qwen3TTSForConditionalGeneration)
    AutoProcessor.register(Qwen3TTSConfig, Qwen3TTSProcessor)

    cfg = Qwen3TTSConfig(
        talker_config={
            "vocab_size": 4300,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "text_hidden_size": 256,
            "text_vocab_size": 151936,
            "spk_id": {"serena": 0},
            "codec_language_id": {"english": 0},
            "rope_scaling": {
                "interleaved": True,
                "mrope_section": [24, 20, 20],
                "rope_type": "default",
                "type": "default",
                "rope_theta": 1000000,
            },
            "code_predictor_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "num_code_groups": 4,
            },
            "num_code_groups": 4,
        },
        tts_model_type="custom_voice",
        tts_model_size="1b7",
        tokenizer_type="qwen3_tts_tokenizer_12hz",
    )
    cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen3TTSForConditionalGeneration(cfg)
    assert hasattr(Qwen3TTSModel, "generate_custom_voice")
    assert list(model.get_supported_speakers()) == ["serena"]

    dec_cfg = Qwen3TTSTokenizerV2DecoderConfig(
        codebook_size=64,
        hidden_size=32,
        latent_dim=32,
        max_position_embeddings=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=64,
        sliding_window=32,
        decoder_dim=32,
        num_quantizers=4,
        codebook_dim=16,
        upsampling_ratios=[2, 2],
        upsample_rates=[2, 2],
    )
    enc_cfg = MimiConfig(
        num_hidden_layers=1,
        num_quantizers=4,
        codebook_size=64,
        num_residual_layers=1,
    )
    tok_cfg = Qwen3TTSTokenizerV2Config(
        encoder_config=enc_cfg.to_dict(),
        decoder_config=dec_cfg.to_dict(),
    )
    with torch.device("meta"):
        tok_model = Qwen3TTSTokenizerV2Model(tok_cfg)
    assert tok_model.encoder.decoder is None


def test_beta_tone_rate_mapping() -> None:
    """Verify (tone, rate) directives map to natural-language Qwen3-TTS instruct prompts."""
    assert (
        map_tone_rate_to_instruct("warm_happy", "normal")
        == "Speak in a warm, upbeat, natural conversational tone."
    )
    assert (
        map_tone_rate_to_instruct("empathetic_calm", "normal")
        == "Speak gently with calm empathy and a measured, reassuring pace."
    )
    assert (
        map_tone_rate_to_instruct("urgent_alert", "normal")
        == "Speak crisply with alert energy and clear urgency."
    )

    fast_warm = map_tone_rate_to_instruct("warm_happy", "fast")
    assert "warm" in fast_warm.lower()
    assert "brisk" in fast_warm.lower()

    slow_custom = map_tone_rate_to_instruct("playful", "slow")
    assert "playful" in slow_custom.lower()
    assert "slower" in slow_custom.lower()


def test_beta_clause_splitting() -> None:
    """Verify Clause #1 boundary splitting and decimal preservation."""
    assert split_clauses("") == []
    assert split_clauses("Hello there.") == ["Hello there."]

    two_sentences = split_clauses(
        "Sure, I can check that. The current value is 3.14 radians."
    )
    assert two_sentences == [
        "Sure, I can check that.",
        "The current value is 3.14 radians.",
    ]

    long_comma = split_clauses(
        "When the GPU frame budget spikes above seventy milliseconds, "
        "we split the text span across adjacent ticks. That keeps audio smooth."
    )
    assert long_comma == [
        "When the GPU frame budget spikes above seventy milliseconds,",
        "we split the text span across adjacent ticks.",
        "That keeps audio smooth.",
    ]


def test_beta_barge_in_truncation_and_shm_bus(tmp_path: Path) -> None:
    """Verify Beta clause streaming, 80 ms barge-in truncation, and shm_bus flush without weights."""

    class _FakeTTS:
        def processor(self, text: str, return_tensors: str | None = None) -> dict[str, list[int]]:
            del return_tensors
            return {"input_ids": list(range(len(text.split())))}

        def generate_custom_voice(
            self,
            text: str,
            speaker: str,
            language: str,
            instruct: str,
        ) -> tuple[list[np.ndarray], int]:
            del text, speaker, language, instruct
            # Emit 0.40 s (5 x 80 ms = 9600 samples) per clause.
            wav = np.full(1920 * 5, 0.1, dtype=np.float32)
            return [wav], 24000

    backend = BetaExpressiveBackend(enable_turn_ears=False)
    backend._tts = _FakeTTS()

    shm_name = f"arcuate_test_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=32, create=True)
    out_wav = tmp_path / "beta_barge_in.wav"
    try:
        result = backend.synthesize_span_turn(
            case_id="unit_barge_in",
            user_prompt_wav=None,
            brain_oral_text="Clause one is short. Clause two follows. Clause three never plays.",
            tone="warm_happy",
            rate="normal",
            out_wav_path=out_wav,
            shm_bus=bus,
            barge_in_at_s=0.50,
        )
        assert isinstance(result, TurnResult)
        # 0.50 s rounds up to 7 x 80 ms frames = 0.56 s (13440 samples @ 24 kHz).
        assert pytest.approx(result.duration_s, abs=1e-4) == 0.56
        assert result.barge_in_stop_latency_ms is not None
        assert result.barge_in_stop_latency_ms >= 0.0
        assert result.spoken_ledger_text == "Clause one is short. Clause two follows."
        assert bus.active_state == DialogueState.BARGE_IN_INTERRUPTED
        assert bus.barge_in_epoch == 1
        assert bus.latest_index() == 6  # 7 frames written: indices 0..6

        loaded_wav, sr = sf.read(str(out_wav), dtype="float32")
        assert sr == 24000
        assert len(loaded_wav) == 7 * 1920
    finally:
        bus.close(unlink=True)
