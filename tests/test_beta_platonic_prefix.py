"""Unit tests for Sprint 9C native platonic prefix streaming on BetaExpressiveBackend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from arcuate.backends.base import TurnResult
from arcuate.backends.beta_expressive import (
    BetaExpressiveBackend,
    _TalkerVirtualPrefixContext,
)


class _MockTalkerWithPrefill(nn.Module):
    """Fake talker recording prefill `inputs_embeds`, `attention_mask`, and `rope_deltas`."""

    def __init__(self, codec_sequence: list[int], embed_dim: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=4300, codec_eos_token_id=4198)
        self.codec_sequence = codec_sequence
        self.embed_dim = embed_dim
        self.rope_deltas: torch.Tensor | None = torch.tensor([[7]])
        self.recorded_calls: list[dict[str, object]] = []
        self.raise_in_generate: Exception | None = None

    def forward(self, step_codec_id: int | None = None) -> SimpleNamespace:
        if step_codec_id is None:
            return SimpleNamespace(hidden_states=(None, None))
        codec_ids = torch.full((1, 16), int(step_codec_id), dtype=torch.long)
        return SimpleNamespace(hidden_states=(("h",), codec_ids))

    def generate(self, **kwargs) -> SimpleNamespace:
        inputs_embeds = kwargs.get("inputs_embeds")
        attention_mask = kwargs.get("attention_mask")
        self.recorded_calls.append(
            {
                "inputs_embeds": inputs_embeds.clone() if inputs_embeds is not None else None,
                "attention_mask": attention_mask.clone() if attention_mask is not None else None,
                "rope_deltas_at_entry": self.rope_deltas,
                "stopping_criteria": kwargs.get("stopping_criteria"),
            }
        )
        if self.raise_in_generate is not None:
            raise self.raise_in_generate
        self()
        stopping_criteria = kwargs.get("stopping_criteria")
        for step_idx, cid in enumerate(self.codec_sequence, start=1):
            self(cid)
            if stopping_criteria is not None:
                dummy_ids = torch.zeros((1, step_idx), dtype=torch.long)
                dummy_scores = torch.zeros((1, 16), dtype=torch.float32)
                if stopping_criteria(dummy_ids, dummy_scores):
                    break
        return SimpleNamespace(hidden_states=[])


class _MockDecoder(nn.Module):
    """Minimal 12 Hz decoder producing deterministic PCM for `[B, 16, T]` codes."""

    def __init__(self, total_upsample: int = 1920) -> None:
        super().__init__()
        self.total_upsample = total_upsample

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        b, _, t = codes.shape
        return torch.full((b, 1, t * self.total_upsample), 0.05, dtype=torch.float32)


class _MockPrefillTTS:
    """Mock Qwen3TTSModel passing prefill `inputs_embeds` and `attention_mask` to `talker.generate`."""

    def __init__(self, codec_sequence: list[int], embed_dim: int = 8, seq_len: int = 4) -> None:
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.talker = _MockTalkerWithPrefill(codec_sequence, embed_dim=embed_dim)
        self.decoder = _MockDecoder()
        self.last_prefill_embeds: torch.Tensor | None = None
        self.last_prefill_mask: torch.Tensor | None = None

        outer = self

        class _SpeechTok:
            model = SimpleNamespace(decoder=outer.decoder, output_sample_rate=24000)

        class _Model:
            config = SimpleNamespace(talker_config=outer.talker.config)
            talker = outer.talker
            speech_tokenizer = _SpeechTok()

            def generate(self, **_kwargs):
                prefill = torch.arange(
                    outer.seq_len * outer.embed_dim, dtype=torch.bfloat16
                ).reshape(1, outer.seq_len, outer.embed_dim)
                mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.long)
                outer.last_prefill_embeds = prefill.clone()
                outer.last_prefill_mask = mask.clone()
                outer.talker.rope_deltas = torch.tensor([[13]])
                outer.talker.generate(inputs_embeds=prefill, attention_mask=mask)
                return [], []

        self.model = _Model()

    def processor(self, text: str, return_tensors: str | None = None) -> dict[str, list[int]]:
        del return_tensors
        return {"input_ids": list(range(len(text.split())))}

    def _validate_languages(self, _langs) -> None:
        pass

    def _validate_speakers(self, _spks) -> None:
        pass

    def _build_assistant_text(self, text: str) -> str:
        return text

    def _build_instruct_text(self, instruct: str) -> str:
        return instruct

    def _tokenize_texts(self, texts: list[str]) -> list[torch.Tensor]:
        return [torch.ones((1, max(1, len(t.split()))), dtype=torch.long) for t in texts]

    def _merge_generate_kwargs(self) -> dict:
        return {}

    def generate_custom_voice(
        self,
        text: str,
        speaker: str,
        language: str,
        instruct: str,
    ) -> tuple[list[np.ndarray], int]:
        del text, speaker, language, instruct
        self.model.generate()
        return [np.full(1920 * 2, 0.05, dtype=np.float32)], 24000


def test_set_and_clear_active_platonic_prefix_tensor_and_numpy() -> None:
    """Verify tensor/ndarray normalization to `[1, L, D]` float32 and lifecycle across reset/close."""
    backend = BetaExpressiveBackend(enable_turn_ears=False)
    assert backend._active_platonic_prefix is None

    # 2D torch.Tensor (bfloat16) -> [1, L, D] float32
    t2d = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    backend.set_active_platonic_prefix(t2d)
    assert isinstance(backend._active_platonic_prefix, torch.Tensor)
    assert backend._active_platonic_prefix.shape == (1, 3, 4)
    assert backend._active_platonic_prefix.dtype == torch.float32
    assert torch.allclose(backend._active_platonic_prefix.squeeze(0), t2d.float())

    # 3D torch.Tensor -> [1, L, D] float32
    t3d = torch.ones((1, 2, 4), dtype=torch.float16)
    backend.set_active_platonic_prefix(t3d)
    assert backend._active_platonic_prefix.shape == (1, 2, 4)
    assert backend._active_platonic_prefix.dtype == torch.float32

    # 2D & 3D np.ndarray -> [1, L, D] float32 Tensor
    arr2d = np.linspace(0.0, 1.0, 10, dtype=np.float64).reshape(2, 5)
    backend.set_active_platonic_prefix(arr2d)
    assert isinstance(backend._active_platonic_prefix, torch.Tensor)
    assert backend._active_platonic_prefix.shape == (1, 2, 5)
    assert backend._active_platonic_prefix.dtype == torch.float32
    assert np.allclose(backend._active_platonic_prefix.squeeze(0).numpy(), arr2d.astype(np.float32))

    arr3d = np.ones((1, 4, 5), dtype=np.float32)
    backend.set_active_platonic_prefix(arr3d)
    assert backend._active_platonic_prefix.shape == (1, 4, 5)

    # reset() preserves active prefix; close() and clear_active_platonic_prefix() clear it.
    backend.reset()
    assert backend._active_platonic_prefix is not None
    backend.clear_active_platonic_prefix()
    assert backend._active_platonic_prefix is None

    backend.set_active_platonic_prefix(arr3d)
    assert backend._active_platonic_prefix is not None
    backend.close()
    assert backend._active_platonic_prefix is None

    # Empty length -> None; invalid rank / batch size -> ValueError.
    backend.set_active_platonic_prefix(np.zeros((0, 4), dtype=np.float32))
    assert backend._active_platonic_prefix is None

    with pytest.raises(ValueError):
        backend.set_active_platonic_prefix(torch.zeros((4,)))
    with pytest.raises(ValueError):
        backend.set_active_platonic_prefix(torch.zeros((2, 3, 4)))


def test_talker_virtual_prefix_context_prepends_and_restores_on_exception() -> None:
    """Verify `_TalkerVirtualPrefixContext` prepends `[B, L_p, D]`, masks, clears `rope_deltas`, and restores."""
    tts = _MockPrefillTTS([100, 101], embed_dim=6, seq_len=5)
    orig_generate = tts.talker.generate
    prefix = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]])

    prefill_embeds = torch.zeros((2, 5, 6), dtype=torch.bfloat16)
    prefill_embeds[1] = 3.0
    prefill_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]], dtype=torch.long)

    with _TalkerVirtualPrefixContext(tts, prefix):
        assert tts.talker.generate != orig_generate
        tts.talker.rope_deltas = torch.tensor([[99], [99]])
        tts.talker.generate(inputs_embeds=prefill_embeds, attention_mask=prefill_mask)
        # Single-token decode step must pass through untouched.
        decode_step_embed = torch.ones((2, 1, 6), dtype=torch.bfloat16)
        tts.talker.generate(inputs_embeds=decode_step_embed, attention_mask=None)

    assert tts.talker.generate == orig_generate
    assert "generate" not in tts.talker.__dict__
    assert len(tts.talker.recorded_calls) == 2

    prefill_call = tts.talker.recorded_calls[0]
    got_embeds = prefill_call["inputs_embeds"]
    got_mask = prefill_call["attention_mask"]
    assert isinstance(got_embeds, torch.Tensor)
    assert isinstance(got_mask, torch.Tensor)
    assert got_embeds.shape == (2, 7, 6)
    assert got_embeds.dtype == torch.bfloat16
    assert torch.equal(got_embeds[:, :2, :], prefix.unsqueeze(0).expand(2, -1, -1).to(torch.bfloat16))
    assert torch.equal(got_embeds[:, 2:, :], prefill_embeds)
    assert got_mask.shape == (2, 7)
    assert torch.equal(got_mask[:, :2], torch.ones((2, 2), dtype=torch.long))
    assert torch.equal(got_mask[:, 2:], prefill_mask)
    assert prefill_call["rope_deltas_at_entry"] is None

    decode_call = tts.talker.recorded_calls[1]
    assert decode_call["inputs_embeds"].shape == (2, 1, 6)

    # Exception safety: talker.generate MUST be restored if talker.generate raises.
    tts.talker.raise_in_generate = RuntimeError("simulated talker failure")
    with pytest.raises(RuntimeError, match="simulated talker failure"):
        with _TalkerVirtualPrefixContext(tts, prefix):
            tts.talker.generate(inputs_embeds=prefill_embeds, attention_mask=prefill_mask)
    assert tts.talker.generate == orig_generate
    assert "generate" not in tts.talker.__dict__


def test_stream_clause_audio_and_synthesize_span_turn_platonic_prefix(tmp_path: Path) -> None:
    """Verify per-call and active platonic prefix pass-through in streaming, fallback, and baseline modes."""
    tts = _MockPrefillTTS([100, 101, 102, 103, 4198], embed_dim=8, seq_len=4)
    orig_generate = tts.talker.generate
    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        first_packet_frames=2,
        packet_frames=2,
    )
    backend._tts = tts

    prefix_np = np.full((3, 8), 0.25, dtype=np.float32)
    chunks: list[np.ndarray] = []
    info = backend.stream_clause_audio(
        text="Hello platonic world.",
        tone="warm",
        rate="normal",
        on_pcm_chunk=chunks.append,
        platonic_prefix_embeds=prefix_np,
    )
    assert info["total_frames"] == 4
    assert len(chunks) == 2
    assert tts.talker.generate == orig_generate

    call0 = tts.talker.recorded_calls[-1]
    assert call0["inputs_embeds"].shape == (1, 7, 8)
    assert torch.allclose(call0["inputs_embeds"][0, :3, :].float(), torch.full((3, 8), 0.25))
    assert torch.equal(call0["inputs_embeds"][0, 3:, :], tts.last_prefill_embeds[0])
    assert torch.equal(call0["attention_mask"][:, :3], torch.ones((1, 3), dtype=torch.long))
    assert torch.equal(call0["attention_mask"][:, 3:], tts.last_prefill_mask)
    assert call0["rope_deltas_at_entry"] is None

    # Active prefix set on backend applies to synthesize_span_turn, and explicit arg overrides it.
    active_prefix = torch.full((1, 2, 8), 0.5, dtype=torch.float32)
    backend.set_active_platonic_prefix(active_prefix)
    res_active = backend.synthesize_span_turn(
        case_id="platonic_active",
        user_prompt_wav=None,
        brain_oral_text="Active prefix test.",
        tone="warm",
        rate="normal",
        out_wav_path=tmp_path / "active.wav",
        barge_in_at_s=0.15,
    )
    assert isinstance(res_active, TurnResult)
    assert tts.talker.generate == orig_generate
    call_active = tts.talker.recorded_calls[-1]
    assert call_active["inputs_embeds"].shape == (1, 6, 8)
    assert torch.allclose(call_active["inputs_embeds"][0, :2, :].float(), torch.full((2, 8), 0.5))
    assert call_active["stopping_criteria"] is not None

    # Non-streaming fallback path also honors explicit platonic_prefix_embeds override.
    backend.streaming = False
    override_prefix = torch.full((1, 5, 8), 0.75, dtype=torch.float32)
    res_override = backend.synthesize_span_turn(
        case_id="platonic_override",
        user_prompt_wav=None,
        brain_oral_text="Override prefix test.",
        tone="warm",
        rate="normal",
        out_wav_path=tmp_path / "override.wav",
        platonic_prefix_embeds=override_prefix,
    )
    assert isinstance(res_override, TurnResult)
    assert tts.talker.generate == orig_generate
    call_override = tts.talker.recorded_calls[-1]
    assert call_override["inputs_embeds"].shape == (1, 9, 8)
    assert torch.allclose(call_override["inputs_embeds"][0, :5, :].float(), torch.full((5, 8), 0.75))

    # Clearing active prefix restores untouched baseline Sprint 1-3 prefill behavior.
    backend.clear_active_platonic_prefix()
    backend.streaming = True
    backend.stream_clause_audio("Baseline check.")
    call_base = tts.talker.recorded_calls[-1]
    assert call_base["inputs_embeds"].shape == (1, 4, 8)
    assert torch.equal(call_base["inputs_embeds"], tts.last_prefill_embeds)
    assert torch.equal(call_base["attention_mask"], tts.last_prefill_mask)
    assert call_base["rope_deltas_at_entry"] is not None
    assert tts.talker.generate == orig_generate
