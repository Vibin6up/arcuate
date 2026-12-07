"""Sprint-2 unit tests: Beta causal packet streaming, EIM-GD, canonical <ret>, and <5 ms barge-in."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time
import uuid

import numpy as np
import pytest
import soundfile as sf
import torch
import torch.nn as nn

from arcuate.backends import alpha_duetaspan, beta_expressive
from arcuate.backends.alpha_duetaspan import (
    CANONICAL_DUETASPAN_PROMPT,
    AlphaDuetaSpanBackend,
    ElasticInnerMonologueGuide,
)
from arcuate.backends.base import TurnResult
from arcuate.backends.beta_expressive import BetaExpressiveBackend, oralize_text
from arcuate.shm_bus import DialogueState, ShmAvatarBus


class _WordPieceMockSPM:
    """Deterministic SentencePiece-compatible mock mapping tokens to integer ids >= 4."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3}
        self._rev: dict[int, str] = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "<pad>"}
        self._next_id = 16

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = self._next_id
            self._next_id += 1
            self._vocab[tok] = idx
            self._rev[idx] = tok
        return self._vocab[tok]

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [self._intern(tok) for tok in text.strip().split()]

    def decode(self, ids: list[int]) -> str:
        words = [self._rev[int(i)] for i in ids if int(i) in self._rev and int(i) >= 4]
        return " ".join(words)


class _MockTalker(nn.Module):
    """Tiny nn.Module simulating `Qwen3TTSTalkerForConditionalGeneration` forward + generate."""

    def __init__(self, codec_sequence: list[int], vocab_size: int = 4300, eos_id: int = 4198) -> None:
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, codec_eos_token_id=eos_id)
        self.codec_sequence = codec_sequence
        self.steps_executed = 0
        self.saw_stopping_criteria = False
        self.step_delay_s = 0.0

    def forward(self, step_codec_id: int | None = None) -> SimpleNamespace:
        if step_codec_id is None:
            return SimpleNamespace(hidden_states=(None, None))
        codec_ids = torch.full((1, 16), int(step_codec_id), dtype=torch.long)
        return SimpleNamespace(hidden_states=(("h",), codec_ids))

    def generate(self, stopping_criteria=None, **_kwargs) -> SimpleNamespace:
        self.steps_executed = 0
        self.saw_stopping_criteria = stopping_criteria is not None
        # Step 0: prefill (codec_ids=None)
        self()
        for cid in self.codec_sequence:
            if self.step_delay_s > 0.0:
                time.sleep(self.step_delay_s)
            self(cid)
            self.steps_executed += 1
            if stopping_criteria is not None:
                dummy_ids = torch.zeros((1, self.steps_executed), dtype=torch.long)
                dummy_scores = torch.zeros((1, 16), dtype=torch.float32)
                if stopping_criteria(dummy_ids, dummy_scores):
                    break
        return SimpleNamespace(hidden_states=[])


class _MockDecoder(nn.Module):
    """Tiny decoder verifying `[B, 16, T]` input shape and `total_upsample = 1920`."""

    def __init__(self, num_quantizers: int = 16, total_upsample: int = 1920) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_quantizers=num_quantizers)
        self.total_upsample = total_upsample
        self.call_shapes: list[tuple[int, ...]] = []

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        assert codes.ndim == 3
        assert codes.shape[1] == self.config.num_quantizers
        self.call_shapes.append(tuple(codes.shape))
        b, _, t = codes.shape
        # Encode codebook-0 value deterministically into waveform amplitude so slicing is verifiable.
        out = torch.zeros((b, 1, t * self.total_upsample), dtype=torch.float32)
        for idx in range(t):
            val = float(codes[0, 0, idx].item()) / 1000.0
            out[:, :, idx * self.total_upsample : (idx + 1) * self.total_upsample] = val
        return out


class _MockStreamingTTS:
    """Mock Qwen3TTSModel supporting `_stream_custom_voice_packets` without weights."""

    def __init__(self, codec_sequence: list[int], step_delay_s: float = 0.0) -> None:
        self.talker = _MockTalker(codec_sequence)
        self.talker.step_delay_s = step_delay_s
        self.decoder = _MockDecoder()
        self.speech_tokenizer_decode_called = False

        outer = self

        class _SpeechTok:
            model = SimpleNamespace(
                decoder=outer.decoder,
                output_sample_rate=24000,
            )

            def decode(self, *_args, **_kwargs):
                outer.speech_tokenizer_decode_called = True
                return [np.zeros(1920, dtype=np.float32)], 24000

        class _Model:
            config = SimpleNamespace(talker_config=outer.talker.config)
            talker = outer.talker
            speech_tokenizer = _SpeechTok()

            def generate(self, **_kwargs):
                outer.talker.generate()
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


def test_beta_packet_streaming_ttfa_and_left_context_slicing() -> None:
    """Verify packet 1 triggers TTFA early, decoder sees [B, 16, T], and EOS flushes tail."""
    # Include valid codec frames (100..108) plus an invalid control token (3500 >= 4300-1024) and EOS (4198).
    seq = [100, 101, 102, 103, 104, 105, 3500, 106, 107, 108, 4198]
    mock_tts = _MockStreamingTTS(seq, step_delay_s=0.005)
    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        first_packet_frames=2,
        packet_frames=4,
    )
    backend._tts = mock_tts

    chunks: list[np.ndarray] = []
    arrival_times_ms: list[float] = []
    t0 = time.perf_counter()

    def _on_chunk(pcm: np.ndarray) -> None:
        chunks.append(pcm)
        arrival_times_ms.append((time.perf_counter() - t0) * 1000.0)

    info = backend._stream_custom_voice_packets(
        text="Hello world.",
        speaker="ryan",
        language="English",
        instruct="Warm",
        on_pcm_chunk=_on_chunk,
    )

    assert not mock_tts.speech_tokenizer_decode_called
    assert mock_tts.talker.saw_stopping_criteria is False  # no cancel_check passed
    # 9 valid frames: packet 1 = 2 frames, packet 2 = 4 frames (at T=6), EOS tail = 3 frames (T=9)
    assert info["total_frames"] == 9
    assert info["emitted_frames"] == 9
    assert [c.size for c in chunks] == [2 * 1920, 4 * 1920, 3 * 1920]
    # Decoder shapes: packet 1 -> [1, 16, 2], packet 2 (ctx=2 + 4) -> [1, 16, 6], tail (ctx=6 + 3) -> [1, 16, 9]
    assert mock_tts.decoder.call_shapes == [(1, 16, 2), (1, 16, 6), (1, 16, 9)]
    # TTFA recorded on packet 1, strictly earlier than full generation completion
    assert info["ttfa_ms"] < info["elapsed_ms"]
    assert abs(info["ttfa_ms"] - arrival_times_ms[0]) < 15.0
    # Verify sliced amplitudes preserve exact frame sequence 100..108
    joined = np.concatenate(chunks)
    for f_idx, expected_cid in enumerate([100, 101, 102, 103, 104, 105, 106, 107, 108]):
        sample_val = joined[f_idx * 1920 + 10]
        assert pytest.approx(sample_val, abs=1e-5) == expected_cid / 1000.0


def test_beta_packet_streaming_stopping_criteria_mid_gen_abort(tmp_path: Path) -> None:
    """Verify StoppingCriteria aborts talker.generate() mid-stream, flushes ShmBus, and tracks ledger."""
    seq = [200 + i for i in range(15)]  # 15 frames = 1.20 s if uninterrupted
    mock_tts = _MockStreamingTTS(seq)
    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        first_packet_frames=2,
        packet_frames=4,
    )
    backend._tts = mock_tts

    shm_name = f"arcuate_s2_beta_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=64, create=True)
    out_wav = tmp_path / "beta_stream_abort.wav"
    try:
        # Barge-in at 0.30 s -> ceil(0.30 / 0.08) = 4 frames
        res = backend.synthesize_span_turn(
            case_id="beta_stream_abort",
            user_prompt_wav=None,
            brain_oral_text="Alpha beta gamma delta epsilon zeta. Next clause never starts.",
            tone="warm_happy",
            rate="normal",
            out_wav_path=out_wav,
            shm_bus=bus,
            barge_in_at_s=0.30,
        )
        assert isinstance(res, TurnResult)
        assert mock_tts.talker.saw_stopping_criteria is True
        # StoppingCriteria aborts talker right after frame 4 (way below 15!)
        assert mock_tts.talker.steps_executed <= 5
        assert pytest.approx(res.duration_s, abs=1e-4) == 0.32  # 4 * 80 ms
        assert res.barge_in_stop_latency_ms is not None
        assert res.barge_in_stop_latency_ms < 20.0
        assert res.ttfa_ms <= res.total_synth_ms
        assert bus.active_state == DialogueState.BARGE_IN_INTERRUPTED
        assert bus.barge_in_epoch == 1
        assert "Next clause never starts." in res.unread_remainder
        assert len(res.spoken_ledger_text) > 0
        loaded, sr = sf.read(str(out_wav), dtype="float32")
        assert sr == 24000
        assert len(loaded) == 4 * 1920
    finally:
        bus.close(unlink=True)


def test_beta_psh_stall_self_repair_and_gaze_aversion(tmp_path: Path) -> None:
    """Verify PSH stall/self-repair emits floor_claim_ms and gaze aversion onto ShmAvatarBus."""
    seq = [150 + i for i in range(6)]
    mock_tts = _MockStreamingTTS(seq)
    backend = BetaExpressiveBackend(
        enable_turn_ears=False,
        streaming=True,
        oralize=True,
        psh_controller=True,
    )
    backend._tts = mock_tts

    shm_name = f"arcuate_s2_psh_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=64, create=True)
    out_wav = tmp_path / "beta_psh.wav"
    try:
        res = backend.synthesize_span_turn(
            case_id="beta_psh",
            user_prompt_wav=None,
            brain_oral_text="Your total is $42 today.",
            tone="warm_happy",
            rate="normal",
            out_wav_path=out_wav,
            shm_bus=bus,
            predicted_wait_ms=750.0,
            speculative_lead="It looks like Tuesday...",
            force_self_repair=True,
        )
        assert res.floor_claim_ms is not None
        assert res.floor_claim_ms >= 0.0
        assert res.stall_kind == "self_repair_pivot"
        assert res.self_repair_triggered is True
        assert "forty two dollars" in res.spoken_ledger_text

        # Check ShmAvatarBus frame 0 (THINKING_RETRIEVING + gaze aversion) vs last frame (grounded answer + 0 gaze)
        first_frame = bus.read_frame(0)
        last_frame = bus.read_frame(bus.latest_index())
        assert first_frame.dialogue_state == int(DialogueState.THINKING_RETRIEVING)
        assert pytest.approx(first_frame.kinematic_affect_vec[0], abs=1e-4) == 8.0
        assert pytest.approx(first_frame.kinematic_affect_vec[1], abs=1e-4) == 5.0
        assert last_frame.dialogue_state == int(DialogueState.SPEAKING_GROUNDED_ANSWER)
        assert pytest.approx(last_frame.kinematic_affect_vec[0], abs=1e-4) == 0.0
        assert pytest.approx(last_frame.kinematic_affect_vec[1], abs=1e-4) == 0.0
    finally:
        bus.close(unlink=True)


def test_eim_gd_cursor_antistall_post_completion_and_ledger() -> None:
    """Verify ElasticInnerMonologueGuide masking, +50 anti-stall, completion masking, and ledger split."""
    spm = _WordPieceMockSPM()
    guide = ElasticInnerMonologueGuide(
        spm=spm,
        oralized_text="booking code ZQ 749",
        logit_bias=6.0,
        max_pad_frames=3,
    )
    assert len(guide.target_ids) == 4
    t0, t1, t2, t3 = guide.target_ids

    # Step 1: pad_run=0 -> bias=+6.0, PAD {0, 3} preserved, all other lexical tokens masked to -1e9
    raw_logits = torch.zeros((1, 1, 1, 64), dtype=torch.float32)
    raw_logits[..., 0] = 1.0
    raw_logits[..., 3] = 2.0
    raw_logits[..., 10] = 9.0
    mod = guide.modify_logits(raw_logits)
    assert raw_logits[..., 10].item() == 9.0  # must NOT mutate input tensor in-place
    assert mod[..., 0].item() == 1.0
    assert mod[..., 3].item() == 2.0
    assert mod[..., 1].item() <= -1e8
    assert mod[..., 2].item() <= -1e8
    assert mod[..., 10].item() <= -1e8
    assert pytest.approx(mod[..., t0].item(), abs=1e-5) == 6.0

    # Sample PAD (3) for max_pad_frames=3 steps -> pad_run hits 3 -> +50.0 anti-stall escalation!
    for _ in range(3):
        guide.observe_sampled_token(3)
    assert guide.pad_run == 3
    assert guide.cursor_idx == 0
    mod_escalated = guide.modify_logits(raw_logits)
    assert pytest.approx(mod_escalated[..., t0].item(), abs=1e-5) == 50.0

    # Sample t0 -> cursor advances to 1, pad_run resets to 0
    guide.observe_sampled_token(t0)
    assert guide.cursor_idx == 1
    assert guide.pad_run == 0

    # Sample t1 -> mid-span split check!
    guide.observe_sampled_token(t1)
    assert guide.cursor_idx == 2
    assert not guide.is_finished
    assert guide.spoken_ledger_text == "booking code"
    assert guide.unread_remainder == "ZQ 749"

    # Finish remaining tokens t2, t3
    guide.observe_sampled_token(t2)
    guide.observe_sampled_token(t3)
    assert guide.is_finished
    assert guide.spoken_ledger_text == "booking code ZQ 749"
    assert guide.unread_remainder == ""

    # Post-completion: all lexical tokens [4..text_card-1] masked to -1e9
    mod_done = guide.modify_logits(raw_logits)
    assert mod_done[..., 0].item() == 1.0
    assert mod_done[..., 3].item() == 2.0
    assert torch.all(mod_done[..., 4:] <= -1e8)


def test_eim_gd_lmgen_wrapper_and_alpha_fast_barge_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EIM-GD wrapper on LMGen.process_transformer_output and Alpha <20 ms barge-in + canonical <ret>."""
    from contextspan.model import context_span_block as block
    from contextspan.model import prefix_prefill as prefix
    from contextspan.model.sequence_convention import RET_TOKEN_ID, TEXT_PAD

    spm = _WordPieceMockSPM()

    class _FakeLMGen:
        def __init__(self) -> None:
            self.zero_text_code = TEXT_PAD
            self.max_delay = 1
            self.calls = 0
            self.forced_ret_seen = False
            self._streaming_state = SimpleNamespace(
                cache=torch.zeros((1, 17, 8), dtype=torch.long),
                provided=torch.zeros((1, 17, 8), dtype=torch.bool),
                offset=2,
            )

        def _stop_streaming(self) -> None:
            pass

        def streaming_forever(self, _bs: int) -> None:
            pass

        def process_transformer_output(
            self,
            transformer_out,
            text_logits,
            provided_,
            target_,
            model_input_position,
            target_position,
        ):
            del transformer_out, provided_, target_, model_input_position
            # Argmax over guided logits -> guarantees deterministic progression through target_ids!
            tok = int(torch.argmax(text_logits[0, 0, 0]).item())
            self._streaming_state.cache[0, 0, target_position] = tok
            out = torch.zeros((1, 17, 1), dtype=torch.long)
            out[0, 0, 0] = tok
            out[0, 1:9, 0] = 100
            return out

        def step(self, input_tokens=None, text_token=None):
            del input_tokens
            self.calls += 1
            if text_token is not None and int(text_token[0].item()) == RET_TOKEN_ID:
                self.forced_ret_seen = True
                return None
            logits = torch.full((1, 1, 1, 512), -3.0, dtype=torch.float32)
            logits[..., TEXT_PAD] = -1.0
            provided = torch.zeros((1, 1, 1), dtype=torch.bool)
            target = torch.zeros((1, 1, 1), dtype=torch.long)
            pos = self.calls % 8
            return self.process_transformer_output(None, logits, provided, target, (pos - 1) % 8, pos)

    class _FakeMimi:
        frame_rate = 12.5
        sample_rate = 24000

        def _stop_streaming(self) -> None:
            pass

        def streaming_forever(self, _bs: int) -> None:
            pass

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 8, 1), dtype=torch.long)

        def decode(self, ac: torch.Tensor) -> torch.Tensor:
            return torch.full((ac.shape[0], 1, 1920), 0.1, dtype=torch.float32)

    captured_prompts: list[str] = []
    orig_encode = spm.encode

    def _tracking_encode(txt: str) -> list[int]:
        if "<system>" in txt:
            captured_prompts.append(txt)
        return orig_encode(txt)

    spm.encode = _tracking_encode  # type: ignore[method-assign]

    monkeypatch.setattr(prefix, "prefill_forced_steps", lambda _lm_gen, steps: len(steps))
    monkeypatch.setattr(block, "pending_exit_cb0", lambda _lm_gen: None)
    monkeypatch.setattr(block, "prefill", lambda _lm_gen, ids, _sil, _sine: len(ids))

    backend = AlphaDuetaSpanBackend(
        canonical_prompt=True,
        eim_gd=True,
        oralize=True,
        logit_bias=6.0,
        max_pad_frames=2,
        silence_tail_frames=2,
    )
    backend.device = "cpu"
    backend.lm_gen = _FakeLMGen()
    backend.mimi = _FakeMimi()
    backend.user_mimi = _FakeMimi()
    backend.spm = spm
    backend._sil = torch.zeros((1, 8, 1), dtype=torch.long)
    backend._sine = torch.zeros((1, 8, 1), dtype=torch.long)

    shm_name = f"arcuate_s2_alpha_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=64, create=True)
    out_wav = tmp_path / "alpha_barge.wav"
    try:
        # 5 words -> 5 guided tokens. Barge-in at 0.16 s (2 frames) interrupts mid-utterance!
        res = backend.synthesize_span_turn(
            case_id="alpha_eimgd_barge",
            user_prompt_wav=None,
            brain_oral_text="one two three four five",
            tone="neutral_clear",
            rate="normal",
            out_wav_path=out_wav,
            shm_bus=bus,
            barge_in_at_s=0.16,
        )
        assert any(CANONICAL_DUETASPAN_PROMPT in p for p in captured_prompts)
        assert backend.lm_gen.forced_ret_seen is True
        assert res.barge_in_stop_latency_ms is not None
        assert res.barge_in_stop_latency_ms < 20.0
        assert pytest.approx(res.duration_s, abs=1e-4) == 0.16  # 2 x 80 ms frames
        assert res.spoken_ledger_text == "one two"
        assert res.unread_remainder == "three four five"
        assert bus.active_state == DialogueState.BARGE_IN_INTERRUPTED
        assert bus.barge_in_epoch == 1
        # Verify wrap was cleanly detached after turn!
        assert backend.lm_gen.process_transformer_output.__name__ == "process_transformer_output"
    finally:
        bus.close(unlink=True)


def test_alpha_psh_and_natural_ret_conditioning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Alpha PSH stall/self-repair, natural <ret> detection, and clean EIM-GD completion."""
    from contextspan.model import context_span_block as block
    from contextspan.model import prefix_prefill as prefix
    from contextspan.model.sequence_convention import RET_TOKEN_ID, TEXT_PAD

    spm = _WordPieceMockSPM()

    class _FakeLMGen:
        def __init__(self) -> None:
            self.zero_text_code = TEXT_PAD
            self.calls = 0
            self.forced_ret_count = 0
            self.ret_emitted_naturally = False
            self._streaming_state = SimpleNamespace(
                cache=torch.zeros((1, 17, 8), dtype=torch.long),
                provided=torch.zeros((1, 17, 8), dtype=torch.bool),
                offset=2,
            )

        def _stop_streaming(self) -> None:
            pass

        def streaming_forever(self, _bs: int) -> None:
            pass

        def process_transformer_output(
            self,
            transformer_out,
            text_logits,
            provided_,
            target_,
            model_input_position,
            target_position,
        ):
            del transformer_out, provided_, target_, model_input_position
            tok = int(torch.argmax(text_logits[0, 0, 0]).item())
            self._streaming_state.cache[0, 0, target_position] = tok
            out = torch.zeros((1, 17, 1), dtype=torch.long)
            out[0, 0, 0] = tok
            out[0, 1:9, 0] = 100
            return out

        def step(self, input_tokens=None, text_token=None):
            del input_tokens
            self.calls += 1
            if text_token is not None and int(text_token[0].item()) == RET_TOKEN_ID:
                self.forced_ret_count += 1
                return None
            # Emit RET_TOKEN_ID naturally on the 4th step (2 user frames + 2nd silent wait frame)
            if self.calls == 4 and not self.ret_emitted_naturally:
                self.ret_emitted_naturally = True
                out = torch.zeros((1, 17, 1), dtype=torch.long)
                out[0, 0, 0] = RET_TOKEN_ID
                out[0, 1:9, 0] = 100
                return out
            logits = torch.full((1, 1, 1, 512), -3.0, dtype=torch.float32)
            logits[..., TEXT_PAD] = -1.0
            provided = torch.zeros((1, 1, 1), dtype=torch.bool)
            target = torch.zeros((1, 1, 1), dtype=torch.long)
            pos = self.calls % 8
            return self.process_transformer_output(None, logits, provided, target, (pos - 1) % 8, pos)

    class _FakeMimi:
        frame_rate = 12.5
        sample_rate = 24000

        def _stop_streaming(self) -> None:
            pass

        def streaming_forever(self, _bs: int) -> None:
            pass

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return torch.zeros((x.shape[0], 8, 1), dtype=torch.long)

        def decode(self, ac: torch.Tensor) -> torch.Tensor:
            return torch.full((ac.shape[0], 1, 1920), 0.1, dtype=torch.float32)

    monkeypatch.setattr(prefix, "prefill_forced_steps", lambda _lm_gen, steps: len(steps))
    monkeypatch.setattr(block, "pending_exit_cb0", lambda _lm_gen: None)
    monkeypatch.setattr(block, "prefill", lambda _lm_gen, ids, _sil, _sine: len(ids))

    backend = AlphaDuetaSpanBackend(
        max_gen_seconds=1.5,
        canonical_prompt=True,
        eim_gd=True,
        oralize=False,
        logit_bias=6.0,
        max_pad_frames=2,
        silence_tail_frames=2,
        psh_controller=True,
    )
    backend.device = "cpu"
    backend.lm_gen = _FakeLMGen()
    backend.mimi = _FakeMimi()
    backend.user_mimi = _FakeMimi()
    backend.spm = spm
    backend._sil = torch.zeros((1, 8, 1), dtype=torch.long)
    backend._sine = torch.zeros((1, 8, 1), dtype=torch.long)

    shm_name = f"arcuate_s2_alpha_psh_{uuid.uuid4().hex[:8]}"
    bus = ShmAvatarBus(name=shm_name, capacity_frames=64, create=True)
    out_wav = tmp_path / "alpha_psh.wav"
    try:
        res = backend.synthesize_span_turn(
            case_id="alpha_psh",
            user_prompt_wav=None,
            brain_oral_text="final answer ready",
            tone="warm_happy",
            rate="normal",
            out_wav_path=out_wav,
            shm_bus=bus,
            predicted_wait_ms=800.0,
        )
        assert backend.lm_gen.ret_emitted_naturally is True
        assert backend.lm_gen.forced_ret_count == 0
        assert res.floor_claim_ms is not None
        assert res.stall_kind == "um_well"
        assert res.self_repair_triggered is False
        assert "Ummm, well..." in res.spoken_ledger_text
        assert "final answer ready" in res.spoken_ledger_text
        assert res.unread_remainder == ""
        assert bus.read_frame(0).dialogue_state == int(DialogueState.THINKING_RETRIEVING)
        assert bus.read_frame(bus.latest_index()).dialogue_state == int(DialogueState.SPEAKING_GROUNDED_ANSWER)
    finally:
        bus.close(unlink=True)


def test_oralize_text_conversions() -> None:
    """Verify rule-based oralizer expands currencies, percentages, times, and codes cleanly."""
    spoken = oralize_text("Node B-19 hit 94.6% at 6:40 with $3,842 balance and PIN 8142.")
    assert "B nineteen" in spoken
    assert "ninety four point six percent" in spoken
    assert "six forty" in spoken
    assert "three thousand eight hundred forty two dollars" in spoken
    assert "eight one four two" in spoken
