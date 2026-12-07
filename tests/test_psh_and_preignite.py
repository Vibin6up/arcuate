"""Unit tests for oralizer, SpanGate-BC, PSH-Pivot, and PreIgnite-EOT."""

from __future__ import annotations

import threading
import time
import uuid

import numpy as np
import pytest

from arcuate.oralizer import deduplicate_lead_overlap, oralize_for_speech
from arcuate.pre_ignite import PreIgniteController
from arcuate.psh_pivot import (
    HESITATION_CUES,
    SAMPLE_RATE_24K,
    PSHPivotController,
    StallAudioBank,
    apply_glottal_cutoff_pcm,
)
from arcuate.shm_bus import (
    KINEMATIC_AFFECT_FIELDS,
    PCM_24K_SAMPLES,
    DialogueState,
    ShmAvatarBus,
)
from arcuate.strata_client import OralClauseEvent, PrefaceEvent, StatsEvent


def test_oralize_for_speech_titles_currencies_percentages_and_codes() -> None:
    """Verify crisp spoken expansion for titles, currencies, percentages, and codes."""
    assert oralize_for_speech("Dr. Smith met Prof. Lee.") == "Doctor Smith met Professor Lee."
    assert (
        oralize_for_speech("Capt. Reyes, Mx. Jordan, and Eng. Wu")
        == "Captain Reyes, Mix Jordan, and Engineer Wu"
    )

    assert oralize_for_speech("$3,842") == "three thousand eight hundred forty two dollars"
    assert (
        oralize_for_speech("3,842 dollars")
        == "three thousand eight hundred forty two dollars"
    )
    assert oralize_for_speech("14.7%") == "fourteen point seven percent"

    assert oralize_for_speech("Code ZQ-749") == "Code Z Q seven four nine"
    assert oralize_for_speech("Ticket BT-123 and DF-539") == (
        "Ticket B T one two three and D F five three nine"
    )

    assert (
        oralize_for_speech("The gate code is 8142.")
        == "The gate code is eight one four two."
    )
    assert oralize_for_speech("Invoice 3361 is paid.") == (
        "Invoice three three six one is paid."
    )

    # Normal quantities and years remain natural spoken numbers, not digit-by-digit.
    assert (
        oralize_for_speech("In 2026, we served 3,842 users with 2500 tokens.")
        == "In twenty twenty six, we served three thousand eight hundred forty two users with two thousand five hundred tokens."
    )


def test_deduplicate_lead_overlap_spangate_bc() -> None:
    """Verify SpanGate-BC strips redundant conversational openers when a lead was voiced."""
    assert (
        deduplicate_lead_overlap("", "Sure, let me check, your balance is five dollars.")
        == "Sure, let me check, your balance is five dollars."
    )
    assert (
        deduplicate_lead_overlap(
            "Um, well...",
            "Sure, let me check, your gate code is eight one four two.",
        )
        == "Your gate code is eight one four two."
    )
    assert (
        deduplicate_lead_overlap(
            "Hmm, let's see...",
            "Let me see, the total comes to three hundred dollars.",
        )
        == "The total comes to three hundred dollars."
    )
    assert (
        deduplicate_lead_overlap("Uh, well...", "Hmm, well, okay, it ships tomorrow.")
        == "It ships tomorrow."
    )


def test_stall_audio_bank_in_breath_warming_and_stretch() -> None:
    """Verify 24 kHz in-breath acoustics, backend warming, and librosa time stretching."""
    bank = StallAudioBank()
    breath = bank.get_clip("in_breath")
    assert breath.dtype == np.float32
    assert breath.ndim == 1
    assert breath.size == int(round(0.320 * SAMPLE_RATE_24K))

    rms_dbfs = 20.0 * np.log10(float(np.sqrt(np.mean(breath**2))) + 1e-12)
    assert -30.0 <= rms_dbfs <= -22.0
    # Smooth cosine attack/decay prevents boundary clicks.
    assert abs(float(breath[0])) < 1e-4
    assert abs(float(breath[-1])) < 1e-4

    called_texts: list[str] = []

    def _mock_synth(text: str) -> tuple[np.ndarray, int]:
        called_texts.append(text)
        t = np.arange(int(0.40 * SAMPLE_RATE_24K), dtype=np.float32) / SAMPLE_RATE_24K
        return 0.25 * np.sin(2.0 * np.pi * 140.0 * t).astype(np.float32), SAMPLE_RATE_24K

    counts = bank.warm_from_backend(_mock_synth)
    assert len(called_texts) == len(HESITATION_CUES)
    assert set(counts.keys()) == set(HESITATION_CUES)

    base_clip = bank.get_clip("um_well", stretch_ratio=1.0)
    stretched_clip = bank.get_clip("um_well", stretch_ratio=0.78)
    assert stretched_clip.dtype == np.float32
    # rate=0.78 yields ~1.28x slower duration (within 1.18x-1.54x sonorant lengthening).
    ratio = stretched_clip.size / base_clip.size
    assert 1.18 <= ratio <= 1.54


def test_psh_pivot_tiers_non_repeating_cues_and_shm_bus_gaze() -> None:
    """Verify all 4 PSH-Pivot stall tiers, non-repeating cues, and ShmAvatarBus gaze values."""
    ctrl = PSHPivotController()

    t0 = ctrl.plan_stall(predicted_wait_ms=110.0, is_thinking=False)
    assert t0.tier == 0
    assert t0.kind == "direct"
    assert t0.cue_key == ""
    assert (t0.gaze_yaw, t0.gaze_pitch) == (0.0, 0.0)

    t1 = ctrl.plan_stall(predicted_wait_ms=320.0, is_thinking=False)
    assert t1.tier == 1
    assert t1.kind == "in_breath"
    assert t1.cue_key == "in_breath"
    assert t1.target_onset_ms == pytest.approx(20.0)
    assert (t1.gaze_yaw, t1.gaze_pitch) == (2.0, 1.5)

    seen_cues: list[str] = []
    for _ in range(8):
        # Pass constant turn_idx=0 on two turns to verify consecutive duplicate guard.
        t2 = ctrl.plan_stall(predicted_wait_ms=850.0, is_thinking=False)
        assert t2.tier == 2
        assert t2.kind == "um_lengthened"
        assert t2.cue_key in HESITATION_CUES
        assert t2.stretch_ratio == pytest.approx(0.78)
        assert (t2.gaze_yaw, t2.gaze_pitch) == (8.5, 5.0)
        seen_cues.append(t2.cue_key)
    for prev, curr in zip(seen_cues, seen_cues[1:]):
        assert prev != curr
    assert set(seen_cues) == set(HESITATION_CUES)

    t2_dup_a = ctrl.plan_stall(predicted_wait_ms=700.0, turn_idx=0)
    t2_dup_b = ctrl.plan_stall(predicted_wait_ms=700.0, turn_idx=0)
    assert t2_dup_a.cue_key != t2_dup_b.cue_key

    t3_wait = ctrl.plan_stall(predicted_wait_ms=1600.0, is_thinking=False)
    assert t3_wait.tier == 3
    assert t3_wait.kind == "breath_plus_preface"
    assert t3_wait.cue_key == "in_breath"
    assert t3_wait.target_onset_ms == pytest.approx(20.0)
    assert (t3_wait.gaze_yaw, t3_wait.gaze_pitch) == (8.5, 5.0)

    t3_think = ctrl.plan_stall(predicted_wait_ms=100.0, is_thinking=True)
    assert t3_think.tier == 3
    assert t3_think.kind == "breath_plus_preface"

    # Verify ShmAvatarBus publishes exact cognitive gaze aversion values.
    shm_name = f"arcuate_test_psh_{uuid.uuid4().hex[:8]}"
    yaw_idx = KINEMATIC_AFFECT_FIELDS.index("gaze_yaw_deg")
    pitch_idx = KINEMATIC_AFFECT_FIELDS.index("gaze_pitch_deg")
    arousal_idx = KINEMATIC_AFFECT_FIELDS.index("arousal_rms")

    with ShmAvatarBus(name=shm_name, capacity_frames=8, create=True) as bus:
        vec = ctrl.build_kinematic_vec(
            gaze_yaw=t2.gaze_yaw,
            gaze_pitch=t2.gaze_pitch,
            dialogue_state=DialogueState.THINKING_RETRIEVING,
            arousal_rms=0.14,
        )
        assert vec.dtype == np.float32
        assert vec.shape == (12,)

        bus.push_frame(
            pcm_24k=np.zeros(PCM_24K_SAMPLES, dtype=np.float32),
            dialogue_state=DialogueState.THINKING_RETRIEVING,
            kinematic_vec=vec,
        )
        frame = bus.read_frame(0)
        assert frame.dialogue_state == int(DialogueState.THINKING_RETRIEVING)
        assert float(frame.kinematic_affect_vec[yaw_idx]) == pytest.approx(8.5)
        assert float(frame.kinematic_affect_vec[pitch_idx]) == pytest.approx(5.0)
        assert float(frame.kinematic_affect_vec[arousal_idx]) == pytest.approx(0.14)
        bus.close(unlink=True)


def test_psh_pivot_self_repairs_and_glottal_cutoff_pcm() -> None:
    """Verify all 3 Levelt overt self-repair pivots and 8 ms glottal cutoff PCM shape."""
    ctrl = PSHPivotController()

    # 1. Contradiction / Override
    contra = ctrl.check_and_build_self_repair(
        speculative_lead="Yes, that item is available today for $200.",
        grounded_body="Sorry, that item is out of stock until next month.",
    )
    assert contra.triggered is True
    assert contra.repair_type == "contradiction"
    assert contra.cutoff_pause_ms == pytest.approx(100.0)
    assert contra.pivot_text == "Actually, wait, scratch that — "
    assert contra.full_repair_text.startswith("Actually, wait, scratch that — ")

    forced = ctrl.check_and_build_self_repair(
        speculative_lead="Checking that now.",
        grounded_body="The order was cancelled.",
        force_override=True,
    )
    assert forced.triggered is True
    assert forced.repair_type == "contradiction"
    assert forced.cutoff_pause_ms == pytest.approx(100.0)

    # 2. Specification / Narrowing
    spec = ctrl.check_and_build_self_repair(
        speculative_lead="Your flight looks like it departs this afternoon.",
        grounded_body="It leaves at 3:45 PM from Gate B12.",
    )
    assert spec.triggered is True
    assert spec.repair_type == "specification"
    assert spec.cutoff_pause_ms == pytest.approx(40.0)
    assert spec.pivot_text == "— or more specifically, "
    assert spec.full_repair_text == "— or more specifically, It leaves at 3:45 PM from Gate B12."

    # 3. Mid-Turn User Addendum
    addendum = ctrl.check_and_build_self_repair(
        speculative_lead="The standard quote is $400.",
        grounded_body="With your VIP code applied, the new total is $320.",
        user_addendum="Oh wait, apply my VIP discount too.",
    )
    assert addendum.triggered is True
    assert addendum.repair_type == "user_addendum"
    assert addendum.cutoff_pause_ms == pytest.approx(60.0)
    assert addendum.pivot_text == "— oh, got it, factoring that in, "

    # Non-committal filler lead should not trigger self-repair.
    none_plan = ctrl.check_and_build_self_repair(
        speculative_lead="Um, well, let me check...",
        grounded_body="Your balance is $3,842.",
    )
    assert none_plan.triggered is False
    assert none_plan.repair_type == "none"

    # Glottal cutoff PCM: 8 ms raised-cosine taper + exact micro-pause zeros.
    raw_pcm = np.ones(480, dtype=np.float32)  # 20 ms @ 24 kHz
    cut_pcm = apply_glottal_cutoff_pcm(raw_pcm, pause_ms=100.0)
    expected_pause = int(round(0.100 * SAMPLE_RATE_24K))
    assert cut_pcm.dtype == np.float32
    assert cut_pcm.shape == (480 + expected_pause,)
    # Beginning untouched, tail tapered cleanly to zero, micro-pause exact zeros.
    assert float(cut_pcm[0]) == pytest.approx(1.0)
    assert float(cut_pcm[479]) == pytest.approx(0.0, abs=1e-6)
    assert np.all(cut_pcm[480:] == 0.0)


class _MockTurnEars:
    def __init__(self, outputs: list[dict[str, float]]) -> None:
        self._outputs = list(outputs)
        self._idx = 0

    def step_16k(self, pcm_16k: np.ndarray) -> dict[str, float]:
        del pcm_16k
        res = self._outputs[min(self._idx, len(self._outputs) - 1)]
        self._idx += 1
        return res


class _MockStrataClient:
    def __init__(self, chunk_delay_s: float = 0.015) -> None:
        self.chunk_delay_s = chunk_delay_s
        self.calls: list[dict[str, object]] = []
        self.cancel_events: list[threading.Event] = []

    def stream_turn(
        self,
        user_text: str,
        thinking: bool = False,
        max_tokens: int = 256,
        cancel_event: threading.Event | None = None,
    ):
        self.calls.append(
            {
                "user_text": user_text,
                "thinking": thinking,
                "max_tokens": max_tokens,
            }
        )
        if cancel_event is not None:
            self.cancel_events.append(cancel_event)

        events = [
            PrefaceEvent(text="Checking your code", elapsed_ms=15.0),
            OralClauseEvent(
                text="Your gate code is 8142.",
                tone="warm",
                rate="normal",
                clause_idx=0,
                elapsed_ms=30.0,
            ),
            StatsEvent(
                ttft_ms=10.0,
                first_oral_clause_ms=30.0,
                total_ms=45.0,
                completion_tokens=12,
                tok_per_s=266.0,
            ),
        ]
        for ev in events:
            if cancel_event is not None and cancel_event.is_set():
                return
            time.sleep(self.chunk_delay_s)
            if cancel_event is not None and cancel_event.is_set():
                return
            yield ev


def test_pre_ignite_commit_saves_head_start_and_streams_events() -> None:
    """Verify PreIgniteController ignites at eot>=0.55 and commits at eot>=0.82."""
    ears = _MockTurnEars(
        [
            {"vad": 0.90, "eot": 0.12, "int": 0.01},
            {"vad": 0.25, "eot": 0.62, "int": 0.02},
            {"vad": 0.10, "eot": 0.88, "int": 0.01},
        ]
    )
    strata = _MockStrataClient(chunk_delay_s=0.01)
    ctrl = PreIgniteController(turn_ears=ears, strata_client=strata)
    chunk = np.zeros(1280, dtype=np.float32)

    r1 = ctrl.feed_user_chunk_16k(chunk, "What is my gate", thinking=True)
    assert r1["action"] == "idle"
    assert r1["ignited"] is False
    assert len(strata.calls) == 0

    r2 = ctrl.feed_user_chunk_16k(chunk, "What is my gate code?", thinking=True)
    assert r2["action"] == "ignited"
    assert r2["ignited"] is True
    assert r2["committed"] is False
    assert r2["event_queue"] is None

    time.sleep(0.035)
    r3 = ctrl.feed_user_chunk_16k(chunk, "What is my gate code?", thinking=True)
    assert r3["action"] == "committed"
    assert r3["committed"] is True
    assert r3["head_start_ms"] >= 30.0
    assert r3["commit_count"] == 1
    assert r3["false_commit_count"] == 0

    session = r3["session"]
    collected = list(session.iter_events(timeout_s=1.0))
    assert any(isinstance(ev, PrefaceEvent) for ev in collected)
    assert any(isinstance(ev, OralClauseEvent) for ev in collected)
    assert isinstance(collected[-1], StatsEvent)


def test_pre_ignite_rollback_on_user_resume_zero_false_commits() -> None:
    """Verify PreIgniteController triggers native cancel + drains queue on resume."""
    ears = _MockTurnEars(
        [
            {"vad": 0.20, "eot": 0.60, "int": 0.02},  # ignites
            {"vad": 0.85, "eot": 0.15, "int": 0.10},  # user resumes -> rollback
            {"vad": 0.10, "eot": 0.90, "int": 0.01},  # final EOT -> fresh commit
        ]
    )
    strata = _MockStrataClient(chunk_delay_s=0.01)
    ctrl = PreIgniteController(turn_ears=ears, strata_client=strata)
    chunk = np.zeros(1280, dtype=np.float32)

    r1 = ctrl.feed_user_chunk_16k(chunk, "Check my invoice")
    assert r1["action"] == "ignited"
    first_session = r1["session"]
    time.sleep(0.02)  # allow at least one event to stage before resume

    r2 = ctrl.feed_user_chunk_16k(chunk, "Check my invoice 3361")
    assert r2["action"] == "rollback"
    assert r2["rolled_back"] is True
    assert r2["committed"] is False
    assert r2["event_queue"] is None
    assert r2["rollback_count"] == 1
    assert r2["commit_count"] == 0
    assert r2["false_commit_count"] == 0
    assert strata.cancel_events[0].is_set() is True
    assert first_session.event_queue.empty()

    # Now user finishes speaking and EOT hits 0.90 -> clean commit on full utterance.
    r3 = ctrl.feed_user_chunk_16k(chunk, "Check my invoice 3361 please")
    assert r3["action"] == "committed"
    assert r3["committed"] is True
    assert r3["rollback_count"] == 1
    assert r3["commit_count"] == 1
    assert r3["false_commit_count"] == 0
    assert len(strata.calls) == 2
    assert strata.calls[1]["user_text"] == "Check my invoice 3361 please"


def test_pre_ignite_force_commit_from_ignited_and_idle() -> None:
    """Verify force_commit=True returns active event_queue and head_start_ms."""
    ears = _MockTurnEars(
        [
            {"vad": 0.20, "eot": 0.60, "int": 0.01},
            {"vad": 0.30, "eot": 0.65, "int": 0.01},
        ]
    )
    strata = _MockStrataClient(chunk_delay_s=0.005)
    ctrl = PreIgniteController(turn_ears=ears, strata_client=strata)
    chunk = np.zeros(1280, dtype=np.float32)

    r1 = ctrl.feed_user_chunk_16k(chunk, "Tell me about BT-123")
    assert r1["action"] == "ignited"
    time.sleep(0.02)

    r2 = ctrl.feed_user_chunk_16k(chunk, "Tell me about BT-123", force_commit=True)
    assert r2["action"] == "committed"
    assert r2["committed"] is True
    assert r2["head_start_ms"] >= 15.0
    assert r2["event_queue"] is r2["session"].event_queue
    assert r2["false_commit_count"] == 0

