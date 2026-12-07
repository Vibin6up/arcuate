"""Proposal 6 (PreIgnite-EOT): Speculative Strata ignition with EOT rollback/commit."""

from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any, Iterator

import numpy as np

from arcuate.strata_client import OralClauseEvent, PrefaceEvent, StatsEvent, StrataClient
from arcuate.turn_ears import TurnEars

StrataEvent = PrefaceEvent | OralClauseEvent | StatsEvent


@dataclass
class PreIgniteSession:
    """State for a single speculatively ignited Strata SSE stream."""

    session_id: int
    t_ignite_ns: int
    user_text: str
    thinking: bool
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    event_queue: queue.Queue[StrataEvent] = field(default_factory=queue.Queue)
    thread: threading.Thread | None = None
    committed: bool = False
    rolled_back: bool = False
    error: BaseException | None = None

    def iter_events(self, timeout_s: float = 10.0) -> Iterator[StrataEvent]:
        """Yield buffered and incoming Strata events until the stream completes."""
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                yield self.event_queue.get(timeout=0.01)
                continue
            except queue.Empty:
                if self.done_event.is_set() and self.event_queue.empty():
                    break
                if time.monotonic() >= deadline:
                    break
        if self.error is not None:
            raise RuntimeError(f"Speculative Strata stream failed: {self.error}") from self.error


class PreIgniteController:
    """Speculative Strata brain igniter driven by streaming Turn-Ears probabilities."""

    def __init__(
        self,
        turn_ears: TurnEars | Any,
        strata_client: StrataClient | Any,
        pre_ignite_threshold: float = 0.55,
        commit_threshold: float = 0.82,
        resume_vad_threshold: float = 0.65,
        resume_eot_ceiling: float = 0.30,
        max_tokens: int = 256,
        system_prompt: str | None = None,
    ) -> None:
        if not (0.0 < pre_ignite_threshold <= commit_threshold <= 1.0):
            raise ValueError(
                "Expected 0.0 < pre_ignite_threshold <= commit_threshold <= 1.0, "
                f"got pre_ignite={pre_ignite_threshold}, commit={commit_threshold}"
            )
        self.turn_ears = turn_ears
        self.strata_client = strata_client
        self.pre_ignite_threshold = float(pre_ignite_threshold)
        self.commit_threshold = float(commit_threshold)
        self.resume_vad_threshold = float(resume_vad_threshold)
        self.resume_eot_ceiling = float(resume_eot_ceiling)
        self.max_tokens = int(max_tokens)
        self.system_prompt = system_prompt

        self._session_seq = 0
        self._active_session: PreIgniteSession | None = None
        self.ignite_count: int = 0
        self.commit_count: int = 0
        self.rollback_count: int = 0
        self.false_commit_count: int = 0

    @property
    def active_session(self) -> PreIgniteSession | None:
        """Return the currently ignited, uncommitted speculative session, if any."""
        return self._active_session

    def _start_session(self, user_text_partial: str, thinking: bool) -> PreIgniteSession:
        self._session_seq += 1
        self.ignite_count += 1
        session = PreIgniteSession(
            session_id=self._session_seq,
            t_ignite_ns=time.perf_counter_ns(),
            user_text=user_text_partial,
            thinking=thinking,
        )

        def _worker() -> None:
            try:
                kwargs: dict[str, Any] = {
                    "user_text": user_text_partial,
                    "thinking": thinking,
                    "max_tokens": self.max_tokens,
                    "cancel_event": session.cancel_event,
                }
                if self.system_prompt is not None:
                    kwargs["system_prompt"] = self.system_prompt
                for event in self.strata_client.stream_turn(**kwargs):
                    if session.cancel_event.is_set():
                        break
                    session.event_queue.put(event)
            except BaseException as exc:  # pragma: no cover - surfaced on session.error
                if not session.cancel_event.is_set():
                    session.error = exc
            finally:
                session.done_event.set()

        thread = threading.Thread(
            target=_worker,
            name=f"pre-ignite-{session.session_id}",
            daemon=True,
        )
        session.thread = thread
        self._active_session = session
        thread.start()
        return session

    def _rollback_session(self, session: PreIgniteSession) -> int:
        session.cancel_event.set()
        session.rolled_back = True
        if session.thread is not None and session.thread.is_alive():
            session.thread.join(timeout=0.05)

        discarded = 0
        while True:
            try:
                session.event_queue.get_nowait()
                discarded += 1
            except queue.Empty:
                break

        self.rollback_count += 1
        self._active_session = None
        return discarded

    def cancel_active(self) -> bool:
        """Cancel and drain any active uncommitted speculative session."""
        if self._active_session is None:
            return False
        self._rollback_session(self._active_session)
        return True

    def reset(self) -> None:
        """Cancel any active speculative stream and reset Turn-Ears state if supported."""
        self.cancel_active()
        reset_fn = getattr(self.turn_ears, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def feed_user_chunk_16k(
        self,
        pcm_16k: np.ndarray,
        user_text_partial: str,
        thinking: bool = False,
        force_commit: bool = False,
        rest_activity: np.ndarray | float | None = None,
    ) -> dict[str, Any]:
        """Step Turn-Ears on 16 kHz user audio and manage speculative Strata ignition."""
        if rest_activity is not None:
            ears_out = self.turn_ears.step_16k(pcm_16k, rest_activity=rest_activity)
        else:
            ears_out = self.turn_ears.step_16k(pcm_16k)

        vad = float(ears_out.get("vad", 0.0))
        eot = float(ears_out.get("eot", 0.0))
        int_prob = float(ears_out.get("int", 0.0))

        session = self._active_session

        # 1. User resumed speaking before commit -> immediate native cancel + discard.
        if (
            session is not None
            and not force_commit
            and vad >= self.resume_vad_threshold
            and eot < self.resume_eot_ceiling
        ):
            discarded = self._rollback_session(session)
            return {
                "action": "rollback",
                "vad": vad,
                "eot": eot,
                "int": int_prob,
                "ignited": False,
                "committed": False,
                "rolled_back": True,
                "event_queue": None,
                "head_start_ms": 0.0,
                "discarded_events": discarded,
                "session": None,
                "ignite_count": self.ignite_count,
                "commit_count": self.commit_count,
                "rollback_count": self.rollback_count,
                "false_commit_count": self.false_commit_count,
            }

        newly_ignited = False
        # 2. Ignite speculatively when EOT crosses pre-ignite threshold (or force_commit).
        if session is None and (eot >= self.pre_ignite_threshold or force_commit):
            session = self._start_session(user_text_partial=user_text_partial, thinking=thinking)
            newly_ignited = True

        # 3. Commit and hand over active queue once EOT confirms or force_commit=True.
        if session is not None and (eot >= self.commit_threshold or force_commit):
            head_start_ms = (time.perf_counter_ns() - session.t_ignite_ns) / 1_000_000.0
            session.committed = True
            self.commit_count += 1
            self._active_session = None
            return {
                "action": "committed",
                "vad": vad,
                "eot": eot,
                "int": int_prob,
                "ignited": True,
                "committed": True,
                "rolled_back": False,
                "event_queue": session.event_queue,
                "head_start_ms": float(head_start_ms),
                "discarded_events": 0,
                "session": session,
                "ignite_count": self.ignite_count,
                "commit_count": self.commit_count,
                "rollback_count": self.rollback_count,
                "false_commit_count": self.false_commit_count,
            }

        action = "ignited" if newly_ignited else ("waiting" if session is not None else "idle")
        return {
            "action": action,
            "vad": vad,
            "eot": eot,
            "int": int_prob,
            "ignited": session is not None,
            "committed": False,
            "rolled_back": False,
            "event_queue": None,
            "head_start_ms": 0.0,
            "discarded_events": 0,
            "session": session,
            "ignite_count": self.ignite_count,
            "commit_count": self.commit_count,
            "rollback_count": self.rollback_count,
            "false_commit_count": self.false_commit_count,
        }
