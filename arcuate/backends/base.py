"""Abstract voice backend interface and per-turn telemetry dataclass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from arcuate.shm_bus import ShmAvatarBus


@dataclass
class TurnResult:
    """Telemetry and output summary for a single synthesized conversational turn."""

    case_id: str
    backend: str
    wav_path: str
    sample_rate: int
    duration_s: float
    ttfa_ms: float
    total_synth_ms: float
    rtf: float
    frame_latencies_ms: list[float] = field(default_factory=list)
    span_prefill_latencies_ms: list[float] = field(default_factory=list)
    barge_in_stop_latency_ms: float | None = None
    spoken_ledger_text: str = ""
    model_text_tokens: int = 0
    peak_gpu1_vram_mib: float = 0.0
    host_ram_delta_mib: float = 0.0
    error: str | None = None
    floor_claim_ms: float | None = None
    stall_kind: str = "direct"
    self_repair_triggered: bool = False
    unread_remainder: str = ""


class VoiceBackend(ABC):
    """Unified interface for Arcuate speech synthesis backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this backend."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights onto GPU 1 and warm up inference paths."""

    @abstractmethod
    def reset(self) -> None:
        """Reset per-conversation / per-turn streaming state without unloading weights."""

    @abstractmethod
    def synthesize_span_turn(
        self,
        case_id: str,
        user_prompt_wav: str | Path | None,
        brain_oral_text: str,
        tone: str,
        rate: str,
        out_wav_path: str | Path,
        shm_bus: ShmAvatarBus | None = None,
        barge_in_at_s: float | None = None,
        barge_in_wav: str | Path | None = None,
        predicted_wait_ms: float = 0.0,
        is_thinking: bool = False,
        speculative_lead: str | None = None,
        user_addendum: str | None = None,
        force_self_repair: bool = False,
    ) -> TurnResult:
        """Synthesize a turn (optionally writing frames to ``shm_bus`` and handling barge-in)."""

    @abstractmethod
    def close(self) -> None:
        """Release model weights and backend resources."""
