"""Async Hermes Gateway Session & Strata Persona Bridge for Project Arcuate."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import contextlib
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import socket
import time
from typing import Any
from urllib.parse import urlparse

import aiohttp

from arcuate.strata_client import (
    DEFAULT_STRATA_MODEL,
    DEFAULT_STRATA_URL,
    FAST_SYSTEM_PROMPT,
    THINKING_SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)

DEFAULT_HERMES_URL = "http://127.0.0.1:8642"
DEFAULT_HERMES_HOME = Path.home() / ".hermes"
DEFAULT_SOUL_PATH = DEFAULT_HERMES_HOME / "SOUL.md"
DEFAULT_FLOOR_HOLDER_INTERVAL_S = 3.5
THINKING_TOOL_BED = "THINKING_TOOL_BED"

_FENCE_OPEN_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\r?\n?")
_CLAUSE_END_RE = re.compile(r"[.!?;:\u2014](?:[\"'\)\]]*)(?=\s|$)")
_OPEN_TAG_RE = re.compile(r"<(preface|think|oral)(?:\s+([^>]*))?>", re.IGNORECASE)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*["\']([^"\']*)["\']')
_INLINE_MD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__|`([^`]+)`")

_YES_APPROVAL_TOKENS = frozenset(
    {
        "once",
        "yes",
        "yeah",
        "yep",
        "yup",
        "approve",
        "approved",
        "allow",
        "ok",
        "okay",
        "sure",
        "go ahead",
        "confirm",
        "do it",
    }
)
_NO_APPROVAL_TOKENS = frozenset(
    {
        "deny",
        "no",
        "nope",
        "nah",
        "reject",
        "rejected",
        "cancel",
        "stop",
        "decline",
        "don't",
        "dont",
    }
)
_EXTENDED_APPROVAL_TOKENS = frozenset({"session", "always"})

_TOOL_SPOKEN_STATUS_MAP: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("terminal", "bash", "sh", "shell", "exec", "execute_code", "run_command", "python"),
        "Running a quick command...",
    ),
    (
        ("read_file", "view_file", "list_dir", "find", "search_files", "grep", "glob", "ls"),
        "Checking files...",
    ),
    (
        ("write_file", "edit_file", "patch", "replace_file", "create_file"),
        "Updating files...",
    ),
    (
        ("web_search", "search_web", "web_extract", "fetch_url", "curl"),
        "Looking that up...",
    ),
    (("browser",), "Checking that page..."),
    (("delegate", "subagent", "spawn"), "Checking with a helper task..."),
    (("memory", "session_search"), "Checking prior notes..."),
)


@dataclass(frozen=True)
class PrefaceCue:
    """Short spoken floor-holder cue emitted before or during thinking/tool calls."""

    text: str
    elapsed_ms: float = 0.0
    source: str = "reasoning"
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class ThinkTraceEvent:
    """Internal reasoning trace surfaced for UI/telemetry without direct TTS read-out."""

    text: str
    elapsed_ms: float = 0.0
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class ToolStatusEvent:
    """Concise human-friendly tool status that triggers ``THINKING_TOOL_BED``."""

    tool_name: str
    spoken_status: str
    phase: str = "started"
    tool_bed: str = THINKING_TOOL_BED
    triggers_tool_bed: bool = True
    preview: str = ""
    tool_call_id: str | None = None
    is_error: bool = False
    elapsed_ms: float = 0.0
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class TextDeltaEvent:
    """Assistant spoken clause or raw text delta."""

    text: str
    channel: str = "spoken"
    tone: str = "warm"
    rate: str = "normal"
    clause_idx: int | None = None
    is_final: bool = False
    elapsed_ms: float = 0.0
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class ArtifactReadyEvent:
    """Non-oral structured artifact (code block, diff, table) split from speech."""

    artifact_type: str
    content: str
    language: str = ""
    title: str = ""
    elapsed_ms: float = 0.0
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class ApprovalRequestEvent:
    """Pending dangerous-action approval request surfaced for spoken yes/no resolution."""

    request_id: str
    run_id: str
    command: str = ""
    description: str = ""
    spoken_prompt: str = ""
    choices: tuple[str, ...] = ("once", "deny")
    elapsed_ms: float = 0.0
    session_id: str | None = None


@dataclass(frozen=True)
class TurnStatsEvent:
    """End-of-turn latency and token throughput metrics."""

    ttft_ms: float
    first_oral_ms: float
    total_ms: float
    completion_tokens: int = 0
    tok_per_s: float = 0.0
    mode: str = "hermes_api"
    run_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class TurnDoneEvent:
    """Terminal lifecycle marker for a bridge turn."""

    status: str = "completed"
    final_text: str = ""
    run_id: str | None = None
    session_id: str | None = None
    elapsed_ms: float = 0.0


@dataclass(frozen=True)
class TurnErrorEvent:
    """Error surfaced by the Hermes session bridge or fallback backend."""

    message: str
    code: str = "bridge_error"
    recoverable: bool = False
    run_id: str | None = None
    session_id: str | None = None
    elapsed_ms: float = 0.0


BridgeEvent = (
    PrefaceCue
    | ThinkTraceEvent
    | ToolStatusEvent
    | TextDeltaEvent
    | ArtifactReadyEvent
    | ApprovalRequestEvent
    | TurnStatsEvent
    | TurnDoneEvent
    | TurnErrorEvent
)


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_inline_markdown_for_speech(text: str) -> str:
    """Remove simple inline markdown decorators while preserving spoken words."""
    out = _INLINE_MD_RE.sub(lambda m: m.group(1) or m.group(2) or m.group(3) or "", text)
    out = re.sub(r"^\s{0,3}#{1,6}\s+", "", out, flags=re.MULTILINE)
    return _normalize_whitespace(out)


def _trailing_backtick_run(text: str) -> int:
    """Count trailing backticks (up to 2) so partial ````` across chunks stays buffered."""
    if text.endswith("``") and not text.endswith("```"):
        return 2
    if text.endswith("`") and not text.endswith("``"):
        return 1
    return 0


def _trailing_tag_prefix_len(text: str, closing_tag: str) -> int:
    lower_text = text.lower()
    max_check = min(len(lower_text), len(closing_tag) - 1)
    for k in range(max_check, 0, -1):
        if lower_text.endswith(closing_tag[:k]):
            return k
    return 0


def _parse_oral_attrs(attr_str: str | None) -> tuple[str, str]:
    tone = "warm"
    rate = "normal"
    if not attr_str:
        return tone, rate
    for key, val in _ATTR_RE.findall(attr_str):
        k = key.lower()
        if k == "tone" and val:
            tone = val.lower()
        elif k == "rate" and val:
            rate = val.lower()
    return tone, rate


def _resolve_api_token(explicit_token: str | None) -> str | None:
    """Resolve API bearer token from explicit arg or process env only (never reads .env)."""
    if explicit_token is not None:
        stripped = explicit_token.strip()
        return stripped or None
    for env_key in ("HERMES_API_KEY", "API_SERVER_KEY"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def load_hermes_soul_persona(
    soul_path: Path | None = None,
    *,
    max_chars: int = 1200,
) -> str:
    """Load non-secret persona instructions from ``SOUL.md``, truncated safely."""
    path = Path(soul_path) if soul_path is not None else DEFAULT_SOUL_PATH
    # Never read .env or secret-bearing files even if misconfigured.
    if path.name == ".env" or path.name.startswith(".env."):
        raise ValueError("Refusing to read secret .env file as persona")
    if max_chars <= 0 or not path.is_file():
        return ""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not raw:
        return ""
    if len(raw) <= max_chars:
        return raw
    clipped = raw[:max_chars].rsplit(" ", 1)[0].strip()
    return (clipped or raw[:max_chars]).rstrip() + "..."


def format_ear_affect_hint(hint: str | None) -> str | None:
    """Normalize an Ear-to-Brain vocal affect clue into ``[Vocal affect clue: ...]``."""
    if hint is None:
        return None
    cleaned = _normalize_whitespace(hint)
    if not cleaned:
        return None
    if cleaned.lower().startswith("[vocal affect clue:"):
        return cleaned
    return f"[Vocal affect clue: {cleaned}]"


def build_strata_persona_prompt(
    soul_text: str,
    *,
    affect_hint: str | None = None,
    thinking: bool = True,
    steer_correction: str | None = None,
) -> str:
    """Compose the Strata Direct Persona fallback system prompt."""
    base_oral = THINKING_SYSTEM_PROMPT if thinking else FAST_SYSTEM_PROMPT
    sections: list[str] = []
    if soul_text.strip():
        sections.append(f"Persona guidance:\n{soul_text.strip()}")
    sections.append(
        "Voice delivery rules:\n"
        f"{base_oral}\n"
        "Speak directly and naturally as a real-time conversational partner without "
        "markdown formatting, bullet lists, or reading code symbols aloud."
    )
    formatted_hint = format_ear_affect_hint(affect_hint)
    if formatted_hint:
        sections.append(
            f"Listener vocal affect context: {formatted_hint}. "
            "Adapt your vocal tone and empathy accordingly without explicitly quoting the tag."
        )
    if steer_correction and steer_correction.strip():
        sections.append(
            f"Mid-turn user steering correction: {steer_correction.strip()}. "
            "Immediately pivot your response to satisfy this correction."
        )
    return "\n\n".join(sections)


def normalize_approval_decision(decision: str) -> str:
    """Normalize spoken yes/no or canonical approval words into Hermes API choices."""
    cleaned = _normalize_whitespace(decision).lower().strip(".!?,;:")
    if cleaned in _EXTENDED_APPROVAL_TOKENS:
        return cleaned
    if cleaned in _YES_APPROVAL_TOKENS:
        return "once"
    if cleaned in _NO_APPROVAL_TOKENS:
        return "deny"
    raise ValueError(
        f"Unsupported approval decision {decision!r}; expected yes/once or no/deny."
    )


def tool_status_to_spoken(
    tool_name: str | None,
    *,
    phase: str = "started",
    preview: str = "",
    is_error: bool = False,
) -> str:
    """Map a Hermes tool lifecycle event into a concise spoken status line."""
    del preview
    name_low = (tool_name or "").strip().lower()
    if phase == "completed":
        return "That tool ran into an issue." if is_error else ""
    if phase == "failed" or is_error:
        return "That tool ran into an issue."

    for keywords, spoken in _TOOL_SPOKEN_STATUS_MAP:
        if any(kw in name_low for kw in keywords):
            return spoken
    if name_low:
        readable = name_low.replace("_", " ").replace("-", " ")
        return f"Running {readable}..."
    return "Working on that step..."


def _reasoning_to_preface(text: str) -> str:
    """Condense raw reasoning/thinking text into a short 4-8 word spoken floor-holder."""
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return "Let me think through that."
    first_sentence = re.split(r"[.!?\n]", cleaned, maxsplit=1)[0].strip()
    words = first_sentence.split()
    if len(words) <= 8:
        return first_sentence.rstrip(",;:") + "."
    return " ".join(words[:7]).rstrip(",;:") + "..."


class FloorHolderThrottler:
    """Rate-limit spoken floor-holder cues to at most once every ``min_interval_s``."""

    def __init__(
        self,
        min_interval_s: float = DEFAULT_FLOOR_HOLDER_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_interval_s = max(0.0, float(min_interval_s))
        self._clock = clock
        self._last_emit_s: float | None = None

    def reset(self) -> None:
        self._last_emit_s = None

    def note_emitted(self) -> None:
        self._last_emit_s = self._clock()

    def try_acquire(self) -> bool:
        now = self._clock()
        if self._last_emit_s is None or (now - self._last_emit_s) >= self.min_interval_s:
            self._last_emit_s = now
            return True
        return False


class StreamingBimodalSplitter:
    """Incrementally separate streamed assistant prose from fenced code artifacts."""

    def __init__(
        self,
        *,
        run_id: str | None = None,
        session_id: str | None = None,
        tone: str = "warm",
        rate: str = "normal",
    ) -> None:
        self.run_id = run_id
        self.session_id = session_id
        self.tone = tone
        self.rate = rate
        self._buf: str = ""
        self._in_code: bool = False
        self._code_lang: str = ""
        self._code_buf: str = ""
        self._spoken_buf: str = ""
        self._clause_idx: int = 0

    def set_prosody(self, tone: str, rate: str) -> None:
        self.tone = tone
        self.rate = rate

    def _drain_spoken(self, elapsed_ms: float, *, final: bool) -> list[TextDeltaEvent]:
        events: list[TextDeltaEvent] = []
        while self._spoken_buf:
            match = _CLAUSE_END_RE.search(self._spoken_buf)
            if match is not None:
                split_at = match.end()
                chunk = self._spoken_buf[:split_at]
                self._spoken_buf = self._spoken_buf[split_at:].lstrip()
                cleaned = _strip_inline_markdown_for_speech(chunk)
                if cleaned:
                    events.append(
                        TextDeltaEvent(
                            text=cleaned,
                            channel="spoken",
                            tone=self.tone,
                            rate=self.rate,
                            clause_idx=self._clause_idx,
                            is_final=False,
                            elapsed_ms=elapsed_ms,
                            run_id=self.run_id,
                            session_id=self.session_id,
                        )
                    )
                    self._clause_idx += 1
                continue

            if not final:
                break
            cleaned = _strip_inline_markdown_for_speech(self._spoken_buf)
            self._spoken_buf = ""
            if cleaned:
                events.append(
                    TextDeltaEvent(
                        text=cleaned,
                        channel="spoken",
                        tone=self.tone,
                        rate=self.rate,
                        clause_idx=self._clause_idx,
                        is_final=True,
                        elapsed_ms=elapsed_ms,
                        run_id=self.run_id,
                        session_id=self.session_id,
                    )
                )
                self._clause_idx += 1
            break
        return events

    def feed(
        self, delta: str, elapsed_ms: float = 0.0
    ) -> list[TextDeltaEvent | ArtifactReadyEvent]:
        """Feed one assistant text chunk and emit ready spoken clauses or code artifacts."""
        if not delta:
            return []
        self._buf += delta
        events: list[TextDeltaEvent | ArtifactReadyEvent] = []

        while self._buf:
            if not self._in_code:
                fence_idx = self._buf.find("```")
                if fence_idx == -1:
                    hold = _trailing_backtick_run(self._buf)
                    ready_len = len(self._buf) - hold
                    if ready_len <= 0:
                        break
                    self._spoken_buf += self._buf[:ready_len]
                    self._buf = self._buf[ready_len:]
                    events.extend(self._drain_spoken(elapsed_ms, final=False))
                    break

                if fence_idx > 0:
                    self._spoken_buf += self._buf[:fence_idx]
                    self._buf = self._buf[fence_idx:]
                    events.extend(self._drain_spoken(elapsed_ms, final=True))
                    continue

                nl_idx = self._buf.find("\n")
                if nl_idx == -1 and len(self._buf) < 40:
                    # Wait for newline after opening ```lang fence.
                    break
                header_match = _FENCE_OPEN_RE.match(self._buf)
                if header_match:
                    self._code_lang = header_match.group(1).strip()
                    self._buf = self._buf[header_match.end() :]
                else:
                    self._code_lang = ""
                    self._buf = self._buf[3:]
                self._in_code = True
                self._code_buf = ""
                continue

            close_idx = self._buf.find("```")
            if close_idx == -1:
                hold = _trailing_backtick_run(self._buf)
                ready_len = len(self._buf) - hold
                if ready_len > 0:
                    self._code_buf += self._buf[:ready_len]
                    self._buf = self._buf[ready_len:]
                break

            self._code_buf += self._buf[:close_idx]
            self._buf = self._buf[close_idx + 3 :].lstrip("\r\n")
            events.append(
                ArtifactReadyEvent(
                    artifact_type="code",
                    content=self._code_buf.rstrip("\r\n"),
                    language=self._code_lang,
                    title=f"{self._code_lang or 'code'} snippet",
                    elapsed_ms=elapsed_ms,
                    run_id=self.run_id,
                    session_id=self.session_id,
                )
            )
            self._in_code = False
            self._code_lang = ""
            self._code_buf = ""

        return events

    def finish(
        self, elapsed_ms: float = 0.0
    ) -> list[TextDeltaEvent | ArtifactReadyEvent]:
        """Flush any trailing spoken prose or unclosed code artifact at EOF."""
        events: list[TextDeltaEvent | ArtifactReadyEvent] = []
        if self._in_code:
            self._code_buf += self._buf
            self._buf = ""
            if self._code_buf.strip():
                events.append(
                    ArtifactReadyEvent(
                        artifact_type="code",
                        content=self._code_buf.rstrip("\r\n"),
                        language=self._code_lang,
                        title=f"{self._code_lang or 'code'} snippet",
                        elapsed_ms=elapsed_ms,
                        run_id=self.run_id,
                        session_id=self.session_id,
                    )
                )
            self._in_code = False
            self._code_buf = ""
            self._code_lang = ""
        elif self._buf:
            self._spoken_buf += self._buf
            self._buf = ""

        events.extend(self._drain_spoken(elapsed_ms, final=True))
        return events


class _TagStreamExtractor:
    """Extract ``<preface>``, ``<think>``, and ``<oral>`` segments while preserving thinking."""

    def __init__(self) -> None:
        self._state = "OUTSIDE"
        self._buf = ""
        self._tone = "warm"
        self._rate = "normal"
        self._saw_any_tag = False

    def feed(self, content_chunk: str) -> list[tuple[str, str, str, str]]:
        """Return tuples of ``(kind, text, tone, rate)`` where kind is preface|think|oral."""
        if not content_chunk:
            return []
        self._buf += content_chunk
        out: list[tuple[str, str, str, str]] = []

        while self._buf:
            if self._state == "OUTSIDE":
                lt_idx = self._buf.find("<")
                if lt_idx == -1:
                    if not self._buf.strip():
                        self._buf = ""
                        break
                    if not self._saw_any_tag and len(self._buf.lstrip()) < 24:
                        break
                    out.append(("oral", self._buf, self._tone, self._rate))
                    self._buf = ""
                    break

                if lt_idx > 0:
                    leading = self._buf[:lt_idx]
                    self._buf = self._buf[lt_idx:]
                    if leading.strip():
                        out.append(("oral", leading, self._tone, self._rate))
                    continue

                gt_idx = self._buf.find(">")
                if gt_idx == -1:
                    break

                tag_text = self._buf[: gt_idx + 1]
                match = _OPEN_TAG_RE.match(tag_text)
                if match:
                    self._saw_any_tag = True
                    tag_name = match.group(1).lower()
                    self._buf = self._buf[gt_idx + 1 :]
                    if tag_name == "preface":
                        self._state = "PREFACE"
                    elif tag_name == "think":
                        self._state = "THINK"
                    elif tag_name == "oral":
                        self._tone, self._rate = _parse_oral_attrs(match.group(2))
                        self._state = "ORAL"
                    continue

                self._buf = self._buf[1:]
                continue

            if self._state == "PREFACE":
                close_match = re.search(r"</preface>", self._buf, re.IGNORECASE)
                if close_match is None:
                    break
                text = _normalize_whitespace(self._buf[: close_match.start()])
                self._buf = self._buf[close_match.end() :]
                self._state = "OUTSIDE"
                if text:
                    out.append(("preface", text, self._tone, self._rate))
                continue

            if self._state == "THINK":
                close_match = re.search(r"</think>", self._buf, re.IGNORECASE)
                if close_match is not None:
                    piece = self._buf[: close_match.start()]
                    self._buf = self._buf[close_match.end() :]
                    self._state = "OUTSIDE"
                    if piece:
                        out.append(("think", piece, self._tone, self._rate))
                    continue
                keep = _trailing_tag_prefix_len(self._buf, "</think>")
                ready = len(self._buf) - keep
                if ready > 0:
                    out.append(("think", self._buf[:ready], self._tone, self._rate))
                    self._buf = self._buf[ready:]
                break

            if self._state == "ORAL":
                close_match = re.search(r"</oral>", self._buf, re.IGNORECASE)
                if close_match is not None:
                    piece = self._buf[: close_match.start()]
                    self._buf = self._buf[close_match.end() :]
                    self._state = "OUTSIDE"
                    if piece:
                        out.append(("oral", piece, self._tone, self._rate))
                    continue
                keep = _trailing_tag_prefix_len(self._buf, "</oral>")
                ready = len(self._buf) - keep
                if ready > 0:
                    out.append(("oral", self._buf[:ready], self._tone, self._rate))
                    self._buf = self._buf[ready:]
                break

        return out

    def finish(self) -> list[tuple[str, str, str, str]]:
        out: list[tuple[str, str, str, str]] = []
        if not self._buf:
            self._state = "OUTSIDE"
            return out
        if self._state == "PREFACE" and self._buf.strip():
            out.append(("preface", _normalize_whitespace(self._buf), self._tone, self._rate))
        elif self._state == "THINK" and self._buf.strip():
            out.append(("think", self._buf, self._tone, self._rate))
        elif self._buf.strip():
            out.append(("oral", self._buf, self._tone, self._rate))
        self._buf = ""
        self._state = "OUTSIDE"
        return out


async def _iter_sse_frames(
    response: aiohttp.ClientResponse,
    abort_event: asyncio.Event | None = None,
) -> AsyncIterator[tuple[str | None, str]]:
    """Yield ``(event_name, data_payload)`` pairs from an aiohttp SSE stream."""
    event_name: str | None = None
    data_lines: list[str] = []

    while True:
        if abort_event is not None and abort_event.is_set():
            break
        read_task = asyncio.create_task(response.content.readline())
        if abort_event is None:
            raw_line = await read_task
        else:
            abort_task = asyncio.create_task(abort_event.wait())
            done, pending = await asyncio.wait(
                {read_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            if abort_task in done and read_task not in done:
                break
            raw_line = read_task.result()
        if not raw_line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
            break
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip() or None
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())


def resolve_hermes_control_socket(home: Path | None = None) -> Path | None:
    """Safely locate Hermes ``gateway.sock`` (or pointer target) without reading secrets."""
    base = Path(home) if home is not None else DEFAULT_HERMES_HOME
    direct = base / "gateway.sock"
    with contextlib.suppress(OSError):
        if direct.exists():
            return direct
    pointer = base / "gateway.sock.path"
    with contextlib.suppress(OSError):
        if pointer.is_file():
            target = pointer.read_text(encoding="utf-8-sig").strip()
            if target and Path(target).exists():
                return Path(target)
    return None


class HermesSessionBridge:
    """Async bridge between Arcuate voice turns and Hermes API or Strata persona."""

    def __init__(
        self,
        *,
        hermes_url: str | None = None,
        strata_url: str = DEFAULT_STRATA_URL,
        strata_model: str = DEFAULT_STRATA_MODEL,
        session_id: str | None = None,
        session_key: str | None = None,
        api_token: str | None = None,
        use_strata_persona: bool = False,
        allow_strata_fallback: bool = True,
        api_mode: str = "runs",
        soul_path: Path | None = None,
        soul_max_chars: int = 1200,
        bimodal: bool = True,
        floor_holder_interval_s: float = DEFAULT_FLOOR_HOLDER_INTERVAL_S,
        timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        hermes_home: Path | None = None,
    ) -> None:
        raw_hermes_url = (
            hermes_url
            if hermes_url is not None
            else os.environ.get("HERMES_API_URL", DEFAULT_HERMES_URL)
        )
        self.hermes_url = raw_hermes_url.rstrip("/")
        self.strata_url = strata_url.rstrip("/")
        self.strata_model = strata_model
        self.session_id = session_id
        self.session_key = session_key
        self._api_token = _resolve_api_token(api_token)
        self.use_strata_persona = bool(use_strata_persona)
        self.allow_strata_fallback = bool(allow_strata_fallback)
        self.api_mode = api_mode
        self.soul_path = Path(soul_path) if soul_path is not None else DEFAULT_SOUL_PATH
        self.soul_max_chars = int(soul_max_chars)
        self.bimodal = bool(bimodal)
        self.floor_holder_interval_s = float(floor_holder_interval_s)
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self.hermes_home = Path(hermes_home) if hermes_home is not None else DEFAULT_HERMES_HOME

        self._http_session: aiohttp.ClientSession | None = None
        self._ear_affect_hint: str | None = None
        self._active_run_id: str | None = None
        self._active_session_id: str | None = session_id
        self._active_mode: str | None = None
        self._pending_approval: ApprovalRequestEvent | None = None
        self._stop_requested: bool = False
        self._pending_steer_text: str | None = None
        self._stream_abort_event: asyncio.Event | None = None
        self._active_stream_task: asyncio.Task[Any] | None = None
        self._throttler = FloorHolderThrottler(
            min_interval_s=self.floor_holder_interval_s,
            clock=self._clock,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(hermes_url={self.hermes_url!r}, "
            f"strata_url={self.strata_url!r}, use_strata_persona={self.use_strata_persona!r})"
        )

    async def __aenter__(self) -> HermesSessionBridge:
        await self._ensure_session()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def _ensure_session(self) -> aiohttp.ClientSession:
        if self._http_session is None or self._http_session.closed:
            timeout = aiohttp.ClientTimeout(total=None, connect=min(5.0, self.timeout_s), sock_read=self.timeout_s)
            self._http_session = aiohttp.ClientSession(timeout=timeout)
        return self._http_session

    async def close(self) -> None:
        """Cancel any active stream task and close the underlying HTTP client."""
        await self.stop_active_run()
        if self._http_session is not None and not self._http_session.closed:
            await self._http_session.close()
        self._http_session = None

    def set_ear_affect_hint(self, hint: str | None) -> None:
        """Set or clear the latest Ear-to-Brain vocal affect clue."""
        self._ear_affect_hint = format_ear_affect_hint(hint)

    @property
    def ear_affect_hint(self) -> str | None:
        return self._ear_affect_hint

    @property
    def active_run_id(self) -> str | None:
        return self._active_run_id

    @property
    def pending_approval(self) -> ApprovalRequestEvent | None:
        return self._pending_approval

    def _hermes_headers(self, *, accept_sse: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if accept_sse:
            headers["Accept"] = "text/event-stream"
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"
        if self.session_key:
            headers["X-Hermes-Session-Key"] = self.session_key
        return headers

    def probe_control_socket(self, timeout_s: float = 0.5) -> dict[str, Any] | None:
        """Query Hermes local Unix control socket ``identify`` if present."""
        sock_path = resolve_hermes_control_socket(self.hermes_home)
        if sock_path is None:
            return None
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(timeout_s)
                sock.connect(str(sock_path))
                sock.sendall(b'{"verb":"identify"}\n')
                raw = sock.recv(16384)
            line = raw.decode("utf-8", errors="replace").splitlines()[0]
            payload = json.loads(line)
            return payload if isinstance(payload, dict) else None
        except (OSError, ValueError, IndexError):
            return None

    async def probe_hermes_api(self, timeout_s: float = 1.0) -> bool:
        """Return ``True`` if the configured Hermes HTTP API server answers cleanly."""
        session = await self._ensure_session()
        headers = self._hermes_headers()
        probe_timeout = aiohttp.ClientTimeout(total=timeout_s)
        for path in ("/v1/capabilities", "/v1/models", "/health"):
            try:
                async with session.get(
                    f"{self.hermes_url}{path}",
                    headers=headers,
                    timeout=probe_timeout,
                ) as resp:
                    if resp.status < 500:
                        return True
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                continue
        return False

    def _elapsed_ms(self, t0_ns: int) -> float:
        return (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    def _create_splitter(
        self, run_id: str | None, session_id: str | None
    ) -> StreamingBimodalSplitter | None:
        if not self.bimodal:
            return None
        return StreamingBimodalSplitter(run_id=run_id, session_id=session_id)

    def _maybe_emit_reasoning(
        self,
        text: str,
        *,
        elapsed_ms: float,
        run_id: str | None,
        session_id: str | None,
        out: list[BridgeEvent],
    ) -> None:
        cleaned = _normalize_whitespace(text)
        if not cleaned:
            return
        out.append(
            ThinkTraceEvent(
                text=cleaned,
                elapsed_ms=elapsed_ms,
                run_id=run_id,
                session_id=session_id,
            )
        )
        if self._throttler.try_acquire():
            out.append(
                PrefaceCue(
                    text=_reasoning_to_preface(cleaned),
                    elapsed_ms=elapsed_ms,
                    source="reasoning",
                    run_id=run_id,
                    session_id=session_id,
                )
            )

    def _translate_hermes_sse_event(
        self,
        sse_name: str | None,
        payload: dict[str, Any],
        *,
        splitter: StreamingBimodalSplitter | None,
        t0_ns: int,
        state: dict[str, Any],
    ) -> list[BridgeEvent]:
        """Translate one parsed Hermes SSE frame into zero or more ``BridgeEvent`` items."""
        events: list[BridgeEvent] = []
        elapsed_ms = self._elapsed_ms(t0_ns)
        ev_type = (payload.get("event") or sse_name or "").strip().lower()
        run_id = payload.get("run_id") or state.get("run_id")
        session_id = payload.get("session_id") or state.get("session_id")
        if run_id:
            state["run_id"] = run_id
            self._active_run_id = run_id
        if session_id:
            state["session_id"] = session_id
            self._active_session_id = session_id
        if splitter is not None:
            splitter.run_id = run_id
            splitter.session_id = session_id

        if ev_type in {"run.started", "message.started", "run.queued", "replay.truncated"}:
            return events

        if ev_type in {"reasoning.available", "reasoning", "think"}:
            think_text = payload.get("text") or payload.get("delta") or payload.get("content") or ""
            if state.get("ttft_ms") is None and think_text:
                state["ttft_ms"] = elapsed_ms
            self._maybe_emit_reasoning(
                str(think_text),
                elapsed_ms=elapsed_ms,
                run_id=run_id,
                session_id=session_id,
                out=events,
            )
            return events

        if ev_type in {"tool.progress", "tool_progress"}:
            tool_name = str(payload.get("tool_name") or payload.get("tool") or "")
            delta_text = str(payload.get("delta") or payload.get("text") or "")
            if tool_name == "_thinking":
                if state.get("ttft_ms") is None and delta_text:
                    state["ttft_ms"] = elapsed_ms
                self._maybe_emit_reasoning(
                    delta_text,
                    elapsed_ms=elapsed_ms,
                    run_id=run_id,
                    session_id=session_id,
                    out=events,
                )
                return events
            spoken = tool_status_to_spoken(tool_name, phase="progress")
            events.append(
                ToolStatusEvent(
                    tool_name=tool_name or "tool",
                    spoken_status=spoken,
                    phase="progress",
                    tool_bed=THINKING_TOOL_BED,
                    triggers_tool_bed=True,
                    preview=str(payload.get("preview") or delta_text),
                    tool_call_id=payload.get("tool_call_id"),
                    elapsed_ms=elapsed_ms,
                    run_id=run_id,
                    session_id=session_id,
                )
            )
            return events

        if ev_type in {"tool.started", "tool_start"}:
            tool_name = str(payload.get("tool") or payload.get("tool_name") or "tool")
            preview = str(payload.get("preview") or "")
            spoken = tool_status_to_spoken(tool_name, phase="started", preview=preview)
            events.append(
                ToolStatusEvent(
                    tool_name=tool_name,
                    spoken_status=spoken,
                    phase="started",
                    tool_bed=THINKING_TOOL_BED,
                    triggers_tool_bed=True,
                    preview=preview,
                    tool_call_id=payload.get("tool_call_id"),
                    elapsed_ms=elapsed_ms,
                    run_id=run_id,
                    session_id=session_id,
                )
            )
            if self._throttler.try_acquire():
                events.append(
                    PrefaceCue(
                        text=spoken,
                        elapsed_ms=elapsed_ms,
                        source="tool",
                        run_id=run_id,
                        session_id=session_id,
                    )
                )
            return events

        if ev_type in {"tool.completed", "tool.failed", "tool_completed", "tool_failed"}:
            tool_name = str(payload.get("tool") or payload.get("tool_name") or "tool")
            is_error = bool(payload.get("error") or payload.get("is_error") or ev_type.endswith("failed"))
            phase = "failed" if is_error else "completed"
            events.append(
                ToolStatusEvent(
                    tool_name=tool_name,
                    spoken_status=tool_status_to_spoken(tool_name, phase=phase, is_error=is_error),
                    phase=phase,
                    tool_bed=THINKING_TOOL_BED,
                    triggers_tool_bed=False,
                    preview=str(payload.get("preview") or ""),
                    tool_call_id=payload.get("tool_call_id"),
                    is_error=is_error,
                    elapsed_ms=elapsed_ms,
                    run_id=run_id,
                    session_id=session_id,
                )
            )
            return events

        if ev_type in {"message.delta", "assistant.delta", "message.interim", "assistant.commentary"}:
            delta_text = str(payload.get("delta") or payload.get("text") or "")
            if not delta_text:
                return events
            if state.get("ttft_ms") is None:
                state["ttft_ms"] = elapsed_ms
            state["token_chunks"] = int(state.get("token_chunks", 0)) + 1
            state["raw_text"] = str(state.get("raw_text", "")) + delta_text

            if splitter is not None:
                emitted = splitter.feed(delta_text, elapsed_ms=elapsed_ms)
                for ev in emitted:
                    if isinstance(ev, TextDeltaEvent) and state.get("first_oral_ms") is None:
                        state["first_oral_ms"] = ev.elapsed_ms
                events.extend(emitted)
            else:
                if state.get("first_oral_ms") is None:
                    state["first_oral_ms"] = elapsed_ms
                events.append(
                    TextDeltaEvent(
                        text=delta_text,
                        channel="raw",
                        elapsed_ms=elapsed_ms,
                        run_id=run_id,
                        session_id=session_id,
                    )
                )
            return events

        if ev_type in {"approval.request", "approval_request"}:
            request_id = str(payload.get("request_id") or payload.get("id") or f"apr_{run_id or '0'}")
            command = str(payload.get("command") or "")
            description = str(payload.get("description") or "")
            raw_choices = payload.get("choices")
            choices = (
                tuple(str(c) for c in raw_choices)
                if isinstance(raw_choices, (list, tuple)) and raw_choices
                else ("once", "deny")
            )
            cmd_summary = _normalize_whitespace(command or description)[:80]
            spoken_prompt = (
                f"Approval needed for {cmd_summary}. Say yes to allow once or no to deny."
                if cmd_summary
                else "Approval needed for a sensitive action. Say yes to allow once or no to deny."
            )
            req_ev = ApprovalRequestEvent(
                request_id=request_id,
                run_id=str(run_id or ""),
                command=command,
                description=description,
                spoken_prompt=spoken_prompt,
                choices=choices,
                elapsed_ms=elapsed_ms,
                session_id=session_id,
            )
            self._pending_approval = req_ev
            events.append(req_ev)
            return events

        if ev_type == "approval.responded":
            self._pending_approval = None
            return events

        if ev_type == "assistant.completed":
            content = payload.get("content")
            if isinstance(content, str) and content:
                state["final_text"] = content
            return events

        if ev_type in {"run.completed", "run.cancelled", "run.interrupted", "run.failed"}:
            status = ev_type.split(".", 1)[1]
            if splitter is not None:
                flushed = splitter.finish(elapsed_ms=elapsed_ms)
                for ev in flushed:
                    if isinstance(ev, TextDeltaEvent) and state.get("first_oral_ms") is None:
                        state["first_oral_ms"] = ev.elapsed_ms
                events.extend(flushed)
            if ev_type == "run.failed" and payload.get("error"):
                events.append(
                    TurnErrorEvent(
                        message=str(payload["error"]),
                        code="run_failed",
                        run_id=run_id,
                        session_id=session_id,
                        elapsed_ms=elapsed_ms,
                    )
                )
            usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            completion_tokens = int(
                usage.get("output_tokens")
                or usage.get("completion_tokens")
                or state.get("token_chunks", 0)
            )
            tok_per_s = (completion_tokens / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
            events.append(
                TurnStatsEvent(
                    ttft_ms=float(state["ttft_ms"] if state.get("ttft_ms") is not None else elapsed_ms),
                    first_oral_ms=float(
                        state["first_oral_ms"] if state.get("first_oral_ms") is not None else elapsed_ms
                    ),
                    total_ms=elapsed_ms,
                    completion_tokens=completion_tokens,
                    tok_per_s=tok_per_s,
                    mode="hermes_api",
                    run_id=run_id,
                    session_id=session_id,
                )
            )
            final_text = str(
                payload.get("output")
                or state.get("final_text")
                or state.get("raw_text")
                or ""
            )
            events.append(
                TurnDoneEvent(
                    status=status,
                    final_text=final_text,
                    run_id=run_id,
                    session_id=session_id,
                    elapsed_ms=elapsed_ms,
                )
            )
            state["terminal_emitted"] = True
            return events

        if ev_type == "error":
            events.append(
                TurnErrorEvent(
                    message=str(payload.get("message") or payload.get("error") or "Hermes stream error"),
                    code=str(payload.get("code") or "stream_error"),
                    run_id=run_id,
                    session_id=session_id,
                    elapsed_ms=elapsed_ms,
                )
            )
            return events

        if ev_type == "done" and not state.get("terminal_emitted"):
            if splitter is not None:
                events.extend(splitter.finish(elapsed_ms=elapsed_ms))
            events.append(
                TurnDoneEvent(
                    status="completed",
                    final_text=str(state.get("final_text") or state.get("raw_text") or ""),
                    run_id=run_id,
                    session_id=session_id,
                    elapsed_ms=elapsed_ms,
                )
            )
            state["terminal_emitted"] = True
        return events

    async def _stream_hermes_runs_api(
        self,
        user_text: str,
        *,
        session_id: str | None,
        t0_ns: int,
    ) -> AsyncIterator[BridgeEvent]:
        session = await self._ensure_session()
        prompt_text = (
            f"{user_text}\n{self._ear_affect_hint}" if self._ear_affect_hint else user_text
        )
        body: dict[str, Any] = {"input": prompt_text}
        if session_id:
            body["session_id"] = session_id

        async with session.post(
            f"{self.hermes_url}/v1/runs",
            json=body,
            headers=self._hermes_headers(),
        ) as resp:
            if resp.status >= 400:
                err_txt = (await resp.text())[:300]
                raise aiohttp.ClientResponseError(
                    resp.request_info,
                    resp.history,
                    status=resp.status,
                    message=err_txt,
                )
            admitted = await resp.json()

        run_id = str(admitted.get("run_id") or "")
        if not run_id:
            raise RuntimeError("Hermes /v1/runs response missing run_id")
        self._active_run_id = run_id

        splitter = self._create_splitter(run_id, session_id)
        state: dict[str, Any] = {"run_id": run_id, "session_id": session_id, "terminal_emitted": False}

        async with session.get(
            f"{self.hermes_url}/v1/runs/{run_id}/events",
            headers=self._hermes_headers(accept_sse=True),
        ) as sse_resp:
            if sse_resp.status >= 400:
                err_txt = (await sse_resp.text())[:300]
                raise RuntimeError(f"Hermes run events HTTP {sse_resp.status}: {err_txt}")
            async for ev_name, data_str in _iter_sse_frames(
                sse_resp, abort_event=self._stream_abort_event
            ):
                if self._stop_requested:
                    break
                if data_str == "[DONE]":
                    break
                try:
                    payload = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                for ev in self._translate_hermes_sse_event(
                    ev_name,
                    payload,
                    splitter=splitter,
                    t0_ns=t0_ns,
                    state=state,
                ):
                    yield ev

        if not state.get("terminal_emitted"):
            elapsed_ms = self._elapsed_ms(t0_ns)
            if splitter is not None:
                for ev in splitter.finish(elapsed_ms=elapsed_ms):
                    yield ev
            yield TurnDoneEvent(
                status="cancelled" if self._stop_requested else "completed",
                final_text=str(state.get("final_text") or state.get("raw_text") or ""),
                run_id=run_id,
                session_id=state.get("session_id"),
                elapsed_ms=elapsed_ms,
            )

    async def _stream_hermes_session_chat(
        self,
        user_text: str,
        *,
        session_id: str,
        t0_ns: int,
    ) -> AsyncIterator[BridgeEvent]:
        session = await self._ensure_session()
        prompt_text = (
            f"{user_text}\n{self._ear_affect_hint}" if self._ear_affect_hint else user_text
        )
        splitter = self._create_splitter(None, session_id)
        state: dict[str, Any] = {"run_id": None, "session_id": session_id, "terminal_emitted": False}

        async with session.post(
            f"{self.hermes_url}/api/sessions/{session_id}/chat/stream",
            json={"message": prompt_text},
            headers=self._hermes_headers(accept_sse=True),
        ) as sse_resp:
            if sse_resp.status >= 400:
                err_txt = (await sse_resp.text())[:300]
                raise aiohttp.ClientResponseError(
                    sse_resp.request_info,
                    sse_resp.history,
                    status=sse_resp.status,
                    message=err_txt,
                )
            async for ev_name, data_str in _iter_sse_frames(
                sse_resp, abort_event=self._stream_abort_event
            ):
                if self._stop_requested:
                    break
                if data_str == "[DONE]":
                    break
                try:
                    payload = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, dict):
                    continue
                for ev in self._translate_hermes_sse_event(
                    ev_name,
                    payload,
                    splitter=splitter,
                    t0_ns=t0_ns,
                    state=state,
                ):
                    yield ev

        if not state.get("terminal_emitted"):
            elapsed_ms = self._elapsed_ms(t0_ns)
            if splitter is not None:
                for ev in splitter.finish(elapsed_ms=elapsed_ms):
                    yield ev
            yield TurnDoneEvent(
                status="cancelled" if self._stop_requested else "completed",
                final_text=str(state.get("final_text") or state.get("raw_text") or ""),
                run_id=state.get("run_id"),
                session_id=session_id,
                elapsed_ms=elapsed_ms,
            )

    async def _stream_strata_persona(
        self,
        user_text: str,
        *,
        thinking: bool,
        max_tokens: int,
        session_id: str | None,
        t0_ns: int,
    ) -> AsyncIterator[BridgeEvent]:
        """Direct Strata fallback using non-secret SOUL.md persona + ear affect hint."""
        session = await self._ensure_session()
        soul_text = load_hermes_soul_persona(self.soul_path, max_chars=self.soul_max_chars)
        parsed = urlparse(self.strata_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid Strata URL: {self.strata_url!r}")

        steer_correction: str | None = None
        while not self._stop_requested:
            self._pending_steer_text = None
            if self._stream_abort_event is not None:
                self._stream_abort_event.clear()
            system_prompt = build_strata_persona_prompt(
                soul_text,
                affect_hint=self._ear_affect_hint,
                thinking=thinking,
                steer_correction=steer_correction,
            )
            sampling = (
                {
                    "reasoning_effort": "low",
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "presence_penalty": 0.0,
                }
                if thinking
                else {
                    "reasoning_effort": "none",
                    "temperature": 0.7,
                    "top_p": 0.80,
                    "presence_penalty": 1.5,
                }
            )
            user_content = (
                f"{user_text}\n{self._ear_affect_hint}" if self._ear_affect_hint else user_text
            )
            payload = {
                "model": self.strata_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": max_tokens,
                **sampling,
            }

            run_id = f"strata_{int(time.time() * 1000)}"
            self._active_run_id = run_id
            splitter = self._create_splitter(run_id, session_id)
            tag_extractor = _TagStreamExtractor()

            ttft_ms: float | None = None
            first_oral_ms: float | None = None
            chunk_tokens = 0
            usage_tokens: int | None = None
            raw_oral_accum: list[str] = []
            steered = False

            try:
                async with session.post(
                    f"{self.strata_url}/v1/chat/completions",
                    json=payload,
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                ) as resp:
                    if resp.status != 200:
                        err_body = (await resp.text())[:300]
                        raise RuntimeError(f"Strata HTTP {resp.status}: {err_body}")

                    async for _, data_str in _iter_sse_frames(
                        resp, abort_event=self._stream_abort_event
                    ):
                        if self._stop_requested:
                            break
                        if self._pending_steer_text is not None:
                            steer_correction = self._pending_steer_text
                            steered = True
                            break
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        usage = chunk.get("usage")
                        if isinstance(usage, dict) and "completion_tokens" in usage:
                            usage_tokens = int(usage["completion_tokens"])
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content_piece = str(delta.get("content") or "")
                        reasoning_piece = str(delta.get("reasoning_content") or "")
                        elapsed_ms = self._elapsed_ms(t0_ns)

                        if content_piece or reasoning_piece:
                            chunk_tokens += 1
                            if ttft_ms is None:
                                ttft_ms = elapsed_ms

                        if reasoning_piece:
                            think_out: list[BridgeEvent] = []
                            self._maybe_emit_reasoning(
                                reasoning_piece,
                                elapsed_ms=elapsed_ms,
                                run_id=run_id,
                                session_id=session_id,
                                out=think_out,
                            )
                            for ev in think_out:
                                yield ev

                        for kind, seg_text, tone, rate in tag_extractor.feed(content_piece):
                            if kind == "preface":
                                self._throttler.note_emitted()
                                yield PrefaceCue(
                                    text=seg_text,
                                    elapsed_ms=elapsed_ms,
                                    source="preface",
                                    run_id=run_id,
                                    session_id=session_id,
                                )
                            elif kind == "think":
                                think_out = []
                                self._maybe_emit_reasoning(
                                    seg_text,
                                    elapsed_ms=elapsed_ms,
                                    run_id=run_id,
                                    session_id=session_id,
                                    out=think_out,
                                )
                                for ev in think_out:
                                    yield ev
                            elif kind == "oral":
                                raw_oral_accum.append(seg_text)
                                if splitter is not None:
                                    splitter.set_prosody(tone, rate)
                                    for ev in splitter.feed(seg_text, elapsed_ms=elapsed_ms):
                                        if isinstance(ev, TextDeltaEvent) and first_oral_ms is None:
                                            first_oral_ms = ev.elapsed_ms
                                        yield ev
                                else:
                                    if first_oral_ms is None:
                                        first_oral_ms = elapsed_ms
                                    yield TextDeltaEvent(
                                        text=seg_text,
                                        channel="raw",
                                        tone=tone,
                                        rate=rate,
                                        elapsed_ms=elapsed_ms,
                                        run_id=run_id,
                                        session_id=session_id,
                                    )
                    if self._pending_steer_text is not None and not self._stop_requested:
                        steer_correction = self._pending_steer_text
                        steered = True
            except asyncio.CancelledError:
                if self._pending_steer_text is not None and not self._stop_requested:
                    steer_correction = self._pending_steer_text
                    steered = True
                else:
                    raise

            if steered and not self._stop_requested:
                continue

            end_ms = self._elapsed_ms(t0_ns)
            if not self._stop_requested:
                for kind, seg_text, tone, rate in tag_extractor.finish():
                    if kind == "preface":
                        yield PrefaceCue(
                            text=seg_text,
                            elapsed_ms=end_ms,
                            source="preface",
                            run_id=run_id,
                            session_id=session_id,
                        )
                    elif kind == "think":
                        think_out = []
                        self._maybe_emit_reasoning(
                            seg_text,
                            elapsed_ms=end_ms,
                            run_id=run_id,
                            session_id=session_id,
                            out=think_out,
                        )
                        for ev in think_out:
                            yield ev
                    elif kind == "oral":
                        raw_oral_accum.append(seg_text)
                        if splitter is not None:
                            splitter.set_prosody(tone, rate)
                            for ev in splitter.feed(seg_text, elapsed_ms=end_ms):
                                if isinstance(ev, TextDeltaEvent) and first_oral_ms is None:
                                    first_oral_ms = ev.elapsed_ms
                                yield ev
                if splitter is not None:
                    for ev in splitter.finish(elapsed_ms=end_ms):
                        if isinstance(ev, TextDeltaEvent) and first_oral_ms is None:
                            first_oral_ms = ev.elapsed_ms
                        yield ev

                total_tokens = usage_tokens if usage_tokens is not None else chunk_tokens
                tok_per_s = (total_tokens / (end_ms / 1000.0)) if end_ms > 0 else 0.0
                yield TurnStatsEvent(
                    ttft_ms=ttft_ms if ttft_ms is not None else end_ms,
                    first_oral_ms=first_oral_ms if first_oral_ms is not None else end_ms,
                    total_ms=end_ms,
                    completion_tokens=total_tokens,
                    tok_per_s=tok_per_s,
                    mode="strata_persona",
                    run_id=run_id,
                    session_id=session_id,
                )
            yield TurnDoneEvent(
                status="cancelled" if self._stop_requested else "completed",
                final_text="".join(raw_oral_accum).strip(),
                run_id=run_id,
                session_id=session_id,
                elapsed_ms=end_ms,
            )
            return

        end_ms = self._elapsed_ms(t0_ns)
        yield TurnDoneEvent(
            status="cancelled",
            final_text="",
            run_id=self._active_run_id,
            session_id=session_id,
            elapsed_ms=end_ms,
        )

    async def stream_turn(
        self,
        user_text: str,
        *,
        thinking: bool = True,
        max_tokens: int = 512,
        session_id: str | None = None,
    ) -> AsyncIterator[BridgeEvent]:
        """Stream normalized ``BridgeEvent`` items for one user turn."""
        self._stop_requested = False
        self._pending_steer_text = None
        self._pending_approval = None
        self._active_run_id = None
        self._stream_abort_event = asyncio.Event()
        self._throttler.reset()

        eff_session_id = session_id if session_id is not None else self.session_id
        self._active_session_id = eff_session_id
        t0_ns = time.perf_counter_ns()
        self._active_stream_task = asyncio.current_task()

        try:
            if not self.use_strata_persona:
                try:
                    self._active_mode = "hermes_api"
                    if self.api_mode == "session_stream" and eff_session_id:
                        async for ev in self._stream_hermes_session_chat(
                            user_text,
                            session_id=eff_session_id,
                            t0_ns=t0_ns,
                        ):
                            yield ev
                    else:
                        async for ev in self._stream_hermes_runs_api(
                            user_text,
                            session_id=eff_session_id,
                            t0_ns=t0_ns,
                        ):
                            yield ev
                    return
                except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                    if not self.allow_strata_fallback or self._stop_requested:
                        yield TurnErrorEvent(
                            message=f"Hermes API unavailable: {exc}",
                            code="hermes_unavailable",
                            run_id=self._active_run_id,
                            session_id=eff_session_id,
                            elapsed_ms=self._elapsed_ms(t0_ns),
                        )
                        yield TurnDoneEvent(
                            status="failed",
                            run_id=self._active_run_id,
                            session_id=eff_session_id,
                            elapsed_ms=self._elapsed_ms(t0_ns),
                        )
                        return
                    logger.info("Hermes API unreachable; falling back to Strata persona mode")

            self._active_mode = "strata_persona"
            async for ev in self._stream_strata_persona(
                user_text,
                thinking=thinking,
                max_tokens=max_tokens,
                session_id=eff_session_id,
                t0_ns=t0_ns,
            ):
                yield ev
        except asyncio.CancelledError:
            yield TurnDoneEvent(
                status="cancelled",
                run_id=self._active_run_id,
                session_id=eff_session_id,
                elapsed_ms=self._elapsed_ms(t0_ns),
            )
            return
        finally:
            self._active_stream_task = None
            self._stream_abort_event = None
            self._active_run_id = None
            self._pending_approval = None
            self._active_mode = None

    async def stop_active_run(self) -> bool:
        """Stop the active Hermes run (via ``/v1/runs/{id}/stop``) or Strata stream."""
        self._stop_requested = True
        if self._stream_abort_event is not None:
            self._stream_abort_event.set()
        run_id = self._active_run_id
        stopped = False

        if self._active_mode == "hermes_api" and run_id:
            try:
                session = await self._ensure_session()
                async with session.post(
                    f"{self.hermes_url}/v1/runs/{run_id}/stop",
                    json={},
                    headers=self._hermes_headers(),
                ) as resp:
                    stopped = resp.status < 400
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                stopped = False

        return stopped or run_id is not None

    async def steer_active_run(self, steer_text: str) -> bool:
        """Inject mid-turn steering text into the active Hermes run or Strata stream."""
        cleaned = steer_text.strip()
        if not cleaned:
            raise ValueError("steer_text must be non-empty")

        run_id = self._active_run_id
        if self._active_mode == "hermes_api" and run_id:
            session = await self._ensure_session()
            async with session.post(
                f"{self.hermes_url}/v1/runs/{run_id}/steer",
                json={"input": cleaned},
                headers=self._hermes_headers(),
            ) as resp:
                if resp.status >= 400:
                    return False
                data = await resp.json()
                return bool(data.get("accepted", True))

        if self._active_mode == "strata_persona":
            self._pending_steer_text = cleaned
            if self._stream_abort_event is not None:
                self._stream_abort_event.set()
            return True
        return False

    async def resolve_approval(
        self,
        decision: str = "once",
        *,
        request_id: str | None = None,
        run_id: str | None = None,
    ) -> bool:
        """Resolve a pending approval via spoken yes/no or canonical choice."""
        choice = normalize_approval_decision(decision)
        pending = self._pending_approval
        eff_run_id = run_id or (pending.run_id if pending is not None else None) or self._active_run_id
        eff_req_id = request_id or (pending.request_id if pending is not None else None)
        if not eff_run_id:
            return False

        payload: dict[str, Any] = {"choice": choice}
        if eff_req_id:
            payload["request_id"] = eff_req_id

        session = await self._ensure_session()
        async with session.post(
            f"{self.hermes_url}/v1/runs/{eff_run_id}/approval",
            json=payload,
            headers=self._hermes_headers(),
        ) as resp:
            if resp.status >= 400:
                return False
            self._pending_approval = None
            return True


class MockHermesSessionBridge(HermesSessionBridge):
    """Deterministic async mock bridge emitting preface, thinking, tools, code+text, and approval."""

    def __init__(
        self,
        *,
        step_delay_s: float = 0.0,
        emit_approval: bool = True,
        bimodal: bool = True,
        floor_holder_interval_s: float = DEFAULT_FLOOR_HOLDER_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            use_strata_persona=False,
            allow_strata_fallback=False,
            bimodal=bimodal,
            floor_holder_interval_s=floor_holder_interval_s,
            clock=clock,
        )
        self.step_delay_s = max(0.0, float(step_delay_s))
        self.emit_approval = bool(emit_approval)
        self.approval_decisions: list[tuple[str, str]] = []
        self.steer_history: list[str] = []
        self.stop_calls: int = 0
        self._approval_gate: asyncio.Event | None = None
        self._last_approval_choice: str | None = None

    async def stop_active_run(self) -> bool:
        self._stop_requested = True
        self.stop_calls += 1
        if self._approval_gate is not None:
            self._approval_gate.set()
        return True

    async def steer_active_run(self, steer_text: str) -> bool:
        cleaned = steer_text.strip()
        if not cleaned:
            raise ValueError("steer_text must be non-empty")
        self._pending_steer_text = cleaned
        self.steer_history.append(cleaned)
        return True

    async def resolve_approval(
        self,
        decision: str = "once",
        *,
        request_id: str | None = None,
        run_id: str | None = None,
    ) -> bool:
        del run_id
        choice = normalize_approval_decision(decision)
        eff_req_id = request_id or (self._pending_approval.request_id if self._pending_approval else "apr_mock_1")
        self.approval_decisions.append((eff_req_id, choice))
        self._last_approval_choice = choice
        self._pending_approval = None
        if self._approval_gate is not None:
            self._approval_gate.set()
        return True

    async def stream_turn(
        self,
        user_text: str,
        *,
        thinking: bool = True,
        max_tokens: int = 512,
        session_id: str | None = None,
    ) -> AsyncIterator[BridgeEvent]:
        """Emit a deterministic sequence of BridgeEvents with optional stop/steer/approval."""
        del max_tokens
        self._stop_requested = False
        self._pending_steer_text = None
        self._pending_approval = None
        self._last_approval_choice = None
        self._throttler.reset()

        eff_session_id = session_id or self.session_id or "sess_mock_1"
        run_id = "run_mock_1"
        self._active_run_id = run_id
        self._active_session_id = eff_session_id
        self._active_mode = "mock"
        splitter = self._create_splitter(run_id, eff_session_id)
        t0_ns = time.perf_counter_ns()

        async def _pause() -> None:
            if self.step_delay_s > 0:
                await asyncio.sleep(self.step_delay_s)

        try:
            self._throttler.note_emitted()
            yield PrefaceCue(
                text="Checking your workspace status now.",
                elapsed_ms=self._elapsed_ms(t0_ns),
                source="preface",
                run_id=run_id,
                session_id=eff_session_id,
            )
            await _pause()
            if self._stop_requested:
                yield TurnDoneEvent(status="cancelled", run_id=run_id, session_id=eff_session_id)
                return

            if thinking:
                yield ThinkTraceEvent(
                    text=f"Inspecting request context for: {user_text}",
                    elapsed_ms=self._elapsed_ms(t0_ns),
                    run_id=run_id,
                    session_id=eff_session_id,
                )
                await _pause()

            yield ToolStatusEvent(
                tool_name="read_file",
                spoken_status=tool_status_to_spoken("read_file", phase="started"),
                phase="started",
                tool_bed=THINKING_TOOL_BED,
                triggers_tool_bed=True,
                preview="arcuate/live_server.py",
                tool_call_id="call_mock_1",
                elapsed_ms=self._elapsed_ms(t0_ns),
                run_id=run_id,
                session_id=eff_session_id,
            )
            await _pause()
            if self._stop_requested:
                yield TurnDoneEvent(status="cancelled", run_id=run_id, session_id=eff_session_id)
                return

            if self.emit_approval:
                req = ApprovalRequestEvent(
                    request_id="apr_mock_1",
                    run_id=run_id,
                    command="pytest tests/test_hermes_session_bridge.py",
                    description="Run unit test suite",
                    spoken_prompt="Approval needed to run pytest. Say yes to allow once or no to deny.",
                    choices=("once", "deny"),
                    elapsed_ms=self._elapsed_ms(t0_ns),
                    session_id=eff_session_id,
                )
                self._pending_approval = req
                self._approval_gate = asyncio.Event()
                yield req
                await self._approval_gate.wait()
                self._approval_gate = None
                if self._stop_requested:
                    yield TurnDoneEvent(status="cancelled", run_id=run_id, session_id=eff_session_id)
                    return

            yield ToolStatusEvent(
                tool_name="read_file",
                spoken_status="",
                phase="completed",
                tool_bed=THINKING_TOOL_BED,
                triggers_tool_bed=False,
                tool_call_id="call_mock_1",
                elapsed_ms=self._elapsed_ms(t0_ns),
                run_id=run_id,
                session_id=eff_session_id,
            )

            if self._pending_steer_text:
                steer = self._pending_steer_text
                self._pending_steer_text = None
                bimodal_text = (
                    f"Got your update, focusing on {steer}. "
                    "Here is the adjusted helper:\n"
                    "```python\ndef steered() -> str:\n    return 'ok'\n```\n"
                    "That keeps everything concise."
                )
            elif self._last_approval_choice == "deny":
                bimodal_text = "Understood, I skipped running that command."
            else:
                bimodal_text = (
                    "Everything is healthy on GPU one. "
                    "Here is the minimal check:\n"
                    "```python\ndef check_health() -> bool:\n    return True\n```\n"
                    "Let me know if you want to deploy."
                )

            if splitter is not None:
                for ev in splitter.feed(bimodal_text, elapsed_ms=self._elapsed_ms(t0_ns)):
                    yield ev
                for ev in splitter.finish(elapsed_ms=self._elapsed_ms(t0_ns)):
                    yield ev
            else:
                yield TextDeltaEvent(
                    text=bimodal_text,
                    channel="raw",
                    elapsed_ms=self._elapsed_ms(t0_ns),
                    run_id=run_id,
                    session_id=eff_session_id,
                )

            end_ms = self._elapsed_ms(t0_ns)
            yield TurnStatsEvent(
                ttft_ms=12.0,
                first_oral_ms=25.0,
                total_ms=end_ms,
                completion_tokens=42,
                tok_per_s=120.0,
                mode="mock",
                run_id=run_id,
                session_id=eff_session_id,
            )
            yield TurnDoneEvent(
                status="completed",
                final_text=bimodal_text,
                run_id=run_id,
                session_id=eff_session_id,
                elapsed_ms=end_ms,
            )
        finally:
            self._active_run_id = None
            self._active_mode = None
            self._pending_approval = None
            self._approval_gate = None
