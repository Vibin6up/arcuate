"""Streaming SSE client and <preface><think><oral> parser for live Strata :8010."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Iterator
from urllib.parse import urlparse

DEFAULT_STRATA_URL = "http://127.0.0.1:8010"
DEFAULT_STRATA_MODEL = "qwen4-35b-a3b"

FAST_SYSTEM_PROMPT = (
    "You are Hermes, a calm, intelligent real-time spoken voice collaborator. "
    "Respond concisely and naturally inside a single <oral tone=\"warm\" rate=\"normal\">...</oral> "
    "tag with zero text outside the tag. Speak directly to the user like a thoughtful human on a "
    "phone call: never narrate your thinking, internal cues, tone or emotion settings, stage directions, "
    "or XML tags, and never say parenthetical directions like '(speaking warmly)'. Keep one steady tone "
    "unless something genuinely surprises you. Never read code syntax, shell flags, URLs, file paths, "
    "or tables out loud; whenever you provide code, scripts, commands, URLs, or tables, put them in "
    "standard Markdown fenced blocks (e.g. ```bash\\n...\\n```) or Markdown tables on their own lines "
    "inside <oral> so the UI routes them silently to the artifact tray."
)

THINKING_SYSTEM_PROMPT = (
    "You are Hermes, a calm, intelligent real-time spoken voice collaborator using the exact "
    "Single-Stream protocol: first emit <preface>4-6 word spoken transition</preface>, "
    "then keep all internal reasoning strictly inside <think>concise reasoning</think>, then speak your "
    "answer inside <oral tone=\"warm\" rate=\"normal\">colloquial spoken answer</oral>. "
    "Valid tones: warm, empathetic, curious, surprised, serious, neutral. "
    "Valid rates: slow, normal, fast. Output zero text outside these tags. "
    "Never narrate or mention your thinking, emotion instructions, internal notes, or XML tags inside "
    "<oral>. Put any code, scripts, commands, URLs, or tables inside standard Markdown fenced blocks "
    "on their own lines within <oral>."
)

_ATTR_RE = re.compile(r'(\w+)\s*=\s*["\']([^"\']*)["\']')
_OPEN_TAG_RE = re.compile(r"<(preface|think|oral)(?:\s+([^>]*))?>", re.IGNORECASE)
_CLAUSE1_MAX_WORDS = 16
_BODY_MAX_WORDS = 48
_FIRST_CLAUSE_MIN_COMMA_WORDS = 8

_META_VOCAL_CUE_RE = re.compile(r"\[\s*(?:Vocal affect clue|Internal acoustic[^:\]]*)\s*:[^\]]*\]", re.IGNORECASE)
_META_STRAY_TAG_RE = re.compile(r"</?(?:oral|preface|think)\b[^>]*>", re.IGNORECASE)
_META_STAGE_PAREN_RE = re.compile(
    r"\(\s*(?:(?:speaking|said|tone|voice|whispering|quietly|softly|warmly|calmly)\b[^)]*|"
    r"(?:in\s+a\s+)?(?:warm|calm|soft|gentle|curious|serious|empathetic|sad|happy|upbeat|excited|neutral)\s+(?:tone|voice))\s*\)",
    re.IGNORECASE,
)
_META_STAGE_STAR_RE = re.compile(
    r"\*(?:warmly|calmly|softly|gently|quietly|sighs?|smiles?|pauses?|nods?|chuckles?|thinks?|thinking)\*",
    re.IGNORECASE,
)
_META_LINE_PREFIX_RE = re.compile(
    r"^\s*(?:Internal\s+Thinking|Thinking\s+Process|Emotion\s+Note|Tone\s+Note|Stage\s+Direction)\s*:\s*[^\n]*",
    re.IGNORECASE,
)


def sanitize_spoken_meta(text: str) -> str:
    """Strip accidental LLM meta-narration, stage directions, affect cues, or stray tags."""
    if not text:
        return ""
    cleaned = _META_VOCAL_CUE_RE.sub(" ", text)
    cleaned = _META_STRAY_TAG_RE.sub(" ", cleaned)
    cleaned = _META_STAGE_PAREN_RE.sub(" ", cleaned)
    cleaned = _META_STAGE_STAR_RE.sub(" ", cleaned)
    cleaned = _META_LINE_PREFIX_RE.sub(" ", cleaned)
    return _normalize_whitespace(cleaned)


def build_hermes_voice_system_prompt(
    base_prompt: str,
    hermes_home: Path | None = None,
    affect_note: str | None = None,
) -> str:
    """Build live Hermes voice prompt with SOUL.md + non-secret memory excerpts."""
    home = hermes_home or (Path.home() / ".hermes")
    sections: list[str] = [base_prompt]

    soul_path = home / "SOUL.md"
    if soul_path.is_file():
        try:
            soul_txt = soul_path.read_text(encoding="utf-8", errors="ignore").strip()
            if soul_txt:
                sections.append(f"Persona guidance:\n{soul_txt[:700]}")
        except OSError:
            pass

    for label, rel_path, max_chars in (
        ("User context", Path("memories") / "USER.md", 400),
        ("Long-term memory", Path("memories") / "MEMORY.md", 500),
    ):
        mem_path = home / rel_path
        if mem_path.is_file():
            try:
                raw = mem_path.read_text(encoding="utf-8", errors="ignore").strip()
                if raw:
                    sections.append(f"{label} (silent context):\n{raw[:max_chars]}")
            except OSError:
                pass

    if affect_note and affect_note.strip():
        sections.append(
            f"Silent acoustic context (use subtly to match empathy, NEVER mention or quote it): {affect_note.strip()}"
        )
    return "\n\n".join(sections)


@dataclass(frozen=True)
class PrefaceEvent:
    """Short spoken topic cue emitted when ``</preface>`` closes."""

    text: str
    elapsed_ms: float


@dataclass(frozen=True)
class OralClauseEvent:
    """Incrementally flushed spoken clause from inside ``<oral>...</oral>``."""

    text: str
    tone: str
    rate: str
    clause_idx: int
    elapsed_ms: float


@dataclass(frozen=True)
class StatsEvent:
    """End-of-turn latency and throughput statistics."""

    ttft_ms: float
    first_oral_clause_ms: float
    total_ms: float
    completion_tokens: int
    tok_per_s: float


def _clean_oral_segment(text: str) -> str:
    stripped = text.lstrip()
    if "```" in text or "\n|" in text or "\n$ " in text or stripped.startswith(("|", "$ ")):
        lines = [line.rstrip() for line in text.strip().splitlines()]
        return "\n".join(lines).strip()
    return sanitize_spoken_meta(text)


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


def _trailing_tag_prefix_len(text: str, closing_tag: str) -> int:
    """Return length of trailing suffix of ``text`` that is a prefix of ``closing_tag``."""
    lower_text = text.lower()
    max_check = min(len(lower_text), len(closing_tag) - 1)
    for k in range(max_check, 0, -1):
        if lower_text.endswith(closing_tag[:k]):
            return k
    return 0


def _find_word_split_pos(text: str, max_words: int) -> int | None:
    """Return split index after ``max_words`` complete words if >= max_words exist."""
    word_matches = list(re.finditer(r"\S+", text))
    if len(word_matches) < max_words:
        return None
    # Require either trailing whitespace after max_words-th word or a following word
    # so we never split mid-word across streaming token chunks.
    nth_end = word_matches[max_words - 1].end()
    if nth_end < len(text) and text[nth_end].isspace():
        return nth_end
    if len(word_matches) > max_words:
        return nth_end
    return None


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _find_clause_boundary(text: str, is_first_clause: bool, final: bool) -> int | None:
    """Locate the split index for the next oral clause, preserving fenced code blocks."""
    if not text or not text.strip():
        return None

    fence_idx = text.find("```")
    if fence_idx != -1 and not text[:fence_idx].strip():
        # Hold the entire fenced code block until its closing triple-backtick or EOF.
        close_idx = text.find("```", fence_idx + 3)
        if close_idx == -1:
            return len(text) if final else None
        end = close_idx + 3
        while end < len(text) and text[end] in ("\r", "\n"):
            end += 1
        return end

    prose_head = text[:fence_idx] if fence_idx != -1 else text

    # 1. Sentence-level punctuation: . ! ? ; : —
    for match in re.finditer(r"[.!?;:\u2014]", prose_head):
        idx = match.start()
        ch = match.group(0)
        # Avoid splitting decimals, extensions (.sh, .py), versions, or URLs.
        if ch == "." and idx > 0 and prose_head[idx - 1].isalnum():
            if not final and fence_idx == -1 and idx + 1 == len(prose_head):
                continue
            if idx + 1 < len(prose_head) and (
                prose_head[idx + 1].isalnum() or prose_head[idx + 1] in ("_", "-", "/")
            ):
                continue
        if ch == ":" and idx + 1 < len(prose_head) and not prose_head[idx + 1].isspace():
            continue
        end = match.end()
        while end < len(prose_head) and prose_head[end] in ('"', "'", ")", "]"):
            end += 1
        # Avoid flushing choppy 1-3 word exclamations like "Sure!" when more prose follows.
        frag = prose_head[:end].strip()
        if fence_idx == -1 and len(frag) < 20 and len(frag.split()) < 4 and (end < len(prose_head) or not final):
            continue
        if end < len(text) or final or ch in ("!", "?", ";", ":", "\u2014", "."):
            return end

    # 2. For Clause #1, flush on comma once enough words are present.
    if is_first_clause:
        for match in re.finditer(r",", prose_head):
            prefix_words = len(prose_head[: match.start()].split())
            if prefix_words >= _FIRST_CLAUSE_MIN_COMMA_WORDS:
                return match.end()
        split_pos = _find_word_split_pos(prose_head, _CLAUSE1_MAX_WORDS)
        if split_pos is not None:
            return split_pos
    else:
        # 3. For body clauses, cap around ~40 words (preferring a comma split).
        split_pos = _find_word_split_pos(prose_head, _BODY_MAX_WORDS)
        if split_pos is not None:
            comma_idx = prose_head.rfind(",", 0, split_pos)
            if comma_idx != -1 and len(prose_head[:comma_idx].split()) >= 8:
                return comma_idx + 1
            return split_pos

    if fence_idx != -1:
        # Flush remaining leading prose right before the fenced block begins.
        return fence_idx

    if final:
        return len(text)
    return None


class ProtocolStreamParser:
    """Incremental parser for the ``<preface><think><oral>`` single-stream protocol."""

    def __init__(self) -> None:
        self._state: str = "OUTSIDE"
        self._buf: str = ""
        self._oral_text: str = ""
        self._tone: str = "warm"
        self._rate: str = "normal"
        self._clause_idx: int = 0
        self._saw_any_tag: bool = False

    def _drain_oral(self, elapsed_ms: float, final: bool) -> list[OralClauseEvent]:
        events: list[OralClauseEvent] = []
        while True:
            split_idx = _find_clause_boundary(
                self._oral_text,
                is_first_clause=(self._clause_idx == 0),
                final=final,
            )
            if split_idx is None:
                break
            raw_clause = self._oral_text[:split_idx]
            self._oral_text = self._oral_text[split_idx:].lstrip()
            cleaned = _clean_oral_segment(raw_clause)
            if cleaned:
                events.append(
                    OralClauseEvent(
                        text=cleaned,
                        tone=self._tone,
                        rate=self._rate,
                        clause_idx=self._clause_idx,
                        elapsed_ms=elapsed_ms,
                    )
                )
                self._clause_idx += 1
            if not self._oral_text:
                break
        return events

    def feed(
        self,
        content_chunk: str = "",
        reasoning_chunk: str = "",
        elapsed_ms: float = 0.0,
    ) -> list[PrefaceEvent | OralClauseEvent]:
        """Feed one streamed delta chunk and return any newly closed events."""
        del reasoning_chunk  # Thinking tokens are silently absorbed without leaking.
        events: list[PrefaceEvent | OralClauseEvent] = []
        if not content_chunk:
            return events

        self._buf += content_chunk

        while self._buf:
            if self._state == "OUTSIDE":
                lt_idx = self._buf.find("<")
                if lt_idx == -1:
                    stripped = self._buf.lstrip()
                    if not stripped:
                        self._buf = ""
                        break
                    # Wait briefly for a potential opening tag unless untagged text is clear.
                    if not self._saw_any_tag and len(stripped) < 24:
                        break
                    self._state = "ORAL"
                    self._tone = "warm"
                    self._rate = "normal"
                    continue

                if lt_idx > 0:
                    leading = self._buf[:lt_idx]
                    self._buf = self._buf[lt_idx:]
                    if leading.strip():
                        self._oral_text += leading
                        events.extend(self._drain_oral(elapsed_ms, final=False))
                    continue

                gt_idx = self._buf.find(">")
                if gt_idx == -1:
                    # Wait for the rest of the opening tag.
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

                # Unrecognized tag-like token; discard the '<' and advance.
                self._buf = self._buf[1:]
                continue

            if self._state == "PREFACE":
                close_match = re.search(r"</preface>", self._buf, re.IGNORECASE)
                if close_match is None:
                    break
                preface_text = _normalize_whitespace(self._buf[: close_match.start()])
                self._buf = self._buf[close_match.end() :]
                self._state = "OUTSIDE"
                if preface_text:
                    events.append(PrefaceEvent(text=preface_text, elapsed_ms=elapsed_ms))
                continue

            if self._state == "THINK":
                close_match = re.search(r"</think>", self._buf, re.IGNORECASE)
                if close_match is None:
                    keep = _trailing_tag_prefix_len(self._buf, "</think>")
                    self._buf = self._buf[-keep:] if keep else ""
                    break
                self._buf = self._buf[close_match.end() :]
                self._state = "OUTSIDE"
                continue

            if self._state == "ORAL":
                close_match = re.search(r"</oral>", self._buf, re.IGNORECASE)
                if close_match is not None:
                    self._oral_text += self._buf[: close_match.start()]
                    self._buf = self._buf[close_match.end() :]
                    events.extend(self._drain_oral(elapsed_ms, final=True))
                    self._state = "OUTSIDE"
                    continue

                keep = _trailing_tag_prefix_len(self._buf, "</oral>")
                ready_len = len(self._buf) - keep
                if ready_len > 0:
                    self._oral_text += self._buf[:ready_len]
                    self._buf = self._buf[ready_len:]
                    events.extend(self._drain_oral(elapsed_ms, final=False))
                break

        return events

    def finish(self, elapsed_ms: float = 0.0) -> list[PrefaceEvent | OralClauseEvent]:
        """Flush any remaining buffered text when the stream reaches EOF."""
        events: list[PrefaceEvent | OralClauseEvent] = []
        if self._state == "PREFACE" and self._buf.strip():
            events.append(
                PrefaceEvent(text=_normalize_whitespace(self._buf), elapsed_ms=elapsed_ms)
            )
            self._buf = ""
        elif self._state in ("ORAL", "OUTSIDE"):
            if self._buf:
                self._oral_text += self._buf
                self._buf = ""
            events.extend(self._drain_oral(elapsed_ms, final=True))
        else:
            self._buf = ""
        self._state = "OUTSIDE"
        return events


class StrataClient:
    """Streaming SSE HTTP client targeting the live Strata server on ``:8010``."""

    def __init__(
        self,
        base_url: str = DEFAULT_STRATA_URL,
        model: str = DEFAULT_STRATA_MODEL,
        timeout_s: float = 30.0,
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or not parsed.hostname:
            raise ValueError(f"Expected http://host:port URL, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.base_path = parsed.path.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def _build_payload(
        self,
        user_text: str,
        thinking: bool,
        max_tokens: int,
        system_prompt: str | None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        if thinking:
            sys_msg = system_prompt or THINKING_SYSTEM_PROMPT
            sampling: dict[str, Any] = {
                "reasoning_effort": "low",
                "temperature": 1.0,
                "top_p": 0.95,
                "presence_penalty": 0.0,
            }
        else:
            sys_msg = system_prompt or FAST_SYSTEM_PROMPT
            sampling = {
                "reasoning_effort": "none",
                "temperature": 0.7,
                "top_p": 0.80,
                "presence_penalty": 1.5,
                "chat_template_kwargs": {"enable_thinking": False},
            }

        messages: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
        if history:
            for item in history:
                role = str(item.get("role", "")).strip()
                content = str(item.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": user_text})

        return {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": max_tokens,
            **sampling,
        }

    def stream_turn(
        self,
        user_text: str,
        thinking: bool = False,
        max_tokens: int = 256,
        cancel_event: threading.Event | None = None,
        system_prompt: str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> Iterator[PrefaceEvent | OralClauseEvent | StatsEvent]:
        """Stream SSE tokens from Strata and yield protocol events incrementally."""
        payload = self._build_payload(
            user_text,
            thinking,
            max_tokens,
            system_prompt,
            history=history,
        )
        body = json.dumps(payload).encode("utf-8")
        path = f"{self.base_path}/v1/chat/completions"

        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_s)
        conn_lock = threading.Lock()
        done_event = threading.Event()
        watcher: threading.Thread | None = None

        def _force_abort() -> None:
            with conn_lock:
                sock = conn.sock
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                try:
                    conn.close()
                except OSError:
                    pass

        if cancel_event is not None:
            if cancel_event.is_set():
                conn.close()
                return

            def _watch_cancel() -> None:
                while not done_event.is_set():
                    if cancel_event.wait(timeout=0.01):
                        _force_abort()
                        return

            watcher = threading.Thread(target=_watch_cancel, daemon=True)
            watcher.start()

        t0_ns = time.perf_counter_ns()
        ttft_ms: float | None = None
        first_oral_ms: float | None = None
        chunk_tokens = 0
        usage_completion_tokens: int | None = None
        parser = ProtocolStreamParser()

        try:
            conn.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "text/event-stream",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Strata HTTP {resp.status}: {err_body[:300]}")

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    _force_abort()
                    return

                raw_line = resp.readline()
                if not raw_line:
                    break

                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                chunk = json.loads(data_str)
                usage = chunk.get("usage")
                if isinstance(usage, dict) and "completion_tokens" in usage:
                    usage_completion_tokens = int(usage["completion_tokens"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content_piece = delta.get("content") or ""
                reasoning_piece = delta.get("reasoning_content") or ""

                elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                if content_piece or reasoning_piece:
                    chunk_tokens += 1
                    if ttft_ms is None:
                        ttft_ms = elapsed_ms

                for event in parser.feed(
                    content_chunk=content_piece,
                    reasoning_chunk=reasoning_piece,
                    elapsed_ms=elapsed_ms,
                ):
                    if isinstance(event, OralClauseEvent) and first_oral_ms is None:
                        first_oral_ms = event.elapsed_ms
                    yield event

            end_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            for event in parser.finish(elapsed_ms=end_ms):
                if isinstance(event, OralClauseEvent) and first_oral_ms is None:
                    first_oral_ms = event.elapsed_ms
                yield event

            total_tokens = (
                usage_completion_tokens
                if usage_completion_tokens is not None
                else chunk_tokens
            )
            tok_per_s = (total_tokens / (end_ms / 1000.0)) if end_ms > 0 else 0.0
            yield StatsEvent(
                ttft_ms=ttft_ms if ttft_ms is not None else end_ms,
                first_oral_clause_ms=(
                    first_oral_ms if first_oral_ms is not None else end_ms
                ),
                total_ms=end_ms,
                completion_tokens=total_tokens,
                tok_per_s=tok_per_s,
            )
        except (OSError, http.client.HTTPException) as exc:
            if cancel_event is not None and cancel_event.is_set():
                return
            raise RuntimeError(f"Strata SSE stream failed: {exc}") from exc
        finally:
            done_event.set()
            _force_abort()
            if watcher is not None:
                watcher.join(timeout=0.2)
