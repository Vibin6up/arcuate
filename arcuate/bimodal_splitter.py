"""Streaming bimodal splitter separating spoken clauses from silent artifacts."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Literal

ArtifactKind = Literal["code", "command", "url", "path", "table"]

_OPEN_TAG_RE = re.compile(r"^<\s*(preface|think|oral)\b([^>]*)>", re.IGNORECASE)
_CLOSE_PREFACE_RE = re.compile(r"</\s*preface\s*>", re.IGNORECASE)
_CLOSE_THINK_RE = re.compile(r"</\s*think\s*>", re.IGNORECASE)
_CLOSE_ORAL_RE = re.compile(r"</\s*oral\s*>", re.IGNORECASE)

_FENCE_OPEN_RE = re.compile(r"^\s{0,3}```([A-Za-z0-9_+#.-]*)\s*$")
_FENCE_CLOSE_RE = re.compile(r"^\s{0,3}```\s*$")
_INLINE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]+([^\n`][\s\S]*?)```")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")

_SHELL_LANGS: frozenset[str] = frozenset(
    {"bash", "sh", "zsh", "shell", "console", "fish", "powershell", "pwsh"}
)
_SCRIPT_LANGS: frozenset[str] = frozenset(
    {"python", "py", "javascript", "js", "typescript", "ts", "ruby", "perl"}
)

_SHELL_CMD_START_RE = re.compile(
    r"^\s*(?:"
    r"\$\s+\S|"
    r"[A-Z_][A-Z0-9_]*=[^\s]+\s+\S|"
    r"(?:sudo|docker|kubectl|git|pytest|pip|pip3|uv|curl|wget|export|source|"
    r"cd|ls|rm|cp|mv|mkdir|chmod|chown|systemctl|uvicorn|gunicorn|python|python3|"
    r"rg|grep|awk|sed|cat|head|tail|find|tar|ssh|scp|rsync|make|cmake|cargo|npm|npx)\b"
    r"(?:\s+(?:--?[A-Za-z0-9]|[/~.]|\S+\.(?:py|sh|json|yaml|yml|toml|txt|log)\b|"
    r"[^\n]*(?:\|\s*\S|&&|\|\||\\$)))"
    r")"
)

_MD_LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^\s)\n]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s<>\"'`\]]+")
_BACKTICK_URL_RE = re.compile(r"`(https?://[^\s`]+)`")
_BACKTICK_PATH_RE = re.compile(
    r"`((?:~/[^\s`]+)|(?:/(?:home|tmp|Users|var|etc|usr|opt|mnt|srv|root|data|workspace|app|dev)/[^\s`]+)|(?:(?:/[A-Za-z0-9._@-]+){3,}/?))`"
)
_BARE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])("
    r"~/[^\s<>\"'`,;!?)]+|"
    r"/(?:home|tmp|Users|var|etc|usr|opt|mnt|srv|root|data|workspace|app|dev)/[^\s<>\"'`,;!?)]+|"
    r"(?:/[A-Za-z0-9._@-]+){3,}/?"
    r")"
)

_KNOWN_TAG_PREFIXES: tuple[str, ...] = (
    "<preface",
    "</preface",
    "<think",
    "</think",
    "<oral",
    "</oral",
)

_TRAILING_URL_OR_PATH_RE = re.compile(
    r"(?:"
    r"\[[^\]\n]*(?:\](?:\([^\)\n]*)?)?|"
    r"`[^`\n]*|"
    r"https?://\S*|"
    r"https?:?/?/?|"
    r"(?:(?<=^)|(?<=[\s(\"'`]))~/\S*|"
    r"(?:(?<=^)|(?<=[\s(\"'`]))~|"
    r"(?:(?<=^)|(?<=[\s(\"'`]))/(?:[A-Za-z0-9._@/-]*)?"
    r")$"
)


@dataclass(slots=True)
class ArtifactItem:
    """Silent rich artifact routed to chat or the PWA Artifact Tray."""

    kind: ArtifactKind
    title: str
    language: str = ""
    content: str = ""
    artifact_id: str = ""


@dataclass(slots=True)
class BimodalChunk:
    """Incremental output emitted by :class:`StreamingBimodalSplitter`."""

    oral_clauses: list[str] = field(default_factory=list)
    artifacts: list[ArtifactItem] = field(default_factory=list)
    is_preface: bool = False
    is_final: bool = False


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _trailing_tag_prefix_len(text: str, closing_tag: str) -> int:
    lower = text.lower()
    max_check = min(len(lower), len(closing_tag) - 1)
    for k in range(max_check, 0, -1):
        if lower.endswith(closing_tag[:k]):
            return k
    return 0


def _looks_like_protocol_tag_prefix(fragment: str) -> bool:
    low = fragment.lower()
    if any(tag.startswith(low) or low.startswith(tag) for tag in _KNOWN_TAG_PREFIXES):
        return len(fragment) <= 128
    return False


def _strip_url_trailing_punct(url: str) -> tuple[str, str]:
    trailing = ""
    while url and url[-1] in ".,;:!?":
        trailing = url[-1] + trailing
        url = url[:-1]
    while url.endswith(")") and url.count(")") > url.count("("):
        trailing = ")" + trailing
        url = url[:-1]
    return url, trailing


def _strip_path_trailing_punct(path: str) -> tuple[str, str]:
    trailing = ""
    while path and path[-1] in ".,;:!?)":
        trailing = path[-1] + trailing
        path = path[:-1]
    return path, trailing


def _clean_markdown_inline(text: str) -> str:
    out = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", text)
    out = re.sub(r"(?m)^\s*(?:[-*+]|\d+\.)\s+", "", out)
    out = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", out)
    out = re.sub(r"__([^_\n]+)__", r"\1", out)
    out = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", out)
    out = re.sub(r"`([^`\n]+)`", r"\1", out)
    return out


def _is_mid_sentence(before_text: str) -> bool:
    stripped = before_text.rstrip()
    if not stripped:
        return False
    return stripped[-1] not in ".!?:;\n"


def _find_clause_split(text: str, min_chars: int, is_first_clause: bool) -> int | None:
    """Locate a safe phrase/word/punctuation split index, or ``None`` if not ready."""
    stripped = text.lstrip()
    if len(stripped) < min_chars:
        return None
    lead_ws = len(text) - len(stripped)

    # 1. Sentence-ending punctuation (. ! ? ; : —) respecting decimals like 3.14.
    for match in re.finditer(r"[.!?;:\u2014]", stripped):
        idx = match.start()
        ch = match.group(0)
        if ch == "." and idx > 0 and stripped[idx - 1].isalnum():
            if idx + 1 == len(stripped) or stripped[idx + 1].isalnum() or stripped[idx + 1] in ("_", "-", "/"):
                continue
        end = match.end()
        while end < len(stripped) and stripped[end] in ('"', "'", ")", "]"):
            end += 1
        if len(stripped[:end].strip()) >= min_chars:
            if is_first_clause and end > min_chars + 24:
                break
            return lead_ws + end

    # 2. Comma boundary once min_chars is satisfied.
    for match in re.finditer(r",", stripped):
        end = match.end()
        if len(stripped[:end].strip()) >= min_chars:
            if is_first_clause and end > min_chars + 20:
                break
            return lead_ws + end

    # 3. Safe word boundary (whitespace following a complete word).
    word_threshold = min_chars if is_first_clause else max(min_chars + 20, int(min_chars * 1.5))
    if len(stripped) >= word_threshold:
        for match in re.finditer(r"\s+", stripped):
            pos = match.start()
            if len(stripped[:pos].strip()) >= min_chars:
                return lead_ws + match.end()

    return None


class StreamingBimodalSplitter:
    """Stateful incremental splitter separating spoken clauses from silent artifacts."""

    def __init__(
        self,
        first_clause_chars: int = 24,
        min_clause_chars: int = 36,
        oralize: bool = False,
        silent_blocks: bool = False,
    ) -> None:
        if first_clause_chars < 1:
            raise ValueError("first_clause_chars must be >= 1")
        if min_clause_chars < 1:
            raise ValueError("min_clause_chars must be >= 1")
        self.first_clause_chars = first_clause_chars
        self.min_clause_chars = min_clause_chars
        self.oralize = oralize
        self.silent_blocks = silent_blocks

        # Stage 1: XML protocol tag state
        self._tag_state: str = "OUTSIDE"
        self._tag_buf: str = ""
        self._preface_buf: str = ""

        # Stage 2: Block & inline artifact state
        self._line_buf: str = ""
        self._in_fence: bool = False
        self._fence_lang: str = ""
        self._fence_lines: list[str] = []
        self._pending_table_lines: list[str] = []
        self._pending_cmd_lines: list[str] = []

        self._inline_buf: str = ""
        self._oral_buf: str = ""
        self._clause_idx: int = 0
        self._artifact_seq: int = 0

        # Per-call accumulators
        self._step_clauses: list[str] = []
        self._step_artifacts: list[ArtifactItem] = []
        self._step_is_preface: bool = False

    def _next_artifact_id(self, kind: ArtifactKind) -> str:
        self._artifact_seq += 1
        return f"{kind}-{self._artifact_seq:03d}"

    def _emit_artifact(
        self,
        kind: ArtifactKind,
        title: str,
        language: str,
        content: str,
        spoken_substitute: str,
    ) -> None:
        item = ArtifactItem(
            kind=kind,
            title=title,
            language=language,
            content=content,
            artifact_id=self._next_artifact_id(kind),
        )
        self._step_artifacts.append(item)
        if spoken_substitute:
            self._append_oral_text(spoken_substitute)

    def _append_oral_text(self, text: str) -> None:
        if not text:
            return
        if self._oral_buf and not self._oral_buf[-1].isspace() and not text[0].isspace():
            if text[0] not in ".,;:!?":
                self._oral_buf += " "
        self._oral_buf += text

    def _maybe_oralize(self, clause: str) -> str:
        if not self.oralize or not clause:
            return clause
        from arcuate.oralizer import oralize_technical

        return oralize_technical(clause)

    def _drain_oral_clauses(self, final: bool) -> None:
        while self._oral_buf.strip():
            is_first = self._clause_idx == 0
            min_chars = self.first_clause_chars if is_first else self.min_clause_chars
            split_idx = _find_clause_split(self._oral_buf, min_chars=min_chars, is_first_clause=is_first)
            if split_idx is None:
                if not final:
                    break
                clause = _normalize_ws(self._oral_buf)
                self._oral_buf = ""
                if clause:
                    self._step_clauses.append(self._maybe_oralize(clause))
                    self._clause_idx += 1
                break

            raw_clause = self._oral_buf[:split_idx]
            self._oral_buf = self._oral_buf[split_idx:].lstrip()
            clause = _normalize_ws(raw_clause)
            if clause:
                self._step_clauses.append(self._maybe_oralize(clause))
                self._clause_idx += 1

    def _substitute_inline_artifacts(self, text: str) -> str:
        """Replace inline code fences, URLs, and long filesystem paths silently or with placeholders."""
        if "```" in text:
            def _replace_inline_fence(m: re.Match[str]) -> str:
                lang = (m.group(1) or "").strip()
                low_lang = lang.lower()
                content = m.group(2).strip()
                if low_lang in _SHELL_LANGS or content.startswith("#!/"):
                    self._step_artifacts.append(
                        ArtifactItem(
                            kind="command",
                            title="Shell command",
                            language=low_lang or "bash",
                            content=content,
                            artifact_id=self._next_artifact_id("command"),
                        )
                    )
                    return "" if self.silent_blocks else "I shared that shell command in the artifact tray."
                self._step_artifacts.append(
                    ArtifactItem(
                        kind="code",
                        title=f"{lang} snippet" if lang else "Code snippet",
                        language=lang,
                        content=content,
                        artifact_id=self._next_artifact_id("code"),
                    )
                )
                return "" if self.silent_blocks else "I dropped that code snippet in chat."

            text = _INLINE_FENCE_RE.sub(_replace_inline_fence, text)

        out_parts: list[str] = []
        cursor = 0

        # Handle markdown links and backticked URLs/paths first via unified scan.
        combined_re = re.compile(
            rf"(?P<mdlink>{_MD_LINK_RE.pattern})|"
            rf"(?P<bturl>{_BACKTICK_URL_RE.pattern})|"
            rf"(?P<btpath>{_BACKTICK_PATH_RE.pattern})|"
            rf"(?P<url>{_BARE_URL_RE.pattern})|"
            rf"(?P<path>{_BARE_PATH_RE.pattern})"
        )

        for match in combined_re.finditer(text):
            start, end = match.span()
            if start < cursor:
                continue
            prefix = text[cursor:start]
            out_parts.append(prefix)
            context_before = "".join(out_parts) + self._oral_buf
            mid = _is_mid_sentence(context_before)

            if match.group("mdlink"):
                sub = _MD_LINK_RE.fullmatch(match.group("mdlink"))
                assert sub is not None
                label, raw_url = sub.group(1), sub.group(2)
                url, trailing = _strip_url_trailing_punct(raw_url)
                spoken = (
                    "I dropped that link in chat"
                    if label.startswith("http")
                    else f"{label}, I dropped that link in chat,"
                )
                self._step_artifacts.append(
                    ArtifactItem(
                        kind="url",
                        title=label.strip() or url,
                        language="",
                        content=url,
                        artifact_id=self._next_artifact_id("url"),
                    )
                )
                out_parts.append(spoken + trailing)
            elif match.group("bturl") or match.group("url"):
                raw_url = match.group("bturl")[1:-1] if match.group("bturl") else match.group("url")
                url, trailing = _strip_url_trailing_punct(raw_url)
                self._step_artifacts.append(
                    ArtifactItem(
                        kind="url",
                        title=url,
                        language="",
                        content=url,
                        artifact_id=self._next_artifact_id("url"),
                    )
                )
                spoken = "that link I dropped in chat" if mid else "I dropped that link in chat"
                out_parts.append(spoken + trailing)
            elif match.group("btpath") or match.group("path"):
                raw_path = match.group("btpath")[1:-1] if match.group("btpath") else match.group("path")
                path, trailing = _strip_path_trailing_punct(raw_path)
                title = path.rstrip("/").rsplit("/", 1)[-1] or path
                self._step_artifacts.append(
                    ArtifactItem(
                        kind="path",
                        title=title,
                        language="",
                        content=path,
                        artifact_id=self._next_artifact_id("path"),
                    )
                )
                spoken = "that file path I sent over" if mid else "I sent over that file path"
                out_parts.append(spoken + trailing)

            cursor = end

        out_parts.append(text[cursor:])
        cleaned = _clean_markdown_inline("".join(out_parts))
        return cleaned

    def _process_inline_buffer(self, final: bool) -> None:
        if not self._inline_buf:
            return
        if final:
            ready = self._inline_buf
            self._inline_buf = ""
        else:
            split_at = len(self._inline_buf)
            if self._inline_buf.count("```") % 2 == 1:
                split_at = min(split_at, self._inline_buf.rfind("```"))
            else:
                hold_match = _TRAILING_URL_OR_PATH_RE.search(self._inline_buf)
                if hold_match and len(hold_match.group(0)) < 256:
                    cand = hold_match.start()
                    if cand < len(self._inline_buf) and self._inline_buf[cand] == "`":
                        while cand > 0 and self._inline_buf[cand - 1] == "`":
                            cand -= 1
                    split_at = min(split_at, cand)
            if split_at < len(self._inline_buf):
                ready = self._inline_buf[:split_at]
                self._inline_buf = self._inline_buf[split_at:]
            else:
                ready = self._inline_buf
                self._inline_buf = ""

        if ready:
            spoken = self._substitute_inline_artifacts(ready)
            self._append_oral_text(spoken)
            self._drain_oral_clauses(final=False)

    def _push_prose_text(self, text: str, final: bool = False) -> None:
        if not text:
            return
        self._inline_buf += text
        self._process_inline_buffer(final=final)

    def _flush_pending_table(self) -> None:
        if not self._pending_table_lines:
            return
        lines = self._pending_table_lines
        self._pending_table_lines = []
        if len(lines) >= 2:
            self._process_inline_buffer(final=True)
            content = "\n".join(line.rstrip() for line in lines)
            self._emit_artifact(
                kind="table",
                title="Table",
                language="markdown",
                content=content,
                spoken_substitute="" if self.silent_blocks else "I put that table in chat.",
            )
            self._drain_oral_clauses(final=False)
        else:
            self._push_prose_text(" ".join(lines) + " ")

    def _flush_pending_commands(self) -> None:
        if not self._pending_cmd_lines:
            return
        lines = self._pending_cmd_lines
        self._pending_cmd_lines = []
        is_multiline_cmd = (
            len(lines) >= 2
            or any(line.rstrip().endswith("\\") for line in lines)
            or (
                len(lines) == 1
                and lines[0].lstrip().startswith("$ ")
                and ("&&" in lines[0] or "|" in lines[0] or " --" in lines[0])
            )
        )
        if is_multiline_cmd:
            self._process_inline_buffer(final=True)
            content = "\n".join(line.rstrip() for line in lines)
            self._emit_artifact(
                kind="command",
                title="Shell command",
                language="bash",
                content=content,
                spoken_substitute="" if self.silent_blocks else "I shared that shell command in the artifact tray.",
            )
            self._drain_oral_clauses(final=False)
        else:
            self._push_prose_text(" ".join(lines) + " ")

    def _finalize_fence(self) -> None:
        lang = self._fence_lang.strip()
        low_lang = lang.lower()
        content = "\n".join(self._fence_lines).strip("\n")
        self._in_fence = False
        self._fence_lang = ""
        self._fence_lines = []

        self._process_inline_buffer(final=True)
        if low_lang in _SHELL_LANGS:
            self._emit_artifact(
                kind="command",
                title="Shell command",
                language=low_lang or "bash",
                content=content,
                spoken_substitute="" if self.silent_blocks else "I shared that shell command in the artifact tray.",
            )
        else:
            title = f"{lang} snippet" if lang else "Code snippet"
            if self.silent_blocks:
                spoken = ""
            elif low_lang in _SCRIPT_LANGS:
                spoken = f"I dropped that {low_lang} script in chat."
            elif lang:
                spoken = f"I dropped that {lang} snippet in chat."
            else:
                spoken = "I dropped that code snippet in chat."
            self._emit_artifact(
                kind="code",
                title=title,
                language=lang,
                content=content,
                spoken_substitute=spoken,
            )
        self._drain_oral_clauses(final=False)

    def _handle_complete_line(self, line: str, hold_trailing: bool = True) -> None:
        if self._in_fence:
            if _FENCE_CLOSE_RE.match(line):
                self._finalize_fence()
            elif line.rstrip().endswith("```") and not _INLINE_FENCE_RE.search(line):
                code_part = line[: line.rfind("```")].rstrip()
                if code_part:
                    self._fence_lines.append(code_part)
                self._finalize_fence()
            else:
                self._fence_lines.append(line)
            return

        fence_open = _FENCE_OPEN_RE.match(line)
        if fence_open:
            self._flush_pending_table()
            self._flush_pending_commands()
            self._in_fence = True
            self._fence_lang = fence_open.group(1) or ""
            self._fence_lines = []
            return

        if "```" in line and not _INLINE_FENCE_RE.search(line):
            fence_pos = line.find("```")
            if fence_pos > 0:
                prose_part = line[:fence_pos]
                fence_part = line[fence_pos:]
                fence_hdr = _FENCE_OPEN_RE.match(fence_part)
                if fence_hdr:
                    if prose_part.strip():
                        self._push_prose_text(prose_part.rstrip() + " ", final=not hold_trailing)
                    self._flush_pending_table()
                    self._flush_pending_commands()
                    self._in_fence = True
                    self._fence_lang = fence_hdr.group(1) or ""
                    self._fence_lines = []
                    return

        if _TABLE_LINE_RE.match(line):
            self._flush_pending_commands()
            self._pending_table_lines.append(line)
            return

        if self._pending_table_lines:
            self._flush_pending_table()

        in_cmd_continuation = bool(
            self._pending_cmd_lines and self._pending_cmd_lines[-1].rstrip().endswith("\\")
        )
        if in_cmd_continuation or _SHELL_CMD_START_RE.match(line):
            self._pending_cmd_lines.append(line)
            return

        if self._pending_cmd_lines:
            self._flush_pending_commands()

        stripped = line.strip()
        if not stripped:
            self._push_prose_text(" ", final=not hold_trailing)
            return

        self._push_prose_text(line + " ", final=not hold_trailing)

    def _might_start_block_artifact(self, partial_line: str) -> bool:
        s = partial_line.lstrip(" ")
        if not s:
            return len(partial_line) <= 3
        if s.startswith("`"):
            return len(s) < 3 or s.startswith("```")
        if s.startswith("|"):
            return True
        if s.startswith("$"):
            return True
        if self._pending_table_lines or self._pending_cmd_lines:
            return True
        if _SHELL_CMD_START_RE.match(partial_line):
            return True
        # Hold short initial word only if it could match a shell command prefix.
        if len(s) <= 22 and " " not in s and re.fullmatch(r"[A-Za-z0-9_=]+", s):
            return any(
                kw.startswith(s.lower())
                for kw in (
                    "sudo",
                    "docker",
                    "kubectl",
                    "git",
                    "pytest",
                    "pip",
                    "pip3",
                    "uv",
                    "curl",
                    "wget",
                    "export",
                    "source",
                    "cd",
                    "ls",
                    "mkdir",
                    "chmod",
                    "systemctl",
                    "uvicorn",
                    "python",
                    "python3",
                )
            ) or "_" in s
        return False

    def _feed_body_text(self, text: str, hold_trailing: bool = True) -> None:
        if not text:
            return
        self._line_buf += text

        while "\n" in self._line_buf:
            nl_idx = self._line_buf.find("\n")
            line = self._line_buf[:nl_idx]
            self._line_buf = self._line_buf[nl_idx + 1 :]
            self._handle_complete_line(line, hold_trailing=hold_trailing)

        if self._line_buf and not self._in_fence:
            if not self._might_start_block_artifact(self._line_buf):
                prose = self._line_buf
                self._line_buf = ""
                self._push_prose_text(prose, final=not hold_trailing)

    def _flush_body(self, final: bool) -> None:
        if self._line_buf:
            rem = self._line_buf
            self._line_buf = ""
            if self._in_fence:
                if _FENCE_CLOSE_RE.match(rem):
                    self._finalize_fence()
                else:
                    self._fence_lines.append(rem)
            elif self._pending_table_lines or _TABLE_LINE_RE.match(rem):
                if _TABLE_LINE_RE.match(rem):
                    self._pending_table_lines.append(rem)
                else:
                    self._flush_pending_table()
                    self._push_prose_text(rem)
            elif self._pending_cmd_lines or _SHELL_CMD_START_RE.match(rem):
                if (
                    self._pending_cmd_lines
                    and self._pending_cmd_lines[-1].rstrip().endswith("\\")
                ) or _SHELL_CMD_START_RE.match(rem):
                    self._pending_cmd_lines.append(rem)
                else:
                    self._flush_pending_commands()
                    self._push_prose_text(rem)
            else:
                self._push_prose_text(rem)

        if self._in_fence:
            self._finalize_fence()
        self._flush_pending_table()
        self._flush_pending_commands()
        self._process_inline_buffer(final=True)
        self._drain_oral_clauses(final=final)

    def _process_protocol_stream(self) -> None:
        while self._tag_buf:
            if self._tag_state == "OUTSIDE":
                lt_idx = self._tag_buf.find("<")
                if lt_idx == -1:
                    chunk = self._tag_buf
                    self._tag_buf = ""
                    self._feed_body_text(chunk)
                    break

                if lt_idx > 0:
                    leading = self._tag_buf[:lt_idx]
                    self._tag_buf = self._tag_buf[lt_idx:]
                    self._feed_body_text(leading)
                    continue

                gt_idx = self._tag_buf.find(">")
                if gt_idx == -1:
                    if _looks_like_protocol_tag_prefix(self._tag_buf):
                        break
                    # Literal '<' that is not a protocol tag.
                    self._feed_body_text(self._tag_buf[0])
                    self._tag_buf = self._tag_buf[1:]
                    continue

                tag_text = self._tag_buf[: gt_idx + 1]
                match = _OPEN_TAG_RE.match(tag_text)
                if match:
                    tag_name = match.group(1).lower()
                    self._tag_buf = self._tag_buf[gt_idx + 1 :]
                    if tag_name == "preface":
                        self._tag_state = "PREFACE"
                        self._preface_buf = ""
                    elif tag_name == "think":
                        self._tag_state = "THINK"
                    elif tag_name == "oral":
                        self._tag_state = "ORAL"
                    continue

                # Ignore closing stray protocol tags or forward literal '<'
                if (
                    _CLOSE_PREFACE_RE.fullmatch(tag_text)
                    or _CLOSE_THINK_RE.fullmatch(tag_text)
                    or _CLOSE_ORAL_RE.fullmatch(tag_text)
                ):
                    self._tag_buf = self._tag_buf[gt_idx + 1 :]
                    continue

                self._feed_body_text(self._tag_buf[0])
                self._tag_buf = self._tag_buf[1:]
                continue

            if self._tag_state == "PREFACE":
                close_m = _CLOSE_PREFACE_RE.search(self._tag_buf)
                if close_m is None:
                    keep = _trailing_tag_prefix_len(self._tag_buf, "</preface>")
                    ready = len(self._tag_buf) - keep
                    if ready > 0:
                        self._preface_buf += self._tag_buf[:ready]
                        self._tag_buf = self._tag_buf[ready:]
                    break

                self._preface_buf += self._tag_buf[: close_m.start()]
                self._tag_buf = self._tag_buf[close_m.end() :]
                preface_text = _normalize_ws(self._preface_buf)
                self._preface_buf = ""
                self._tag_state = "OUTSIDE"
                if preface_text:
                    self._step_clauses.append(self._maybe_oralize(preface_text))
                    self._step_is_preface = True
                continue

            if self._tag_state == "THINK":
                close_m = _CLOSE_THINK_RE.search(self._tag_buf)
                if close_m is None:
                    keep = _trailing_tag_prefix_len(self._tag_buf, "</think>")
                    self._tag_buf = self._tag_buf[-keep:] if keep else ""
                    break
                self._tag_buf = self._tag_buf[close_m.end() :]
                self._tag_state = "OUTSIDE"
                continue

            if self._tag_state == "ORAL":
                close_m = _CLOSE_ORAL_RE.search(self._tag_buf)
                if close_m is not None:
                    body = self._tag_buf[: close_m.start()]
                    self._tag_buf = self._tag_buf[close_m.end() :]
                    self._feed_body_text(body)
                    self._flush_body(final=True)
                    self._tag_state = "OUTSIDE"
                    continue

                keep = _trailing_tag_prefix_len(self._tag_buf, "</oral>")
                ready = len(self._tag_buf) - keep
                if ready > 0:
                    body = self._tag_buf[:ready]
                    self._tag_buf = self._tag_buf[ready:]
                    self._feed_body_text(body)
                break

    def feed_delta(self, text_delta: str) -> BimodalChunk:
        """Consume a streamed text delta and emit ready oral clauses and artifacts."""
        self._step_clauses = []
        self._step_artifacts = []
        self._step_is_preface = False

        if text_delta:
            self._tag_buf += text_delta
            self._process_protocol_stream()

        return BimodalChunk(
            oral_clauses=self._step_clauses,
            artifacts=self._step_artifacts,
            is_preface=self._step_is_preface,
            is_final=False,
        )

    def feed_clause(self, clause_text: str) -> BimodalChunk:
        """Process one clause/event atomically while stripping fences, tables, commands, and URLs."""
        self._step_clauses = []
        self._step_artifacts = []
        self._step_is_preface = False

        if clause_text:
            payload = clause_text if clause_text.endswith("\n") else f"{clause_text}\n"
            self._feed_body_text(payload, hold_trailing=False)

        if (
            not self._in_fence
            and not self._pending_table_lines
            and not self._pending_cmd_lines
        ):
            if self._line_buf:
                rem = self._line_buf
                self._line_buf = ""
                self._push_prose_text(rem)
            self._process_inline_buffer(final=True)
            pieces = [*self._step_clauses]
            if self._oral_buf.strip():
                pieces.append(self._maybe_oralize(_normalize_ws(self._oral_buf)))
                self._oral_buf = ""
            combined = _normalize_ws(" ".join(p for p in pieces if p))
            self._step_clauses = [combined] if combined else []

        return BimodalChunk(
            oral_clauses=self._step_clauses,
            artifacts=self._step_artifacts,
            is_preface=self._step_is_preface,
            is_final=False,
        )

    def flush(self) -> BimodalChunk:
        """Flush all remaining buffered text and finalize any open artifacts."""
        self._step_clauses = []
        self._step_artifacts = []
        self._step_is_preface = False

        if self._tag_state == "PREFACE":
            rem_preface = _normalize_ws(self._preface_buf + self._tag_buf)
            self._preface_buf = ""
            self._tag_buf = ""
            if rem_preface:
                self._step_clauses.append(self._maybe_oralize(rem_preface))
                self._step_is_preface = True
        elif self._tag_state == "THINK":
            # Never leak unclosed <think> content.
            self._tag_buf = ""
        else:
            if self._tag_buf:
                self._feed_body_text(self._tag_buf)
                self._tag_buf = ""
            self._flush_body(final=True)

        self._tag_state = "OUTSIDE"
        return BimodalChunk(
            oral_clauses=self._step_clauses,
            artifacts=self._step_artifacts,
            is_preface=self._step_is_preface,
            is_final=True,
        )


def format_artifacts_for_discord(artifacts: list[ArtifactItem]) -> str:
    """Format extracted artifacts into clean Discord markdown blocks."""
    if not artifacts:
        return ""

    blocks: list[str] = []
    list_group: list[str] = []

    def _flush_list_group() -> None:
        if list_group:
            blocks.append("\n".join(list_group))
            list_group.clear()

    for item in artifacts:
        if item.kind == "code":
            _flush_list_group()
            header = f"**{item.title}**" if item.title else "**Code**"
            blocks.append(f"{header}\n```{item.language}\n{item.content}\n```")
        elif item.kind == "command":
            _flush_list_group()
            header = f"**{item.title}**" if item.title else "**Shell command**"
            lang = item.language or "bash"
            blocks.append(f"{header}\n```{lang}\n{item.content}\n```")
        elif item.kind == "table":
            _flush_list_group()
            header = f"**{item.title}**" if item.title else "**Table**"
            blocks.append(f"{header}\n{item.content}")
        elif item.kind == "url":
            label = item.title.strip()
            if label and label != item.content:
                list_group.append(f"- [{label}]({item.content})")
            else:
                list_group.append(f"- {item.content}")
        elif item.kind == "path":
            list_group.append(f"- `{item.content}`")

    _flush_list_group()
    return "\n\n".join(blocks)


def split_complete_response(text: str) -> tuple[str, list[ArtifactItem]]:
    """One-shot helper returning ``(spoken_text, silent_artifacts)``."""
    splitter = StreamingBimodalSplitter()
    first = splitter.feed_delta(text)
    last = splitter.flush()
    clauses = [*first.oral_clauses, *last.oral_clauses]
    artifacts = [*first.artifacts, *last.artifacts]
    return " ".join(c for c in clauses if c).strip(), artifacts
