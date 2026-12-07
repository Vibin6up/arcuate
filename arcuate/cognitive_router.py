"""Automatic Dual-Effort Cognitive Router & Embedded Local Hermes Tool Runner (Sprint 17)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)

VALID_EFFORT_MODES: tuple[str, ...] = ("auto", "fast", "deep", "agentic")

_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|ok|okay|cool|sounds\s+good|got\s+it|nice|bye|goodbye)[!.?,\s]*$",
    re.IGNORECASE,
)

_AGENTIC_ACTION_RE = re.compile(
    r"\b(?:check|read|open|view|inspect|list|find|search|grep|look\s+up|look\s+at|"
    r"run\s+(?:pytest|tests?|the\s+test|git|command|status)|"
    r"what(?:'s|\s+is)\s+in\s+(?:the\s+|my\s+|this\s+)?(?:repo|file|folder|directory|workspace|memory|codebase|log)|"
    r"remember\s+(?:that|this)|save\s+to\s+memory|forget\s+that|"
    r"git\s+status|git\s+log|git\s+diff|check\s+the\s+files?|read\s+the\s+files?)\b",
    re.IGNORECASE,
)

_DEEP_REASONING_RE = re.compile(
    r"\b(?:why|how\s+does|how\s+do\s+we|design|architect|plan|compare|tradeoff|trade-off|"
    r"debug|diagnose|prove|derive|calculate|equation|optimize|explain\s+in\s+detail|"
    r"write\s+(?:a\s+)?(?:script|function|class|module|code)|refactor|step\s+by\s+step)\b",
    re.IGNORECASE,
)

_MUTATING_OR_APPROVAL_CMD_RE = re.compile(
    r"\b(?:rm|mv|cp|git\s+(?:commit|push|reset|checkout|clean)|pip|chmod|chown|kill|pkill|systemctl|touch|mkdir)\b|[>|;]|&&",
    re.IGNORECASE,
)

_READ_ONLY_ALLOWED_PREFIXES = (
    "git status",
    "git log",
    "git diff",
    "ls",
    "pwd",
    "date",
    "uptime",
    "nvidia-smi",
    "pytest",
    ".venv/bin/pytest",
)


@dataclass(frozen=True)
class RoutingDecision:
    """Output of the sub-millisecond Dual-Effort Cognitive Router."""

    effort: str  # "fast" | "deep" | "agentic"
    enable_thinking: bool
    use_tools: bool
    predicted_wait_ms: float
    reason: str
    router_ms: float = 0.0


def route_turn(
    user_text: str,
    *,
    force_mode: str = "auto",
    thinking_override: bool | None = None,
) -> RoutingDecision:
    """Classify turn effort in < 1 ms without GPU overhead."""
    t0 = time.perf_counter_ns()
    text = " ".join((user_text or "").strip().split())
    mode = (force_mode or "auto").strip().lower()
    if mode not in VALID_EFFORT_MODES:
        mode = "auto"

    if mode == "fast":
        dec = RoutingDecision(
            effort="fast",
            enable_thinking=False if thinking_override is None else bool(thinking_override),
            use_tools=False,
            predicted_wait_ms=0.0,
            reason="explicit_fast_mode",
        )
    elif mode == "deep":
        dec = RoutingDecision(
            effort="deep",
            enable_thinking=True if thinking_override is None else bool(thinking_override),
            use_tools=False,
            predicted_wait_ms=900.0,
            reason="explicit_deep_mode",
        )
    elif mode == "agentic":
        dec = RoutingDecision(
            effort="agentic",
            enable_thinking=False if thinking_override is None else bool(thinking_override),
            use_tools=True,
            predicted_wait_ms=1450.0,
            reason="explicit_agentic_mode",
        )
    else:
        # Automatic intent classification
        words = text.split()
        if not text or _GREETING_RE.match(text):
            dec = RoutingDecision(
                effort="fast",
                enable_thinking=False,
                use_tools=False,
                predicted_wait_ms=0.0,
                reason="greeting_or_short_acknowledgment",
            )
        elif _AGENTIC_ACTION_RE.search(text):
            dec = RoutingDecision(
                effort="agentic",
                enable_thinking=False,
                use_tools=True,
                predicted_wait_ms=1450.0,
                reason="detected_workspace_or_tool_action",
            )
        elif (
            _DEEP_REASONING_RE.search(text)
            or len(words) >= 24
            or (thinking_override is True)
        ):
            dec = RoutingDecision(
                effort="deep",
                enable_thinking=True,
                use_tools=False,
                predicted_wait_ms=900.0,
                reason="complex_reasoning_or_long_query",
            )
        else:
            dec = RoutingDecision(
                effort="fast",
                enable_thinking=False,
                use_tools=False,
                predicted_wait_ms=0.0,
                reason="conversational_fast_path",
            )

    dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return RoutingDecision(
        effort=dec.effort,
        enable_thinking=dec.enable_thinking,
        use_tools=dec.use_tools,
        predicted_wait_ms=dec.predicted_wait_ms,
        reason=dec.reason,
        router_ms=round(dt_ms, 4),
    )


def _is_safe_path(candidate: str, workspace_root: Path) -> Path:
    """Resolve candidate path strictly inside ``workspace_root`` without touching secrets."""
    raw = (candidate or ".").strip()
    p = Path(raw)
    if not p.is_absolute():
        p = workspace_root / p
    resolved = p.resolve()
    root_resolved = workspace_root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"Path outside workspace not allowed: {candidate}")
    name = resolved.name.lower()
    if name == ".env" or name.startswith(".env.") or "secret" in name:
        raise ValueError("Refusing access to secret/env files")
    return resolved


class LocalHermesToolRunner:
    """Safe OpenAI tool-calling loop over local Strata + workspace/memory tools.

    Used whenever the standalone Hermes HTTP Gateway (`:8642`) is not running,
    giving live voice calls real tool execution (file inspection, directory listing,
    safe status/test commands, memory persistence) backed by Qwen4-35B on GPU 0.
    """

    TOOLS_SCHEMA: tuple[dict[str, Any], ...] = (
        {
            "type": "function",
            "function": {
                "name": "list_workspace_files",
                "description": "List files and directories inside the RealTime-Speech project workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative directory path (default '.')"}
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_workspace_file",
                "description": "Read a text file slice from the RealTime-Speech workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                        "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                        "end_line": {"type": "integer", "description": "1-based end line (default 80)"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_workspace_text",
                "description": "Search code or docs for a keyword/pattern in RealTime-Speech.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Text or symbol to search"},
                        "subpath": {"type": "string", "description": "Relative subfolder (default '.')"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_memory_note",
                "description": "Save a non-secret user preference or project fact into Hermes MEMORY.md.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "note": {"type": "string", "description": "Concise fact or preference to remember"}
                    },
                    "required": ["note"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_safe_command",
                "description": "Run a safe read-only diagnostic command (e.g. git status, nvidia-smi, pytest).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to inspect system/repo status"}
                    },
                    "required": ["command"],
                },
            },
        },
    )

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        strata_url: str = "http://127.0.0.1:8010",
        model: str = "qwen4-35b-a3b",
        memory_path: str | Path | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.strata_url = strata_url.rstrip("/")
        self.model = model
        self.memory_path = (
            Path(memory_path)
            if memory_path is not None
            else (Path.home() / ".hermes" / "memories" / "MEMORY.md")
        )

    def requires_approval(self, tool_name: str, args: dict[str, Any]) -> bool:
        if tool_name != "run_safe_command":
            return False
        cmd = str(args.get("command") or "").strip()
        if not cmd or _MUTATING_OR_APPROVAL_CMD_RE.search(cmd):
            return True
        return not any(cmd == p or cmd.startswith(p + " ") for p in _READ_ONLY_ALLOWED_PREFIXES)

    def execute_tool(self, tool_name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """Execute a safe workspace/memory tool, returning ``(result_text, optional_artifact)``."""
        try:
            if tool_name == "list_workspace_files":
                target = _is_safe_path(str(args.get("path") or "."), self.workspace_root)
                entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
                txt = "\n".join(entries[:80])
                art = {"kind": "path", "title": f"Files in {target.name}", "content": txt, "language": "text"}
                return txt, art

            if tool_name == "read_workspace_file":
                target = _is_safe_path(str(args.get("path") or ""), self.workspace_root)
                if not target.is_file():
                    return f"File not found: {target.name}", None
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s_line = max(1, int(args.get("start_line") or 1))
                e_line = min(len(lines), max(s_line, int(args.get("end_line") or (s_line + 60))))
                excerpt = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s_line, e_line + 1))
                art = {
                    "kind": "code",
                    "title": f"{target.name} (L{s_line}-{e_line})",
                    "content": excerpt[:4000],
                    "language": target.suffix.lstrip(".") or "text",
                }
                return excerpt[:3000], art

            if tool_name == "search_workspace_text":
                query = str(args.get("query") or "").strip()
                if not query:
                    return "Empty search query.", None
                sub = _is_safe_path(str(args.get("subpath") or "."), self.workspace_root)
                proc = subprocess.run(
                    ["grep", "-rn", "--max-count=3", "--exclude-dir=.venv", "--exclude-dir=.git", query, str(sub)],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                out_lines = [
                    line.replace(str(self.workspace_root) + "/", "")
                    for line in (proc.stdout or "").splitlines()[:25]
                ]
                joined = "\n".join(out_lines) if out_lines else f"No matches for {query!r}."
                art = (
                    {"kind": "code", "title": f"Search: {query}", "content": joined, "language": "text"}
                    if out_lines
                    else None
                )
                return joined, art

            if tool_name == "save_memory_note":
                note = " ".join(str(args.get("note") or "").strip().split())
                if not note:
                    return "Empty memory note.", None
                if any(tok in note.lower() for tok in ("api_key", "token=", "password", "secret_key")):
                    return "Refused to store potential credential in memory.", None
                self.memory_path.parent.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y-%m-%d %H:%M")
                with self.memory_path.open("a", encoding="utf-8") as fh:
                    fh.write(f"\n- [{stamp}] {note}\n")
                return f"Saved memory note: {note}", None

            if tool_name == "run_safe_command":
                cmd = str(args.get("command") or "").strip()
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(self.workspace_root),
                    capture_output=True,
                    text=True,
                    timeout=20,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                )
                output = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
                clipped = output[:3500] or f"(exit code {proc.returncode})"
                art = {"kind": "command", "title": f"$ {cmd}", "content": clipped, "language": "bash"}
                return clipped, art

            return f"Unknown tool: {tool_name}", None
        except Exception as exc:
            return f"Tool {tool_name} failed: {exc}", None

    def run_turn(
        self,
        *,
        user_text: str,
        system_prompt: str,
        history: list[dict[str, str]] | None = None,
        on_tool_status: Callable[[str, str, str], None] | None = None,
        on_artifact: Callable[[dict[str, Any]], None] | None = None,
        approval_resolver: Callable[[str, str], bool] | None = None,
        max_steps: int = 3,
    ) -> str:
        """Run multi-step tool loop against Strata ``/v1/chat/completions`` and return final oral answer."""
        del system_prompt  # XML <preface>/<oral> tags suppress OpenAI function tool_calls on Qwen4
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are Hermes, a practical workspace and systems voice assistant. "
                    "NEVER guess repository contents, git status, or file contents from memory. "
                    "Whenever checking files, repository state, memory, or commands, ALWAYS invoke one of your provided tools first. "
                    "Once you have real tool results, summarize the outcome in 1-2 crisp natural spoken sentences without markdown tables, code fences, or XML tags."
                ),
            }
        ]
        if history:
            messages.extend(history[-10:])
        messages.append({"role": "user", "content": user_text})

        for _ in range(max_steps):
            resp = requests.post(
                f"{self.strata_url}/v1/chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": list(self.TOOLS_SCHEMA),
                    "tool_choice": "auto",
                    "max_tokens": 384,
                    "temperature": 0.6,
                    "reasoning_effort": "none",
                },
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            msg = (payload.get("choices") or [{}])[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return str(msg.get("content") or "").strip()

            messages.append(msg)
            for tc in tool_calls:
                fn_info = tc.get("function") or {}
                t_name = str(fn_info.get("name") or "")
                raw_args = fn_info.get("arguments") or "{}"
                try:
                    t_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    t_args = {}

                if on_tool_status is not None:
                    on_tool_status(t_name, "started", str(t_args.get("command") or t_args.get("path") or ""))

                if self.requires_approval(t_name, t_args):
                    cmd_desc = str(t_args.get("command") or t_name)
                    approved = approval_resolver(t_name, cmd_desc) if approval_resolver else False
                    if not approved:
                        res_text = f"User declined approval for {cmd_desc}."
                        art = None
                    else:
                        res_text, art = self.execute_tool(t_name, t_args)
                else:
                    res_text, art = self.execute_tool(t_name, t_args)

                if art is not None and on_artifact is not None:
                    on_artifact(art)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{int(time.time() * 1000)}",
                        "name": t_name,
                        "content": res_text,
                    }
                )

        # Final synthesis pass without further tool calls
        resp = requests.post(
            f"{self.strata_url}/v1/chat/completions",
            json={
                "model": self.model,
                "messages": messages,
                "max_tokens": 256,
                "temperature": 0.65,
                "reasoning_effort": "none",
            },
            timeout=25,
        )
        resp.raise_for_status()
        msg = (resp.json().get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "").strip()
