"""Unit and fake-aiohttp roundtrip tests for arcuate.hermes_session_bridge."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
from pathlib import Path
import socket
import threading
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

from arcuate.hermes_session_bridge import (
    THINKING_TOOL_BED,
    ApprovalRequestEvent,
    ArtifactReadyEvent,
    HermesSessionBridge,
    MockHermesSessionBridge,
    PrefaceCue,
    StreamingBimodalSplitter,
    TextDeltaEvent,
    ThinkTraceEvent,
    ToolStatusEvent,
    TurnDoneEvent,
    TurnErrorEvent,
    TurnStatsEvent,
    load_hermes_soul_persona,
    normalize_approval_decision,
)


def _unused_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_normalize_approval_and_soul_guard(tmp_path: Path) -> None:
    """Verify spoken yes/no approval normalization and .env refusal in SOUL loader."""
    assert normalize_approval_decision("yes") == "once"
    assert normalize_approval_decision("Go ahead!") == "once"
    assert normalize_approval_decision("no") == "deny"
    assert normalize_approval_decision("Nope.") == "deny"
    assert normalize_approval_decision("session") == "session"
    with pytest.raises(ValueError):
        normalize_approval_decision("maybe later")

    env_file = tmp_path / ".env"
    env_file.write_text("SECRET_KEY=do_not_read\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_hermes_soul_persona(env_file)

    soul = tmp_path / "SOUL.md"
    soul.write_text(" ".join(["direct"] * 50), encoding="utf-8")
    loaded = load_hermes_soul_persona(soul, max_chars=40)
    assert len(loaded) <= 43
    assert loaded.endswith("...")
    assert load_hermes_soul_persona(tmp_path / "missing_soul.md") == ""


def test_streaming_bimodal_splitter_and_floor_holder_throttle() -> None:
    """Verify StreamingBimodalSplitter across split backticks and 3.5s floor-holder throttle."""
    splitter = StreamingBimodalSplitter(run_id="r1", session_id="s1")
    chunks = [
        "Here is the fix. Check this:\n``",
        "`python\ndef ok():\n    return 1\n``",
        "`\nAll set now!",
    ]
    out = []
    for c in chunks:
        out.extend(splitter.feed(c, elapsed_ms=10.0))
    out.extend(splitter.finish(elapsed_ms=20.0))

    spoken = [e for e in out if isinstance(e, TextDeltaEvent)]
    artifacts = [e for e in out if isinstance(e, ArtifactReadyEvent)]
    assert [s.text for s in spoken] == ["Here is the fix.", "Check this:", "All set now!"]
    assert len(artifacts) == 1
    assert artifacts[0].artifact_type == "code"
    assert artifacts[0].language == "python"
    assert "def ok():" in artifacts[0].content

    # Deterministic 3.5s floor-holder throttle via fake clock.
    now = [0.0]
    bridge = HermesSessionBridge(clock=lambda: now[0], floor_holder_interval_s=3.5)
    state: dict[str, Any] = {}
    ev0 = bridge._translate_hermes_sse_event(
        "reasoning.available",
        {"run_id": "r1", "text": "Checking GPU isolation settings."},
        splitter=None,
        t0_ns=0,
        state=state,
    )
    assert any(isinstance(e, ThinkTraceEvent) for e in ev0)
    assert len([e for e in ev0 if isinstance(e, PrefaceCue)]) == 1

    # At t=1.2s (<3.5s), tool.started emits ToolStatusEvent(THINKING_TOOL_BED) but NO PrefaceCue.
    now[0] = 1.2
    ev1 = bridge._translate_hermes_sse_event(
        "tool.started",
        {"run_id": "r1", "tool": "terminal", "preview": "nvidia-smi"},
        splitter=None,
        t0_ns=0,
        state=state,
    )
    tool_evs = [e for e in ev1 if isinstance(e, ToolStatusEvent)]
    assert len(tool_evs) == 1
    assert tool_evs[0].tool_bed == THINKING_TOOL_BED
    assert tool_evs[0].triggers_tool_bed is True
    assert tool_evs[0].spoken_status == "Running a quick command..."
    assert [e for e in ev1 if isinstance(e, PrefaceCue)] == []

    # At t=3.6s (>=3.5s), tool.started is allowed to emit another floor-holder PrefaceCue.
    now[0] = 3.6
    ev2 = bridge._translate_hermes_sse_event(
        "tool.started",
        {"run_id": "r1", "tool": "read_file", "preview": "live_server.py"},
        splitter=None,
        t0_ns=0,
        state=state,
    )
    prefaces2 = [e for e in ev2 if isinstance(e, PrefaceCue)]
    assert len(prefaces2) == 1
    assert prefaces2[0].text == "Checking files..."


def test_mock_hermes_session_bridge_approval_steer_and_stop() -> None:
    """Verify deterministic MockHermesSessionBridge sequences for approval, steer, and stop."""

    async def _run() -> None:
        # 1. Approval "yes" -> "once" + bimodal code/text + stats + done.
        mock = MockHermesSessionBridge(step_delay_s=0.0, emit_approval=True)
        events = []
        async for ev in mock.stream_turn("check health"):
            events.append(ev)
            if isinstance(ev, ApprovalRequestEvent):
                assert await mock.resolve_approval("yes") is True

        assert any(isinstance(e, PrefaceCue) for e in events)
        assert any(isinstance(e, ThinkTraceEvent) for e in events)
        assert any(
            isinstance(e, ToolStatusEvent)
            and e.phase == "started"
            and e.tool_bed == THINKING_TOOL_BED
            for e in events
        )
        assert any(isinstance(e, ArtifactReadyEvent) and e.language == "python" for e in events)
        assert any(isinstance(e, TextDeltaEvent) and "GPU one" in e.text for e in events)
        assert isinstance(events[-2], TurnStatsEvent)
        assert isinstance(events[-1], TurnDoneEvent)
        assert events[-1].status == "completed"
        assert mock.approval_decisions == [("apr_mock_1", "once")]

        # 2. Approval "no" + mid-turn steer.
        mock2 = MockHermesSessionBridge(step_delay_s=0.0, emit_approval=True)
        events2 = []
        async for ev in mock2.stream_turn("check health"):
            events2.append(ev)
            if isinstance(ev, ApprovalRequestEvent):
                await mock2.steer_active_run("GPU 1 memory")
                await mock2.resolve_approval("no")
        assert mock2.approval_decisions == [("apr_mock_1", "deny")]
        assert any(
            isinstance(e, TextDeltaEvent) and "GPU 1 memory" in e.text for e in events2
        )

        # 3. Stop mid-stream cleanly cancels.
        mock3 = MockHermesSessionBridge(step_delay_s=0.01, emit_approval=True)
        events3 = []
        async for ev in mock3.stream_turn("run long task"):
            events3.append(ev)
            if isinstance(ev, ToolStatusEvent) and ev.phase == "started":
                assert await mock3.stop_active_run() is True
        assert isinstance(events3[-1], TurnDoneEvent)
        assert events3[-1].status == "cancelled"

    asyncio.run(_run())


def test_fake_hermes_api_server_roundtrip() -> None:
    """Test full aiohttp roundtrip against fake Hermes /v1/runs and /api/sessions endpoints."""

    async def _run() -> None:
        recorded: dict[str, Any] = {
            "auth_headers": [],
            "session_keys": [],
            "approvals": [],
            "steers": [],
            "stops": [],
            "mode": "approval_once",
        }
        approval_gate = asyncio.Event()
        steer_gate = asyncio.Event()

        def _sse_bytes(event_name: str, payload: dict[str, Any]) -> bytes:
            body = json.dumps({"event": event_name, **payload})
            return f"event: {event_name}\ndata: {body}\n\n".encode("utf-8")

        async def handle_caps(request: web.Request) -> web.Response:
            del request
            return web.json_response({"ok": True, "run_steer": True, "run_stop": True})

        async def handle_create_run(request: web.Request) -> web.Response:
            recorded["auth_headers"].append(request.headers.get("Authorization"))
            recorded["session_keys"].append(request.headers.get("X-Hermes-Session-Key"))
            data = await request.json()
            recorded["last_input"] = data.get("input")
            return web.json_response({"run_id": "run_fake_1", "status": "started"}, status=202)

        async def handle_run_events(request: web.Request) -> web.StreamResponse:
            run_id = request.match_info["run_id"]
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            await resp.write(b": open\n\n")
            await resp.write(_sse_bytes("run.started", {"run_id": run_id}))
            await resp.write(
                _sse_bytes(
                    "reasoning.available",
                    {"run_id": run_id, "text": "Checking active GPU workers before replying."},
                )
            )
            await resp.write(
                _sse_bytes(
                    "tool.started",
                    {"run_id": run_id, "tool": "terminal", "preview": "ps aux", "tool_call_id": "c1"},
                )
            )
            mode = recorded["mode"]
            if mode in {"approval_once", "approval_deny"}:
                await resp.write(
                    _sse_bytes(
                        "approval.request",
                        {
                            "run_id": run_id,
                            "request_id": "apr_99",
                            "command": "rm -rf /tmp/old_cache",
                            "choices": ["once", "deny"],
                        },
                    )
                )
                await approval_gate.wait()
                choice = recorded["approvals"][-1]["choice"]
                await resp.write(
                    _sse_bytes("approval.responded", {"run_id": run_id, "choice": choice})
                )
                await resp.write(
                    _sse_bytes(
                        "tool.completed",
                        {"run_id": run_id, "tool": "terminal", "tool_call_id": "c1", "is_error": False},
                    )
                )
                if choice == "once":
                    await resp.write(
                        _sse_bytes(
                            "message.delta",
                            {
                                "run_id": run_id,
                                "delta": "Cleaned up. Here is the script:\n```bash\necho done\n```\nAll clear.",
                            },
                        )
                    )
                else:
                    await resp.write(
                        _sse_bytes(
                            "message.delta",
                            {"run_id": run_id, "delta": "Skipped deletion as requested."},
                        )
                    )
                await resp.write(
                    _sse_bytes("run.completed", {"run_id": run_id, "usage": {"output_tokens": 18}})
                )
            elif mode == "steer":
                await resp.write(
                    _sse_bytes("message.delta", {"run_id": run_id, "delta": "Starting general check. "})
                )
                await steer_gate.wait()
                steer_txt = recorded["steers"][-1]
                await resp.write(
                    _sse_bytes(
                        "message.delta",
                        {"run_id": run_id, "delta": f"Pivoted to {steer_txt}."},
                    )
                )
                await resp.write(
                    _sse_bytes("run.completed", {"run_id": run_id, "usage": {"output_tokens": 12}})
                )
            elif mode == "stop":
                await resp.write(
                    _sse_bytes("message.delta", {"run_id": run_id, "delta": "Beginning long work. "})
                )
                await asyncio.sleep(2.0)
            await resp.write(b": stream closed\n\n")
            return resp

        async def handle_approval(request: web.Request) -> web.Response:
            body = await request.json()
            recorded["approvals"].append(body)
            approval_gate.set()
            return web.json_response({"accepted": True, "choice": body.get("choice")})

        async def handle_steer(request: web.Request) -> web.Response:
            body = await request.json()
            recorded["steers"].append(body.get("input"))
            steer_gate.set()
            return web.json_response({"object": "hermes.run.steer", "accepted": True})

        async def handle_stop(request: web.Request) -> web.Response:
            recorded["stops"].append(request.match_info["run_id"])
            return web.json_response({"run_id": request.match_info["run_id"], "status": "stopping"})

        async def handle_session_stream(request: web.Request) -> web.StreamResponse:
            sid = request.match_info["session_id"]
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)
            await resp.write(
                _sse_bytes("tool.progress", {"session_id": sid, "run_id": "r_sess", "tool_name": "_thinking", "delta": "Reading session state."})
            )
            await resp.write(
                _sse_bytes("assistant.delta", {"session_id": sid, "run_id": "r_sess", "delta": "Session reply ready."})
            )
            await resp.write(_sse_bytes("run.completed", {"session_id": sid, "run_id": "r_sess"}))
            return resp

        app = web.Application()
        app.router.add_get("/v1/capabilities", handle_caps)
        app.router.add_post("/v1/runs", handle_create_run)
        app.router.add_get("/v1/runs/{run_id}/events", handle_run_events)
        app.router.add_post("/v1/runs/{run_id}/approval", handle_approval)
        app.router.add_post("/v1/runs/{run_id}/steer", handle_steer)
        app.router.add_post("/v1/runs/{run_id}/stop", handle_stop)
        app.router.add_post("/api/sessions/{session_id}/chat/stream", handle_session_stream)

        async with TestServer(app) as server:
            base_url = str(server.make_url("")).rstrip("/")
            token_value = "tok_test_value_not_logged_123456"
            bridge = HermesSessionBridge(
                hermes_url=base_url,
                session_id="sess_42",
                session_key="voice-key-1",
                api_token=token_value,
                allow_strata_fallback=False,
            )
            assert token_value not in repr(bridge)
            assert await bridge.probe_hermes_api() is True
            bridge.set_ear_affect_hint("curious")

            # 1. Approval once + bimodal code+text
            events1 = []
            async for ev in bridge.stream_turn("clean temp cache"):
                events1.append(ev)
                if isinstance(ev, ApprovalRequestEvent):
                    assert ev.request_id == "apr_99"
                    assert await bridge.resolve_approval("yes") is True
            assert recorded["auth_headers"][0] == f"Bearer {token_value}"
            assert recorded["session_keys"][0] == "voice-key-1"
            assert "[Vocal affect clue: curious]" in recorded["last_input"]
            assert any(isinstance(e, ArtifactReadyEvent) and e.language == "bash" for e in events1)
            assert any(isinstance(e, TextDeltaEvent) and "All clear." in e.text for e in events1)
            assert isinstance(events1[-1], TurnDoneEvent) and events1[-1].status == "completed"

            # 2. Approval deny
            approval_gate.clear()
            recorded["mode"] = "approval_deny"
            events2 = []
            async for ev in bridge.stream_turn("clean temp cache"):
                events2.append(ev)
                if isinstance(ev, ApprovalRequestEvent):
                    assert await bridge.resolve_approval("no") is True
            assert recorded["approvals"][-1]["choice"] == "deny"
            assert any(isinstance(e, TextDeltaEvent) and "Skipped deletion" in e.text for e in events2)

            # 3. Run steer
            recorded["mode"] = "steer"
            events3 = []
            steered = False
            async for ev in bridge.stream_turn("check cluster"):
                events3.append(ev)
                if isinstance(ev, TextDeltaEvent) and not steered:
                    steered = True
                    assert await bridge.steer_active_run("GPU 1 only") is True
            assert recorded["steers"] == ["GPU 1 only"]
            assert any(isinstance(e, TextDeltaEvent) and "GPU 1 only" in e.text for e in events3)

            # 4. Run stop
            recorded["mode"] = "stop"
            events4 = []
            stopped = False
            async for ev in bridge.stream_turn("long work"):
                events4.append(ev)
                if isinstance(ev, TextDeltaEvent) and not stopped:
                    stopped = True
                    assert await bridge.stop_active_run() is True
            assert recorded["stops"] == ["run_fake_1"]
            assert isinstance(events4[-1], TurnDoneEvent) and events4[-1].status == "cancelled"

            # 5. /api/sessions/{id}/chat/stream mode
            sess_bridge = HermesSessionBridge(
                hermes_url=base_url,
                session_id="sess_42",
                api_mode="session_stream",
                allow_strata_fallback=False,
            )
            events5 = [ev async for ev in sess_bridge.stream_turn("status?")]
            assert any(isinstance(e, ThinkTraceEvent) for e in events5)
            assert any(isinstance(e, TextDeltaEvent) and "Session reply ready." in e.text for e in events5)
            assert isinstance(events5[-1], TurnDoneEvent) and events5[-1].status == "completed"

            await bridge.close()
            await sess_bridge.close()

    asyncio.run(_run())


def test_strata_persona_fallback_steer_stop_and_control_socket(tmp_path: Path) -> None:
    """Verify Strata persona fallback (SOUL.md + affect hint + steer + stop) and Unix socket probe."""

    async def _run() -> None:
        soul_path = tmp_path / "SOUL.md"
        soul_path.write_text("You are Hermes Agent, concise and direct.", encoding="utf-8")

        captured_requests: list[dict[str, Any]] = []
        call_idx = 0

        async def handle_strata_chat(request: web.Request) -> web.StreamResponse:
            nonlocal call_idx
            call_idx += 1
            idx = call_idx
            body = await request.json()
            captured_requests.append(body)
            resp = web.StreamResponse(
                status=200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            )
            await resp.prepare(request)

            def _chunk(delta: dict[str, Any], usage: dict[str, Any] | None = None) -> bytes:
                payload: dict[str, Any] = {"choices": [{"delta": delta}]}
                if usage is not None:
                    payload["usage"] = usage
                return f"data: {json.dumps(payload)}\n\n".encode("utf-8")

            if idx == 1:
                await resp.write(_chunk({"content": "<preface>Checking GPU status now.</preface>"}))
                await resp.write(_chunk({"content": "<think>Verifying device 1.</think>"}))
                await resp.write(
                    _chunk(
                        {
                            "content": '<oral tone="empathetic" rate="normal">I hear you. '
                            "Here is the snippet:\n```python\ngpu = 1\n```\nAll set.</oral>"
                        },
                        usage={"completion_tokens": 24},
                    )
                )
                await resp.write(b"data: [DONE]\n\n")
            elif idx == 2:
                # Simulate mid-turn steer interruption before finishing.
                await resp.write(_chunk({"content": "<oral>Starting broad scan. "}))
                await asyncio.sleep(1.5)
            elif idx == 3:
                await resp.write(
                    _chunk(
                        {"content": "<oral>Switched to GPU one only.</oral>"},
                        usage={"completion_tokens": 9},
                    )
                )
                await resp.write(b"data: [DONE]\n\n")
            else:
                await resp.write(_chunk({"content": "<oral>Working on long report. "}))
                await asyncio.sleep(1.5)
            return resp

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_strata_chat)

        closed_hermes_url = f"http://127.0.0.1:{_unused_local_port()}"
        async with TestServer(app) as strata_srv:
            strata_url = str(strata_srv.make_url("")).rstrip("/")

            bridge = HermesSessionBridge(
                hermes_url=closed_hermes_url,
                strata_url=strata_url,
                use_strata_persona=False,
                allow_strata_fallback=True,
                soul_path=soul_path,
                timeout_s=2.0,
            )
            bridge2 = HermesSessionBridge(
                strata_url=strata_url,
                use_strata_persona=True,
                soul_path=soul_path,
                timeout_s=2.0,
            )
            bridge3 = HermesSessionBridge(
                hermes_url=closed_hermes_url,
                allow_strata_fallback=False,
                timeout_s=1.0,
            )
            try:
                # 1. Auto-fallback when Hermes is unreachable + SOUL.md + ear affect hint.
                bridge.set_ear_affect_hint("empathetic")
                events = [ev async for ev in bridge.stream_turn("How is GPU 1?", thinking=True)]

                assert len(captured_requests) == 1
                sys_prompt = captured_requests[0]["messages"][0]["content"]
                user_prompt = captured_requests[0]["messages"][1]["content"]
                assert "Hermes Agent, concise and direct." in sys_prompt
                assert "[Vocal affect clue: empathetic]" in sys_prompt
                assert "[Vocal affect clue: empathetic]" in user_prompt

                assert any(isinstance(e, PrefaceCue) and "GPU status" in e.text for e in events)
                assert any(isinstance(e, ThinkTraceEvent) and "Verifying device 1" in e.text for e in events)
                assert any(isinstance(e, ArtifactReadyEvent) and e.content == "gpu = 1" for e in events)
                assert any(
                    isinstance(e, TextDeltaEvent) and e.tone == "empathetic" and "I hear you." in e.text
                    for e in events
                )
                stats = [e for e in events if isinstance(e, TurnStatsEvent)]
                assert len(stats) == 1 and stats[0].mode == "strata_persona"
                assert isinstance(events[-1], TurnDoneEvent) and events[-1].status == "completed"

                # 2. Direct Strata persona mode with mid-turn steer restart.
                events_steer = []
                steered = False
                async for ev in bridge2.stream_turn("Scan GPUs", thinking=False):
                    events_steer.append(ev)
                    if isinstance(ev, TextDeltaEvent) and not steered:
                        steered = True
                        assert await bridge2.steer_active_run("GPU 1 only") is True
                assert len(captured_requests) == 3
                assert "GPU 1 only" in captured_requests[-1]["messages"][0]["content"]
                assert any(
                    isinstance(e, TextDeltaEvent) and "Switched to GPU one only." in e.text
                    for e in events_steer
                )
                assert isinstance(events_steer[-1], TurnDoneEvent) and events_steer[-1].status == "completed"

                # 3. Direct Strata persona mode stop_active_run().
                events_stop = []
                stopped = False
                async for ev in bridge2.stream_turn("Long report", thinking=False):
                    events_stop.append(ev)
                    if isinstance(ev, TextDeltaEvent) and not stopped:
                        stopped = True
                        assert await bridge2.stop_active_run() is True
                assert isinstance(events_stop[-1], TurnDoneEvent) and events_stop[-1].status == "cancelled"

                # 4. Error emission when fallback disabled and Hermes unreachable.
                events_err = [ev async for ev in bridge3.stream_turn("ping")]
                assert any(isinstance(e, TurnErrorEvent) and e.code == "hermes_unavailable" for e in events_err)
                assert isinstance(events_err[-1], TurnDoneEvent) and events_err[-1].status == "failed"
            finally:
                await bridge.close()
                await bridge2.close()
                await bridge3.close()

    asyncio.run(_run())

    # 4. Control socket probe against temporary AF_UNIX socket.
    sock_path = tmp_path / "gateway.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)

    def _serve_one() -> None:
        with suppress(OSError):
            conn, _ = srv.accept()
            with conn:
                conn.recv(1024)
                conn.sendall(b'{"protocol":1,"kind":"gateway","pid":1234}\n')

    t = threading.Thread(target=_serve_one, daemon=True)
    t.start()
    try:
        probe_bridge = HermesSessionBridge(hermes_home=tmp_path)
        ident = probe_bridge.probe_control_socket(timeout_s=1.0)
        assert ident == {"protocol": 1, "kind": "gateway", "pid": 1234}
    finally:
        srv.close()
        t.join(timeout=1.0)
