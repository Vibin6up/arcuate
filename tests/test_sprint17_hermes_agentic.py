"""CPU tests for Sprint 17: Cognitive Router, LocalHermesToolRunner, Approval & Voice API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
import uuid

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from arcuate.cognitive_router import LocalHermesToolRunner, VALID_EFFORT_MODES, route_turn
from arcuate.live_server import MockTurnEars, _resolve_approval_if_pending, _SessionState, create_app
from arcuate.pre_ignite import PreIgniteController


def test_route_turn_classification_and_subms_latency() -> None:
    """Cognitive router separates greetings, deep reasoning, and tool actions in < 5 ms."""
    assert VALID_EFFORT_MODES == ("auto", "fast", "deep", "agentic")

    d_greet = route_turn("Hey!")
    assert d_greet.effort == "fast"
    assert d_greet.enable_thinking is False
    assert d_greet.use_tools is False
    assert d_greet.router_ms < 5.0

    d_deep = route_turn("Why does the virtual prefix decouple identity from prosody step by step?")
    assert d_deep.effort == "deep"
    assert d_deep.enable_thinking is True
    assert d_deep.use_tools is False

    d_tools = route_turn("Can you check git status and read the file arcuate/live_server.py?")
    assert d_tools.effort == "agentic"
    assert d_tools.use_tools is True

    d_override = route_turn("Hi", force_mode="deep")
    assert d_override.effort == "deep"
    assert d_override.enable_thinking is True


def test_local_hermes_tool_runner_sandbox_and_mocked_loop(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """ToolRunner enforces workspace/secret boundaries, saves memory, and runs approval loop."""
    (tmp_path / "notes.txt").write_text("line one\nline two\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_KEY=do_not_read\n", encoding="utf-8")
    mem_path = tmp_path / "memories" / "MEMORY.md"

    runner = LocalHermesToolRunner(
        workspace_root=tmp_path,
        strata_url="http://127.0.0.1:59999",
        memory_path=mem_path,
    )

    ls_txt, ls_art = runner.execute_tool("list_workspace_files", {"path": "."})
    assert "notes.txt" in ls_txt
    assert ls_art is not None

    rd_txt, _ = runner.execute_tool("read_workspace_file", {"path": "notes.txt", "start_line": 1, "end_line": 5})
    assert "line one" in rd_txt

    sec_txt, _ = runner.execute_tool("read_workspace_file", {"path": ".env"})
    assert "Refusing access" in sec_txt or "failed" in sec_txt
    trav_txt, _ = runner.execute_tool("read_workspace_file", {"path": "../etc/passwd"})
    assert "not allowed" in trav_txt or "failed" in trav_txt

    save_txt, _ = runner.execute_tool("save_memory_note", {"note": "User prefers concise answers."})
    assert "Saved memory note" in save_txt
    assert "User prefers concise answers." in mem_path.read_text(encoding="utf-8")
    cred_refusal, _ = runner.execute_tool("save_memory_note", {"note": "api_key=12345"})
    assert "Refused" in cred_refusal

    assert runner.requires_approval("run_safe_command", {"command": "git status"}) is False
    assert runner.requires_approval("run_safe_command", {"command": "rm -rf build"}) is True

    # Mock OpenAI tool_calls loop against runner.run_turn without hitting network.
    calls: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_post(url: str, json: dict[str, Any], timeout: int = 30) -> _FakeResp:
        del url, timeout
        calls.append(json)
        if len(calls) == 1:
            return _FakeResp(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "tc_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_workspace_file",
                                            "arguments": '{"path": "notes.txt"}',
                                        },
                                    },
                                    {
                                        "id": "tc_2",
                                        "type": "function",
                                        "function": {
                                            "name": "run_safe_command",
                                            "arguments": '{"command": "rm -f tmp.txt"}',
                                        },
                                    },
                                ],
                            }
                        }
                    ]
                }
            )
        return _FakeResp({"choices": [{"message": {"role": "assistant", "content": "Checked notes and skipped removal."}}]})

    import arcuate.cognitive_router as cr_mod

    monkeypatch.setattr(cr_mod.requests, "post", _fake_post)

    statuses: list[tuple[str, str]] = []
    artifacts: list[dict[str, Any]] = []
    approvals: list[tuple[str, str]] = []
    out = runner.run_turn(
        user_text="Read notes and remove tmp",
        system_prompt="Be concise.",
        on_tool_status=lambda name, ph, _p: statuses.append((name, ph)),
        on_artifact=artifacts.append,
        approval_resolver=lambda t, cmd: (approvals.append((t, cmd)) or False),
    )
    assert "Checked notes" in out
    assert ("read_workspace_file", "started") in statuses
    assert ("run_safe_command", "rm -f tmp.txt") in approvals
    assert len(artifacts) == 1


def test_ws_effort_approval_and_voices_rest_endpoints() -> None:
    """Exercise /api/voices/*, WS set_effort_mode, routing_decision, and spoken approval."""
    import threading

    async def _run() -> None:
        app = create_app(
            mock=True,
            shm_name=f"arcuate_s17_{uuid.uuid4().hex[:8]}",
            tap_ring_name=f"arcuate_s17_tap_{uuid.uuid4().hex[:8]}",
            mock_chunk_delay_s=0.002,
            mock_frame_pace_s=0.001,
        )
        # Unit check _resolve_approval_if_pending
        dummy_sess = _SessionState(ws=None, turn_ears=MockTurnEars(), pre_ignite=PreIgniteController(MockTurnEars(), None))  # type: ignore[arg-type]
        ev_yes = threading.Event()
        dummy_sess.pending_approval_event = ev_yes
        assert _resolve_approval_if_pending(dummy_sess, "Yes please go ahead") is True
        assert dummy_sess.pending_approval_result is True
        assert ev_yes.is_set()

        ev_no = threading.Event()
        dummy_sess.pending_approval_event = ev_no
        dummy_sess.pending_approval_result = None
        assert _resolve_approval_if_pending(dummy_sess, "No, cancel that") is False
        assert dummy_sess.pending_approval_result is False
        assert ev_no.is_set()

        async with TestClient(TestServer(app)) as client:
            r_list = await client.get("/api/voices")
            assert r_list.status == 200
            vdata = await r_list.json()
            assert len(vdata["voices"]) >= 8

            r_sel = await client.post(
                "/api/voices/select",
                json={"voice_id": "aria_warm_female", "engine_mode": "qwen3_custom_voice"},
            )
            assert r_sel.status == 200
            sdata = await r_sel.json()
            assert sdata["voice_id"] == "aria_warm_female"

            # Clone custom voice via PCM payload (1.0 s voiced audio >= 0.6 s requirement) then delete it.
            t = np.arange(16000, dtype=np.float32) / 16000.0
            pcm = (0.25 * np.sin(2.0 * np.pi * 165.0 * t)).astype("<f4")
            import base64

            r_clone = await client.post(
                "/api/voices/clone",
                json={
                    "name": "Test Custom Studio",
                    "sample_rate": 16000,
                    "pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii"),
                },
            )
            assert r_clone.status == 200
            cdata = await r_clone.json()
            cid = cdata["voice"]["voice_id"]
            assert cid.startswith("test_custom_studio")

            r_del = await client.delete(f"/api/voices/{cid}")
            assert r_del.status == 200

            async with client.ws_connect("/ws") as ws:
                hello = await ws.receive_json()
                assert hello["type"] == "hello"
                assert "effort_mode" in hello

                await ws.send_json({"type": "set_effort_mode", "mode": "deep"})
                eff_ack = await ws.receive_json()
                assert eff_ack == {"type": "effort_mode", "mode": "deep"}

                await ws.send_json({"type": "text_turn", "text": "Hi there"})
                saw_route = False
                for _ in range(80):
                    msg = await asyncio.wait_for(ws.receive(), timeout=3.0)
                    if msg.type == 1:
                        ev = json.loads(msg.data)
                        if ev["type"] == "routing_decision":
                            assert ev["effort"] == "deep"
                            saw_route = True
                        elif ev["type"] == "turn_done":
                            break
                assert saw_route is True

    asyncio.run(_run())
