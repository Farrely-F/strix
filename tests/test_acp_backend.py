"""Tests for the ACP agent backend: model parsing, the MCP tool bridge, and the client loop."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from acp import RequestError
from acp.schema import (
    AgentMessageChunk,
    ContentToolCallContent,
    PermissionOption,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)
from agents.tool import FunctionTool
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

import strix.config
from strix.config import acp as acp_config
from strix.config import codex
from strix.config.settings import ActionApprovalSettings
from strix.core import action_approvals
from strix.core import runner as core_runner
from strix.core.acp_backend import runner as runner_module
from strix.core.acp_backend.bridge import ToolBridge, bridge_tools
from strix.core.acp_backend.runner import (
    AcpBackendError,
    _drive,
    _StrixAcpClient,
    pick_model_value,
    run_acp_root,
)
from strix.core.agents import AgentCoordinator
from strix.interface import cli_args, utils
from strix.interface.tui.live_view import TuiLiveView
from strix.report import dedupe


FAKE_AGENT = Path(__file__).with_name("acp_fake_agent.py")


def test_acp_agent_name_parses_prefix() -> None:
    assert acp_config.acp_agent_name("acp/claude") == "claude"
    assert acp_config.acp_agent_name("ACP/OpenCode/some-model") == "opencode"
    assert acp_config.acp_agent_name("chatgpt/gpt-5") is None
    assert acp_config.acp_agent_name("acp/") is None
    assert acp_config.acp_agent_name(None) is None


def test_resolve_agent_override_and_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_ACP_COMMAND", "my-agent --acp")
    spec = acp_config.resolve_agent("acp/claude/sonnet")
    assert spec.command == ("my-agent", "--acp")
    assert spec.model == "sonnet"
    monkeypatch.delenv("STRIX_ACP_COMMAND")
    with pytest.raises(acp_config.AcpConfigError):
        acp_config.resolve_agent("acp/nope")


def test_auth_mode_is_subscription_for_acp() -> None:
    assert codex.auth_mode("acp/claude") == "subscription"
    assert codex.auth_mode("openrouter/x/y") == "api_key"


class _FakeSandbox:
    def __init__(self) -> None:
        self.commands: list[tuple[Any, ...]] = []

    async def exec(self, *command: str, **_kw: Any) -> SimpleNamespace:
        self.commands.append(command)
        return SimpleNamespace(stdout=b"hi\n", stderr=b"", exit_code=0)


def _tool(name: str, ctx_log: list[dict[str, Any]]) -> FunctionTool:
    async def invoke(ctx: Any, raw: str) -> str:
        ctx_log.append({"ctx": ctx.context, "raw": raw})
        if name == "finish_scan":
            ctx.context["coordinator"].statuses[ctx.context["agent_id"]] = "completed"
        return f"{name} ok"

    return FunctionTool(
        name=name,
        description=f"test {name}",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke_tool=invoke,
    )


def test_bridge_tools_drops_agent_graph_tools() -> None:
    log: list[dict[str, Any]] = []
    tools = [_tool("create_agent", log), _tool("create_note", log), object()]
    assert [t.name for t in bridge_tools(tools)] == ["create_note"]


async def test_bridge_serves_tools_over_authenticated_mcp() -> None:
    log: list[dict[str, Any]] = []
    sandbox = _FakeSandbox()
    bridge = ToolBridge(
        tools=[_tool("create_note", log)], context={"agent_id": "r"}, sandbox_session=sandbox
    )
    url = await bridge.start()
    try:
        async with (
            streamablehttp_client(url, headers={"Authorization": f"Bearer {bridge.token}"}) as (
                read,
                write,
                _,
            ),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == {"exec_command", "create_note"}
            res = await session.call_tool("create_note", {"x": 1})
            assert res.content[0].text == "create_note ok"  # type: ignore[union-attr]
            assert json.loads(log[0]["raw"]) == {"x": 1}
            res = await session.call_tool("exec_command", {"cmd": "id", "workdir": "/workspace"})
            assert "hi" in res.content[0].text  # type: ignore[union-attr]
            assert "[exit code 0]" in res.content[0].text  # type: ignore[union-attr]
        assert sandbox.commands[0][:2] == ("bash", "-lc")
        assert sandbox.commands[0][2] == "cd /workspace && id"

        async with httpx.AsyncClient() as client:
            denied = await client.post(url, json={})
            assert denied.status_code == 401
    finally:
        await bridge.stop()


async def test_run_acp_root_drives_agent_until_finish(tmp_path: Path) -> None:
    log: list[dict[str, Any]] = []
    sandbox = _FakeSandbox()
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    context = {"agent_id": "root", "coordinator": coordinator}
    out = tmp_path / "report.json"
    spec = acp_config.AcpAgentSpec(
        name="claude",
        command=(sys.executable, str(FAKE_AGENT), str(out)),
        model="sonnet",
        isolated=True,
    )
    await run_acp_root(
        spec=spec,
        instructions="SYSTEM PROMPT",
        task="scan it",
        agent_tools=[_tool("finish_scan", log), _tool("create_agent", log)],
        context=context,
        coordinator=coordinator,  # type: ignore[arg-type]
        root_id="root",
        sandbox_session=sandbox,
    )
    report = json.loads(out.read_text())
    assert report["tools"] == ["exec_command", "finish_scan"]
    assert "[exit code 0]" in report["exec"]
    assert coordinator.statuses["root"] == "completed"
    options = report["meta"]["claudeCode"]["options"]
    assert options["tools"] == []
    assert "Bash" in options["disallowedTools"]
    assert options["settingSources"] == []
    assert options["model"] == "sonnet"
    assert report["meta"]["systemPrompt"] == "SYSTEM PROMPT"


def _perm_call(meta: dict[str, Any] | None, title: str = "strix: exec_command") -> Any:
    return ToolCallUpdate(tool_call_id="t", title=title, **({"_meta": meta} if meta else {}))


async def test_permission_requires_exact_strix_tool_identity() -> None:
    client = _StrixAcpClient(root_id="r", tool_names=["exec_command"])
    options = [
        PermissionOption(option_id="y", name="Allow", kind="allow_once"),
        PermissionOption(option_id="n", name="Reject", kind="reject_once"),
    ]

    async def decide(meta: dict[str, Any] | None, title: str = "strix: exec_command") -> str:
        resp = await client.request_permission("s", _perm_call(meta, title), options)
        return getattr(resp.outcome, "option_id", "cancelled")

    assert await decide({"claudeCode": {"toolName": "mcp__strix__exec_command"}}) == "y"
    # A built-in whose title mentions strix, or an unknown/other-server tool, is refused.
    assert await decide({"claudeCode": {"toolName": "Bash"}}, "echo strix") == "n"
    assert await decide({"claudeCode": {"toolName": "mcp__other__exec_command"}}) == "n"
    assert await decide({"claudeCode": {"toolName": "mcp__strix__not_a_tool"}}) == "n"
    assert await decide(None, "strix: exec_command") == "n"


async def test_non_claude_agents_need_explicit_host_tools_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STRIX_ACP_ALLOW_HOST_TOOLS", raising=False)
    spec = acp_config.AcpAgentSpec(name="opencode", command=("true",))
    with pytest.raises(AcpBackendError, match="STRIX_ACP_ALLOW_HOST_TOOLS"):
        await run_acp_root(
            spec=spec,
            instructions="",
            task="",
            agent_tools=[],
            context={},
            coordinator=SimpleNamespace(),  # type: ignore[arg-type]
            root_id="r",
            sandbox_session=None,
        )


_MODEL_OPTS: list[dict[str, Any]] = [
    {"id": "mode", "category": "mode", "type": "select", "options": [{"value": "build"}]},
    {
        "id": "model",
        "category": "model",
        "type": "select",
        "options": [
            {"value": "anthropic/claude-sonnet-5-5", "name": "Claude Sonnet 5.5"},
            {"value": "openai/gpt-6.1", "name": "GPT 6.1"},
            {
                "group": "g",
                "name": "Grouped",
                "options": [{"value": "opencode-go/muse-ember-1.1", "name": "Muse Ember"}],
            },
        ],
    },
]


def test_pick_model_value_matches_exact_name_suffix_and_group() -> None:
    assert pick_model_value(_MODEL_OPTS, "openai/gpt-6.1") == ("model", "openai/gpt-6.1")
    assert pick_model_value(_MODEL_OPTS, "gpt 6.1") == ("model", "openai/gpt-6.1")
    assert pick_model_value(_MODEL_OPTS, "claude-sonnet-5-5")[1] == "anthropic/claude-sonnet-5-5"
    assert pick_model_value(_MODEL_OPTS, "muse")[1] == "opencode-go/muse-ember-1.1"


def test_pick_model_value_errors() -> None:
    with pytest.raises(AcpBackendError, match="no model matching"):
        pick_model_value(_MODEL_OPTS, "nope")
    with pytest.raises(AcpBackendError, match="ambiguous"):
        pick_model_value(_MODEL_OPTS, "/")
    with pytest.raises(AcpBackendError, match="does not offer model selection"):
        pick_model_value([_MODEL_OPTS[0]], "x")


def test_subscription_label_names_the_acp_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        utils,
        "load_settings",
        lambda: SimpleNamespace(llm=SimpleNamespace(model="acp/claude/sonnet")),
    )
    assert utils.subscription_label() == "ACP agent (claude)"
    monkeypatch.setattr(
        utils, "load_settings", lambda: SimpleNamespace(llm=SimpleNamespace(model="chatgpt/gpt-5"))
    )
    assert utils.subscription_label() == "ChatGPT subscription"


class _FakeConn:
    """Stands in for the ACP connection: first turn is cut short by a denied host tool."""

    def __init__(self, client: Any, coordinator: Any, deny_turns: int) -> None:
        self.client = client
        self.coordinator = coordinator
        self.deny_turns = deny_turns
        self.prompts: list[str] = []

    async def initialize(self, **_kw: Any) -> Any:
        return SimpleNamespace(agent_info=SimpleNamespace(name="fake"))

    async def new_session(self, **_kw: Any) -> Any:
        return SimpleNamespace(session_id="s1", model_dump=lambda **_k: {})

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:  # noqa: ARG002
        self.prompts.append(prompt[0].text)
        if self.deny_turns > 0:
            self.deny_turns -= 1
            self.client.denied.append("ls -la /workspace")
            return SimpleNamespace(stop_reason="cancelled")
        self.coordinator.statuses["root"] = "completed"
        return SimpleNamespace(stop_reason="end_turn")

    async def cancel(self, **_kw: Any) -> None:
        pass


async def _drive_fake(deny_turns: int) -> _FakeConn:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _FakeConn(client, coordinator, deny_turns)
    await _drive(
        conn,
        client,
        spec=acp_config.AcpAgentSpec(name="opencode", command=("x",)),
        instructions="",
        task="scan",
        bridge_url="http://127.0.0.1:1/mcp/",
        bridge_token="t",  # noqa: S106
        cwd="/tmp",  # noqa: S108
        coordinator=coordinator,  # type: ignore[arg-type]
        root_id="root",
    )
    return conn


async def test_denied_host_tool_continues_the_scan_instead_of_aborting() -> None:
    conn = await _drive_fake(deny_turns=2)
    assert len(conn.prompts) == 3
    assert "was denied" in conn.prompts[1]
    assert "exec_command" in conn.prompts[1]


async def test_endless_host_tool_attempts_abort_the_scan() -> None:
    with pytest.raises(AcpBackendError, match="kept trying"):
        await _drive_fake(deny_turns=999)


def _text(text: str) -> ContentToolCallContent:
    return ContentToolCallContent(type="content", content=TextContentBlock(type="text", text=text))


async def test_session_updates_populate_the_tui_live_view() -> None:
    view = TuiLiveView()
    activity: list[tuple[int, str]] = []
    client = _StrixAcpClient(
        root_id="root",
        tool_names=["exec_command"],
        event_sink=view.ingest_sdk_event,
        on_activity=lambda count, tool: activity.append((count, tool)),
    )

    async def send(update: Any) -> None:
        await client.session_update("s", update)

    await send(AgentMessageChunk(content=TextContentBlock(type="text", text="Looking ")))
    await send(AgentMessageChunk(content=TextContentBlock(type="text", text="around.")))
    # Claude: the title names the bridge tool; the arguments arrive in a later update.
    await send(ToolCallStart(tool_call_id="c1", title="strix: exec_command", status="pending"))
    await send(ToolCallProgress(tool_call_id="c1", status="in_progress", raw_input={"cmd": "id"}))
    tool = view.events[-1]["data"]
    assert (tool["tool_name"], tool["args"], tool["status"]) == (
        "exec_command",
        {"cmd": "id"},
        "running",
    )
    await send(
        ToolCallProgress(
            tool_call_id="c1", status="completed", content=[_text("uid=0\n[exit code 0]")]
        )
    )
    # opencode: an ``execute`` code tool that ran one bridge tool, and a failed host tool.
    await send(ToolCallStart(tool_call_id="c2", title="execute", status="pending", raw_input={}))
    await send(
        ToolCallProgress(
            tool_call_id="c2",
            status="in_progress",
            title="execute",
            raw_input={"code": "return await tools.strix.exec_command({ cmd: 'ls' });"},
        )
    )
    assert view.events[-1]["data"]["args"] == {
        "code": "return await tools.strix.exec_command({ cmd: 'ls' });"
    }
    await send(
        ToolCallProgress(
            tool_call_id="c2",
            status="completed",
            content=[_text("a\n[exit code 0]")],
            raw_output={
                "metadata": {"toolCalls": [{"tool": "strix.exec_command", "input": {"cmd": "ls"}}]}
            },
        )
    )
    await send(
        ToolCallStart(
            tool_call_id="c3", title="bash", status="pending", raw_input={"command": "ls /"}
        )
    )
    await send(ToolCallProgress(tool_call_id="c3", status="failed", content=[_text("denied")]))
    # A late update for a finished call changes nothing.
    await send(ToolCallProgress(tool_call_id="c3", status="in_progress", raw_input={"x": 1}))
    await send(AgentMessageChunk(content=TextContentBlock(type="text", text="Done.")))
    client.flush()

    shown = [
        (e["type"], e["data"].get("content") or e["data"].get("tool_name"), e["data"].get("status"))
        for e in view.events
    ]
    assert shown == [
        ("chat", "Looking around.", None),
        ("tool", "exec_command", "completed"),
        ("tool", "exec_command", "completed"),
        ("tool", "bash", "failed"),
        ("chat", "Done.", None),
    ]
    first, second, failed = (view.events[i]["data"] for i in (1, 2, 3))
    assert first["result"] == "uid=0\n[exit code 0]"
    assert second["args"] == {"cmd": "ls"}
    assert failed["args"] == {"command": "ls /"}
    assert failed["result"]["error"] == "denied"
    assert all(not e["data"].get("metadata", {}).get("streaming") for e in view.events)
    assert activity == [(1, "exec_command"), (2, "execute"), (3, "bash")]


async def test_custom_command_is_not_trusted_as_isolated_claude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("STRIX_ACP_ALLOW_HOST_TOOLS", raising=False)
    monkeypatch.setenv("STRIX_ACP_COMMAND", "some-agent --acp")
    spec = acp_config.resolve_agent("acp/claude")
    assert not spec.isolated
    with pytest.raises(AcpBackendError, match="STRIX_ACP_ALLOW_HOST_TOOLS"):
        await run_acp_root(
            spec=spec,
            instructions="",
            task="",
            agent_tools=[],
            context={},
            coordinator=SimpleNamespace(),  # type: ignore[arg-type]
            root_id="r",
            sandbox_session=None,
        )


async def test_stopping_the_root_cancels_the_running_turn() -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    cancelled = asyncio.Event()

    class _Conn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:  # noqa: ARG002
            self.prompts.append(prompt[0].text)
            coordinator.statuses["root"] = "stopped"  # e.g. Esc in the TUI mid-turn
            await asyncio.wait_for(cancelled.wait(), timeout=5)
            return SimpleNamespace(stop_reason="cancelled")

        async def cancel(self, **_kw: Any) -> None:
            cancelled.set()

    conn = _Conn(client, coordinator, 0)
    await _drive(
        conn,
        client,
        spec=acp_config.AcpAgentSpec(name="opencode", command=("x",)),
        instructions="",
        task="scan",
        bridge_url="http://127.0.0.1:1/mcp/",
        bridge_token="t",  # noqa: S106
        cwd="/tmp",  # noqa: S108
        coordinator=coordinator,  # type: ignore[arg-type]
        root_id="root",
    )
    assert cancelled.is_set()
    assert len(conn.prompts) == 1


async def test_acp_model_is_never_used_for_dedupe(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = SimpleNamespace(
        dedupe=SimpleNamespace(model=None), llm=SimpleNamespace(model="acp/opencode/x")
    )
    monkeypatch.setattr(dedupe, "load_settings", lambda: settings)

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("an acp/ model reached the provider")

    monkeypatch.setattr(dedupe, "resolve_dedupe_model", boom)
    result = await dedupe.check_duplicate({"title": "a"}, [{"id": "1", "title": "b"}])
    assert result["is_duplicate"] is False
    assert "acp/" in result["reason"]


async def test_acp_model_is_never_used_as_the_approval_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace(llm=SimpleNamespace(model="acp/claude"))
    monkeypatch.setattr(action_approvals, "load_settings", lambda: settings)
    judge = action_approvals.LlmJudge(ActionApprovalSettings(), default_model="acp/claude")
    with pytest.raises(ValueError, match="STRIX_ACTION_APPROVAL_MODEL") as caught:
        await judge.evaluate({"tool": "exec_command", "arguments": {"cmd": "id"}})
    # Not retried: there is no model to come back.
    assert action_approvals._permanent_judge_error(caught.value)


@pytest.mark.parametrize(
    ("outcome", "status", "error"),
    [
        ("raise", "failed", "ended the scan early"),
        ("no_finish", "failed", "without calling the finish tool"),
        ("finish", "completed", None),
    ],
)
async def test_acp_outcome_lands_on_the_root_status(
    monkeypatch: pytest.MonkeyPatch, outcome: str, status: str, error: str | None
) -> None:
    coordinator = AgentCoordinator()
    await coordinator.register("root", "Root Agent", None)

    async def fake_run(*, coordinator: AgentCoordinator, root_id: str, **_kw: Any) -> None:
        if outcome == "raise":
            raise AcpBackendError("The ACP agent ended the scan early (cancelled).")
        if outcome == "finish":
            await coordinator.set_status(root_id, "completed")

    monkeypatch.setattr("strix.core.acp_backend.runner.run_acp_root", fake_run)
    if outcome == "raise":
        with pytest.raises(AcpBackendError):
            await core_runner._run_acp_root_tracked(coordinator=coordinator, root_id="root")
    else:
        await core_runner._run_acp_root_tracked(coordinator=coordinator, root_id="root")
    _parents, statuses, _names, errors = await coordinator.graph_snapshot()
    assert statuses["root"] == status
    assert (error in errors.get("root", "")) if error else "root" not in errors
    # Nothing will read a message to the finished root, so it is refused, not lost.
    assert not await coordinator.send("root", {"from": "user", "content": "more?"})


class _FlakyConn(_FakeConn):
    """Fails the first ``failures`` prompts with the given error, then finishes the scan."""

    def __init__(self, client: Any, coordinator: Any, failures: int, message: str) -> None:
        super().__init__(client, coordinator, deny_turns=0)
        self.failures = failures
        self.message = message

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        if self.failures > 0:
            self.failures -= 1
            self.prompts.append(prompt[0].text)
            raise RequestError(-32603, self.message)
        return await super().prompt(session_id=session_id, prompt=prompt)


async def _drive_flaky(failures: int, message: str) -> _FlakyConn:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _FlakyConn(client, coordinator, failures, message)
    await _drive(
        conn,
        client,
        spec=acp_config.AcpAgentSpec(name="opencode", command=("x",)),
        instructions="",
        task="scan",
        bridge_url="http://127.0.0.1:1/mcp/",
        bridge_token="t",  # noqa: S106
        cwd="/tmp",  # noqa: S108
        coordinator=coordinator,  # type: ignore[arg-type]
        root_id="root",
    )
    return conn


async def test_transient_agent_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "TRANSIENT_RETRY_BASE_SECONDS", 0.0)
    conn = await _drive_flaky(2, "Internal error: Internal service failure")
    assert len(conn.prompts) == 3
    assert "temporary service error" in conn.prompts[1]


async def test_permanent_agent_error_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "TRANSIENT_RETRY_BASE_SECONDS", 0.0)
    with pytest.raises(AcpBackendError, match="Free usage limit reached") as caught:
        await _drive_flaky(1, "Internal error: Free usage limit reached")
    assert "pick another model" in str(caught.value)


async def test_transient_errors_give_up_after_the_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "TRANSIENT_RETRY_BASE_SECONDS", 0.0)
    with pytest.raises(AcpBackendError, match=r"kept failing.*service failure"):
        await _drive_flaky(99, "Internal service failure")


# --- Failure handling: agent errors, crashes, stalls, stop reasons, user messages ---


async def _drive_conn(conn: Any, coordinator: Any, client: Any, name: str = "opencode") -> None:
    await _drive(
        conn,
        client,
        spec=acp_config.AcpAgentSpec(name=name, command=("x",)),
        instructions="",
        task="scan",
        bridge_url="http://127.0.0.1:1/mcp/",
        bridge_token="t",  # noqa: S106
        cwd="/tmp",  # noqa: S108
        coordinator=coordinator,
        root_id="root",
    )


class _ScriptConn(_FakeConn):
    """Answers each prompt with the next stop reason; finishes the scan when they run out."""

    def __init__(self, client: Any, coordinator: Any, stops: list[str]) -> None:
        super().__init__(client, coordinator, deny_turns=0)
        self.stops = list(stops)

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        if self.stops:
            self.prompts.append(prompt[0].text)
            return SimpleNamespace(stop_reason=self.stops.pop(0))
        return await super().prompt(session_id=session_id, prompt=prompt)


async def test_turn_caps_continue_the_scan_with_their_own_prompt() -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _ScriptConn(client, coordinator, ["max_tokens", "max_turn_requests", "max_tokens"])
    await _drive_conn(conn, coordinator, client)
    assert len(conn.prompts) == 4
    assert all("length limit" in p for p in conn.prompts[1:])
    assert coordinator.statuses["root"] == "completed"


async def test_refusal_still_ends_the_scan() -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    with pytest.raises(AcpBackendError, match="refusal"):
        await _drive_conn(_ScriptConn(client, coordinator, ["refusal"]), coordinator, client)


@pytest.mark.parametrize(
    ("agent", "message", "hint"),
    [
        ("opencode", "Authentication required: provider authentication required", "auth login"),
        ("claude", "Authentication required", "/login"),
    ],
)
async def test_prompt_time_auth_error_is_actionable(agent: str, message: str, hint: str) -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _FlakyConn(client, coordinator, 99, message)
    with pytest.raises(AcpBackendError, match="not signed in") as caught:
        await _drive_conn(conn, coordinator, client, name=agent)
    assert hint in str(caught.value)
    assert len(conn.prompts) == 1  # not retried


async def test_session_auth_error_code_is_actionable() -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])

    class _Conn(_FakeConn):
        async def new_session(self, **_kw: Any) -> Any:
            raise RequestError(-32000, "Authentication required")

    with pytest.raises(AcpBackendError, match="auth login"):
        await _drive_conn(_Conn(client, coordinator, 0), coordinator, client)


async def test_stop_during_retry_backoff_ends_promptly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "TRANSIENT_RETRY_BASE_SECONDS", 120.0)
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])

    class _Conn(_FakeConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:  # noqa: ARG002
            self.prompts.append(prompt[0].text)
            coordinator.statuses["root"] = "stopped"
            raise RequestError(-32603, "Internal service failure")

    conn = _Conn(client, coordinator, 0)
    await asyncio.wait_for(_drive_conn(conn, coordinator, client), timeout=10)
    assert len(conn.prompts) == 1


class _HangingConn(_FakeConn):
    """Its first turn never progresses; a cancel ends it unless ``ignore_cancel``."""

    def __init__(self, client: Any, coordinator: Any, *, ignore_cancel: bool = False) -> None:
        super().__init__(client, coordinator, deny_turns=0)
        self.ignore_cancel = ignore_cancel
        self.cancelled = asyncio.Event()

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        if not self.prompts:
            self.prompts.append(prompt[0].text)
            await self.cancelled.wait()
            if self.ignore_cancel:
                await asyncio.Event().wait()
            return SimpleNamespace(stop_reason="cancelled")
        return await super().prompt(session_id=session_id, prompt=prompt)

    async def cancel(self, **_kw: Any) -> None:
        self.cancelled.set()


async def test_stalled_turn_is_cancelled_and_nudged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "TURN_IDLE_TIMEOUT_SECONDS", 0.0)
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _HangingConn(client, coordinator)
    await asyncio.wait_for(_drive_conn(conn, coordinator, client), timeout=10)
    assert "stalled" in conn.prompts[1]
    assert coordinator.statuses["root"] == "completed"


async def test_stalled_agent_that_ignores_cancel_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "TURN_IDLE_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(runner_module, "CANCEL_GRACE_SECONDS", 0.0)
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _HangingConn(client, coordinator, ignore_cancel=True)
    with pytest.raises(AcpBackendError, match="stopped responding"):
        await asyncio.wait_for(_drive_conn(conn, coordinator, client), timeout=10)


async def test_a_running_strix_tool_call_keeps_the_turn_alive() -> None:
    activity = runner_module.Activity()
    seen: list[float] = []

    class _SlowSandbox(_FakeSandbox):
        async def exec(self, *command: str, **kw: Any) -> SimpleNamespace:
            activity.last -= 10_000  # long ago, as during an hour-long command
            seen.append(activity.idle_for())
            return await super().exec(*command, **kw)

    bridge = ToolBridge(
        tools=[], context={"agent_id": "r"}, sandbox_session=_SlowSandbox(), activity=activity
    )
    assert "[exit code 0]" in await bridge.call("exec_command", {"cmd": "sleep 3600"})
    assert seen == [0.0]
    assert activity.busy == 0
    assert activity.idle_for() < 5


async def test_user_message_during_a_turn_is_delivered_as_the_next_prompt() -> None:
    coordinator = AgentCoordinator()
    await coordinator.register("root", "Root Agent", None)
    await coordinator.set_status("root", "running")
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])

    class _Conn(_HangingConn):
        async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
            if not self.prompts:
                assert await coordinator.send("root", {"from": "user", "content": "test /admin"})
                assert coordinator.statuses["root"] == "waiting"
            elif len(self.prompts) == 1:
                self.prompts.append(prompt[0].text)
                assert coordinator.statuses["root"] == "running"
                await coordinator.set_status("root", "completed")
                return SimpleNamespace(stop_reason="end_turn")
            return await super().prompt(session_id=session_id, prompt=prompt)

    conn = _Conn(client, coordinator)
    await asyncio.wait_for(_drive_conn(conn, coordinator, client), timeout=10)
    assert conn.cancelled.is_set()  # the running turn was cut short for the message
    assert "test /admin" in conn.prompts[1]
    assert coordinator.statuses["root"] == "completed"


def _fake_agent_spec(tmp_path: Path, mode: str) -> acp_config.AcpAgentSpec:
    return acp_config.AcpAgentSpec(
        name="claude",
        command=(sys.executable, str(FAKE_AGENT), str(tmp_path / "report.json")),
        env=(("FAKE_ACP_MODE", mode),),
        isolated=True,
    )


async def _run_fake_agent(spec: acp_config.AcpAgentSpec) -> SimpleNamespace:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    await asyncio.wait_for(
        run_acp_root(
            spec=spec,
            instructions="",
            task="scan it",
            agent_tools=[_tool("finish_scan", [])],
            context={"agent_id": "root", "coordinator": coordinator},
            coordinator=coordinator,  # type: ignore[arg-type]
            root_id="root",
            sandbox_session=_FakeSandbox(),
        ),
        timeout=60,
    )
    return coordinator


async def test_agent_writing_lots_to_stderr_does_not_freeze(tmp_path: Path) -> None:
    coordinator = await _run_fake_agent(_fake_agent_spec(tmp_path, "stderr_flood"))
    assert coordinator.statuses["root"] == "completed"


async def test_agent_crash_mid_scan_is_reported_with_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped: list[bool] = []
    real_stop = ToolBridge.stop

    async def stop(self: ToolBridge) -> None:
        stopped.append(True)
        await real_stop(self)

    monkeypatch.setattr(ToolBridge, "stop", stop)
    with pytest.raises(AcpBackendError, match="closed the connection") as caught:
        await _run_fake_agent(_fake_agent_spec(tmp_path, "die_on_prompt"))
    assert "exit code 3" in str(caught.value)
    assert "fatal: model crashed" in str(caught.value)
    assert stopped == [True]


async def test_unresponsive_agent_startup_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner_module, "STARTUP_TIMEOUT_SECONDS", 1.0)
    with pytest.raises(AcpBackendError, match="did not answer the ACP handshake within 1s"):
        await _run_fake_agent(_fake_agent_spec(tmp_path, "hang_init"))


class _RaisingSandbox:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def exec(self, *_command: str, **_kw: Any) -> Any:
        raise self.exc


@pytest.mark.parametrize(
    ("arguments", "sandbox", "expected"),
    [
        ("not a dict", _FakeSandbox(), "JSON object"),
        ({}, _FakeSandbox(), "non-empty `cmd`"),
        ({"cmd": "a\x00b"}, _RaisingSandbox(ValueError("embedded null byte")), "null byte"),
        ({"cmd": "id"}, _RaisingSandbox(RuntimeError("container gone")), "container gone"),
        ({"cmd": "id"}, _RaisingSandbox(TimeoutError()), "timed out after 120s"),
    ],
)
async def test_bridge_exec_failures_come_back_as_text(
    arguments: Any, sandbox: Any, expected: str
) -> None:
    bridge = ToolBridge(tools=[], context={"agent_id": "r"}, sandbox_session=sandbox)
    assert expected in await bridge.call("exec_command", arguments)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (True, 120.0),
        ("30", 30.0),
        ("soon", 120.0),
        (-5, 120.0),
        (float("nan"), 120.0),
        (9e9, 3600.0),
    ],
)
async def test_bridge_exec_timeout_is_sane(value: Any, seconds: float) -> None:
    timeouts: list[float] = []

    class _Sandbox(_FakeSandbox):
        async def exec(self, *command: str, **kw: Any) -> SimpleNamespace:
            timeouts.append(kw["timeout"])
            return await super().exec(*command, **kw)

    bridge = ToolBridge(tools=[], context={"agent_id": "r"}, sandbox_session=_Sandbox())
    await bridge.call("exec_command", {"cmd": "id", "timeout_seconds": value})
    assert timeouts == [seconds]


def test_opencode_host_tools_are_denied_in_its_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRIX_ACP_COMMAND", raising=False)
    monkeypatch.setattr(acp_config.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setenv(
        "OPENCODE_CONFIG_CONTENT",
        json.dumps(
            {"model": "x/y", "permissions": [{"action": "a", "resource": "*", "effect": "ask"}]}
        ),
    )
    spec = acp_config.resolve_agent("acp/opencode")
    assert not spec.isolated  # still behind STRIX_ACP_ALLOW_HOST_TOOLS
    config = json.loads(dict(spec.env)["OPENCODE_CONFIG_CONTENT"])
    assert config["model"] == "x/y"
    rules = config["permissions"]
    assert rules[0] == {"action": "a", "resource": "*", "effect": "ask"}
    denied = {r["action"] for r in rules[1:] if r["effect"] == "deny" and r["resource"] == "*"}
    assert {"shell", "read", "edit", "subagent", "task", "webfetch", "question"} <= denied
    # ``execute`` is how opencode runs MCP (Strix) tools; it must stay usable.
    assert "execute" not in denied
    assert "*" not in denied


async def test_turn_the_agent_cancels_itself_is_continued() -> None:
    # opencode ends the turn when its own config denies a tool, without asking Strix.
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    conn = _ScriptConn(client, coordinator, ["cancelled"])
    await _drive_conn(conn, coordinator, client)
    assert "cut short" in conn.prompts[1]
    assert coordinator.statuses["root"] == "completed"


async def test_endless_self_cancelled_turns_abort_the_scan() -> None:
    coordinator = SimpleNamespace(statuses={"root": "running"}, budget_stopped=False)
    client = _StrixAcpClient(root_id="root", tool_names=["exec_command"])
    with pytest.raises(AcpBackendError, match="turns ended early"):
        await _drive_conn(_ScriptConn(client, coordinator, ["cancelled"] * 99), coordinator, client)


def test_resume_with_an_acp_model_is_refused_before_the_run_is_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        strix.config, "load_settings", lambda: SimpleNamespace(llm=SimpleNamespace(model="acp/pi"))
    )

    def boom(_name: str) -> Path:
        raise AssertionError("the old run was looked up")

    monkeypatch.setattr(cli_args, "run_dir_for", boom)
    with pytest.raises(cli_args.ResumeError, match="not supported with acp/ models"):
        cli_args.load_resume_state(argparse.Namespace(resume="old_run"))
