"""Tests for the ACP agent backend: model parsing, the MCP tool bridge, and the client loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from acp.schema import PermissionOption, ToolCallUpdate
from agents.tool import FunctionTool
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from strix.config import acp as acp_config
from strix.config import codex
from strix.core.acp_backend.bridge import ToolBridge, bridge_tools
from strix.core.acp_backend.runner import (
    AcpBackendError,
    _drive,
    _StrixAcpClient,
    pick_model_value,
    run_acp_root,
)
from strix.interface import utils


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
        name="claude", command=(sys.executable, str(FAKE_AGENT), str(out)), model="sonnet"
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
