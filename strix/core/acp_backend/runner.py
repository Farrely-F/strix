"""Run a scan's root agent on an ACP agent (Claude Code, opencode, pi).

Strix is the ACP client. It launches the agent as a subprocess, gives it the
rendered scan prompt and the scan task, and serves Strix's tools to it through
the local MCP bridge. The agent runs its own loop; the scan ends when it calls
the finish tool, which marks the root agent completed in the coordinator.

First slice: root agent only (no sub-agents), no ``--resume``, and no LLM cost
tracking, because the agent's loop and billing are its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import tempfile
from typing import TYPE_CHECKING, Any, cast

from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    FileSystemCapabilities,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    RequestPermissionResponse,
    TextContentBlock,
)

from strix.core.acp_backend.bridge import SERVER_NAME, ToolBridge, bridge_tools


if TYPE_CHECKING:
    from collections.abc import Sequence

    from acp.schema import PermissionOption, ToolCallUpdate

    from strix.config.acp import AcpAgentSpec
    from strix.core.agents import AgentCoordinator

logger = logging.getLogger(__name__)

UNSANDBOXED_ENV = "STRIX_ACP_ALLOW_HOST_TOOLS"

# How many times a root that stops without calling the finish tool is told to continue.
MAX_FINISH_NUDGES = 3

# How many turns a rejected host-tool request may cut short before the scan is abandoned.
MAX_DENIED_TURNS = 10

# The agent's own host tools are switched off at the adapter; this list is the
# belt to that braces, in case a future adapter ignores ``tools: []``.
_HOST_TOOLS = (
    "Bash",
    "BashOutput",
    "KillShell",
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "Task",
    "Agent",
    "TodoWrite",
    "SlashCommand",
    "Skill",
)


class _IgnoreUnhandledNotifications(logging.Filter):
    """Drop the SDK's error log for agent notifications Strix has no use for (quota/status...)."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "Unhandled error while handling notification" not in record.getMessage()


class AcpBackendError(RuntimeError):
    """The ACP agent could not be started or ended the scan abnormally."""


class _StrixAcpClient:
    """ACP client callbacks: log the agent's work, allow only Strix's tools."""

    def __init__(self, *, root_id: str, tool_names: Sequence[str] = ()) -> None:
        self._root_id = root_id
        self._allowed = frozenset(tool_names)
        self.denied: list[str] = []
        self._text: list[str] = []

    def on_connect(self, conn: Any) -> None:  # called by the SDK; nothing to keep
        pass

    async def request_permission(
        self,
        session_id: str,  # noqa: ARG002
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,  # noqa: ARG002
    ) -> RequestPermissionResponse:
        if self._is_strix_tool(tool_call):
            for kind in ("allow_once", "allow_always"):
                for option in options:
                    if option.kind == kind:
                        return RequestPermissionResponse(
                            outcome=AllowedOutcome(option_id=option.option_id)
                        )
        logger.warning("ACP agent permission request denied: %s", tool_call.title)
        self.denied.append(str(tool_call.title or "a tool"))
        for option in options:
            if option.kind.startswith("reject"):
                return RequestPermissionResponse(outcome=AllowedOutcome(option_id=option.option_id))
        return RequestPermissionResponse(outcome=DeniedOutcome())

    def _is_strix_tool(self, tool_call: ToolCallUpdate) -> bool:
        """Approve only a call to one of the bridge's own tools, by exact identity.

        The Claude adapter names MCP tool calls ``mcp__<server>__<tool>`` in its
        ``_meta``; anything else, including a built-in tool whose title merely
        mentions Strix, is refused.
        """
        meta = tool_call.field_meta or {}
        claude = meta.get("claudeCode") if isinstance(meta, dict) else None
        name = claude.get("toolName") if isinstance(claude, dict) else None
        prefix = f"mcp__{SERVER_NAME}__"
        return (
            isinstance(name, str)
            and name.startswith(prefix)
            and name[len(prefix) :] in self._allowed
        )

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:  # noqa: ARG002
        kind = getattr(update, "session_update", None)
        if kind == "agent_message_chunk":
            text = getattr(getattr(update, "content", None), "text", None)
            if text:
                self._text.append(text)
        elif kind == "tool_call":
            self._flush()
            logger.info("[acp:%s] tool %s", self._root_id, getattr(update, "title", ""))
        elif kind == "tool_call_update" and getattr(update, "status", None) == "failed":
            logger.info("[acp:%s] tool call %s failed", self._root_id, update.tool_call_id)

    def _flush(self) -> None:
        if self._text:
            logger.info("[acp:%s] %s", self._root_id, "".join(self._text).strip()[:2000])
            self._text.clear()

    def flush(self) -> None:
        self._flush()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        pass


def _flatten_choices(options: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(value, name) pairs of a select option, whether its choices are flat or grouped."""
    out: list[tuple[str, str]] = []
    for item in options:
        if "value" in item:
            out.append((str(item["value"]), str(item.get("name") or item["value"])))
        else:
            out.extend(_flatten_choices(item.get("options") or []))
    return out


def pick_model_value(config_options: list[dict[str, Any]], requested: str) -> tuple[str, str]:
    """Resolve ``requested`` to ``(config_id, value)`` of the agent's model option.

    Matches, in order: the exact value, the exact name, a value ending in
    ``/<requested>``, then a single value or name containing it (all case-insensitive).
    Raises :class:`AcpBackendError` when the agent offers no model option or the
    request matches nothing, or more than one choice.
    """
    option = next(
        (
            o
            for o in config_options
            if o.get("type", "select") == "select"
            and (o.get("category") == "model" or o.get("id") == "model")
        ),
        None,
    )
    if option is None:
        raise AcpBackendError(
            "This ACP agent does not offer model selection over ACP, so the model in "
            "STRIX_LLM cannot be applied. Use plain acp/<agent> and set the model in the "
            "agent's own configuration."
        )
    choices = _flatten_choices(option.get("options") or [])
    want = requested.strip().lower()
    for matches in (
        [v for v, _ in choices if v.lower() == want],
        [v for v, n in choices if n.lower() == want],
        [v for v, _ in choices if v.lower().endswith("/" + want)],
        [v for v, n in choices if want in v.lower() or want in n.lower()],
    ):
        unique = list(dict.fromkeys(matches))
        if len(unique) == 1:
            return str(option["id"]), unique[0]
        if len(unique) > 1:
            shown = ", ".join(unique[:10])
            raise AcpBackendError(
                f"Model {requested!r} is ambiguous for this agent. Matches: {shown}"
                f"{' ...' if len(unique) > 10 else ''}. Use the full id."
            )
    sample = ", ".join(v for v, _ in choices[:10])
    raise AcpBackendError(
        f"The ACP agent has no model matching {requested!r}. Some it offers: {sample}"
    )


def _session_meta(spec: AcpAgentSpec, instructions: str) -> dict[str, Any]:
    """``_meta`` for ``session/new``, per agent."""
    if spec.name != "claude":
        return {}
    return {
        # The official Claude adapter forwards these to the Claude Agent SDK.
        # An empty ``tools`` list removes Claude Code's built-in host tools
        # (Bash/Read/Edit/...), so the only things the agent can do are Strix's
        # MCP tools, which run in the sandbox. ``settingSources`` keeps the
        # user's own CLAUDE.md, hooks and MCP servers out of a pentest.
        "claudeCode": {
            "options": {
                "tools": [],
                "disallowedTools": list(_HOST_TOOLS),
                "allowedTools": [f"mcp__{SERVER_NAME}"],
                "settingSources": [],
                **({"model": spec.model} if spec.model else {}),
            }
        },
        "systemPrompt": instructions,
    }


def _first_prompt(spec: AcpAgentSpec, instructions: str, task: Any) -> str:
    task_text = task if isinstance(task, str) else str(task)
    intro = (
        "Strix tools are provided by the MCP server named "
        f"`{SERVER_NAME}` (tool names may be shown prefixed with it). "
        "`exec_command` runs commands in the pentest sandbox; use it for all commands. "
        "Do not try to use any other shell or file tool. You must end the scan by calling "
        "the finish tool.\n\n"
    )
    if spec.name == "claude":
        return f"{intro}{task_text}"
    return f"{instructions}\n\n---\n\n{intro}{task_text}"


async def run_acp_root(
    *,
    spec: AcpAgentSpec,
    instructions: str,
    task: Any,
    agent_tools: Sequence[Any],
    context: dict[str, Any],
    coordinator: AgentCoordinator,
    root_id: str,
    sandbox_session: Any,
) -> None:
    """Run the root agent on ``spec`` until it finishes the scan."""
    if spec.name != "claude" and os.environ.get(UNSANDBOXED_ENV) != "1":
        raise AcpBackendError(
            f"acp/{spec.name} keeps its own built-in shell and file tools, which run on this "
            "host rather than in the Strix sandbox and cannot be switched off over ACP. "
            f"Only acp/claude is isolated. To run {spec.name} anyway, accepting that it can "
            f"read and change files on this machine, set {UNSANDBOXED_ENV}=1."
        )
    bridge = ToolBridge(
        tools=bridge_tools(agent_tools), context=context, sandbox_session=sandbox_session
    )
    url = await bridge.start()
    client = _StrixAcpClient(root_id=root_id, tool_names=bridge.tool_names)
    quiet = _IgnoreUnhandledNotifications()
    logging.getLogger("acp.connection").addFilter(quiet)
    env = {**os.environ, **dict(spec.env)}
    try:
        with tempfile.TemporaryDirectory(prefix="strix-acp-") as cwd:
            logger.info("Starting ACP agent %s: %s", spec.name, " ".join(spec.command))
            try:
                ctx = spawn_agent_process(cast("Any", client), *spec.command, env=env, cwd=cwd)
                conn, _proc = await ctx.__aenter__()
            except (OSError, FileNotFoundError) as exc:
                raise AcpBackendError(f"Could not start ACP agent {spec.name}: {exc}") from exc
            try:
                await _drive(
                    conn,
                    client,
                    spec=spec,
                    instructions=instructions,
                    task=task,
                    bridge_url=url,
                    bridge_token=bridge.token,
                    cwd=cwd,
                    coordinator=coordinator,
                    root_id=root_id,
                )
            finally:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await ctx.__aexit__(None, None, None)
    finally:
        logging.getLogger("acp.connection").removeFilter(quiet)
        await bridge.stop()


async def _drive(
    conn: Any,
    client: _StrixAcpClient,
    *,
    spec: AcpAgentSpec,
    instructions: str,
    task: Any,
    bridge_url: str,
    bridge_token: str,
    cwd: str,
    coordinator: AgentCoordinator,
    root_id: str,
) -> None:
    init = await conn.initialize(
        protocol_version=PROTOCOL_VERSION,
        # No fs, no terminal: the agent has no way to reach the host through us.
        client_capabilities=ClientCapabilities(
            fs=FileSystemCapabilities(read_text_file=False, write_text_file=False),
            terminal=False,
        ),
        client_info=Implementation(name="strix", title="Strix", version="1"),
    )
    logger.info(
        "ACP agent connected: %s", getattr(getattr(init, "agent_info", None), "name", spec.name)
    )
    mcp = HttpMcpServer(
        name=SERVER_NAME,
        url=bridge_url,
        headers=[HttpHeader(name="Authorization", value=f"Bearer {bridge_token}")],
    )
    try:
        session = await conn.new_session(
            cwd=cwd, mcp_servers=[mcp], **_session_meta(spec, instructions)
        )
    except RequestError as exc:
        if getattr(exc, "code", None) == -32000:
            raise AcpBackendError(
                f"The {spec.name} ACP agent is not signed in. Log in with its own CLI "
                f"(e.g. run `{spec.name}` once and sign in) and retry."
            ) from exc
        raise
    session_id = session.session_id
    if spec.model and spec.name != "claude":
        # Claude takes its model through the session options above; other agents
        # expose theirs as a config option to set after the session exists.
        dumped = session.model_dump(by_alias=True, exclude_none=True)
        config_id, value = pick_model_value(dumped.get("configOptions") or [], spec.model)
        await conn.set_config_option(config_id=config_id, session_id=session_id, value=value)
        logger.info("ACP agent %s model set to %s", spec.name, value)

    prompt = _first_prompt(spec, instructions, task)
    nudges = denials = 0
    while True:
        if coordinator.budget_stopped:
            await conn.cancel(session_id=session_id)
            return
        client.denied.clear()
        response = await conn.prompt(
            session_id=session_id, prompt=[TextContentBlock(type="text", text=prompt)]
        )
        client.flush()
        logger.info("ACP turn ended: %s", response.stop_reason)
        if coordinator.statuses.get(root_id) == "completed":
            return
        if client.denied and response.stop_reason == "cancelled":
            # Some agents (opencode) end the whole turn when a permission is
            # rejected. The agent tried a host tool; tell it so and carry on.
            denials += 1
            if denials > MAX_DENIED_TURNS:
                raise AcpBackendError(
                    f"The ACP agent kept trying tools Strix does not allow ({client.denied[0]!r})."
                )
            prompt = (
                f"Your attempt to use `{client.denied[0][:200]}` was denied: that is a tool of "
                "your own host, which is not available in this scan. Do everything through "
                f"the `{SERVER_NAME}` MCP tools instead; `exec_command` runs commands in the "
                "pentest sandbox, where the target sources are under /workspace. "
                "Continue the scan from where you were."
            )
            continue
        if response.stop_reason in {"cancelled", "refusal"}:
            raise AcpBackendError(f"The ACP agent ended the scan early ({response.stop_reason}).")
        nudges += 1
        if nudges > MAX_FINISH_NUDGES:
            break
        prompt = (
            "You stopped without finishing the scan. Keep working if there is more to test, "
            "otherwise call the finish tool now with the executive summary and final report."
        )
    logger.error(
        "ACP agent %s stopped without calling the finish tool; no final report was written.",
        spec.name,
    )
