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
import json
import logging
import os
import tempfile
from types import SimpleNamespace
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
    from collections.abc import Callable, Sequence

    from acp.schema import PermissionOption, ToolCallUpdate

    from strix.config.acp import AcpAgentSpec
    from strix.core.agents import AgentCoordinator

logger = logging.getLogger(__name__)

UNSANDBOXED_ENV = "STRIX_ACP_ALLOW_HOST_TOOLS"

# How many times a root that stops without calling the finish tool is told to continue.
MAX_FINISH_NUDGES = 3

# Temporary agent/provider errors (an overloaded or failing model service) are retried.
MAX_TRANSIENT_RETRIES = 6
TRANSIENT_RETRY_BASE_SECONDS = 5.0
TRANSIENT_RETRY_MAX_SECONDS = 60.0
_TRANSIENT_MARKERS = (
    "service failure",
    "service unavailable",
    "overloaded",
    "temporarily",
    "timeout",
    "timed out",
    "rate limit",
    "too many requests",
    "bad gateway",
    "connection",
    "429",
    "502",
    "503",
    "504",
)
_PERMANENT_MARKERS = ("limit reached", "quota", "billing", "suspended", "authentication")


def is_transient_agent_error(exc: BaseException) -> bool:
    """Whether an error from the agent's prompt call is worth retrying after a pause."""
    text = str(exc).lower()
    if any(marker in text for marker in _PERMANENT_MARKERS):
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


# How many turns a rejected host-tool request may cut short before the scan is abandoned.
MAX_DENIED_TURNS = 10

# Root statuses that end an ACP scan early (a TUI stop, or a crash elsewhere).
_HALTED_STATUSES = frozenset({"stopped", "failed", "crashed"})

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


_TOOL_PREFIXES = (f"{SERVER_NAME}: ", f"mcp__{SERVER_NAME}__", f"{SERVER_NAME}_", f"{SERVER_NAME}.")


def _tool_name(title: str) -> str:
    """The tool behind an ACP tool name or title, without the bridge's server prefix.

    Agents spell an MCP tool differently: ``strix: exec_command`` (Claude title),
    ``mcp__strix__exec_command`` (Claude name), ``strix_exec_command`` (opencode).
    """
    for prefix in _TOOL_PREFIXES:
        if title.startswith(prefix) and len(title) > len(prefix):
            return title[len(prefix) :]
    return title


def _update_tool_name(update: Any) -> str | None:
    """The tool name an ACP tool-call update carries, if any."""
    for field in ("name", "title"):
        value = getattr(update, field, None)
        if isinstance(value, str) and value.strip():
            return _tool_name(value.strip())
    return None


def _inner_strix_call(raw_output: Any) -> tuple[str, dict[str, Any]] | None:
    """The single bridge tool a wrapper call ran, from opencode's ``rawOutput`` metadata.

    opencode can run MCP tools from an ``execute`` code tool; its result lists the
    calls made, e.g. ``{"metadata": {"toolCalls": [{"tool": "strix.exec_command",
    "input": {...}}]}}``. Showing that call is clearer than the wrapper.
    """
    meta = raw_output.get("metadata") if isinstance(raw_output, dict) else None
    calls = meta.get("toolCalls") if isinstance(meta, dict) else None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    tool = calls[0].get("tool")
    prefix = f"{SERVER_NAME}."
    if not isinstance(tool, str) or not tool.startswith(prefix) or len(tool) == len(prefix):
        return None
    args = calls[0].get("input")
    return tool[len(prefix) :], args if isinstance(args, dict) else {}


def _text_delta_event(text: str) -> Any:
    data = SimpleNamespace(type="response.output_text.delta", delta=text)
    return SimpleNamespace(type="raw_response_event", data=data)


def _tool_call_event(call_id: str, name: str, args: dict[str, Any]) -> Any:
    raw = {"call_id": call_id, "name": name, "arguments": json.dumps(args, default=str)}
    item = SimpleNamespace(type="tool_call_item", raw_item=raw)
    return SimpleNamespace(type="run_item_stream_event", item=item)


def _tool_output_event(call_id: str, name: str, output: Any) -> Any:
    raw = {"call_id": call_id, "name": name, "output": output}
    item = SimpleNamespace(type="tool_call_output_item", raw_item=raw, output=output)
    return SimpleNamespace(type="run_item_stream_event", item=item)


def _update_output(update: Any) -> str:
    """Text of a finished tool call: its content blocks, else its raw output."""
    parts: list[str] = []
    for block in getattr(update, "content", None) or []:
        text = getattr(getattr(block, "content", None), "text", None)
        if isinstance(text, str):
            parts.append(text)
    if parts:
        return "\n".join(parts)
    raw_output = getattr(update, "raw_output", None)
    if isinstance(raw_output, str):
        return raw_output
    return json.dumps(raw_output, default=str) if raw_output is not None else ""


class _StrixAcpClient:
    """ACP client callbacks: log the agent's work, allow only Strix's tools."""

    def __init__(
        self,
        *,
        root_id: str,
        tool_names: Sequence[str] = (),
        event_sink: Callable[[str, Any], None] | None = None,
        on_activity: Callable[[int, str], None] | None = None,
    ) -> None:
        self._root_id = root_id
        self._event_sink = event_sink
        self._on_activity = on_activity
        # call id -> (tool name, args, finished), as last shown to the live views.
        self._calls: dict[str, tuple[str, dict[str, Any], bool]] = {}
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

    def _emit(self, event: Any) -> None:
        if self._event_sink is None:
            return
        try:
            self._event_sink(self._root_id, event)
        except Exception:
            logger.exception("ACP stream event sink failed")

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:  # noqa: ARG002
        """Log the agent's work and mirror it as the stream events the live views read."""
        kind = getattr(update, "session_update", None)
        if kind == "agent_message_chunk":
            text = getattr(getattr(update, "content", None), "text", None)
            if text:
                self._text.append(text)
                self._emit(_text_delta_event(text))
        elif kind in {"tool_call", "tool_call_update"}:
            self._tool_update(update)

    def _tool_update(self, update: Any) -> None:
        """Mirror one tool-call start or update as a call event, then its result.

        Agents often send the arguments (and a better name) only in a later
        update, so the call event is re-sent whenever they change; the live view
        updates the existing row by call id.
        """
        call_id = str(update.tool_call_id)
        known = self._calls.get(call_id)
        if known is not None and known[2]:
            return
        if known is None:
            self._flush()  # text before a new call is a finished message
        name, args = (known[0], known[1]) if known else ("tool", {})
        name = _update_tool_name(update) or name
        raw_input = getattr(update, "raw_input", None)
        if isinstance(raw_input, dict) and raw_input:
            args = raw_input
        status = getattr(update, "status", None)
        finished = status in {"completed", "failed"}
        if finished:
            inner = _inner_strix_call(getattr(update, "raw_output", None))
            if inner is not None:
                name, args = inner
        if known is None:
            logger.info("[acp:%s] tool %s", self._root_id, name)
            if self._on_activity is not None:
                self._on_activity(len(self._calls) + 1, name)
        if known is None or (name, args) != (known[0], known[1]):
            self._emit(_tool_call_event(call_id, name, args))
        self._calls[call_id] = (name, args, finished)
        if finished:
            output: Any = _update_output(update)
            if status == "failed":
                logger.info("[acp:%s] tool call %s (%s) failed", self._root_id, call_id, name)
                # The live views mark a call failed from a ``success: false`` result.
                output = {"success": False, "error": output or "failed", "content": output}
            self._emit(_tool_output_event(call_id, name, output))

    def _flush(self) -> None:
        if self._text:
            text = "".join(self._text)
            logger.info("[acp:%s] %s", self._root_id, text.strip()[:2000])
            self._text.clear()
            # Closes the streamed message so the next text starts a new one.
            raw = {"content": [{"type": "output_text", "text": text}]}
            item = SimpleNamespace(type="message_output_item", raw_item=raw)
            self._emit(SimpleNamespace(type="run_item_stream_event", item=item))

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
        "The target and its sources exist ONLY inside that sandbox (under /workspace), not on "
        "this machine. Your own built-in tools (read, glob, grep, list, edit, write, bash, "
        "webfetch, task/subagent) act on the host, cannot see /workspace, and are denied: "
        "read files with `exec_command` (cat, sed -n, rg) instead. You must end the scan by "
        "calling the finish tool.\n\n"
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
    event_sink: Callable[[str, Any], None] | None = None,
    status_sink: Callable[[str], None] | None = None,
) -> None:
    """Run the root agent on ``spec`` until it finishes the scan.

    ``event_sink`` receives SDK-shaped stream events (text, tool calls, tool
    results) so the TUI shows the agent's work as it does for a normal run.
    ``status_sink`` receives short phase lines for the command-line status panel,
    which otherwise waits for an LLM response that an ACP run never records.
    """
    if not spec.isolated and os.environ.get(UNSANDBOXED_ENV) != "1":
        what = f"acp/{spec.name}" if spec.name != "claude" else "A custom STRIX_ACP_COMMAND agent"
        raise AcpBackendError(
            f"{what} keeps its own built-in shell and file tools, which run on this "
            "host rather than in the Strix sandbox and cannot be switched off over ACP. "
            "Only acp/claude (with its default adapter) is isolated. To run it anyway, "
            f"accepting that it can read and change files on this machine, set {UNSANDBOXED_ENV}=1."
        )

    def report(phase: str) -> None:
        if status_sink is not None:
            with contextlib.suppress(Exception):
                status_sink(phase)

    def on_activity(count: int, tool: str) -> None:
        plural = "s" if count != 1 else ""
        report(f"{spec.name} agent at work: {count} tool call{plural}, latest {tool}")

    bridge = ToolBridge(
        tools=bridge_tools(agent_tools), context=context, sandbox_session=sandbox_session
    )
    client = _StrixAcpClient(
        root_id=root_id,
        tool_names=bridge.tool_names,
        event_sink=event_sink,
        on_activity=on_activity,
    )
    quiet = _IgnoreUnhandledNotifications()
    logging.getLogger("acp.connection").addFilter(quiet)
    env = {**os.environ, **dict(spec.env)}
    try:
        url = await bridge.start()
        with tempfile.TemporaryDirectory(prefix="strix-acp-") as cwd:
            logger.info("Starting ACP agent %s: %s", spec.name, " ".join(spec.command))
            report(f"Starting the {spec.name} ACP agent")
            try:
                ctx = spawn_agent_process(cast("Any", client), *spec.command, env=env, cwd=cwd)
                conn, proc = await ctx.__aenter__()
            except OSError as exc:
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
                    report=report,
                )
            finally:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await ctx.__aexit__(None, None, None)
                # A second Ctrl-C can cut the graceful shutdown short; never leave
                # the agent running behind the scan.
                if proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
    finally:
        logging.getLogger("acp.connection").removeFilter(quiet)
        await bridge.stop()


async def _prompt_turn(conn: Any, session_id: str, prompt: str, halted: Callable[[], bool]) -> Any:
    """Run one prompt turn, cancelling it as soon as ``halted()`` turns true.

    The agent runs a whole turn on its own; a stop from the TUI (or the budget)
    must still end it promptly rather than when the turn happens to finish.
    """

    async def cancel_when_halted() -> None:
        while not halted():
            await asyncio.sleep(1)
        logger.info("Root agent was stopped; cancelling the ACP turn")
        with contextlib.suppress(Exception):
            await conn.cancel(session_id=session_id)

    watcher = asyncio.create_task(cancel_when_halted())
    try:
        return await conn.prompt(
            session_id=session_id, prompt=[TextContentBlock(type="text", text=prompt)]
        )
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


async def _drive(  # noqa: PLR0915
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
    report: Callable[[str], None] = lambda _phase: None,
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
    report(f"Waiting for the {spec.name} agent to start working")
    nudges = denials = retries = 0

    def halted() -> bool:
        return bool(coordinator.budget_stopped) or (
            coordinator.statuses.get(root_id) in _HALTED_STATUSES
        )

    while True:
        if halted():
            await conn.cancel(session_id=session_id)
            return
        client.denied.clear()
        try:
            response = await _prompt_turn(conn, session_id, prompt, halted)
        except RequestError as exc:
            client.flush()
            if not is_transient_agent_error(exc) or retries >= MAX_TRANSIENT_RETRIES:
                raise
            retries += 1
            delay = min(
                TRANSIENT_RETRY_BASE_SECONDS * 2 ** (retries - 1), TRANSIENT_RETRY_MAX_SECONDS
            )
            logger.warning(
                "ACP agent %s hit a temporary error (%s); retrying in %.0fs (%d/%d)",
                spec.name,
                exc,
                delay,
                retries,
                MAX_TRANSIENT_RETRIES,
            )
            report(
                f"The {spec.name} agent hit a temporary error; retrying "
                f"({retries}/{MAX_TRANSIENT_RETRIES})"
            )
            await asyncio.sleep(delay)
            prompt = (
                "The previous turn was interrupted by a temporary service error. "
                "Continue the scan from exactly where you were."
            )
            continue
        retries = 0
        client.flush()
        logger.info("ACP turn ended: %s", response.stop_reason)
        if coordinator.statuses.get(root_id) == "completed" or halted():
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
