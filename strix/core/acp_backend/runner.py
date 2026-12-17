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
import time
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
_AUTH_MARKERS = (
    "authentication",
    "unauthorized",
    "unauthenticated",
    "not signed in",
    "not logged in",
    "login required",
    "invalid api key",
)
_LIMIT_MARKERS = ("limit reached", "quota", "billing", "credit", "suspended", "insufficient")
_PERMANENT_MARKERS = _AUTH_MARKERS + _LIMIT_MARKERS
# JSON-RPC code ACP agents use for "authentication required".
_AUTH_REQUIRED_CODE = -32000

_SIGN_IN_HINTS = {
    "claude": "run `claude` once and sign in (`/login`)",
    "opencode": "run `opencode auth login` for the model's provider, or pick a model that needs "
    "no login",
    "pi": "sign in with pi's own CLI",
}


def is_transient_agent_error(exc: BaseException) -> bool:
    """Whether an error from the agent's prompt call is worth retrying after a pause."""
    text = str(exc).lower()
    if getattr(exc, "code", None) == _AUTH_REQUIRED_CODE:
        return False
    if any(marker in text for marker in _PERMANENT_MARKERS):
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def agent_error(spec: AcpAgentSpec, exc: BaseException, *, during: str = "the scan") -> Exception:
    """An actionable :class:`AcpBackendError` for an error the agent returned."""
    text = str(exc) or exc.__class__.__name__
    lower = text.lower()
    if getattr(exc, "code", None) == _AUTH_REQUIRED_CODE or any(
        marker in lower for marker in _AUTH_MARKERS
    ):
        hint = _SIGN_IN_HINTS.get(spec.name, "sign in with the agent's own CLI")
        return AcpBackendError(
            f"The {spec.name} ACP agent is not signed in ({text}). To fix it, {hint}, then retry."
        )
    if any(marker in lower for marker in _LIMIT_MARKERS):
        return AcpBackendError(
            f"The {spec.name} ACP agent's model provider refused the request ({text}). "
            f"Wait for the limit to reset, or pick another model with acp/{spec.name}/<model>."
        )
    return AcpBackendError(f"The {spec.name} ACP agent failed during {during}: {text}")


# How many turns a rejected host-tool request may cut short before the scan is abandoned.
MAX_DENIED_TURNS = 10

# ``initialize``/``session/new``/model selection. Generous: the first ``npx`` run downloads
# the adapter. A hung or offline adapter must still not hang the scan forever.
STARTUP_TIMEOUT_SECONDS = 180.0

# A turn with no agent updates and no Strix tool call in flight for this long is
# cancelled and the agent told to continue. A running ``exec_command`` (up to an
# hour) is a tool call in flight, so it never trips this.
TURN_IDLE_TIMEOUT_SECONDS = 900.0
MAX_IDLE_TURNS = 3
# How long a turn may keep going after Strix asked the agent to cancel it.
CANCEL_GRACE_SECONDS = 60.0

# Turns the agent ends at its own per-turn cap (``max_tokens``/``max_turn_requests``)
# are continued; this bounds a loop that never gets anywhere.
MAX_TURN_CAP_CONTINUES = 100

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


class _AgentUnresponsiveError(AcpBackendError):
    """The agent stopped answering; the caller adds its exit status and stderr."""


class Activity:
    """When the agent last showed signs of life, and how many Strix tool calls are running."""

    def __init__(self) -> None:
        self.last = time.monotonic()
        self.busy = 0

    def touch(self) -> None:
        self.last = time.monotonic()

    def idle_for(self) -> float:
        return 0.0 if self.busy > 0 else time.monotonic() - self.last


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
        activity: Activity | None = None,
    ) -> None:
        self._root_id = root_id
        self.activity = activity or Activity()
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
        self.activity.touch()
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
        self.activity.touch()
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
        "read files with `exec_command` (cat, sed -n, rg) instead. Do not start subagents or "
        "tasks (they fall back to the same host tools); do all the work yourself in this "
        "session. You must end the scan by "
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

    activity = Activity()
    bridge = ToolBridge(
        tools=bridge_tools(agent_tools),
        context=context,
        sandbox_session=sandbox_session,
        activity=activity,
    )
    client = _StrixAcpClient(
        root_id=root_id,
        tool_names=bridge.tool_names,
        event_sink=event_sink,
        on_activity=on_activity,
        activity=activity,
    )
    quiet = _IgnoreUnhandledNotifications()
    logging.getLogger("acp.connection").addFilter(quiet)
    env = {**os.environ, **dict(spec.env)}
    try:
        try:
            url = await bridge.start()
        except Exception as exc:
            raise AcpBackendError(
                f"Could not start Strix's local tool server for the ACP agent: {exc}"
            ) from exc
        # The agent's stderr goes to a file: a pipe nobody reads fills up and
        # freezes a chatty agent, and the file's tail explains a crash.
        with (
            tempfile.TemporaryDirectory(prefix="strix-acp-") as cwd,
            tempfile.TemporaryFile(prefix="strix-acp-stderr-") as stderr,
        ):
            logger.info("Starting ACP agent %s: %s", spec.name, " ".join(spec.command))
            report(f"Starting the {spec.name} ACP agent")
            try:
                ctx = spawn_agent_process(
                    cast("Any", client),
                    *spec.command,
                    env=env,
                    cwd=cwd,
                    transport_kwargs={"stderr": stderr},
                )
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
            except (ConnectionError, _AgentUnresponsiveError) as exc:
                what = (
                    str(exc)
                    if isinstance(exc, AcpBackendError)
                    else f"The {spec.name} ACP agent closed the connection unexpectedly."
                )
                raise AcpBackendError(f"{what}{await _exit_detail(proc, stderr)}") from exc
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


async def _exit_detail(proc: Any, stderr: Any, *, lines: int = 20) -> str:
    """The agent's exit code and the end of its stderr, for an error message."""
    with contextlib.suppress(Exception):
        await asyncio.wait_for(proc.wait(), timeout=2)
    code = getattr(proc, "returncode", None)
    detail = f" (agent exit code {code})" if code is not None else " (agent still running)"
    tail = ""
    with contextlib.suppress(Exception):
        stderr.flush()
        size = stderr.seek(0, os.SEEK_END)
        stderr.seek(max(0, size - 8192))
        text = stderr.read().decode("utf-8", errors="replace")
        tail = "\n".join(text.strip().splitlines()[-lines:])
    return f"{detail}. Its last output:\n{tail}" if tail else f"{detail}."


async def _startup(awaitable: Any, spec: AcpAgentSpec, step: str) -> Any:
    """Await one startup request, failing instead of hanging on an unresponsive agent."""
    try:
        return await asyncio.wait_for(awaitable, STARTUP_TIMEOUT_SECONDS)
    except TimeoutError as exc:
        raise _AgentUnresponsiveError(
            f"The {spec.name} ACP agent did not {step} within {int(STARTUP_TIMEOUT_SECONDS)}s "
            "(a first run may be downloading the agent; check the network and retry)."
        ) from exc


def _user_waiting(coordinator: Any, root_id: str) -> bool:
    counts = getattr(coordinator, "pending_counts", None)
    return isinstance(counts, dict) and counts.get(root_id, 0) > 0


async def _take_user_messages(coordinator: Any, root_id: str) -> list[str]:
    """Drain the messages sent to the root (from the TUI) since the last turn."""
    if not _user_waiting(coordinator, root_id) or not hasattr(coordinator, "consume_pending"):
        return []
    _count, items = await coordinator.consume_pending(root_id, include_items=True)
    # ``send`` parks the root as waiting for the reply; the agent is about to give it.
    if coordinator.statuses.get(root_id) == "waiting":
        await coordinator.set_status(root_id, "running")
    texts = (str(item.get("content", "")) for item in items if isinstance(item, dict))
    return [text for text in texts if text.strip()]


async def _prompt_turn(
    conn: Any,
    session_id: str,
    prompt: str,
    halted: Callable[[], bool],
    *,
    activity: Activity | None = None,
    user_waiting: Callable[[], bool] = lambda: False,
) -> tuple[Any, str | None]:
    """Run one prompt turn; return its response and why Strix cancelled it, if it did.

    The agent runs a whole turn on its own, so Strix cancels it when the root is
    stopped (TUI, budget), when the user sent the root a message (delivered as
    the next prompt), and when the agent went quiet for
    ``TURN_IDLE_TIMEOUT_SECONDS`` with no Strix tool call running.
    """
    turn = asyncio.ensure_future(
        conn.prompt(session_id=session_id, prompt=[TextContentBlock(type="text", text=prompt)])
    )
    checks: tuple[tuple[str, Callable[[], bool]], ...] = (
        ("halted", halted),
        ("user_message", user_waiting),
        (
            "idle",
            lambda: activity is not None and activity.idle_for() > TURN_IDLE_TIMEOUT_SECONDS,
        ),
    )
    asked: dict[str, float] = {}
    try:
        while True:
            done, _ = await asyncio.wait({turn}, timeout=1.0)
            if done:
                return turn.result(), next(iter(asked), None)
            for why, hit in checks:
                if why not in asked and hit():
                    logger.info("Cancelling the ACP turn (%s)", why)
                    asked[why] = time.monotonic()
                    with contextlib.suppress(Exception):
                        await conn.cancel(session_id=session_id)
            now = time.monotonic()
            if "halted" in asked and now - asked["halted"] > CANCEL_GRACE_SECONDS:
                logger.warning("The ACP agent ignored the cancel; abandoning its turn")
                return SimpleNamespace(stop_reason="cancelled"), "halted"
            if "idle" in asked and now - asked["idle"] > CANCEL_GRACE_SECONDS:
                raise _AgentUnresponsiveError(
                    "The ACP agent stopped responding and ignored a request to cancel its turn."
                )
    finally:
        if not turn.done():
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn


def _user_prompt(messages: list[str]) -> str:
    joined = "\n\n".join(messages)
    return (
        "The user sent you this message during the scan:\n\n"
        f"{joined}\n\n"
        "Act on it, then continue the scan from where you were."
    )


async def _drive(  # noqa: PLR0912, PLR0915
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
    try:
        init = await _startup(
            conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                # No fs, no terminal: the agent has no way to reach the host through us.
                client_capabilities=ClientCapabilities(
                    fs=FileSystemCapabilities(read_text_file=False, write_text_file=False),
                    terminal=False,
                ),
                client_info=Implementation(name="strix", title="Strix", version="1"),
            ),
            spec,
            "answer the ACP handshake",
        )
    except RequestError as exc:
        raise agent_error(spec, exc, during="startup") from exc
    logger.info(
        "ACP agent connected: %s", getattr(getattr(init, "agent_info", None), "name", spec.name)
    )
    mcp = HttpMcpServer(
        name=SERVER_NAME,
        url=bridge_url,
        headers=[HttpHeader(name="Authorization", value=f"Bearer {bridge_token}")],
    )
    try:
        session = await _startup(
            conn.new_session(cwd=cwd, mcp_servers=[mcp], **_session_meta(spec, instructions)),
            spec,
            "start a session",
        )
    except RequestError as exc:
        raise agent_error(spec, exc, during="session setup") from exc
    session_id = session.session_id
    if spec.model and spec.name != "claude":
        # Claude takes its model through the session options above; other agents
        # expose theirs as a config option to set after the session exists.
        dumped = session.model_dump(by_alias=True, exclude_none=True)
        config_id, value = pick_model_value(dumped.get("configOptions") or [], spec.model)
        try:
            await _startup(
                conn.set_config_option(config_id=config_id, session_id=session_id, value=value),
                spec,
                "set the model",
            )
        except RequestError as exc:
            raise agent_error(spec, exc, during=f"selecting model {value!r}") from exc
        logger.info("ACP agent %s model set to %s", spec.name, value)

    prompt = _first_prompt(spec, instructions, task)
    report(f"Waiting for the {spec.name} agent to start working")
    nudges = denials = retries = idles = caps = 0

    def halted() -> bool:
        return bool(coordinator.budget_stopped) or (
            coordinator.statuses.get(root_id) in _HALTED_STATUSES
        )

    while True:
        if halted():
            with contextlib.suppress(Exception):
                await conn.cancel(session_id=session_id)
            return
        client.denied.clear()
        client.activity.touch()
        try:
            response, interrupted = await _prompt_turn(
                conn,
                session_id,
                prompt,
                halted,
                activity=client.activity,
                user_waiting=lambda: _user_waiting(coordinator, root_id),
            )
        except RequestError as exc:
            client.flush()
            if not is_transient_agent_error(exc):
                raise agent_error(spec, exc) from exc
            if retries >= MAX_TRANSIENT_RETRIES:
                raise AcpBackendError(
                    f"The {spec.name} ACP agent kept failing with a temporary error after "
                    f"{MAX_TRANSIENT_RETRIES} retries: {exc}"
                ) from exc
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
            # Sleep in slices so a stop from the TUI does not wait out the backoff.
            deadline = time.monotonic() + delay
            while not halted() and time.monotonic() < deadline:
                await asyncio.sleep(min(1.0, deadline - time.monotonic()))
            prompt = (
                "The previous turn was interrupted by a temporary service error. "
                "Continue the scan from exactly where you were."
            )
            continue
        retries = 0
        client.flush()
        stop = response.stop_reason
        logger.info("ACP turn ended: %s", stop)
        if coordinator.statuses.get(root_id) == "completed" or halted():
            return
        messages = await _take_user_messages(coordinator, root_id)
        if messages:
            prompt = _user_prompt(messages)
            continue
        if interrupted == "idle":
            idles += 1
            if idles > MAX_IDLE_TURNS:
                raise _AgentUnresponsiveError(
                    f"The {spec.name} ACP agent stalled (no activity for "
                    f"{int(TURN_IDLE_TIMEOUT_SECONDS // 60)} minutes) {idles} times in a row."
                )
            logger.warning("ACP agent %s stalled; cancelled its turn and nudged it", spec.name)
            prompt = (
                "Your previous turn stalled with no progress and was cancelled. Continue the "
                "scan from where you were, using the Strix tools."
            )
            continue
        idles = 0
        if interrupted == "user_message" and stop == "cancelled":
            prompt = "Continue the scan from where you were."
            continue
        if stop == "cancelled" and interrupted is None:
            # Strix did not cancel this turn. Some agents (opencode) end the whole
            # turn when a tool is denied, whether Strix rejected it or the agent's
            # own config did; tell the agent so and carry on.
            denials += 1
            if denials > MAX_DENIED_TURNS:
                what = repr(client.denied[0]) if client.denied else "its turns ended early"
                raise AcpBackendError(
                    f"The ACP agent kept trying tools Strix does not allow ({what})."
                )
            tried = (
                f"Your attempt to use `{client.denied[0][:200]}` was denied: that is a tool of "
                "your own host, which is not available in this scan."
                if client.denied
                else "Your turn was cut short, probably by a tool that is not available in "
                "this scan."
            )
            prompt = (
                f"{tried} Do not use your own shell, file, web or subagent/task tools; do the "
                f"work yourself through the `{SERVER_NAME}` MCP tools. `exec_command` runs "
                "commands in the pentest sandbox, where the target sources are under "
                "/workspace. Continue the scan from where you were."
            )
            continue
        if stop in {"max_tokens", "max_turn_requests"}:
            # The agent hit its own per-turn cap mid-work; that is not the end of the scan.
            caps += 1
            if caps > MAX_TURN_CAP_CONTINUES:
                raise AcpBackendError(
                    f"The ACP agent hit its per-turn limit ({stop}) {caps} times without "
                    "finishing the scan."
                )
            prompt = (
                f"Your previous turn hit its length limit ({stop}). Continue the scan from "
                "exactly where you were, and call the finish tool when it is done."
            )
            continue
        if stop in {"cancelled", "refusal"}:
            raise AcpBackendError(f"The ACP agent ended the scan early ({stop}).")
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
