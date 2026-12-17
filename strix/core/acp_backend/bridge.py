"""Local MCP server that serves Strix's tools to an ACP agent.

The ACP agent runs its own loop on the host, so Strix hands it the tools it would
otherwise call itself: the sandbox shell plus every host-side Strix tool
(reporting, proxy, notes, todo, coverage, finish...). The SDK ``Runner`` is not
involved, so what it normally does around a tool call is redone here: build the
``ToolContext`` the tools expect and run the action-approval check on shell
commands. The server binds to 127.0.0.1 on a random port and requires a bearer
token.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import shlex
import socket
import uuid
from typing import TYPE_CHECKING, Any

import mcp.types as mcp_types
import uvicorn
from agents import FunctionTool
from agents.sandbox.errors import ExecTimeoutError
from agents.tool_context import ToolContext
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount

from strix.config import load_settings
from strix.core.action_approvals import check_action
from strix.tools.output_store import bound_and_store


if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

SERVER_NAME = "strix"
EXEC_TOOL = "exec_command"
_DEFAULT_EXEC_TIMEOUT = 120.0
_MAX_EXEC_TIMEOUT = 3600.0
_EXEC_TIMEOUT_SLACK = 30.0

# Tools that only make sense inside Strix's own agent loop, or that need the
# multi-agent graph, which the ACP backend does not support yet.
UNSUPPORTED_TOOLS = frozenset(
    {
        "create_agent",
        "stop_agent",
        "wait_for_agents",
        "view_agent_graph",
        "send_message_to_agent",
        "wait_for_user",
    }
)

_EXEC_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cmd": {"type": "string", "description": "Shell command to run (bash) in the sandbox."},
        "workdir": {
            "type": "string",
            "description": "Directory inside the sandbox to run in. Defaults to /workspace.",
        },
        "timeout_seconds": {
            "type": "number",
            "description": f"Wall-clock limit in seconds (default {int(_DEFAULT_EXEC_TIMEOUT)}).",
        },
    },
    "required": ["cmd"],
}
_EXEC_DESCRIPTION = (
    "Run a shell command inside the Strix pentest sandbox (a Linux container with the "
    "security tooling installed, the target sources under /workspace, and the Caido proxy "
    "configured). This is the only way to run commands: the host machine is not available."
)


def bridge_tools(tools: Sequence[Any]) -> list[FunctionTool]:
    """The host-side function tools of a built agent that the bridge can serve."""
    return [t for t in tools if isinstance(t, FunctionTool) and t.name not in UNSUPPORTED_TOOLS]


class ToolBridge:
    """MCP server exposing ``exec_command`` and the given Strix function tools."""

    def __init__(
        self,
        *,
        tools: Sequence[FunctionTool],
        context: dict[str, Any],
        sandbox_session: Any,
        activity: Any = None,
    ) -> None:
        self._tools = {tool.name: tool for tool in tools if tool.name != EXEC_TOOL}
        # Optional ``runner.Activity``: a running tool call counts as the agent being busy.
        self._activity = activity
        self._context = context
        self._sandbox = sandbox_session
        self.token = secrets.token_urlsafe(32)
        self.url: str | None = None
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._sock: socket.socket | None = None
        self._mcp = self._build_mcp_server()

    @property
    def tool_names(self) -> list[str]:
        return [EXEC_TOOL, *self._tools]

    def _build_mcp_server(self) -> Server[Any, Any]:
        server: Server[Any, Any] = Server(SERVER_NAME)

        @server.list_tools()  # type: ignore[untyped-decorator,no-untyped-call]
        async def _list_tools() -> list[mcp_types.Tool]:
            listed = [
                mcp_types.Tool(
                    name=EXEC_TOOL, description=_EXEC_DESCRIPTION, inputSchema=_EXEC_SCHEMA
                )
            ]
            listed.extend(
                mcp_types.Tool(
                    name=tool.name,
                    description=tool.description,
                    inputSchema=tool.params_json_schema,
                )
                for tool in self._tools.values()
            )
            return listed

        # Argument validation is the tool's own job (it returns errors as text the
        # agent can correct); the MCP layer would reject strict-schema quirks first.
        @server.call_tool(validate_input=False)  # type: ignore[untyped-decorator]
        async def _call_tool(name: str, arguments: dict[str, Any] | None) -> list[Any]:
            text = await self.call(name, arguments or {})
            return [mcp_types.TextContent(type="text", text=text)]

        return server

    async def call(self, name: str, arguments: Any) -> str:
        """Run one tool and return its result as text. Errors come back as text too."""
        activity = self._activity
        if activity is not None:
            activity.busy += 1
            activity.touch()
        try:
            return await self._call(name, arguments)
        finally:
            if activity is not None:
                activity.busy -= 1
                activity.touch()

    async def _call(self, name: str, arguments: Any) -> str:
        if not isinstance(arguments, dict):
            return f"{name} needs its arguments as a JSON object, got {type(arguments).__name__}."
        try:
            if name == EXEC_TOOL:
                return await self._exec(arguments)
            tool = self._tools.get(name)
            if tool is None:
                return f"Unknown tool {name!r}."
            raw = json.dumps(arguments)
            ctx = ToolContext(
                self._context,
                tool_name=name,
                tool_call_id=f"acp-{uuid.uuid4().hex[:12]}",
                tool_arguments=raw,
            )
            return _as_text(await tool.on_invoke_tool(ctx, raw))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - tool failures are results the agent can react to
            logger.debug("ACP bridge tool %s failed", name, exc_info=True)
            return f"{name} failed: {str(exc) or exc.__class__.__name__}"

    async def _exec(self, arguments: dict[str, Any]) -> str:
        cmd = arguments.get("cmd")
        if not isinstance(cmd, str) or not cmd.strip():
            return "exec_command needs a non-empty `cmd` string."
        workdir = arguments.get("workdir")
        timeout_s = _exec_timeout(arguments.get("timeout_seconds"))
        ctx = ToolContext(
            self._context,
            tool_name=EXEC_TOOL,
            tool_call_id=f"acp-{uuid.uuid4().hex[:12]}",
            tool_arguments=json.dumps(arguments),
        )
        blocked = await check_action(
            ctx, EXEC_TOOL, {"cmd": cmd, "workdir": workdir, "shell": "bash"}
        )
        if blocked is not None:
            return blocked

        script = cmd
        if isinstance(workdir, str) and workdir.strip():
            script = f"cd {shlex.quote(workdir)} && {cmd}"
        try:
            # The outer limit backs up the sandbox's own: a call that never returns
            # would hold the agent's turn (and the idle watchdog) forever.
            result = await asyncio.wait_for(
                self._sandbox.exec("bash", "-lc", script, timeout=timeout_s, shell=False),
                timeout=timeout_s + _EXEC_TIMEOUT_SLACK,
            )
        except (TimeoutError, ExecTimeoutError):
            return f"Command timed out after {int(timeout_s)}s."
        out = result.stdout.decode("utf-8", errors="replace")
        err = result.stderr.decode("utf-8", errors="replace")
        text = out
        if err:
            text = f"{text}\n[stderr]\n{err}" if text else f"[stderr]\n{err}"
        text = (
            f"{text}\n[exit code {result.exit_code}]" if text else f"[exit code {result.exit_code}]"
        )
        context = load_settings().context
        return await bound_and_store(
            text,
            max_lines=context.tool_output_max_lines,
            max_bytes=context.tool_output_max_bytes,
        )

    async def start(self) -> str:
        """Start serving on 127.0.0.1 and return the MCP endpoint URL."""
        manager = StreamableHTTPSessionManager(app=self._mcp, stateless=True, json_response=True)
        token = self.token

        class _Auth:
            def __init__(self, app: Any) -> None:
                self.app = app

            async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
                if scope["type"] == "http":
                    headers = dict(scope.get("headers") or [])
                    supplied = headers.get(b"authorization", b"").decode("latin-1")
                    if not secrets.compare_digest(supplied, f"Bearer {token}"):
                        await PlainTextResponse("unauthorized", status_code=401)(
                            scope, receive, send
                        )
                        return
                await self.app(scope, receive, send)

        @contextlib.asynccontextmanager
        async def lifespan(_app: Starlette) -> Any:
            async with manager.run():
                yield

        app = Starlette(
            routes=[Mount("/mcp", app=manager.handle_request)],
            lifespan=lifespan,
        )
        app.add_middleware(_Auth)

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        self._sock = sock
        port = sock.getsockname()[1]
        config = uvicorn.Config(app, log_level="warning", lifespan="on")
        self._server = uvicorn.Server(config)
        self._serve_task = asyncio.create_task(self._server.serve(sockets=[sock]))
        for _ in range(200):
            if self._server.started:
                break
            if self._serve_task.done():
                self._serve_task.result()
            await asyncio.sleep(0.05)
        else:
            raise RuntimeError("ACP tool bridge did not start")
        self.url = f"http://127.0.0.1:{port}/mcp/"
        logger.info("ACP tool bridge serving %d tools at %s", len(self.tool_names), self.url)
        return self.url

    async def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._serve_task is not None:
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(self._serve_task, timeout=5)
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
        self._server = self._serve_task = self._sock = None


def _exec_timeout(value: Any) -> float:
    """The exec timeout an agent asked for, clamped; numbers sent as strings count too."""
    if isinstance(value, bool):
        return _DEFAULT_EXEC_TIMEOUT
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return _DEFAULT_EXEC_TIMEOUT
    if not seconds > 0:  # also rejects NaN
        return _DEFAULT_EXEC_TIMEOUT
    return min(seconds, _MAX_EXEC_TIMEOUT)


def _as_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if output is None:
        return ""
    if isinstance(output, dict | list):
        return json.dumps(output, ensure_ascii=False, default=str)
    kind = output.__class__.__name__
    if "Image" in kind:
        return "[image output omitted: the ACP backend returns text only]"
    return str(output)
