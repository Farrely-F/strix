"""A tiny ACP agent for tests: on prompt it calls Strix's MCP tools, then ends its turn.

``FAKE_ACP_MODE`` makes it misbehave: ``stderr_flood`` writes far more to stderr
than a pipe holds before answering, ``die_on_prompt`` exits mid-turn, and
``hang_init`` never answers the handshake.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, Agent, run_agent
from acp.schema import InitializeResponse, NewSessionResponse, PromptResponse
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


class FakeAgent(Agent):
    def __init__(self) -> None:
        self._servers: list[Any] = []
        self.meta: dict[str, Any] = {}

    def on_connect(self, conn: Any) -> None:
        pass

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:  # noqa: ARG002
        mode = os.environ.get("FAKE_ACP_MODE")
        if mode == "hang_init":
            await asyncio.Event().wait()
        if mode == "stderr_flood":
            sys.stderr.write("log line from the agent\n" * 20000)
            sys.stderr.flush()
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(
        self,
        cwd: str,  # noqa: ARG002
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,
    ) -> NewSessionResponse:
        self._servers = list(mcp_servers or [])
        self.meta = kwargs
        return NewSessionResponse(session_id="s1")

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> PromptResponse:  # noqa: ARG002
        if os.environ.get("FAKE_ACP_MODE") == "die_on_prompt":
            sys.stderr.write("fatal: model crashed\n")
            sys.stderr.flush()
            os._exit(3)
        server = self._servers[0]
        headers = {h.name: h.value for h in server.headers}
        async with (
            streamablehttp_client(server.url, headers=headers) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            ran = await session.call_tool(
                "exec_command", {"cmd": "echo hi", "workdir": "/workspace"}
            )
            fin = await session.call_tool("finish_scan", {})
            self_report = {
                "tools": tools,
                "exec": ran.content[0].text,  # type: ignore[union-attr]
                "finish": fin.content[0].text,  # type: ignore[union-attr]
                "meta": self.meta,
            }
        Path(self._out).write_text(json.dumps(self_report), encoding="utf-8")  # type: ignore[attr-defined]
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        pass


if __name__ == "__main__":
    agent = FakeAgent()
    agent._out = sys.argv[1]  # type: ignore[attr-defined]
    asyncio.run(run_agent(agent))
