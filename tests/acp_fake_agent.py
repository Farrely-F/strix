"""A tiny ACP agent for tests: on prompt it calls Strix's MCP tools, then ends its turn."""

from __future__ import annotations

import asyncio
import json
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
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(  # noqa: ARG002
        self, cwd: str, mcp_servers: list[Any] | None = None, **kwargs: Any
    ) -> NewSessionResponse:
        self._servers = list(mcp_servers or [])
        self.meta = kwargs
        return NewSessionResponse(session_id="s1")

    async def prompt(self, prompt: list[Any], session_id: str, **kwargs: Any) -> PromptResponse:  # noqa: ARG002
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
    import sys

    agent = FakeAgent()
    agent._out = sys.argv[1]  # type: ignore[attr-defined]
    asyncio.run(run_agent(agent))
