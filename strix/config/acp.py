"""ACP (Agent Client Protocol) agent backends: ``STRIX_LLM=acp/<agent>``.

An ACP agent (Claude Code, opencode, pi) runs its own loop, so Strix cannot use
it as a completion ``Model``. With an ``acp/`` model Strix instead launches the
agent as a subprocess, acts as its ACP client, and serves Strix's own tools to
it over a local MCP server. Claude Code runs through the official
``@agentclientprotocol/claude-agent-acp`` adapter, which is built on Anthropic's
Claude Agent SDK and uses the user's own Claude Code installation and login.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
from dataclasses import dataclass


logger = logging.getLogger(__name__)

ACP_PREFIX = "acp/"

_COMMAND_ENV = "STRIX_ACP_COMMAND"


@dataclass(frozen=True)
class AcpAgentSpec:
    """How to launch one ACP agent and which model it should use, if any."""

    name: str
    command: tuple[str, ...]
    env: tuple[tuple[str, str], ...] = ()
    model: str | None = None
    # True only for the official Claude adapter launched by Strix itself, whose
    # built-in host tools Strix switches off. A custom STRIX_ACP_COMMAND may be
    # any agent, so it is never assumed to be isolated.
    isolated: bool = False


class AcpConfigError(ValueError):
    """The ``acp/`` model name or its launch command cannot be used."""


def acp_agent_name(model_name: str | None) -> str | None:
    """The agent behind an ``acp/<agent>[/<model>]`` STRIX_LLM, or None."""
    name = (model_name or "").strip()
    if not name.lower().startswith(ACP_PREFIX):
        return None
    agent = name[len(ACP_PREFIX) :].split("/", 1)[0].strip().lower()
    return agent or None


def is_acp_model(model_name: str | None) -> bool:
    return acp_agent_name(model_name) is not None


def _claude_command() -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    env: list[tuple[str, str]] = []
    claude = shutil.which("claude")
    if claude:
        # Reuse the user's own Claude Code install (and its login) rather than
        # the copy bundled with the adapter.
        env.append(("CLAUDE_CODE_EXECUTABLE", claude))
    adapter = shutil.which("claude-agent-acp")
    if adapter:
        return (adapter,), tuple(env)
    npx = shutil.which("npx")
    if npx is None:
        raise AcpConfigError(
            "acp/claude needs the Claude Code ACP adapter: run "
            "`npm install -g @agentclientprotocol/claude-agent-acp` (or install Node.js "
            "so Strix can run it with npx)."
        )
    return (npx, "-y", "@agentclientprotocol/claude-agent-acp"), tuple(env)


_OPENCODE_CONFIG_ENV = "OPENCODE_CONFIG_CONTENT"
# opencode's own host tools (permission actions). Denied in every opencode agent,
# subagents included, so the agent works through Strix's MCP tools; ``execute``
# (opencode's wrapper that runs MCP tools) stays allowed. opencode otherwise runs
# host shell commands without asking, and its subagents probe the host for the target.
_OPENCODE_DENIED_ACTIONS = (
    "shell",
    "bash",
    "read",
    "edit",
    "write",
    "apply_patch",
    "glob",
    "grep",
    "list",
    "lsp",
    "subagent",
    "task",
    "webfetch",
    "websearch",
    "external_directory",
    # Asks the user through the opencode UI, which an ACP scan never answers.
    "question",
)


def _opencode_env() -> tuple[tuple[str, str], ...]:
    """``OPENCODE_CONFIG_CONTENT`` that denies opencode's host tools, merged with the user's."""
    rules: list[object] = [
        {"action": action, "resource": "*", "effect": "deny"} for action in _OPENCODE_DENIED_ACTIONS
    ]
    config: dict[str, object] = {}
    existing = os.environ.get(_OPENCODE_CONFIG_ENV, "").strip()
    if existing:
        try:
            parsed = json.loads(existing)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            config = parsed
        else:
            logger.warning("Ignoring %s: it is not a JSON object", _OPENCODE_CONFIG_ENV)
    previous = config.get("permissions")
    config["permissions"] = [*(previous if isinstance(previous, list) else []), *rules]
    return ((_OPENCODE_CONFIG_ENV, json.dumps(config)),)


def _binary_command(binary: str, *args: str, hint: str) -> tuple[str, ...]:
    path = shutil.which(binary)
    if path is None:
        raise AcpConfigError(f"`{binary}` was not found on PATH. {hint}")
    return (path, *args)


def resolve_agent(model_name: str) -> AcpAgentSpec:
    """The launch spec for an ``acp/`` model name. ``STRIX_ACP_COMMAND`` overrides the command."""
    agent = acp_agent_name(model_name)
    if agent is None:
        raise AcpConfigError(f"{model_name!r} is not an acp/ model")
    parts = model_name.strip().split("/", 2)
    model = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None

    override = os.environ.get(_COMMAND_ENV, "").strip()
    if override:
        claude = shutil.which("claude") if agent == "claude" else None
        override_env: tuple[tuple[str, str], ...] = (
            (("CLAUDE_CODE_EXECUTABLE", claude),) if claude else ()
        )
        if agent == "opencode":
            override_env = _opencode_env()
        return AcpAgentSpec(agent, tuple(shlex.split(override)), override_env, model)
    if agent == "claude":
        command, env = _claude_command()
        return AcpAgentSpec(agent, command, env, model, isolated=True)
    if agent == "opencode":
        command = _binary_command(
            "opencode", "acp", hint="Install opencode (https://opencode.ai) to use acp/opencode."
        )
        return AcpAgentSpec(agent, command, _opencode_env(), model)
    if agent == "pi":
        command = _binary_command(
            "pi-acp",
            hint="Install an ACP adapter for pi (e.g. `npm install -g pi-acp`) to use acp/pi.",
        )
        return AcpAgentSpec(agent, command, (), model)
    raise AcpConfigError(
        f"Unknown ACP agent {agent!r}. Use acp/claude, acp/opencode or acp/pi, "
        f"or set {_COMMAND_ENV} to a custom ACP agent command."
    )
