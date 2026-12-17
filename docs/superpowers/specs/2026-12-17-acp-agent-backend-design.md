# ACP agent backend (Claude Code, opencode, pi) — design

Status: draft, awaiting approval. Decided by the user delegating to an Opus 5.5 (medium) consult; the choices below are that consult's recommendation, adopted as my calls.

## Intent
Let a Strix scan run on an agent the user already has (Claude Code, opencode, pi) over the Agent Client Protocol, instead of only an API-key provider (OpenRouter, Vercel AI Gateway). The user has not said why. Assumed: reuse existing logins/subscriptions and/or those agents' own abilities. Unconfirmed.

## Key finding
ACP is client→agent. The agent runs its own loop and tools; a client cannot send tool schemas and get tool calls back. So an ACP agent cannot be a `Model` behind Strix's loop without parsing tool calls out of text (fragile, two competing histories). It has to be the worker.

## Approaches
1. **ACP agent as a `Model`** (Strix loop kept). Rejected: fights the agent's own prompt/tools, breaks on vendor updates.
2. **ACP agent as the runner backend; Strix is the ACP client and serves its tools over MCP.** Chosen: the only shape that fits the protocol.
3. **Hybrid** (Strix loop on top, ACP agents as sub-agents). Natural follow-up to 2; needs 2's MCP bridge first. Out of scope now.

## Design
- Route by model prefix, like `chatgpt/` in `strix/config/codex.py`: `acp/claude`, `acp/opencode`, `acp/pi`.
- Branch in `strix/core/execution.py` `run_agent_loop`, not in `StrixProvider.get_model`.
- Strix spawns the agent subprocess (`claude-agent-acp`, `opencode acp`, `pi-acp`) and passes a localhost HTTP MCP server in `session/new` exposing Strix's tools: sandbox shell/fs, proxy, browser, reporting, coverage, notes, todo, finish.
- Client capabilities: fs and terminal off. Every `session/request_permission` for non-Strix tools is denied. The agent's built-in host tools (Read/Grep/Glob etc.) must be disabled at the adapter level, not only denied at runtime.
- The MCP server re-applies `core/action_approvals.check_action` and budget hooks itself, and drives the sandbox session itself, because those gates only fire inside the SDK Runner today.

## Goals
- A scan with a root agent runs end to end on Claude Code via ACP, finds and reports vulnerabilities, and finishes.
- Scope/approval checks are no weaker than on the existing path.

## Non-goals (first slice)
Sub-agents (`agents_graph`), `--resume`, cost/budget tracking, compaction, opencode, pi.

## Anti-goals
- The agent reading or writing host files during a scan.
- Silently bypassing action approvals or scope authorization.

## Constraints and risks
1. Approval/budget gates bypassed unless re-implemented in the MCP server (hardest part).
2. Host escape through the agent's built-in tools.
3. MCP support varies: Claude adapter and opencode accept `mcpServers`; upstream `pi-acp` ignores them (only the `@geohar/pi-acp` fork passes them on), so pi is second tier.
4. Lost features listed under non-goals; ACP usage reporting is thin.
5. Terms of service: Anthropic's Agent SDK terms restrict offering claude.ai login inside third-party products. Check each vendor's terms before shipping.

## First slice
Root agent only, Claude Code adapter only. `agent-client-protocol` Python package (confirm current client support). In-process HTTP MCP server on the `mcp` package (already an `openai-agents` dependency) wrapping sandbox shell, `create_vulnerability_report`, `finish_scan`, with `check_action` enforced. Plain-text session updates to the TUI. Session ends on `finish`.

## Left to the builder
Exact MCP tool wrapping, adapter settings for disabling built-in tools, config/env names, TUI rendering of updates, tests.

## Open question for the user
Why ACP: subscription reuse, or the agents' own abilities? The design above holds for both, but if it is only subscription reuse the terms check (risk 5) comes first and may change the plan.
