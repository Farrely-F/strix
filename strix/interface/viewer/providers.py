"""Local LLM provider configuration for the viewer's Providers tab.

Reads and writes the same ``~/.strix/cli-config.json`` the CLI uses, so a
provider saved here is what ``strix`` runs with. API keys are write-only: they
are never returned to the browser, only whether one is stored.
"""

from __future__ import annotations

import os
import re
from typing import Any

from strix.config.acp import AcpConfigError, is_acp_model, resolve_agent
from strix.config.loader import (
    config_path,
    llm_field_aliases,
    load_settings,
    read_saved_env,
    save_env_values,
)
from strix.config.models import credentials_route


PRESETS: list[dict[str, Any]] = [
    {
        "id": "openai",
        "label": "OpenAI",
        "model": "openai/gpt-6.1-sol",
        "api_base": "",
        "needs_key": True,
    },
    {
        "id": "anthropic",
        "label": "Anthropic",
        "model": "anthropic/claude-sonnet-5-5",
        "api_base": "",
        "needs_key": True,
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "model": "openrouter/z-ai/glm-5.3",
        "api_base": "",
        "needs_key": True,
    },
    {
        "id": "vercel",
        "label": "Vercel AI Gateway",
        "model": "vercel_ai_gateway/zai/glm-5.3",
        "api_base": "",
        "needs_key": True,
    },
    {
        "id": "ollama",
        "label": "Ollama (local)",
        "model": "ollama/qwen3-vl",
        "api_base": "http://localhost:11434",
        "needs_key": False,
    },
    {
        "id": "custom",
        "label": "Custom OpenAI-compatible endpoint",
        "model": "openai/your-model",
        "api_base": "https://your-gateway.example/v1",
        "needs_key": True,
    },
    {
        "id": "acp-claude",
        "label": "Claude Code (ACP)",
        "model": "acp/claude",
        "api_base": "",
        "needs_key": False,
    },
    {
        "id": "acp-opencode",
        "label": "opencode (ACP)",
        "model": "acp/opencode",
        "api_base": "",
        "needs_key": False,
    },
    {
        "id": "acp-pi",
        "label": "pi (ACP)",
        "model": "acp/pi",
        "api_base": "",
        "needs_key": False,
    },
]

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
API_TYPES = ("responses", "chat_completions")

NO_KEY_SENTINEL = "not-provided"
_MAX_FIELD = 2048
_TEST_TIMEOUT_S = 30


def _env_overrides() -> list[str]:
    """Settings an environment variable currently overrides (it wins over the file)."""
    present = {k.upper() for k in os.environ}
    fields = {
        "model": ["STRIX_LLM"],
        "api_key": llm_field_aliases("api_key"),
        "api_base": llm_field_aliases("api_base"),
        "api_type": llm_field_aliases("api_type"),
        "reasoning_effort": ["STRIX_REASONING_EFFORT"],
    }
    return [name for name, aliases in fields.items() if present.intersection(aliases)]


def read_config() -> dict[str, Any]:
    """The current provider configuration, with the API key reduced to a flag."""
    llm = load_settings().llm
    return {
        "model": llm.model or "",
        "api_base": llm.api_base or "",
        "api_type": llm.api_type or "",
        "reasoning_effort": llm.reasoning_effort,
        "api_key_set": bool(llm.api_key),
        "env_overrides": _env_overrides(),
        "config_path": str(config_path()),
        "presets": PRESETS,
        "reasoning_efforts": list(REASONING_EFFORTS),
        "api_types": list(API_TYPES),
    }


def _clean(value: Any, *, limit: int = _MAX_FIELD) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("invalid_value")  # noqa: TRY004
    value = value.strip()
    if len(value) > limit or "\n" in value or "\r" in value:
        raise ValueError("invalid_value")
    return str(value)


def save_config(body: dict[str, Any]) -> dict[str, Any]:  # noqa: PLR0912
    """Validate ``body`` and write it to the saved config. Raises ValueError."""
    model = _clean(body.get("model"))
    if not model:
        raise ValueError("model_required")
    api_base = _clean(body.get("api_base")) or ""
    if api_base and not re.match(r"^https?://", api_base):
        raise ValueError("invalid_api_base")
    api_type = _clean(body.get("api_type")) or ""
    if api_type and api_type not in API_TYPES:
        raise ValueError("invalid_api_type")
    effort = _clean(body.get("reasoning_effort")) or ""
    if effort and effort not in REASONING_EFFORTS:
        raise ValueError("invalid_reasoning_effort")
    # None keeps the stored key; "" clears it; anything else replaces it.
    api_key = _clean(body.get("api_key"), limit=8192)

    updates: dict[str, Any] = {}
    for name, value in (("model", model), ("api_base", api_base), ("api_type", api_type)):
        for alias in llm_field_aliases(name):
            updates[alias] = None
        updates[llm_field_aliases(name)[0]] = value or None
    if api_key is not None:
        for alias in llm_field_aliases("api_key"):
            updates[alias] = None
        updates[llm_field_aliases("api_key")[0]] = api_key or None
    # Stored credentials belong to the destination they were saved with. If the
    # provider or base URL changes, drop the stored key (unless a new one is
    # typed) and the stored headers/body, which can carry auth too.
    saved_model, saved_base = _saved_connection()
    if not _same_destination(model, api_base, saved_model, saved_base):
        if api_key is None:
            for alias in llm_field_aliases("api_key"):
                updates[alias] = None
        for name in ("extra_headers", "extra_body"):
            for alias in llm_field_aliases(name):
                updates[alias] = None
    # A model change makes the stored per-effort sub-agent models stale.
    if model != (read_saved_env().get("STRIX_LLM") or ""):
        for alias in llm_field_aliases("effort_models"):
            updates[alias] = None
    updates["STRIX_REASONING_EFFORT"] = effort or None
    save_env_values(updates)
    return read_config()


def _has_explicit_provider(model: str) -> bool:
    name = model.strip().lower().removeprefix("litellm/").removeprefix("any-llm/")
    return "/" in name


def _same_destination(model: str, api_base: str, saved_model: str, saved_base: str) -> bool:
    """True when ``model``/``api_base`` send to the same place the stored key belongs to.

    A bare model name (no ``provider/``) is routed by litellm from the name, so
    it only counts as the same destination when it is the saved name itself.
    """
    if not saved_model or api_base.rstrip("/") != saved_base.rstrip("/"):
        return False
    if model.strip() == saved_model.strip():
        return True
    return (
        _has_explicit_provider(model)
        and _has_explicit_provider(saved_model)
        and credentials_route(model) == credentials_route(saved_model)
    )


def _saved_connection() -> tuple[str, str]:
    """Model and API base as recorded in the config file (not env overrides)."""
    env = read_saved_env()

    def first(name: str) -> str:
        return next(
            (str(env[a]) for a in llm_field_aliases(name) if env.get(a)),
            "",
        )

    return first("model"), first("api_base")


def _scrub(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text[:600]


def test_connection(body: dict[str, Any]) -> dict[str, Any]:
    """Check the typed (or saved) provider settings without saving them."""
    llm = load_settings().llm
    model = _clean(body.get("model")) or llm.model or ""
    if not model:
        return {"ok": False, "error": "Enter a model first."}
    if is_acp_model(model):
        try:
            spec = resolve_agent(model)
        except AcpConfigError as exc:
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "detail": f"Agent command found ({' '.join(spec.command[:2])}). "
            "It is started when a scan runs.",
        }
    typed_key = _clean(body.get("api_key"), limit=8192)
    typed_base = _clean(body.get("api_base"))
    api_base = typed_base if typed_base is not None else llm.api_base or ""
    if typed_key is not None:
        api_key: str | None = typed_key
    elif _same_destination(model, api_base, llm.model or "", llm.api_base or ""):
        api_key = llm.api_key
    else:
        api_key = None
    if api_base and not api_key:
        # Never let litellm fall back to a key from the environment for a custom
        # endpoint; a keyless local server ignores this placeholder.
        api_key = NO_KEY_SENTINEL
    secrets = [api_key or ""]
    try:
        import litellm  # noqa: PLC0415

        response = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=16,
            timeout=_TEST_TIMEOUT_S,
            api_key=api_key or None,
            api_base=api_base or None,
        )
        reply = (response.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001 - any provider failure is a test result
        return {"ok": False, "error": _scrub(f"{type(exc).__name__}: {exc}", secrets)}
    return {"ok": True, "detail": f"Model replied: {reply[:80] or '(empty reply)'}"}
