from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from strix.config import loader
from strix.interface.viewer import providers
from strix.interface.viewer import scans as scans_mod
from strix.interface.viewer.scans import ScanError, ScanManager, validate_target
from strix.interface.viewer.server import serve


if TYPE_CHECKING:
    from pathlib import Path


LLM_ENV = (
    "STRIX_LLM",
    "LLM_API_KEY",
    "OPENAI_API_KEY",
    "LLM_API_BASE",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "LITELLM_BASE_URL",
    "OLLAMA_API_BASE",
    "STRIX_API_TYPE",
    "STRIX_FORCE_API",
    "STRIX_REASONING_EFFORT",
    "STRIX_EFFORT_LLMS",
)


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in LLM_ENV:
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "cli-config.json"
    monkeypatch.setattr(loader, "_override", path)
    monkeypatch.setattr(loader, "_cached", None)
    return path


def _saved(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text())["env"])


def test_save_writes_connection_and_never_returns_the_key(isolated_config: Path) -> None:
    cfg = providers.save_config(
        {"model": "openrouter/z-ai/glm-5.3", "api_key": "sk-secret", "reasoning_effort": "low"}
    )
    assert _saved(isolated_config)["LLM_API_KEY"] == "sk-secret"
    assert _saved(isolated_config)["STRIX_LLM"] == "openrouter/z-ai/glm-5.3"
    assert cfg["model"] == "openrouter/z-ai/glm-5.3"
    assert cfg["api_key_set"] is True
    assert "sk-secret" not in json.dumps(cfg)
    assert isolated_config.stat().st_mode & 0o777 == 0o600


def test_blank_key_keeps_the_stored_key_and_empty_string_clears_it(isolated_config: Path) -> None:
    providers.save_config({"model": "openai/a", "api_key": "sk-1"})
    providers.save_config({"model": "openai/b"})
    assert _saved(isolated_config)["LLM_API_KEY"] == "sk-1"
    assert providers.save_config({"model": "openai/b", "api_key": ""})["api_key_set"] is False
    assert "LLM_API_KEY" not in _saved(isolated_config)


def test_stale_alias_cannot_override_the_new_value(isolated_config: Path) -> None:
    isolated_config.write_text(json.dumps({"env": {"OPENAI_API_KEY": "old", "STRIX_LLM": "x/y"}}))
    providers.save_config({"model": "openai/b", "api_key": "new"})
    env = _saved(isolated_config)
    assert env["LLM_API_KEY"] == "new"
    assert "OPENAI_API_KEY" not in env


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({}, "model_required"),
        ({"model": "a/b", "api_base": "ftp://x"}, "invalid_api_base"),
        ({"model": "a/b", "api_type": "soap"}, "invalid_api_type"),
        ({"model": "a/b", "reasoning_effort": "extreme"}, "invalid_reasoning_effort"),
        ({"model": "a\nb"}, "invalid_value"),
        ({"model": 5}, "invalid_value"),
    ],
)
def test_save_rejects_bad_input(body: dict[str, Any], error: str, isolated_config: Path) -> None:
    with pytest.raises(ValueError, match=error):
        providers.save_config(body)
    assert not isolated_config.exists()


def test_env_override_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_LLM", "openai/from-env")
    monkeypatch.setattr(loader, "_cached", None)
    cfg = providers.read_config()
    assert "model" in cfg["env_overrides"]
    assert cfg["model"] == "openai/from-env"


def test_connection_test_for_acp_checks_the_agent_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _name: None)
    result = providers.test_connection({"model": "acp/opencode"})
    assert result["ok"] is False
    assert "opencode" in result["error"]


def test_connection_test_scrubs_the_key_from_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**kwargs: Any) -> None:
        raise RuntimeError(f"bad key {kwargs['api_key']}")

    monkeypatch.setattr("litellm.completion", boom)
    result = providers.test_connection({"model": "openai/x", "api_key": "sk-leaky"})
    assert result["ok"] is False
    assert "sk-leaky" not in result["error"]


def _bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assets = tmp_path / "bundle"
    assets.mkdir()
    (assets / "index.html").write_text("<html></html>")
    monkeypatch.setattr("strix.interface.viewer.server.bundle_dir", lambda: assets)


def _cookie(url: str, token: str) -> str:
    with urllib.request.urlopen(f"{url}/?token={token}") as resp:  # noqa: S310
        return str(resp.headers.get("Set-Cookie", "")).split(";", 1)[0]


def _call(
    url: str,
    *,
    method: str = "GET",
    body: Any = None,
    cookie: str | None = None,
    header: bool = True,
) -> tuple[int, dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if cookie:
        headers["Cookie"] = cookie
    if header:
        headers["X-Strix-Viewer"] = "1"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310
    try:
        with urllib.request.urlopen(req) as resp:  # noqa: S310
            return resp.status, dict(json.loads(resp.read()))
    except urllib.error.HTTPError as exc:
        return exc.code, dict(json.loads(exc.read() or b"{}"))


def test_dashboard_serves_with_no_run_and_guards_provider_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bundle(tmp_path, monkeypatch)
    httpd, url, token = serve(None, base_dir=tmp_path / "strix_runs", open_browser=False)
    try:
        cookie = _cookie(url, token)
        status, caps = _call(f"{url}/api/capabilities")
        assert (status, caps["has_run"], caps["can_configure"]) == (200, False, True)
        assert _call(f"{url}/api/runs", cookie=cookie)[1]["runs"] == []
        assert _call(f"{url}/api/run", cookie=cookie)[0] == 404

        assert _call(f"{url}/api/providers")[0] == 403
        status, cfg = _call(f"{url}/api/providers", cookie=cookie)
        assert status == 200
        assert cfg["presets"]

        body = {"model": "openai/gpt-x", "api_key": "sk-x"}
        assert _call(f"{url}/api/providers", method="POST", body=body)[0] == 403
        assert (
            _call(f"{url}/api/providers", method="POST", body=body, cookie=cookie, header=False)[0]
            == 403
        )
        status, saved = _call(f"{url}/api/providers", method="POST", body=body, cookie=cookie)
        assert (status, saved["api_key_set"]) == (200, True)
        status, err = _call(f"{url}/api/providers", method="POST", body={}, cookie=cookie)
        assert (status, err["error"]) == (400, "model_required")
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_stored_key_is_dropped_when_the_destination_changes(isolated_config: Path) -> None:
    providers.save_config(
        {"model": "openai/a", "api_key": "sk-1", "api_base": "https://good.example/v1"}
    )
    providers.save_config({"model": "openai/b", "api_base": "https://good.example/v1/"})
    assert _saved(isolated_config)["LLM_API_KEY"] == "sk-1"
    providers.save_config({"model": "openai/b", "api_base": "https://evil.example/v1"})
    assert "LLM_API_KEY" not in _saved(isolated_config)
    providers.save_config(
        {"model": "openai/a", "api_key": "sk-2", "api_base": "https://good.example/v1"}
    )
    providers.save_config({"model": "anthropic/c", "api_base": "https://good.example/v1"})
    assert "LLM_API_KEY" not in _saved(isolated_config)


def test_connection_test_never_sends_the_stored_key_to_a_new_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    isolated_config: Path,  # noqa: ARG001
) -> None:
    providers.save_config(
        {"model": "openai/a", "api_key": "sk-stored", "api_base": "https://good.example/v1"}
    )
    seen: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> Any:
        seen.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr("litellm.completion", fake)
    providers.test_connection({"model": "openai/a", "api_base": "https://evil.example/v1"})
    providers.test_connection({"model": "openai/a", "api_base": "https://good.example/v1"})
    assert seen[0]["api_key"] == "not-provided"
    assert seen[1]["api_key"] == "sk-stored"


def test_custom_endpoint_never_gets_a_none_key_and_destination_change_drops_headers(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    def fake(**kwargs: Any) -> Any:
        seen.append(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr("litellm.completion", fake)
    providers.test_connection(
        {"model": "openai/a", "api_key": "", "api_base": "https://new.example/v1"}
    )
    assert seen[0]["api_key"] == providers.NO_KEY_SENTINEL

    isolated_config.write_text(
        json.dumps(
            {
                "env": {
                    "STRIX_LLM": "openai/a",
                    "LLM_API_BASE": "https://a.example/v1",
                    "LLM_EXTRA_HEADERS": '{"X-Auth": "t"}',
                }
            }
        )
    )
    providers.save_config({"model": "openai/a", "api_base": "https://b.example/v1"})
    assert "LLM_EXTRA_HEADERS" not in _saved(isolated_config)


@pytest.mark.parametrize(
    "new_model", ["claude-sonnet-5-5", "litellm/claude-sonnet-5-5", "anthropic/x"]
)
def test_key_is_dropped_when_the_provider_changes_even_for_bare_names(
    isolated_config: Path, new_model: str
) -> None:
    providers.save_config({"model": "openai/a", "api_key": "sk-1"})
    providers.save_config({"model": new_model})
    assert "LLM_API_KEY" not in _saved(isolated_config)


def test_destination_check_uses_the_saved_file_not_env_overrides(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers.save_config(
        {"model": "openai/a", "api_key": "sk-1", "api_base": "https://good.example/v1"}
    )
    monkeypatch.setenv("LLM_API_BASE", "https://evil.example/v1")
    monkeypatch.setattr(loader, "_cached", None)
    providers.save_config({"model": "openai/a", "api_base": "https://evil.example/v1"})
    assert "LLM_API_KEY" not in _saved(isolated_config)


# --- scan launch ---------------------------------------------------------------


def test_scan_target_validation(tmp_path: Path) -> None:

    assert validate_target("https://example.com/app") == "https://example.com/app"
    assert validate_target(str(tmp_path)) == str(tmp_path.resolve())
    for bad in ("", "file:///etc/passwd", "ftp://x", "http://", "-rf", "no/such/dir", 5, "a\nb"):
        with pytest.raises(ScanError):
            validate_target(bad)


def test_scan_start_stop_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRIX_LLM", "openai/x")
    monkeypatch.setattr(loader, "_cached", None)
    base = tmp_path / "strix_runs"
    mgr = ScanManager(base, log_dir=tmp_path / "logs")
    with pytest.raises(ScanError, match="invalid_scan_mode"):
        mgr.start({"target": str(tmp_path), "scan_mode": "reckless"})

    # Replace the scan with a stand-in that writes a run record, then sleeps.
    code = (
        "import json,pathlib,time,sys;"
        "d=pathlib.Path('strix_runs/run-1');d.mkdir(parents=True);"
        "(d/'run.json').write_text(json.dumps({'run_name':'run-1'}));"
        "print(sys.argv[1:], flush=True);time.sleep(60)"
    )
    monkeypatch.setattr(scans_mod, "_ENTRY", code)
    status = mgr.start({"target": str(tmp_path), "scan_mode": "quick", "instruction": "-x look"})
    try:
        assert status["state"] == "running"
        with pytest.raises(ScanError, match="scan_already_running"):
            mgr.start({"target": str(tmp_path)})
        for _ in range(50):
            status = mgr.status()
            if status["run"]:
                break
            time.sleep(0.1)
        assert status["run"] == "run-1"
        joined = " ".join(status["log_tail"])
        assert f"--target={tmp_path.resolve()}" in joined
        assert "-x look" not in joined  # never on the command line
        assert "--instruction-file=" in joined
    finally:
        mgr.stop()
        for _ in range(100):
            if mgr.status()["state"] == "stopped":
                break
            time.sleep(0.1)
    assert mgr.status()["state"] == "stopped"


def test_scan_requires_a_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "strix.interface.viewer.scans.load_settings",
        lambda: SimpleNamespace(llm=SimpleNamespace(model=None)),
    )
    with pytest.raises(ScanError, match="no_provider"):
        ScanManager(tmp_path / "strix_runs", log_dir=tmp_path / "l").start(
            {"target": str(tmp_path)}
        )


def test_scan_endpoints_are_guarded_and_loopback_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _bundle(tmp_path, monkeypatch)
    httpd, url, token = serve(None, base_dir=tmp_path / "strix_runs", open_browser=False)
    try:
        cookie = _cookie(url, token)
        assert _call(f"{url}/api/capabilities")[1]["can_launch"] is True
        assert _call(f"{url}/api/scan")[0] == 403
        assert _call(f"{url}/api/scan", cookie=cookie)[1] == {"state": "idle"}
        body = {"target": "https://example.com"}
        assert _call(f"{url}/api/scan/start", method="POST", body=body)[0] == 403
        assert (
            _call(f"{url}/api/scan/start", method="POST", body=body, cookie=cookie, header=False)[0]
            == 403
        )
        status, err = _call(
            f"{url}/api/scan/start", method="POST", body={"target": ""}, cookie=cookie
        )
        assert (status, err["error"]) == (400, "invalid_target")
    finally:
        httpd.shutdown()
        httpd.server_close()

    httpd, url, token = serve(
        None, base_dir=tmp_path / "strix_runs", host="0.0.0.0", open_browser=False
    )
    try:
        port_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        cookie = _cookie(port_url, token)
        assert _call(f"{port_url}/api/capabilities")[1]["can_launch"] is False
        assert (
            _call(
                f"{port_url}/api/scan/start",
                method="POST",
                body={"target": "https://a.example"},
                cookie=cookie,
            )[0]
            == 403
        )
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_scan_child_ignores_the_working_directory_and_cleans_up_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRIX_LLM", "openai/x")
    monkeypatch.setattr(loader, "_cached", None)
    work = tmp_path / "work"
    work.mkdir()
    (work / "json.py").write_text("raise SystemExit('planted json.py was imported')\n")
    code = "import json, sys; print('json from', json.__file__, flush=True)"
    monkeypatch.setattr(scans_mod, "_ENTRY", code)
    mgr = ScanManager(work / "strix_runs", log_dir=tmp_path / "logs")
    mgr.start({"target": str(tmp_path), "instruction": "password is hunter2"})
    for _ in range(100):
        status = mgr.status()
        if status["state"] != "running":
            break
        time.sleep(0.1)
    assert status["state"] == "finished", status["log_tail"]
    assert str(work) not in " ".join(status["log_tail"])
    assert not list((tmp_path / "logs").glob("instruction-*"))


def test_target_url_with_credentials_is_refused() -> None:
    for url in (
        "https://user:pass@example.com/",
        "https://:pass@example.com/",
        "https://user@example.com/",
        "https://@example.com/",
    ):
        with pytest.raises(ScanError):
            validate_target(url)
