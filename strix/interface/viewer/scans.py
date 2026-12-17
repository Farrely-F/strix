"""Start, watch and stop one local scan from the viewer.

The scan is the normal ``strix`` CLI run as a child process in the directory
that holds ``strix_runs``, so it behaves exactly like a scan started in a
terminal. Output goes to a log file whose tail the UI shows on failure.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from strix.config.loader import load_settings
from strix.core.paths import run_record_path
from strix.utils.secret_files import write_secret_text


SCAN_MODES = ("quick", "standard", "deep")
MAX_INSTRUCTION = 8000
MAX_TARGET = 2048
LOG_TAIL_LINES = 60
STOP_GRACE_S = 25

_ENTRY = "from strix.interface.main import main; main()"


class ScanError(ValueError):
    """A request the viewer refuses. ``str(exc)`` is a stable machine-readable code."""


def validate_target(raw: object) -> str:
    """A URL or an existing local path; never something an option parser could eat."""
    if not isinstance(raw, str):
        raise ScanError("invalid_target")
    target = raw.strip()
    if not target or len(target) > MAX_TARGET or "\n" in target or "\r" in target:
        raise ScanError("invalid_target")
    if "://" in target:
        parts = urlsplit(target)
        # Credentials in a URL would show up in the process list; put them in the
        # instructions instead (those go through a private file).
        if parts.scheme not in {"http", "https"} or not parts.hostname or "@" in parts.netloc:
            raise ScanError("invalid_target")
        return target
    path = Path(target).expanduser()
    if not path.exists():
        raise ScanError("target_not_found")
    return str(path.resolve())


def _run_names(base_dir: Path) -> set[str]:
    if not base_dir.is_dir():
        return set()
    return {c.name for c in base_dir.iterdir() if run_record_path(c).is_file()}


class ScanManager:
    """At most one scan at a time."""

    def __init__(self, base_dir: Path, log_dir: Path | None = None) -> None:
        self.base_dir = base_dir
        self.log_dir = log_dir or Path.home() / ".strix" / "ui-scans"
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_path: Path | None = None
        self._log_file: IO[bytes] | None = None
        self._target = ""
        self._mode = ""
        self._started = 0.0
        self._before: set[str] = set()
        self._run: str | None = None
        self._stopping = False
        self._instruction_file: Path | None = None

    def _running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self, body: dict[str, Any]) -> dict[str, Any]:
        target = validate_target(body.get("target"))
        mode = body.get("scan_mode") or "deep"
        if mode not in SCAN_MODES:
            raise ScanError("invalid_scan_mode")
        instruction = body.get("instruction") or ""
        if not isinstance(instruction, str) or len(instruction) > MAX_INSTRUCTION:
            raise ScanError("invalid_instruction")
        if not load_settings().llm.model:
            raise ScanError("no_provider")
        with self._lock:
            if self._running():
                raise ScanError("scan_already_running")
            self._close_log()
            self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._log_path = self.log_dir / f"scan-{int(time.time())}.log"
            self._log_file = self._log_path.open("wb")
            # ``--opt=value`` keeps a value starting with "-" from being read as an option.
            # -P keeps the working directory (a project the user may not trust) off
            # the child's import path.
            argv = [
                sys.executable,
                "-P",
                "-c",
                _ENTRY,
                "-n",
                f"--target={target}",
                f"--scan-mode={mode}",
            ]
            if instruction.strip():
                # Instructions can hold credentials; keep them out of the process list.
                self._instruction_file = self.log_dir / f"instruction-{int(time.time())}.txt"
                write_secret_text(self._instruction_file, instruction.strip())
                argv.append(f"--instruction-file={self._instruction_file}")
            cwd = self.base_dir.parent
            cwd.mkdir(parents=True, exist_ok=True)
            self._before = _run_names(self.base_dir)
            self._proc = subprocess.Popen(  # noqa: S603  # nosec B603 - fixed argv, no shell
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "NO_COLOR": "1"},
            )
            self._target, self._mode = target, mode
            self._started, self._run, self._stopping = time.time(), None, False
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return self.status()
            self._stopping = True
        # SIGINT first so the scan cleans up its sandbox, as with Ctrl-C.
        self._signal(proc, signal.SIGINT)
        threading.Thread(target=self._escalate, args=(proc,), daemon=True).start()
        return self.status()

    @staticmethod
    def _signal(proc: subprocess.Popen[bytes], sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)

    def _escalate(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._signal(proc, signal.SIGKILL)

    def shutdown(self) -> None:
        """Called when the viewer stops: do not leave a scan the user cannot see."""
        if self._running() and self._proc is not None:
            self._signal(self._proc, signal.SIGINT)

    def _close_log(self) -> None:
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        if self._instruction_file is not None and not self._running():
            self._instruction_file.unlink(missing_ok=True)
            self._instruction_file = None

    def _tail(self) -> list[str]:
        if self._log_path is None or not self._log_path.is_file():
            return []
        with self._log_path.open("rb") as fh:
            lines = deque(fh, maxlen=LOG_TAIL_LINES)
        return [line.decode("utf-8", "replace").rstrip() for line in lines]

    def status(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is None:
                return {"state": "idle"}
            code = self._proc.poll()
            if self._run is None:
                new = _run_names(self.base_dir) - self._before
                if new:
                    self._run = max(
                        new, key=lambda n: run_record_path(self.base_dir / n).stat().st_mtime
                    )
            if code is None:
                state = "stopping" if self._stopping else "running"
            else:
                state = "stopped" if self._stopping else ("finished" if code == 0 else "failed")
                self._close_log()
            return {
                "state": state,
                "exit_code": code,
                "target": self._target,
                "scan_mode": self._mode,
                "run": self._run,
                "started_at": self._started,
                "log_tail": self._tail(),
            }
