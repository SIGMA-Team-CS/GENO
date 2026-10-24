"""Safe subprocess helpers. Commands are always argument lists (never shell=True)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional, Sequence

log = logging.getLogger(__name__)

COMMAND_NOT_FOUND = 127
COMMAND_TIMEOUT = 124


@dataclass(frozen=True)
class ShellResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def tool_exists(name: str) -> bool:
    return shutil.which(name) is not None


def run(
    cmd: Sequence[str],
    timeout: float = 10.0,
    input_text: Optional[str] = None,
) -> ShellResult:
    """Run a command and capture its output. Never raises."""
    log.debug("run: %s", list(cmd))
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            input=input_text,
            check=False,
        )
    except FileNotFoundError:
        return ShellResult(COMMAND_NOT_FOUND, "", f"{cmd[0]}: command not found")
    except subprocess.TimeoutExpired:
        return ShellResult(COMMAND_TIMEOUT, "", f"{cmd[0]}: timed out after {timeout}s")
    except OSError as exc:
        return ShellResult(1, "", str(exc))
    return ShellResult(proc.returncode, proc.stdout or "", proc.stderr or "")


def spawn_detached(cmd: Sequence[str]) -> bool:
    """Start a long-running GUI process fully detached from the agent."""
    log.debug("spawn: %s", list(cmd))
    try:
        subprocess.Popen(
            list(cmd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except (FileNotFoundError, OSError) as exc:
        log.warning("spawn failed for %s: %s", cmd[0], exc)
        return False
    return True
