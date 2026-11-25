"""TOOL: run_shell_script

Runs real Bash scripts (including `if`, `for`, `while`, variables, pipes, `&&`,
`||`, `~`, and `#` comments) written by the AI on Ubuntu/Linux.

Safety model (simple & practical):
    1. DENY : Catastrophic system/disk destroyers (`dd`, `mkfs`, `fdisk`,
              `parted`, `wipefs`, `shred`), fork bombs, secret credential files
              (`.env`, `.ssh`, `/etc/shadow`), and root nukes (`rm -rf /`,
              `chmod -R 777 /`, `kill -9 1`).
    2. ASK  : Anything that modifies files/system state, runs code/build tools
              (`python3`, `node`, `npm`, `pip`, `make`, `cargo`, `go`, ...),
              uses `sudo`, or writes to files via `>` / `>>`.
              Requires `confirm(script) -> bool` before execution.
    3. RUN  : Everything else (read-only commands, loops, `if` checks, pipes,
              `2>/dev/null`, etc.) executes directly via `bash -c`.

Parameters:
    script  (str)       : Bash script string to execute.
    timeout (int|float) : Seconds before killing the script (default: 10, max: 120).
    cwd     (str|Path)  : Working directory (default: current directory).
    confirm (Callable)  : `confirm(script) -> bool` called before modifying scripts.
                          If omitted, modifying scripts return `needs_confirmation`.

Returns:
    {
        "status": "ok" | "error" | "denied" | "needs_confirmation" | "rejected" | "timeout",
        "reason": str,
        "stdout": str,
        "stderr": str,
        "returncode": int | None,
    }
"""

from __future__ import annotations

import os
import re
import shlex
import signal
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

MAX_SCRIPT_LENGTH: int = 4000
MAX_OUTPUT_CHARS: int = 10000
DEFAULT_TIMEOUT: float = 10.0
MAX_TIMEOUT: float = 120.0

# Catastrophic disk/partition tools that should never run via AI shell scripts
DENY_COMMANDS: frozenset[str] = frozenset(
    {
        "dd",
        "mkfs",
        "fdisk",
        "parted",
        "wipefs",
        "shred",
    }
)

# Commands that modify files/system state or execute user code/builds -> ASK first
ASK_COMMANDS: frozenset[str] = frozenset(
    {
        # Privilege escalation
        "sudo",
        "su",
        # File & permission modifications
        "rm",
        "rmdir",
        "mv",
        "cp",
        "mkdir",
        "touch",
        "ln",
        "chmod",
        "chown",
        "chgrp",
        "truncate",
        "tee",
        "tar",
        "zip",
        "unzip",
        "gzip",
        "gunzip",
        "rsync",
        # Processes, services & power
        "kill",
        "pkill",
        "killall",
        "systemctl",
        "service",
        "reboot",
        "poweroff",
        "shutdown",
        # Package & system administration
        "apt",
        "apt-get",
        "dpkg",
        "snap",
        "flatpak",
        "ufw",
        "crontab",
        "useradd",
        "userdel",
        "usermod",
        "passwd",
        "mount",
        "umount",
        # Network & desktop actions
        "nmcli",
        "bluetoothctl",
        "curl",
        "wget",
        "xdg-open",
        "xdotool",
        "gnome-screenshot",
        "scrot",
        # Developer runtimes, package managers & build tools
        "python",
        "python3",
        "pip",
        "pip3",
        "node",
        "nodejs",
        "npm",
        "npx",
        "yarn",
        "pnpm",
        "perl",
        "ruby",
        "php",
        "lua",
        "go",
        "cargo",
        "rustc",
        "gcc",
        "g++",
        "make",
        "cmake",
        "java",
        "javac",
        "docker",
    }
)

# Read-only git subcommands that don't need confirmation
_GIT_READONLY_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "log", "diff", "show", "branch", "tag", "rev-parse", "remote"}
)

# Bash syntax keywords skipped when finding command names
_BASH_KEYWORDS: frozenset[str] = frozenset(
    {
        "if",
        "then",
        "elif",
        "else",
        "fi",
        "for",
        "in",
        "do",
        "done",
        "while",
        "until",
        "case",
        "esac",
        "select",
        "function",
        "time",
        "coproc",
        "!",
        "{",
        "}",
        "(",
        ")",
        "[",
        "]",
        "[[",
        "]]",
    }
)

_CRITICAL_ROOTS: frozenset[str] = frozenset(
    {"/", "/*", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/proc", "/root", "/sbin", "/sys", "/usr", "/var"}
)

_PROTECTED_PROCESSES: frozenset[str] = frozenset(
    {"init", "systemd", "sshd", "dbus-daemon", "xorg", "gnome-shell"}
)

_FORK_BOMB_RE = re.compile(r":\s*\(\s*\)\s*\{")
_SECRET_PATHS_RE = re.compile(
    r"(^|[\s/\"'=])\.(ssh|env|gnupg|aws)(/|$|[\s\"'\.])"
    r"|(^|[\s\"'=])/(root|etc/shadow|etc/gshadow|etc/sudoers)(/|$|[\s\"'])",
    re.IGNORECASE,
)
_VAR_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Matches `>` or `>>` output redirections and captures the target
_REDIRECT_OUT_RE = re.compile(r"(?:[0-9&]*)>>?\s*([^\s;|&)]+)")
_HARMLESS_REDIRECT_TARGETS = frozenset({"/dev/null", "&1", "&2"})


def _result(
    status: str,
    reason: str = "",
    stdout: str = "",
    stderr: str = "",
    returncode: Optional[int] = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "reason": reason,
        "stdout": stdout[:MAX_OUTPUT_CHARS],
        "stderr": stderr[:MAX_OUTPUT_CHARS],
        "returncode": returncode,
    }


def _strip_comments(script: str) -> str:
    """Remove `# ...` comments outside quotes while preserving line breaks."""
    cleaned_lines: list[str] = []
    for line in script.splitlines():
        in_single = False
        in_double = False
        escaped = False
        out: list[str] = []
        for idx, ch in enumerate(line):
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\" and not in_single:
                out.append(ch)
                escaped = True
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                out.append(ch)
            elif ch == '"' and not in_single:
                in_double = not in_double
                out.append(ch)
            elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
                break
            else:
                out.append(ch)
        cleaned_lines.append("".join(out))
    return "\n".join(cleaned_lines)


def _extract_command_segments(script_no_comments: str) -> list[list[str]]:
    """Split a Bash script into rough command segments for safety inspection."""
    # Expand `$(...)` and backtick contents into separate segments so inner commands are inspected too
    normalized = script_no_comments.replace("$(", " ; ").replace("`", " ; ")

    segments: list[list[str]] = []
    # Split on unquoted command separators: `;`, `\n`, `|`, `&&`, `||`, `&`
    buf: list[str] = []
    in_single = False
    in_double = False
    escaped = False

    def flush() -> None:
        raw = "".join(buf).strip()
        buf.clear()
        if not raw:
            return
        try:
            tokens = shlex.split(raw, posix=True)
        except ValueError:
            tokens = raw.split()
        if tokens:
            segments.append(tokens)

    for ch in normalized:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if ch == "\\" and not in_single:
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch in ";\n|&()" and not in_single and not in_double:
            flush()
        else:
            buf.append(ch)
    flush()
    return segments


def _has_file_write_redirect(script_no_comments: str) -> bool:
    """Return True if script uses `>` or `>>` to write to anything other than /dev/null or &1/&2."""
    # Strip quoted strings so `echo "a > b"` does not trigger redirect detection
    unquoted = re.sub(r"'[^']*'|\"(?:\\.|[^\"\\])*\"", "", script_no_comments)
    for match in _REDIRECT_OUT_RE.finditer(unquoted):
        target = match.group(1).strip()
        if target not in _HARMLESS_REDIRECT_TARGETS:
            return True
    return False


def _is_critical_root(path_arg: str) -> bool:
    cleaned = path_arg.strip()
    if cleaned in _CRITICAL_ROOTS:
        return True
    normalized = cleaned.rstrip("/") or "/"
    return normalized in _CRITICAL_ROOTS


def _inspect_segment(tokens: list[str]) -> tuple[Optional[str], bool]:
    """Inspect a single command token list. Returns `(denial_reason_or_None, needs_confirm)`."""
    idx = 0
    # Skip bash keywords (`if`, `then`, `do`, `elif`, `!`, etc.) and `VAR=val` prefixes
    while idx < len(tokens) and (
        tokens[idx] in _BASH_KEYWORDS or _VAR_ASSIGN_RE.match(tokens[idx])
    ):
        # Skip `for <var> in ...` header completely (not a command)
        if tokens[idx] in {"for", "select", "case"}:
            return None, False
        idx += 1

    if idx >= len(tokens):
        return None, False

    cmd = Path(tokens[idx]).name  # catches `/usr/bin/python3` as `python3`
    args = tokens[idx + 1 :]

    if cmd in DENY_COMMANDS:
        return f"'{cmd}' is not allowed in shell scripts", False

    # Inspect inner command after `sudo`
    if cmd == "sudo":
        inner_idx = 0
        while inner_idx < len(args) and args[inner_idx].startswith("-"):
            if args[inner_idx] in {"-u", "-g", "-C", "-p", "-r", "-t"}:
                inner_idx += 2
            else:
                inner_idx += 1
        if inner_idx < len(args):
            inner_denial, _ = _inspect_segment(args[inner_idx:])
            if inner_denial is not None:
                return inner_denial, True
        return None, True

    # Catastrophic `rm` guard
    if cmd == "rm":
        targets = [a for a in args if not a.startswith("-")]
        for target in targets:
            if _is_critical_root(target):
                return f"rm: refusing to delete critical system path '{target}'", True
        return None, True

    # Catastrophic `chmod` / `chown` guard
    if cmd in {"chmod", "chown", "chgrp"}:
        non_flags = [a for a in args if not a.startswith("-")]
        for target in non_flags[1:]:
            if _is_critical_root(target):
                return f"{cmd}: refusing to modify critical system path '{target}'", True
        return None, True

    # `kill` guard against PID <= 1 or negative broadcast PIDs
    if cmd == "kill":
        k_idx = 0
        if args and args[0] == "-s":
            k_idx = 2
        elif args and args[0].startswith("-"):
            k_idx = 1
        for target in args[k_idx:]:
            if target.lstrip("-").isdigit() and int(target) <= 1:
                return f"kill: refusing to signal PID {target}", True
        return None, True

    if cmd in {"pkill", "killall"}:
        for arg in args:
            if not arg.startswith("-") and arg.lower() in _PROTECTED_PROCESSES:
                return f"{cmd}: refusing to target protected process '{arg}'", True
        return None, True

    # `sed -i` modifies files in-place -> ASK; plain `sed` in a pipe -> read-only
    if cmd == "sed":
        if any(a == "-i" or a.startswith("-i") or a == "--in-place" for a in args):
            return None, True
        return None, False

    # `find -delete` or `find -exec` -> ASK (and inspect inner `-exec` command!)
    if cmd == "find":
        if any(a in {"-delete", "-exec", "-execdir", "-ok", "-okdir"} for a in args):
            for exec_flag in ("-exec", "-execdir", "-ok", "-okdir"):
                if exec_flag in args:
                    pos = args.index(exec_flag)
                    if pos + 1 < len(args):
                        inner_denial, _ = _inspect_segment(args[pos + 1 :])
                        if inner_denial is not None:
                            return inner_denial, True
            return None, True
        return None, False

    # `git`: read-only subcommands run directly; modifying subcommands ASK
    if cmd == "git":
        sub = next((a for a in args if not a.startswith("-")), "")
        return None, sub not in _GIT_READONLY_SUBCOMMANDS

    if cmd in ASK_COMMANDS:
        return None, True

    return None, False


def _validate_cwd(cwd: Optional[str | Path]) -> tuple[Optional[str], Optional[str]]:
    if cwd is None:
        return None, None
    try:
        resolved = Path(cwd).expanduser().resolve()
    except (TypeError, ValueError, OSError) as exc:
        return None, f"invalid cwd: {exc}"
    if not resolved.exists() or not resolved.is_dir():
        return None, f"cwd does not exist or is not a directory: '{resolved}'"
    return str(resolved), None


def script_needs_confirmation(script: str) -> tuple[bool, str]:
    """Check whether a Bash script requires explicit user confirmation before execution.

    Returns ``(False, "")`` for read-only scripts (run directly) as well as invalid/denied
    scripts (so ``run_shell_script`` can return its denial immediately without prompting).
    Returns ``(True, reason)`` only for allowed scripts that modify state or run code.
    """
    if not isinstance(script, str) or not script.strip():
        return False, ""
    if len(script) > MAX_SCRIPT_LENGTH or "\x00" in script:
        return False, ""

    cleaned = _strip_comments(script)
    if not cleaned.strip():
        return False, ""
    if _FORK_BOMB_RE.search(cleaned) or _SECRET_PATHS_RE.search(cleaned):
        return False, ""

    segments = _extract_command_segments(cleaned)
    needs_confirmation = _has_file_write_redirect(cleaned)

    for tokens in segments:
        for tok in tokens:
            if _SECRET_PATHS_RE.search(tok):
                return False, ""
        denial_reason, seg_needs_confirm = _inspect_segment(tokens)
        if denial_reason is not None:
            return False, ""
        needs_confirmation |= seg_needs_confirm

    if needs_confirmation:
        return True, "script modifies files, permissions, or system state"
    return False, ""


def run_shell_script(
    script: str,
    timeout: int | float = DEFAULT_TIMEOUT,
    cwd: Optional[str | Path] = Path.home(),
    confirm: Optional[Callable[[str], bool]] = None,
) -> dict[str, Any]:
    """Inspect and execute a Bash script with confirmation for modifying commands."""
    if not isinstance(script, str) or not script.strip():
        return _result("denied", "script must be a non-empty string")

    if len(script) > MAX_SCRIPT_LENGTH:
        return _result("denied", f"script exceeds max length ({MAX_SCRIPT_LENGTH})")

    if "\x00" in script:
        return _result("denied", "null byte in script")

    if not isinstance(timeout, (int, float)) or timeout <= 0:
        return _result("denied", "timeout must be a positive number")

    resolved_cwd, cwd_error = _validate_cwd(cwd)
    if cwd_error is not None:
        return _result("denied", cwd_error)

    cleaned = _strip_comments(script)
    if not cleaned.strip():
        return _result("denied", "script contains only comments")

    if _FORK_BOMB_RE.search(cleaned):
        return _result("denied", "fork bomb pattern detected")

    # Check raw cleaned script AND de-quoted tokens for secret paths
    if _SECRET_PATHS_RE.search(cleaned):
        return _result("denied", "access to secret/credential path is forbidden")

    segments = _extract_command_segments(cleaned)
    needs_confirmation = _has_file_write_redirect(cleaned)

    for tokens in segments:
        for tok in tokens:
            if _SECRET_PATHS_RE.search(tok):
                return _result("denied", f"access to secret path '{tok}' is forbidden")
        denial_reason, seg_needs_confirm = _inspect_segment(tokens)
        if denial_reason is not None:
            return _result("denied", denial_reason)
        needs_confirmation |= seg_needs_confirm

    if needs_confirmation:
        if confirm is None:
            return _result("needs_confirmation", "script modifies files, permissions, or system state")
        if not callable(confirm):
            return _result("denied", "confirm must be callable")
        if not confirm(script):
            return _result("rejected", "user said no")

    effective_timeout = min(float(timeout), MAX_TIMEOUT)

    try:
        proc = subprocess.Popen(
            ["bash", "-c", script],
            cwd=resolved_cwd,
            text=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out_so_far, err_so_far = proc.communicate()
            return _result(
                "timeout",
                f"killed after {effective_timeout:g}s",
                stdout=out_so_far or "",
                stderr=err_so_far or "",
            )
    except OSError as exc:
        return _result("error", f"execution error: {exc}")

    return _result(
        "ok" if proc.returncode == 0 else "error",
        "",
        stdout=stdout,
        stderr=stderr,
        returncode=proc.returncode,
    )


if __name__ == "__main__":
    import tempfile

    print("=== Running run_shell_script self-tests ===")

    # 1. Real Bash script with `if`, `for` loop, variables, comments, and `2>/dev/null` -> runs directly!
    bash_loop_script = """
    # Count numbers with a loop and an if condition
    count=0
    for n in 1 2 3 4 5; do
        if [ "$n" -gt 2 ]; then
            count=$((count + 1))
        fi
    done
    echo "count=$count" 2>/dev/null
    """
    res = run_shell_script(bash_loop_script)
    assert res["status"] == "ok" and res["stdout"].strip() == "count=3", res
    print("[PASS] 1. Read-only bash script with if/for/vars/comments runs directly")

    # 2. Pipes, `&&`, `~`, and read-only `git` / `sed` run directly
    res = run_shell_script("echo 'hello world' | sed 's/world/geno/' && uname -s")
    assert res["status"] == "ok" and "hello geno" in res["stdout"] and "Linux" in res["stdout"], res
    print("[PASS] 2. Pipes, &&, and read-only sed run directly")

    # 3. Modifying commands, `sudo`, `chmod`, `python3`, `node`, `sed -i`, and file write `>` ask for confirmation
    for ask_script in (
        "sudo apt update && sudo apt upgrade -y",
        "chmod +x script.sh",
        "python3 -c 'print(123)'",
        "node -e 'console.log(1)'",
        "echo hi > out.txt",
        "sed -i 's/a/b/' file.txt",
        "for f in a b; do touch \"$f\"; done",
        "git commit -m 'test'",
    ):
        res = run_shell_script(ask_script)
        assert res["status"] == "needs_confirmation", f"Expected ASK for {ask_script!r}, got {res}"
        res = run_shell_script(ask_script, confirm=lambda _: False)
        assert res["status"] == "rejected", f"Expected rejected for {ask_script!r}, got {res}"

    # Approved developer command (`python3`) runs cleanly once user confirms
    res = run_shell_script("python3 -c 'print(2 + 2)'", confirm=lambda _: True)
    assert res["status"] == "ok" and res["stdout"].strip() == "4", res
    print("[PASS] 3. sudo, chmod, python3/node, redirect '>', sed -i, git commit require confirmation & run when approved")

    # 4. Denied: disk wipers, secret files, fork bomb, catastrophic root rm/chmod, kill 1
    for bad_script in (
        "",
        "# only a comment",
        "dd if=/dev/zero of=/dev/sda",
        "sudo dd if=/dev/zero of=/dev/sda",
        "sudo rm -rf /",
        "chmod -R 777 /",
        "cat .env",
        "cat ~/.ssh/id_rsa",
        "cat /etc/shadow",
        ":(){ :|:& };:",
        "kill -9 1",
        "pkill systemd",
    ):
        res = run_shell_script(bad_script, confirm=lambda _: True)
        assert res["status"] == "denied", f"Expected denied for {bad_script!r}, got {res}"
    print("[PASS] 4. Disk wipers, secrets, fork bombs, and catastrophic root ops denied")

    # 5. Approved modifying Bash loop (creates files, chmod +x, verifies, removes them)
    with tempfile.TemporaryDirectory() as tmpdir:
        script = """
        for name in a.sh b.sh; do
            echo '#!/bin/sh' > "$name"
            chmod +x "$name"
        done
        ls -1 *.sh | wc -l
        rm a.sh b.sh
        """
        res = run_shell_script(script, cwd=tmpdir, confirm=lambda _: True)
        assert res["status"] == "ok" and res["stdout"].strip() == "2", res
        assert not (Path(tmpdir) / "a.sh").exists()
    print("[PASS] 5. Approved Bash loop with redirect + chmod +x + rm works end-to-end")

    # 6. Timeout handling
    res = run_shell_script("sleep 5", timeout=0.2)
    assert res["status"] == "timeout", res
    print("[PASS] 6. Timeout kills long-running script cleanly")

    print("=== All self-tests passed! ===")
