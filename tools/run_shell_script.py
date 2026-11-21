# TOOL: run_shell_script
# Runs shell commands written by the AI, after a whitelist check.
#
# Parameters:
#   script  (str)  : shell commands. Pipes (|) and ; are OK. Simple commands only.
#   timeout (int)  : seconds before it's killed (default 30)
#   cwd     (str)  : working directory (default: current dir)
#   confirm (func) : confirm(script) -> bool. Asked before rm/mv/cp/kill etc.
#                    No confirm given = those commands are NOT run.
# Returns: {"status": ok | error | denied | needs_confirmation | rejected | timeout,
#           "stdout": str, "stderr": str, "reason": str}
# Anything not in ALLOW or ASK below is denied. Linux/macOS only (needs bash).

import re
import subprocess

ALLOW = {"ls", "cat", "head", "tail", "wc", "pwd", "echo", "date", "whoami",
         "grep", "df", "free", "uptime", "ps", "pactl", "amixer", "playerctl", "notify-send"}
ASK = {"rm", "mv", "cp", "mkdir", "touch", "kill", "pkill"}

# no variables, subshells, redirects, background, backslashes, ~, .., secrets, system dirs
BAD = re.compile(r"[`$<>&(){}\\~]|\.\.|\.ssh|\.env|/etc|/root|/proc")


def run_shell_script(script, timeout=30, cwd=None, confirm=None):
    def out(status, reason="", o="", e=""):
        return {"status": status, "reason": reason, "stdout": o[:10000], "stderr": e[:10000]}

    if len(script) > 2000 or BAD.search(script):
        return out("denied", "forbidden syntax or path")

    needs_ok = False
    for part in re.split(r"[;|\n]", script):
        words = part.split()
        if not words:
            continue
        if words[0] not in ALLOW | ASK:
            return out("denied", f"'{words[0]}' is not whitelisted")
        if words[0] == "rm" and any(w[0] in "-/*" for w in words[1:]):
            return out("denied", "rm: no flags, absolute paths or wildcards")
        needs_ok |= words[0] in ASK

    if needs_ok:
        if confirm is None:
            return out("needs_confirmation", "script modifies files/processes")
        if not confirm(script):
            return out("rejected", "user said no")

    try:
        p = subprocess.run(["bash", "-c", script], cwd=cwd, timeout=timeout, text=True,
                           stdin=subprocess.DEVNULL, capture_output=True)
    except subprocess.TimeoutExpired:
        return out("timeout", f"killed after {timeout}s")
    return out("ok" if p.returncode == 0 else "error", "", p.stdout, p.stderr)
