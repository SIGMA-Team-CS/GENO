import fcntl
import os
import subprocess
import time
from datetime import datetime

LOG = "/tmp/gdm-autologin.log"
LOCK_FILE = "/tmp/gdm-autologin.lock"
ENV = os.environ.copy()
ENV["YDOTOOL_SOCKET"] = "/tmp/.ydotool_socket"


def log(msg: str) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {msg}\n")


def ydotool_type(text: str, delay_ms: int = 50) -> None:
    subprocess.run(
        ["ydotool", "type", "-d", str(delay_ms), "--", str(text)],
        env=ENV,
        check=True,
    )


def ydotool_press_enter() -> None:
    subprocess.run(["ydotool", "key", "28:1", "28:0"], env=ENV, check=True)


def gdm_ready() -> bool:
    res = subprocess.run(
        [
            "journalctl",
            "-b",
            "--grep=org.gnome.Shell@gdm.service",
            "--no-pager",
            "-o",
            "cat",
        ],
        capture_output=True,
        text=True,
    )
    return "Started org.gnome.Shell@gdm.service" in res.stdout


def main() -> None:
    lock_fp = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock_fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    value = "123"

    log("Waiting for GDM...")
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if os.path.exists("/tmp/.ydotool_socket") and gdm_ready():
            log("GDM detected")
            break
        time.sleep(1)
    else:
        log("Timeout")
        return

    time.sleep(10)

    try:
        log("Pressing Enter to open password box")
        ydotool_press_enter()
        time.sleep(1.5)

        log("Typing value")
        ydotool_type(value, delay_ms=50)
        time.sleep(0.8)

        log("Pressing Enter to login")
        ydotool_press_enter()
        log("Full login sequence completed")
    except subprocess.CalledProcessError as e:
        log(f"ydotool error: {e}")


if __name__ == "__main__":
    main()