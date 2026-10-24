"""Text-to-speech via spd-say (speech-dispatcher) with graceful fallback."""

from __future__ import annotations

import logging
import shutil
import subprocess

from geno.desktop import shell

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled and shutil.which("spd-say") is not None

    def say(self, text: str) -> None:
        if not self.enabled:
            return
        # Run async; never block the assistant on speech.
        subprocess.Popen(
            ["spd-say", "-w", text],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        log.debug("tts: %s", text)

    def silence(self) -> None:
        """Stop any currently speaking utterance."""
        shell.run(["spd-say", "stop"], timeout=2)
