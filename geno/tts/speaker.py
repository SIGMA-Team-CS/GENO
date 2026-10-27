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
        # Block until spd-say finishes (-w) so the microphone queue can be
        # flushed afterward without recording Geno's own voice.
        shell.run(["spd-say", "-w", text], timeout=8)
        log.debug("tts: %s", text)

    def silence(self) -> None:
        """Stop any currently speaking utterance."""
        shell.run(["spd-say", "stop"], timeout=2)
