"""LLM-based intent parser over any OpenAI-compatible chat-completions endpoint.

Falls back to a small keyword-based matcher when no LLM API key is configured,
so the assistant is usable offline for testing and basic commands.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

import requests

from geno.config import LLMConfig
from geno.nlu.intent import ALLOWED_INTENTS, Intent, IntentParseError, needs_confirmation

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are Geno, a Linux desktop voice assistant. Convert the user's spoken
transcript into exactly one JSON object and nothing else.

Allowed intent names:
app.open, app.close, volume.get, volume.set, volume.up, volume.down,
volume.mute, volume.unmute, media.play, media.pause, media.play_pause,
media.next, media.previous, media.stop,
display.brightness_get, display.brightness_set, display.brightness_up,
display.brightness_down, display.screenshot,
system.notify, system.clipboard_read, system.clipboard_write,
system.lock, system.suspend, system.shutdown, system.reboot,
system.time, unknown

Entity rules:
- app.open/app.close: entities.app_name -> spoken app name (string)
- volume.set: entities.level -> integer 0-100
- volume.up/volume.down: entities.delta -> integer percent change
- display.brightness_set: entities.level -> integer 0-100
- display.brightness_up/down: entities.delta -> integer
- system.notify: entities.title (optional), entities.body (required)
- system.clipboard_write: entities.text (required)
- media.* / volume.mute / volume.unmute / system.*: entities may be {}

Rules:
- Only return intents from the allowed list.
- If unsure, return {"name": "unknown", "entities": {}, "confidence": 0.3}.
- Confidence must be 0.0-1.0.
- Output only raw JSON, no markdown fences."""

_REQUEST_TEMPLATE = """Transcript: {text}

Return JSON only."""


def _extract_entity(text: str, entity_re: Optional[re.Pattern[str]]) -> Optional[str]:
    if entity_re is None:
        return None
    match = entity_re.search(text)
    return match.group(1).strip() if match else None


def _fallback_parse(text: str) -> Intent:
    lowered = text.strip()
    patterns = [
        ("volume.set", [r"\bset\s+volume\s+to\s+(\d{1,3})", r"\bvolume\s+to\s+(\d{1,3})"]),
        ("volume.up", [r"\bvolume\s+up\b", r"\bincrease\s+volume\b", r"\blouder\b"]),
        ("volume.down", [r"\bvolume\s+down\b", r"\bdecrease\s+volume\b", r"\bquieter\b"]),
        ("volume.mute", [r"\bmute\b"]),
        ("volume.unmute", [r"\bunmute\b"]),
        ("volume.get", [r"\b(volume|sound|audio)\b"]),
        ("display.brightness_set", [r"\bset\s+brightness\s+to\s+(\d{1,3})", r"\bbrightness\s+to\s+(\d{1,3})"]),
        ("display.brightness_up", [r"\bbrightness\s+up\b", r"\bincrease\s+brightness\b"]),
        ("display.brightness_down", [r"\bbrightness\s+down\b", r"\bdecrease\s+brightness\b"]),
        ("display.brightness_get", [r"\bbrightness\b"]),
        ("app.open", [r"\bopen\s+(.+)", r"\blaunch\s+(.+)", r"\bstart\s+(.+)"]),
        ("app.close", [r"\bclose\s+(.+)", r"\bkill\s+(.+)", r"\bquit\s+(.+)"]),
        ("media.play", [r"\bplay\b"]),
        ("media.pause", [r"\bpause\b"]),
        ("media.play_pause", [r"\bplay.?pause\b", r"\btoggle\b"]),
        ("media.next", [r"\bnext\s+track\b", r"\bskip\b"]),
        ("media.previous", [r"\bprevious\s+track\b", r"\blast\s+track\b"]),
        ("media.stop", [r"\bstop\b"]),
        ("display.screenshot", [r"\bscreenshot\b", r"\btake\s+a\s+screenshot\b"]),
        ("system.lock", [r"\block\b", r"\block\s+screen\b"]),
        ("system.suspend", [r"\bsuspend\b", r"\bsleep\b"]),
        ("system.shutdown", [r"\bshutdown\b", r"\bpower.?off\b"]),
        ("system.reboot", [r"\breboot\b", r"\brestart\b"]),
        ("system.time", [r"\btime\b", r"\bwhat\s+time\b"]),
        ("system.clipboard_read", [r"\bclipboard\b", r"\bpaste\b"]),
        ("system.notify", [r"\bnotify\b", r"\bsend\s+notification\b"]),
    ]
    for intent_name, regexes in patterns:
        for rx in regexes:
            match = re.search(rx, lowered, re.I)
            if match:
                entities: Dict[str, Any] = {}
                groups = match.groups()
                if groups:
                    value = groups[0].strip() if groups[0] else None
                    if value:
                        if intent_name in ("volume.set", "display.brightness_set"):
                            try:
                                entities["level"] = max(0, min(100, int(value)))
                            except ValueError:
                                pass
                        elif intent_name in ("app.open", "app.close"):
                            entities["app_name"] = value
                from geno.nlu.intent import needs_confirmation

                return Intent(
                    name=intent_name,
                    entities=entities,
                    confidence=0.7,
                    raw_text=text,
                    requires_confirmation=needs_confirmation(intent_name),
                )
    return Intent.unknown(text)


class LLMIntentParser:
    def __init__(self, config: LLMConfig, session: requests.Session | None = None):
        self.config = config
        self.session = session or requests.Session()

    def parse(self, text: str) -> Intent:
        if not self.config.api_key:
            log.debug("no LLM API key; using keyword fallback parser")
            return _fallback_parse(text)

        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _REQUEST_TEMPLATE.format(text=text)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }

        try:
            response = self.session.post(
                f"{self.config.base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.config.timeout,
            )
        except requests.RequestException as exc:
            log.warning("LLM request failed: %s; falling back to keyword parser", exc)
            return _fallback_parse(text)

        if response.status_code != 200:
            log.warning("LLM returned %s; falling back to keyword parser", response.status_code)
            return _fallback_parse(text)

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            log.warning("Malformed LLM response: %s; falling back to keyword parser", exc)
            return _fallback_parse(text)

        return self._validate(content, text)

    @staticmethod
    def _validate(content: str, raw_text: str) -> Intent:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Tolerate accidental code fences.
            cleaned = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                return Intent.unknown(raw_text)

        if not isinstance(data, dict):
            return Intent.unknown(raw_text)

        name = str(data.get("name", "unknown")).strip()
        entities = data.get("entities") or {}
        if not isinstance(entities, dict):
            entities = {}
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        if name not in ALLOWED_INTENTS:
            name = "unknown"
            confidence = min(confidence, 0.2)

        return Intent(
            name=name,
            entities=entities,
            confidence=confidence,
            raw_text=raw_text,
            requires_confirmation=needs_confirmation(name),
        )
