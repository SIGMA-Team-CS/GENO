"""LLM-based intent parser over any OpenAI-compatible chat-completions endpoint."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping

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


class LLMIntentParser:
    def __init__(self, config: LLMConfig, session: requests.Session | None = None):
        self.config = config
        self.session = session or requests.Session()

    def parse(self, text: str) -> Intent:
        if not self.config.api_key:
            return Intent.unknown(text)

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
            log.warning("LLM request failed: %s", exc)
            return Intent.unknown(text)

        if response.status_code != 200:
            log.warning("LLM returned %s: %s", response.status_code, response.text[:200])
            return Intent.unknown(text)

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            log.warning("Malformed LLM response: %s", exc)
            return Intent.unknown(text)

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
