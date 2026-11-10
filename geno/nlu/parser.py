"""LangChain-based intent parser over any OpenAI/OpenRouter-compatible endpoint.

Uses LangChain's ChatOpenAI, ChatPromptTemplate, and tool-calling agent (with JSON
response support), falling back to a keyword matcher when offline or if no API key
is configured.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

import requests
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from geno.agent.langchain_agent import GenoLangChainAgent, build_chat_model
from geno.agent.tools import get_langchain_tools, tool_call_to_intent_parts
from geno.config import LLMConfig
from geno.nlu.intent import ALLOWED_INTENTS, Intent, IntentParseError, needs_confirmation

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are Geno, a Linux desktop voice assistant.
You may either invoke one of the bound tools OR return a single JSON object and nothing else.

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
- volume.up/volume.down: entities.delta -> integer percent change (default 5)
- display.brightness_set: entities.level -> integer 0-100
- display.brightness_up/down: entities.delta -> integer (default 10)
- system.notify: entities.title (optional), entities.body (required)
- system.clipboard_write: entities.text (required)
- media.* / volume.mute / volume.unmute / system.*: entities may be {{}}

Rules:
- Only return intents from the allowed list.
- If unsure, return {{"name": "unknown", "entities": {{}}, "confidence": 0.3}}.
- Confidence must be 0.0-1.0.
- When returning JSON, output only raw JSON with keys "name", "entities", "confidence", no markdown fences."""

_REQUEST_TEMPLATE = """Transcript: {text}

Call the matching tool or return JSON only."""


class IntentSchema(BaseModel):
    """Pydantic schema representing a parsed Geno intent."""

    name: str = Field(default="unknown", description="Canonical intent name from ALLOWED_INTENTS")
    entities: Dict[str, Any] = Field(default_factory=dict, description="Extracted parameters for the intent")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")


def _extract_entity(text: str, entity_re: Optional[re.Pattern[str]]) -> Optional[str]:
    if entity_re is None:
        return None
    match = entity_re.search(text)
    return match.group(1).strip() if match else None


def _fallback_parse(text: str) -> Intent:
    lowered = text.strip()
    patterns = [
        ("volume.set", [r"\bset\s+volume\s+to\s+(\d{1,3})", r"\bvolume\s+to\s+(\d{1,3})"]),
        ("volume.up", [r"\bvolume\s+up(?:\s+by\s+(\d{1,3}))?\b", r"\bincrease\s+volume(?:\s+by\s+(\d{1,3}))?\b", r"\blouder\b"]),
        ("volume.down", [r"\bvolume\s+down(?:\s+by\s+(\d{1,3}))?\b", r"\bdecrease\s+volume(?:\s+by\s+(\d{1,3}))?\b", r"\bquieter\b"]),
        ("volume.mute", [r"\bmute\b"]),
        ("volume.unmute", [r"\bunmute\b"]),
        ("volume.get", [r"\b(volume|sound|audio)\b"]),
        ("display.brightness_set", [r"\bset\s+brightness\s+to\s+(\d{1,3})", r"\bbrightness\s+to\s+(\d{1,3})"]),
        ("display.brightness_up", [r"\bbrightness\s+up(?:\s+by\s+(\d{1,3}))?\b", r"\bincrease\s+brightness(?:\s+by\s+(\d{1,3}))?\b"]),
        ("display.brightness_down", [r"\bbrightness\s+down(?:\s+by\s+(\d{1,3}))?\b", r"\bdecrease\s+brightness(?:\s+by\s+(\d{1,3}))?\b"]),
        ("display.brightness_get", [r"\bbrightness\b"]),
        ("app.open", [r"\bopen\s+(.+)", r"\blaunch\s+(.+)", r"\bstart\s+(.+)"]),
        ("app.close", [r"\bclose\s+(.+)", r"\bkill\s+(.+)", r"\bquit\s+(.+)"]),
        ("media.play_pause", [r"\bplay.?pause\b", r"\btoggle\b"]),
        ("media.play", [r"\bplay\b"]),
        ("media.pause", [r"\bpause\b"]),
        ("media.next", [r"\bnext\s+track\b", r"\bskip\b"]),
        ("media.previous", [r"\bprevious\s+track\b", r"\blast\s+track\b"]),
        ("media.stop", [r"\bstop\b"]),
        ("display.screenshot", [r"\bscreenshot\b", r"\btake\s+a\s+screenshot\b"]),
        ("system.lock", [r"\block\b", r"\block\s+screen\b"]),
        ("system.suspend", [r"\bsuspend\b", r"\bsleep\b"]),
        ("system.shutdown", [r"\bshutdown\b", r"\bpower.?off\b"]),
        ("system.reboot", [r"\breboot\b", r"\brestart\b"]),
        ("system.time", [r"\btime\b", r"\bwhat\s+time\b"]),
        ("system.clipboard_write", [r"\bcopy\s+(.+)"]),
        ("system.clipboard_read", [r"\bclipboard\b", r"\bpaste\b"]),
        ("system.notify", [r"\bnotify(?:\s+me)?\s+(.+)", r"\bsend\s+notification\s*(.*)"]),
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
                        elif intent_name in ("volume.up", "volume.down", "display.brightness_up", "display.brightness_down"):
                            try:
                                entities["delta"] = int(value)
                            except ValueError:
                                pass
                        elif intent_name in ("app.open", "app.close"):
                            entities["app_name"] = value
                        elif intent_name == "system.clipboard_write":
                            entities["text"] = value
                        elif intent_name == "system.notify":
                            entities["body"] = value
                elif intent_name == "system.notify":
                    entities["body"] = "Notification from Geno"

                return Intent(
                    name=intent_name,
                    entities=entities,
                    confidence=0.7,
                    raw_text=text,
                    requires_confirmation=needs_confirmation(intent_name),
                )
    return Intent.unknown(text)


class LLMIntentParser:
    """LangChain-powered intent parser with tool-calling, structured JSON validation, and offline fallback."""

    def __init__(
        self,
        config: LLMConfig,
        session: Optional[requests.Session] = None,
        *,
        llm: Optional[Runnable] = None,
        agent: Optional[GenoLangChainAgent] = None,
        bind_tools: bool = True,
    ):
        self.config = config
        self.session = session
        self._llm = llm
        self._agent = agent
        self._bind_tools = bind_tools
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPT),
                ("human", _REQUEST_TEMPLATE),
            ]
        )
        self._chain: Optional[Runnable] = None

    @property
    def chain(self) -> Runnable:
        """Build or return the LangChain Runnable pipeline (ChatPromptTemplate | ChatOpenAI)."""
        if self._chain is None:
            model = self._llm or build_chat_model(self.config)
            if self._bind_tools and hasattr(model, "bind_tools"):
                try:
                    model = model.bind_tools(get_langchain_tools())
                except Exception as exc:
                    log.debug("Could not bind tools to model (%s); using plain prompt chain", exc)
            self._chain = self.prompt | model
        return self._chain

    def parse(self, text: str) -> Intent:
        if not self.config.api_key:
            log.debug("no LLM API key; using keyword fallback parser")
            return _fallback_parse(text)

        # Support legacy injected requests.Session for backward-compatible unit tests
        if self.session is not None and self._llm is None and self._agent is None:
            return self._parse_via_session(text)

        try:
            if self._agent is not None:
                response = self._agent.invoke_raw(text)
            else:
                response = self.chain.invoke({"text": text})
        except Exception as exc:
            log.warning("LangChain LLM call failed: %s; falling back to keyword parser", exc)
            return _fallback_parse(text)

        # 1. Check if the LangChain model returned a tool call
        if isinstance(response, AIMessage) and getattr(response, "tool_calls", None):
            tool_intent = GenoLangChainAgent._message_to_intent(response, raw_text=text)
            if tool_intent is not None:
                return tool_intent

        # 2. Otherwise extract string content from AIMessage / BaseMessage / str
        if isinstance(response, BaseMessage):
            content = response.content if isinstance(response.content, str) else json.dumps(response.content)
        elif isinstance(response, dict):
            content = json.dumps(response)
        else:
            content = str(response)

        parsed = self._validate(content, text)
        if parsed.name == "unknown":
            fallback = _fallback_parse(text)
            if fallback.name != "unknown":
                return fallback
        return parsed

    def _parse_via_session(self, text: str) -> Intent:
        assert self.session is not None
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
            cleaned = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                data = json.loads(cleaned)
            except json.JSONDecodeError:
                return Intent.unknown(raw_text)

        if not isinstance(data, dict):
            return Intent.unknown(raw_text)

        raw_name = str(data.get("name", "unknown")).strip()
        raw_entities = data.get("entities") if isinstance(data.get("entities"), dict) else {}
        try:
            raw_conf = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            raw_conf = 0.5
        raw_conf = max(0.0, min(1.0, raw_conf))

        schema = IntentSchema(name=raw_name, entities=raw_entities, confidence=raw_conf)
        name, entities = tool_call_to_intent_parts(schema.name, schema.entities)
        confidence = schema.confidence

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
