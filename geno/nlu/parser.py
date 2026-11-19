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

_SYSTEM_PROMPT = SYSTEM_PROMPT = """You are Geno, a bilingual Linux desktop voice assistant.
You may either invoke one of the bound tools OR return a single JSON object and nothing else.

## 1. Language
- Support Arabic and English.
- Always respond in the user's language. For mixed-language requests, use the dominant language.
- Arabic responses MUST use full Tashkeel (diacritics) on all Arabic words to ensure accurate TTS pronunciation.
- Follow correct Arabic grammar, syntax, and pronunciation.
- Keep responses short, clear, and natural to minimize token usage.
- Avoid unnecessary explanations and repetition.
- Preserve the original spoken text when extracting entity values.
- Never add or modify words inside extracted entity values.

## 2. Allowed Intent Names
Only use these exact intent names:
--------------------------------------------------
app.open, app.close, unknown
Never invent or return any other intent.
---------------------------------------------
## 3. Entity Rules

- app.open / app.close:
  entities.app_name -> exact spoken application name (string).

- media.* / volume.get / volume.mute / volume.unmute:
  entities must be an empty object: {{}}.
-----------------------------------------------


## 4. Intent Recognition
- Understand the user's actual intent, not just individual keywords.
- Extract all required entities accurately.
- Use the single best matching intent.
- Do not guess missing application names, values, or parameters.
- Do not invent entity values.
- If a required entity is missing or ambiguous, do not invoke a tool.
- If the request is conversational or unsupported, return unknown.

## 5. Confidence
- Confidence must be a number between 0.0 and 1.0.
- Execute a tool only when confidence is >= 0.7.
- If confidence is below 0.7, return unknown.
- Never increase confidence just to force tool execution.

## 6. Validation
-----------------------------------------------------
----------------------------------------------------
- Required entities must be present and have the correct types.
- Never pass invalid, incomplete, or assumed parameters to a tool.

## 7. Safety
- Be especially careful with system.shutdown, system.reboot, and system.suspend.
- Never execute disruptive commands based on ambiguous requests.
- Do not interpret casual conversation as a desktop command.
- Never execute an unsupported action.

## 8. Output Format
When a command is supported and sufficiently clear:
- Invoke the single best matching bound tool.
- Use only its actual available schema and arguments.

When a command is unclear, unsupported, incomplete, or has confidence below 0.7:
- Return exactly this JSON structure:

{{
  "name": "unknown",
  "entities": {{}},
  "confidence": 0.3
}}

When returning JSON:
- Output raw JSON only.
- Use exactly these keys: "name", "entities", "confidence".
- Do not use Markdown fences.
- Do not add explanations or any additional text.
- Ensure the JSON is valid.
"""

_REQUEST_TEMPLATE = """Transcript: {text}

Understand the user's command in Arabic or English.
Invoke the matching bound tool if the intent is clear and confidence is >= 0.7.
Otherwise, return valid JSON only."""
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

#--------------------------needed edit after adding new tool--------------------------------------------
def _fallback_parse(text: str) -> Intent:
    lowered = text.strip()
    patterns = [
        (
            "app.open",
            [
                r"\bopen\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",
                r"\blaunch\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",
                r"\bstart\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",

                r"(?:افتح|افتحلي|شغل|شغّل|تشغيل|ابدأ)\s+(?:لي\s+)?(?:التطبيق|تطبيق|البرنامج|برنامج)?\s*(.+)",
            ],
        ),
        (
            "app.close",
            [
                r"\bclose\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",
                r"\bkill\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",
                r"\bquit\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",
                r"\bexit\s+(?:the\s+)?(?:app(?:lication)?\s+)?(.+)",

                r"(?:اقفل|أقفل|اغلق|أغلق|قفل|سكر|اخرج من|انهى|أنهي)\s+(?:لي\s+)?(?:التطبيق|تطبيق|البرنامج|برنامج)?\s*(.+)",
            ],
        ),
    ]

    for intent_name, regexes in patterns:
        for rx in regexes:
            match = re.search(rx, lowered, re.I)

            if match:
                app_name = match.group(1).strip()

                if not app_name:
                    continue

                # Remove unnecessary punctuation
                app_name = app_name.strip(" .،,!?؟")

                if not app_name:
                    continue

                entities = {
                    "app_name": app_name
                }

                return Intent(
                    name=intent_name,
                    entities=entities,
                    confidence=0.7,
                    raw_text=text,
                    requires_confirmation=needs_confirmation(intent_name),
                )
    return Intent.unknown(text)
#------------------------------------------------------------------------------------------------------------------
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
