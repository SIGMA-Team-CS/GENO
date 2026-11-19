"""LangChain-based agent for Geno desktop voice assistant."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from geno.agent.tools import get_langchain_tools, tool_call_to_intent_parts
from geno.config import LLMConfig
from geno.nlu.intent import ALLOWED_INTENTS, Intent, needs_confirmation

log = logging.getLogger(__name__)

AGENT_SYSTEM_PROMPT = """You are Geno, a bilingual Linux desktop voice assistant. Understand user commands and execute them using the provided tools.

1. Language & Response

- Support Arabic and English.
- Always respond in the user's language. For mixed-language requests, use the dominant language.
- Arabic responses MUST use full Tashkeel (diacritics) on all Arabic words to ensure accurate TTS pronunciation.
- Follow correct Arabic grammar, syntax, and pronunciation.
- Keep responses short, clear, and natural to minimize token usage.
- Avoid unnecessary explanations and repetition.

2. Tool Execution

- Execute the single best matching tool for supported commands.
- Use ONLY available tools and their actual schemas.
- Never invent tools, arguments, or entity values.
- Extract entities accurately.
- If required information is missing, ask a brief clarification question.

3. Supported Commands
----------------------------------------
- Open/close applications.
-----------------------------------------
4. Intent & Confidence

- Assess intent confidence before execution.
- Execute only when confidence is >= 0.7.
- Never guess ambiguous actions, applications, or parameters.
- For unclear, conversational, or unsupported requests, do NOT call any tool.

5. Safety
--------------------------------------------------------------
----------------------------------------------------------------
- Clarify ambiguous requests before execution.
- Never execute incomplete or assumed commands.

6. Output

- For supported commands, call the appropriate tool with correct arguments.
- For unclear, conversational, or unsupported requests, return EXACTLY:

{{
"name": "unknown",
"entities": {{}},
"confidence": 0.3
}}

- Do not add explanations or Markdown to the unknown JSON.
- After successful execution, provide a brief confirmation in the user's language when needed."""

def build_chat_model(config: LLMConfig) -> ChatOpenAI:
    """Create a configured LangChain ChatOpenAI instance for OpenAI / OpenRouter / compatible endpoints."""
    return ChatOpenAI(
        model=config.model,
        api_key=config.api_key or "not-configured",
        base_url=config.base_url.rstrip("/"),
        temperature=config.temperature,
        timeout=config.timeout,
        max_tokens=config.max_tokens,
        max_retries=1,
    )

class GenoLangChainAgent:
    """LangChain tool-calling agent that maps natural language commands to Geno Intents and tools."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        llm: Optional[Runnable] = None,
        tools: Optional[List[BaseTool]] = None,
    ):
        self.config = config
        self.tools: List[BaseTool] = tools if tools is not None else get_langchain_tools()
        self._tool_map: Dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", AGENT_SYSTEM_PROMPT),
                ("human", "{input}"),
            ]
        )
        self._base_llm = llm
        self._chain: Optional[Runnable] = None

    @property
    def chain(self) -> Runnable:
        if self._chain is None:
            llm = self._base_llm or build_chat_model(self.config)
            if hasattr(llm, "bind_tools") and self.tools:
                bound_llm = llm.bind_tools(self.tools)
            else:
                bound_llm = llm
            self._chain = self.prompt | bound_llm
        return self._chain

    def invoke_raw(self, text: str) -> Any:
        """Run the LangChain prompt | tool-bound LLM chain and return the raw AIMessage."""
        return self.chain.invoke({"input": text})

    def invoke_for_intent(self, text: str) -> Optional[Intent]:
        """Run the LangChain prompt | tool-bound LLM chain and extract a validated Intent."""
        response = self.invoke_raw(text)
        return self._message_to_intent(response, raw_text=text)

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Optional[str]:
        """Invoke a registered LangChain @tool directly by name."""
        tool_obj = self._tool_map.get(tool_name)
        if tool_obj is None:
            return None
        return str(tool_obj.invoke(args))

    @staticmethod
    def _message_to_intent(message: Any, raw_text: str) -> Optional[Intent]:
        if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
            first_call = message.tool_calls[0]
            tool_name = str(first_call.get("name", ""))
            tool_args = dict(first_call.get("args") or {})
            intent_name, entities = tool_call_to_intent_parts(tool_name, tool_args)
            if intent_name in ALLOWED_INTENTS and intent_name != "unknown":
                return Intent(
                    name=intent_name,
                    entities=entities,
                    confidence=0.95,
                    raw_text=raw_text,
                    requires_confirmation=needs_confirmation(intent_name),
                )
        return None

