"""
GENO - Connect AI with Database
===============================

Zero-touch bridge connecting `GenoLangChainAgent` with SQLite persistence:
- Persistent conversation history (`messages` table) via `HistoryManager`.
- Long-term (`long_term`) and learning (`learning`) memories via `MemoryManager` & `VectorStore`.
- Recent history ordered oldest-to-newest via `get_recent_messages()` while preserving tool context.
- Per-request memory retrieval reuse without redundant semantic searches.
- Coordinated shutdown (`SHUTTING_DOWN`) without holding locks across `executor.shutdown(wait=True)`.
"""

from __future__ import annotations

import atexit
import gc
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

import agent.langchain_agent as _agent_mod
import nlu.parser as _parser_mod
from config import LLMConfig

from database.db_manager import DatabaseManager
from database.history import HistoryManager
from database.memory_manager import MemoryManager
from database.vector_store import VectorStore

log = logging.getLogger(__name__)

_OriginalGenoLangChainAgent = _agent_mod.GenoLangChainAgent

_MEMORY_INJECTION_MARKER_PREFIX = "<!-- GENO_INJECTED_MEMORY_BLOCK -->"
_MIN_MEMORY_CONFIDENCE = 0.70


# ------------------------------------------------------------------
# 1. نماذج استخراج الذكريات
# ------------------------------------------------------------------

class ExtractedMemoryItem(BaseModel):
    memory_type: str
    category: str
    subject: str = "general"
    context_or_issue: Optional[str] = None
    content: str
    priority: int = Field(default=5, ge=1, le=10)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    source: str = "ai_inference"


class MemoryExtractionBatch(BaseModel):
    memories: List[ExtractedMemoryItem] = Field(default_factory=list)


MEMORY_EXTRACTOR_PROMPT = """You are GENO's Memory Extractor.
Analyze the latest user interaction and executed tools, and extract ONLY genuinely useful, reusable memories.

Rules:
1. LONG-TERM MEMORY (`memory_type="long_term"`):
   - `preference`: User likes/dislikes, preferred apps, response style.
   - `fact`: Personal facts, user's name (ALWAYS save when user says "my name is ..." or "أنا اسمي ..."), system setup, paths, names.
   - `project`: Ongoing projects, repositories, goals.
   - `rule`: Explicit instructions or constraints set by the user.

2. LEARNING MEMORY (`memory_type="learning"`):
   - `error_fix`: A tool or command failed and how it was resolved or avoided.
   - `workflow`: Multi-step sequences the user commonly performs together.
   - `tool_usage`: Specific app names, arguments, or quirks learned during tool execution.

3. Do NOT extract trivial greetings, temporary chatter, or anything already present in Existing Memories.
4. Respond ONLY with valid JSON matching:
   {"memories": [{"memory_type": "...", "category": "...", "subject": "...", "context_or_issue": null, "content": "...", "priority": 5, "confidence": 0.9}]}
   If nothing worth saving occurred, return {"memories": []}.
"""


# ------------------------------------------------------------------
# 2. تمثيل متجهي خفيف بدون مكاتب إضافية أو موديل AI
# ------------------------------------------------------------------

def _hash_embedding(text: str, dim: int = 128) -> List[float]:
    """توليد متجه رقمي ثابت الأبعاد باستخدام SHA-256 بدون موديل AI."""
    vec: List[float] = []
    counter = 0
    while len(vec) < dim:
        digest = hashlib.sha256(f"{counter}:{text}".encode("utf-8")).digest()
        for i in range(0, len(digest), 4):
            if len(vec) >= dim:
                break
            chunk = int.from_bytes(digest[i : i + 4], "big", signed=False)
            vec.append((chunk / 2147483647.5) - 1.0)
        counter += 1

    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0.0:
        vec = [x / norm for x in vec]
    return vec


class LightweightHashEmbedder:
    """مولد متجهات خفيف وحتمي يعتمد على مكتبات بايثون القياسية فقط."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_query(self, text: str) -> List[float]:
        return _hash_embedding(text, self.dim)

    def __call__(self, text: str) -> List[float]:
        return self.embed_query(text)


def _build_default_embedder() -> tuple[Any, int]:
    raw_dim = os.getenv("GENO_EMBEDDING_DIM", "128").strip()
    try:
        dim = int(raw_dim)
        if dim <= 0:
            dim = 128
    except ValueError:
        dim = 128

    embedder = LightweightHashEmbedder(dim=dim)
    return embedder, dim


# ------------------------------------------------------------------
# 3. تهيئة مشتركة وإغلاق منظم مع حالة SHUTTING_DOWN
# ------------------------------------------------------------------

_INIT_LOCK = threading.RLock()
_SHUTDOWN_LOCK = threading.RLock()
_SHARED_MEMORY_MANAGER: Optional[MemoryManager] = None
_BACKGROUND_EXECUTOR: Optional[ThreadPoolExecutor] = None
_SHUTDOWN_REGISTERED = False
_SHUTTING_DOWN = False


def is_shutting_down() -> bool:
    """إرجاع True إذا بدأ إغلاق موارد الذكاء الاصطناعي وقاعدة البيانات."""
    with _SHUTDOWN_LOCK:
        return _SHUTTING_DOWN


def _get_background_executor() -> Optional[ThreadPoolExecutor]:
    """إرجاع عامل الخلفية فقط عندما لا يكون النظام في حالة SHUTTING_DOWN."""
    global _BACKGROUND_EXECUTOR
    with _SHUTDOWN_LOCK:
        if _SHUTTING_DOWN:
            return None
        with _INIT_LOCK:
            if _SHUTTING_DOWN:
                return None
            if _BACKGROUND_EXECUTOR is None:
                _BACKGROUND_EXECUTOR = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="geno-memory-worker",
                )
            return _BACKGROUND_EXECUTOR


def shutdown_ai_resources() -> None:
    """
    1. تفعيل SHUTTING_DOWN أولًا.
    2. منع استقبال مهام جديدة.
    3. فك قفل الإغلاق وانتظار انتهاء المهام الموجودة.
    4. إغلاق SQLite بعد انتهاء مهام الخلفية.
    """
    global _BACKGROUND_EXECUTOR, _SHUTTING_DOWN

    executor: Optional[ThreadPoolExecutor] = None
    with _SHUTDOWN_LOCK:
        _SHUTTING_DOWN = True
        with _INIT_LOCK:
            executor = _BACKGROUND_EXECUTOR
            _BACKGROUND_EXECUTOR = None

    if executor is not None:
        try:
            executor.shutdown(wait=True)
        except Exception:
            log.exception("Error while waiting for memory worker shutdown.")

    try:
        if DatabaseManager.is_connected():
            DatabaseManager.close()
    except Exception:
        log.exception("Error while closing SQLite connection.")


def _ensure_shutdown_hook() -> None:
    global _SHUTDOWN_REGISTERED
    with _INIT_LOCK:
        if not _SHUTDOWN_REGISTERED:
            atexit.register(shutdown_ai_resources)
            _SHUTDOWN_REGISTERED = True


def get_shared_memory_manager() -> MemoryManager:
    global _SHARED_MEMORY_MANAGER

    if is_shutting_down():
        raise RuntimeError("GENO AI resources are shutting down.")

    if _SHARED_MEMORY_MANAGER is not None:
        return _SHARED_MEMORY_MANAGER

    with _INIT_LOCK:
        if is_shutting_down():
            raise RuntimeError("GENO AI resources are shutting down.")
        if _SHARED_MEMORY_MANAGER is not None:
            return _SHARED_MEMORY_MANAGER

        db_path = os.getenv("GENO_DB_PATH")
        if db_path:
            DatabaseManager.configure(db_path)

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()

        embedder, actual_dim = _build_default_embedder()

        vector_store = VectorStore(
            embedding_model=embedder,
            embedding_dim=actual_dim,
        )
        vector_store.initialize()

        manager = MemoryManager(vector_store=vector_store)
        manager.deactivate_expired()

        _ensure_shutdown_hook()
        _SHARED_MEMORY_MANAGER = manager
        return manager


# ------------------------------------------------------------------
# 4. أدوات مساعدة للتطبيع واستخراج JSON ومعالجة السجل
# ------------------------------------------------------------------

class _RateLimitSkipError(RuntimeError):
    """Internal signal to skip background memory extraction quietly on provider 429/TPD."""


def _is_rate_limit_error(exc: Exception) -> bool:
    low = str(exc or "").lower()
    return (
        "429" in low
        or "rate limit" in low
        or "rate_limit" in low
        or "413" in low
        or "quota" in low
        or "tokens per day" in low
    )


def _normalize_text(text: str) -> str:
    cleaned = (text or "").strip().lower()
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _parse_tools_used(raw_tools: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_tools, list):
        return [item for item in raw_tools if isinstance(item, dict)]
    if isinstance(raw_tools, str) and raw_tools.strip():
        try:
            decoded = json.loads(raw_tools)
            if isinstance(decoded, list):
                return [item for item in decoded if isinstance(item, dict)]
        except Exception:
            log.debug("Could not parse serialized tools_used JSON.", exc_info=True)
    return []


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {"memories": []}

    # Strip any leaked `<think>...</think>` blocks from local reasoning models
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        start = text.find("{", pos)
        if start == -1:
            break
        try:
            obj, _end = decoder.raw_decode(text, start)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        pos = start + 1

    return {"memories": []}


# ------------------------------------------------------------------
# 5. الـ Agent المربوط بقاعدة البيانات
# ------------------------------------------------------------------

class DatabaseBackedGenoAgent(_OriginalGenoLangChainAgent):
    """نسخة مربوطة بـ SQLite من GenoLangChainAgent بنفس التوقيع الأساسي."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        llm: Optional[Runnable] = None,
        tools: Optional[List[BaseTool]] = None,
        max_history_messages: Optional[int] = None,
        extractor_llm: Optional[Runnable] = None,
        confirm_destructive: bool = True,
        max_model_calls: int = 8,
        agent_mode: Optional[str] = None,
        mcp_manager: Optional[Any] = None,
        permission_engine: Optional[Any] = None,
    ) -> None:
        super().__init__(
            config,
            llm=llm,
            tools=tools,
            max_history_messages=max_history_messages,
            confirm_destructive=confirm_destructive,
            max_model_calls=max_model_calls,
            agent_mode=agent_mode,
            mcp_manager=mcp_manager,
            permission_engine=permission_engine,
        )
        self.memory_manager = get_shared_memory_manager()
        self.recent_history_limit = (
            max(1, max_history_messages // 2)
            if max_history_messages
            else 6
        )
        self.semantic_memory_limit = 5
        self.auto_extract_memories = True
        if extractor_llm is not None:
            self.extractor_llm: Optional[Runnable] = extractor_llm
        elif llm is None and "groq.com" in (config.base_url or "").lower():
            extractor_model = os.getenv(
                "GENO_EXTRACTOR_MODEL", "openai/gpt-oss-20b"
            ).strip()
            if extractor_model and extractor_model != config.model:
                self.extractor_llm = _agent_mod.build_chat_model(
                    replace(
                        config,
                        model=extractor_model,
                        max_tokens=512,
                        reasoning_effort="low",
                    )
                )
            else:
                self.extractor_llm = None
        else:
            self.extractor_llm = None
        self._memory_lock = threading.RLock()
        self._llm_call_lock = threading.RLock()
        self._request_memory_cache: Dict[str, Optional[SystemMessage]] = {}

        self._load_history_from_db()

    def _load_history_from_db(self) -> None:
        """
        تحميل أحدث الرسائل من جدول messages بترتيب زمني تصاعدي (من الأقدم للأحدث)
        مع الحفاظ على معلومات تنفيذ الأدوات في سياق المحادثة.
        """
        with self._memory_lock:
            self.chat_history.clear()
            try:
                rows = HistoryManager.get_recent_messages(
                    limit=self.recent_history_limit
                )
                for row in rows:
                    user_req = (row.get("user_request") or "").strip()
                    ai_resp = (row.get("ai_response") or "").strip()
                    tools_used = _parse_tools_used(row.get("tools_used"))

                    if user_req:
                        self.chat_history.append(HumanMessage(content=user_req))
                    if ai_resp:
                        self.chat_history.append(
                            AIMessage(content=ai_resp)
                        )
            except Exception:
                log.exception("Failed to load conversation history from SQLite.")

    def _has_injected_memory(self, messages: Sequence[Any]) -> bool:
        for msg in messages:
            if isinstance(msg, SystemMessage):
                content = str(getattr(msg, "content", ""))
                if content.startswith(_MEMORY_INJECTION_MARKER_PREFIX):
                    return True
        return False

    def _build_search_query(self, query: str) -> str:
        base_q = (query or "").strip()
        with self._memory_lock:
            recent_texts: List[str] = []
            for msg in reversed(self.chat_history[-4:]):
                txt = self._extract_text_content(getattr(msg, "content", ""))
                if txt:
                    recent_texts.append(txt[:120])
        if not recent_texts:
            return base_q
        recent_texts.reverse()
        return f"{base_q} | context: {' ; '.join(recent_texts)}"

    def _retrieve_memory_once_for_query(self, query: str) -> Optional[SystemMessage]:
        """استرجاع واحد للذكريات لكل طلب/استعلام وإعادة استخدامه في مراحل التنفيذ."""
        normalized_query = _normalize_text(query)
        if not normalized_query or is_shutting_down():
            return None

        with self._memory_lock:
            if normalized_query in self._request_memory_cache:
                return self._request_memory_cache[normalized_query]

        search_query = self._build_search_query(query)
        collected: Dict[int, Dict[str, Any]] = {}

        for m_type in ("long_term", "learning"):
            try:
                matches = self.memory_manager.search_memories(
                    search_query,
                    limit=self.semantic_memory_limit,
                    memory_type=m_type,
                )
                for item in matches:
                    mem_id = item.get("id")
                    if mem_id is not None:
                        collected[int(mem_id)] = item
            except Exception:
                log.warning("Memory search failed for %s", m_type, exc_info=True)

        if not collected:
            built_msg: Optional[SystemMessage] = None
        else:
            long_term_lines: List[str] = []
            learning_lines: List[str] = []

            for mem in collected.values():
                line = (
                    f"- [{mem.get('category')} | {mem.get('subject')}] "
                    f"{mem.get('content')}"
                )
                if mem.get("context_or_issue"):
                    line += f" (Context: {mem['context_or_issue']})"

                if mem.get("memory_type") == "learning":
                    learning_lines.append(line)
                else:
                    long_term_lines.append(line)

            sections = [
                f"{_MEMORY_INJECTION_MARKER_PREFIX}\n"
                "RELEVANT PERSISTENT MEMORIES (Apply silently without mentioning memory storage):"
            ]
            if long_term_lines:
                sections.append("Long-Term Memory:\n" + "\n".join(long_term_lines))
            if learning_lines:
                sections.append("Learning Memory:\n" + "\n".join(learning_lines))

            built_msg = SystemMessage(content="\n\n".join(sections))

        with self._memory_lock:
            if len(self._request_memory_cache) >= 128:
                self._request_memory_cache.clear()
            self._request_memory_cache[normalized_query] = built_msg

        return built_msg

    def _build_memory_system_message(self, query: str) -> Optional[SystemMessage]:
        return self._retrieve_memory_once_for_query(query)

    def _order_messages_with_memory(
        self,
        messages: Sequence[Any],
        *,
        query_hint: Optional[str] = None,
    ) -> List[Any]:
        """
        ترتيب الرسائل بحيث يكون:
        1. AGENT_SYSTEM_PROMPT
        2. رسالة الذاكرة المسترجعة (مرة واحدة فقط)
        3. سجل المحادثة ورسالة المستخدم وباقي الرسائل
        """
        msg_list = list(messages)
        if not msg_list or self._has_injected_memory(msg_list):
            return msg_list

        query_text = (query_hint or "").strip()
        if not query_text:
            for msg in reversed(msg_list):
                if isinstance(msg, HumanMessage):
                    query_text = self._extract_text_content(msg.content)
                    if query_text:
                        break

        mem_msg = self._retrieve_memory_once_for_query(query_text)
        if mem_msg is None:
            return msg_list

        system_prompt_text = getattr(_agent_mod, "AGENT_SYSTEM_PROMPT", "").strip()
        if (
            system_prompt_text
            and isinstance(msg_list[0], SystemMessage)
            and str(getattr(msg_list[0], "content", "")).strip() == system_prompt_text
        ):
            # self.chain already prepends AGENT_SYSTEM_PROMPT via self.prompt.
            return [mem_msg, *msg_list[1:]]

        # Do not prepend AGENT_SYSTEM_PROMPT here: self.chain's ChatPromptTemplate
        # already inserts it as the first SystemMessage, so adding it here would
        # duplicate the entire system prompt and waste TPM tokens.
        return [mem_msg, *msg_list]

    def _invoke_chain_locked(self, messages: Sequence[Any]) -> Any:
        with self._llm_call_lock:
            return self.chain.invoke({"messages": list(messages)})

    def _invoke_model_locked(self, messages: Sequence[BaseMessage]) -> Any:
        msg_list = list(messages)
        with self._llm_call_lock:
            try:
                return self.model.invoke(msg_list)
            except Exception as exc:
                # Retry short TPM rate-limit cooldowns (e.g. Groq `Please try again in 380ms`)
                low = str(exc or "").lower()
                m = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b", low) if ("429" in low or "rate limit" in low) else None
                if m:
                    wait_s = (float(m.group(1)) / 1000.0) if m.group(2) == "ms" else float(m.group(1))
                    if wait_s <= 5.0:
                        log.warning("Short 429 cooldown (%.2fs) in _invoke_model_locked; retrying once.", wait_s + 0.2)
                        time.sleep(wait_s + 0.2)
                        try:
                            return self.model.invoke(msg_list)
                        except Exception:
                            pass
                fb = getattr(self, "fallback_model", None)
                if fb is not None:
                    if "429" in low or "rate limit" in low or "quota" in low:
                        log.warning(
                            "Primary model hit rate/quota limit (%s); switching to fallback model.",
                            str(exc).splitlines()[0][:180],
                        )
                    else:
                        log.warning(
                            "Primary model failed in _invoke_model_locked; using fallback model.",
                            exc_info=True,
                        )
                    return fb.invoke(msg_list)
                raise

    def _invoke_extractor_model(self, messages: Sequence[BaseMessage]) -> Any:
        if self.extractor_llm is not None:
            from agent.langchain_agent import (
                get_model_name,
                is_model_on_cooldown,
                mark_model_rate_limited,
            )

            ext_name = get_model_name(self.extractor_llm)
            if ext_name and is_model_on_cooldown(ext_name) > 0.0:
                raise _RateLimitSkipError(f"Extractor model '{ext_name}' is on cooldown.")
            try:
                return self.extractor_llm.invoke(list(messages))
            except Exception as exc:
                if _is_rate_limit_error(exc):
                    if ext_name:
                        mark_model_rate_limited(ext_name, exc)
                    raise _RateLimitSkipError("Provider rate limit on background memory extraction.") from exc
                log.warning(
                    "Extractor model failed; falling back to primary model: %s",
                    str(exc)[:180],
                )
        with self._llm_call_lock:
            return self.model.invoke(list(messages))

    def _prepare_agent_messages(
        self,
        user_text: str,
        *,
        language: Optional[str] = None,
    ) -> List[BaseMessage]:
        """
        تجهيز رسائل `create_agent` بالذاكرة الدلالية المسترجعة مرة واحدة
        بدون تكرار AGENT_SYSTEM_PROMPT (لأن `create_agent` يضيفه تلقائياً).
        """
        with self._memory_lock:
            history_snapshot = list(self.chat_history)

        ordered: List[BaseMessage] = []
        mem_msg = self._retrieve_memory_once_for_query(user_text)
        if mem_msg is not None:
            ordered.append(mem_msg)

        ordered.extend(history_snapshot)
        infer_lang_fn = getattr(_agent_mod, "_infer_reply_language", None)
        resolved_lang = infer_lang_fn(user_text, language) if callable(infer_lang_fn) else language
        build_lang_fn = getattr(_agent_mod, "_build_language_directive", None)
        if callable(build_lang_fn):
            lang_msg = build_lang_fn(resolved_lang)
            if lang_msg is not None:
                ordered.append(lang_msg)
        ordered.append(HumanMessage(content=user_text))
        return ordered

    def invoke_raw(self, text_or_messages: str | List[Any]) -> Any:
        msgs: List[Any] = (
            [HumanMessage(content=text_or_messages)]
            if isinstance(text_or_messages, str)
            else list(text_or_messages)
        )
        ordered = self._order_messages_with_memory(msgs)
        return self._invoke_chain_locked(ordered)

    def run_tool_loop(
        self,
        initial_messages: List[Any],
        *,
        max_steps: int = 8,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        تنفيذ حلقة الأدوات مع حقن الذاكرة مرة واحدة وقفل استدعاءات الموديل فقط
        (دون إبقاء القفل أثناء تنفيذ الأدوات لتجنب تعطيل الخيوط الأخرى).
        """
        ordered_initial = self._order_messages_with_memory(initial_messages)
        messages: List[Any] = list(ordered_initial)
        executed_records: List[Dict[str, Any]] = []
        step = 0

        while step < max_steps:
            step += 1

            response = self._invoke_chain_locked(messages)

            if not isinstance(response, AIMessage):
                return (
                    self._extract_text_content(response),
                    executed_records,
                )

            tool_calls = getattr(response, "tool_calls", None) or []

            if not tool_calls:
                final_text = self._extract_text_content(response.content)
                return final_text, executed_records

            messages.append(response)

            for index, tool_call in enumerate(tool_calls, start=1):
                tool_name = str(tool_call.get("name", ""))
                tool_args = dict(tool_call.get("args") or {})
                call_id = str(tool_call.get("id") or f"call_{step}_{index}")

                if tool_name not in self._tool_map:
                    tool_output = json.dumps(
                        {
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": "failed",
                            "error": "Unknown tool.",
                        },
                        ensure_ascii=False,
                    )
                    executed_records.append(
                        {
                            "step": step,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": "failed",
                            "result": None,
                            "error": "Unknown tool.",
                        }
                    )
                else:
                    raw_result = self.execute_tool(tool_name, tool_args)
                    status = "success" if raw_result is not None else "failed"
                    payload: Dict[str, Any] = {
                        "tool": tool_name,
                        "arguments": tool_args,
                        "status": status,
                        "result": raw_result,
                    }
                    if raw_result is None:
                        payload["error"] = "Tool execution returned None."

                    tool_output = json.dumps(payload, ensure_ascii=False)
                    record: Dict[str, Any] = {
                        "step": step,
                        "tool": tool_name,
                        "arguments": tool_args,
                        "status": status,
                        "result": raw_result,
                    }
                    if raw_result is None:
                        record["error"] = "Tool execution returned None."
                    executed_records.append(record)

                log.info(
                    "loop step %d (tool %d/%d): %s",
                    step,
                    index,
                    len(tool_calls),
                    tool_name,
                )

                messages.append(
                    ToolMessage(
                        content=tool_output,
                        tool_call_id=call_id,
                    )
                )

        log.warning("Reached max tool loop steps (%d)", max_steps)
        return "", executed_records

    def generate_response(
        self,
        user_text: str,
        tool_name: Optional[str] = None,
        tool_result: Optional[str] = None,
        *,
        ai_message: Optional[AIMessage] = None,
        tool_messages: Optional[List[ToolMessage]] = None,
        language: Optional[str] = None,
    ) -> str:
        """
        بناء الرسائل بالترتيب المطلوب دون تعديل self._model أو self.chat_history:
        1. AGENT_SYSTEM_PROMPT
        2. رسالة الذاكرة المسترجعة
        3. سجل المحادثة
        4. رسالة المستخدم (وما يتبعها من نتائج أدوات أو توجيه لغة)
        """
        system_prompt_text = getattr(_agent_mod, "AGENT_SYSTEM_PROMPT", "")
        with self._memory_lock:
            history_snapshot = list(self.chat_history)

        tail_messages: List[BaseMessage] = [HumanMessage(content=user_text)]

        lang_hint = ""
        if language == "ar":
            lang_hint = (
                "Respond ONLY in Arabic with full Tashkeel "
                "(natural spoken plain words only, NO links, NO markdown, NO emojis, and NO punctuation marks). "
            )
        elif language == "en":
            lang_hint = (
                "Respond ONLY in English "
                "(natural spoken plain words only, NO links, NO markdown, NO emojis, and NO punctuation marks). "
            )

        if ai_message is not None and tool_messages:
            tail_messages.append(ai_message)
            tail_messages.extend(tool_messages)
            tail_messages.append(
                HumanMessage(
                    content=(
                        f"{lang_hint}"
                        "Generate a natural final response to the user "
                        "based only on the actual tool execution results above. "
                        "Do not invent success or expose raw tool output."
                    )
                )
            )
        elif tool_name is not None:
            tail_messages.append(
                HumanMessage(
                    content=(
                        f"Tool name: {tool_name}\n"
                        f"Actual execution result: {tool_result}\n\n"
                        f"{lang_hint}"
                        "Generate a natural response to the user "
                        "based only on the actual execution result. "
                        "Do not invent success or expose raw tool output."
                    )
                )
            )
        elif lang_hint:
            tail_messages.append(
                HumanMessage(
                    content=f"{lang_hint}Respond naturally to the user's request."
                )
            )

        ordered_messages: List[BaseMessage] = []
        if system_prompt_text:
            ordered_messages.append(SystemMessage(content=system_prompt_text))

        mem_msg = self._retrieve_memory_once_for_query(user_text)
        if mem_msg is not None and not self._has_injected_memory(ordered_messages):
            ordered_messages.append(mem_msg)

        ordered_messages.extend(history_snapshot)
        ordered_messages.extend(tail_messages)

        try:
            response = self._invoke_model_locked(ordered_messages)
            log.info(
                "Final LLM response type: %s",
                type(response).__name__,
            )
            raw_result = self._extract_text_content(
                getattr(response, "content", response)
            )
            clean_fn = getattr(_agent_mod, "_clean_spoken_reply", None)
            result = clean_fn(raw_result) if callable(clean_fn) else raw_result
            if not result:
                log.error(
                    "LLM returned an empty final response. Response: %r",
                    response,
                )
            return result
        except Exception:
            log.exception("Failed to generate final LLM response")
            return ""

    def _save_to_memory(
        self,
        user_text: str,
        assistant_text: str,
        executed_records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        clean_user = (user_text or "").strip()
        clean_assistant = (assistant_text or "").strip()
        if not clean_user or not clean_assistant:
            return

        records_copy = _parse_tools_used(executed_records)

        with self._memory_lock:
            super()._save_to_memory(
                clean_user,
                clean_assistant,
                executed_records=records_copy,
            )

        if is_shutting_down():
            return

        try:
            pending_id = getattr(self, "_pending_history_msg_id", None)
            self._pending_history_msg_id = None
            updated_row = None
            if pending_id is not None:
                updated_row = HistoryManager.update_message(
                    int(pending_id),
                    tools_used=records_copy,
                    ai_response=clean_assistant,
                )
            if updated_row is None:
                HistoryManager.add_message(
                    user_request=clean_user,
                    tools_used=records_copy,
                    ai_response=clean_assistant,
                )
        except Exception:
            log.exception("Failed to save message to `messages` table.")

        # Skip background LLM memory extraction when running on local CPU Ollama so it never
        # queues behind or stalls the next live voice command.
        _base_url = str(getattr(self.config, "base_url", "") or "").lower()
        _is_local_ollama = "11434" in _base_url and ("localhost" in _base_url or "127.0.0.1" in _base_url)

        if self.auto_extract_memories and not _is_local_ollama and not is_shutting_down():
            executor = _get_background_executor()
            if executor is not None:
                try:
                    executor.submit(
                        self._extract_and_store_memories_safe,
                        clean_user,
                        clean_assistant,
                        records_copy,
                    )
                except RuntimeError:
                    log.debug("Executor refused task during shutdown.")

    def _is_duplicate_memory(
        self,
        *,
        memory_type: str,
        category: str,
        subject: str,
        content: str,
        existing_rows: List[Dict[str, Any]],
    ) -> bool:
        target_norm = _normalize_text(content)
        if not target_norm:
            return True

        target_subject_norm = _normalize_text(subject or "general")
        target_tokens = set(target_norm.split())

        for row in existing_rows:
            if row.get("memory_type") != memory_type:
                continue
            if row.get("category") != category:
                continue

            existing_norm = _normalize_text(str(row.get("content") or ""))
            if not existing_norm:
                continue

            if existing_norm == target_norm:
                return True

            existing_subject_norm = _normalize_text(str(row.get("subject") or "general"))
            if target_subject_norm == existing_subject_norm and target_subject_norm != "general":
                existing_tokens = set(existing_norm.split())
                if target_tokens and existing_tokens:
                    overlap = len(target_tokens & existing_tokens) / max(
                        len(target_tokens), len(existing_tokens)
                    )
                    if overlap >= 0.85:
                        return True

        return False

    def _extract_and_store_memories_safe(
        self,
        user_text: str,
        assistant_text: str,
        executed_records: List[Dict[str, Any]],
    ) -> None:
        if is_shutting_down():
            return
        try:
            self._extract_and_store_memories(
                user_text=user_text,
                assistant_text=assistant_text,
                executed_records=executed_records,
            )
        except _RateLimitSkipError as exc:
            log.info("Skipping background memory extraction (%s).", exc)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                log.info("Skipping background memory extraction due to provider rate limit.")
            else:
                log.warning("Background memory extraction failed.", exc_info=True)

    def _extract_and_store_memories(
        self,
        *,
        user_text: str,
        assistant_text: str,
        executed_records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if is_shutting_down():
            return

        tools_list = _parse_tools_used(executed_records)
        tools_summary = (
            json.dumps(tools_list, ensure_ascii=False)
            if tools_list
            else "None"
        )

        with self._memory_lock:
            existing = self.memory_manager.get_memories(active_only=True, limit=50)

        existing_block = "\n".join(
            f"- ({m['memory_type']}/{m['category']} | {m.get('subject', 'general')}) {m['content']}"
            for m in existing[:20]
        ) or "None"

        prompt_payload = (
            f"Existing Memories:\n{existing_block}\n\n"
            f"Latest Interaction:\n"
            f"User: {user_text}\n"
            f"Tools Executed: {tools_summary}\n"
            f"Assistant: {assistant_text}\n"
        )

        res = self._invoke_extractor_model(
            [
                SystemMessage(content=MEMORY_EXTRACTOR_PROMPT),
                HumanMessage(content=prompt_payload),
            ]
        )
        if is_shutting_down():
            return

        raw = self._extract_text_content(getattr(res, "content", res)).strip()
        parsed_obj = _extract_json_object(raw)
        batch = MemoryExtractionBatch(**parsed_obj)

        with self._memory_lock:
            if is_shutting_down():
                return

            current_existing = list(
                self.memory_manager.get_memories(active_only=True, limit=100)
            )
            added_any = False

            for item in batch.memories:
                if item.confidence < _MIN_MEMORY_CONFIDENCE:
                    log.debug(
                        "Skipped memory due to low confidence (%.2f): %s",
                        item.confidence,
                        item.content,
                    )
                    continue
                if item.memory_type not in self.memory_manager.MEMORY_TYPES:
                    log.warning("Skipped invalid memory_type: %s", item.memory_type)
                    continue
                if item.category not in self.memory_manager.CATEGORIES[item.memory_type]:
                    log.warning(
                        "Skipped invalid category '%s' for type '%s'",
                        item.category,
                        item.memory_type,
                    )
                    continue

                clean_content = (item.content or "").strip()
                if not clean_content:
                    continue

                clean_subject = (item.subject or "general").strip() or "general"

                if self._is_duplicate_memory(
                    memory_type=item.memory_type,
                    category=item.category,
                    subject=clean_subject,
                    content=clean_content,
                    existing_rows=current_existing,
                ):
                    continue

                fixed_source = "ai_inference"

                try:
                    new_id = self.memory_manager.add_memory(
                        memory_type=item.memory_type,
                        category=item.category,
                        subject=clean_subject,
                        context_or_issue=item.context_or_issue,
                        content=clean_content,
                        priority=item.priority,
                        confidence=item.confidence,
                        source=fixed_source,
                        index=True,
                    )
                    if new_id is not None and int(new_id) > 0:
                        saved_row = self.memory_manager.get_memory(int(new_id), active_only=True)
                        if saved_row is not None:
                            current_existing.append(saved_row)
                        else:
                            current_existing.append(
                                {
                                    "id": int(new_id),
                                    "memory_type": item.memory_type,
                                    "category": item.category,
                                    "subject": clean_subject,
                                    "content": clean_content,
                                }
                            )
                        added_any = True
                        log.info(
                            "Stored %s memory #%s (%s): %s",
                            item.memory_type,
                            new_id,
                            item.category,
                            clean_content,
                        )
                except Exception:
                    log.warning("Failed inserting extracted memory.", exc_info=True)

            if added_any:
                self._request_memory_cache.clear()


# ------------------------------------------------------------------
# 6. التفعيل ومنع بقاء مراجع قديمة في الـ Parser
# ------------------------------------------------------------------

def _refresh_existing_parsers_if_any() -> None:
    """
    تحديث مرجع الكلاس في LLMIntentParser وأي كائنات Parser أو Agent تم إنشاؤها مسبقاً.
    """
    parser_cls = getattr(_parser_mod, "LLMIntentParser", None)
    if parser_cls is None:
        return

    for attr_name in ("GenoLangChainAgent", "_agent_cls"):
        if hasattr(parser_cls, attr_name):
            try:
                setattr(parser_cls, attr_name, DatabaseBackedGenoAgent)
            except Exception:
                pass

    for obj in gc.get_objects():
        if isinstance(obj, parser_cls):
            current_agent = getattr(obj, "agent", None)
            if (
                current_agent is not None
                and isinstance(current_agent, _OriginalGenoLangChainAgent)
                and not isinstance(current_agent, DatabaseBackedGenoAgent)
            ):
                try:
                    replacement = DatabaseBackedGenoAgent(
                        current_agent.config,
                        llm=getattr(current_agent, "_base_llm", None),
                        tools=getattr(current_agent, "tools", None),
                        max_history_messages=getattr(
                            current_agent, "max_history_messages", None
                        ),
                    )
                    obj.agent = replacement
                except Exception:
                    log.debug(
                        "Could not upgrade pre-existing parser agent instance.",
                        exc_info=True,
                    )


def activate() -> None:
    """استبدال GenoLangChainAgent قبل إنشاء أي Agent أو Parser."""
    with _INIT_LOCK:
        _agent_mod.GenoLangChainAgent = DatabaseBackedGenoAgent  # type: ignore[misc]
        _parser_mod.GenoLangChainAgent = DatabaseBackedGenoAgent  # type: ignore[misc]
        _refresh_existing_parsers_if_any()
    log.info("GENO AI connected to DB with thread-safe memory & history.")


activate()