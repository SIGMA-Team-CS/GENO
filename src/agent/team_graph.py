"""LangGraph Multi-Agent Team (Parent 120B + Specialist Sub-Agents 20B) for GENO.

Architecture (Token-Optimal Hybrid Routing):
--------------------------------------------
When `agent_mode == "team"` is enabled, every user turn enters a LangGraph `StateGraph`:

1. `auto_router` (0 LLM tokens, <1 ms deterministic triage):
   - Pure chat / general Q&A -> `chat_node` (0 tool schemas bound; 20B for quick chat, 120B for deep Q&A).
   - Simple 1-domain command (e.g. volume, brightness, battery, reminder, simple search, open app/site)
     -> routes DIRECTLY to the single matching `20B` specialist (`system`, `info`, `browser`, or `desktop`)
     with ONLY its 2-6 tools and returns directly (0 Parent calls -> huge token & latency savings!).
   - Complex / multi-step / cross-domain requests (e.g. "open Chrome, create API key, save it to a file")
     -> routes to `parent_node` (`120B` Supervisor) which carries ONLY 4 tiny delegation tools
     (`delegate_system`, `delegate_browser`, `delegate_desktop`, `delegate_info`) and coordinates
     the `20B` specialists sequentially or in parallel, then synthesizes one clean spoken reply.

On Groq, splitting Parent = `openai/gpt-oss-120b` and Sub-Agents = `openai/gpt-oss-20b`
uses TWO independent 8,000 TPM buckets (16,000 combined TPM) while shrinking tool schemas
per specialist by ~70%.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from agent.tools import get_parent_tool_catalog, get_tool_docs_for, resolve_tool_alias
from config import LLMConfig

log = logging.getLogger(__name__)

# Default Groq specialist/parent split
GROQ_PARENT_MODEL = "openai/gpt-oss-120b"
GROQ_SUBAGENT_MODEL = "openai/gpt-oss-20b"

# Collects every real tool executed by sub-agents during a Parent-orchestrated turn
_TEAM_SUBAGENT_RECORDS: ContextVar[Optional[tuple[List[Dict[str, Any]], threading.Lock]]] = ContextVar(
    "geno_team_subagent_records", default=None
)
# Tracks `(domain, normalized_task)` delegated within the current Parent turn to prevent duplicate loops
_TEAM_DELEGATION_SEEN: ContextVar[Optional[set[tuple[str, str]]]] = ContextVar(
    "geno_team_delegation_seen", default=None
)

# ---------------------------------------------------------------------------
# Specialist tool groups (every one of GENO's consolidated tools is covered)
# ---------------------------------------------------------------------------

SPECIALIST_TOOL_NAMES: Dict[str, tuple[str, ...]] = {
    "system": (
        "system_power",
        "audio_media",
        "system_settings",
    ),
    "browser": (
        "browser",
        "web_search",
        "screen_gui",
        "tool_help",
    ),
    "desktop": (
        "desktop_app",
        "screen_gui",
        "vision_ocr",
        "file_manager",
        "system_settings",
        "run_shell",
        "tool_help",
    ),
    "info": (
        "web_search",
        "reminders",
    ),
}

# ---------------------------------------------------------------------------
# Compact, high-precision specialist prompts (~40-65 tokens each)
# ---------------------------------------------------------------------------

_SPOKEN_STYLE_RULE = (
    "ACCESSIBILITY RULE: Treat the user as someone who CANNOT touch the mouse or keyboard — "
    "do EVERYTHING on the computer for them using your tools and NEVER tell them to visit a website, open an app, click a button, fill files manually, or check anything themselves. "
    "NEVER create empty placeholder files (`touch`) when the user wants real content (e.g. news/notes/summaries) — fetch the real content first and write it into the files. "
    "If a tool ALREADY succeeded in this turn, report what you DID in past tense (never ask 'if that works' or say 'I can create...' after already doing it). "
    "Reply in ONE short natural spoken sentence matching the user's language "
    "(Arabic with Tashkeel if Arabic, English if English). "
    "NO links, NO URLs, NO markdown, NO emojis, NO punctuation. Never invent success."
)

SPECIALIST_PROMPTS: Dict[str, str] = {
    "system": (
        "You are GENO's System Specialist on Linux. "
        "Use `system_power` for lock/suspend/reboot/shutdown/logout, `audio_media` for speaker/mic volume (0..100%) and media playback (play/pause/stop/next/previous/now_playing), "
        "and `system_settings` for brightness, dark/light theme, DND, night light, screenshot, notifications, Wi-Fi/Bluetooth, clipboard, and full system status (battery/CPU/RAM/time). "
        + _SPOKEN_STYLE_RULE
    ),
    "browser": (
        "You are GENO's Browser Specialist on Linux. "
        "Use `browser` first (leave `browser='default'` to automatically use the user's OS default browser — only pass `'firefox'`/`'chrome'`/`'brave'`/`'edge'` when explicitly requested or continuing an active session; "
        "for `navigate`, pass the URL in `text_data` or `url`; use `explore` once then click via [gN] ID or label; combine steps with `sequence`). "
        "YouTube rules: navigate directly to `https://www.youtube.com/results?search_query=<query>`, wait/explore, and check `(playlist)` vs `(video)` tags. "
        "A YouTube video is ONLY playing when the current page URL contains `/watch?v=`! If clicking a playlist opened `/playlist?list=` or a channel page, "
        "you MUST `explore` (and `scroll` to bottom if the user asked for the LAST video in the playlist) and click the target `(video)`/`(playlist-video)` link so `/watch?v=` opens! "
        "If DOM fails and you fall back to `screen_gui`, ALWAYS finish the full task: use `screen_gui(action='type_text', x=..., y=..., text_data=..., press_enter=True)` "
        "in one call (or follow `click` immediately with `type_text` + `hotkey('enter')`, then `inspect` and click the result). "
        "NEVER stop after only clicking an input box or playlist link, NEVER loop on `explore`, and NEVER claim a video is playing unless `/watch?v=` actually opened. "
        + _SPOKEN_STYLE_RULE
    ),
    "desktop": (
        "You are GENO's Desktop, Vision & Files Specialist on Linux. "
        "ALWAYS use `file_manager` FIRST for ALL local file/folder tasks: creating folders (`create_folder`), creating/writing/appending/reading/opening files (`create_file`, `append_file`, `read_file`, `open`), listing (`list`), moving/renaming (`move`), copying (`copy`), deleting to Trash (`delete`), and fuzzy searching (`search` with `query` + `similar_names`) — NEVER jump to `run_shell` for normal file/folder tasks! "
        "Use `desktop_app` to `open`, `close`, `focus`, or `list_apps` for ANY Linux application (Native, Snap, Flatpak, or GNOME Settings panels) — NEVER use `run_shell` (`pkill`/`kill`) just to open or close an app! "
        "Use `vision_ocr` for front camera photos (`camera`), reading/explaining open PDF or Word files (`document`), or visual screen description (`screen`). "
        "Ubuntu GNOME Settings shortcut: open a panel directly via `desktop_app(action='open', app_name='gnome-control-center', text_data='system')` (Region & Language is inside 'system'; also 'keyboard', 'wifi', 'bluetooth', 'sound', 'display', 'mouse', 'power', 'background', 'privacy'). "
        "For UI automation: Tier 1 `desktop_app` (AT-SPI2) -> Tier 2 `screen_gui` (visual OCR + full direct mouse/keyboard control on Wayland & X11: click, double-click, right-click, move, scroll, drag, type_text, hotkey) "
        "-> Tier 3 `run_shell` (ONLY when genuinely needed; NEVER run dummy commands like `echo 'done'`). "
        "You CAN both see the screen and interact with it directly via `screen_gui` — NEVER tell the user you cannot interact with the screen. "
        + _SPOKEN_STYLE_RULE
    ),
    "info": (
        "You are GENO's Information & Reminders Specialist. "
        "Use `web_search` for live facts/news/weather/prices (automatically uses the user's default browser) and `reminders` for alarms/timers/reminders. "
        + _SPOKEN_STYLE_RULE
    ),
}

PARENT_SUPERVISOR_PROMPT = (
    "You are GENO's Parent Orchestrator (Supervisor) on Linux.\n"
    "You have ONE delegation tool: `delegate_subagent(task, tools)`.\n"
    "Pick ONLY the 1-3 exact tool names needed for each subtask from this catalog — "
    "the system automatically equips the Sub-Agent with ONLY those tools plus their full parameter documentation!\n\n"
    "Available Tools:\n"
    + get_parent_tool_catalog()
    + "\n\nRules:\n"
    "1. Pass a clear, concrete `task` (exact URLs, names, panel names, values) AND the minimal `tools` list (1-3 tool names). NEVER pass a bare tool name as `task`.\n"
    "   For ALL local file/folder tasks (creating folders, creating/writing/appending/reading/opening files, listing, moving, copying, deleting, or fuzzy searching), use `tools=['file_manager']` (or `['web_search', 'file_manager']` to fetch info and save to files) — NEVER use `run_shell` for simple file/folder tasks!\n"
    "2. For YouTube search+play or opening websites, use `tools=['browser']` with `browser='default'` (the user's OS default browser — only pass `'firefox'`/`'chrome'`/`'brave'` when the user explicitly names one or `[LIVE SESSION STATE]` is already in that browser). Give the direct URL `https://www.youtube.com/results?search_query=<query>` (add `'screen_gui'` only if DOM fails).\n"
    "3. When the user says 'الإعدادات' or 'Settings' WITHOUT explicitly naming Chrome/Firefox/browser, ALWAYS mean Ubuntu GNOME System Settings (`gnome-control-center`) — NEVER Chrome (`chrome://settings`) or Google websites! "
    "Use `tools=['desktop_app', 'screen_gui']` and instruct `desktop_app(action='open', app_name='gnome-control-center', text_data='system')` (Region & Language is inside 'system'). "
    "If the user says 'تغيير اللغة العربي / للعربي / إلى العربية', the target language is ARABIC (switch TO Arabic). "
    "Note: On Ubuntu GNOME, to actually change 'Your Account -> Language' via shell (if UI clicking fails), use `gdbus call --system --dest org.freedesktop.Accounts --object-path /org/freedesktop/Accounts/User$(id -u) --method org.freedesktop.Accounts.User.SetLanguage <locale>` (pick an installed locale from `locale -a`, e.g. `ar_EG.UTF-8` or `en_US.UTF-8`) — `localectl` alone does NOT change Your Account language!\n"
    "4. Keep delegations concise (1-2 focused sub-agent calls max per turn). Check the `[Executed: ...]` trace returned by each sub-agent: if it stopped early, delegate the remaining step(s) with adjusted instructions — NEVER repeat the exact same failed delegation or jump to Chrome for local system settings.\n"
    "5. Synthesize the final answer based ONLY on actual executed tool results. "
    + _SPOKEN_STYLE_RULE
)

DIRECT_CHAT_PROMPT = (
    "You are GENO (جينو), a helpful bilingual (Arabic & English) Linux desktop voice assistant. "
    "YOUR name is GENO — NEVER confuse the user's name with your own name "
    "(e.g. if the user says 'أنا اسمي أحمد' or asks 'أنا اسمي إيه؟', they mean the USER's name, NOT yours; "
    "reply warmly like 'تَشَرَّفْتُ بِكَ يَا أَحْمَدُ سَأَتَذَكَّرُ اسْمَكَ' or 'اسْمُكَ أَحْمَدُ'). "
    "Use any remembered facts or conversation history provided. "
    "You have NO tools in this chat mode: NEVER write JSON, tool names, code blocks, or claim you clicked/opened/changed anything on the computer. "
    "Answer concisely and naturally. "
    + _SPOKEN_STYLE_RULE
)


# ---------------------------------------------------------------------------
# Zero-token deterministic Auto-Router
# ---------------------------------------------------------------------------

_SYSTEM_PAT = re.compile(
    r"\b("
    r"volume|mute|unmute|mic\s*mute|louder|quieter|sound|brightness|dim|bright|screen\s*off|"
    r"wifi|wi-fi|bluetooth|airplane|hotspot|battery|charge|charging|time|clock|cpu|ram|memory|"
    r"pause|resume|play\s+music|next\s+track|previous\s+track|next\s+song|prev\s+song|now\s+playing|media|spotify|"
    r"clipboard|paste|copy|lock\s+screen|sleep|suspend|shutdown|shut\s+down|power\s*off|reboot|restart|logout|log\s+out|"
    r"dark\s+mode|light\s+mode|night\s+light|do\s+not\s+disturb|minimize|maximize|workspace"
    r")\b|"
    r"(الصوت|صوت|اعلي|علي|وطي|اكتم|كتم|المايك|الميكروفون|السطوع|سطوع|اضاءة|إضاءة|نور\s+الشاش|"
    r"واي\s*فاي|الواي\s*فاي|بلوتوث|البلوتوث|البطارية|بطارية|الشحن|حالة\s+الجهاز|"
    r"الساع[ةه]\s*(?:كام|الآن|الان|دلوقتي|الحالية)|(?:كم|ما)\s+الساع[ةه]|الوقت\s*(?:الآن|الان|كام|دلوقتي)|"
    r"شغل\s+الموسيقى|وقف\s+الموسيقى|الاغنية|الأغنية|الميديا|كليب\s*بورد|الحافظة|انسخ|"
    r"اقفل\s+الشاشة|اقفل\s+(?:الجهاز|الكمبيوتر|اللاب)|طفي\s+الجهاز|اطفي\s+الجهاز|اعادة\s+تشغيل|إعادة\s+تشغيل|ريستارت|وضع\s+السكون|تسجيل\s+الخروج|الوضع\s+(?:الليلي|الداكن|الفاتح))",
    re.IGNORECASE,
)

_BROWSER_PAT = re.compile(
    r"\b("
    r"chrome|chromium|firefox|browser|youtube|video|current\s+page|google\.com|gmail|whatsapp\s+web|github|groq|"
    r"tab|tabs|website|webpage|http://|https://|www\.|url|console\.groq"
    r")\b|"
    r"(كروم|جوجل\s*كروم|فاير\s*ف[اآو]كس|المتصفح|متصفح|يوتيوب|اليوتيوب|فيديو|الفيديو|جيميل|واتساب\s+ويب|"
    r"تاب|تبويب|موقع|صفحة\s+الويب|الصفحة\s+الحالية|الصفحه\s+الحاليه|جروك)",
    re.IGNORECASE,
)

_DESKTOP_PAT = re.compile(
    r"\b("
    r"screen|visual\s+control|mouse|cursor|click|double\s+click|right\s+click|left\s+click|scroll|screenshot|ocr|"
    r"camera|webcam|photo|pdf|word|docx|document|"
    r"terminal|bash|shell|script|folder|directory|file|files|mkdir|notepad|gedit|vscode|code|"
    r"calculator|nautilus|settings|language\s+settings|region\s*&\s*language|libreoffice|vlc|telegram|discord|window|app|application"
    r")\b|"
    r"(الشاشة|الشاشه|التحكم\s+(?:ال)?(?:بصري|وطري|مرئي)|تحكم\s+بصري|الماوس|ماوس|المؤشر|اضغط|دوس|انقر|كليك|"
    r"اسكرين|سكرين|لقطة\s+شاشة|"
    r"كاميرا|الكاميرا|صورني|صورة\s+من\s+الكاميرا|بي\s*دي\s*اف|وورد|مستند|"
    r"تيرمينال|ملف|مجلد|فولدر|الألة\s+الحاسبة|الآلة\s+الحاسبة|حاسبة|"
    r"(?:ال)?إعدادات|(?:ال)?اعدادات|لغة\s+النظام|المنطقة\s+واللغة|(?:غي[ّ]?ر|تغيير|بد[ّ]?ل|حو[ّ]?ل)\s+(?:ال)?لغة|"
    r"تطبيق|برنامج|اقفل\s+برنامج)",
    re.IGNORECASE,
)

_INFO_PAT = re.compile(
    r"\b("
    r"remind|reminder|reminders|alarm|timer|schedule|search|google\s+search|look\s+up|"
    r"weather|forecast|news|headline|headlines|breaking|price\s+of|exchange\s+rate|score|latest|"
    r"today|tonight|right\s+now|currently|happening|what\s+happened|live|current|stock|crypto|bitcoin|dollar|gold\s+price|match"
    r")\b|"
    r"(فكرني|ذكرني|تذكير|منبه|مؤقت|تايمر|احفظ\s+عندك|عندي\s+موعد|عندي\s+مناقش|"
    r"ابحث|ابحثلي|دور\s+على|دورلي|سرش|الطقس|الجو|حرارة|الأخبار|الاخبار|أخبار|اخبار|خبر|تخبر|"
    r"اليوم|النهاردة|النهارده|دلوقتي|حاليا|حالياً|أحداث|احداث|بكام|سعر|الدولار|الذهب|الدهب|مباراة|ماتش|نتيجة|مواعيد|المترو|مترو|إيه\s+اللي\s+حصل|ايه\s+اللي\s+حصل|ماذا\s+حدث)",
    re.IGNORECASE,
)

# Phrases that strongly indicate multi-step / complex workflows best planned by 120B Parent
_COMPLEX_CONNECTOR_PAT = re.compile(
    r"\b("
    r"and\s+then|after\s+that|then\s+|also\s+|create\s+.*\s+and\s+|save\s+.*\s+to\s+|"
    r"and\s+(?:play|watch|open|click|search|type|send|delete|create|save|find|download|select)|"
    r"(?:open|go\s+to)\s+.*\s+(?:search|play|watch|click|type|find)|"
    r"search\s+.*\s+(?:play|watch|click|open)"
    r")\b|"
    r"(وبعدين|وبعد\s+كده|وبعدها|ثم\s+|وكمان\s+|واحفظ|وحطه\s+في|وابعته|وبحيث|"
    r"وشغل|وابحث|ودور|وافتح|واكتب|واضغط|ودوس)",
    re.IGNORECASE,
)

_COMPLEX_WORKFLOW_PAT = re.compile(
    r"\b("
    r"api\s*key|sign\s*in|log\s*in|sign\s*up|change\s+(?:the\s+)?language|switch\s+(?:the\s+)?language|delete\s+.*\s+key|create\s+.*\s+key|workflow|"
    r"playlist|(?:last|latest|newest|first|recent)\s+video"
    r")\b|"
    r"(مفتاح\s*api|اعمل\s+api|انشئ\s+api|احذف\s+مفتاح|(?:غي[ّ]?ر|تغيير|بد[ّ]?ل|حو[ّ]?ل)\s+(?:ال)?لغة|سجل\s+دخول|اعمل\s+حساب|اتحكم\s+في\s+الشاش|"
    r"بلاي\s*لست|بلايليست|قائمة\s*تشغيل|(?:اخر|آخر|لآخر|لاخر|احدث|أحدث|اول|أول)\s+فيديو)",
    re.IGNORECASE,
)


_LOCAL_FILE_SEARCH_ONLY_PAT = re.compile(
    r"\b(file|files|folder|directory|pdf|word|docx|document)\b|(ملف|مجلد|فولدر|بي\s*دي\s*اف|وورد|مستند)",
    re.IGNORECASE,
)
_LIVE_OR_CREATE_PAT = re.compile(
    r"\b(news|weather|price|online|web|internet|create|make|write|save|put|fill|and)\b|"
    r"(أخبار|اخبار|خبر|الطقس|سعر|انشئ|أنشئ|اعمل|اكتب|احفظ|حط|وحط|واحفظ)",
    re.IGNORECASE,
)
_FOLLOWUP_RETRY_PAT = re.compile(
    r"\b(try|again|retry|instead|still|also|now)\b|(تاني|جرب|حاول|برضو|لسه|بدل|دلوقتي)",
    re.IGNORECASE,
)
_CHAT_FOLLOWUP_ACTION_PAT = re.compile(
    r"\b(yes|yeah|ok|okay|sure|do\s+it|go\s+ahead|try|use|proceed|continue)\b|"
    r"(استخدم|جرب|جرّب|نفذ|نفّذ|اعمل|شغل|شغّل|افتح|آه|اه|أيوه|ايوه|نعم|تمام|ماشي|يلا)",
    re.IGNORECASE,
)
_PREV_OFFERED_TOOL_PAT = re.compile(
    r"(فشلت|فشل|أجرب|التحكم\s+البصري|البصري|فايرفوكس|المتصفح|النقر|الفيديو|الضغط|"
    r"firefox|chrome|browser|screen_gui|visual|click|failed|try\s+again|retry)",
    re.IGNORECASE,
)
_CORRECTION_FOLLOWUP_PAT = re.compile(
    r"(وليس|مش\s+|أنا\s+ذكرت|انا\s+ذكرت|أنا\s+قلت|انا\s+قلت|قصدت|أقصد|اقصد|أنا\s+أريد|انا\s+اريد|انا\s+عايز|أنا\s+عايز|"
    r"غلط|خطأ|لم\s+يتم|مشتغلش|مفتحش|ما\s+فتحش|ما\s+شتغلش|بدل|غيره|غيّره|أنت\s+حاليا\s+شغلت|انت\s+حاليا\s+شغلت|"
    r"\b(?:i\s+meant|i\s+said|not\s+that|wrong|didn't\s+(?:open|click|play)|did\s+not\s+(?:open|click|play)|instead\s+of)\b)",
    re.IGNORECASE,
)
_URL_EXTRACT_RE = re.compile(r"https?://[^\s)'\"<>]+")


def classify_route(user_text: str) -> str:
    """Zero-token deterministic triage for `Agent Team` mode.

    Returns one of: `"chat"`, `"chat_120b"`, `"system"`, `"info"`, `"browser"`, `"desktop"`, `"parent"`.
    """
    text = (user_text or "").strip()
    if not text:
        return "chat"

    domains: List[str] = []
    if _SYSTEM_PAT.search(text):
        domains.append("system")
    if _BROWSER_PAT.search(text):
        domains.append("browser")
    if _DESKTOP_PAT.search(text):
        domains.append("desktop")
    if _INFO_PAT.search(text):
        domains.append("info")

    # 1. Pure conversational query (no action/device/browser/info tools needed)
    if not domains:
        if len(text) >= 180:
            return "chat_120b"
        return "chat"

    # 2. Complex multi-step or cross-domain workflow -> 120B Parent orchestrates 20B sub-agents
    if len(domains) >= 2:
        # Exception: browser + web_search ("ابحث في كروم / يوتيوب") is purely browser_agent unless multi-step
        if set(domains) == {"browser", "info"} and not _COMPLEX_CONNECTOR_PAT.search(text) and not _COMPLEX_WORKFLOW_PAT.search(text):
            return "browser"
        # Exception: pure local file/document lookup ("ابحثلي عن ملف geno" / "search for file ...")
        # ONLY when NOT asking for live info (news/weather) or creating/saving files!
        if (
            set(domains) == {"desktop", "info"}
            and not _COMPLEX_CONNECTOR_PAT.search(text)
            and not _COMPLEX_WORKFLOW_PAT.search(text)
            and _LOCAL_FILE_SEARCH_ONLY_PAT.search(text)
            and not _LIVE_OR_CREATE_PAT.search(text)
        ):
            return "desktop"
        return "parent"

    if _COMPLEX_CONNECTOR_PAT.search(text) or _COMPLEX_WORKFLOW_PAT.search(text):
        return "parent"

    # 3. Single, straightforward domain -> go straight to the 20B specialist (0 Parent LLM calls!)
    return domains[0]


# ---------------------------------------------------------------------------
# Model Resolution (Groq: Parent 120B + Sub-agents 20B)
# ---------------------------------------------------------------------------

def resolve_team_models(
    config: LLMConfig,
    base_model: Any,
    build_chat_model_fn: Any,
) -> tuple[Any, Any, str, str]:
    """Return `(parent_model, subagent_model, parent_model_name, subagent_model_name)`.

    On Groq:
      - Parent = `openai/gpt-oss-120b` (or `GENO_PARENT_MODEL` override)
      - Sub-agents = `openai/gpt-oss-20b` (or `GENO_SUBAGENT_MODEL` override)
    On non-Groq providers:
      - Both default to the user's configured model unless env overrides are set.
    """
    is_groq = any(h in (config.base_url or "").lower() for h in ("groq.com", "script.google.com"))
    env_parent = (os.getenv("GENO_PARENT_MODEL") or "").strip()
    env_sub = (os.getenv("GENO_SUBAGENT_MODEL") or "").strip()
    db_sub = ""
    if not env_sub:
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if DatabaseManager.is_connected():
                db_sub = (UserPreferenceManager.get_value("subagent_model", "") or "").strip()
        except Exception:
            db_sub = ""

    if env_parent:
        parent_name = env_parent
    else:
        parent_name = config.model

    if env_sub:
        sub_name = env_sub
    elif db_sub:
        sub_name = db_sub
    else:
        sub_name = parent_name

    parent_model = (
        base_model
        if parent_name == config.model
        else build_chat_model_fn(replace(config, model=parent_name))
    )
    subagent_model = (
        base_model
        if sub_name == config.model
        else build_chat_model_fn(replace(config, model=sub_name))
    )
    return parent_model, subagent_model, parent_name, sub_name


# ---------------------------------------------------------------------------
# LangGraph Multi-Agent Team State & Graph Builder
# ---------------------------------------------------------------------------

class TeamGraphState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    route: str
    user_text: str
    language: str
    thread_id: str
    final_text: str
    executed_records: List[Dict[str, Any]]


def _extract_new_tool_records(
    messages: Sequence[BaseMessage],
    *,
    start_idx: int = 0,
    subagent_label: str = "",
) -> List[Dict[str, Any]]:
    new_msgs = list(messages[start_idx:]) if start_idx <= len(messages) else list(messages)
    outputs_by_id: Dict[str, str] = {}
    for msg in new_msgs:
        if isinstance(msg, ToolMessage):
            cid = str(getattr(msg, "tool_call_id", "") or "")
            if cid:
                outputs_by_id[cid] = _msg_to_text(msg.content)

    records: List[Dict[str, Any]] = []
    step_idx = 0
    for msg in new_msgs:
        if not isinstance(msg, AIMessage):
            continue
        tcs = getattr(msg, "tool_calls", None) or []
        if not tcs:
            continue
        step_idx += 1
        for tc in tcs:
            tname = str(tc.get("name", ""))
            targs = dict(tc.get("args") or {})
            cid = str(tc.get("id") or "")
            raw_out = outputs_by_id.get(cid, "")
            low = raw_out.strip().lower()
            if '"status": "rejected"' in low or "'status': 'rejected'" in low:
                status = "rejected"
            elif low.startswith("error:") or low.startswith("failed"):
                status = "failed"
            else:
                status = "success"
            rec: Dict[str, Any] = {
                "step": step_idx,
                "tool": tname,
                "arguments": targs,
                "status": status,
                "result": raw_out,
            }
            if subagent_label:
                rec["subagent"] = subagent_label
            records.append(rec)
    return records


def _msg_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return " ".join(parts).strip()
    return str(content).strip() if content else ""


def _extract_last_ai_text(
    messages: Sequence[BaseMessage],
    *,
    start_idx: int = 0,
    clean_fn: Any = None,
    inline_recover_fn: Any = None,
    valid_tool_names: Optional[set[str]] = None,
) -> str:
    new_msgs = list(messages[start_idx:]) if start_idx <= len(messages) else list(messages)
    for msg in reversed(new_msgs):
        if not isinstance(msg, AIMessage):
            continue
        txt = _msg_to_text(msg.content)
        if not txt:
            continue
        if txt.startswith(
            ("Model call limits exceeded", "Tool call limits exceeded", "Model call failed after")
        ):
            continue
        if inline_recover_fn and valid_tool_names and inline_recover_fn(txt, valid_tool_names):
            continue
        return clean_fn(txt) if callable(clean_fn) else txt
    return ""


class GenoAgentTeam:
    """LangGraph-powered Parent (120B) + Specialist Sub-Agents (20B) orchestrator."""

    def __init__(
        self,
        *,
        config: LLMConfig,
        base_model: Any,
        tools: Sequence[BaseTool],
        checkpointer: InMemorySaver,
        confirm_destructive: bool,
        approved_shell_threads: set[str],
        build_chat_model_fn: Any,
        middleware_helpers: Dict[str, Any],
    ) -> None:
        self.config = config
        self._tool_map: Dict[str, BaseTool] = {t.name: t for t in tools}
        self._checkpointer = checkpointer
        self._confirm_destructive = confirm_destructive
        self._approved_shell_threads = approved_shell_threads
        self._mw = middleware_helpers

        (
            self.parent_model,
            self.subagent_model,
            self.parent_model_name,
            self.subagent_model_name,
        ) = resolve_team_models(config, base_model, build_chat_model_fn)

        self._specialists: Dict[str, Any] = {}
        self._scoped_specialists: Dict[tuple[str, ...], Any] = {}
        self._parent_agent: Any = None
        self._graph: Any = None
        self._session_state: Dict[str, Dict[str, Any]] = {}
        self._state_lock = threading.Lock()

        log.info(
            "GenoAgentTeam initialized (Parent=%s | Sub-Agents=%s)",
            self.parent_model_name,
            self.subagent_model_name,
        )

    def _build_specialist(self, domain: str) -> Any:
        if domain in self._specialists:
            return self._specialists[domain]

        wanted = SPECIALIST_TOOL_NAMES[domain]
        spec_tools = [self._tool_map[n] for n in wanted if n in self._tool_map]
        tool_names = {t.name for t in spec_tools}

        retry_mw = (
            self._mw["tpm_retry"](max_retries=3, max_wait_s=28.0)
            if "tpm_retry" in self._mw
            else ModelRetryMiddleware(
                max_retries=2,
                initial_delay=1.5,
                backoff_factor=2.0,
                max_delay=8.0,
                jitter=True,
                on_failure="error",
            )
        )
        middleware: List[Any] = [
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
            # Patient outer retry ONLY if both primary and fallback fail (honors exact Groq Retry-After!)
            retry_mw,
        ]
        # Cross-fallback: if 20B hits 429/TPD or cooldown, switch immediately (0ms) to 120B
        if self.parent_model is not self.subagent_model:
            middleware.append(ModelFallbackMiddleware(self.parent_model))
        middleware.append(self._mw["compact"]())
        middleware.append(self._mw["inline_recovery"](tool_names))
        middleware.append(self._mw["repeat_guard"]())
        if tool_names & {"run_shell", "run_shell_script", "file_manager", "file_search"}:
            middleware.append(
                self._mw["shell_confirm"](
                    self._confirm_destructive,
                    approved_threads=self._approved_shell_threads,
                )
            )

        docs_block = get_tool_docs_for(wanted)
        sys_prompt = SPECIALIST_PROMPTS[domain]
        if docs_block:
            sys_prompt = f"{sys_prompt}\n\nTOOL PARAMETER REFERENCE:\n{docs_block}"

        agent = create_agent(
            model=self.subagent_model,
            tools=spec_tools,
            system_prompt=sys_prompt,
            middleware=middleware,
        )
        self._specialists[domain] = agent
        return agent

    def _build_scoped_specialist(self, tool_names_tuple: tuple[str, ...]) -> Any:
        """Build/cache a focused Sub-Agent bound ONLY to `tool_names_tuple` with full auto-injected docs."""
        if tool_names_tuple in self._scoped_specialists:
            return self._scoped_specialists[tool_names_tuple]

        spec_tools = [self._tool_map[n] for n in tool_names_tuple if n in self._tool_map]
        tool_names = {t.name for t in spec_tools}

        retry_mw = (
            self._mw["tpm_retry"](max_retries=3, max_wait_s=28.0)
            if "tpm_retry" in self._mw
            else ModelRetryMiddleware(
                max_retries=2,
                initial_delay=1.5,
                backoff_factor=2.0,
                max_delay=8.0,
                jitter=True,
                on_failure="error",
            )
        )
        middleware: List[Any] = [
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
            retry_mw,
        ]
        if self.parent_model is not self.subagent_model:
            middleware.append(ModelFallbackMiddleware(self.parent_model))
        middleware.append(self._mw["compact"]())
        middleware.append(self._mw["inline_recovery"](tool_names))
        middleware.append(self._mw["repeat_guard"]())
        if tool_names & {"run_shell", "run_shell_script", "file_manager", "file_search"}:
            middleware.append(
                self._mw["shell_confirm"](
                    self._confirm_destructive,
                    approved_threads=self._approved_shell_threads,
                )
            )

        docs_block = get_tool_docs_for(tool_names_tuple)
        sys_prompt = (
            "You are a focused GENO Specialist Sub-Agent on Linux. "
            "Complete the assigned task completely using ONLY your assigned tool(s) below. "
            "Never stop early (e.g. after clicking a search box or playlist link without finishing), "
            "never loop on `explore`, and never claim success unless a tool actually completed the goal. "
            + _SPOKEN_STYLE_RULE
            + (f"\n\nEXACT TOOL REFERENCE:\n{docs_block}" if docs_block else "")
        )

        agent = create_agent(
            model=self.subagent_model,
            tools=spec_tools,
            system_prompt=sys_prompt,
            middleware=middleware,
        )
        self._scoped_specialists[tool_names_tuple] = agent
        return agent

    def _resolve_requested_tools(self, tools: Any) -> tuple[str, ...]:
        raw_list: List[str] = []
        if isinstance(tools, str):
            s = tools.strip()
            if s.startswith("["):
                import ast, json

                for parser in (json.loads, ast.literal_eval):
                    try:
                        parsed = parser(s)
                        if isinstance(parsed, list):
                            raw_list = [str(x) for x in parsed]
                            break
                    except Exception:
                        pass
            if not raw_list:
                raw_list = [p.strip() for p in re.split(r"[,;\s]+", s) if p.strip()]
        elif isinstance(tools, (list, tuple, set)):
            raw_list = [str(x) for x in tools]

        resolved: List[str] = []
        for item in raw_list:
            canon = resolve_tool_alias(item)
            if canon in self._tool_map and canon not in resolved:
                resolved.append(canon)
        return tuple(resolved[:4])

    def _run_scoped_subagent(self, task: str, tools: Any) -> str:
        """Invoke a tool-scoped Sub-Agent with auto-injected full docs and loop guards."""
        clean_task = re.sub(r"\s+", " ", (task or "").strip())
        norm_task = clean_task.lower()
        bare_tool_names = set(self._tool_map.keys()) | {
            "run_shell_script",
            "linux_app_controller",
            "web_app_controller",
            "screen_controller",
            "firefox_controller",
        }
        if not clean_task or norm_task in bare_tool_names or len(clean_task.split()) < 2:
            log.warning("Blocked invalid bare delegation: %r", task)
            return (
                f"Error: Invalid delegation task '{clean_task}'. "
                "Provide a clear, concrete action description (not a bare tool name) or give your final reply."
            )

        resolved_tools = self._resolve_requested_tools(tools)
        if not resolved_tools:
            return (
                f"Error: No valid tools in {tools!r}. "
                f"Choose 1-3 exact tool names from: {', '.join(sorted(k for k in self._tool_map if k != 'tool_help'))}."
            )

        label = "+".join(resolved_tools)
        seen_set = _TEAM_DELEGATION_SEEN.get()
        if seen_set is not None:
            sig = (label, norm_task)
            if sig in seen_set:
                log.warning("Blocked duplicate delegation [%s]: %s", label, clean_task[:100])
                return (
                    f"Blocked duplicate delegation [{label}] (already ran this exact task). "
                    "Try a genuinely different tool/approach or summarize honestly to the user."
                )
            seen_set.add(sig)

        spec = self._build_scoped_specialist(resolved_tools)
        log.info(
            "Team Parent(%s) -> subagent[%s](%s): %s",
            self.parent_model_name,
            label,
            self.subagent_model_name,
            clean_task[:120],
        )
        in_msgs = [HumanMessage(content=clean_task)]
        res = spec.invoke({"messages": in_msgs})
        msgs = list((res or {}).get("messages") or [])
        recs = _extract_new_tool_records(msgs, start_idx=len(in_msgs), subagent_label=f"sub[{label}]")

        collector = _TEAM_SUBAGENT_RECORDS.get()
        if collector is not None and recs:
            rec_list, rec_lock = collector
            with rec_lock:
                rec_list.extend(recs)

        summary = _extract_last_ai_text(
            msgs,
            start_idx=len(in_msgs),
            inline_recover_fn=self._mw["extract_inline"],
            valid_tool_names=set(self._tool_map.keys()),
        )
        if not summary and recs:
            last_rec = recs[-1]
            summary = f"{last_rec['tool']} [{last_rec['status']}]: {str(last_rec.get('result') or '')[:300]}"
        base_out = summary or "Specialist completed with no text output."
        if recs:
            trace_parts: List[str] = []
            for r in recs[-6:]:
                r_args = r.get("arguments") or {}
                act_s = r_args.get("action") or r_args.get("action_type") or ""
                arg_hint = f"({act_s})" if act_s else ""
                res_snip = re.sub(r"\s+", " ", str(r.get("result") or "")).strip()[:140]
                trace_parts.append(f"{r['tool']}{arg_hint} [{r['status']}]: {res_snip}")
            return f"{base_out}\n[Executed: {' | '.join(trace_parts)}]"
        return f"{base_out}\n[Executed: none]"

    def _run_specialist_subtask(self, domain: str, task: str) -> str:
        """Backwards-compatible domain wrapper delegating through `_run_scoped_subagent`."""
        wanted = tuple(n for n in SPECIALIST_TOOL_NAMES.get(domain, ()) if n != "tool_help")
        return self._run_scoped_subagent(task, wanted)

    def _build_parent_agent(self) -> Any:
        if self._parent_agent is not None:
            return self._parent_agent

        @tool("delegate_subagent")
        def delegate_subagent(task: str, tools: List[str]) -> str:
            """Delegate a concrete subtask to a focused Sub-Agent equipped ONLY with the requested `tools` (1-3 tool names from the catalog) + their full parameter docs."""
            return self._run_scoped_subagent(task, tools)

        delegation_tools = [delegate_subagent]
        delegation_names = {t.name for t in delegation_tools}

        retry_mw = (
            self._mw["tpm_retry"](max_retries=3, max_wait_s=28.0)
            if "tpm_retry" in self._mw
            else ModelRetryMiddleware(
                max_retries=2,
                initial_delay=1.5,
                backoff_factor=2.0,
                max_delay=8.0,
                jitter=True,
                on_failure="error",
            )
        )
        middleware: List[Any] = [
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
            retry_mw,
        ]
        if self.subagent_model is not self.parent_model:
            middleware.append(ModelFallbackMiddleware(self.subagent_model))
        middleware.append(self._mw["compact"]())
        middleware.append(self._mw["inline_recovery"](delegation_names))

        self._parent_agent = create_agent(
            model=self.parent_model,
            tools=delegation_tools,
            system_prompt=PARENT_SUPERVISOR_PROMPT,
            middleware=middleware,
        )
        return self._parent_agent

    @property
    def graph(self) -> Any:
        if self._graph is not None:
            return self._graph

        clean_fn = self._mw["clean_reply"]
        extract_inline_fn = self._mw["extract_inline"]
        all_tool_names = set(self._tool_map.keys())

        def auto_router_node(state: TeamGraphState) -> Dict[str, Any]:
            user_text = state.get("user_text", "")
            tid = state.get("thread_id", "")
            route = classify_route(user_text)
            prev_msgs = list(state.get("messages") or [])[-6:-1]

            with self._state_lock:
                snap = dict(self._session_state.get(tid) or {})
            has_recent_state = bool(snap) and (time.monotonic() - float(snap.get("updated_at") or 0.0)) <= 300.0

            # If user is correcting a previous tool turn (e.g. "أنا ذكرت أسامة الزيرو وليس أسامة البيرو"
            # or "أنت حاليا شغلت ... أنا أريد ..."), NEVER trap in `chat` or `info` — continue the last tool route!
            if has_recent_state and route in ("chat", "chat_120b", "info") and _CORRECTION_FOLLOWUP_PAT.search(user_text or ""):
                last_r = str(snap.get("last_route") or "")
                if snap.get("active_browser"):
                    route = "parent" if last_r == "parent" else "browser"
                elif last_r in ("browser", "desktop", "system", "parent"):
                    route = last_r
                else:
                    route = "parent"

            # If user is accepting or following up on an action GENO just offered/failed
            # (e.g. "استخدم التحكم البصري" / "آه جربها" / "yes do it"), never trap in `chat`!
            if route == "chat" and prev_msgs and _CHAT_FOLLOWUP_ACTION_PAT.search(user_text or ""):
                last_prev = _msg_to_text(getattr(prev_msgs[-1], "content", ""))
                if _PREV_OFFERED_TOOL_PAT.search(last_prev):
                    route = "parent"
            # If this looks like a retry/follow-up turn and recent context mentions another domain
            # (e.g. previous turn/memory asked for live news + files), escalate to Parent (120B)
            # so a single-domain specialist is never trapped without a needed tool like `web_search`.
            if route in ("desktop", "browser", "system", "info") and _FOLLOWUP_RETRY_PAT.search(user_text or ""):
                recent_blob = " ".join(
                    _msg_to_text(getattr(m, "content", ""))
                    for m in prev_msgs
                )
                if recent_blob:
                    ctx_domains = set()
                    if _SYSTEM_PAT.search(recent_blob):
                        ctx_domains.add("system")
                    if _BROWSER_PAT.search(recent_blob):
                        ctx_domains.add("browser")
                    if _DESKTOP_PAT.search(recent_blob):
                        ctx_domains.add("desktop")
                    if _INFO_PAT.search(recent_blob):
                        ctx_domains.add("info")
                    if ctx_domains - {route}:
                        route = "parent"
            log.info(
                "Agent Team auto_router -> %s (Parent=%s | Sub=%s)",
                route,
                self.parent_model_name,
                self.subagent_model_name,
            )
            return {"route": route, "executed_records": []}

        _CHAT_HALLUCINATED_TOOL_RE = re.compile(
            r"(?:\"action\"\s*:|\"steps\"\s*:|\"element_name\"\s*:|\"app_name\"\s*:|"
            r"\b(?:browser|browser_web_app|chrome_browser|firefox_browser|desktop_app|screen_gui|delegate_subagent|run_shell)\b|"
            r"(?:تَمَّ|تمّ|تم)\s+(?:النقر|النّقر|الضغط|فتح|تشغيل|حذف|إنشاء|انشاء|تغيير|إيقاف|ايقاف)|"
            r"(?:فُتِحَ|فتحت|شغلت|شغّلت|أوقفت|أُوقِفُ|اوقفت|نفذت|نفّذت|قمت\s+ب(?:فتح|النقر|الضغط|تشغيل|إيقاف))|"
            r"\b(?:successfully\s+(?:opened|clicked|launched|closed|played|stopped)|(?:opened|clicked|played)\s+.+\s+successfully)\b)",
            re.IGNORECASE,
        )

        def _make_direct_chat_node(use_parent_model: bool):
            def chat_node(state: TeamGraphState) -> Dict[str, Any]:
                mdl = self.parent_model if use_parent_model else self.subagent_model
                now_local = datetime.now().strftime("%A, %Y-%m-%d %H:%M (%I:%M %p)")
                chat_sys = f"{DIRECT_CHAT_PROMPT}\nCurrent local date & time: {now_local}."
                msgs = [SystemMessage(content=chat_sys), *list(state.get("messages") or [])]
                try:
                    resp = mdl.invoke(msgs)
                except Exception:
                    fb = self.parent_model if mdl is self.subagent_model else self.subagent_model
                    if fb is mdl:
                        raise
                    resp = fb.invoke(msgs)
                raw_txt = _msg_to_text(getattr(resp, "content", resp))
                if raw_txt and (
                    extract_inline_fn(raw_txt, all_tool_names)
                    or _CHAT_HALLUCINATED_TOOL_RE.search(raw_txt)
                ):
                    log.warning(
                        "Direct chat attempted a tool call in plain text; escalating turn to parent supervisor."
                    )
                    return parent_supervisor_node(state)
                txt = clean_fn(raw_txt)
                return {"messages": [AIMessage(content=txt)], "final_text": txt, "executed_records": []}
            return chat_node

        def _make_direct_specialist_node(domain: str):
            def specialist_node(state: TeamGraphState) -> Dict[str, Any]:
                spec = self._build_specialist(domain)
                in_msgs = list(state.get("messages") or [])
                res = spec.invoke({"messages": in_msgs})
                out_msgs = list((res or {}).get("messages") or [])
                recs = _extract_new_tool_records(
                    out_msgs,
                    start_idx=len(in_msgs),
                    subagent_label=f"{domain}_agent",
                )
                txt = _extract_last_ai_text(
                    out_msgs,
                    start_idx=len(in_msgs),
                    clean_fn=clean_fn,
                    inline_recover_fn=extract_inline_fn,
                    valid_tool_names=all_tool_names,
                )
                return {
                    "messages": out_msgs[len(in_msgs):] if len(in_msgs) <= len(out_msgs) else out_msgs,
                    "final_text": txt,
                    "executed_records": recs,
                }
            return specialist_node

        def parent_supervisor_node(state: TeamGraphState) -> Dict[str, Any]:
            parent = self._build_parent_agent()
            in_msgs = list(state.get("messages") or [])
            sub_records: List[Dict[str, Any]] = []
            sub_lock = threading.Lock()
            tok = _TEAM_SUBAGENT_RECORDS.set((sub_records, sub_lock))
            seen_tok = _TEAM_DELEGATION_SEEN.set(set())
            try:
                res = parent.invoke({"messages": in_msgs})
            finally:
                _TEAM_SUBAGENT_RECORDS.reset(tok)
                _TEAM_DELEGATION_SEEN.reset(seen_tok)

            out_msgs = list((res or {}).get("messages") or [])
            parent_recs = _extract_new_tool_records(
                out_msgs,
                start_idx=len(in_msgs),
                subagent_label="parent_120b",
            )
            # Prefer real executed sub-agent tool records; keep parent delegation records if no sub-tool ran
            combined_records = sub_records if sub_records else parent_recs
            txt = _extract_last_ai_text(
                out_msgs,
                start_idx=len(in_msgs),
                clean_fn=clean_fn,
                inline_recover_fn=extract_inline_fn,
                valid_tool_names=all_tool_names,
            )
            return {
                "messages": out_msgs[len(in_msgs):] if len(in_msgs) <= len(out_msgs) else out_msgs,
                "final_text": txt,
                "executed_records": combined_records,
            }

        builder = StateGraph(TeamGraphState)
        builder.add_node("auto_router", auto_router_node)
        # Pure chat binds 0 tool schemas (~200 tokens), so using Parent (120B) gives far cleaner Arabic/English replies
        builder.add_node("chat", _make_direct_chat_node(True))
        builder.add_node("chat_120b", _make_direct_chat_node(True))
        builder.add_node("system", _make_direct_specialist_node("system"))
        builder.add_node("browser", _make_direct_specialist_node("browser"))
        builder.add_node("desktop", _make_direct_specialist_node("desktop"))
        builder.add_node("info", _make_direct_specialist_node("info"))
        builder.add_node("parent", parent_supervisor_node)

        builder.add_edge(START, "auto_router")
        builder.add_conditional_edges(
            "auto_router",
            lambda s: s.get("route") or "parent",
            {
                "chat": "chat",
                "chat_120b": "chat_120b",
                "system": "system",
                "browser": "browser",
                "desktop": "desktop",
                "info": "info",
                "parent": "parent",
            },
        )
        for leaf in ("chat", "chat_120b", "system", "browser", "desktop", "info", "parent"):
            builder.add_edge(leaf, END)

        self._graph = builder.compile(checkpointer=self._checkpointer)
        return self._graph

    def _format_session_state_prompt(self, thread_id: str) -> str:
        with self._state_lock:
            snap = dict(self._session_state.get(thread_id) or {})
        if not snap:
            return ""
        if (time.monotonic() - float(snap.get("updated_at") or 0.0)) > 600.0:
            return ""
        parts: List[str] = []
        if snap.get("active_browser"):
            parts.append(f"active_browser={snap['active_browser']}")
        if snap.get("last_url"):
            parts.append(f"last_url={snap['last_url'][:160]}")
        if snap.get("last_app"):
            parts.append(f"last_app={snap['last_app']}")
        if snap.get("last_steps"):
            parts.append(f"last_steps={snap['last_steps']}")
        if not parts:
            return ""
        browser_rule = ""
        if snap.get("active_browser"):
            ab = snap["active_browser"]
            browser_rule = (
                f" STAY in `browser(browser='{ab}')` (do NOT switch to a different browser unless the user explicitly asks for it). "
                "When correcting a search or opening another video, continue directly from this open session."
            )
        return "[LIVE SESSION STATE — KNOW WHERE YOU ARE BEFORE ACTING]: " + " | ".join(parts) + "." + browser_rule

    def _update_session_state(self, thread_id: str, res: Dict[str, Any], user_text: str) -> None:
        recs = list((res or {}).get("executed_records") or [])
        if not recs:
            return
        with self._state_lock:
            snap = dict(self._session_state.get(thread_id) or {})
        step_tags: List[str] = []
        for rec in recs:
            tname = str(rec.get("tool") or "").strip()
            args = rec.get("args") if isinstance(rec.get("args"), dict) else {}
            out = str(rec.get("output") or "")
            ok = bool(rec.get("success", True))
            act = str(args.get("action") or "")
            step_tags.append(f"{tname}({act})" if act else tname)
            if ok and tname in ("browser", "firefox_browser", "chrome_browser"):
                if tname == "firefox_browser":
                    snap["active_browser"] = "firefox"
                elif tname == "chrome_browser":
                    snap["active_browser"] = "chrome"
                else:
                    snap["active_browser"] = str(args.get("browser") or "default").strip().lower() or "default"
            if ok and tname == "desktop_app" and args.get("app_name"):
                snap["last_app"] = str(args.get("app_name"))
            if ok:
                m_url = _URL_EXTRACT_RE.search(out) or _URL_EXTRACT_RE.search(str(args.get("url") or args.get("text_data") or ""))
                if m_url:
                    snap["last_url"] = m_url.group(0)
        snap["last_route"] = str((res or {}).get("route") or snap.get("last_route") or "parent")
        snap["last_steps"] = " -> ".join(step_tags[-3:])
        snap["last_user_text"] = (user_text or "")[:120]
        snap["updated_at"] = time.monotonic()
        with self._state_lock:
            self._session_state[thread_id] = snap

    def invoke_turn(
        self,
        messages: List[BaseMessage],
        *,
        user_text: str,
        thread_id: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        in_messages = list(messages)
        now_local = datetime.now().strftime("%A, %Y-%m-%d %H:%M (%I:%M %p)")
        state_hint = self._format_session_state_prompt(thread_id)
        ctx_line = f"[CURRENT LOCAL DATE & TIME]: {now_local}."
        if state_hint:
            ctx_line = f"{ctx_line}\n{state_hint}"
        # Insert right before the current user turn so Parent, Specialists & Chat all know the exact real clock & live state
        insert_at = max(0, len(in_messages) - 1)
        in_messages.insert(insert_at, SystemMessage(content=ctx_line))
        res = self.graph.invoke(
            {
                "messages": in_messages,
                "route": "",
                "user_text": user_text,
                "language": language or "",
                "thread_id": thread_id,
                "final_text": "",
                "executed_records": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        self._update_session_state(thread_id, res, user_text)
        return res

    def resume_turn(self, approved: bool, *, thread_id: str) -> Dict[str, Any]:
        return self.graph.invoke(
            Command(resume=bool(approved)),
            config={"configurable": {"thread_id": thread_id}},
        )
