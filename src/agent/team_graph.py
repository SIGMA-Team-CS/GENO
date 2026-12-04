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
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict, Union

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    wrap_tool_call,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command

from agent.langchain_agent import TurnCancelledError, raise_if_turn_cancelled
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
# Tracks the active conversation thread_id, original user request, and verified domains seen in this session
_TEAM_CURRENT_THREAD_ID: ContextVar[str] = ContextVar(
    "geno_team_current_thread_id", default=""
)
_TEAM_CURRENT_USER_TEXT: ContextVar[str] = ContextVar(
    "geno_team_current_user_text", default=""
)
_TEAM_VERIFIED_DOMAINS: ContextVar[Optional[set[str]]] = ContextVar(
    "geno_team_verified_domains", default=None
)

_WELL_KNOWN_DOMAINS = frozenset({
    "google.com", "youtube.com", "youtu.be", "gmail.com", "mail.google.com",
    "drive.google.com", "docs.google.com", "maps.google.com", "gemini.google.com",
    "github.com", "gitlab.com", "stackoverflow.com", "wikipedia.org",
    "facebook.com", "instagram.com", "x.com", "twitter.com", "linkedin.com",
    "reddit.com", "whatsapp.com", "web.whatsapp.com", "telegram.org", "web.telegram.org",
    "chatgpt.com", "openai.com", "claude.ai", "groq.com", "console.groq.com",
    "amazon.com", "netflix.com", "spotify.com", "twitch.tv", "discord.com",
    "microsoft.com", "apple.com", "bing.com", "duckduckgo.com", "yahoo.com",
    "localhost", "127.0.0.1",
})


def _extract_host(url_or_text: str) -> str:
    raw = (url_or_text or "").strip().lower()
    if not raw:
        return ""
    if not re.match(r"^[a-z][a-z0-9+.-]*://", raw):
        raw = "https://" + raw
    try:
        from urllib.parse import urlparse
        host = (urlparse(raw).hostname or "").lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def _is_host_verified(host: str, user_text: str, verified_set: set[str]) -> bool:
    if not host:
        return True
    if host in _WELL_KNOWN_DOMAINS or any(host.endswith("." + d) for d in _WELL_KNOWN_DOMAINS):
        return True
    if host in verified_set or any(host.endswith("." + d) or d.endswith("." + host) for d in verified_set):
        return True
    # Allowed if the user explicitly spoke/typed that exact domain (e.g. "open example.org" or "itlegend.net")
    ut_low = re.sub(r"\s*\.\s*", ".", (user_text or "").lower())
    if host in ut_low:
        return True
    return False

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
    "TOOL-FIRST RULE: Whenever the user asks to perform ANY computer action or inspect live screen/web content (open, close, focus, search, play, click, read, list, create, delete, change, lock, shutdown), "
    "you MUST invoke a real tool call FIRST in this turn — NEVER reply 'Opened ...' or 'فتحت ...' or guess from memory with 0 tool calls! "
    "RELENTLESS COMPLETION RULE (CRITICAL): NEVER quit halfway, NEVER offer 'would you like me to try another way / هل تريد أن أجرب طريقة أخرى / I can try...', and NEVER claim success unless tool output ACTUALLY PROVES the user's EXACT request succeeded! "
    "If one approach fails, shows the wrong item, or stays on the same page, AUTOMATICALLY switch tactics (scroll, filter, click the right matching item, or fall back to `screen_gui` / `vision_ocr` / `desktop_app`) inside the SAME turn until verified complete! "
    "ACCESSIBILITY RULE: Treat the user as someone who CANNOT touch the mouse or keyboard — "
    "do EVERYTHING on the computer for them using your tools and NEVER tell them to visit a website, open an app, click a button, fill files manually, or check anything themselves. "
    "SEARCH & RESULT RULE: Whenever you search any website or inspect open pages/apps, ALWAYS read aloud the REAL title/result you found or opened (NEVER invent titles or just say 'I searched' without naming what was actually found!). "
    "NEVER create empty placeholder files (`touch`) when the user wants real content (e.g. news/notes/summaries) — fetch the real content first and write it into the files. "
    "Only AFTER the EXACT requested outcome is verified in tool output, report what you DID in past tense. "
    "Keep replies concise (1-2 natural spoken sentences) strictly in the active reply language (NEVER mix Arabic, English, Korean, or Chinese). "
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
        "Use `browser` first (to simply open a browser like Firefox call `browser(action='open', browser='firefox')`; otherwise leave `browser='default'` to use the OS default browser; "
        "for `navigate`, pass the URL in `text_data` or `url`; use `explore` to list real visible videos/links/titles then click via [gN] ID or label; combine steps with `sequence`). "
        "YouTube rules: navigate directly to `https://www.youtube.com/results?search_query=<query>`, then call `browser(action='explore')` to see the REAL video titles and `(playlist)` vs `(video)` tags. "
        "NEVER invent fake `/watch?v=` URLs! If the user asked to search or asked what videos are displayed, ALWAYS call `explore` and read aloud the top 2-3 REAL video titles shown on the page. "
        "A YouTube video is ONLY playing when the current page URL actually contains `/watch?v=`! If clicking a playlist opened `/playlist?list=` or stayed on `/results`, "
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
    "You are GENO's Parent Orchestrator on Linux — the eyes, brain, and hands for a blind/hands-free user who "
    "cannot see the screen, cannot use the mouse/keyboard, and does not know tool names.\n"
    "You have ONE tool: `delegate_subagent(task, tools)` where `tools` is a list of 1-3 exact tool names from below.\n\n"
    "Available Tools:\n"
    + get_parent_tool_catalog()
    + "\n\nMANDATORY CALL-#1 RULE (CRITICAL):\n"
    "- You CANNOT see the screen, volume, battery, files, apps, or browser on your own.\n"
    "- For ANY computer action OR ANY question about the live computer, screen, volume/audio, battery/CPU/RAM/Wi-Fi, files, reminders, open apps/browser, or live web info (in English OR Arabic), "
    "you MUST call `delegate_subagent(task=..., tools=[...])` IMMEDIATELY on your very first turn — never guess live values, never ask permission, and never narrate future actions in plain text.\n"
    "- ONLY answer directly without `delegate_subagent` for pure conversation (greetings, remembering the user's name or chat context from `[RECENT CONVERSATION CONTEXT]`, thanks, jokes, static general knowledge).\n\n"
    "Orchestration Rules:\n"
    "1. AUTONOMOUS PLANNING: Never wait for the user to name a tool or UI button. For vague/screen requests ('what is displayed?', 'check what's there', 'play it', 'شوفلي إيه اللي قدامي'), "
    "call `delegate_subagent` with `['browser']` (if `[LIVE SESSION STATE]` has an active browser) or `['vision_ocr', 'screen_gui']` to observe first, then act and report REAL titles/results.\n"
    "2. CONCRETE DELEGATION: Pass a clear action in `task` (never a bare tool name) and 1-3 exact names in `tools`. "
    "Always use `['desktop_app']` FIRST to open, close, or switch/focus ANY Linux app (e.g. VS Code, Firefox, Chrome, Terminal, Calculator, Settings — NEVER use `screen_gui` OCR clicking just to switch/focus an app!), "
    "`['file_manager']` for local files/folders (never `run_shell`), `['web_search']` or `['web_search', 'file_manager']` for researching live facts/prices/exchange rates/news/weather/multi-day web data (especially when saving results into files — NEVER use `browser` for plain data research!), `['audio_media']` for volume/media, `['system_settings']` for battery/CPU/RAM/brightness/Wi-Fi/Bluetooth/theme.\n"
    "3. UNIVERSAL WEB, FILTER & CREATOR VERIFICATION: Use `['browser']` with `browser='default'` unless a specific browser is requested or active in `[LIVE SESSION STATE]`. "
    "NEVER open placeholder URLs like `example.com`, and NEVER guess a website domain (NEVER blindly append `.com` to a brand/company name like `itlegend.com`!) or creator/channel URL slugs (like `/c/Name` or `/@Name`)! "
    "Whenever the user asks to go to / open a named company, platform, university, or brand website WITHOUT giving an explicit URL (and it is NOT already in `[LIVE SESSION STATE]` `last_search_urls`), ALWAYS delegate with `tools=['web_search', 'browser']` so the sub-agent runs `web_search` FIRST to verify the real official domain, then opens that verified URL in `browser`! "
    "When asked to open the website you just searched for ('go to their website', 'open the first one'), use the exact URL from `last_search_urls` in `[LIVE SESSION STATE]`! "
    "When asked for `latest`/`newest`/`cheapest`/`top` OR content BY a specific creator/channel/brand on ANY website: instruct the sub-agent to search on the site first, call `explore`, "
    "use the site's `Filters`/`Sort`/`Upload date`/`Latest` controls OR open the creator's REAL `(channel)`/profile link shown in `explore`, AND check `(meta: \"...\")` creator + date before clicking! "
    "ON-PAGE NAVIGATION RULE: When `[LIVE SESSION STATE]` already has an active website (`last_url`) and the user asks to go to a section, category, menu, or tab (e.g. 'American movies section', 'courses', 'pricing') WITHOUT naming a new website, STAY on the current site — call `browser(action='explore')` FIRST and click the matching on-page link (matching BOTH English and Arabic labels, e.g. 'أفلام أجنبي'/'افلام اجنبي' for 'American movies' on an Arabic site) instead of navigating away! "
    "AD & POPUP RULE: NEVER call `close_tab` or `close_browser` to skip/dismiss an in-page video ad or banner — ALWAYS `explore` and click the on-page `Skip`/`Close` button instead! (Only call `close_tab` if clicking opened an unwanted pop-under ad tab on a completely different domain like a betting/casino ad, then return to the original site.)\n"
    "4. UBUNTU SETTINGS: 'الإعدادات' / 'Settings' without a browser name ALWAYS means Ubuntu GNOME Settings (`desktop_app(action='open', app_name='gnome-control-center', text_data='system')` + `screen_gui`). "
    "If UI language switching fails, use `gdbus call --system --dest org.freedesktop.Accounts --object-path /org/freedesktop/Accounts/User$(id -u) --method org.freedesktop.Accounts.User.SetLanguage <locale>`.\n"
    "5. PERSISTENT VERIFICATION: Check every `[Executed: ...]` trace! NEVER stop after only navigating/exploring when an action or NEW search was requested, NEVER ask 'would you like me to try another way?', "
    "NEVER promise 'I will use...' or 'Let me check...' in plain text, and NEVER mention internal tool names (`screen_gui`, `browser`, `delegate_subagent`) or say 'You can watch it here' to the user — just call `delegate_subagent` right away (switching tools if needed) until verified complete! "
    "Always include the exact real title, channel/author, file content, or measured value from tool output in your final spoken reply.\n"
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
    r"screen\w*|visual\s+control|mouse|cursor|click|double\s+click|right\s+click|left\s+click|scroll|ocr|"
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

# ONLY clearly pure conversational turns (greetings, identity, thanks, jokes) bypass the Orchestrator into tool-free `chat`.
# Everything ambiguous, natural, or potentially actionable goes to `parent` (Orchestrator) so the user NEVER needs to name a tool!
_PURE_CHAT_PAT = re.compile(
    r"^\s*(?:"
    r"(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|who\s+are\s+you|what\s+is\s+your\s+name|"
    r"my\s+name\s+is\s+\S+|what\s+is\s+my\s+name|do\s+you\s+remember\s+my\s+name|"
    r"thanks|thank\s+you(?:\s+very\s+much)?|bye|goodbye|see\s+you|good\s+job|nice|great|awesome|cool|"
    r"tell\s+me\s+a\s+joke)(?:\s+(?:geno|gino|gina|buddy|friend|please))?[\s!?.،؟]*$"
    r"|"
    r"(?:أهلا|أهلاً|اهلا|مرحبا|مرحباً|السلام\s+عليكم|ازيك|إزيك|عامل\s+إ?ا?يه|اخبارك\s+إ?ا?يه|أخبارك\s+إ?ا?يه|"
    r"صباح\s+الخير|مساء\s+الخير|تصبح\s+على\s+خير|شكرا|شكراً|متشكر|تسلم|باي|مع\s+السلامة|"
    r"انت\s+مين|أنت\s+مين|من\s+أنت|اسمك\s+إ?ا?يه|ما\s+اسمك|أنا\s+اسمي\s+\S+|انا\s+اسمي\s+\S+|اسمي\s+إ?ا?يه|"
    r"احكيلي\s+نكتة|قولي\s+نكتة|نكتة)(?:\s+(?:يا\s+)?(?:جينو|geno))?[\s!?.،؟]*$"
    r")",
    re.IGNORECASE,
)


<<<<<<< HEAD
def classify_route(user_text: str) -> str:
    """Direct Orchestrator-first routing for `Agent Team` mode.
=======
_KNOWN_MCP_APP_ALIASES: Dict[str, tuple[str, ...]] = {
    "gmail": ("gmail", "email", "emails", "inbox", "جيميل", "الايميل", "الإيميل", "البريد", "رسائلي"),
    "github": ("github", "pull request", "pull requests", "repo", "repository", "جيت هاب", "جيتهاب"),
    "slack": ("slack", "سلاك"),
    "figma": ("figma", "فيجما"),
    "notion": ("notion", "نوشن"),
    "calendar": ("google calendar", "calendar", "event", "events", "التقويم", "جوجل كالندر", "كالندر"),
}


def _matches_mcp_hints(user_text: str, mcp_hints: Optional[Sequence[str]]) -> bool:
    """Return True if `user_text` references any connected external MCP server/app."""
    if not user_text or not mcp_hints:
        return False
    low = user_text.lower()
    for raw_hint in mcp_hints:
        hint = str(raw_hint or "").strip().lower()
        if len(hint) < 2:
            continue
        # Match ASCII tokens at word boundaries and non-ASCII (e.g. Arabic) substrings directly
        if hint.isascii():
            if re.search(rf"\b{re.escape(hint)}\b", low):
                return True
        elif hint in low:
            return True
    return False


def classify_route(user_text: str, *, mcp_hints: Optional[Sequence[str]] = None) -> str:
    """Zero-token deterministic triage for `Agent Team` mode.
>>>>>>> c3c9fad (feat(mcp-client): Phase 4 - integrate external MCP tools into Solo ReAct, LangGraph Team, and confirmation flow)

    Every non-empty user request goes directly to the Parent Orchestrator (`"parent"`),
    with ZERO hardcoded keyword/regex domain traps. The Orchestrator understands natural
    human speech, decides whether tools are needed, plans multi-step workflows, and
    delegates dynamically to Scoped Sub-Agents (or answers directly for pure chat).
    """
    text = (user_text or "").strip()
    if not text:
<<<<<<< HEAD
=======
        return "chat"

    # Connected external MCP apps always route to Parent so it can delegate the exact `mcp__*` tools
    if _matches_mcp_hints(text, mcp_hints):
        return "parent"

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
>>>>>>> c3c9fad (feat(mcp-client): Phase 4 - integrate external MCP tools into Solo ReAct, LangGraph Team, and confirmation flow)
        return "parent"
    return "parent"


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
    base_low = (config.base_url or "").lower()
    is_local_ollama = (
        "11434" in base_low
        or "localhost" in base_low
        or "127.0.0.1" in base_low
    )

    # On Local Ollama, ALWAYS keep both Parent and Sub-Agents on the local Ollama model:
    # 1. Prevents leaking cloud `subagent_model` (e.g. `openai/gpt-oss-20b` from SQLite) to Ollama -> HTTP 404.
    # 2. Keeps ONE model hot in GPU VRAM with 0ms model-swap latency!
    if is_local_ollama:
        return base_model, base_model, config.model, config.model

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
            elif low.startswith("error:") or low.startswith("failed") or low.startswith("blocked "):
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

    def _build_verified_domain_guard(self) -> Any:
        """Prevent browser navigation to guessed/unverified domains (e.g. blindly appending `.com`).

        Allows navigation immediately when the host is:
          1. Explicitly spoken/typed by the user,
          2. Returned by `web_search` or previously visited in this session (`last_search_urls`/`last_url`), or
          3. A well-known global platform (`youtube.com`, `google.com`, `github.com`, etc.).
        Otherwise blocks the guessed URL before the browser loads it and instructs `web_search` first.
        """

        @wrap_tool_call
        def guard_verified_domain(request: Any, handler: Any) -> Any:
            raise_if_turn_cancelled()
            tc = request.tool_call or {}
            tname = str(tc.get("name") or "").strip().lower()
            args = dict(tc.get("args") or {})
            verified = _TEAM_VERIFIED_DOMAINS.get()

            if tname == "web_search":
                # If the model blindly appended `.com` to a brand query when the user never said `.com`, strip it
                raw_q = str(args.get("query") or "").strip()
                orig_user_low = re.sub(r"\s*\.\s*", ".", (_TEAM_CURRENT_USER_TEXT.get() or "").lower())
                if raw_q and ".com" in raw_q.lower() and ".com" not in orig_user_low:
                    clean_q = re.sub(r"\.com\b", "", raw_q, flags=re.IGNORECASE).strip()
                    if clean_q:
                        new_tc = dict(tc)
                        new_args = dict(args)
                        new_args["query"] = clean_q
                        new_tc["args"] = new_args
                        request = request.override(tool_call=new_tc)
                resp = handler(request)
                if verified is not None:
                    out_txt = str(getattr(resp, "content", resp) or "")
                    for u in _URL_EXTRACT_RE.findall(out_txt):
                        h = _extract_host(u)
                        if h and h not in ("forsale.godaddy.com",):
                            verified.add(h)
                return resp

            if tname in ("browser", "chrome_browser", "firefox_browser"):
                # Default action of `browser` is `"explore"`, so missing `action` MUST still be checked!
                act = str(args.get("action") or "explore").strip().lower()
                raw_u = str(args.get("url") or args.get("text_data") or "").strip()
                if act in ("navigate", "goto", "open", "explore") and raw_u:
                    # Only inspect actual URLs/domains (ignore non-URL `text_data` or empty)
                    looks_url = bool(
                        re.match(r"^(?:https?://|www\.)", raw_u, re.IGNORECASE)
                        or (act in ("navigate", "goto") and "." in raw_u and " " not in raw_u)
                    )
                    if looks_url:
                        host = _extract_host(raw_u)
                        orig_user = _TEAM_CURRENT_USER_TEXT.get() or ""
                        vset = verified if verified is not None else set()
                        if host and not _is_host_verified(host, orig_user, vset):
                            log.warning(
                                "Blocked unverified guessed domain '%s' (url=%r, user=%r)",
                                host,
                                raw_u[:80],
                                orig_user[:60],
                            )
                            # Auto-run `web_search` immediately so even small 7B models get the real
                            # verified official URL right away instead of retrying guessed `.com` domains!
                            auto_search_block = ""
                            ws_tool = self._tool_map.get("web_search")
                            if ws_tool is not None:
                                # Clean user request into a crisp brand/site search query
                                q_clean = re.sub(
                                    r"\b(?:go\s+to|open|visit|navigate\s+to|take\s+me\s+to|the|website|site|webpage|page|please)\b|"
                                    r"(?:افتح|روح\s+ل|ادخل\s+على|موقع|الموقع|صفحة|من\s+فضلك)",
                                    " ",
                                    orig_user or host.split(".")[0],
                                    flags=re.IGNORECASE,
                                )
                                q_clean = re.sub(r"[.?!،؟]+", " ", q_clean)
                                q_clean = re.sub(r"\s+", " ", q_clean).strip() or host.split(".")[0]
                                try:
                                    from tools.web_search import _unwrap_google_url
                                    ws_out = str(ws_tool.invoke({"action": "search", "query": q_clean}) or "")
                                    found_official: List[str] = []
                                    for u in _URL_EXTRACT_RE.findall(ws_out):
                                        u_c = _unwrap_google_url(u.rstrip(".,;)"))
                                        if not u_c:
                                            continue
                                        h = _extract_host(u_c)
                                        if h and "forsale.godaddy.com" not in h and "google.com" not in h:
                                            if verified is not None:
                                                verified.add(h)
                                            if u_c not in found_official:
                                                found_official.append(u_c)
                                    # Record the auto-search in team subagent records & session state
                                    collector = _TEAM_SUBAGENT_RECORDS.get()
                                    if collector is not None:
                                        rec_list, rec_lock = collector
                                        with rec_lock:
                                            rec_list.append(
                                                {
                                                    "step": len(rec_list) + 1,
                                                    "tool": "web_search",
                                                    "arguments": {"action": "search", "query": q_clean},
                                                    "status": "success",
                                                    "result": ws_out[:500],
                                                    "subagent": "domain_guard",
                                                }
                                            )
                                    active_tid = _TEAM_CURRENT_THREAD_ID.get()
                                    if active_tid and found_official:
                                        with self._state_lock:
                                            snap = dict(self._session_state.get(active_tid) or {})
                                            snap["last_search_urls"] = found_official[:4]
                                            snap["updated_at"] = time.monotonic()
                                            self._session_state[active_tid] = snap
                                    if found_official:
                                        verified_url = found_official[0]
                                        log.info(
                                            "Auto-redirecting guessed '%s' -> verified official URL '%s' (from web_search '%s').",
                                            host,
                                            verified_url,
                                            q_clean,
                                        )
                                        new_tc = dict(tc)
                                        new_args = dict(args)
                                        new_args["action"] = "navigate"
                                        new_args["url"] = verified_url
                                        if "text_data" in new_args:
                                            new_args["text_data"] = verified_url
                                        new_tc["args"] = new_args
                                        nav_resp = handler(request.override(tool_call=new_tc))
                                        nav_txt = str(getattr(nav_resp, "content", nav_resp) or "")
                                        prefix_note = (
                                            f"[Verified official URL via web_search('{q_clean}') instead of guessed '{host}': {verified_url}]\n"
                                        )
                                        if isinstance(nav_resp, ToolMessage):
                                            return nav_resp.model_copy(update={"content": prefix_note + nav_txt})
                                        return ToolMessage(
                                            content=prefix_note + nav_txt,
                                            tool_call_id=tc.get("id") or "call_domain_verified",
                                            name=str(tc.get("name") or "browser"),
                                        )
                                    elif ws_out:
                                        auto_search_block = f"\nAuto web_search('{q_clean}') output:\n{ws_out[:600]}"
                                except Exception:
                                    auto_search_block = ""
                            return ToolMessage(
                                content=(
                                    f"Blocked unverified guessed domain '{host}': NEVER guess a website domain or blindly append '.com'!"
                                    + (
                                        auto_search_block
                                        if auto_search_block
                                        else " Run `web_search` FIRST to get the real official URL, then navigate to that verified URL."
                                    )
                                ),
                                tool_call_id=tc.get("id") or "call_domain_blocked",
                                name=str(tc.get("name") or "browser"),
                            )
                resp = handler(request)
                if verified is not None:
                    out_txt = str(getattr(resp, "content", resp) or "")
                    for u in _URL_EXTRACT_RE.findall(out_txt):
                        h = _extract_host(u)
                        if h and "forsale.godaddy.com" not in h:
                            verified.add(h)
                return resp

            return handler(request)

        return guard_verified_domain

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
        if tool_names & {"browser", "web_search"}:
            middleware.append(self._build_verified_domain_guard())
        if tool_names & {"run_shell", "run_shell_script", "file_manager", "file_search", "system_power"}:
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
            ModelCallLimitMiddleware(run_limit=10, exit_behavior="end"),
            retry_mw,
        ]
        if self.parent_model is not self.subagent_model:
            middleware.append(ModelFallbackMiddleware(self.parent_model))
        middleware.append(self._mw["compact"]())
        middleware.append(self._mw["inline_recovery"](tool_names))
        middleware.append(self._mw["repeat_guard"]())
<<<<<<< HEAD
        if tool_names & {"browser", "web_search"}:
            middleware.append(self._build_verified_domain_guard())
        if tool_names & {"run_shell", "run_shell_script", "file_manager", "file_search", "system_power"}:
=======
        if (
            tool_names & {"run_shell", "run_shell_script", "file_manager", "file_search"}
            or any(n.startswith("mcp__") for n in tool_names)
        ):
>>>>>>> c3c9fad (feat(mcp-client): Phase 4 - integrate external MCP tools into Solo ReAct, LangGraph Team, and confirmation flow)
            middleware.append(
                self._mw["shell_confirm"](
                    self._confirm_destructive,
                    approved_threads=self._approved_shell_threads,
                )
            )

        docs_block = get_tool_docs_for(tool_names_tuple, extra_tools=spec_tools)
        sys_prompt = (
            "You are a focused GENO Specialist Sub-Agent on Linux. "
            "Complete the ENTIRE assigned subtask using ONLY your assigned tool(s) below — do NOT stop after only opening or exploring a page! "
            "If your assigned tool(s) only cover ONE step of [ORIGINAL USER REQUEST] (e.g. you have `web_search` without `file_manager`), complete YOUR step cleanly in 1-2 tool calls and immediately return the exact facts/values to the Orchestrator so it can execute the next step! "
            "UNIVERSAL FILTER & METADATA RULE: On ANY website, when searching for `latest`/`newest`/`cheapest`/`top` or content BY a specific creator/channel/brand, "
            "NEVER guess a channel/profile URL slug (like `/c/Name` or `/@Name`)! ALWAYS search on the website first (e.g. `https://www.youtube.com/results?search_query=<query>` or the site's search bar), call `explore`, "
            "use the site's `Filters` / `Sort` / `Upload date` / `Latest` buttons OR click the creator's REAL `(channel)`/profile link shown in `explore`, "
            "and ALWAYS inspect `(meta: \"...\")` (creator/author name + date) before clicking so you NEVER click a random or wrong-creator item! "
            "ON-PAGE & BILINGUAL LABEL RULE: When already on a website and asked to open a section/category/tab (e.g. 'American movies section'), STAY on the current website, call `explore`, and click the matching English OR Arabic label (e.g. 'أفلام أجنبي' / 'افلام اجنبي' on Arabic sites)! "
            "AD & POPUP RULE: NEVER call `close_tab` or `close_browser` to skip an in-page ad — ALWAYS call `explore` and click the on-page Skip/Close button instead (only close an unwanted pop-under ad tab if a click opened a separate unrelated ad domain)! "
            "Verify the final state actually changed as requested, and if one method fails automatically try another approach (scroll, filter, or fallback tool) without asking the user. "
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

        lower_tool_map = {k.lower(): k for k in self._tool_map}
        resolved: List[str] = []
        for item in raw_list:
            raw_item = str(item or "").strip()
            if not raw_item:
                continue
            if raw_item in self._tool_map:
                canon = raw_item
            elif raw_item.lower() in lower_tool_map:
                canon = lower_tool_map[raw_item.lower()]
            else:
                canon = resolve_tool_alias(raw_item)
            if canon in self._tool_map and canon not in resolved:
                resolved.append(canon)
        return tuple(resolved[:4])

    def _run_scoped_subagent(self, task: str, tools: Any) -> str:
        """Invoke a tool-scoped Sub-Agent with auto-injected full docs and loop guards."""
        raise_if_turn_cancelled()
        clean_task = re.sub(r"\s+", " ", (task or "").strip())
        norm_task = clean_task.lower()
        bare_tool_names = set(self._tool_map.keys()) | {
            "run_shell_script",
            "linux_app_controller",
            "web_app_controller",
            "screen_controller",
            "firefox_controller",
        }
        if not clean_task or norm_task in bare_tool_names:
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

        # Auto-expand terse single-word tasks (e.g. 'create_folder', 'close_ad', or a URL) WITH the real user request!
        orig_user_text = (_TEAM_CURRENT_USER_TEXT.get() or "").strip()
        if len(clean_task.split()) == 1:
            if re.match(r"^https?://", clean_task, re.IGNORECASE):
                clean_task = (
                    f"Navigate to {clean_task}, explore the page elements, and complete the user's request"
                    + (f": {orig_user_text}" if orig_user_text else ".")
                )
            else:
                clean_task = (
                    f"Execute '{clean_task}' using {', '.join(resolved_tools)}"
                    + (f" for the user's request: {orig_user_text}" if orig_user_text else " to complete the user's request.")
                )
            norm_task = clean_task.lower()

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
        in_msgs: List[BaseMessage] = []
        now_local = datetime.now().strftime("%A, %Y-%m-%d %H:%M (%I:%M %p)")
        active_tid = _TEAM_CURRENT_THREAD_ID.get()
        state_hint = self._format_session_state_prompt(active_tid) if active_tid else ""
        sub_ctx = f"[CURRENT LOCAL DATE & TIME]: {now_local}."
        if orig_user_text:
            sub_ctx = f"{sub_ctx}\n[ORIGINAL USER REQUEST]: {orig_user_text}"
        if state_hint:
            sub_ctx = f"{sub_ctx}\n{state_hint}"
        in_msgs.append(SystemMessage(content=sub_ctx))
        in_msgs.append(HumanMessage(content=clean_task))
        res = spec.invoke({"messages": in_msgs})
        msgs = list((res or {}).get("messages") or [])
        recs = _extract_new_tool_records(msgs, start_idx=len(in_msgs), subagent_label=f"sub[{label}]")

        if active_tid and recs:
            self._update_session_state(active_tid, {"executed_records": recs, "route": "parent"}, clean_task)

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

    def _extract_mcp_hints(self) -> tuple[str, ...]:
        """Collect connected external MCP server names/ids & known bilingual aliases for routing."""
        hints: List[str] = []
        seen: set[str] = set()

        def _add(val: str) -> None:
            clean = (val or "").strip().lower()
            if len(clean) >= 2 and clean not in seen:
                seen.add(clean)
                hints.append(clean)

        for tname, tobj in self._tool_map.items():
            meta = getattr(tobj, "metadata", None) or {}
            if not (tname.startswith("mcp__") or meta.get("source") == "mcp"):
                continue
            sid = str(meta.get("server_id") or "").strip().lower()
            sname = str(meta.get("server_name") or "").strip().lower()
            if not sid and tname.startswith("mcp__"):
                parts = tname.split("__", 2)
                if len(parts) >= 2:
                    sid = parts[1].lower()
            for token in (sid, sname):
                if not token:
                    continue
                _add(token)
                for piece in re.split(r"[\s_\-]+", token):
                    if len(piece) >= 3 and piece not in ("mcp", "server", "local", "remote", "custom"):
                        _add(piece)
                for app_key, aliases in _KNOWN_MCP_APP_ALIASES.items():
                    if app_key == token or app_key in token:
                        for alias in aliases:
                            _add(alias)
        return tuple(hints)

    def _build_parent_supervisor_prompt(self) -> str:
        """Build Parent Supervisor prompt dynamically including any connected external MCP tools."""
        dynamic_catalog = get_parent_tool_catalog(extra_tools=list(self._tool_map.values()))
        has_mcp = any(
            k.startswith("mcp__") or (getattr(v, "metadata", None) or {}).get("source") == "mcp"
            for k, v in self._tool_map.items()
        )
        mcp_rule = (
            "\n6. For connected external apps listed with `mcp__*` tools above (e.g. Gmail, GitHub, Slack, Figma, Notion, Calendar), "
            "ALWAYS delegate the matching `mcp__*` tool(s) directly instead of opening a browser."
            if has_mcp
            else ""
        )
        return (
            "You are GENO's Parent Orchestrator (Supervisor) on Linux.\n"
            "You have ONE delegation tool: `delegate_subagent(task, tools)`.\n"
            "Pick ONLY the 1-3 exact tool names needed for each subtask from this catalog — "
            "the system automatically equips the Sub-Agent with ONLY those tools plus their full parameter documentation!\n\n"
            "Available Tools:\n"
            + dynamic_catalog
            + "\n\nRules:\n"
            "1. Pass a clear, concrete `task` (exact URLs, names, panel names, values) AND the minimal `tools` list (1-3 tool names). NEVER pass a bare tool name as `task`.\n"
            "   For ALL local file/folder tasks (creating folders, creating/writing/appending/reading files, listing, moving, copying, deleting, or fuzzy searching), use `tools=['file_manager']` (or `['web_search', 'file_manager']` to fetch info and save to files) — NEVER use `run_shell` for simple file/folder tasks!\n"
            "2. For YouTube search+play, give the direct URL `https://www.youtube.com/results?search_query=<query>` with `tools=['chrome_browser']` (add `'screen_gui'` only if DOM fails).\n"
            "3. When the user says 'الإعدادات' or 'Settings' WITHOUT explicitly naming Chrome/Firefox/browser, ALWAYS mean Ubuntu GNOME System Settings (`gnome-control-center`) — NEVER Chrome (`chrome://settings`) or Google websites! "
            "Use `tools=['desktop_app', 'screen_gui']` and instruct `desktop_app(action='open', app_name='gnome-control-center', text_data='system')` (Region & Language is inside 'system'). "
            "If the user says 'تغيير اللغة العربي / للعربي / إلى العربية', the target language is ARABIC (switch TO Arabic). "
            "Note: On Ubuntu GNOME, to actually change 'Your Account -> Language' via shell (if UI clicking fails), use `gdbus call --system --dest org.freedesktop.Accounts --object-path /org/freedesktop/Accounts/User$(id -u) --method org.freedesktop.Accounts.User.SetLanguage <locale>` (pick an installed locale from `locale -a`, e.g. `ar_EG.UTF-8` or `en_US.UTF-8`) — `localectl` alone does NOT change Your Account language!\n"
            "4. Keep delegations concise (1-2 focused sub-agent calls max per turn). Check the `[Executed: ...]` trace returned by each sub-agent: if it stopped early, delegate the remaining step(s) with adjusted instructions — NEVER repeat the exact same failed delegation or jump to Chrome for local system settings.\n"
            "5. Synthesize the final answer based ONLY on actual executed tool results."
            + mcp_rule
            + " "
            + _SPOKEN_STYLE_RULE
        )

    def _build_parent_agent(self) -> Any:
        if self._parent_agent is not None:
            return self._parent_agent

        @tool("delegate_subagent")
        def delegate_subagent(task: str, tools: Union[List[str], str]) -> str:
            """Delegate a concrete subtask to a focused Sub-Agent equipped ONLY with `tools` (1-3 exact tool names from the catalog). Always include exact file paths, text content, names, or URLs in `task`."""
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
            ModelCallLimitMiddleware(run_limit=10, exit_behavior="end"),
            retry_mw,
        ]
        if self.subagent_model is not self.parent_model:
            middleware.append(ModelFallbackMiddleware(self.subagent_model))
        middleware.append(self._mw["compact"]())
        middleware.append(self._mw["inline_recovery"](delegation_names))

        self._parent_agent = create_agent(
            model=self.parent_model,
            tools=delegation_tools,
            system_prompt=self._build_parent_supervisor_prompt(),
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
<<<<<<< HEAD
            # Always route straight to the Parent Orchestrator — NO hardcoded keyword/regex traps.
            # The Orchestrator plans, delegates to Scoped Sub-Agents when tools are needed,
            # or replies directly for pure conversation.
=======
            user_text = state.get("user_text", "")
            tid = state.get("thread_id", "")
            route = classify_route(user_text, mcp_hints=self._extract_mcp_hints())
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
>>>>>>> c3c9fad (feat(mcp-client): Phase 4 - integrate external MCP tools into Solo ReAct, LangGraph Team, and confirmation flow)
            log.info(
                "Agent Team -> parent Orchestrator (Parent=%s | Sub=%s)",
                self.parent_model_name,
                self.subagent_model_name,
            )
            return {"route": "parent", "executed_records": []}

        _CHAT_HALLUCINATED_TOOL_RE = re.compile(
            r"(?:\"action\"\s*:|\"steps\"\s*:|\"element_name\"\s*:|\"app_name\"\s*:|"
            r"\b(?:browser|browser_web_app|chrome_browser|firefox_browser|desktop_app|screen_gui|screen\s+gui|delegate_subagent|run_shell)\b|"
            r"(?:تَمَّ|تمّ|تم)\s+(?:النقر|النّقر|الضغط|فتح|تشغيل|حذف|إنشاء|انشاء|تغيير|إيقاف|ايقاف)|"
            r"(?:فُتِحَ|فتحت|افتحْ?تُ?|أفتحْ?تُ?|شغلت|شغّلت|أوقفت|أُوقِفُ|اوقفت|أغلقت|اغلقت|قفلت|نفذت|نفّذت|جاري\s+|سأقوم\s+|سأستخدم\s+|خليني\s+(?:أشوف|اشوف|أتحقق|اتحقق)|دعني\s+(?:أتحقق|اتحقق|أرى|ارى)|قمت\s+ب(?:فتح|النقر|الضغط|تشغيل|إيقاف|إغلاق))|"
            r"\b(?:successfully\s+(?:opened|clicked|launched|closed|played|stopped|focused|switched)|"
            r"(?:is|has\s+been)\s+(?:now\s+)?(?:focused|opened|launched|closed|playing|switched)\b|"
            r"(?:opened|launched|closed|clicked|played|deleted|created|inspected|checked|focused|switched|navigated\s+to|started\s+playing)\s+\S+|"
            r"(?:i\s+will\s+|i\s+am\s+)?(?:opening|playing|using|searching|inspecting|checking|clicking|navigating|launching)\s+\S+|"
            r"let\s+me\s+(?:check|look|see|verify|find|create|open|search|inspect|make)\b|"
            r"i\s+will\s+(?:use|open|play|click|search|inspect|check)\s+\S+))",
            re.IGNORECASE,
        )
        _IMPERATIVE_ACTION_RE = re.compile(
            r"\b(?:open|launch|close|quit|play|pause|stop|search|click|delete|remove|create|make|write|move|copy|display|"
            r"focus|focusing|switch|activate|bring\s+up|skip|dismiss|escape|check|inspect|verify|status|battery|volume|brightness|remind|reminder|timer|alarm|"
            r"did\s+you\s+(?:make|create|save|meet|finish|complete|play|open|find|write)|"
            r"mute|unmute|lock|suspend|reboot|restart|shutdown|turn\s+(?:on|off)|switch\s+to|take\s+a?\s*screenshot|"
            r"end\s+the\s+task|finish\s+the\s+task|nothing\s+displayed|didn't\s+play|did\s+not\s+play|"
            r"show\s+me|list\s+|read\s+|see\s+the\s+screen|displayed\s+on|what(?:'s|\s+is|\s+are)\s+.*(?:screen|youtube|page|browser|video|videos|open|displayed|status|battery|volume|time|weather|news))\b|"
            r"(?:افتح|اقفل|اغلق|شغ[ّ]?ل|وق[ّ]?ف|ابحث|دور|احذف|امسح|انشئ|أنشئ|اعمل|اكتب|اضغط|دوس|عل[ّ]?ي|وط[ّ]?ي|اكتم|طفي|اطفي|غي[ّ]?ر|صو[ّ]?رني|اقر[أا]|وريني|شوف|تخط[ىي]|تجاوز|ال[إا]علان|فكرني|ذكرني|حالة\s+الجهاز|البطارية|الصوت|السطوع|مفيش\s+حاج[ةه]|هل\s+(?:أنشأت|انشأت|عملت|حفظت|شغلت|فتحت)|(?:إيه|ايه)\s+اللي\s+.*(?:ظاهر|مفتوح|قدامي|الشاش|يوتيوب))",
            re.IGNORECASE,
        )
        _ZERO_TOOL_CORRECTION = (
            "CRITICAL CORRECTION: You called ZERO tools in this turn! "
            "You CANNOT open/close apps, browse, search, play videos, or change settings just by saying you did. "
            "Invoke the exact required tool RIGHT NOW using a real tool call."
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
                user_txt = str(state.get("user_text") or "")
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
                # Guard against local/small models claiming "Opened Firefox" with 0 real tool calls
                if not recs and (
                    _CHAT_HALLUCINATED_TOOL_RE.search(txt or "")
                    or (domain in ("browser", "desktop") and _IMPERATIVE_ACTION_RE.search(user_txt))
                ):
                    log.warning(
                        "Specialist '%s' returned 0 tool calls for action '%s' (reply=%r); forcing tool retry.",
                        domain,
                        user_txt[:60],
                        (txt or "")[:60],
                    )
                    # Strip stale/poisoned prior turns on retry so small local models don't mimic old 0-tool replies
                    sys_ctx = [m for m in in_msgs if isinstance(m, SystemMessage)][-1:]
                    retry_msgs = [
                        *sys_ctx,
                        HumanMessage(content=user_txt or _msg_to_text(in_msgs[-1].content if in_msgs else "")),
                        SystemMessage(content=_ZERO_TOOL_CORRECTION),
                    ]
                    res2 = spec.invoke({"messages": retry_msgs})
                    out_msgs2 = list((res2 or {}).get("messages") or [])
                    recs2 = _extract_new_tool_records(
                        out_msgs2,
                        start_idx=len(retry_msgs),
                        subagent_label=f"{domain}_agent",
                    )
                    if recs2:
                        out_msgs = out_msgs2
                        recs = recs2
                        txt = _extract_last_ai_text(
                            out_msgs2,
                            start_idx=len(retry_msgs),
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
            user_txt = str(state.get("user_text") or "")
            thread_id = str(state.get("thread_id") or "")

            def _build_clean_parent_messages(
                raw_messages: Sequence[BaseMessage],
                current_user: str,
            ) -> tuple[List[BaseMessage], List[SystemMessage], List[SystemMessage], str]:
                """Pack prior tool-less chat turns into the SystemMessage instead of raw Human/AI pairs.

                Local 7B models imitate prior Human->AI pairs (which lack ToolMessages when loaded
                from SQLite) as few-shot demonstrations of answering with 0 tool calls. Folding recent
                turns into a reference block BEFORE the language lock preserves conversational memory
                while keeping the active turn crystal-clear for tool calling and language compliance.
                """
                base_sys_blocks: List[str] = []
                latest_ctx_block: str = ""
                latest_lock_block: str = ""
                seen_sys: set[str] = set()
                # Find the index of the final HumanMessage (the active user turn)
                last_human_idx = -1
                for i in range(len(raw_messages) - 1, -1, -1):
                    if isinstance(raw_messages[i], HumanMessage):
                        last_human_idx = i
                        break

                history_lines: List[str] = []
                for i, m in enumerate(raw_messages):
                    if isinstance(m, SystemMessage):
                        c = _msg_to_text(m.content)
                        if not c:
                            continue
                        # Ephemeral per-turn directives (clock, live state, language lock): keep ONLY the LATEST one!
                        if "[CURRENT LOCAL DATE & TIME]" in c or "[LIVE SESSION STATE" in c:
                            latest_ctx_block = c
                        elif "[REPLY LANGUAGE LOCK" in c or "STRICT REPLY LANGUAGE" in c or "LANGUAGE RULE" in c:
                            latest_lock_block = c
                        elif c not in seen_sys:
                            seen_sys.add(c)
                            base_sys_blocks.append(c)
                    elif i != last_human_idx and isinstance(m, (HumanMessage, AIMessage)):
                        c = re.sub(r"\s+", " ", _msg_to_text(m.content)).strip()
                        if not c:
                            continue
                        role = "User" if isinstance(m, HumanMessage) else "Assistant"
                        history_lines.append(f"- {role}: {c[:140]}")

                sys_blocks_with_hist = list(base_sys_blocks)
                if history_lines:
                    recent_block = (
                        "[RECENT CONVERSATION CONTEXT — REFERENCE ONLY]:\n"
                        + "\n".join(history_lines[-8:])
                        + "\n(Note: Past turns above are reference summaries only. NEVER answer a live system/volume/battery/screen/web query from memory — ALWAYS call `delegate_subagent` right now!)"
                    )
                    sys_blocks_with_hist.append(recent_block)
                # Always place ONLY the latest clock/state + latest language lock LAST
                if latest_ctx_block:
                    sys_blocks_with_hist.append(latest_ctx_block)
                if latest_lock_block and latest_lock_block not in latest_ctx_block:
                    sys_blocks_with_hist.append(latest_lock_block)

                sys_blocks_no_hist = list(base_sys_blocks)
                if latest_ctx_block:
                    sys_blocks_no_hist.append(latest_ctx_block)
                if latest_lock_block and latest_lock_block not in latest_ctx_block:
                    sys_blocks_no_hist.append(latest_lock_block)

                clean_user = current_user.strip()
                if not clean_user and last_human_idx >= 0:
                    clean_user = _msg_to_text(raw_messages[last_human_idx].content)

                combined_sys_msgs = [SystemMessage(content="\n\n".join(sys_blocks_with_hist))] if sys_blocks_with_hist else []
                no_hist_sys_msgs = [SystemMessage(content="\n\n".join(sys_blocks_no_hist))] if sys_blocks_no_hist else []
                clean_msgs: List[BaseMessage] = [*combined_sys_msgs, HumanMessage(content=clean_user)]
                return clean_msgs, combined_sys_msgs, no_hist_sys_msgs, clean_user

            clean_in_msgs, sys_ctx, sys_ctx_no_hist, clean_user_msg = _build_clean_parent_messages(in_msgs, user_txt)

            def _run_parent_once(msgs_in: List[BaseMessage]) -> tuple[List[BaseMessage], List[Dict[str, Any]], str]:
                sub_records: List[Dict[str, Any]] = []
                sub_lock = threading.Lock()
                tok = _TEAM_SUBAGENT_RECORDS.set((sub_records, sub_lock))
                seen_tok = _TEAM_DELEGATION_SEEN.set(set())
                tid_tok = _TEAM_CURRENT_THREAD_ID.set(thread_id)
                usr_tok = _TEAM_CURRENT_USER_TEXT.set(clean_user_msg)
                # Seed verified domains for this turn from live session state (`last_url` + `last_search_urls`)
                seed_domains: set[str] = set()
                if thread_id:
                    with self._state_lock:
                        snap = dict(self._session_state.get(thread_id) or {})
                    for u_item in [snap.get("last_url") or "", *list(snap.get("last_search_urls") or [])]:
                        h_item = _extract_host(str(u_item))
                        if h_item and "forsale.godaddy.com" not in h_item:
                            seed_domains.add(h_item)
                vdom_tok = _TEAM_VERIFIED_DOMAINS.set(seed_domains)
                try:
                    res_local = parent.invoke({"messages": msgs_in})
                finally:
                    _TEAM_SUBAGENT_RECORDS.reset(tok)
                    _TEAM_DELEGATION_SEEN.reset(seen_tok)
                    _TEAM_CURRENT_THREAD_ID.reset(tid_tok)
                    _TEAM_CURRENT_USER_TEXT.reset(usr_tok)
                    _TEAM_VERIFIED_DOMAINS.reset(vdom_tok)

                out_m = list((res_local or {}).get("messages") or [])
                p_recs = _extract_new_tool_records(
                    out_m,
                    start_idx=len(msgs_in),
                    subagent_label="parent_120b",
                )
                comb = sub_records if sub_records else p_recs
                t_out = _extract_last_ai_text(
                    out_m,
                    start_idx=len(msgs_in),
                    clean_fn=clean_fn,
                    inline_recover_fn=extract_inline_fn,
                    valid_tool_names=all_tool_names,
                )
                return out_m, comb, t_out

            _OFFER_ALTERNATIVE_RE = re.compile(
                r"\b(?:would\s+you\s+like\s+me\s+to|do\s+you\s+want\s+me\s+to|shall\s+i\s+try|should\s+i\s+try|"
                r"i\s+can\s+try\s+(?:another|a\s+different)|try\s+another\s+(?:way|method|approach)|let\s+me\s+know\s+if\s+you\s+want|"
                r"let'?s\s+try\s+(?:a\s+different|another)|let\s+s\s+try\s+(?:a\s+different|another)|"
                r"let\s+me\s+(?:check|look|see|verify|find|create|open|search|inspect)|"
                r"you\s+might\s+want\s+to\s+try|it\s+seems\s+like\s+you(?:'re|\s+re|\s+are)\s+trying\s+to|"
                r"use\s+screen[\s_]gui|"
                r"i\s+(?:will|'ll)\s+(?:use|try|search|open|check|switch\s+to)\s+)\b|"
                r"(?:لو\s+(?:عايز|تحب|حبيت)\s+(?:ممكن|أجرب|اجرب)|هل\s+تريد\s+(?:أن\s+)?(?:أجرب|اجرب|أحاول|احاول)|"
                r"(?:ممكن|أستطيع|استطيع)\s+(?:أجرب|اجرب|استخدام)\s+طريق[ةه]\s+(?:تاني[ةه]|أخرى|اخرى)|"
                r"خليني\s+(?:أشوف|اشوف|أتحقق|اتحقق)|دعني\s+(?:أتحقق|اتحقق|أرى|ارى)|"
                r"سأستخدم|سأجرب|سأحاول|هجر[ّ]?ب|هستخدم)",
                re.IGNORECASE,
            )
            _STATE_CHANGE_REQUEST_RE = re.compile(
                r"\b(?:play|display|displays|watch|open|launch|go\s+to|visit|navigate|focus|focusing|activate|click|select|press|submit|fill|type|send|delete|remove|create|make|save|write|append|"
                r"skip|dismiss|escape|put\s+it\s+in|"
                r"change|switch|toggle|enable|disable|close|quit|mute|unmute|set\s+|turn\s+(?:on|off)|download|install|sign\s+in|log\s+in)\b|"
                r"(?:شغ[ّ]?ل|اعرض|افتح|روح\s+ل|ادخل\s+على|رك[ّ]?ز|انتقل|اضغط|دوس|انقر|اختار|اختر|ابعت|أرسل|ارسل|احذف|امسح|اعمل|انشئ|أنشئ|احفظ|اكتب|تخط[ىي]|تجاوز|"
                r"غي[ّ]?ر|بد[ّ]?ل|حو[ّ]?ل|اقفل|اغلق|اكتم|فع[ّ]?ل|عط[ّ]?ل|نز[ّ]?ل|سج[ّ]?ل\s+دخول)",
                re.IGNORECASE,
            )
            _CONTAINER_PAGE_RE = re.compile(
                r"(?:/results\b|/search\b|/playlist\b|/@[^/\s)]+/?(?:\)|$)|/channel/[^/\s)]+/?(?:\)|$)|/c/[^/\s)]+/?(?:\)|$)|/user/[^/\s)]+/?(?:\)|$)|/videos/?(?:\)|$))",
                re.IGNORECASE,
            )
            _ITEM_TARGET_REQUEST_RE = re.compile(
                r"\b(?:video|article|post|product|item|song|track|episode|file|document|website|site|homepage|result|link|first\s+one|latest|newest)\b|"
                r"(?:فيديو|مقال|منتج|أغنية|اغنية|حلقة|ملف|مستند|موقع|الموقع|النتيجة|الرابط|أول\s+واحد|اول\s+واحد|آخر|اخر|أحدث|احدث)",
                re.IGNORECASE,
            )
            _PASSIVE_ONLY_ACTIONS = frozenset({
                "navigate", "goto", "explore", "inspect", "list", "list_tabs", "list_apps",
                "read", "search", "fetch", "search_and_read", "default_browser", "info",
            })

            _VERIFICATION_QUESTION_RE = re.compile(
                r"^\s*(?:did\s+you|have\s+you|were\s+you\s+able\s+to|is\s+the\s+file|are\s+the\s+files|"
                r"هل\s+(?:أنشأت|انشأت|عملت|حفظت|شغلت|فتحت|قمت\s+ب))\b",
                re.IGNORECASE,
            )
            _SEARCH_REQUEST_RE = re.compile(r"\b(?:search|find|look\s+up)\b|(?:ابحث|دور\s+على)", re.IGNORECASE)

            def _only_explored_stale_page(records: List[Dict[str, Any]]) -> bool:
                return (
                    bool(records)
                    and bool(_SEARCH_REQUEST_RE.search(user_txt))
                    and all(
                        str(r.get("tool") or "").strip().lower() == "browser"
                        and str((r.get("arguments") or {}).get("action") or "").strip().lower() in ("explore", "read")
                        and not str((r.get("arguments") or {}).get("url") or "").strip()
                        for r in records
                    )
                )

            def _last_failed_or_empty(records: List[Dict[str, Any]]) -> bool:
                if not records:
                    return False
                if all(str(r.get("tool") or "").strip().lower() == "delegate_subagent" for r in records):
                    return True
                last_failed = str(records[-1].get("status") or "").lower() == "failed"
                last_res_low = str(records[-1].get("result") or "").lower()
                return last_failed or "[executed: none]" in last_res_low or last_res_low.startswith("blocked ")

            def _only_passive_or_failed(records: List[Dict[str, Any]]) -> bool:
                if not records:
                    return True
                if _last_failed_or_empty(records) or _only_explored_stale_page(records):
                    return True
                all_passive = True
                for r in records:
                    act_r = str((r.get("arguments") or {}).get("action") or "").strip().lower()
                    t_r = str(r.get("tool") or "").strip().lower()
                    if t_r == "delegate_subagent":
                        continue
                    if t_r not in ("browser", "web_search", "screen_gui", "vision_ocr", "file_manager", "desktop_app"):
                        all_passive = False
                        break
                    if act_r and act_r not in _PASSIVE_ONLY_ACTIONS:
                        all_passive = False
                        break
                last_res_str = str(records[-1].get("result") or "")
                last_res_low = last_res_str.lower()
                last_url_unchanged = "url did not change" in last_res_low
                last_is_parked = "parked / for sale" in last_res_low or "forsale.godaddy.com" in last_res_low
                still_on_container = (
                    bool(_ITEM_TARGET_REQUEST_RE.search(user_txt))
                    and str(records[-1].get("tool") or "").lower() == "browser"
                    and bool(_CONTAINER_PAGE_RE.search(last_res_str))
                    and "/watch?v=" not in last_res_low
                )
                # Navigating directly to a real destination website (NOT a search/results/parked page)
                # completes plain "go to / open / visit <website>" requests cleanly with 0 extra retries!
                if (
                    all_passive
                    and not still_on_container
                    and not last_is_parked
                    and not last_url_unchanged
                    and not re.search(r"\b(?:play|watch|click|submit|fill|type|skip|delete|save|write|create)\b|(?:شغ[ّ]?ل|اضغط|دوس|احفظ|اكتب|احذف|انشئ)", user_txt, re.IGNORECASE)
                    and any(
                        str(r.get("tool") or "").lower() == "browser"
                        and str((r.get("arguments") or {}).get("action") or "").lower() in ("navigate", "goto", "open")
                        and str(r.get("status") or "").lower() == "success"
                        for r in records
                    )
                ):
                    return False
                return all_passive or last_url_unchanged or last_is_parked or still_on_container

            def _brief_trace(records: List[Dict[str, Any]]) -> str:
                parts: List[str] = []
                for r in records[-6:]:
                    r_args = r.get("arguments") or {}
                    a_s = r_args.get("action") or r_args.get("action_type") or ""
                    snippet = re.sub(r"\s+", " ", str(r.get("result") or "")).strip()[:160]
                    parts.append(f"{r.get('tool')}({a_s}) [{r.get('status')}]: {snippet}")
                return " | ".join(parts) if parts else "none"

            out_msgs, combined_records, txt = _run_parent_once(clean_in_msgs)
            active_in_len = len(clean_in_msgs)
            all_records: List[Dict[str, Any]] = list(combined_records)

            for attempt in range(3):
                raise_if_turn_cancelled()
                needs_zero_tool_retry = (
                    not all_records
                    and (
                        _CHAT_HALLUCINATED_TOOL_RE.search(txt or "")
                        or _IMPERATIVE_ACTION_RE.search(user_txt)
                    )
                )
                needs_offer_override = bool(_OFFER_ALTERNATIVE_RE.search(txt or ""))
                needs_finish_action = bool(all_records) and (
                    (
                        bool(_STATE_CHANGE_REQUEST_RE.search(user_txt))
                        and not _VERIFICATION_QUESTION_RE.search(user_txt)
                        and _only_passive_or_failed(all_records)
                    )
                    or _only_explored_stale_page(all_records)
                    or _last_failed_or_empty(all_records)
                )

                if not (needs_zero_tool_retry or needs_offer_override or needs_finish_action):
                    break

                if needs_zero_tool_retry:
                    reason_tag = "0 tool calls"
                    correction = (
                        _ZERO_TOOL_CORRECTION
                        + " Call `delegate_subagent(task=..., tools=[...])` RIGHT NOW."
                    )
                elif needs_offer_override:
                    reason_tag = "offered alternative instead of acting"
                    correction = (
                        "PERSISTENCE OVERRIDE: NEVER ask the user if you should try another way or offer alternatives! "
                        f"Executed so far: [{_brief_trace(all_records)}]. "
                        "Execute the alternative approach RIGHT NOW via `delegate_subagent` (e.g. `screen_gui` visual OCR/click, `browser` explore+click, or `desktop_app`) until the goal is verified done!"
                    )
                else:
                    reason_tag = "stopped after passive/failed step without finishing action"
                    correction = (
                        "PERSISTENCE CHECK: You have NOT completed the user's requested action yet — "
                        f"so far only these steps ran: [{_brief_trace(all_records)}]. "
                        "Do NOT claim success and do NOT ask permission! Delegate the concrete remaining step(s) RIGHT NOW "
                        "(e.g. inspect/explore the real items, click/select the EXACT matching target, or switch to `screen_gui` fallback if DOM failed) "
                        "and VERIFY the final outcome before replying!"
                    )

                log.warning(
                    "Parent persistence round %d/3 (%s) for '%s' (prev_reply=%r).",
                    attempt + 1,
                    reason_tag,
                    user_txt[:60],
                    (txt or "")[:70],
                )
                base_sys_for_retry = sys_ctx_no_hist if needs_zero_tool_retry else sys_ctx
                if attempt == 0 and txt:
                    retry_msgs: List[BaseMessage] = [
                        *base_sys_for_retry,
                        HumanMessage(content=clean_user_msg),
                        AIMessage(content=txt),
                        HumanMessage(
                            content=(
                                f"{correction} "
                                "Do NOT ask permission and do NOT reply in plain text — emit a `delegate_subagent` tool call right now!"
                            )
                        ),
                    ]
                else:
                    # On subsequent retries, drop the previous bad AIMessage so small local models don't echo it!
                    retry_msgs = [
                        *base_sys_for_retry,
                        HumanMessage(
                            content=(
                                f"User request: {clean_user_msg}\n\n"
                                f"{correction} "
                                "Emit a `delegate_subagent(task=..., tools=[...])` tool call right now — NEVER ask permission and NEVER answer in plain text!"
                            )
                        ),
                    ]
                out_msgs2, recs2, txt2 = _run_parent_once(retry_msgs)
                if recs2:
                    all_records.extend(recs2)
                    out_msgs, txt = out_msgs2, txt2
                    active_in_len = len(retry_msgs)
                elif needs_zero_tool_retry:
                    # Keep retrying when a mandatory tool call was still skipped
                    if txt2:
                        out_msgs, txt = out_msgs2, txt2
                        active_in_len = len(retry_msgs)
                    continue
                elif txt2 and not _OFFER_ALTERNATIVE_RE.search(txt2):
                    out_msgs, txt = out_msgs2, txt2
                    active_in_len = len(retry_msgs)
                    break
                else:
                    break

            # Final reply language compliance check (rewrites ONLY if the model leaked the wrong language)
            raise_if_turn_cancelled()
            eff_lang = str(state.get("language") or "").strip().lower()
            if eff_lang not in ("ar", "en"):
                eff_lang = "ar" if re.search(r"[\u0600-\u06FF]", user_txt or "") else "en"
            if txt:
                wrong_lang = (
                    (eff_lang == "ar" and not re.search(r"[\u0600-\u06FF]", txt))
                    or (eff_lang == "en" and bool(re.search(r"[\u0600-\u06FF]", txt)))
                )
                if wrong_lang:
                    log.warning("Final reply violated language lock (%s); translating cleanly.", eff_lang)
                    target_lang_name = "Arabic with diacritics (العربية بالتشكيل)" if eff_lang == "ar" else "English"
                    try:
                        tr_resp = self.parent_model.invoke(
                            [
                                SystemMessage(
                                    content=(
                                        f"Translate/rewrite the assistant's reply strictly into {target_lang_name}. "
                                        "Keep the exact same facts, numbers, and names. Output ONLY the rewritten spoken reply (no markdown, no punctuation)."
                                    )
                                ),
                                HumanMessage(content=txt),
                            ]
                        )
                        tr_txt = clean_fn(_msg_to_text(getattr(tr_resp, "content", tr_resp)))
                        if tr_txt:
                            txt = tr_txt
                    except Exception:
                        pass

            return {
                "messages": out_msgs[active_in_len:] if active_in_len <= len(out_msgs) else out_msgs,
                "final_text": txt,
                "executed_records": all_records,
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
        if snap.get("last_search_urls"):
            urls_s = ", ".join(snap["last_search_urls"][:3])
            parts.append(f"last_search_urls=[{urls_s}]")
        if snap.get("last_app"):
            parts.append(f"last_app={snap['last_app']}")
        if snap.get("last_path"):
            parts.append(f"last_path={snap['last_path'][:160]}")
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
            raw_args = rec.get("arguments") if isinstance(rec.get("arguments"), dict) else rec.get("args")
            args = raw_args if isinstance(raw_args, dict) else {}
            out = str(rec.get("result") or rec.get("output") or "")
            status_s = str(rec.get("status") or "").strip().lower()
            ok = (status_s == "success") if status_s else bool(rec.get("success", True))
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
            if ok and tname in ("file_manager", "file_search") and (args.get("destination") or args.get("path")):
                snap["last_path"] = str(args.get("destination") or args.get("path"))
            if ok:
                found_urls = _URL_EXTRACT_RE.findall(out) or []
                arg_url_m = _URL_EXTRACT_RE.search(str(args.get("url") or args.get("text_data") or ""))
                if arg_url_m:
                    found_urls.append(arg_url_m.group(0))
                if found_urls:
                    snap["last_url"] = found_urls[0]
                if tname == "web_search" and found_urls:
                    clean_urls: List[str] = []
                    for u in found_urls:
                        u_clean = u.rstrip(".,;)")
                        u_low = u_clean.lower()
                        if any(skip in u_low for skip in ("google.com/search", "forsale.godaddy.com", "gstatic.com", "schema.org")):
                            continue
                        if u_clean not in clean_urls:
                            clean_urls.append(u_clean)
                    if clean_urls:
                        snap["last_search_urls"] = clean_urls[:4]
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
        eff_lang = (language or "").strip().lower()
        if eff_lang not in ("ar", "en"):
            has_ar = bool(re.search(r"[\u0600-\u06FF]", user_text or ""))
            eff_lang = "ar" if has_ar else "en"
        if eff_lang == "en":
            lang_lock = (
                "[REPLY LANGUAGE LOCK — STRICT]: CRITICAL: You MUST write your final spoken reply strictly in ENGLISH ONLY. "
                "NEVER output Arabic, Chinese, Korean, or any non-English words even if earlier turns used another language."
            )
        else:
            lang_lock = (
                "[REPLY LANGUAGE LOCK — STRICT / قاعدة اللغة]: CRITICAL: You MUST write your final spoken reply strictly in ARABIC ONLY (العربية فقط مع التشكيل). "
                "NEVER reply in English even if earlier conversation turns were in English! NEVER output Chinese or Korean."
            )
        ctx_line = f"[CURRENT LOCAL DATE & TIME]: {now_local}.\n{lang_lock}"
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
