import copy
import json
import os
import platform
import tkinter as tk
import customtkinter as ctk
from gui.rtl import fix_arabic, has_arabic

# ==============================================================================
#  DESIGN TOKENS & PALETTE (MATCHING GENO DARK THEME & VIDEO)
# ==============================================================================
BG_MAIN           = "#0B0B0D"
BG_PANEL          = "#121215"
BG_CARD           = "#141417"
BG_CARD_ACTIVE    = "#1A1214"
BG_INPUT          = "#101013"
BG_BTN            = "#18181C"
BG_BTN_HOVER      = "#232329"

BG_DONE           = "#0F1A14"
BORDER_DONE       = "#1E462F"
TEXT_DONE         = "#3DD68C"

BG_FAILED         = "#1D1012"
BORDER_FAILED     = "#521E23"
TEXT_FAILED       = "#FF5A5F"

BG_THINKING       = "#1C170D"
BORDER_THINKING   = "#5C4315"
TEXT_THINKING     = "#F59E0B"

BORDER_SUBTLE     = "#242429"
BORDER_ACTIVE     = "#FF5252"

ACCENT_RED        = "#FF5252"
TEXT_PRIMARY      = "#F5F5F7"
TEXT_SECONDARY    = "#8E8E93"
TEXT_MUTED        = "#636369"

FONT_FAMILY       = "Segoe UI" if platform.system() == "Windows" else "Noto Sans"
FONT_MONO         = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"

_CURRENT_DIR      = os.path.dirname(os.path.abspath(__file__))
HISTORY_DATA_FILE = os.path.join(
    os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share"),
    "geno",
    "history_state.json",
)


# ==============================================================================
#  DEFAULT SESSIONS DATA (EXACTLY AS SHOWN IN THE DESIGN VIDEO)
# ==============================================================================
DEFAULT_SESSIONS = [
    {
        "id": "sess_1",
        "group": "TODAY",
        "title": "Morning browsing",
        "date_label": "Today · 09:12",
        "time": "09:12",
        "messages": [
            {
                "you_said": "Open Firefox",
                "time": "09:12",
                "status": "DONE",
                "model": "GROK-4",
                "reply": "Sure, opening Firefox now. A new window is ready.",
                "how_it_was_done": (
                    "1. Parsed intent: LAUNCH_APPLICATION (target='firefox')\n"
                    "2. Checked running desktop processes via Linux D-Bus / XDG\n"
                    "3. Spawned 'firefox --new-window' in background and verified window focus."
                ),
            },
            {
                "you_said": "Read this screen",
                "time": "09:15",
                "status": "DONE",
                "model": "GROK-4",
                "reply": (
                    "The page is a news article about Linux accessibility. It says new voice tools "
                    "are making desktops easier to use for blind users."
                ),
                "how_it_was_done": (
                    "1. Queried active window accessibility tree via AT-SPI2\n"
                    "2. Extracted visible article body text (412 words)\n"
                    "3. Summarized key points using GROK-4 and sent output to TTS engine."
                ),
            },
            {
                "you_said": "What time is it?",
                "time": "09:18",
                "status": "DONE",
                "model": "GROK-4",
                "reply": "It is 9:18 in the morning.",
                "how_it_was_done": (
                    "1. Matched local offline system intent: GET_SYSTEM_TIME\n"
                    "2. Read system clock directly without external API call."
                ),
            },
        ],
    },
    {
        "id": "sess_2",
        "group": "YESTERDAY",
        "title": "Working on a report",
        "date_label": "Yesterday · 18:40",
        "time": "18:40",
        "messages": [
            {
                "you_said": "Open calculator",
                "time": "18:40",
                "status": "DONE",
                "model": "GROK-4",
                "reply": "Calculator is open.",
                "how_it_was_done": (
                    "1. Parsed intent: LAUNCH_APPLICATION (target='gnome-calculator')\n"
                    "2. Launched desktop utility and confirmed active window."
                ),
            },
            {
                "you_said": "Open spreadsheet",
                "time": "18:42",
                "status": "FAILED",
                "model": "GROK-4",
                "reply": "I could not find an app called spreadsheet. Try naming one that is installed.",
                "how_it_was_done": (
                    "1. Searched .desktop entries in /usr/share/applications for 'spreadsheet'\n"
                    "2. No matching binary or LibreOffice Calc alias found in PATH."
                ),
            },
            {
                "you_said": "Open files",
                "time": "18:44",
                "status": "DONE",
                "model": "GROK-4",
                "reply": "Files is open in your home folder.",
                "how_it_was_done": (
                    "1. Parsed intent: OPEN_DIRECTORY (path='~')\n"
                    "2. Executed 'xdg-open /home/user' via desktop environment handler."
                ),
            },
        ],
    },
    {
        "id": "sess_3",
        "group": "YESTERDAY",
        "title": "Summarizing an article",
        "date_label": "Yesterday · 14:20",
        "time": "14:20",
        "messages": [
            {
                "you_said": "Summarize this page",
                "time": "14:20",
                "status": "FAILED",
                "model": "GROK-4",
                "reply": "No answer. The AI service was unavailable, so nothing was summarized.",
                "how_it_was_done": (
                    "1. Captured page text via Playwright / AT-SPI2 bridge\n"
                    "2. Sent request to GROK-4 endpoint — connection timed out after 10s."
                ),
            },
            {
                "you_said": "Summarize this page",
                "time": "14:23",
                "status": "DONE",
                "model": "GROK-4",
                "reply": (
                    "The article explains how voice assistants help blind users control Linux. "
                    "It covers screen readers, app launching and privacy. The author recommends "
                    "offline voice tools."
                ),
                "how_it_was_done": (
                    "1. Retried page capture and sent 680 tokens to GROK-4\n"
                    "2. Received concise 3-sentence summary and read aloud."
                ),
            },
        ],
    },
]


# ==============================================================================
#  HISTORY STORAGE MANAGER (BACKEND / DB HOOK)
# ==============================================================================
def _format_tools_steps(tools_used) -> str:
    """Format a list of executed tool dicts into numbered human-readable steps."""
    if not tools_used or not isinstance(tools_used, list):
        return "1. Responded directly via GENO AI Agent."
    lines = []
    for idx, item in enumerate(tools_used, start=1):
        if isinstance(item, dict):
            tool = item.get("tool") or item.get("action") or "tool"
            status = item.get("status", "success")
            args = item.get("arguments") or {}
            args_str = f" {args}" if args else ""
            lines.append(f"{idx}. {tool}{args_str} -> {status}")
        else:
            lines.append(f"{idx}. {item}")
    return "\n".join(lines)


class HistoryBackend:
    """
    طبقة حفظ واسترجاع الجلسات — تقرأ مباشرة من SQLite (`HistoryManager`)
    وتتزامن لحظياً مع الـ Background Services Process.
    """
    def __init__(self, db_manager=None, *, defer_load: bool = False, initial_sessions=None):
        self.db_manager = db_manager
        if initial_sessions is not None:
            self.sessions = list(initial_sessions)
        elif defer_load:
            self.sessions = []
        else:
            self.sessions = self._load()

    @classmethod
    def fetch_sessions_from_sqlite(cls):
        """Thread-safe static helper to load formatted sessions from SQLite off the GUI thread."""
        return cls._load_from_sqlite_impl()

    def _load_from_sqlite(self):
        return self._load_from_sqlite_impl()

    @staticmethod
    def _load_from_sqlite_impl():
        try:
            import datetime
            from database.db_manager import DatabaseManager
            from database.history import HistoryManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()

            rows = HistoryManager.get_messages(limit=200, ascending=False)
            if not rows:
                return []

            today = datetime.date.today()
            yesterday = today - datetime.timedelta(days=1)
            grouped = {}
            group_order = []

            # rows are newest-first; reverse per day so conversation flows chronologically
            for row in reversed(rows):
                created = str(row.get("created_at") or "")
                try:
                    dt = datetime.datetime.fromisoformat(created.replace("Z", "+00:00")).astimezone()
                    day = dt.date()
                    time_str = dt.strftime("%H:%M")
                except Exception:
                    day = today
                    time_str = "--:--"

                if day == today:
                    group_key = "TODAY"
                    date_label = f"Today · {time_str}"
                elif day == yesterday:
                    group_key = "YESTERDAY"
                    date_label = f"Yesterday · {time_str}"
                else:
                    group_key = day.strftime("%Y-%m-%d")
                    date_label = f"{group_key} · {time_str}"

                if group_key not in grouped:
                    grouped[group_key] = {
                        "id": f"db_{group_key.lower()}",
                        "group": group_key,
                        "title": (row.get("user_request") or "Session")[:36],
                        "date_label": date_label,
                        "time": time_str,
                        "messages": [],
                    }
                    group_order.append(group_key)

                tools_used = row.get("tools_used") or []
                raw_reply = (row.get("ai_response") or "").strip()
                user_req = row.get("user_request") or ""
                is_pending = (not raw_reply) and (not tools_used)
                any_failed = any(
                    isinstance(t, dict) and str(t.get("status", "")).lower() in ("failed", "error")
                    for t in tools_used
                )
                any_succeeded = any(
                    isinstance(t, dict)
                    and str(t.get("status", "success")).lower() not in ("failed", "error", "rejected", "cancelled")
                    for t in tools_used
                )
                if is_pending:
                    msg_status = "THINKING"
                    display_reply = (
                        "جاري التفكير وتنفيذ الطلب..."
                        if has_arabic(user_req)
                        else "Thinking and working on your request..."
                    )
                else:
                    msg_status = "FAILED" if (any_failed and not any_succeeded) else "DONE"
                    display_reply = raw_reply
                grouped[group_key]["messages"].append(
                    {
                        "id": row.get("id"),
                        "you_said": user_req,
                        "time": time_str,
                        "status": msg_status,
                        "model": "GENO",
                        "reply": display_reply,
                        "how_it_was_done": _format_tools_steps(tools_used),
                    }
                )
                grouped[group_key]["date_label"] = date_label
                grouped[group_key]["time"] = time_str

            # Put newest date group first
            group_order.reverse()
            return [grouped[k] for k in group_order]
        except Exception:
            return None

    def _load(self):
        db_sessions = self._load_from_sqlite()
        if db_sessions is not None:
            return db_sessions
        if os.path.exists(HISTORY_DATA_FILE):
            try:
                with open(HISTORY_DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return []

    def reload(self):
        self.sessions = self._load()

    def save(self):
        try:
            os.makedirs(os.path.dirname(HISTORY_DATA_FILE), exist_ok=True)
            with open(HISTORY_DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(self.sessions, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def delete_session(self, session_id: str):
        target = next((s for s in self.sessions if s["id"] == session_id), None)
        if target:
            try:
                from database.db_manager import DatabaseManager
                from database.history import HistoryManager

                if DatabaseManager.is_connected():
                    for msg in target.get("messages", []):
                        mid = msg.get("id")
                        if mid is not None:
                            HistoryManager.delete_message(int(mid))
            except Exception:
                pass
        self.sessions = [s for s in self.sessions if s["id"] != session_id]
        self.save()

    def clear_all(self):
        try:
            from database.db_manager import DatabaseManager
            from database.history import HistoryManager

            if DatabaseManager.is_connected():
                HistoryManager.clear_history()
        except Exception:
            pass
        self.sessions = []
        self.save()

    def reset_demo_data(self):
        self.sessions = copy.deepcopy(DEFAULT_SESSIONS)
        self.save()


# ==============================================================================
#  ULTRA-FAST NATIVE SCROLL CONTAINER & STYLED PILL BUTTON (ZERO CTk CANVAS LAG)
# ==============================================================================
class _FastScrollFrame(tk.Frame):
    """High-FPS native Tk Canvas scroll container (zero CTkScrollableFrame overhead)."""

    def __init__(self, master, bg: str = BG_PANEL, on_scroll_top=None, **kwargs):
        super().__init__(master, bg=bg, bd=0, highlightthickness=0, **kwargs)
        self._bg = bg
        self._on_scroll_top = on_scroll_top
        self._wheel_bound = False

        self.canvas = tk.Canvas(self, bg=bg, bd=0, highlightthickness=0)
        self.scrollbar = ctk.CTkScrollbar(
            self,
            orientation="vertical",
            command=self._on_scrollbar,
            width=12,
            fg_color="transparent",
            button_color="#2E2E35",
            button_hover_color="#484852",
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="right", fill="y", padx=(2, 0))
        self.canvas.pack(side="left", fill="both", expand=True)

        self.inner = tk.Frame(self.canvas, bg=bg, bd=0, highlightthickness=0)
        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._sync_scrollregion)
        self.canvas.bind("<Configure>", self._sync_inner_width)
        self.bind("<Enter>", self._bind_wheel)
        self.bind("<Leave>", self._unbind_wheel)
        self.scrollbar.bind("<ButtonRelease-1>", lambda _e: self._check_top())

    def _on_scrollbar(self, *args):
        self.canvas.yview(*args)
        self._check_top()

    def _sync_scrollregion(self, _event=None):
        try:
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        except Exception:
            pass

    def _sync_inner_width(self, event):
        try:
            self.canvas.itemconfigure(self._win_id, width=event.width)
        except Exception:
            pass

    def _check_top(self):
        if not callable(self._on_scroll_top):
            return
        try:
            top, bottom = self.canvas.yview()
            if top <= 0.02 and bottom < 1.0:
                self._on_scroll_top()
        except Exception:
            pass

    def _on_wheel(self, event):
        try:
            if getattr(event, "num", None) == 4:
                self.canvas.yview_scroll(-3, "units")
                self._check_top()
            elif getattr(event, "num", None) == 5:
                self.canvas.yview_scroll(3, "units")
            else:
                delta = getattr(event, "delta", 0)
                if delta:
                    step = -1 if delta > 0 else 1
                    self.canvas.yview_scroll(step * 3, "units")
                    if delta > 0:
                        self._check_top()
        except Exception:
            pass

    def _bind_wheel(self, _event=None):
        if self._wheel_bound:
            return
        self._wheel_bound = True
        self.canvas.bind_all("<Button-4>", self._on_wheel)
        self.canvas.bind_all("<Button-5>", self._on_wheel)
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)

    def _unbind_wheel(self, _event=None):
        if not self._wheel_bound:
            return
        self._wheel_bound = False
        try:
            self.canvas.unbind_all("<Button-4>")
            self.canvas.unbind_all("<Button-5>")
            self.canvas.unbind_all("<MouseWheel>")
        except Exception:
            pass

    def destroy(self):
        self._unbind_wheel()
        super().destroy()


# ==============================================================================
#  MAIN HISTORY PAGE (EMBEDDABLE CTkFrame FOR HOME / SETTINGS)
# ==============================================================================
class HistoryPage(ctk.CTkFrame):
    """
    صفحة الـ History الكاملة مطابقة لتصميم GENO:
    - master: الفريم الأوسط في home_page.py
    - on_run_again: (اختياري) دالة تتنادى لما المستخدم يدوس Run again على أمر صوتي
    """
    PAGE_SIZE = 10

    def __init__(
        self,
        master,
        db_manager=None,
        on_run_again=None,
        *,
        defer_load: bool = False,
        initial_sessions=None,
        **kwargs,
    ):
        super().__init__(master, fg_color=BG_MAIN, corner_radius=0, **kwargs)

        self.backend = HistoryBackend(
            db_manager=db_manager,
            defer_load=defer_load,
            initial_sessions=initial_sessions,
        )
        self.on_run_again = on_run_again

        self.search_var = tk.StringVar(value="")
        self.selected_session_id = (
            self.backend.sessions[0]["id"] if self.backend.sessions else None
        )
        self.expanded_steps = set()  # لتتبع الكروت المفتوح فيها "How it was done"
        self.toast_frame = None
        self.toast_timer = None
        self._is_loading = bool(defer_load and initial_sessions is None)
        self._dirty_render = False
        self._msg_scroll = None
        self._rendered_session_id = None
        self._visible_counts = {}  # {session_id: count_of_latest_messages_shown}
        self._loading_older = False
        self._load_bar = None
        self._load_more_btn = None
        self._first_msg_widget = None
        self._rendered_start_idx = 0
        self._dynamic_wrap_labels = []  # list of (label, kind) where kind in ('user', 'geno', 'trace')
        self._session_cards = {}  # {session_id: (card, inner, title_lbl, sub_lbl, group_key)}
        self._group_headers = {}  # {group_key: header_label}
        self._session_views = {}  # {session_id: {"frame", "load_bar", "load_more_btn", "first_msg_widget", "start_idx"}}
        self._active_view_frame = None
        self._resize_job = None

        self._build_layout()
        self._refresh_all()

    def _clear_cached_session_views(self):
        for entry in self._session_views.values():
            frm = entry.get("frame")
            if frm is not None and frm.winfo_exists():
                frm.destroy()
        self._session_views = {}
        self._active_view_frame = None
        self._dynamic_wrap_labels = []

    def set_sessions_data(self, sessions):
        """Apply sessions loaded asynchronously on a background thread (runs on Tk main thread)."""
        self._is_loading = False
        self._clear_cached_session_views()
        self.backend.sessions = list(sessions or [])
        if self.backend.sessions and (
            self.selected_session_id is None
            or not any(s["id"] == self.selected_session_id for s in self.backend.sessions)
        ):
            self.selected_session_id = self.backend.sessions[0]["id"]
        elif not self.backend.sessions:
            self.selected_session_id = None

        if self.winfo_ismapped():
            self._dirty_render = False
            self._refresh_all()
        else:
            self._dirty_render = True

    def ensure_rendered(self):
        """Render pending in-memory updates instantaneously when tab becomes visible."""
        if self._dirty_render:
            self._dirty_render = False
            self._refresh_all()

    # --- Public API for Teammates (Add live voice command to history) ---
    def add_task_entry(
        self,
        title: str,
        you_said: str,
        reply: str,
        status="DONE",
        model="GROK-4",
        steps="",
        *,
        persist_json: bool = True,
    ):
        """إضافة أمر صوتي جديد من المايك مباشرة إلى سجل اليوم."""
        import datetime
        now_str = datetime.datetime.now().strftime("%H:%M")

        today_sessions = [s for s in self.backend.sessions if s.get("group") == "TODAY"]
        msg = {
            "you_said": you_said,
            "time": now_str,
            "status": status.upper(),
            "model": model.upper(),
            "reply": reply,
            "how_it_was_done": steps or "1. Executed voice command via GENO intent engine.",
        }

        appended_to_active = False
        if today_sessions:
            sess = today_sessions[0]
            sess["messages"].append(msg)
            sess["date_label"] = f"Today · {now_str}"
            sess["time"] = now_str
            was_viewing_same = (
                self.selected_session_id == sess["id"]
                and self._rendered_session_id == sess["id"]
                and self._msg_scroll is not None
                and self._msg_scroll.winfo_exists()
            )
            self.selected_session_id = sess["id"]
            appended_to_active = was_viewing_same
        else:
            new_sess = {
                "id": "db_today",
                "group": "TODAY",
                "title": title or "Voice session",
                "date_label": f"Today · {now_str}",
                "time": now_str,
                "messages": [msg],
            }
            self.backend.sessions.insert(0, new_sess)
            self.selected_session_id = new_sess["id"]

        self._is_loading = False
        if persist_json:
            self.backend.save()

        if not self.winfo_ismapped():
            self._dirty_render = True
            return

        if appended_to_active and today_sessions:
            sess = today_sessions[0]
            sid = sess["id"]
            self._visible_counts[sid] = self._visible_counts.get(sid, self.PAGE_SIZE) + 1
            idx = len(sess["messages"]) - 1
            view = self._session_views.get(sid)
            target_parent = view["frame"] if (view and view["frame"].winfo_exists()) else self._msg_scroll.inner
            card = self._create_message_pair(target_parent, sid, idx, msg)
            if view is not None and view.get("first_msg_widget") is None:
                view["first_msg_widget"] = card
            if self._first_msg_widget is None:
                self._first_msg_widget = card
            if sid in self._session_cards:
                _c, _in, _tl, s_lbl, _grp = self._session_cards[sid]
                if s_lbl.winfo_exists():
                    cnt = len(sess["messages"])
                    s_lbl.configure(text=f"{cnt} task{'s' if cnt != 1 else ''} · {sess['time']}")
                if hasattr(self, "_detail_date_lbl") and self._detail_date_lbl.winfo_exists():
                    self._detail_date_lbl.configure(text=sess["date_label"])
            else:
                self._render_sessions_list()
            self.after(20, self._scroll_messages_to_bottom)
        else:
            if today_sessions and today_sessions[0]["id"] in self._session_views:
                old_v = self._session_views.pop(today_sessions[0]["id"], None)
                if old_v and old_v["frame"].winfo_exists():
                    old_v["frame"].destroy()
            self._dirty_render = False
            self._refresh_all()

    def add_live_turn(
        self,
        user_request: str,
        ai_response: str,
        tools_used=None,
        model: str = "GENO",
        status: str = "DONE",
    ):
        """Add a completed turn pushed over IPC from the Background Services Process."""
        steps = _format_tools_steps(tools_used)
        self.add_task_entry(
            title=(user_request or "Voice session")[:36],
            you_said=user_request,
            reply=ai_response,
            status=status,
            model=model,
            steps=steps,
            persist_json=False,
        )

    def reload_from_db(self):
        """Reload all saved interactions from SQLite (including ones made while GUI was closed)."""
        self.backend.reload()
        if self.backend.sessions and (
            self.selected_session_id is None
            or not any(s["id"] == self.selected_session_id for s in self.backend.sessions)
        ):
            self.selected_session_id = self.backend.sessions[0]["id"]
        self._refresh_all()

    # ==========================================================================
    #  LAYOUT STRUCTURE
    # ==========================================================================
    def _build_layout(self):
        # الحاوية الرئيسية
        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.pack(fill="both", expand=True, padx=24, pady=(16, 18))
        self.container.grid_rowconfigure(1, weight=1)
        self.container.grid_columnconfigure(0, weight=28, uniform="hist_split", minsize=200)
        self.container.grid_columnconfigure(1, weight=72, uniform="hist_split")

        # 1) TOP HEADER
        self._build_header()

        # 2) LEFT SIDEBAR PANEL (~28-30% width so right chat thread gets ~70-72%)
        self.left_panel = ctk.CTkFrame(
            self.container,
            fg_color=BG_PANEL,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=16,
        )
        self.left_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        self.left_panel.pack_propagate(False)

        # Search Input Box
        search_wrap = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        search_wrap.pack(fill="x", padx=10, pady=(12, 8))

        self.search_entry = ctk.CTkEntry(
            search_wrap,
            height=36,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            placeholder_text="Search sessions",
            placeholder_text_color=TEXT_MUTED,
            font=(FONT_FAMILY, 12),
        )
        self.search_entry.pack(fill="x")
        self.search_entry.bind("<FocusIn>", lambda _e: self.search_entry.configure(border_color=ACCENT_RED))
        self.search_entry.bind("<FocusOut>", lambda _e: self.search_entry.configure(border_color=BORDER_SUBTLE))
        self.search_entry.bind("<KeyRelease>", lambda _e: self._render_sessions_list())

        # Scrollable Sessions List (Native high-FPS scroll frame)
        self.sessions_scroll = _FastScrollFrame(self.left_panel, bg=BG_PANEL)
        self.sessions_scroll.pack(fill="both", expand=True, padx=6, pady=(0, 10))

        # 3) RIGHT PANEL (Active Session Thread — persistent shell + per-session view cache)
        self.right_panel = ctk.CTkFrame(
            self.container,
            fg_color=BG_PANEL,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=16,
        )
        self.right_panel.grid(row=1, column=1, sticky="nsew")
        self.right_panel.grid_rowconfigure(1, weight=1)
        self.right_panel.grid_columnconfigure(0, weight=1)
        self.right_panel.bind("<Configure>", self._on_right_panel_resize, add="+")

        self._detail_top_bar = tk.Frame(self.right_panel, bg=BG_PANEL, bd=0, highlightthickness=0)
        self._detail_top_bar.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 12))

        title_box = tk.Frame(self._detail_top_bar, bg=BG_PANEL, bd=0, highlightthickness=0)
        title_box.pack(side="left")

        self._detail_title_lbl = ctk.CTkLabel(
            title_box,
            text="",
            font=(FONT_FAMILY, 17, "bold"),
            text_color=TEXT_PRIMARY,
        )
        self._detail_title_lbl.pack(anchor="w")

        self._detail_date_lbl = ctk.CTkLabel(
            title_box,
            text="",
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
        )
        self._detail_date_lbl.pack(anchor="w", pady=(2, 0))

        self._detail_delete_btn = ctk.CTkButton(
            self._detail_top_bar,
            text="Delete session",
            width=112,
            height=34,
            corner_radius=17,
            fg_color=BG_BTN,
            hover_color="#2E1517",
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
            command=lambda: self._handle_delete_session(self.selected_session_id)
            if self.selected_session_id
            else None,
        )
        self._detail_delete_btn.pack(side="right")

        self._detail_divider = tk.Frame(self.right_panel, height=1, bg="#1E1E24", bd=0, highlightthickness=0)
        self._detail_divider.grid(row=0, column=0, sticky="sew", padx=20)

        self._msg_scroll = _FastScrollFrame(
            self.right_panel,
            bg=BG_PANEL,
            on_scroll_top=lambda: self._maybe_autoload_older_on_scroll_up(self._rendered_session_id)
            if self._rendered_session_id
            else None,
        )
        self._msg_scroll.grid(row=1, column=0, sticky="nsew", padx=14, pady=(10, 14))

        self._empty_detail_lbl = tk.Label(
            self.right_panel,
            text="Select a session to read it.",
            font=(FONT_FAMILY, 12),
            fg=TEXT_SECONDARY,
            bg=BG_PANEL,
            bd=0,
            highlightthickness=0,
        )

    def _compute_wrap_widths(self):
        try:
            w = self.right_panel.winfo_width()
        except Exception:
            w = 0
        if w < 300:
            w = 740
        user_w = max(340, min(860, int(w * 0.68)))
        geno_w = max(380, min(960, int(w * 0.78)))
        trace_w = max(360, min(920, geno_w - 28))
        return user_w, geno_w, trace_w

    def _on_right_panel_resize(self, _event=None):
        if self._resize_job is not None:
            try:
                self.after_cancel(self._resize_job)
            except Exception:
                pass
        self._resize_job = self.after(120, self._apply_responsive_wraps)

    def _apply_responsive_wraps(self):
        self._resize_job = None
        if not self._dynamic_wrap_labels:
            return
        user_w, geno_w, trace_w = self._compute_wrap_widths()
        alive = []
        for lbl, kind in self._dynamic_wrap_labels:
            try:
                if not lbl.winfo_exists():
                    continue
                target = user_w if kind == "user" else (trace_w if kind == "trace" else geno_w)
                lbl.configure(wraplength=target)
                alive.append((lbl, kind))
            except Exception:
                pass
        self._dynamic_wrap_labels = alive

    def _build_header(self):
        hdr = ctk.CTkFrame(self.container, fg_color="transparent")
        hdr.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 18))

        left_hdr = ctk.CTkFrame(hdr, fg_color="transparent")
        left_hdr.pack(side="left")

        tk.Frame(left_hdr, width=54, height=1, bg="#5A5A64", bd=0, highlightthickness=0).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(
            left_hdr,
            text="A C T I V I T Y",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            left_hdr,
            text="History",
            font=(FONT_FAMILY, 28, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(
            left_hdr,
            text="Your past sessions with GENO",
            font=(FONT_FAMILY, 13),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

        self.clear_all_btn = ctk.CTkButton(
            hdr,
            text="Clear all",
            width=88,
            height=34,
            corner_radius=17,
            fg_color=BG_BTN,
            hover_color="#2B1416",
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
            command=self._handle_clear_all,
        )
        self.clear_all_btn.pack(side="right", anchor="s", pady=(0, 4))

    # ==========================================================================
    #  RENDER LEFT SESSIONS LIST
    # ==========================================================================
    def _get_filtered_sessions(self):
        q = self.search_entry.get().strip().lower()
        if not q or q == "search sessions":
            return self.backend.sessions
        
        filtered = []
        for s in self.backend.sessions:
            in_title = q in s["title"].lower()
            in_msgs = any(
                q in m["you_said"].lower() or q in m["reply"].lower()
                for m in s["messages"]
            )
            if in_title or in_msgs:
                filtered.append(s)
        return filtered

    def _render_sessions_list(self):
        parent = self.sessions_scroll.inner
        for w in parent.winfo_children():
            w.destroy()
        self._session_cards = {}
        self._group_headers = {}

        sessions = self._get_filtered_sessions()
        if not sessions:
            tk.Label(
                parent,
                text="Loading history..." if self._is_loading else "No sessions found.",
                font=(FONT_FAMILY, 11),
                fg=TEXT_SECONDARY,
                bg=BG_PANEL,
                bd=0,
                highlightthickness=0,
            ).pack(pady=42)
            return

        # تجميع الجلسات تحت TODAY و YESTERDAY
        grouped = {}
        for s in sessions:
            grp = s.get("group", "EARLIER").upper()
            grouped.setdefault(grp, []).append(s)

        for grp_name, items in grouped.items():
            hdr_lbl = tk.Label(
                parent,
                text="  ".join(list(grp_name)),
                font=(FONT_FAMILY, 8, "bold"),
                fg=TEXT_MUTED,
                bg=BG_PANEL,
                bd=0,
                highlightthickness=0,
            )
            hdr_lbl.pack(anchor="w", padx=10, pady=(10, 6))
            self._group_headers[grp_name] = hdr_lbl

            for sess in items:
                self._create_session_item_card(sess, grp_name)

    def _update_session_selection_visuals(self, old_sid, new_sid):
        """Recolor only the 2 affected rounded session cards in-place (zero rebuild!)."""
        for sid, is_sel in ((old_sid, False), (new_sid, True)):
            if sid and sid in self._session_cards:
                card, _inner, _t_lbl, _s_lbl, _grp = self._session_cards[sid]
                if not card.winfo_exists():
                    continue
                card.configure(
                    fg_color=BG_CARD_ACTIVE if is_sel else BG_CARD,
                    border_color=BORDER_ACTIVE if is_sel else BORDER_SUBTLE,
                )

    def _create_session_item_card(self, sess, grp_name="EARLIER"):
        parent = self.sessions_scroll.inner
        is_selected = sess["id"] == self.selected_session_id

        card = ctk.CTkFrame(
            parent,
            fg_color=BG_CARD_ACTIVE if is_selected else BG_CARD,
            border_width=1,
            border_color=BORDER_ACTIVE if is_selected else BORDER_SUBTLE,
            corner_radius=12,
            cursor="hand2",
        )
        card.pack(fill="x", padx=4, pady=4)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=11, pady=10)

        is_ar = has_arabic(sess["title"])
        t_lbl = ctk.CTkLabel(
            inner,
            text=fix_arabic(sess["title"], max_line_chars=21),
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="e" if is_ar else "w",
        )
        t_lbl.pack(anchor="e" if is_ar else "w", fill="x")

        count = len(sess["messages"])
        sub_txt = f"{count} task{'s' if count != 1 else ''} · {sess['time']}"
        s_lbl = ctk.CTkLabel(
            inner,
            text=sub_txt,
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        s_lbl.pack(anchor="w", pady=(3, 0))

        self._session_cards[sess["id"]] = (card, inner, t_lbl, s_lbl, grp_name)

        def on_select(_e, sid=sess["id"]):
            if sid == self.selected_session_id:
                return
            old_sid = self.selected_session_id
            self.selected_session_id = sid
            self._update_session_selection_visuals(old_sid, sid)
            self._render_detail_panel(scroll_to_bottom=True)

        def on_enter(_e, sid=sess["id"]):
            if sid != self.selected_session_id:
                card.configure(border_color="#482426")

        def on_leave(_e, sid=sess["id"]):
            if sid != self.selected_session_id:
                card.configure(border_color=BORDER_SUBTLE)

        for w in (card, inner, t_lbl, s_lbl):
            w.bind("<Button-1>", on_select)
            w.bind("<Enter>", on_enter)
            w.bind("<Leave>", on_leave)

    # ==========================================================================
    #  RENDER RIGHT SESSION DETAIL VIEW (CACHED PER SESSION + 10-MSG PAGINATION)
    # ==========================================================================
    def _scroll_messages_to_bottom(self):
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            self._msg_scroll.update_idletasks()
            self._msg_scroll.canvas.yview_moveto(1.0)
        except Exception:
            pass

    def _scroll_messages_to_fraction(self, fraction: float):
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            self._msg_scroll.update_idletasks()
            self._msg_scroll.canvas.yview_moveto(max(0.0, min(1.0, fraction)))
        except Exception:
            pass

    def _load_older_messages(self, session_id: str):
        """Incrementally prepend up to PAGE_SIZE older messages WITHOUT rebuilding existing cards."""
        if self._loading_older:
            return
        if (
            self._rendered_session_id != session_id
            or self._msg_scroll is None
            or not self._msg_scroll.winfo_exists()
        ):
            return

        active_sess = next(
            (s for s in self.backend.sessions if s["id"] == session_id),
            None,
        )
        if not active_sess:
            return

        all_messages = active_sess["messages"]
        old_start = self._rendered_start_idx
        if old_start <= 0:
            return

        self._loading_older = True
        try:
            new_start = max(0, old_start - self.PAGE_SIZE)
            canvas = self._msg_scroll.canvas
            self._msg_scroll.update_idletasks()
            old_bbox = canvas.bbox("all")
            old_h = (old_bbox[3] - old_bbox[1]) if old_bbox else 1

            anchor = self._first_msg_widget
            view = self._session_views.get(session_id)
            target_parent = view["frame"] if (view and view["frame"].winfo_exists()) else self._msg_scroll.inner
            first_added = None
            for idx in range(new_start, old_start):
                card = self._create_message_pair(
                    target_parent,
                    session_id,
                    idx,
                    all_messages[idx],
                    before=anchor,
                )
                if first_added is None:
                    first_added = card

            if first_added is not None:
                self._first_msg_widget = first_added
            self._rendered_start_idx = new_start
            self._visible_counts[session_id] = len(all_messages) - new_start

            # Update or remove the top "Load older" bar in place
            if new_start <= 0:
                if self._load_bar is not None and self._load_bar.winfo_exists():
                    self._load_bar.destroy()
                self._load_bar = None
                self._load_more_btn = None
            elif self._load_more_btn is not None and self._load_more_btn.winfo_exists():
                next_batch = min(self.PAGE_SIZE, new_start)
                self._load_more_btn.configure(
                    text=f"↑ Load {next_batch} older message{'s' if next_batch != 1 else ''} ({new_start} remaining)"
                )

            if view is not None:
                view["first_msg_widget"] = self._first_msg_widget
                view["start_idx"] = self._rendered_start_idx
                view["load_bar"] = self._load_bar
                view["load_more_btn"] = self._load_more_btn

            # Keep user anchored at their current reading position
            def _keep_pos():
                try:
                    self._msg_scroll.update_idletasks()
                    new_bbox = canvas.bbox("all")
                    new_h = (new_bbox[3] - new_bbox[1]) if new_bbox else old_h
                    delta = max(0, new_h - old_h)
                    if new_h > 0:
                        canvas.yview_moveto(min(0.95, delta / float(new_h)))
                except Exception:
                    pass

            self.after(10, _keep_pos)
        finally:
            self.after(100, lambda: setattr(self, "_loading_older", False))

    def _maybe_autoload_older_on_scroll_up(self, session_id: str):
        if self._loading_older or self._rendered_start_idx <= 0:
            return
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            top_frac, _bottom_frac = self._msg_scroll.canvas.yview()
            if top_frac <= 0.02:
                self._load_older_messages(session_id)
        except Exception:
            pass

    def _render_detail_panel(self, *, scroll_to_bottom: bool = True, preserve_scroll_fraction=None):
        active_sess = next(
            (s for s in self.backend.sessions if s["id"] == self.selected_session_id),
            None,
        )

        # Hide currently displayed session frame without destroying it (instant back/forth!)
        if self._active_view_frame is not None and self._active_view_frame.winfo_exists():
            self._active_view_frame.pack_forget()
        self._active_view_frame = None

        if not active_sess:
            self._rendered_session_id = None
            self._load_bar = None
            self._load_more_btn = None
            self._first_msg_widget = None
            self._rendered_start_idx = 0
            self._detail_top_bar.grid_remove()
            self._detail_divider.grid_remove()
            self._msg_scroll.grid_remove()
            self._empty_detail_lbl.configure(
                text="Loading sessions..." if self._is_loading else "Select a session to read it."
            )
            self._empty_detail_lbl.place(relx=0.5, rely=0.5, anchor="center")
            return

        self._empty_detail_lbl.place_forget()
        self._detail_top_bar.grid()
        self._detail_divider.grid()
        self._msg_scroll.grid()

        sid = active_sess["id"]
        self._detail_title_lbl.configure(text=fix_arabic(active_sess["title"], max_line_chars=44))
        self._detail_date_lbl.configure(text=active_sess["date_label"])
        self._rendered_session_id = sid

        # Reuse cached session frame immediately if already built (< 0.2ms, zero re-render!)
        cached = self._session_views.get(sid)
        if cached is not None and cached["frame"].winfo_exists():
            cached["frame"].pack(fill="x", expand=True)
            self._active_view_frame = cached["frame"]
            self._load_bar = cached["load_bar"]
            self._load_more_btn = cached["load_more_btn"]
            self._first_msg_widget = cached["first_msg_widget"]
            self._rendered_start_idx = cached["start_idx"]
            if preserve_scroll_fraction is not None:
                self.after(10, lambda f=preserve_scroll_fraction: self._scroll_messages_to_fraction(f))
            elif scroll_to_bottom:
                self.after(10, self._scroll_messages_to_bottom)
            return

        # Build this session's frame ONCE and cache it
        sess_frame = tk.Frame(self._msg_scroll.inner, bg=BG_PANEL, bd=0, highlightthickness=0)
        sess_frame.pack(fill="x", expand=True)
        self._active_view_frame = sess_frame

        self._load_bar = None
        self._load_more_btn = None
        self._first_msg_widget = None

        all_messages = active_sess["messages"]
        total = len(all_messages)
        visible_count = self._visible_counts.get(sid, self.PAGE_SIZE)
        visible_count = min(max(visible_count, self.PAGE_SIZE), total) if total > 0 else 0
        self._visible_counts[sid] = visible_count
        start_idx = max(0, total - visible_count)
        self._rendered_start_idx = start_idx

        if start_idx > 0:
            remaining = start_idx
            next_batch = min(self.PAGE_SIZE, remaining)
            load_bar = tk.Frame(sess_frame, bg=BG_PANEL, bd=0, highlightthickness=0)
            load_bar.pack(fill="x", pady=(4, 10))
            load_btn = ctk.CTkButton(
                load_bar,
                text=f"↑ Load {next_batch} older message{'s' if next_batch != 1 else ''} ({remaining} remaining)",
                height=30,
                corner_radius=15,
                fg_color=BG_BTN,
                hover_color=BG_BTN_HOVER,
                border_width=1,
                border_color=BORDER_SUBTLE,
                text_color=TEXT_SECONDARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s=sid: self._load_older_messages(s),
            )
            load_btn.pack(anchor="center")
            self._load_bar = load_bar
            self._load_more_btn = load_btn

        for offset, msg in enumerate(all_messages[start_idx:]):
            card = self._create_message_pair(sess_frame, sid, start_idx + offset, msg)
            if self._first_msg_widget is None:
                self._first_msg_widget = card

        self._session_views[sid] = {
            "frame": sess_frame,
            "load_bar": self._load_bar,
            "load_more_btn": self._load_more_btn,
            "first_msg_widget": self._first_msg_widget,
            "start_idx": self._rendered_start_idx,
        }

        if preserve_scroll_fraction is not None:
            self.after(15, lambda f=preserve_scroll_fraction: self._scroll_messages_to_fraction(f))
        elif scroll_to_bottom:
            self.after(15, self._scroll_messages_to_bottom)

    def _create_message_pair(self, parent, sess_id, idx, msg, before=None):
        """Original rounded GENO message bubble pair with in-place steps toggle & responsive wrap."""
        user_wrap, geno_wrap, _trace_wrap = self._compute_wrap_widths()

        pair_wrap = tk.Frame(parent, bg=BG_PANEL, bd=0, highlightthickness=0)
        if before is not None and before.winfo_exists():
            pair_wrap.pack(fill="x", padx=8, pady=(6, 14), before=before)
        else:
            pair_wrap.pack(fill="x", padx=8, pady=(6, 14))

        # 1) USER BUBBLE (RIGHT-ALIGNED, ROUNDED)
        user_row = tk.Frame(pair_wrap, bg=BG_PANEL, bd=0, highlightthickness=0)
        user_row.pack(fill="x", pady=(0, 10))

        user_card = ctk.CTkFrame(
            user_row,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
        )
        user_card.pack(side="right", anchor="e")

        u_inner = ctk.CTkFrame(user_card, fg_color="transparent")
        u_inner.pack(padx=16, pady=12)

        ctk.CTkLabel(
            u_inner,
            text=f"Y O U   S A I D  ·  {msg['time']}",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=ACCENT_RED,
        ).pack(anchor="w")

        is_user_ar = has_arabic(msg["you_said"])
        user_txt = msg.get("_shaped_you")
        if user_txt is None:
            user_txt = fix_arabic(f'"{msg["you_said"]}"', max_line_chars=max(46, user_wrap // 9))
            msg["_shaped_you"] = user_txt
        user_lbl = ctk.CTkLabel(
            u_inner,
            text=user_txt,
            font=(FONT_FAMILY, 13, "bold"),
            text_color=TEXT_PRIMARY,
            wraplength=user_wrap if not is_user_ar else 0,
            justify="right" if is_user_ar else "left",
        )
        user_lbl.pack(anchor="e" if is_user_ar else "w", pady=(4, 0))
        if not is_user_ar:
            self._dynamic_wrap_labels.append((user_lbl, "user"))

        # 2) GENO RESPONSE BUBBLE (LEFT-ALIGNED, ROUNDED)
        geno_row = tk.Frame(pair_wrap, bg=BG_PANEL, bd=0, highlightthickness=0)
        geno_row.pack(fill="x")

        st_upper = str(msg.get("status", "DONE") or "DONE").upper()
        is_done = st_upper == "DONE"
        if st_upper == "THINKING":
            card_bg = BG_THINKING
            card_border = BORDER_THINKING
            badge_color = TEXT_THINKING
            status_word = "T H I N K I N G"
            btn_bg, btn_hover, btn_border = "#231D12", "#2F2617", "#4D3B18"
        elif is_done:
            card_bg = BG_DONE
            card_border = BORDER_DONE
            badge_color = TEXT_DONE
            status_word = "D O N E"
            btn_bg, btn_hover, btn_border = "#141816", "#1D2621", "#2A3E33"
        else:
            card_bg = BG_FAILED
            card_border = BORDER_FAILED
            badge_color = TEXT_FAILED
            status_word = "F A I L E D"
            btn_bg, btn_hover, btn_border = "#1E1416", "#2C1B1E", "#48262A"
        model_spaced = " ".join(list(msg.get("model", "GROK-4").upper()))

        geno_card = ctk.CTkFrame(
            geno_row,
            fg_color=card_bg,
            border_width=1,
            border_color=card_border,
            corner_radius=14,
        )
        geno_card.pack(side="left", anchor="w")

        g_inner = ctk.CTkFrame(geno_card, fg_color="transparent")
        g_inner.pack(padx=18, pady=14)

        ctk.CTkLabel(
            g_inner,
            text=f"G E N O  ·  {status_word}  ·  {model_spaced}",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=badge_color,
        ).pack(anchor="w")

        is_reply_ar = has_arabic(msg["reply"])
        reply_txt = msg.get("_shaped_reply")
        if reply_txt is None:
            reply_txt = fix_arabic(msg["reply"], max_line_chars=max(52, geno_wrap // 9))
            msg["_shaped_reply"] = reply_txt
        reply_lbl = ctk.CTkLabel(
            g_inner,
            text=reply_txt,
            font=(FONT_FAMILY, 13),
            text_color=TEXT_PRIMARY,
            wraplength=geno_wrap if not is_reply_ar else 0,
            justify="right" if is_reply_ar else "left",
        )
        reply_lbl.pack(anchor="e" if is_reply_ar else "w", pady=(6, 12))
        if not is_reply_ar:
            self._dynamic_wrap_labels.append((reply_lbl, "geno"))

        # Action Buttons Row ("How it was done" & "Run again" — original rounded pills)
        actions = ctk.CTkFrame(g_inner, fg_color="transparent")
        actions.pack(anchor="w")

        step_key = (sess_id, idx)
        trace_holder = [None]

        def _build_trace_box():
            t_wrap = self._compute_wrap_widths()[2]
            box = ctk.CTkFrame(
                g_inner,
                fg_color="#0C0D0F",
                border_width=1,
                border_color="#272930",
                corner_radius=10,
            )
            box.pack(fill="x", pady=(10, 0))
            t_lbl = ctk.CTkLabel(
                box,
                text=msg.get("how_it_was_done", "Executed via GENO voice pipeline."),
                font=(FONT_MONO, 11),
                text_color="#B8BCC8",
                wraplength=t_wrap,
                justify="left",
            )
            t_lbl.pack(anchor="w", padx=12, pady=10)
            self._dynamic_wrap_labels.append((t_lbl, "trace"))
            return box

        def _toggle_inline():
            if step_key in self.expanded_steps:
                self.expanded_steps.remove(step_key)
                if trace_holder[0] is not None and trace_holder[0].winfo_exists():
                    trace_holder[0].destroy()
                trace_holder[0] = None
                how_btn.configure(text="How it was done")
            else:
                self.expanded_steps.add(step_key)
                if trace_holder[0] is None or not trace_holder[0].winfo_exists():
                    trace_holder[0] = _build_trace_box()
                how_btn.configure(text="Hide steps")

        is_expanded = step_key in self.expanded_steps
        how_btn = ctk.CTkButton(
            actions,
            text="Hide steps" if is_expanded else "How it was done",
            width=126,
            height=32,
            corner_radius=16,
            fg_color=btn_bg,
            hover_color=btn_hover,
            border_width=1,
            border_color=btn_border,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 11, "bold"),
            command=_toggle_inline,
        )
        how_btn.pack(side="left", padx=(0, 8))

        run_btn = ctk.CTkButton(
            actions,
            text="Run again",
            width=92,
            height=32,
            corner_radius=16,
            fg_color=btn_bg,
            hover_color=btn_hover,
            border_width=1,
            border_color=btn_border,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 11, "bold"),
            command=lambda cmd=msg["you_said"]: self._handle_run_again(cmd),
        )
        run_btn.pack(side="left")

        if is_expanded:
            trace_holder[0] = _build_trace_box()

        return pair_wrap

    # ==========================================================================
    #  ACTIONS & INTERACTIVITY
    # ==========================================================================
    def _toggle_how_it_was_done(self, step_key):
        cur_frac = None
        if self._msg_scroll is not None and self._msg_scroll.winfo_exists():
            try:
                cur_frac = self._msg_scroll.canvas.yview()[0]
            except Exception:
                cur_frac = None
        if step_key in self.expanded_steps:
            self.expanded_steps.remove(step_key)
        else:
            self.expanded_steps.add(step_key)
        self._render_detail_panel(scroll_to_bottom=False, preserve_scroll_fraction=cur_frac)

    def _handle_run_again(self, command_text: str):
        if self.on_run_again:
            self.on_run_again(command_text)
        self.show_toast(f'Re-running command: "{command_text}"', accent=TEXT_DONE)

    def _handle_delete_session(self, session_id: str):
        """Surgically remove ONLY the deleted session card & cached view without full re-render."""
        import threading

        target = next((s for s in self.backend.sessions if s["id"] == session_id), None)
        msg_ids = [
            int(m["id"]) for m in (target.get("messages", []) if target else [])
            if m.get("id") is not None
        ]
        # Update in-memory list immediately
        self.backend.sessions = [s for s in self.backend.sessions if s["id"] != session_id]

        # Persist SQLite deletion off the Tk main thread
        def _db_del():
            try:
                from database.db_manager import DatabaseManager
                from database.history import HistoryManager

                if DatabaseManager.is_connected():
                    for mid in msg_ids:
                        HistoryManager.delete_message(mid)
            except Exception:
                pass
            self.backend.save()

        threading.Thread(target=_db_del, name="geno-del-session", daemon=True).start()

        # Remove ONLY that single card from left sidebar
        removed_group = None
        if session_id in self._session_cards:
            card, _in, _tl, _sl, removed_group = self._session_cards.pop(session_id)
            if card.winfo_exists():
                card.destroy()
        if removed_group and not any(g == removed_group for (*_, g) in self._session_cards.values()):
            hdr = self._group_headers.pop(removed_group, None)
            if hdr is not None and hdr.winfo_exists():
                hdr.destroy()

        # Destroy ONLY that deleted session's cached view
        old_view = self._session_views.pop(session_id, None)
        if old_view is not None:
            if old_view["frame"] is self._active_view_frame:
                self._active_view_frame = None
            if old_view["frame"].winfo_exists():
                old_view["frame"].destroy()
        self._visible_counts.pop(session_id, None)

        has_any = len(self.backend.sessions) > 0
        self.clear_all_btn.configure(
            state="normal" if has_any else "disabled",
            text_color=TEXT_PRIMARY if has_any else TEXT_MUTED,
        )

        if not has_any:
            self.selected_session_id = None
            self._render_sessions_list()
            self._render_detail_panel()
        elif self.selected_session_id == session_id:
            new_sid = self.backend.sessions[0]["id"]
            self.selected_session_id = new_sid
            self._update_session_selection_visuals(None, new_sid)
            self._render_detail_panel(scroll_to_bottom=True)

        self.show_toast("Session deleted", accent=TEXT_MUTED)

    def _handle_clear_all(self):
        if not self.backend.sessions:
            return
        self._clear_cached_session_views()
        self.backend.clear_all()
        self.selected_session_id = None
        self.expanded_steps.clear()
        self._refresh_all()
        self.show_toast("All sessions cleared", accent=TEXT_MUTED)

    def _refresh_all(self):
        has_any = len(self.backend.sessions) > 0
        self.clear_all_btn.configure(
            state="normal" if has_any else "disabled",
            text_color=TEXT_PRIMARY if has_any else TEXT_MUTED,
        )
        self._render_sessions_list()
        self._render_detail_panel()

    # ==========================================================================
    #  BOTTOM-LEFT TOAST FEEDBACK
    # ==========================================================================
    def show_toast(self, message: str, accent=TEXT_MUTED, duration_ms=2600):
        if self.toast_timer:
            self.after_cancel(self.toast_timer)
        if self.toast_frame and self.toast_frame.winfo_exists():
            self.toast_frame.destroy()

        self.toast_frame = ctk.CTkFrame(
            self,
            fg_color="#18181D",
            border_width=1,
            border_color=accent,
            corner_radius=12,
        )
        ctk.CTkLabel(
            self.toast_frame,
            text="●",
            text_color=accent,
            font=(FONT_FAMILY, 11),
        ).pack(side="left", padx=(14, 6), pady=10)
        ctk.CTkLabel(
            self.toast_frame,
            text=message,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
        ).pack(side="left", padx=(0, 16), pady=10)

        self.toast_frame.place(relx=0.02, rely=0.97, anchor="sw")
        self.toast_frame.lift()

        def dismiss():
            if self.toast_frame and self.toast_frame.winfo_exists():
                self.toast_frame.destroy()
            self.toast_timer = None

        self.toast_timer = self.after(duration_ms, dismiss)


# ==============================================================================
#  STANDALONE TEST RUNNER
# ==============================================================================
if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("GENO — Activity History")
    root.geometry("1180x760")
    root.minsize(960, 620)
    root.configure(fg_color=BG_MAIN)

    page = HistoryPage(root)
    page.pack(fill="both", expand=True)
    root.mainloop()