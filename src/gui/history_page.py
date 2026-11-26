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
                any_failed = any(
                    isinstance(t, dict) and str(t.get("status", "")).lower() in ("failed", "error")
                    for t in tools_used
                )
                grouped[group_key]["messages"].append(
                    {
                        "id": row.get("id"),
                        "you_said": row.get("user_request") or "",
                        "time": time_str,
                        "status": "FAILED" if any_failed else "DONE",
                        "model": "GENO",
                        "reply": row.get("ai_response") or "",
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
        self._resize_job = None

        self._build_layout()
        self._refresh_all()

    def set_sessions_data(self, sessions):
        """Apply sessions loaded asynchronously on a background thread (runs on Tk main thread)."""
        self._is_loading = False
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
            card = self._create_message_pair(self._msg_scroll, sid, idx, msg)
            if self._first_msg_widget is None:
                self._first_msg_widget = card
            self._render_sessions_list()
            self.after(20, self._scroll_messages_to_bottom)
        else:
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
        self.container.pack(fill="both", expand=True, padx=28, pady=(18, 20))
        self.container.grid_rowconfigure(1, weight=1)
        self.container.grid_columnconfigure(0, weight=0)
        self.container.grid_columnconfigure(1, weight=1)

        # 1) TOP HEADER
        self._build_header()

        # 2) LEFT SIDEBAR PANEL (Search + Sessions List)
        self.left_panel = ctk.CTkFrame(
            self.container,
            width=275,
            fg_color=BG_PANEL,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=16,
        )
        self.left_panel.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        self.left_panel.grid_propagate(False)

        # Search Input Box
        search_wrap = ctk.CTkFrame(self.left_panel, fg_color="transparent")
        search_wrap.pack(fill="x", padx=14, pady=(14, 10))

        self.search_entry = ctk.CTkEntry(
            search_wrap,
            height=40,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
            placeholder_text="Search sessions",
            placeholder_text_color=TEXT_MUTED,
            font=(FONT_FAMILY, 13),
        )
        self.search_entry.pack(fill="x")
        self.search_entry.bind("<FocusIn>", lambda _e: self.search_entry.configure(border_color=ACCENT_RED))
        self.search_entry.bind("<FocusOut>", lambda _e: self.search_entry.configure(border_color=BORDER_SUBTLE))
        self.search_entry.bind("<KeyRelease>", lambda _e: self._render_sessions_list())

        # Scrollable Sessions List
        self.sessions_scroll = ctk.CTkScrollableFrame(
            self.left_panel,
            fg_color="transparent",
            scrollbar_button_color="#2E2E35",
            scrollbar_button_hover_color="#484852",
            corner_radius=0,
        )
        self.sessions_scroll.pack(fill="both", expand=True, padx=8, pady=(0, 10))

        # 3) RIGHT PANEL (Active Session Thread)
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

    def _compute_wrap_widths(self):
        try:
            w = self.right_panel.winfo_width()
        except Exception:
            w = 0
        if w < 300:
            w = 680
        user_w = max(320, min(780, int(w * 0.62)))
        geno_w = max(360, min(860, int(w * 0.72)))
        trace_w = max(340, min(820, geno_w - 28))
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
        for w in self.sessions_scroll.winfo_children():
            w.destroy()

        sessions = self._get_filtered_sessions()
        if not sessions:
            ctk.CTkLabel(
                self.sessions_scroll,
                text="Loading history..." if self._is_loading else "No sessions found.",
                font=(FONT_FAMILY, 13),
                text_color=TEXT_SECONDARY,
            ).pack(pady=42)
            return

        # تجميع الجلسات تحت TODAY و YESTERDAY
        grouped = {}
        for s in sessions:
            grp = s.get("group", "EARLIER").upper()
            grouped.setdefault(grp, []).append(s)

        for grp_name, items in grouped.items():
            ctk.CTkLabel(
                self.sessions_scroll,
                text="  ".join(list(grp_name)),
                font=(FONT_FAMILY, 9, "bold"),
                text_color=TEXT_MUTED,
            ).pack(anchor="w", padx=10, pady=(10, 6))

            for sess in items:
                self._create_session_item_card(sess)

    def _create_session_item_card(self, sess):
        is_selected = sess["id"] == self.selected_session_id
        card = ctk.CTkFrame(
            self.sessions_scroll,
            fg_color=BG_CARD_ACTIVE if is_selected else BG_CARD,
            border_width=1,
            border_color=BORDER_ACTIVE if is_selected else BORDER_SUBTLE,
            corner_radius=12,
            cursor="hand2",
        )
        card.pack(fill="x", padx=6, pady=4)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=14, pady=12)

        t_lbl = ctk.CTkLabel(
            inner,
            text=fix_arabic(sess["title"], max_line_chars=28),
            font=(FONT_FAMILY, 13, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="e" if has_arabic(sess["title"]) else "w",
        )
        t_lbl.pack(anchor="w")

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

        def on_select(_e, sid=sess["id"]):
            self.selected_session_id = sid
            self._refresh_all()

        def on_enter(_e):
            if sess["id"] != self.selected_session_id:
                card.configure(border_color="#482426")

        def on_leave(_e):
            if sess["id"] != self.selected_session_id:
                card.configure(border_color=BORDER_SUBTLE)

        for w in (card, inner, t_lbl, s_lbl):
            w.bind("<Button-1>", on_select)
            w.bind("<Enter>", on_enter)
            w.bind("<Leave>", on_leave)

    # ==========================================================================
    #  RENDER RIGHT SESSION DETAIL VIEW (BOTTOM-ANCHORED + LAZY 10-MSG PAGINATION)
    # ==========================================================================
    def _scroll_messages_to_bottom(self):
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            self._msg_scroll.update_idletasks()
            self._msg_scroll._parent_canvas.yview_moveto(1.0)
        except Exception:
            pass

    def _scroll_messages_to_fraction(self, fraction: float):
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            self._msg_scroll.update_idletasks()
            self._msg_scroll._parent_canvas.yview_moveto(max(0.0, min(1.0, fraction)))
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
            canvas = self._msg_scroll._parent_canvas
            self._msg_scroll.update_idletasks()
            old_bbox = canvas.bbox("all")
            old_h = (old_bbox[3] - old_bbox[1]) if old_bbox else 1

            anchor = self._first_msg_widget
            first_added = None
            for idx in range(new_start, old_start):
                card = self._create_message_pair(
                    self._msg_scroll,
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

            self.after(15, _keep_pos)
        finally:
            self.after(120, lambda: setattr(self, "_loading_older", False))

    def _maybe_autoload_older_on_scroll_up(self, session_id: str):
        if self._loading_older or self._rendered_start_idx <= 0:
            return
        if self._msg_scroll is None or not self._msg_scroll.winfo_exists():
            return
        try:
            top_frac, _bottom_frac = self._msg_scroll._parent_canvas.yview()
            if top_frac <= 0.02:
                self._load_older_messages(session_id)
        except Exception:
            pass

    def _render_detail_panel(self, *, scroll_to_bottom: bool = True, preserve_scroll_fraction=None):
        for w in self.right_panel.winfo_children():
            w.destroy()

        self._dynamic_wrap_labels = []
        self._load_bar = None
        self._load_more_btn = None
        self._first_msg_widget = None
        self._rendered_start_idx = 0

        active_sess = next(
            (s for s in self.backend.sessions if s["id"] == self.selected_session_id),
            None,
        )

        if not active_sess:
            self._msg_scroll = None
            self._rendered_session_id = None
            empty_wrap = ctk.CTkFrame(self.right_panel, fg_color="transparent")
            empty_wrap.place(relx=0.5, rely=0.5, anchor="center")
            ctk.CTkLabel(
                empty_wrap,
                text="Loading sessions..." if self._is_loading else "Select a session to read it.",
                font=(FONT_FAMILY, 14),
                text_color=TEXT_SECONDARY,
            ).pack()
            return

        # --- Top Bar inside Right Panel ---
        top_bar = ctk.CTkFrame(self.right_panel, fg_color="transparent")
        top_bar.grid(row=0, column=0, sticky="ew", padx=22, pady=(18, 12))

        title_box = ctk.CTkFrame(top_bar, fg_color="transparent")
        title_box.pack(side="left")

        ctk.CTkLabel(
            title_box,
            text=fix_arabic(active_sess["title"], max_line_chars=44),
            font=(FONT_FAMILY, 17, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_box,
            text=active_sess["date_label"],
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w", pady=(2, 0))

        ctk.CTkButton(
            top_bar,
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
            command=lambda sid=active_sess["id"]: self._handle_delete_session(sid),
        ).pack(side="right")

        # Subtle Divider
        tk.Frame(self.right_panel, height=1, bg="#1E1E24", bd=0, highlightthickness=0).grid(
            row=0, column=0, sticky="sew", padx=20
        )

        # --- Scrollable Messages Area ---
        msg_scroll = ctk.CTkScrollableFrame(
            self.right_panel,
            fg_color=BG_PANEL,
            scrollbar_button_color="#2E2E35",
            scrollbar_button_hover_color="#484852",
            corner_radius=0,
        )
        msg_scroll.grid(row=1, column=0, sticky="nsew", padx=14, pady=(10, 14))
        self._msg_scroll = msg_scroll
        self._rendered_session_id = active_sess["id"]

        all_messages = active_sess["messages"]
        total = len(all_messages)
        visible_count = self._visible_counts.get(active_sess["id"], self.PAGE_SIZE)
        visible_count = min(max(visible_count, self.PAGE_SIZE), total) if total > 0 else 0
        self._visible_counts[active_sess["id"]] = visible_count
        start_idx = max(0, total - visible_count)
        self._rendered_start_idx = start_idx

        if start_idx > 0:
            remaining = start_idx
            next_batch = min(self.PAGE_SIZE, remaining)
            load_bar = tk.Frame(msg_scroll, bg=BG_PANEL, bd=0, highlightthickness=0)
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
                command=lambda sid=active_sess["id"]: self._load_older_messages(sid),
            )
            load_btn.pack(anchor="center")
            self._load_bar = load_bar
            self._load_more_btn = load_btn

            # Auto-load older messages smoothly when the user scrolls up to the top
            try:
                canvas = msg_scroll._parent_canvas
                sid = active_sess["id"]
                canvas.bind(
                    "<Button-4>",
                    lambda _e, s=sid: self.after(60, lambda: self._maybe_autoload_older_on_scroll_up(s)),
                    add="+",
                )
                canvas.bind(
                    "<MouseWheel>",
                    lambda e, s=sid: self.after(60, lambda: self._maybe_autoload_older_on_scroll_up(s))
                    if getattr(e, "delta", 0) > 0
                    else None,
                    add="+",
                )
                if hasattr(msg_scroll, "_scrollbar"):
                    msg_scroll._scrollbar.bind(
                        "<ButtonRelease-1>",
                        lambda _e, s=sid: self.after(60, lambda: self._maybe_autoload_older_on_scroll_up(s)),
                        add="+",
                    )
            except Exception:
                pass

        for offset, msg in enumerate(all_messages[start_idx:]):
            card = self._create_message_pair(msg_scroll, active_sess["id"], start_idx + offset, msg)
            if self._first_msg_widget is None:
                self._first_msg_widget = card

        if preserve_scroll_fraction is not None:
            self.after(20, lambda f=preserve_scroll_fraction: self._scroll_messages_to_fraction(f))
        elif scroll_to_bottom:
            self.after(20, self._scroll_messages_to_bottom)

    def _create_message_pair(self, parent, sess_id, idx, msg, before=None):
        user_wrap, geno_wrap, trace_wrap = self._compute_wrap_widths()

        # Lightweight native tk.Frame wrappers (~5x faster than nested CTkFrame canvases)
        pair_wrap = tk.Frame(parent, bg=BG_PANEL, bd=0, highlightthickness=0)
        if before is not None and before.winfo_exists():
            pair_wrap.pack(fill="x", padx=8, pady=(6, 14), before=before)
        else:
            pair_wrap.pack(fill="x", padx=8, pady=(6, 14))

        # 1) USER BUBBLE (RIGHT-ALIGNED)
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

        u_inner = tk.Frame(user_card, bg=BG_CARD, bd=0, highlightthickness=0)
        u_inner.pack(padx=16, pady=12)

        tk.Label(
            u_inner,
            text=f"Y O U   S A I D  ·  {msg['time']}",
            font=(FONT_FAMILY, 8, "bold"),
            fg=ACCENT_RED,
            bg=BG_CARD,
            bd=0,
            highlightthickness=0,
        ).pack(anchor="w")

        is_user_ar = has_arabic(msg["you_said"])
        user_lbl = tk.Label(
            u_inner,
            text=fix_arabic(f'"{msg["you_said"]}"', max_line_chars=max(46, user_wrap // 9)),
            font=(FONT_FAMILY, 11, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
            wraplength=user_wrap if not is_user_ar else 0,
            justify="right" if is_user_ar else "left",
            bd=0,
            highlightthickness=0,
        )
        user_lbl.pack(anchor="e" if is_user_ar else "w", pady=(4, 0))
        if not is_user_ar:
            self._dynamic_wrap_labels.append((user_lbl, "user"))

        # 2) GENO RESPONSE BUBBLE (LEFT-ALIGNED)
        geno_row = tk.Frame(pair_wrap, bg=BG_PANEL, bd=0, highlightthickness=0)
        geno_row.pack(fill="x")

        is_done = msg.get("status", "DONE").upper() == "DONE"
        card_bg = BG_DONE if is_done else BG_FAILED
        card_border = BORDER_DONE if is_done else BORDER_FAILED
        badge_color = TEXT_DONE if is_done else TEXT_FAILED
        status_word = "D O N E" if is_done else "F A I L E D"
        model_spaced = " ".join(list(msg.get("model", "GROK-4").upper()))

        geno_card = ctk.CTkFrame(
            geno_row,
            fg_color=card_bg,
            border_width=1,
            border_color=card_border,
            corner_radius=14,
        )
        geno_card.pack(side="left", anchor="w")

        g_inner = tk.Frame(geno_card, bg=card_bg, bd=0, highlightthickness=0)
        g_inner.pack(padx=18, pady=14)

        tk.Label(
            g_inner,
            text=f"G E N O  ·  {status_word}  ·  {model_spaced}",
            font=(FONT_FAMILY, 8, "bold"),
            fg=badge_color,
            bg=card_bg,
            bd=0,
            highlightthickness=0,
        ).pack(anchor="w")

        is_reply_ar = has_arabic(msg["reply"])
        reply_lbl = tk.Label(
            g_inner,
            text=fix_arabic(msg["reply"], max_line_chars=max(52, geno_wrap // 9)),
            font=(FONT_FAMILY, 11),
            fg=TEXT_PRIMARY,
            bg=card_bg,
            wraplength=geno_wrap if not is_reply_ar else 0,
            justify="right" if is_reply_ar else "left",
            bd=0,
            highlightthickness=0,
        )
        reply_lbl.pack(anchor="e" if is_reply_ar else "w", pady=(6, 12))
        if not is_reply_ar:
            self._dynamic_wrap_labels.append((reply_lbl, "geno"))

        # Action Buttons Row ("How it was done" & "Run again")
        actions = tk.Frame(g_inner, bg=card_bg, bd=0, highlightthickness=0)
        actions.pack(anchor="w")

        step_key = (sess_id, idx)
        trace_holder = [None]

        def _build_trace_box():
            t_wrap = self._compute_wrap_widths()[2]
            box = tk.Frame(
                g_inner,
                bg="#0C0D0F",
                highlightbackground="#272930",
                highlightthickness=1,
                bd=0,
            )
            box.pack(fill="x", pady=(10, 0))
            t_lbl = tk.Label(
                box,
                text=msg.get("how_it_was_done", "Executed via GENO voice pipeline."),
                font=(FONT_MONO, 10),
                fg="#B8BCC8",
                bg="#0C0D0F",
                wraplength=t_wrap,
                justify="left",
                anchor="w",
                bd=0,
                highlightthickness=0,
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
            fg_color="#141816" if is_done else "#1E1416",
            hover_color="#1D2621" if is_done else "#2C1B1E",
            border_width=1,
            border_color="#2A3E33" if is_done else "#48262A",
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
            fg_color="#141816" if is_done else "#1E1416",
            hover_color="#1D2621" if is_done else "#2C1B1E",
            border_width=1,
            border_color="#2A3E33" if is_done else "#48262A",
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
                cur_frac = self._msg_scroll._parent_canvas.yview()[0]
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
        self.backend.delete_session(session_id)
        if self.selected_session_id == session_id:
            self.selected_session_id = (
                self.backend.sessions[0]["id"] if self.backend.sessions else None
            )
        self._refresh_all()
        self.show_toast("Session deleted", accent=ACCENT_RED)

    def _handle_clear_all(self):
        if not self.backend.sessions:
            return
        self.backend.clear_all()
        self.selected_session_id = None
        self.expanded_steps.clear()
        self._refresh_all()
        self.show_toast("All sessions cleared", accent=ACCENT_RED)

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
    def show_toast(self, message: str, accent=ACCENT_RED, duration_ms=2600):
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