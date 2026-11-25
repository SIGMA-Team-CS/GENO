import copy
import json
import os
import platform
import tkinter as tk
import customtkinter as ctk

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

FONT_FAMILY       = "Segoe UI" if platform.system() == "Windows" else "DejaVu Sans"
FONT_MONO         = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"

_CURRENT_DIR      = os.path.dirname(os.path.abspath(__file__))
HISTORY_DATA_FILE = os.path.join(_CURRENT_DIR, "geno_history_state.json")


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
class HistoryBackend:
    """
    طبقة حفظ واسترجاع الجلسات.
    يقدر التيم يربطها بـ SQLite في db_manager.py أو يستخدم ملف JSON الحالي مباشرة.
    """
    def __init__(self, db_manager=None):
        self.db_manager = db_manager
        self.sessions = self._load()

    def _load(self):
        if os.path.exists(HISTORY_DATA_FILE):
            try:
                with open(HISTORY_DATA_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data
            except Exception:
                pass
        return copy.deepcopy(DEFAULT_SESSIONS)

    def save(self):
        try:
            with open(HISTORY_DATA_FILE, "w", encoding="utf-8") as f:
                json.dump(self.sessions, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def delete_session(self, session_id: str):
        self.sessions = [s for s in self.sessions if s["id"] != session_id]
        self.save()

    def clear_all(self):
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
    def __init__(self, master, db_manager=None, on_run_again=None, **kwargs):
        super().__init__(master, fg_color=BG_MAIN, corner_radius=0, **kwargs)

        self.backend = HistoryBackend(db_manager=db_manager)
        self.on_run_again = on_run_again

        self.search_var = tk.StringVar(value="")
        self.selected_session_id = (
            self.backend.sessions[0]["id"] if self.backend.sessions else None
        )
        self.expanded_steps = set()  # لتتبع الكروت المفتوح فيها "How it was done"
        self.toast_frame = None
        self.toast_timer = None

        self._build_layout()
        self._refresh_all()

    # --- Public API for Teammates (Add live voice command to history) ---
    def add_task_entry(self, title: str, you_said: str, reply: str, status="DONE", model="GROK-4", steps=""):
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

        if today_sessions:
            today_sessions[0]["messages"].append(msg)
            self.selected_session_id = today_sessions[0]["id"]
        else:
            new_sess = {
                "id": f"sess_{int(datetime.datetime.now().timestamp())}",
                "group": "TODAY",
                "title": title or "Voice session",
                "date_label": f"Today · {now_str}",
                "time": now_str,
                "messages": [msg],
            }
            self.backend.sessions.insert(0, new_sess)
            self.selected_session_id = new_sess["id"]

        self.backend.save()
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
                text="No sessions found.",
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
            text=sess["title"],
            font=(FONT_FAMILY, 13, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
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
    #  RENDER RIGHT SESSION DETAIL VIEW
    # ==========================================================================
    def _render_detail_panel(self):
        for w in self.right_panel.winfo_children():
            w.destroy()

        active_sess = next(
            (s for s in self.backend.sessions if s["id"] == self.selected_session_id),
            None,
        )

        if not active_sess:
            empty_wrap = ctk.CTkFrame(self.right_panel, fg_color="transparent")
            empty_wrap.place(relx=0.5, rely=0.5, anchor="center")
            ctk.CTkLabel(
                empty_wrap,
                text="Select a session to read it.",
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
            text=active_sess["title"],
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
            fg_color="transparent",
            scrollbar_button_color="#2E2E35",
            scrollbar_button_hover_color="#484852",
            corner_radius=0,
        )
        msg_scroll.grid(row=1, column=0, sticky="nsew", padx=14, pady=(10, 14))

        for idx, msg in enumerate(active_sess["messages"]):
            self._create_message_pair(msg_scroll, active_sess["id"], idx, msg)

    def _create_message_pair(self, parent, sess_id, idx, msg):
        pair_wrap = ctk.CTkFrame(parent, fg_color="transparent")
        pair_wrap.pack(fill="x", padx=8, pady=(6, 14))

        # 1) USER BUBBLE (RIGHT-ALIGNED)
        user_row = ctk.CTkFrame(pair_wrap, fg_color="transparent")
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

        ctk.CTkLabel(
            u_inner,
            text=f'"{msg["you_said"]}"',
            font=(FONT_FAMILY, 13, "bold"),
            text_color=TEXT_PRIMARY,
            wraplength=420,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        # 2) GENO RESPONSE BUBBLE (LEFT-ALIGNED)
        geno_row = ctk.CTkFrame(pair_wrap, fg_color="transparent")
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

        g_inner = ctk.CTkFrame(geno_card, fg_color="transparent")
        g_inner.pack(padx=18, pady=14)

        ctk.CTkLabel(
            g_inner,
            text=f"G E N O  ·  {status_word}  ·  {model_spaced}",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=badge_color,
        ).pack(anchor="w")

        ctk.CTkLabel(
            g_inner,
            text=msg["reply"],
            font=(FONT_FAMILY, 13),
            text_color=TEXT_PRIMARY,
            wraplength=490,
            justify="left",
        ).pack(anchor="w", pady=(6, 12))

        # Action Buttons Row ("How it was done" & "Run again")
        actions = ctk.CTkFrame(g_inner, fg_color="transparent")
        actions.pack(anchor="w")

        step_key = (sess_id, idx)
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
            command=lambda k=step_key: self._toggle_how_it_was_done(k),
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

        # Collapsible Technical Trace Box ("How it was done")
        if is_expanded:
            trace_box = ctk.CTkFrame(
                g_inner,
                fg_color="#0C0D0F",
                border_width=1,
                border_color="#272930",
                corner_radius=10,
            )
            trace_box.pack(fill="x", pady=(10, 0))
            ctk.CTkLabel(
                trace_box,
                text=msg.get("how_it_was_done", "Executed via GENO voice pipeline."),
                font=(FONT_MONO, 11),
                text_color="#B8BCC8",
                wraplength=470,
                justify="left",
            ).pack(anchor="w", padx=12, pady=10)

    # ==========================================================================
    #  ACTIONS & INTERACTIVITY
    # ==========================================================================
    def _toggle_how_it_was_done(self, step_key):
        if step_key in self.expanded_steps:
            self.expanded_steps.remove(step_key)
        else:
            self.expanded_steps.add(step_key)
        self._render_detail_panel()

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