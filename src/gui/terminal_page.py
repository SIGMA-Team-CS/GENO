import platform
import time
import tkinter as tk
import customtkinter as ctk
from gui.rtl import fix_arabic

# ==============================================================================
#  PALETTE & FONTS (Matched 1:1 to GENO Logs Video)
# ==============================================================================
BG_PAGE         = "#0B0B0D"
BG_CARD         = "#08080A"
BG_TITLEBAR     = "#0E0E11"
BORDER_CARD     = "#1E1E24"

TEXT_PRIMARY    = "#F5F5F7"
TEXT_MUTED      = "#71717A"
TEXT_DIM        = "#52525B"
TEXT_CMD        = "#D4D4D8"

GREEN_OK        = "#4ADE80"
RED_ERR         = "#FF453A"
RED_ERR_TEXT    = "#F87171"
DOT_RED         = "#FF5F56"
DOT_YELLOW      = "#FFBD2E"
DOT_GREEN       = "#27C93F"

FONT_UI         = "Segoe UI" if platform.system() == "Windows" else "Noto Sans"
FONT_MONO       = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"


class TerminalPage(ctk.CTkFrame):
    """
    صفحة Logs مطابقة 100% لتصميم الفيديو ومربوطة بـ home_page.py و Database.

    الدوال الجاهزة للربط مع الـ Backend / Database / Voice Engine:
      - page.log_info("waiting for voice commands...")
      - page.log_ok("microphone ready: default input")
      - page.log_heard("Open Firefox")
      - page.log_cmd("firefox --new-window")
      - page.log_announced("Firefox is open")
      - page.log_error("Grok API request failed: HTTP 503 service unavailable")
      - page.append_log(level="OK", message="...", timestamp=None)
      - page.load_logs_from_db(records)   # لتحميل سجلات من الداتابيز دفعة واحدة
      - page.clear_logs()
    """

    def __init__(self, master, app=None, on_log_saved=None, **kwargs):
        super().__init__(master, fg_color=BG_PAGE, corner_radius=0, **kwargs)
        self.app = app
        self.on_log_saved = on_log_saved  # Callback اختياري لو حابب تحفظ كل سطر في الداتابيز لحظياً
        self._stream_jobs = []
        self._alive = True

        self._build_header()
        self._build_terminal_card()
        self._bind_to_app()

        # تشغيل نفس تسلسل الإقلاع والأوامر الحية الظاهر في الفيديو
        self._played_intro = False
        self.bind("<Map>", self._on_first_show)

    # ==========================================================================
    #  1. PAGE HEADER (ACTIVITY / Logs)
    # ==========================================================================
    def _build_header(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=36, pady=(28, 20))

        # الخط الرمادي الرفيع فوق ACTIVITY
        ctk.CTkFrame(
            header,
            width=54,
            height=2,
            fg_color="#5A5A64",
            corner_radius=0,
        ).pack(anchor="w", pady=(0, 6))

        ctk.CTkLabel(
            header,
            text="A C T I V I T Y",
            font=(FONT_UI, 9, "bold"),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(0, 2))

        ctk.CTkLabel(
            header,
            text="Logs",
            font=(FONT_UI, 28, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")

        ctk.CTkLabel(
            header,
            text="Every step GENO takes, live. Green worked, red failed.",
            font=(FONT_UI, 12.5),
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(4, 0))

    # ==========================================================================
    #  2. TERMINAL WINDOW CARD (geno — logs)
    # ==========================================================================
    def _build_terminal_card(self):
        card = ctk.CTkFrame(
            self,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_CARD,
            corner_radius=12,
        )
        card.pack(fill="both", expand=True, padx=36, pady=(0, 28))

        # --- Top Window Bar (3 Traffic Dots + geno — logs) ---
        title_bar = ctk.CTkFrame(
            card,
            height=38,
            fg_color=BG_TITLEBAR,
            corner_radius=11,
        )
        title_bar.pack(fill="x", padx=1, pady=(1, 0))
        title_bar.pack_propagate(False)

        dots_canvas = tk.Canvas(
            title_bar,
            width=56,
            height=20,
            bg=BG_TITLEBAR,
            highlightthickness=0,
            bd=0,
        )
        dots_canvas.pack(side="left", padx=(14, 8), pady=9)
        dots_canvas.create_oval(2, 5, 12, 15, fill=DOT_RED, outline="")
        dots_canvas.create_oval(20, 5, 30, 15, fill=DOT_YELLOW, outline="")
        dots_canvas.create_oval(38, 5, 48, 15, fill=DOT_GREEN, outline="")

        ctk.CTkLabel(
            title_bar,
            text="geno — logs",
            font=(FONT_MONO, 11.5),
            text_color=TEXT_MUTED,
        ).pack(side="left", padx=(2, 0))

        # خط فاصل رفيع تحت شريط العنوان
        ctk.CTkFrame(
            card,
            height=1,
            fg_color=BORDER_CARD,
            corner_radius=0,
        ).pack(fill="x")

        # --- Scrollable Monospace Logs Area ---
        body_wrap = ctk.CTkFrame(card, fg_color="transparent")
        body_wrap.pack(fill="both", expand=True, padx=22, pady=(18, 18))

        self.log_text = tk.Text(
            body_wrap,
            bg=BG_CARD,
            fg=TEXT_CMD,
            insertbackground=TEXT_PRIMARY,
            selectbackground="#27272A",
            selectforeground=TEXT_PRIMARY,
            font=(FONT_MONO, 11),
            bd=0,
            highlightthickness=0,
            relief="flat",
            wrap="word",
            spacing1=3,
            spacing3=4,
            cursor="arrow",
            state="disabled",
        )

        scrollbar = ctk.CTkScrollbar(
            body_wrap,
            orientation="vertical",
            command=self.log_text.yview,
            width=16,
            fg_color="transparent",
            button_color="#23232A",
            button_hover_color="#383842",
        )
        self.log_text.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.log_text.pack(side="left", fill="both", expand=True)

        # --- Text Tags (Matched 1:1 to Video Colors) ---
        self.log_text.tag_configure("dots", foreground=TEXT_DIM, font=(FONT_MONO, 11))
        self.log_text.tag_configure("info", foreground=TEXT_MUTED, font=(FONT_MONO, 11))
        self.log_text.tag_configure("ok_badge", foreground=GREEN_OK, font=(FONT_MONO, 11, "bold"))
        self.log_text.tag_configure("ok_msg", foreground=TEXT_CMD, font=(FONT_MONO, 11))
        self.log_text.tag_configure("heard_lbl", foreground=TEXT_MUTED, font=(FONT_MONO, 11))
        self.log_text.tag_configure("heard_val", foreground=TEXT_PRIMARY, font=(FONT_MONO, 11, "bold"))
        self.log_text.tag_configure("dollar", foreground=GREEN_OK, font=(FONT_MONO, 11, "bold"))
        self.log_text.tag_configure("cmd_val", foreground=TEXT_PRIMARY, font=(FONT_MONO, 11, "bold"))
        self.log_text.tag_configure("err_badge", foreground=RED_ERR, font=(FONT_MONO, 11, "bold"))
        self.log_text.tag_configure("err_msg", foreground=RED_ERR_TEXT, font=(FONT_MONO, 11))

    # ==========================================================================
    #  3. PUBLIC LOGGING API (لربط الـ Voice Engine و الـ Database بسهولة)
    # ==========================================================================
    @staticmethod
    def _parts_for_level(level: str, message: str):
        lvl = (level or "INFO").strip().upper()
        msg = str(message or "")
        if lvl in ("OK", "SUCCESS"):
            return [("OK   ", "ok_badge"), (msg, "ok_msg")]
        if lvl in ("ERR", "ERROR", "FAIL", "FAILED"):
            return [("ERR  ", "err_badge"), (msg, "err_msg")]
        if lvl == "HEARD":
            clean = msg.strip().strip('"')
            return [("     ", "dots"), ("heard : ", "heard_lbl"), (f'"{clean}"', "heard_val")]
        if lvl in ("CMD", "COMMAND", "EXEC"):
            return [("$    ", "dollar"), (msg, "cmd_val")]
        if lvl == "ANNOUNCED":
            clean = msg.strip().strip('"')
            return [("...  ", "dots"), ("announced: ", "info"), (f'"{clean}"', "ok_msg")]
        return [("...  ", "dots"), (msg, "info")]

    def _write_line(self, parts, save_to_db=True, level="INFO", raw_text=""):
        if not self._alive or not self.log_text.winfo_exists():
            return

        self.log_text.configure(state="normal")
        for text, tag in parts:
            self.log_text.insert("end", fix_arabic(text), tag)
        self.log_text.insert("end", "\n")
        try:
            line_count = int(self.log_text.index("end-1c").split(".")[0])
            if line_count > 520:
                self.log_text.delete("1.0", f"{line_count - 480}.0")
        except Exception:
            pass
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

        if save_to_db:
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "level": level,
                "message": raw_text,
            }
            if self.app is not None and hasattr(self.app, "command_history"):
                self.app.command_history.append(entry)
            if callable(self.on_log_saved):
                try:
                    self.on_log_saved(entry)
                except Exception:
                    pass

    def log_info(self, message: str, save_to_db=True):
        """سطر رمادي يبدأ بـ ..."""
        self._write_line(
            [("...  ", "dots"), (message, "info")],
            save_to_db=save_to_db,
            level="INFO",
            raw_text=message,
        )

    def log_ok(self, message: str, save_to_db=True):
        """سطر أخضر يبدأ بـ OK"""
        self._write_line(
            [("OK   ", "ok_badge"), (message, "ok_msg")],
            save_to_db=save_to_db,
            level="OK",
            raw_text=message,
        )

    def log_heard(self, spoken_text: str, save_to_db=True):
        """سطر يوضح الجملة اللي GENO سمعها: heard : "..." """
        clean = spoken_text.strip().strip('"')
        self._write_line(
            [("     ", "dots"), ("heard : ", "heard_lbl"), (f'"{clean}"', "heard_val")],
            save_to_db=save_to_db,
            level="HEARD",
            raw_text=clean,
        )

    def log_cmd(self, shell_cmd: str, save_to_db=True):
        """سطر تنفيذ أمر النظام: $ command"""
        self._write_line(
            [("$    ", "dollar"), (shell_cmd, "cmd_val")],
            save_to_db=save_to_db,
            level="CMD",
            raw_text=shell_cmd,
        )

    def log_announced(self, response_text: str, save_to_db=True):
        """سطر الرد الصوتي: ... announced: "..." """
        clean = response_text.strip().strip('"')
        self._write_line(
            [("...  ", "dots"), ("announced: ", "info"), (f'"{clean}"', "ok_msg")],
            save_to_db=save_to_db,
            level="ANNOUNCED",
            raw_text=clean,
        )

    def log_error(self, error_message: str, save_to_db=True):
        """سطر أحمر يبدأ بـ ERR"""
        self._write_line(
            [("ERR  ", "err_badge"), (error_message, "err_msg")],
            save_to_db=save_to_db,
            level="ERR",
            raw_text=error_message,
        )

    def append_log(self, level: str, message: str, save_to_db=True):
        """دالة موحدة لأي موديول خارجي أو Database"""
        lvl = (level or "INFO").strip().upper()
        if lvl in ("OK", "SUCCESS"):
            self.log_ok(message, save_to_db=save_to_db)
        elif lvl in ("ERR", "ERROR", "FAIL", "FAILED"):
            self.log_error(message, save_to_db=save_to_db)
        elif lvl == "HEARD":
            self.log_heard(message, save_to_db=save_to_db)
        elif lvl in ("CMD", "COMMAND", "EXEC"):
            self.log_cmd(message, save_to_db=save_to_db)
        elif lvl == "ANNOUNCED":
            self.log_announced(message, save_to_db=save_to_db)
        else:
            self.log_info(message, save_to_db=save_to_db)

    def clear_logs(self):
        for job in self._stream_jobs:
            try:
                self.after_cancel(job)
            except Exception:
                pass
        self._stream_jobs.clear()

        if self.log_text.winfo_exists():
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.configure(state="disabled")

    def load_logs_from_db(self, records):
        """
        يستقبل قائمة سجلات ويعرضها دفعة واحدة بسرعة عالية بدون إعادة تفعيل الـ widget مع كل سطر:
        records = [{"level": "OK", "message": "..."}, ...]
        """
        if not self._alive or not self.log_text.winfo_exists():
            return
        for job in self._stream_jobs:
            try:
                self.after_cancel(job)
            except Exception:
                pass
        self._stream_jobs.clear()

        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        for rec in (records or [])[-300:]:
            if isinstance(rec, dict):
                parts = self._parts_for_level(rec.get("level", "INFO"), rec.get("message", ""))
                for text, tag in parts:
                    self.log_text.insert("end", fix_arabic(text), tag)
                self.log_text.insert("end", "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    # ==========================================================================
    #  4. INTEGRATION WITH home_page.py & LIVE SEQUENCE
    # ==========================================================================
    def _bind_to_app(self):
        """يربط دوال الـ Logs بـ app عشان home_page.py وأي ملف تاني يناديها مباشرة"""
        if self.app is None:
            return
        self.app.logs_page = self
        self.app.log_info = self.log_info
        self.app.log_ok = self.log_ok
        self.app.log_heard = self.log_heard
        self.app.log_cmd = self.log_cmd
        self.app.log_announced = self.log_announced
        self.app.log_error = self.log_error
        self.app.append_log = self.append_log

    def _on_first_show(self, _event=None):
        if not self._played_intro:
            self._played_intro = True
            if self.log_text.winfo_exists() and not self.log_text.get("1.0", "end").strip():
                self.log_info("Connected to GENO activity stream — waiting for commands...", save_to_db=False)

    def _play_initial_sequence(self):
        """يعرض نفس خطوات التشغيل الحية الموجودة في الفيديو"""
        steps = [
            (0,    lambda: self.log_info("GENO runtime 0.4.2 — linux x86_64", save_to_db=False)),
            (220,  lambda: self.log_ok("microphone ready: default input", save_to_db=False)),
            (450,  lambda: self.log_ok("speech model loaded (offline)", save_to_db=False)),
            (680,  lambda: self.log_ok("screen reader bridge connected (AT-SPI2)", save_to_db=False)),
            (900,  lambda: self.log_ok("Grok API key loaded", save_to_db=False)),
            (1120, lambda: self.log_ok("Grok API reachable (api.x.ai)", save_to_db=False)),
            (1360, lambda: self.log_info("waiting for voice commands…", save_to_db=False)),
            (1850, lambda: self.log_heard("Open Firefox", save_to_db=False)),
            (2150, lambda: self.log_ok("sending task to Grok API (grok-4)…", save_to_db=False)),
            (2480, lambda: self.log_ok("Grok understood: open_app(firefox)", save_to_db=False)),
            (2780, lambda: self.log_cmd("firefox --new-window", save_to_db=False)),
            (3080, lambda: self.log_ok("firefox launched (pid 4821)", save_to_db=False)),
            (3360, lambda: self.log_announced("Firefox is open", save_to_db=False)),
            (3900, lambda: self.log_heard("Summarize this page", save_to_db=False)),
            (4220, lambda: self.log_ok("sending task to Grok API (grok-4)…", save_to_db=False)),
            (4580, lambda: self.log_error("Grok API request failed: HTTP 503 service unavailable", save_to_db=False)),
            (4900, lambda: self.log_error("retry 1/1 failed: giving up", save_to_db=False)),
            (5220, lambda: self.log_announced("Sorry, I couldn't reach Grok", save_to_db=False)),
        ]
        for delay_ms, fn in steps:
            job = self.after(delay_ms, fn)
            self._stream_jobs.append(job)

    def destroy(self):
        self._alive = False
        for job in self._stream_jobs:
            try:
                self.after_cancel(job)
            except Exception:
                pass
        super().destroy()