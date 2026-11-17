import customtkinter as ctk
from PIL import Image
from pathlib import Path
import os
import platform
import shutil
import subprocess
import tkinter as tk
import math

from GUI_Settings_V2 import create_settings_page


# ============================================================
# GENO - Persistent Layout + Dynamic Content Frame
# Sidebar, Header and Footer stay visible.
# Only the content_frame changes when navigating between pages.
# ============================================================

ASSET_DIR = Path(__file__).resolve().parent

BG = "#0D0D0F"
PANEL = "#121215"
BORDER = "#1C1C21"
RED = "#FF453A"
MUTED = "#6E6E77"
TEXT = "#FFFFFF"


class GenoApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("GENO - Voice Control OS")
        self.geometry("1020x660")
        self.minsize(900, 600)
        self.configure(fg_color="#0B0B0D")

        self.is_listening = True
        self.angle = 0.0
        self.pulse_phase = 0.0
        self._animation_job = None
        self.command_history = []
        self.page_name = "home"
        self.page_title = None
        self.page_subtitle = None

        self._load_icons()
        self._build_layout()
        self.show_page("home")

        self.bind("<space>", self._on_space)
        self._write_boot_log()

    # -------------------- SHARED LAYOUT --------------------

    def _load_icons(self):
        """Load the updated icon set from ./icons, with legacy JPEG fallback."""
        self.icons = {}
        icon_names = ("logo", "home", "history", "terminal", "help", "setting")
        self.icons["logo"] = self._load_safe_icon(ASSET_DIR / "icons" / "logo.png", (80, 80))
        for name in icon_names[1:]:
            icon = self._load_safe_icon(ASSET_DIR / "icons" / f"{name}.png", (20, 20))
            if icon is None:
                icon = self._load_safe_icon(ASSET_DIR / f"{name}.jpeg", (24, 24))
            self.icons[name] = icon
        self.icons["settings"] = self.icons.get("setting")

    @staticmethod
    def _load_safe_icon(path, size):
        try:
            if path.exists():
                image = Image.open(path)
                return ctk.CTkImage(light_image=image, dark_image=image, size=size)
        except Exception:
            pass
        return None

    def _build_layout(self):
        # Sidebar is created once and never replaced.
        self.sidebar = ctk.CTkFrame(
            self, width=68, corner_radius=0, fg_color="#0B0B0D"
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        logo = ctk.CTkLabel(
            self.sidebar, text="" if self.icons.get("logo") else "G",
            image=self.icons.get("logo"), font=("Segoe UI", 34, "bold"),
            text_color=TEXT
        )
        logo.pack(pady=(16, 22))

        ctk.CTkFrame(self.sidebar, height=1, fg_color="#18181C").pack(
            fill="x", pady=(0, 12)
        )

        self.nav_buttons = {}
        self.nav_indicators = {}
        self._add_nav_button("home", "Home", "⌂", side="top", pady=5)
        self._add_nav_button("history", "History", "⟲", side="top", pady=5)
        self._add_nav_button("terminal", "Terminal", "▣", side="top", pady=5)
        self._add_nav_button("settings", "Settings", "⚙", side="bottom", pady=12)
        self._add_nav_button("help", "Help", "?", side="bottom", pady=4)

        # Right side holds persistent header, dynamic content and footer.
        self.main_area = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.main_area.pack(side="left", fill="both", expand=True)

        self.header = ctk.CTkFrame(
            self.main_area, height=70, corner_radius=0, fg_color=BG,
            border_width=1, border_color=BORDER
        )
        self.header.pack(side="top", fill="x")
        self.header.pack_propagate(False)

        welcome_box = ctk.CTkFrame(self.header, fg_color="transparent")
        welcome_box.pack(side="left", padx=28, pady=12)

        ctk.CTkLabel(
            welcome_box, text="VOICE CONTROL",
            font=("Segoe UI", 9, "bold"), text_color="#52525B"
        ).pack(anchor="w")

        greeting_row = ctk.CTkFrame(welcome_box, fg_color="transparent")
        greeting_row.pack(anchor="w")
        ctk.CTkLabel(
            greeting_row, text="Welcome Aboard",
            font=("Segoe UI", 15), text_color="#A1A1AA"
        ).pack(side="left")

        self.user_input = ctk.CTkEntry(
            greeting_row, font=("Segoe UI", 15), text_color="#A1A1AA",
            fg_color="transparent", border_width=0, width=150, height=28
        )
        self.user_input.pack(side="left")
        self.user_input.insert(0, "Visionary")
        self.user_input.bind("<FocusIn>", self._on_name_focus)
        self.user_input.bind("<KeyPress>", self._on_name_type)
        self.user_input.bind("<FocusOut>", self._on_name_leave)

        self.lang_button = ctk.CTkButton(
            self.header, text="AR", width=32, height=30,
            corner_radius=6, fg_color="#F4F4F5", text_color="#09090B",
            hover_color="#E4E4E7", font=("Segoe UI", 10, "bold")
        )
        self.lang_button.pack(side="right", padx=(8, 28))

        self.linux_badge = ctk.CTkFrame(
            self.header, fg_color="#111315", corner_radius=14,
            border_width=1, border_color="#1F2421", height=28
        )
        self.linux_badge.pack(side="right", padx=6)
        self.linux_dot = ctk.CTkLabel(
            self.linux_badge, text="●", font=("Segoe UI", 10),
            text_color=RED
        )
        self.linux_dot.pack(side="left", padx=(10, 4), pady=2)
        self.linux_text = ctk.CTkLabel(
            self.linux_badge, text=f"Recording on {platform.system()}",
            font=("Segoe UI", 11), text_color="#A1A1AA"
        )
        self.linux_text.pack(side="left", padx=(0, 10), pady=2)

        # This is the ONLY area cleared and rebuilt during navigation.
        self.content_frame = ctk.CTkFrame(
            self.main_area, fg_color=BG, corner_radius=0
        )
        self.content_frame.pack(fill="both", expand=True)

        self.footer = ctk.CTkFrame(
            self.main_area, height=45, corner_radius=0, fg_color=BG,
            border_width=1, border_color=BORDER
        )
        self.footer.pack(side="bottom", fill="x")
        self.footer.pack_propagate(False)

        ctk.CTkLabel(
            self.footer, text=" Space ", font=("Consolas", 11),
            fg_color=BORDER, text_color="#A1A1AA", corner_radius=4
        ).pack(side="left", padx=(25, 8), pady=10)
        ctk.CTkLabel(
            self.footer, text="Start or pause",
            font=("Arial", 11), text_color="#52525B"
        ).pack(side="left")
        ctk.CTkLabel(
            self.footer, text="🔒  Voice stays on this device",
            font=("Arial", 11), text_color="#52525B"
        ).pack(side="right", padx=25)

    def _add_nav_button(self, name, tooltip, fallback, side="top", pady=5):
        item_box = ctk.CTkFrame(
            self.sidebar, fg_color="transparent", width=68, height=44
        )
        item_box.pack(side=side, pady=pady)
        item_box.pack_propagate(False)

        indicator = ctk.CTkFrame(
            item_box, width=3, height=20, fg_color="transparent",
            corner_radius=2
        )
        indicator.place(x=0, rely=0.5, anchor="w")

        button = ctk.CTkButton(
            item_box,
            text="" if self.icons.get(name) else fallback,
            image=self.icons.get(name),
            font=("Segoe UI", 16), width=40, height=40,
            corner_radius=10, fg_color="transparent",
            text_color=MUTED, hover_color="#16161A",
            command=lambda page=name: self.show_page(page)
        )
        button.place(relx=0.5, rely=0.5, anchor="center")
        self.nav_buttons[name] = button
        self.nav_indicators[name] = indicator

    def _clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    def show_page(self, page_name):
        self.page_name = page_name
        self._clear_content()

        for name, button in self.nav_buttons.items():
            active = name == page_name
            button.configure(
                fg_color="#1A1A1F" if active else "transparent",
                text_color="#FFFFFF" if active else MUTED
            )
            self.nav_indicators[name].configure(
                fg_color=RED if active else "transparent"
            )

        if page_name == "home":
            self.build_home_page()
        elif page_name == "history":
            self.build_history_page()
        elif page_name == "terminal":
            self.build_terminal_page()
        elif page_name == "settings":
            settings_page = create_settings_page(
                self.content_frame,
                on_theme_change=self.on_theme_change
            )
            settings_page.pack(fill="both", expand=True)
        elif page_name == "help":
            self.build_simple_page(
                "Help", "GENO help and guidance will appear here."
            )

    # -------------------- HOME PAGE --------------------

    def build_home_page(self):
        # The new Home screen is rendered only inside the replaceable content frame.
        self.home_center = ctk.CTkFrame(
            self.content_frame, fg_color="transparent"
        )
        self.home_center.place(relx=0.5, rely=0.5, anchor="center")

        self.orb_canvas = tk.Canvas(
            self.home_center, width=380, height=280,
            bg="#0B0B0D", highlightthickness=0, cursor="hand2"
        )
        self.orb_canvas.pack()
        self.orb_canvas.bind(
            "<Button-1>", lambda _event: self.toggle_listening()
        )

        self.status_tag = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 9, "bold"),
            text_color=RED
        )
        self.status_tag.pack(pady=(2, 4))

        self.main_title = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 30, "bold"),
            text_color="#FFFFFF"
        )
        self.main_title.pack(pady=(0, 4))

        self.sub_title = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 12),
            text_color=MUTED
        )
        self.sub_title.pack(pady=(0, 26))

        suggestions_bar = ctk.CTkFrame(
            self.home_center, fg_color="transparent"
        )
        suggestions_bar.pack(pady=4)

        ctk.CTkLabel(
            suggestions_bar, text="TRY SAYING",
            font=("Segoe UI", 9, "bold"), text_color="#52525B"
        ).pack(side="left", padx=(0, 12))

        for command in ('"Open Firefox"', '"Read this screen"', '"What time is it?"'):
            ctk.CTkButton(
                suggestions_bar, text=command, font=("Segoe UI", 11),
                height=30, corner_radius=15, fg_color="#111114",
                hover_color="#1A1A1F", border_width=1,
                border_color="#232329", text_color="#A1A1AA",
                command=lambda value=command: self.select_command(value)
            ).pack(side="left", padx=5)

        self._update_listening_ui()
        self.animate_home_orb()

    def _update_listening_ui(self):
        if not hasattr(self, "status_tag") or not self.status_tag.winfo_exists():
            return

        if self.is_listening:
            self.status_tag.configure(
                text="●   L I S T E N I N G   N O W", text_color=RED
            )
            self.main_title.configure(text="I'm listening")
            self.sub_title.configure(
                text="Speak naturally. GENO will turn your words into action."
            )
            self.linux_dot.configure(text_color=RED)
            self.linux_text.configure(
                text=f"Recording on {platform.system()}"
            )
        else:
            self.status_tag.configure(
                text="●   V O I C E   I N P U T   P A U S E D",
                text_color="#6E6E77"
            )
            self.main_title.configure(text="Listening paused")
            self.sub_title.configure(
                text="Press the center button when you're ready."
            )
            self.linux_dot.configure(text_color="#10B981")
            self.linux_text.configure(text=f"Ready on {platform.system()}")

    def animate_home_orb(self):
        # Stop drawing when Home is not visible; a fresh Home visit starts a new loop.
        if self.page_name != "home" or not hasattr(self, "orb_canvas"):
            self._animation_job = None
            return
        if not self.orb_canvas.winfo_exists():
            self._animation_job = None
            return

        canvas = self.orb_canvas
        canvas.delete("all")
        cx, cy = 190, 145

        if self.is_listening:
            self.angle += 0.03
            self.pulse_phase += 0.12
            pulse = math.sin(self.pulse_phase) * 4.5
            outer_fill, outer_border = "#130D10", "#281519"
            mid_fill, mid_border = "#1C1014", "#421B21"
            core_fill, core_outline = "#FF4B3E", "#FF6B5E"
            brain_stroke, wave_color, action_color = "#3A0D0B", "#1F0706", "#B93832"
        else:
            pulse = 0
            outer_fill, outer_border = "#0E0E11", "#19191E"
            mid_fill, mid_border = "#121216", "#222229"
            core_fill, core_outline = "#1C1C21", "#2C2C35"
            brain_stroke, wave_color, action_color = "#71717A", "#A1A1AA", "#52525B"

        r_outer = 112 + pulse
        canvas.create_oval(
            cx-r_outer, cy-r_outer, cx+r_outer, cy+r_outer,
            fill=outer_fill, outline=outer_border, width=1
        )
        r_mid = 86 + pulse * 0.65
        canvas.create_oval(
            cx-r_mid, cy-r_mid, cx+r_mid, cy+r_mid,
            fill=mid_fill, outline=mid_border, width=1
        )

        canvas.create_text(
            cx-78, cy-88, text="MIND", fill="#52525B",
            font=("Segoe UI", 8, "bold")
        )
        canvas.create_text(
            cx+105, cy-42, text="VOICE", fill="#52525B",
            font=("Segoe UI", 8, "bold")
        )
        canvas.create_text(
            cx+82, cy+88, text="ACTION", fill=action_color,
            font=("Segoe UI", 8, "bold")
        )

        d1x = cx + r_outer * math.cos(self.angle)
        d1y = cy + r_outer * math.sin(self.angle)
        dot_color = RED if self.is_listening else "#52525B"
        canvas.create_oval(
            d1x-3, d1y-3, d1x+3, d1y+3, fill=dot_color, outline=""
        )
        d2x = cx + r_mid * math.cos(-self.angle * 0.75 + 2.2)
        d2y = cy + r_mid * math.sin(-self.angle * 0.75 + 2.2)
        canvas.create_oval(
            d2x-2.5, d2y-2.5, d2x+2.5, d2y+2.5,
            fill="#71717A" if self.is_listening else "#3F3F46",
            outline=""
        )

        r_core = 52 + pulse * 0.2
        canvas.create_oval(
            cx-r_core, cy-r_core, cx+r_core, cy+r_core,
            fill=core_fill, outline=core_outline, width=1.5
        )
        bumps = [
            (cx-17, cy-11, 12), (cx-22, cy, 12),
            (cx-17, cy+11, 12), (cx-8, cy-15, 11),
            (cx-8, cy+14, 11), (cx+17, cy-11, 12),
            (cx+22, cy, 12), (cx+17, cy+11, 12),
            (cx+8, cy-15, 11), (cx+8, cy+14, 11)
        ]
        for bx, by, radius in bumps:
            canvas.create_oval(
                bx-radius, by-radius, bx+radius, by+radius,
                fill=core_fill, outline=brain_stroke, width=1.6
            )
        for bx, by, radius in bumps:
            inner = radius - 1.6
            canvas.create_oval(
                bx-inner, by-inner, bx+inner, by+inner,
                fill=core_fill, outline=""
            )

        bars_x = [-12, -6, 0, 6, 12]
        base_heights = [3.5, 8.5, 13.5, 8.5, 3.5]
        for index, dx in enumerate(bars_x):
            height = (
                max(2, base_heights[index] +
                    math.sin(self.pulse_phase * 1.7 + index) * 3.2)
                if self.is_listening else base_heights[index] * 0.55
            )
            canvas.create_line(
                cx+dx, cy-height, cx+dx, cy+height,
                fill=wave_color, width=2.4, capstyle="round"
            )

        self._animation_job = self.after(30, self.animate_home_orb)

    def toggle_listening(self):
        self.is_listening = not self.is_listening
        self._update_listening_ui()

    def select_command(self, command_text):
        self.is_listening = False
        self._update_listening_ui()
        self.main_title.configure(text=command_text)
        self.sub_title.configure(
            text="Press the center button when you're ready."
        )

    def _on_name_focus(self, _event):
        if self.user_input.get() == "Visionary":
            self.user_input.delete(0, "end")
            self.user_input.insert(0, "Enter your name...")
            self.user_input.configure(text_color="#8E8E98")
            self.user_input.icursor(0)

    def _on_name_type(self, event):
        if self.user_input.get() == "Enter your name..." and event.char:
            self.user_input.delete(0, "end")
            self.user_input.configure(text_color="#F5F5F7")

    def _on_name_leave(self, _event):
        if self.user_input.get() == "":
            self.user_input.insert(0, "Enter your name...")
            self.user_input.configure(text_color="#8E8E98")

    # -------------------- HISTORY PAGE --------------------

    def build_history_page(self):
        content = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=35, pady=25)

        ctk.CTkLabel(
            content, text="ACTIVITY", font=("Arial", 10, "bold"),
            text_color=MUTED
        ).pack(anchor="w")
        ctk.CTkLabel(
            content, text="History", font=("Arial", 30, "bold"),
            text_color=TEXT
        ).pack(anchor="w", pady=(5, 0))
        ctk.CTkLabel(
            content, text="Your recent GENO commands and actions.",
            font=("Arial", 12), text_color=MUTED
        ).pack(anchor="w", pady=(2, 14))

        history_box = ctk.CTkTextbox(
            content, fg_color=PANEL, border_width=1,
            border_color="#27272A", font=("Consolas", 12),
            text_color=TEXT, corner_radius=14
        )
        history_box.pack(fill="both", expand=True)
        if self.command_history:
            history_box.insert("end", "\n".join(self.command_history))
        else:
            history_box.insert("end", "No activity yet. Commands you run in GENO will appear here.")
        history_box.configure(state="disabled")

    # -------------------- TERMINAL PAGE --------------------

    def build_terminal_page(self):
        content = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=35, pady=22)

        ctk.CTkLabel(
            content, text="ACTIVITY", font=("Arial", 10, "bold"),
            text_color=MUTED
        ).pack(anchor="w")
        ctk.CTkLabel(
            content, text="Terminal", font=("Arial", 30, "bold"),
            text_color=TEXT
        ).pack(anchor="w", pady=(5, 0))
        ctk.CTkLabel(
            content,
            text="Watch GENO start apps in real time, or type a command yourself.",
            font=("Arial", 12), text_color=MUTED
        ).pack(anchor="w", pady=(2, 12))

        chips = ctk.CTkFrame(content, fg_color="transparent")
        chips.pack(anchor="w", pady=(0, 12))
        for command in ("open firefox", "open terminal", "open files"):
            ctk.CTkButton(
                chips, text=command, height=32, corner_radius=16,
                fg_color="transparent", hover_color=BORDER,
                border_width=1, border_color="#27272A",
                text_color="#A1A1AA",
                command=lambda value=command: self.run_command(value)
            ).pack(side="left", padx=(0, 8))

        card = ctk.CTkFrame(
            content, fg_color=PANEL, corner_radius=14,
            border_width=1, border_color="#27272A"
        )
        card.pack(fill="both", expand=True)

        bar = ctk.CTkFrame(card, fg_color="transparent", height=30)
        bar.pack(fill="x", padx=14, pady=(5, 0))
        for color in (RED, "#3A3A3A", "#3A3A3A"):
            ctk.CTkLabel(
                bar, text="●", font=("Arial", 11), text_color=color
            ).pack(side="left", padx=(0, 5))
        ctk.CTkLabel(
            bar, text="geno — session", font=("Consolas", 11),
            text_color=MUTED
        ).pack(side="left", padx=(8, 0))
        ctk.CTkFrame(card, height=1, fg_color="#27272A").pack(fill="x")

        self.terminal_log_box = ctk.CTkTextbox(
            card, fg_color="transparent", border_width=0, wrap="word",
            font=("Consolas", 12), text_color=TEXT
        )
        self.terminal_log_box.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        for tag, color in (
            ("ok", RED), ("dim", "#4A4A4A"), ("muted", "#8A8A8A"),
            ("text", "#F4F1EA"), ("err", "#FF8A8A")
        ):
            self.terminal_log_box.tag_config(tag, foreground=color)
        self.terminal_log_box.configure(state="disabled")

        prompt = ctk.CTkFrame(card, fg_color="transparent")
        prompt.pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkLabel(
            prompt, text="geno ›", font=("Consolas", 12, "bold"),
            text_color=RED
        ).pack(side="left", padx=(5, 8))
        self.terminal_entry = ctk.CTkEntry(
            prompt, placeholder_text="open firefox", fg_color="transparent",
            border_width=0, font=("Consolas", 12), text_color="#F4F1EA",
            placeholder_text_color="#4A4A4A"
        )
        self.terminal_entry.pack(side="left", fill="x", expand=True)
        self.terminal_entry.bind("<Return>", self.submit_terminal_command)

        self._write_boot_log()

    def terminal_log(self, prefix, message, prefix_tag="dim", text_tag="muted"):
        self.command_history.append(f"{prefix} {message}")
        if self.page_name != "terminal":
            return
        if not hasattr(self, "terminal_log_box") or not self.terminal_log_box.winfo_exists():
            return
        self.terminal_log_box.configure(state="normal")
        self.terminal_log_box.insert("end", f"{prefix:<3}", prefix_tag)
        self.terminal_log_box.insert("end", f"{message}\n", text_tag)
        self.terminal_log_box.configure(state="disabled")
        self.terminal_log_box.see("end")

    def _write_boot_log(self):
        if self.page_name == "terminal":
            steps = [
                ("··", f"GENO runtime — {platform.system()} {platform.machine()}", "dim", "muted"),
                ("OK", "terminal ready", "ok", "text"),
                ("··", "waiting for commands…", "dim", "muted"),
            ]
            for prefix, message, ptag, ttag in steps:
                self.terminal_log(prefix, message, ptag, ttag)

    def run_command(self, raw):
        self.terminal_log("›", raw, "ok", "text")
        words = raw.strip().lower().split()
        if len(words) < 2 or words[0] != "open":
            self.terminal_log("!!", "unknown command. try: open firefox", "err", "err")
            return

        target = " ".join(words[1:])
        if target == "files":
            try:
                if platform.system() == "Windows":
                    os.startfile(os.path.expanduser("~"))
                else:
                    subprocess.Popen(["xdg-open", os.path.expanduser("~")])
                self.terminal_log("OK", "opened files", "ok", "text")
            except OSError as error:
                self.terminal_log("!!", f"failed to open files: {error}", "err", "err")
            return

        candidates = {
            "firefox": ["firefox", "firefox.exe"],
            "terminal": [
                "wt.exe", "powershell.exe", "x-terminal-emulator",
                "gnome-terminal", "konsole", "xfce4-terminal", "xterm"
            ],
        }
        for executable in candidates.get(target, [words[1]]):
            executable_path = shutil.which(executable)
            if executable_path:
                try:
                    subprocess.Popen(
                        [executable_path],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=(platform.system() != "Windows")
                    )
                    self.terminal_log("OK", f"launched {target}", "ok", "text")
                except OSError as error:
                    self.terminal_log("!!", f"failed to start {target}: {error}", "err", "err")
                return
        self.terminal_log("!!", f"{target} not found on this system", "err", "err")

    def submit_terminal_command(self, _event=None):
        command = self.terminal_entry.get().strip()
        self.terminal_entry.delete(0, "end")
        if command:
            self.run_command(command)
        return "break"

    # -------------------- OTHER / KEYBOARD --------------------

    def on_theme_change(self, mode):
        """Keep the persistent application layout in sync with Settings theme."""
        if mode == "Light":
            app_bg, border = "#F4F4F5", "#E4E4E7"
        else:
            app_bg, border = BG, BORDER

        self.configure(fg_color=app_bg)
        self.sidebar.configure(fg_color=app_bg, border_color=border)
        self.main_area.configure(fg_color=app_bg)
        self.header.configure(fg_color=app_bg, border_color=border)
        self.content_frame.configure(fg_color=app_bg)
        self.footer.configure(fg_color=app_bg, border_color=border)

    def build_simple_page(self, title, subtitle):
        ctk.CTkLabel(
            self.content_frame, text=title,
            font=("Arial", 30, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=35, pady=(35, 5))
        ctk.CTkLabel(
            self.content_frame, text=subtitle,
            font=("Arial", 12), text_color=MUTED
        ).pack(anchor="w", padx=35)

    def _on_space(self, event):
        if isinstance(self.focus_get(), (tk.Entry, tk.Text, ctk.CTkEntry, ctk.CTkTextbox)):
            return
        if self.page_name == "home":
            self.toggle_listening()


if __name__ == "__main__":
    app = GenoApp()
    app.mainloop()
