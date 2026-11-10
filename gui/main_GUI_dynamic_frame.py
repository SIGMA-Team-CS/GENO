import customtkinter as ctk
from PIL import Image
from pathlib import Path
import os
import platform
import shutil
import subprocess
import tkinter as tk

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
        self.geometry("950x620")
        self.minsize(780, 520)
        self.configure(fg_color=BG)

        self.is_listening = True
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
        self.icons = {}
        for name in ("home", "history", "terminal"):
            path = ASSET_DIR / f"{name}.jpeg"
            if path.exists():
                try:
                    image = Image.open(path)
                    self.icons[name] = ctk.CTkImage(
                        light_image=image, dark_image=image, size=(24, 24)
                    )
                except Exception:
                    self.icons[name] = None
            else:
                self.icons[name] = None

    def _build_layout(self):
        # Sidebar is created once and never replaced.
        self.sidebar = ctk.CTkFrame(
            self, width=82, corner_radius=0, fg_color=BG,
            border_width=2, border_color=BORDER
        )
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        ctk.CTkLabel(
            self.sidebar, text="G", font=("Segoe UI", 48, "bold"),
            text_color=TEXT
        ).pack(pady=(16, 24))

        self.nav_buttons = {}
        self._add_nav_button("home", "Home", "⌂")
        self._add_nav_button("history", "History", "◷")
        self._add_nav_button("terminal", "Terminal", ">_")

        ctk.CTkButton(
            self.sidebar, text="⚙", width=42, height=42,
            corner_radius=10, fg_color="transparent",
            text_color=MUTED, hover_color=BORDER,
            command=lambda: self.show_page("settings")
        ).pack(side="bottom", pady=12)

        ctk.CTkButton(
            self.sidebar, text="?", width=42, height=42,
            corner_radius=10, fg_color="transparent",
            text_color=MUTED, hover_color=BORDER
        ).pack(side="bottom", pady=4)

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
        welcome_box.pack(side="left", padx=25, pady=12)
        ctk.CTkLabel(
            welcome_box, text="VOICE CONTROL",
            font=("Arial", 10, "bold"), text_color=MUTED
        ).pack(anchor="w")
        ctk.CTkLabel(
            welcome_box, text="Welcome Abo Gaber",
            font=("Arial", 16, "bold"), text_color=TEXT
        ).pack(anchor="w")

        ctk.CTkButton(
            self.header, text="AR", width=35, height=35,
            corner_radius=6, fg_color="#E4E4E7", text_color=BG,
            hover_color="#D4D4D8", font=("Arial", 11, "bold")
        ).pack(side="right", padx=(10, 25))

        ctk.CTkLabel(
            self.header, text="●  Ready on " + platform.system(),
            font=("Arial", 12), text_color="#A34709"
        ).pack(side="right", padx=10)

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

    def _add_nav_button(self, name, tooltip, fallback):
        button = ctk.CTkButton(
            self.sidebar,
            text="" if self.icons.get(name) else fallback,
            image=self.icons.get(name),
            width=42, height=42, corner_radius=10,
            fg_color="transparent", text_color=MUTED,
            hover_color=BORDER,
            command=lambda page=name: self.show_page(page)
        )
        button.pack(pady=6)
        self.nav_buttons[name] = button

    def _clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    def show_page(self, page_name):
        self.page_name = page_name
        self._clear_content()

        for name, button in self.nav_buttons.items():
            button.configure(
                fg_color=BORDER if name == page_name else "transparent"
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

    # -------------------- HOME PAGE --------------------

    def build_home_page(self):
        self.outer_ring = ctk.CTkFrame(
            self.content_frame, width=180, height=180,
            corner_radius=90, fg_color="#1A1114",
            border_width=2, border_color="#3A1A20"
        )
        self.outer_ring.pack(pady=(48, 18))
        self.outer_ring.pack_propagate(False)

        self.core_btn = ctk.CTkButton(
            self.outer_ring, text="🧠", font=("Arial", 38),
            width=120, height=120, corner_radius=60,
            fg_color=RED, hover_color="#E0352B",
            border_width=2, border_color="#FF695E",
            command=self.toggle_listening
        )
        self.core_btn.pack(expand=True)

        self.status_tag = ctk.CTkLabel(
            self.content_frame, text="", font=("Arial", 10, "bold"),
            text_color=RED
        )
        self.status_tag.pack(pady=(5, 2))

        self.main_title = ctk.CTkLabel(
            self.content_frame, text="", font=("Arial", 28, "bold"),
            text_color=TEXT
        )
        self.main_title.pack(pady=4)

        self.sub_title = ctk.CTkLabel(
            self.content_frame, text="", font=("Arial", 12),
            text_color=MUTED
        )
        self.sub_title.pack(pady=(2, 22))

        suggestions = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        suggestions.pack(pady=5)
        ctk.CTkLabel(
            suggestions, text="TRY SAYING", font=("Arial", 10, "bold"),
            text_color="#52525B"
        ).pack(side="left", padx=(0, 10))

        for label in ('"Open Firefox"', '"Read this screen"', '"What time is it?"'):
            ctk.CTkButton(
                suggestions, text=label, font=("Arial", 11), height=32,
                corner_radius=16, fg_color=PANEL, hover_color=BORDER,
                border_width=1, border_color="#27272A",
                text_color="#A1A1AA",
                command=lambda value=label: self.select_command(value)
            ).pack(side="left", padx=5)

        self._update_listening_ui()

    def _update_listening_ui(self):
        if not hasattr(self, "outer_ring") or not self.outer_ring.winfo_exists():
            return
        if self.is_listening:
            self.outer_ring.configure(fg_color="#1A1114", border_color="#3A1A20")
            self.core_btn.configure(
                fg_color=RED, hover_color="#E0352B", border_color="#FF695E"
            )
            self.status_tag.configure(
                text="●   L I S T E N I N G   N O W", text_color=RED
            )
            self.main_title.configure(text="I'm listening")
            self.sub_title.configure(
                text="Speak naturally. GENO will turn your words into action."
            )
        else:
            self.outer_ring.configure(fg_color="#111114", border_color="#1E1E24")
            self.core_btn.configure(
                fg_color="#1C1C21", hover_color="#27272A", border_color="#2E2E36"
            )
            self.status_tag.configure(
                text="●   V O I C E   I N P U T   P A U S E D",
                text_color=MUTED
            )
            self.main_title.configure(text="Listening paused")
            self.sub_title.configure(
                text="Press the center button when you're ready."
            )

    def toggle_listening(self):
        self.is_listening = not self.is_listening
        self._update_listening_ui()

    def select_command(self, command_text):
        self.is_listening = False
        self._update_listening_ui()
        self.main_title.configure(text=command_text)
        self.sub_title.configure(text="Press the center button when you're ready.")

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
