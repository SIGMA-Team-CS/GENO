import customtkinter as ctk
from .styles import PANEL, BORDER, RED, MUTED, TEXT

class TerminalPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        content = ctk.CTkFrame(self, fg_color="transparent")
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
                command=lambda value=command: app.run_command(value)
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

        app.terminal_log_box = ctk.CTkTextbox(
            card, fg_color="transparent", border_width=0, wrap="word",
            font=("Consolas", 12), text_color=TEXT
        )
        app.terminal_log_box.pack(fill="both", expand=True, padx=14, pady=(8, 0))
        for tag, color in (
            ("ok", RED), ("dim", "#4A4A4A"), ("muted", "#8A8A8A"),
            ("text", "#F4F1EA"), ("err", "#FF8A8A")
        ):
            app.terminal_log_box.tag_config(tag, foreground=color)
        app.terminal_log_box.configure(state="disabled")

        prompt = ctk.CTkFrame(card, fg_color="transparent")
        prompt.pack(fill="x", padx=14, pady=(0, 10))
        ctk.CTkLabel(
            prompt, text="geno ›", font=("Consolas", 12, "bold"),
            text_color=RED
        ).pack(side="left", padx=(5, 8))
        app.terminal_entry = ctk.CTkEntry(
            prompt, placeholder_text="open firefox", fg_color="transparent",
            border_width=0, font=("Consolas", 12), text_color="#F4F1EA",
            placeholder_text_color="#4A4A4A"
        )
        app.terminal_entry.pack(side="left", fill="x", expand=True)
        app.terminal_entry.bind("<Return>", app.submit_terminal_command)
        app._write_boot_log()
