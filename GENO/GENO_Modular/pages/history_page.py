import customtkinter as ctk
from .styles import PANEL, MUTED, TEXT

class HistoryPage(ctk.CTkFrame):
    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        content = ctk.CTkFrame(self, fg_color="transparent")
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
        if app.command_history:
            history_box.insert("end", "\n".join(app.command_history))
        else:
            history_box.insert("end", "No activity yet. Commands you run in GENO will appear here.")
        history_box.configure(state="disabled")
