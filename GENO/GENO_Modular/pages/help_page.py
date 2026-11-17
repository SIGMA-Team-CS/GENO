import customtkinter as ctk
from .styles import MUTED, TEXT

class HelpPage(ctk.CTkFrame):
    def __init__(self, parent, app=None):
        super().__init__(parent, fg_color="transparent")
        ctk.CTkLabel(
            self, text="Help", font=("Arial", 30, "bold"), text_color=TEXT
        ).pack(anchor="w", padx=35, pady=(35, 5))
        ctk.CTkLabel(
            self, text="GENO help and guidance will appear here.",
            font=("Arial", 12), text_color=MUTED
        ).pack(anchor="w", padx=35)
