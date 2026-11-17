import customtkinter as ctk
import tkinter as tk
import math
from .styles import BG, RED, MUTED

class HomePage(ctk.CTkFrame):
    """Home screen. The app object owns shared state and voice controls."""

    def __init__(self, parent, app):
        super().__init__(parent, fg_color="transparent")
        self.app = app
        self._build()
        self.app._update_listening_ui()
        self.app.animate_home_orb()

    def _build(self):
        app = self.app
        self.home_center = ctk.CTkFrame(self, fg_color="transparent")
        self.home_center.place(relx=0.5, rely=0.5, anchor="center")
        app.home_center = self.home_center

        app.orb_canvas = tk.Canvas(
            self.home_center, width=380, height=280,
            bg="#0B0B0D", highlightthickness=0, cursor="hand2"
        )
        app.orb_canvas.pack()
        app.orb_canvas.bind("<Button-1>", lambda _event: app.toggle_listening())

        app.status_tag = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 9, "bold"),
            text_color=RED
        )
        app.status_tag.pack(pady=(2, 4))

        app.main_title = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 30, "bold"),
            text_color="#FFFFFF"
        )
        app.main_title.pack(pady=(0, 4))

        app.sub_title = ctk.CTkLabel(
            self.home_center, text="", font=("Segoe UI", 12),
            text_color=MUTED
        )
        app.sub_title.pack(pady=(0, 26))

        suggestions_bar = ctk.CTkFrame(self.home_center, fg_color="transparent")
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
                command=lambda value=command: app.select_command(value)
            ).pack(side="left", padx=5)
