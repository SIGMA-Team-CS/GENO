import platform
import customtkinter as ctk

try:
    from database import DatabaseManager, UserPreferenceManager
    DB_AVAILABLE = DatabaseManager.is_connected()
except Exception:
    DB_AVAILABLE = False


class HelpPage(ctk.CTkScrollableFrame):
    """
    صفحة المعلومات والمساعدة (Information / Help Page)
    - متجاوبة تلقائياً مع تغيير حجم الشاشة وتكبير الخطوط.
    - تعرض باقة الاشتراك الحالية ديناميكياً (GENO Free / Pro / Plus).
    - تعرض إصدار البرنامج ونظام التشغيل ومعمارية المعالج تلقائياً حسب الجهاز الحالي.
    """

    APP_VERSION = "0.4.2"

    # =========================================================================
    # لوحة التحكم في الخطوط والأحجام والألوان (عدّل أي مقاس أو خط من هنا مباشرة)
    # =========================================================================
    FONT_FAMILY = "Inter"
    MONO_FAMILY = "JetBrains Mono"

    STYLE = {
        # الخطوط والأحجام (نوع الخط, الحجم, السمك)
        "page_title_font":      (FONT_FAMILY, 28, "bold"),    # كلمة Information
        "page_subtitle_font":   (FONT_FAMILY, 13),            # Your mind. Your voice. Your world.
        "badge_font":           (FONT_FAMILY, 12, "bold"),    # GENO Free
        "section_title_font":   (FONT_FAMILY, 12, "bold"),    # WHAT IS GENO / TRY SAYING / KEYBOARD / PRIVACY
        "body_font":            (FONT_FAMILY, 14),            # نص الوصف جوه الكروت
        "version_font":         (FONT_FAMILY, 13),            # Version 0.4.2 · Linux x86_64
        "command_title_font":   (FONT_FAMILY, 14, "bold"),    # “Open Firefox”
        "command_desc_font":    (FONT_FAMILY, 13),            # Launch an app by name
        "shortcut_label_font":  (FONT_FAMILY, 14, "bold"),    # Start or pause listening
        "keycap_font":          (MONO_FAMILY, 12),            # Space / Tab / Enter

        # الألوان
        "bg_page":              "#0B0B0D",
        "bg_card":              "#121215",
        "border_card":          "#1F1F26",
        "divider_color":        "#1E1E24",
        "accent_red":           "#E5484D",
        "text_primary":         "#F4F4F6",
        "text_secondary":       "#9E9EA9",
        "text_muted":           "#72727D",
        "keycap_bg":            "#18181D",
        "keycap_border":        "#2B2B34",

        # المقاسات والمسافات
        "card_radius":          16,
        "card_padding_x":       22,
        "card_padding_y":       20,
    }

    def __init__(self, master, **kwargs):
        super().__init__(
            master,
            fg_color=self.STYLE["bg_page"],
            corner_radius=0,
            scrollbar_button_color="#1E1E24",
            scrollbar_button_hover_color="#2C2C35",
            **kwargs
        )

        self._current_layout_mode = None

        # =====================================================================
        # 1. الهيدر العلوي (Information + Dynamic Plan Badge)
        # =====================================================================
        top_header = ctk.CTkFrame(self, fg_color="transparent")
        top_header.pack(fill="x", padx=36, pady=(28, 24))

        title_col = ctk.CTkFrame(top_header, fg_color="transparent")
        title_col.pack(side="left")

        ctk.CTkFrame(
            title_col,
            width=44,
            height=2,
            fg_color="#5A5A64",
            corner_radius=0,
        ).pack(anchor="w", pady=(0, 6))
        
        ctk.CTkLabel(
            title_col,
            text="A B O U T",
            font=(self.FONT_FAMILY, 9, "bold"),
            text_color=self.STYLE["text_muted"],
        ).pack(anchor="w", pady=(0, 2))

        ctk.CTkLabel(
            title_col,
            text="Information",
            font=self.STYLE["page_title_font"],
            text_color=self.STYLE["text_primary"]
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_col,
            text="Your mind. Your voice. Your world.",
            font=self.STYLE["page_subtitle_font"],
            text_color=self.STYLE["text_secondary"]
        ).pack(anchor="w", pady=(4, 0))

        # شارة الاشتراك الديناميكية على اليمين
        self.plan_badge = ctk.CTkFrame(
            top_header,
            fg_color="#141418",
            corner_radius=16,
            border_width=1,
            border_color="#282830"
        )
        self.plan_badge.pack(side="right", anchor="n", pady=8)

        self.plan_label = ctk.CTkLabel(
            self.plan_badge,
            text="GENO Free",
            font=self.STYLE["badge_font"],
            text_color="#E4E4E7"
        )
        self.plan_label.pack(padx=16, pady=6)

        self.refresh_subscription_badge()

        # =====================================================================
        # 2. شبكة الكروت المتجاوبة (3 أعمدة في الشاشة الكاملة، وعمود واحد في الضيقة)
        # =====================================================================
        cards_grid = ctk.CTkFrame(self, fg_color="transparent")
        cards_grid.pack(fill="both", expand=True, padx=36, pady=(0, 36))

        px = self.STYLE["card_padding_x"]
        py = self.STYLE["card_padding_y"]

        # ---------------------------------------------------------------------
        # العمود الشمال: كارت WHAT IS GENO + كارت PRIVACY تحته
        # ---------------------------------------------------------------------
        left_col = ctk.CTkFrame(cards_grid, fg_color="transparent")

        # كارت WHAT IS GENO
        about_card = self._create_card(left_col)
        about_card.pack(fill="x", pady=(0, 18))

        self._create_section_title(about_card, "WHAT IS GENO")

        self.about_desc_label = ctk.CTkLabel(
            about_card,
            text=(
                "GENO is a voice-controlled accessibility assistant for blind users on Linux. "
                "Speak naturally and it opens apps, reads the screen, and tells you what happened."
            ),
            font=self.STYLE["body_font"],
            text_color=self.STYLE["text_secondary"],
            justify="left",
            wraplength=265
        )
        self.about_desc_label.pack(anchor="w", padx=px, pady=(12, 16))

        self.system_info_label = ctk.CTkLabel(
            about_card,
            text=self._get_runtime_env_text(),
            font=self.STYLE["version_font"],
            text_color=self.STYLE["text_muted"]
        )
        self.system_info_label.pack(anchor="w", padx=px, pady=(0, py))

        # كارت PRIVACY
        privacy_card = self._create_card(left_col)
        privacy_card.pack(fill="x")

        self._create_section_title(privacy_card, "PRIVACY")

        self.privacy_desc_label = ctk.CTkLabel(
            privacy_card,
            text="Voice is processed on this device. Audio is never uploaded when offline mode is on.",
            font=self.STYLE["body_font"],
            text_color=self.STYLE["text_secondary"],
            justify="left",
            wraplength=265
        )
        self.privacy_desc_label.pack(anchor="w", padx=px, pady=(12, py))

        # ---------------------------------------------------------------------
        # العمود الوسط: كارت TRY SAYING
        # ---------------------------------------------------------------------
        mid_col = ctk.CTkFrame(cards_grid, fg_color="transparent")

        commands_card = self._create_card(mid_col)
        commands_card.pack(fill="x")

        self._create_section_title(commands_card, "TRY SAYING")

        voice_examples = [
            ('“Open Firefox”', "Launch an app by name"),
            ('“Read this screen”', "Hear the window content aloud"),
            ('“What time is it?”', "Hear the current time"),
            ('“Pause listening”', "Stop voice input until resumed"),
            ('“Hey GENO”', "Wake word, if enabled in Settings"),
        ]

        self._command_desc_labels = []

        for idx, (phrase, desc) in enumerate(voice_examples):
            row = ctk.CTkFrame(commands_card, fg_color="transparent")
            row.pack(fill="x", padx=px, pady=(14 if idx == 0 else 12, 12))

            ctk.CTkLabel(
                row,
                text=phrase,
                font=self.STYLE["command_title_font"],
                text_color=self.STYLE["text_primary"],
                justify="left"
            ).pack(anchor="w")

            desc_lbl = ctk.CTkLabel(
                row,
                text=desc,
                font=self.STYLE["command_desc_font"],
                text_color=self.STYLE["text_muted"],
                justify="left",
                wraplength=265
            )
            desc_lbl.pack(anchor="w", pady=(3, 0))
            self._command_desc_labels.append(desc_lbl)

            if idx < len(voice_examples) - 1:
                sep = ctk.CTkFrame(commands_card, height=1, fg_color=self.STYLE["divider_color"])
                sep.pack(fill="x", padx=px)
            else:
                ctk.CTkFrame(commands_card, height=8, fg_color="transparent").pack()

        # ---------------------------------------------------------------------
        # العمود اليمين: كارت KEYBOARD
        # ---------------------------------------------------------------------
        right_col = ctk.CTkFrame(cards_grid, fg_color="transparent")

        keyboard_card = self._create_card(right_col)
        keyboard_card.pack(fill="x")

        self._create_section_title(keyboard_card, "KEYBOARD")

        shortcuts = [
            ("Start or pause listening", "Space"),
            ("Move between controls", "Tab"),
            ("Activate the focused control", "Enter"),
        ]

        self._shortcut_labels = []

        for idx, (action_text, key_name) in enumerate(shortcuts):
            row = ctk.CTkFrame(keyboard_card, fg_color="transparent")
            row.pack(fill="x", padx=px, pady=(16 if idx == 0 else 13, 13))

            row.grid_columnconfigure(0, weight=1)
            row.grid_columnconfigure(1, weight=0)

            action_lbl = ctk.CTkLabel(
                row,
                text=action_text,
                font=self.STYLE["shortcut_label_font"],
                text_color=self.STYLE["text_primary"],
                justify="left",
                anchor="w",
                wraplength=180
            )
            action_lbl.grid(row=0, column=0, sticky="w", padx=(0, 12))
            self._shortcut_labels.append(action_lbl)

            key_cap = ctk.CTkFrame(
                row,
                fg_color=self.STYLE["keycap_bg"],
                corner_radius=7,
                border_width=1,
                border_color=self.STYLE["keycap_border"]
            )
            key_cap.grid(row=0, column=1, sticky="e")

            ctk.CTkLabel(
                key_cap,
                text=key_name,
                font=self.STYLE["keycap_font"],
                text_color=self.STYLE["text_secondary"]
            ).pack(padx=11, pady=3)

            if idx < len(shortcuts) - 1:
                sep = ctk.CTkFrame(keyboard_card, height=1, fg_color=self.STYLE["divider_color"])
                sep.pack(fill="x", padx=px)
            else:
                ctk.CTkFrame(keyboard_card, height=8, fg_color="transparent").pack()

        # =====================================================================
        # 3. ضبط التخطيط الديناميكي والتفاف النصوص عند تغيير حجم النافذة
        # =====================================================================
        def _apply_responsive_layout(width: int):
            mode = "narrow" if width < 860 else "wide"
            if mode == self._current_layout_mode:
                return
            self._current_layout_mode = mode

            if mode == "narrow":
                cards_grid.grid_columnconfigure(0, weight=1, uniform="")
                cards_grid.grid_columnconfigure(1, weight=0, uniform="")
                cards_grid.grid_columnconfigure(2, weight=0, uniform="")
                left_col.grid(row=0, column=0, sticky="ew", padx=0, pady=(0, 18))
                mid_col.grid(row=1, column=0, sticky="ew", padx=0, pady=(0, 18))
                right_col.grid(row=2, column=0, sticky="ew", padx=0, pady=0)
            else:
                cards_grid.grid_columnconfigure(0, weight=1, uniform="help_col")
                cards_grid.grid_columnconfigure(1, weight=1, uniform="help_col")
                cards_grid.grid_columnconfigure(2, weight=1, uniform="help_col")
                left_col.grid(row=0, column=0, sticky="new", padx=(0, 10), pady=0)
                mid_col.grid(row=0, column=1, sticky="new", padx=8, pady=0)
                right_col.grid(row=0, column=2, sticky="new", padx=(10, 0), pady=0)

        def _on_card_resize(event):
            new_wrap = max(150, event.width - (px * 2) - 8)
            self.about_desc_label.configure(wraplength=new_wrap)
            self.privacy_desc_label.configure(wraplength=new_wrap)
            for lbl in self._command_desc_labels:
                lbl.configure(wraplength=new_wrap)
            shortcut_wrap = max(120, event.width - (px * 2) - 85)
            for lbl in self._shortcut_labels:
                lbl.configure(wraplength=shortcut_wrap)

        def _on_grid_resize(event):
            if event.width > 50:
                _apply_responsive_layout(event.width)

        _apply_responsive_layout(1000)
        about_card.bind("<Configure>", _on_card_resize)
        cards_grid.bind("<Configure>", _on_grid_resize)

    # =========================================================================
    # دوال تحديث الاشتراك ونظام التشغيل
    # =========================================================================
    def set_subscription_plan(self, plan_name: str):
        clean_plan = (plan_name or "Free").strip()
        display_text = clean_plan if clean_plan.lower().startswith("geno") else f"GENO {clean_plan}"
        self.plan_label.configure(text=display_text)

        if "pro" in display_text.lower() or "plus" in display_text.lower():
            self.plan_badge.configure(fg_color="#241214", border_color="#FF4B3E")
            self.plan_label.configure(text_color="#FF6B5E")
        else:
            self.plan_badge.configure(fg_color="#141418", border_color="#282830")
            self.plan_label.configure(text_color="#E4E4E7")

    def refresh_subscription_badge(self):
        plan = "Free"
        if DB_AVAILABLE:
            try:
                saved_plan = UserPreferenceManager.get_value("subscription_plan", "Free")
                if saved_plan and saved_plan.strip():
                    plan = saved_plan.strip()
            except Exception:
                plan = "Free"
        self.set_subscription_plan(plan)

    def _get_runtime_env_text(self) -> str:
        os_name = platform.system() or "Linux"
        arch = platform.machine() or "x86_64"
        if arch.lower() in ("amd64", "x86_64"):
            arch = "x86_64"

        if os_name == "Linux":
            try:
                if hasattr(platform, "freedesktop_os_release"):
                    info = platform.freedesktop_os_release()
                    distro_name = info.get("NAME") or info.get("ID")
                    if distro_name:
                        os_name = distro_name.capitalize() if distro_name.islower() else distro_name
            except Exception:
                os_name = "Linux"

        return f"Version {self.APP_VERSION} · {os_name} {arch}"

    def _create_card(self, parent):
        return ctk.CTkFrame(
            parent,
            fg_color=self.STYLE["bg_card"],
            corner_radius=self.STYLE["card_radius"],
            border_width=1,
            border_color=self.STYLE["border_card"]
        )

    def _create_section_title(self, parent, title_text: str):
        ctk.CTkLabel(
            parent,
            text=title_text,
            font=self.STYLE["section_title_font"],
            text_color=self.STYLE["accent_red"]
        ).pack(anchor="w", padx=self.STYLE["card_padding_x"], pady=(self.STYLE["card_padding_y"], 0))