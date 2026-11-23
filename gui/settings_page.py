
import customtkinter as ctk
from database.db_manager import DatabaseManager                 
from database.user_preference import UserPreferenceManager     

class SettingsPage(ctk.CTkFrame):
    """GENO Settings page, embedded directly in the main content frame."""

    def __init__(self, parent, app):
        DatabaseManager.connect()
        # Theme callback is provided by the main application.
        on_theme_change = app.on_theme_change

        # خزنت الالوان ف متغيرات عشان مش كل شوية اكتبهم
        PAGE_BG = ("#F4F4F5", "#0B0B0D")
        CARD_BG = ("#FFFFFF", "#121215")
        CARD_BORDER = ("#E4E4E7", "#1E1E24")
        TEXT_MAIN = ("#18181B", "#FFFFFF")
        TEXT_SUB = ("#71717A", "#71717A")
        BOX_BG = ("#F4F4F5", "#141418")
        SLIDER_BG = ("#D4D4D8", "#27272A")
        ACCENT_RED = "#FF5A52"

        # الإطار الرئيسي لصفحة الإعدادات
        super().__init__(parent, fg_color="transparent", corner_radius=0)

        # حاوية داخلية لترك مسافة (Padding)
        container = ctk.CTkFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=45, pady=25)

        # 1. العناوين العلوية (PREFERENCES -> Settings -> Subtitle)
        top_accent_line = ctk.CTkFrame(
            container,
            width=85,
            height=2,
            corner_radius=0,
            fg_color=("#A1A1AA", "#52525B"),
        )
        top_accent_line.pack(anchor="w", pady=(0, 6))

        pref_lbl = ctk.CTkLabel(
            container,
            text="P R E F E R E N C E S",
            font=("Arial", 10, "bold"),
            text_color=TEXT_SUB,
        )
        pref_lbl.pack(anchor="w")

        title_lbl = ctk.CTkLabel(
            container,
            text="Settings",
            font=("Arial", 32, "bold"),
            text_color=TEXT_MAIN,
        )
        title_lbl.pack(anchor="w", pady=(2, 2))

        sub_lbl = ctk.CTkLabel(
            container,
            text="Tune how GENO listens, speaks, and starts.",
            font=("Arial", 13),
            text_color=TEXT_SUB,
        )
        sub_lbl.pack(anchor="w", pady=(0, 22))
        # 2. شبكة الكروت الثلاثة (Grid Layout for 3 Cards)
        cards_grid = ctk.CTkFrame(container, fg_color="transparent")
        cards_grid.pack(fill="both", expand=True)

        # تعريف الأعمدة الثلاثة بشكل منفصل لضمان التوافق مع كل الإصدارات
        cards_grid.grid_columnconfigure(0, weight=1, uniform="card_col")
        cards_grid.grid_columnconfigure(1, weight=1, uniform="card_col")
        cards_grid.grid_columnconfigure(2, weight=1, uniform="card_col")

        # الكارت الأول (يسار): VOICE
        voice_card = ctk.CTkFrame(
            cards_grid,
            fg_color=CARD_BG,
            corner_radius=14,
            border_width=1,
            border_color=CARD_BORDER,
        )
        voice_card.grid(row=0, column=0, sticky="new", padx=(0, 10), ipadx=10, ipady=12)

        voice_header = ctk.CTkLabel(
            voice_card,
            text="V O I C E",
            font=("Arial", 10, "bold"),
            text_color=ACCENT_RED,
        )
        voice_header.pack(anchor="w", padx=22, pady=(20, 14))

        # صندوق أزرار نبرة الصوت (Calm | Clear | Warm)
        tone_box = ctk.CTkFrame(
            voice_card,
            fg_color=BOX_BG,
            corner_radius=10,
            border_width=1,
            border_color=CARD_BORDER,
        )
        tone_box.pack(fill="x", padx=22, pady=(0, 22))
        tone_box.grid_columnconfigure(0, weight=1)
        tone_box.grid_columnconfigure(1, weight=1)
        tone_box.grid_columnconfigure(2, weight=1)
        #لحفظ أزرار النبرة في قاموس لتسهيل التبديل بينهم
        tone_buttons = {}

        def select_tone(selected_name):
          for name, btn in tone_buttons.items():
            if name == selected_name:
              # الزرار المختار: خلفية حمراء
              # النص: أبيض في وضع Light (#FFFFFF) وأسود في وضع Dark (#0D0D0F)
              btn.configure(
                  fg_color=ACCENT_RED,
                  text_color=("#FFFFFF", "#0D0D0F"),
                  hover_color="#E04840",
              )
            else:
              # الأزرار غير المختارة: شفافة
              # النص يأخذ TEXT_MAIN: أسود في وضع Light (#18181B) وأبيض في وضع Dark (#FFFFFF)
              btn.configure(
                  fg_color="transparent",
                  text_color=TEXT_MAIN,
                  hover_color=("#E4E4E7", "#1C1C21"),
              )
            UserPreferenceManager.set_preference("voice_tone", selected_name)

        for idx, tone in enumerate(["Calm", "Clear", "Warm"]):
          btn = ctk.CTkButton(
              tone_box,
              text=tone,
              height=34,
              corner_radius=7,
              font=("Arial", 12, "bold"),
              command=lambda t=tone: select_tone(t),
          )
          btn.grid(row=0, column=idx, sticky="ew", padx=3, pady=3)
          tone_buttons[tone] = btn

        saved_tone = UserPreferenceManager.get_value("voice_tone", default="Calm")
        select_tone(saved_tone)

        # --- شريط سرعة التحدث (Speaking speed) ---
        speed_top_row = ctk.CTkFrame(voice_card, fg_color="transparent")
        speed_top_row.pack(fill="x", padx=22, pady=(0, 6))
        saved_speed = int(UserPreferenceManager.get_value("speaking_speed", default="55"))
        ctk.CTkLabel(
            speed_top_row,
            text="Speaking speed",
            font=("Arial", 12),
            text_color=TEXT_SUB,
        ).pack(side="left")
        speed_val_lbl = ctk.CTkLabel(
            speed_top_row, text=f"{saved_speed}%", font=("Arial", 12, "bold"), text_color=TEXT_MAIN
        )
        speed_val_lbl.pack(side="right")

        def on_speed_change(val):
          speed_val_lbl.configure(text=f"{int(val)}%")
          UserPreferenceManager.set_preference("speaking_speed", int(val))

        speed_slider = ctk.CTkSlider(
            voice_card,
            from_=0,
            to=100,
            number_of_steps=100,
            progress_color=ACCENT_RED,
            button_color=ACCENT_RED,
            button_hover_color="#FF736B",
            fg_color=SLIDER_BG,
            height=18,                # ارتفاع يسمح بظهور الدائرة كاملة
            button_length=18,         # عرض مساوٍ للارتفاع لتكوين دائرة
            button_corner_radius=9,   # نصف القطر لتدوير الزر بالكامل
            corner_radius=10,         # تدوير حواف الشريط نفسه
            command=on_speed_change,
        )
        speed_slider.set(saved_speed)
        speed_slider.pack(fill="x", padx=20, pady=(0, 22))

        # --- شريط مستوى الصوت (Volume) ---
        vol_top_row = ctk.CTkFrame(voice_card, fg_color="transparent")
        vol_top_row.pack(fill="x", padx=22, pady=(0, 6))
        saved_vol = int(UserPreferenceManager.get_value("volume", default="70"))
        ctk.CTkLabel(
            vol_top_row, text="Volume", font=("Arial", 12), text_color=TEXT_SUB
        ).pack(side="left")
        vol_val_lbl = ctk.CTkLabel(
            vol_top_row, text=f"{saved_vol}%", font=("Arial", 12, "bold"), text_color=TEXT_MAIN
        )
        vol_val_lbl.pack(side="right")

        def on_vol_change(val):
          vol_val_lbl.configure(text=f"{int(val)}%")
          UserPreferenceManager.set_preference("volume", int(val))

        vol_slider = ctk.CTkSlider(
            voice_card,
            from_=0,
            to=100,
            number_of_steps=100,
            progress_color=ACCENT_RED,
            button_color=ACCENT_RED,
            button_hover_color="#FF736B",
            fg_color=SLIDER_BG,
            height=18,                # ارتفاع يسمح بظهور الدائرة كاملة
            button_length=18,         # عرض مساوٍ للارتفاع لتكوين دائرة
            button_corner_radius=9,   # نصف القطر لتدوير الزر بالكامل
            corner_radius=10,         # تدوير حواف الشريط نفسه
            command=on_vol_change,
        )
        vol_slider.set(saved_vol)
        vol_slider.pack(fill="x", padx=20, pady=(0, 12))
        # دالة مساعدة لإنشاء صف يحتوي على (عنوان + وصف + Switch)
        def create_switch_item(
            parent_card, title_text, sub_text, pref_key , default_on=True, show_divider=True
        ):
          row = ctk.CTkFrame(parent_card, fg_color="transparent")
          row.pack(fill="x", padx=22, pady=10)

          text_col = ctk.CTkFrame(row, fg_color="transparent")
          text_col.pack(side="left", fill="x", expand=True)

          ctk.CTkLabel(
              text_col,
              text=title_text,
              font=("Arial", 13, "bold"),
              text_color=TEXT_MAIN,
          ).pack(anchor="w")
          ctk.CTkLabel(
              text_col, text=sub_text, font=("Arial", 11), text_color=TEXT_SUB
          ).pack(anchor="w", pady=(2, 0))

          sw = ctk.CTkSwitch(
              row,
              text="",
              width=44,
              height=24,
              switch_width=42,
              switch_height=22,
              progress_color=ACCENT_RED,
              fg_color=SLIDER_BG,
              button_color=("#18181B", "#FFFFFF"),       # ← التعديل هنا: أسود في الفاتح، أبيض في الغامق
              button_hover_color=("#27272A", "#E4E4E7"), # ← لونها لما تقف عليها بالماوس
              command=lambda: UserPreferenceManager.set_preference(pref_key, bool(sw.get()))
          )
          sw.pack(side="right", padx=(10, 0))
          saved_str = UserPreferenceManager.get_value(pref_key, default=str(default_on))
          is_on = (saved_str == "True")
          if is_on:
            sw.select()
          else:
            sw.deselect()

          if show_divider:
            divider = ctk.CTkFrame(
                parent_card,
                height=2,  # سمك 2 بيكسل لضمان الرسم على كل الشاشات
                corner_radius=0,  # حواف مستقيمة تماماً
                fg_color=("#D4D4D8", "#27272A"),  # لون رمادي واضح في الوضعين
            )
            divider.pack(fill="x", padx=22, pady=4)
            divider.pack_propagate(False)  # منع الإطار من الانكماش أو الاختفاء

          return sw

        # الكارت الثاني (منتصف): LISTENING
        listening_card = ctk.CTkFrame(
            cards_grid,
            fg_color=CARD_BG,
            corner_radius=14,
            border_width=1,
            border_color=CARD_BORDER,
        )
        listening_card.grid(row=0, column=1, sticky="new", padx=10, ipadx=10, ipady=12)

        listening_header = ctk.CTkLabel(
            listening_card,
            text="L I S T E N I N G",
            font=("Arial", 10, "bold"),
            text_color=ACCENT_RED,
        )
        listening_header.pack(anchor="w", padx=22, pady=(20, 8))

        create_switch_item(
            listening_card,
            'Wake word "Hey GENO"',
            "Start listening hands-free",
            pref_key="wake_word_enabled",
            default_on=True,
            show_divider=True,
        )
        create_switch_item(
            listening_card,
            "Speak responses",
            "Read every result aloud",
            pref_key="speak_responses",
            default_on=True,
            show_divider=True,
        )
        create_switch_item(
            listening_card,
            "Confirmation sounds",
            "Short tone when a command is heard",
            pref_key="confirmation_sounds",
            default_on=True,
            show_divider=False,
        )

        # الكارت الثالث (يمين): SYSTEM + زر تغيير المود
        system_card = ctk.CTkFrame(
            cards_grid,
            fg_color=CARD_BG,
            corner_radius=14,
            border_width=1,
            border_color=CARD_BORDER,
        )
        system_card.grid(row=0, column=2, sticky="new", padx=(10, 0), ipadx=10, ipady=12)

        system_header = ctk.CTkLabel(
            system_card,
            text="S Y S T E M",
            font=("Arial", 10, "bold"),
            text_color=ACCENT_RED,
        )
        system_header.pack(anchor="w", padx=22, pady=(20, 8))

        create_switch_item(
            system_card,
            "Process voice offline",
            "Audio never leaves this device",
            pref_key="process_voice_offline",
            default_on=True,
            show_divider=True,
        )
        create_switch_item(
            system_card,
            "Launch at login",
            "Ready as soon as you sign in",
            pref_key="launch_at_login",
            default_on=False,
            show_divider=True,
        )

        # صف زر تغيير المود (Appearance Mode: Dark / Light) 
        mode_row = ctk.CTkFrame(system_card, fg_color="transparent")
        mode_row.pack(fill="x", padx=22, pady=10)

        mode_text_col = ctk.CTkFrame(mode_row, fg_color="transparent")
        mode_text_col.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(
            mode_text_col,
            text="Appearance",
            font=("Arial", 13, "bold"),
            text_color=TEXT_MAIN,
        ).pack(anchor="w")
        mode_status_lbl = ctk.CTkLabel(
            mode_text_col, text="Dark theme active", font=("Arial", 11), text_color=TEXT_SUB
        )
        mode_status_lbl.pack(anchor="w", pady=(2, 0))

        def toggle_theme_mode():
          current_mode = ctk.get_appearance_mode()
          if current_mode == "Dark":
            ctk.set_appearance_mode("Light")
            mode_btn.configure(
                text="☀️ Light",
                fg_color="#E4E4E7",
                text_color="#18181B",
                hover_color="#D4D4D8",
            )
            mode_status_lbl.configure(text="Light theme active")
            if on_theme_change:
              on_theme_change("Light")
          else:
            ctk.set_appearance_mode("Dark")
            mode_btn.configure(
                text="🌙 Dark",
                fg_color="#1C1C21",
                text_color="#FFFFFF",
                hover_color="#27272A",
            )
            mode_status_lbl.configure(text="Dark theme active")
            if on_theme_change:
              on_theme_change("Dark")

        mode_btn = ctk.CTkButton(
            mode_row,
            text="🌙 Dark",
            width=80,
            height=32,
            corner_radius=8,
            fg_color="#1C1C21",
            hover_color="#27272A",
            text_color="#FFFFFF",
            border_width=1,
            border_color=CARD_BORDER,
            font=("Arial", 12, "bold"),
            command=toggle_theme_mode,
        )
        mode_btn.pack(side="right", padx=(10, 0))

