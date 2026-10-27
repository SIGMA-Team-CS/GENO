import math
import tkinter as tk
import customtkinter as ctk

# إعداد المظهر الداكن
ctk.set_appearance_mode("Dark")

class GenoAnimatedUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        # إعدادات النافذة الرئيسية
        self.title("GENO - Voice Control")
        self.geometry("960x640")
        self.configure(fg_color="#0D0D0F")

        # تقسيم الشاشة الرئيسية (الشريط الجانبي + مساحة العمل)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.is_listening = True
        self.angle = 0.0
        self.pulse_phase = 0.0

        # =========================================================================
        # 1. الشريط الجانبي الأيسر (Slim Sidebar)
        # =========================================================================
        self.sidebar = ctk.CTkFrame(
            self, width=65, corner_radius=0,
            fg_color="#0D0D0F", border_width=1, border_color="#1C1C21"
        )
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        # اللوجو العلوي (حرف G مع النقطة الحمراء)
        self.logo_btn = ctk.CTkButton(
            self.sidebar, text="G", font=("Segoe UI", 22, "bold"),
            width=40, height=40, corner_radius=20,
            fg_color="transparent", text_color="#FFFFFF", hover_color="#1C1C21"
        )
        self.logo_btn.pack(pady=(15, 25))

        # زر الرئيسية النشط مع المؤشر الأحمر الجانبي
        self.home_container = ctk.CTkFrame(self.sidebar, fg_color="transparent", width=65, height=44)
        self.home_container.pack(pady=4)
        self.home_container.pack_propagate(False)

        self.active_bar = ctk.CTkFrame(self.home_container, width=3, height=22, fg_color="#FF453A", corner_radius=2)
        self.active_bar.place(x=0, rely=0.5, anchor="w")

        self.home_btn = ctk.CTkButton(
            self.home_container, text="⌂", font=("Segoe UI", 18),
            width=40, height=40, corner_radius=10,
            fg_color="#1C1C21", text_color="#FFFFFF", hover_color="#27272A"
        )
        self.home_btn.place(relx=0.5, rely=0.5, anchor="center")

        # باقي أيقونات القائمة
        for icon in ["↺", "▣"]:
            nav_btn = ctk.CTkButton(
                self.sidebar, text=icon, font=("Segoe UI", 16),
                width=40, height=40, corner_radius=10,
                fg_color="transparent", text_color="#6E6E77", hover_color="#1C1C21"
            )
            nav_btn.pack(pady=6)

        # أزرار الأسفل
        for bottom_icon in ["⚙", "?"]:
            b_btn = ctk.CTkButton(
                self.sidebar, text=bottom_icon, font=("Segoe UI", 16),
                width=40, height=40, corner_radius=10,
                fg_color="transparent", text_color="#6E6E77", hover_color="#1C1C21"
            )
            b_btn.pack(side="bottom", pady=6)

        # =========================================================================
        # 2. الحاوية الرئيسية اليمنى (الهيدر، منطقة الأنيميشن، والفوتر)
        # =========================================================================
        self.right_container = ctk.CTkFrame(self, fg_color="#0D0D0F", corner_radius=0)
        self.right_container.grid(row=0, column=1, sticky="nsew")
        self.right_container.grid_rowconfigure(1, weight=1)
        self.right_container.grid_columnconfigure(0, weight=1)

        # ----------------- أ. الشريط العلوي (Header) -----------------
        self.header = ctk.CTkFrame(
            self.right_container, height=70, corner_radius=0,
            fg_color="#0D0D0F", border_width=1, border_color="#1C1C21"
        )
        self.header.grid(row=0, column=0, sticky="ew")
        self.header.grid_propagate(False)

        self.welcome_frame = ctk.CTkFrame(self.header, fg_color="transparent")
        self.welcome_frame.pack(side="left", padx=25, pady=12)

        self.vc_label = ctk.CTkLabel(
            self.welcome_frame, text="VOICE CONTROL",
            font=("Segoe UI", 9, "bold"), text_color="#6E6E77"
        )
        self.vc_label.pack(anchor="w")

        self.hi_label = ctk.CTkLabel(
            self.welcome_frame, text="Hi, hamada.",
            font=("Segoe UI", 15, "bold"), text_color="#FFFFFF"
        )
        self.hi_label.pack(anchor="w")

        self.lang_btn = ctk.CTkButton(
            self.header, text="AR", font=("Segoe UI", 11, "bold"),
            width=34, height=34, corner_radius=6,
            fg_color="#E4E4E7", text_color="#0D0D0F", hover_color="#D4D4D8"
        )
        self.lang_btn.pack(side="right", padx=(10, 25))

        self.linux_status = ctk.CTkLabel(
            self.header, text="●  Ready on Linux",
            font=("Segoe UI", 11), text_color="#10B981"
        )
        self.linux_status.pack(side="right", padx=10)

        # ----------------- ب. منطقة الوسط والأنيميشن (Center Area) -----------------
        self.center_area = ctk.CTkFrame(self.right_container, fg_color="#0D0D0F")
        self.center_area.grid(row=1, column=0, sticky="nsew")

        # لوحة الرسم التفاعلية (Canvas) لعمل الهالات، المدارات، وأيقونة المخ المتحركة
        self.orb_canvas = tk.Canvas(
            self.center_area, width=320, height=270,
            bg="#0D0D0F", highlightthickness=0, cursor="hand2"
        )
        self.orb_canvas.pack(pady=(15, 0))
        self.orb_canvas.bind("<Button-1>", lambda e: self.toggle_listening())

        # مؤشر الاستماع الصغير (يختفي عند الإيقاف كما في الفيديو)
        self.listening_tag = ctk.CTkLabel(
            self.center_area, text="●   L I S T E N I N G   N O W",
            font=("Segoe UI", 10, "bold"), text_color="#FF453A"
        )
        self.listening_tag.pack(pady=(0, 4))

        # العنوان الرئيسي الكبير (I'm listening / Listening paused)
        self.main_status = ctk.CTkLabel(
            self.center_area, text="I'm listening",
            font=("Segoe UI", 28, "bold"), text_color="#FFFFFF"
        )
        self.main_status.pack(pady=2)

        # النص التوضيحي المتغير
        self.sub_status = ctk.CTkLabel(
            self.center_area, text="Speak naturally. GENO will turn your words into action.",
            font=("Segoe UI", 12), text_color="#6E6E77"
        )
        self.sub_status.pack(pady=(2, 22))

        # شريط الأزرار المقترحة (TRY SAYING)
        self.suggestions_frame = ctk.CTkFrame(self.center_area, fg_color="transparent")
        self.suggestions_frame.pack(pady=5)

        self.try_label = ctk.CTkLabel(
            self.suggestions_frame, text="TRY SAYING",
            font=("Segoe UI", 10, "bold"), text_color="#52525B"
        )
        self.try_label.pack(side="left", padx=(0, 10))

        for phrase in ['"Open Firefox"', '"Read this screen"', '"What time is it?"']:
            chip = ctk.CTkButton(
                self.suggestions_frame, text=phrase,
                font=("Segoe UI", 11),
                height=30, corner_radius=15,
                fg_color="#121215", hover_color="#1C1C21",
                border_width=1, border_color="#27272A",
                text_color="#A1A1AA"
            )
            chip.pack(side="left", padx=5)

        # ----------------- ج. الشريط السفلي (Footer) -----------------
        self.footer = ctk.CTkFrame(
            self.right_container, height=45, corner_radius=0,
            fg_color="#0D0D0F", border_width=1, border_color="#1C1C21"
        )
        self.footer.grid(row=2, column=0, sticky="ew")
        self.footer.grid_propagate(False)

        self.space_badge = ctk.CTkLabel(
            self.footer, text=" Space ", font=("Consolas", 10),
            fg_color="#1C1C21", text_color="#A1A1AA", corner_radius=4
        )
        self.space_badge.pack(side="left", padx=(25, 8), pady=10)

        self.space_text = ctk.CTkLabel(
            self.footer, text="Start or pause",
            font=("Segoe UI", 11), text_color="#52525B"
        )
        self.space_text.pack(side="left")

        self.privacy_label = ctk.CTkLabel(
            self.footer, text="🔒  Voice stays on this device",
            font=("Segoe UI", 11), text_color="#52525B"
        )
        self.privacy_label.pack(side="right", padx=25)

        # ربط زر المسافة (Space) بالتشغيل والإيقاف المؤقت
        self.bind("<space>", lambda event: self.toggle_listening())

        # بدء حلقة الأنيميشن المستمرة
        self.animate_orb()

    # =========================================================================
    # 3. محرك رسم وتحريك الكرة الذكية وأيقونة المخ والموجات
    # =========================================================================
    def animate_orb(self):
        self.orb_canvas.delete("all")
        cx, cy = 160, 135

        if self.is_listening:
            self.angle += 0.035
            self.pulse_phase += 0.12
            pulse = math.sin(self.pulse_phase) * 5

            # ألوان الوضع النشط (أحمر متوهج)
            glow_bg_1 = "#160F12"
            glow_bg_2 = "#221216"
            ring_outer_col = "#2E191D"
            ring_mid_col = "#481F25"
            core_fill = "#FF4B3E"
            core_outline = "#FF695E"
            brain_stroke = "#3A0D0B"
            wave_color = "#1F0706"
            action_text_col = "#B93832"
        else:
            pulse = 0
            # ألوان وضع الإيقاف المؤقت (رمادي داكن هادئ كما في الفيديو)
            glow_bg_1 = "#111114"
            glow_bg_2 = "#151519"
            ring_outer_col = "#1E1E24"
            ring_mid_col = "#27272F"
            core_fill = "#1C1C21"
            core_outline = "#2E2E36"
            brain_stroke = "#6E6E77"
            wave_color = "#8E8E98"
            action_text_col = "#52525B"

        # 1. الهالات الخلفية الناعمة والنابضة
        r_glow1 = 108 + pulse
        self.orb_canvas.create_oval(
            cx - r_glow1, cy - r_glow1, cx + r_glow1, cy + r_glow1,
            fill=glow_bg_1, outline=ring_outer_col, width=1
        )

        r_glow2 = 84 + (pulse * 0.6)
        self.orb_canvas.create_oval(
            cx - r_glow2, cy - r_glow2, cx + r_glow2, cy + r_glow2,
            fill=glow_bg_2, outline=ring_mid_col, width=1
        )

        # 2. النصوص المحيطة بالدائرة (MIND, VOICE, ACTION)
        self.orb_canvas.create_text(
            cx - 72, cy - 82, text="MIND", fill="#52525B", font=("Segoe UI", 8, "bold")
        )
        self.orb_canvas.create_text(
            cx + 95, cy - 42, text="VOICE", fill="#52525B", font=("Segoe UI", 8, "bold")
        )
        self.orb_canvas.create_text(
            cx + 75, cy + 82, text="ACTION", fill=action_text_col, font=("Segoe UI", 8, "bold")
        )

        # 3. النقاط المدارية السابحة حول الدائرة
        dot1_x = cx + 108 * math.cos(self.angle)
        dot1_y = cy + 108 * math.sin(self.angle)
        dot_col1 = "#FF453A" if self.is_listening else "#52525B"
        self.orb_canvas.create_oval(dot1_x - 3, dot1_y - 3, dot1_x + 3, dot1_y + 3, fill=dot_col1, outline="")

        dot2_x = cx + 84 * math.cos(-self.angle * 0.8 + 2.0)
        dot2_y = cy + 84 * math.sin(-self.angle * 0.8 + 2.0)
        dot_col2 = "#71717A" if self.is_listening else "#3F3F46"
        self.orb_canvas.create_oval(dot2_x - 2.5, dot2_y - 2.5, dot2_x + 2.5, dot2_y + 2.5, fill=dot_col2, outline="")

        # 4. الدائرة المركزية الأساسية (Core Button)
        r_core = 54 + (pulse * 0.25)
        self.orb_canvas.create_oval(
            cx - r_core, cy - r_core, cx + r_core, cy + r_core,
            fill=core_fill, outline=core_outline, width=2
        )

        # 5. رسم فصوص المخ الأنيقة داخل الدائرة
        bumps = [
            # الفص الأيسر
            (cx - 18, cy - 12, 13),
            (cx - 24, cy, 13),
            (cx - 18, cy + 12, 13),
            (cx - 9, cy - 16, 12),
            (cx - 9, cy + 15, 12),
            # الفص الأيمن
            (cx + 18, cy - 12, 13),
            (cx + 24, cy, 13),
            (cx + 18, cy + 12, 13),
            (cx + 9, cy - 16, 12),
            (cx + 9, cy + 15, 12),
        ]
        # رسم الإطار الخارجي لفصوص المخ
        for bx, by, br in bumps:
            self.orb_canvas.create_oval(
                bx - br, by - br, bx + br, by + br,
                fill=core_fill, outline=brain_stroke, width=1.8
            )
        # تنظيف التقاطعات الداخلية ليظهر المخ كقطعة واحدة متصلة
        for bx, by, br in bumps:
            r_in = br - 1.8
            self.orb_canvas.create_oval(
                bx - r_in, by - r_in, bx + r_in, by + r_in,
                fill=core_fill, outline=""
            )

        # 6. رسم الموجات الصوتية المتحركة في قلب المخ
        bars_x = [-12, -6, 0, 6, 12]
        base_h = [4, 9, 14, 9, 4]
        for i, dx in enumerate(bars_x):
            if self.is_listening:
                h = base_h[i] + math.sin(self.pulse_phase * 1.6 + i) * 3.5
                h = max(2, h)
            else:
                h = base_h[i] * 0.55

            self.orb_canvas.create_line(
                cx + dx, cy - h, cx + dx, cy + h,
                fill=wave_color, width=2.5, capstyle="round"
            )

        # إعادة رسم الإطار كل 30 مللي ثانية
        self.after(30, self.animate_orb)

    # =========================================================================
    # 4. دالة التبديل بين الاستماع والإيقاف المؤقت (مطابقة للفيديو)
    # =========================================================================
    def toggle_listening(self):
        if self.is_listening:
            self.is_listening = False
            self.listening_tag.configure(text="")  # إخفاء LISTENING NOW كما في الفيديو
            self.main_status.configure(text="Listening paused")
            self.sub_status.configure(text="Press the center button when you're ready.")
        else:
            self.is_listening = True
            self.listening_tag.configure(text="●   L I S T E N I N G   N O W", text_color="#FF453A")
            self.main_status.configure(text="I'm listening")
            self.sub_status.configure(text="Speak naturally. GENO will turn your words into action.")

if __name__ == "__main__":
    app = GenoAnimatedUI()
    app.mainloop()