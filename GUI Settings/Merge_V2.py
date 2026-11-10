import os
import math
import tkinter as tk
import customtkinter as ctk
from PIL import Image

# =====================================================================
# 1. إعدادات المظهر والنافذة
# =====================================================================
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ألوان متجاوبة: (Light, Dark)
BG = ("#F4F4F5", "#0B0B0D")
DIVIDER = ("#E4E4E7", "#18181C")
TEXT_MAIN = ("#18181B", "#FFFFFF")
TEXT_SUB = ("#71717A", "#71717A")
TEXT_MUTED = ("#71717A", "#52525B")
ACCENT_RED = "#FF5A52"

app = ctk.CTk()
app.title("GENO - Voice Control")
app.geometry("1020x660")
app.minsize(900, 600)
app.configure(fg_color=BG)

# =====================================================================
# 2. متغيرات التحكم
# =====================================================================
is_listening = True
current_page = "home"

angle = 0.0
pulse_phase = 0.0
last_canvas_mode = None

sidebar_buttons = {}
sidebar_indicators = {}
pages = {}


def load_safe_icon(name, size=(20, 20), tint=False, logo=False):
    """بتحمل الأيقونة من فولدر icons. لو مش موجودة بترجع None.
    tint=True: في الـ Light Mode بنلوّن الأيقونة رمادي غامق عشان تبان."""
    path = os.path.join(BASE_DIR, "icons", name)
    if not os.path.exists(path):
        return None
    img = Image.open(path).convert("RGBA")
    light_img = img
    if tint:
        alpha = img.getchannel("A")
        if alpha.getextrema()[0] < 255:  # الصورة فيها شفافية
            solid = Image.new("RGBA", img.size, (90, 90, 100, 255))
            solid.putalpha(alpha)
            light_img = solid
    return ctk.CTkImage(light_image=light_img, dark_image=img, size=size)


# =====================================================================
# 3. صفحة الإعدادات
# =====================================================================
def create_settings_page(parent, on_theme_change=None):
  # خزنت الالوان ف متغيرات عشان مش كل شوية اكتبهم
  PAGE_BG = BG
  CARD_BG = ("#FFFFFF", "#121215")
  CARD_BORDER = ("#E4E4E7", "#1E1E24")
  TEXT_MAIN = ("#18181B", "#FFFFFF")
  TEXT_SUB = ("#71717A", "#71717A")
  BOX_BG = ("#F4F4F5", "#141418")
  SLIDER_BG = ("#D4D4D8", "#27272A")
  ACCENT_RED = "#FF5A52"

  # الإطار الرئيسي لصفحة الإعدادات
  settings_frame = ctk.CTkFrame(parent, fg_color=PAGE_BG, corner_radius=0)

  # حاوية داخلية لترك مسافة (Padding)
  container = ctk.CTkFrame(settings_frame, fg_color="transparent")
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

  select_tone("Calm")

# --- شريط سرعة التحدث (Speaking speed) ---
  speed_top_row = ctk.CTkFrame(voice_card, fg_color="transparent")
  speed_top_row.pack(fill="x", padx=22, pady=(0, 6))

  ctk.CTkLabel(
      speed_top_row,
      text="Speaking speed",
      font=("Arial", 12),
      text_color=TEXT_SUB,
  ).pack(side="left")
  speed_val_lbl = ctk.CTkLabel(
      speed_top_row, text="55%", font=("Arial", 12, "bold"), text_color=TEXT_MAIN
  )
  speed_val_lbl.pack(side="right")

  def on_speed_change(val):
    speed_val_lbl.configure(text=f"{int(val)}%")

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
  speed_slider.set(55)
  speed_slider.pack(fill="x", padx=20, pady=(0, 22))

  # --- شريط مستوى الصوت (Volume) ---
  vol_top_row = ctk.CTkFrame(voice_card, fg_color="transparent")
  vol_top_row.pack(fill="x", padx=22, pady=(0, 6))

  ctk.CTkLabel(
      vol_top_row, text="Volume", font=("Arial", 12), text_color=TEXT_SUB
  ).pack(side="left")
  vol_val_lbl = ctk.CTkLabel(
      vol_top_row, text="70%", font=("Arial", 12, "bold"), text_color=TEXT_MAIN
  )
  vol_val_lbl.pack(side="right")

  def on_vol_change(val):
    vol_val_lbl.configure(text=f"{int(val)}%")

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
  vol_slider.set(70)
  vol_slider.pack(fill="x", padx=20, pady=(0, 12))
  # دالة مساعدة لإنشاء صف يحتوي على (عنوان + وصف + Switch)
  def create_switch_item(
      parent_card, title_text, sub_text, default_on=True, show_divider=True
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
    )
    sw.pack(side="right", padx=(10, 0))

    if default_on:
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
      default_on=True,
      show_divider=True,
  )
  create_switch_item(
      listening_card,
      "Speak responses",
      "Read every result aloud",
      default_on=True,
      show_divider=True,
  )
  create_switch_item(
      listening_card,
      "Confirmation sounds",
      "Short tone when a command is heard",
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
      default_on=True,
      show_divider=True,
  )
  create_switch_item(
      system_card,
      "Launch at login",
      "Ready as soon as you sign in",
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

  return settings_frame


# =====================================================================
# 4. صفحة فاضية (placeholder) للصفحات اللي لسه هتتعمل
# =====================================================================
def create_empty_page(parent, title):
    frame = ctk.CTkFrame(parent, fg_color=BG, corner_radius=0)
    ctk.CTkLabel(frame, text=f"{title}  ·  coming soon", font=("Segoe UI", 13),
                 text_color=TEXT_MUTED).place(relx=0.5, rely=0.5, anchor="center")
    return frame


# =====================================================================
# 5. الدوال التفاعلية
# =====================================================================
def show_page(name):
    """بتخفي الصفحة الحالية وتعرض الصفحة المطلوبة وتنور زرار القائمة"""
    global current_page
    for page in pages.values():
        page.pack_forget()
    pages[name].pack(fill="both", expand=True)
    current_page = name

    for btn_name, btn in sidebar_buttons.items():
        if btn_name == name:
            btn.configure(fg_color=("#E4E4E7", "#1A1A1F"), text_color=TEXT_MAIN)
            sidebar_indicators[btn_name].configure(fg_color="#FF453A")
        else:
            btn.configure(fg_color="transparent", text_color=("#71717A", "#6E6E77"))
            sidebar_indicators[btn_name].configure(fg_color="transparent")


def set_paused_ui(title_text=None):
    status_tag.configure(text="●   V O I C E   I N P U T   P A U S E D",
                         text_color=("#71717A", "#6E6E77"))
    main_title.configure(text=title_text or "Listening paused")
    sub_title.configure(text="Press the center button when you're ready.")
    linux_dot.configure(text_color="#10B981")
    linux_text.configure(text="Ready on Linux")


def toggle_listening():
    global is_listening
    if is_listening:
        is_listening = False
        set_paused_ui()
    else:
        is_listening = True
        status_tag.configure(text="●   L I S T E N I N G   N O W", text_color="#FF453A")
        main_title.configure(text="I'm listening")
        sub_title.configure(text="Speak naturally. GENO will turn your words into action.")
        linux_dot.configure(text_color="#FF453A")
        linux_text.configure(text="Recording on Linux")


def select_command(cmd_text):
    global is_listening
    is_listening = False
    set_paused_ui(cmd_text)


def on_space_key(event):
    """Space بيشتغل بس في الصفحة الرئيسية ومش وإنت بتكتب اسمك"""
    if current_page != "home":
        return
    if isinstance(app.focus_get(), tk.Entry):
        return
    toggle_listening()


def on_orb_click(event):
    app.focus_set()  # يشيل المؤشر من خانة الاسم
    toggle_listening()


# =====================================================================
# 6. أنيميشن الدائرة
# =====================================================================
def animate_home_orb():
    global angle, pulse_phase, last_canvas_mode

    # لو مش في الصفحة الرئيسية منرسمش (توفير للمعالج)
    if current_page != "home":
        app.after(100, animate_home_orb)
        return

    mode = ctk.get_appearance_mode()
    dark = mode == "Dark"
    if mode != last_canvas_mode:
        orb_canvas.configure(bg=BG[1] if dark else BG[0])
        last_canvas_mode = mode

    orb_canvas.delete("all")
    cx, cy = 190, 145

    if is_listening:
        angle += 0.03
        pulse_phase += 0.12
        pulse = math.sin(pulse_phase) * 4.5
        if dark:
            outer_fill, outer_border = "#130D10", "#281519"
            mid_fill, mid_border = "#1C1014", "#421B21"
        else:
            outer_fill, outer_border = "#FDECEA", "#F9CFCB"
            mid_fill, mid_border = "#FBDAD6", "#F4B3AC"
        core_fill, core_outline = "#FF4B3E", "#FF6B5E"
        brain_stroke, wave_color, action_col = "#3A0D0B", "#1F0706", "#B93832"
    else:
        pulse = 0
        if dark:
            outer_fill, outer_border = "#0E0E11", "#19191E"
            mid_fill, mid_border = "#121216", "#222229"
            core_fill, core_outline = "#1C1C21", "#2C2C35"
            brain_stroke, wave_color, action_col = "#71717A", "#A1A1AA", "#52525B"
        else:
            outer_fill, outer_border = "#EDEDF0", "#DCDCE1"
            mid_fill, mid_border = "#E4E4E8", "#D0D0D6"
            core_fill, core_outline = "#D4D4D8", "#B8B8C0"
            brain_stroke, wave_color, action_col = "#71717A", "#52525B", "#71717A"

    label_col = "#52525B" if dark else "#71717A"

    r_outer = 112 + pulse
    orb_canvas.create_oval(cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
                           fill=outer_fill, outline=outer_border, width=1)
    r_mid = 86 + (pulse * 0.65)
    orb_canvas.create_oval(cx - r_mid, cy - r_mid, cx + r_mid, cy + r_mid,
                           fill=mid_fill, outline=mid_border, width=1)

    orb_canvas.create_text(cx - 78, cy - 88, text="MIND", fill=label_col, font=("Segoe UI", 8, "bold"))
    orb_canvas.create_text(cx + 105, cy - 42, text="VOICE", fill=label_col, font=("Segoe UI", 8, "bold"))
    orb_canvas.create_text(cx + 82, cy + 88, text="ACTION", fill=action_col, font=("Segoe UI", 8, "bold"))

    d1_x, d1_y = cx + r_outer * math.cos(angle), cy + r_outer * math.sin(angle)
    orb_canvas.create_oval(d1_x - 3, d1_y - 3, d1_x + 3, d1_y + 3,
                           fill="#FF453A" if is_listening else "#52525B", outline="")
    d2_x = cx + r_mid * math.cos(-angle * 0.75 + 2.2)
    d2_y = cy + r_mid * math.sin(-angle * 0.75 + 2.2)
    orb_canvas.create_oval(d2_x - 2.5, d2_y - 2.5, d2_x + 2.5, d2_y + 2.5,
                           fill="#71717A" if is_listening else "#3F3F46", outline="")

    r_core = 52 + (pulse * 0.2)
    orb_canvas.create_oval(cx - r_core, cy - r_core, cx + r_core, cy + r_core,
                           fill=core_fill, outline=core_outline, width=1.5)

    bumps = [(cx - 17, cy - 11, 12), (cx - 22, cy, 12), (cx - 17, cy + 11, 12),
             (cx - 8, cy - 15, 11), (cx - 8, cy + 14, 11),
             (cx + 17, cy - 11, 12), (cx + 22, cy, 12), (cx + 17, cy + 11, 12),
             (cx + 8, cy - 15, 11), (cx + 8, cy + 14, 11)]
    for bx, by, br in bumps:
        orb_canvas.create_oval(bx - br, by - br, bx + br, by + br,
                               fill=core_fill, outline=brain_stroke, width=1.6)
    for bx, by, br in bumps:
        orb_canvas.create_oval(bx - (br - 1.6), by - (br - 1.6), bx + (br - 1.6), by + (br - 1.6),
                               fill=core_fill, outline="")

    bars_x, base_h = [-12, -6, 0, 6, 12], [3.5, 8.5, 13.5, 8.5, 3.5]
    for i, dx in enumerate(bars_x):
        h = max(2, base_h[i] + math.sin(pulse_phase * 1.7 + i) * 3.2) if is_listening else base_h[i] * 0.55
        orb_canvas.create_line(cx + dx, cy - h, cx + dx, cy + h,
                               fill=wave_color, width=2.4, capstyle="round")

    app.after(30, animate_home_orb)


# =====================================================================
# 7. الشريط الجانبي
# =====================================================================
sidebar = ctk.CTkFrame(app, width=68, corner_radius=0, fg_color=BG)
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

ctk.CTkFrame(app, width=2, corner_radius=0, fg_color=DIVIDER).pack(side="left", fill="y")

main_logo = load_safe_icon("logo.png", size=(80, 80), logo=True)
ctk.CTkLabel(sidebar, text="", image=main_logo).pack(pady=(16, 22))

ctk.CTkFrame(sidebar, height=1, fg_color=DIVIDER).pack(fill="x", pady=(0, 12))

home_icon = load_safe_icon("home.png", tint=True)
history_icon = load_safe_icon("history.png", tint=True)
terminal_icon = load_safe_icon("terminal.png", tint=True)
help_icon = load_safe_icon("help.png", tint=True)
setting_icon = load_safe_icon("setting.png", tint=True)


def create_nav_item(name, icon_img, fallback_text, pack_side="top", pady_val=5):
    item_box = ctk.CTkFrame(sidebar, fg_color="transparent", width=68, height=44)
    item_box.pack(side=pack_side, pady=pady_val)
    item_box.pack_propagate(False)

    indicator = ctk.CTkFrame(item_box, width=3, height=20, fg_color="transparent",
                             corner_radius=2)
    indicator.place(x=0, rely=0.5, anchor="w")

    btn = ctk.CTkButton(item_box, text="" if icon_img else fallback_text,
                        image=icon_img, font=("Segoe UI", 16), width=40, height=40,
                        corner_radius=10, fg_color="transparent",
                        text_color=("#71717A", "#6E6E77"),
                        hover_color=("#E4E4E7", "#16161A"),
                        command=lambda: show_page(name))
    btn.place(relx=0.5, rely=0.5, anchor="center")

    sidebar_buttons[name] = btn
    sidebar_indicators[name] = indicator


create_nav_item("home", home_icon, "⌂", "top", 5)
create_nav_item("history", history_icon, "⟲", "top", 5)
create_nav_item("terminal", terminal_icon, "🖵", "top", 5)
create_nav_item("settings", setting_icon, "⚙", "bottom", 12)
create_nav_item("help", help_icon, "?", "bottom", 4)


# =====================================================================
# 8. الهيدر والفوتر (ثابتين في كل الصفحات)
# =====================================================================
main_container = ctk.CTkFrame(app, fg_color=BG, corner_radius=0)
main_container.pack(side="left", fill="both", expand=True)

# -------- الهيدر --------
header = ctk.CTkFrame(main_container, height=68, corner_radius=0, fg_color=BG)
header.pack(side="top", fill="x")
header.pack_propagate(False)

ctk.CTkFrame(main_container, height=3, corner_radius=0, fg_color=DIVIDER).pack(side="top", fill="x")

welcome_box = ctk.CTkFrame(header, fg_color="transparent")
welcome_box.pack(side="left", padx=28, pady=12)

ctk.CTkLabel(welcome_box, text="VOICE CONTROL", font=("Segoe UI", 9, "bold"),
             text_color=TEXT_MUTED).pack(anchor="w")

greeting_label = ctk.CTkLabel(welcome_box, text="Welcome Aboard", font=("Segoe UI", 15),
                              text_color=("#52525B", "#A1A1AA"))
greeting_label.pack(side="left")

NAME_HINT_COLOR = ("#9CA3AF", "#8E8E98")
NAME_COLOR = ("#18181B", "#F5F5F7")

user_input = ctk.CTkEntry(welcome_box, font=("Segoe UI", 15),
                          text_color=("#52525B", "#A1A1AA"), fg_color="transparent",
                          border_width=0, width=150, height=28)
user_input.pack(side="left")
user_input.insert(0, "Visionary")


def on_click(event):
    if user_input.get() == "Visionary":
        user_input.delete(0, "end")
        user_input.insert(0, "Enter your name...")
        user_input.configure(text_color=NAME_HINT_COLOR)
        user_input.icursor(0)


def on_type(event):
    if user_input.get() == "Enter your name..." and event.char:
        user_input.delete(0, "end")
        user_input.configure(text_color=NAME_COLOR)


def on_leave(event):
    if user_input.get() == "":
        user_input.insert(0, "Enter your name...")
        user_input.configure(text_color=NAME_HINT_COLOR)


user_input.bind("<FocusIn>", on_click)
user_input.bind("<KeyPress>", on_type)
user_input.bind("<FocusOut>", on_leave)

lang_btn = ctk.CTkButton(header, text="AR", width=32, height=30, corner_radius=6,
                         fg_color=("#18181B", "#F4F4F5"),
                         text_color=("#F4F4F5", "#09090B"),
                         hover_color=("#3F3F46", "#E4E4E7"),
                         font=("Segoe UI", 10, "bold"))
lang_btn.pack(side="right", padx=(8, 28))

linux_badge = ctk.CTkFrame(header, fg_color=("#FFFFFF", "#111315"), corner_radius=14,
                           border_width=1, border_color=("#E4E4E7", "#1F2421"), height=28)
linux_badge.pack(side="right", padx=6)

linux_dot = ctk.CTkLabel(linux_badge, text="●", font=("Segoe UI", 10), text_color="#FF453A")
linux_dot.pack(side="left", padx=(10, 4), pady=2)

linux_text = ctk.CTkLabel(linux_badge, text="Recording on Linux", font=("Segoe UI", 11),
                          text_color=("#52525B", "#A1A1AA"))
linux_text.pack(side="left", padx=(0, 10), pady=2)

# -------- الفوتر --------
footer = ctk.CTkFrame(main_container, height=44, corner_radius=0, fg_color=BG)
footer.pack(side="bottom", fill="x")
footer.pack_propagate(False)

ctk.CTkFrame(main_container, height=3, corner_radius=0, fg_color=DIVIDER).pack(side="bottom", fill="x")

ctk.CTkLabel(footer, text=" Space ", font=("Consolas", 11), text_color=TEXT_MUTED,
             fg_color=("#E4E4E7", "#18181C"), corner_radius=4).pack(side="left", padx=(28, 8), pady=10)
ctk.CTkLabel(footer, text="Start or pause", font=("Segoe UI", 11),
             text_color=TEXT_MUTED).pack(side="left")
ctk.CTkLabel(footer, text="🔒  Voice stays on this device", font=("Segoe UI", 11),
             text_color=TEXT_MUTED).pack(side="right", padx=28)

# =====================================================================
# 9. منطقة المحتوى + الصفحات
# =====================================================================
content_area = ctk.CTkFrame(main_container, fg_color=BG, corner_radius=0)
content_area.pack(fill="both", expand=True)

# ---------- الصفحة الرئيسية ----------
home_page = ctk.CTkFrame(content_area, fg_color=BG, corner_radius=0)

inner_center = ctk.CTkFrame(home_page, fg_color="transparent")
inner_center.place(relx=0.5, rely=0.5, anchor="center")

orb_canvas = tk.Canvas(inner_center, width=380, height=280, bg=BG[1],
                       highlightthickness=0, cursor="hand2")
orb_canvas.pack()
orb_canvas.bind("<Button-1>", on_orb_click)

status_tag = ctk.CTkLabel(inner_center, text="●   L I S T E N I N G   N O W",
                          font=("Segoe UI", 9, "bold"), text_color="#FF453A")
status_tag.pack(pady=(2, 4))

main_title = ctk.CTkLabel(inner_center, text="I'm listening",
                          font=("Segoe UI", 30, "bold"), text_color=TEXT_MAIN)
main_title.pack(pady=(0, 4))

sub_title = ctk.CTkLabel(inner_center,
                         text="Speak naturally. GENO will turn your words into action.",
                         font=("Segoe UI", 12), text_color=("#71717A", "#6E6E77"))
sub_title.pack(pady=(0, 26))

suggestions_bar = ctk.CTkFrame(inner_center, fg_color="transparent")
suggestions_bar.pack(pady=4)

ctk.CTkLabel(suggestions_bar, text="TRY SAYING", font=("Segoe UI", 9, "bold"),
             text_color=TEXT_MUTED).pack(side="left", padx=(0, 12))

for cmd in ['"Open Firefox"', '"Read this screen"', '"What time is it?"']:
    chip = ctk.CTkButton(suggestions_bar, text=cmd, font=("Segoe UI", 11), height=30,
                         corner_radius=15, fg_color=("#FFFFFF", "#111114"),
                         hover_color=("#EDEDF0", "#1A1A1F"), border_width=1,
                         border_color=("#E4E4E7", "#232329"),
                         text_color=("#52525B", "#A1A1AA"),
                         command=lambda c=cmd: select_command(c))
    chip.pack(side="left", padx=5)


# ---------- باقي الصفحات ----------
def on_theme_change(mode):
    global last_canvas_mode
    last_canvas_mode = None  # الأنيميشن هيحدّث خلفية الكانفس في الفريم الجاي


pages["home"] = home_page
pages["history"] = create_empty_page(content_area, "History")
pages["terminal"] = create_empty_page(content_area, "Terminal")
pages["help"] = create_empty_page(content_area, "Help")
pages["settings"] = create_settings_page(content_area, on_theme_change=on_theme_change)

# =====================================================================
# 10. تشغيل البرنامج
# =====================================================================
app.bind("<space>", on_space_key)

show_page("home")
animate_home_orb()
app.mainloop()
