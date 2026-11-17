import customtkinter as ctk
import os

def create_settings_page(parent, on_theme_change=None):
  # خزنت الالوان ف متغيرات عشان مش كل شوية اكتبهم
  PAGE_BG = ("#F4F4F5", "#0D0D0F")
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

  # 1. الهيدر العلوي: العناوين على اليسار + الترحيب وحفظ الاسم على اليمين
  
  top_header_row = ctk.CTkFrame(container, fg_color="transparent")
  top_header_row.pack(fill="x", pady=(0, 22))

  # --- أ) الجزء الأيسر: العناوين (PREFERENCES -> Settings -> Subtitle) ---
  titles_col = ctk.CTkFrame(top_header_row, fg_color="transparent")
  titles_col.pack(side="left", anchor="n")

  pref_lbl = ctk.CTkLabel(
      titles_col,
      text="P R E F E R E N C E S",
      font=("Arial", 10, "bold"),
      text_color=TEXT_SUB,
  )
  pref_lbl.pack(anchor="w")

  title_lbl = ctk.CTkLabel(
      titles_col,
      text="Settings",
      font=("Arial", 32, "bold"),
      text_color=TEXT_MAIN,
  )
  title_lbl.pack(anchor="w", pady=(2, 2))

  sub_lbl = ctk.CTkLabel(
      titles_col,
      text="Tune How GENO Listens, Speaks, And Starts.",
      font=("Arial", 13),
      text_color=TEXT_SUB,
  )
  sub_lbl.pack(anchor="w")

  # --- ب) الجزء الأيمن: خانة الترحيب وحفظ الاسم الدائم ---
  NAME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_name.txt")

  def load_saved_name():
    if os.path.exists(NAME_FILE):
      with open(NAME_FILE, "r", encoding="utf-8") as f:
        saved = f.read().strip()
        if saved:
          return saved
    return "Enter your name..."

  def save_name_to_file(name_val):
    with open(NAME_FILE, "w", encoding="utf-8") as f:
      f.write(name_val)

  welcome_box = ctk.CTkFrame(
      top_header_row,
      fg_color=CARD_BG,
      corner_radius=12,
      border_width=1,
      border_color=CARD_BORDER,
  )
  welcome_box.pack(side="right", anchor="ne", ipadx=14, ipady=8)

  ctk.CTkLabel(
      welcome_box,
      text="VOICE CONTROL",
      font=("Arial", 9, "bold"),
      text_color=TEXT_SUB,
  ).pack(anchor="w", padx=14, pady=(6, 0))

  name_row = ctk.CTkFrame(welcome_box, fg_color="transparent")
  name_row.pack(anchor="w", padx=14, pady=(0, 6))

  greeting_label = ctk.CTkLabel(
      name_row,
      text="Welcome Aboard ",
      font=("Arial", 15),
      text_color=TEXT_SUB,
  )
  greeting_label.pack(side="left")

  NAME_HINT_COLOR = ("#9CA3AF", "#71717A")

  user_input = ctk.CTkEntry(
      name_row,
      font=("Arial", 15, "bold"),
      text_color=TEXT_MAIN,
      fg_color="transparent",
      border_width=0,
      width=140,
      height=28,
  )
  user_input.pack(side="left")
  user_input.insert(0, load_saved_name())

  def on_click(event):
    current = user_input.get()
    if current in ("Visionary", "Enter your name..."):
      user_input.delete(0, "end")
    else:
      user_input.select_range(0, "end")

  def on_type(event):
    if user_input.get() == "Enter your name..." and event.char:
      user_input.delete(0, "end")
    user_input.configure(text_color=TEXT_MAIN)

  def on_save_enter(event=None):
    val = user_input.get().strip()
    if not val or val == "Enter your name...":
      saved = load_saved_name()
      user_input.delete(0, "end")
      user_input.insert(0, saved)
      user_input.configure(text_color=TEXT_MAIN)
    else:
      save_name_to_file(val)
      user_input.configure(text_color=TEXT_MAIN)
    # إزالة مؤشر الكتابة من الخانة بعد الحفظ بـ Enter
    settings_frame.focus_set()

  user_input.bind("<FocusIn>", on_click)
  user_input.bind("<KeyPress>", on_type)
  user_input.bind("<Return>", on_save_enter)   # يحفظ عند الضغط على Enter
  user_input.bind("<FocusOut>", on_save_enter) # يحفظ أيضاً لو ضغط بالماوس خارج الخانة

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
  voice_card.grid(
      row=0, column=0, sticky="new", padx=(0, 10), ipadx=10, ipady=12
  )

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

  # لحفظ أزرار النبرة في قاموس لتسهيل التبديل بينهم
  tone_buttons = {}

  def select_tone(selected_name):
    for name, btn in tone_buttons.items():
      if name == selected_name:
        btn.configure(
            fg_color=ACCENT_RED,
            text_color=("#FFFFFF", "#0D0D0F"),
            hover_color="#E04840",
        )
      else:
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
      height=18,  # قطر الدائرة 18 بيكسل
      border_width=5,  # يجعل الشريط الخلفي رفيعاً لتبرز الدائرة فوقه وتحته
      border_color="transparent",
      button_length=0,  # صفر ليمنع تمدد الزر لمستطيل وتغلق نصفي الدائرة على بعضهما
      button_corner_radius=9,  # نصف القطر (9 + 9 = 18) لتكوين دائرة مثالية
      corner_radius=9,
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
      height=18,  # قطر الدائرة 18 بيكسل
      border_width=5,  # يجعل الشريط الخلفي رفيعاً لتبرز الدائرة فوقه وتحته
      border_color="transparent",
      button_length=0,  # صفر ليمنع تمدد الزر لمستطيل وتغلق نصفي الدائرة على بعضهما
      button_corner_radius=9,  # نصف القطر (9 + 9 = 18) لتكوين دائرة مثالية
      corner_radius=9,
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
        button_color=("#18181B", "#FFFFFF"),
        button_hover_color=("#27272A", "#E4E4E7"),
    )
    sw.pack(side="right", padx=(10, 0))

    if default_on:
      sw.select()
    else:
      sw.deselect()

    if show_divider:
      divider = ctk.CTkFrame(
          parent_card,
          height=2,
          corner_radius=0,
          fg_color=("#D4D4D8", "#27272A"),
      )
      divider.pack(fill="x", padx=22, pady=4)
      divider.pack_propagate(False)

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

# الكارت الثالث (يمين): SYSTEM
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
      show_divider=True,   # هذا الخط سيبقى موجوداً بين العنصر الأول والثاني
  )
  create_switch_item(
      system_card,
      "Launch at login",
      "Ready as soon as you sign in",
      default_on=False,
      show_divider=False,  #  خليناها False ليختفي الخط الفاصل الذي فوق Appearance فقط
  )

  #  صف زر تغيير المود (مخفي مؤقتاً) 
  mode_row = ctk.CTkFrame(system_card, fg_color="transparent")
  # mode_row.pack(fill="x", padx=22, pady=10)  هنا ليختفي قسم المود بالكامل مؤقتاً

  mode_text_col = ctk.CTkFrame(mode_row, fg_color="transparent")
  mode_text_col.pack(side="left", fill="x", expand=True)

  ctk.CTkLabel(
      mode_text_col,
      text="Appearance",
      font=("Arial", 13, "bold"),
      text_color=TEXT_MAIN,
  ).pack(anchor="w")
  mode_status_lbl = ctk.CTkLabel(
      mode_text_col,
      text="Dark theme active",
      font=("Arial", 11),
      text_color=TEXT_SUB,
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


# هذا الجزء هو المسؤول عن فتح النافذة عند تشغيل الملف بمفرده
if __name__ == "__main__":
  print("Starting Settings Page GUI...")
  ctk.set_appearance_mode("Dark")
  test_app = ctk.CTk()
  test_app.title("GENO - Settings Page Preview")
  test_app.geometry("950x620")
  test_app.configure(fg_color=("#F4F4F5", "#0D0D0F"))

  page = create_settings_page(test_app)
  page.pack(fill="both", expand=True)

  test_app.mainloop()