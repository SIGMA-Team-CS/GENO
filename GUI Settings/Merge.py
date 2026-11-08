import customtkinter as ctk
from PIL import Image
from GUI_Settings import create_settings_page
# 1. إعدادات المظهر العام (الوضع الداكن)
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# 2. إنشاء النافذة الرئيسية
app = ctk.CTk()
app.title("GENO - Voice Control OS")
app.geometry("950x620")
app.configure(fg_color="#0D0D0F")

# متغير لتتبع حالة الاستماع (شغال أو متوقف)
is_listening = True

# =====================================================================
# الدوال التفاعلية (Functions) - لتغيير حالة الشاشة عند الضغط
# =====================================================================

def toggle_listening():
    """دالة تشغيل وإيقاف الاستماع عند الضغط على الزر الدائري أو مسطرة المسافة"""
    global is_listening
    if is_listening:
        is_listening = False
        # تحويل الألوان للوضع المتوقف (الرمادي الداكن كما في الفيديو)
        outer_ring.configure(fg_color="#111114",
                              border_color="#1E1E24")
        core_btn.configure(fg_color="#1C1C21", 
                           hover_color="#27272A", 
                           border_color="#2E2E36")
        status_tag.configure(text="●   V O I C E   I N P U T   P A U S E D", 
                             text_color="#6E6E77")
        main_title.configure(text="Listening paused")
        sub_title.configure(text="Press the center button when you're ready.")
    else:
        is_listening = True
        # إرجاع الألوان للوضع النشط (الأحمر المضيء)
        outer_ring.configure(fg_color="#1A1114", 
                             border_color="#3A1A20")
        core_btn.configure(fg_color="#FF453A", 
                           hover_color="#E0352B", 
                           border_color="#FF695E")
        status_tag.configure(text="●   L I S T E N I N G   N O W", 
                             text_color="#FF453A")
        main_title.configure(text="I'm listening")
        sub_title.configure(text="Speak naturally. GENO will turn your words into action.")

def select_command(cmd_text):
    """دالة تنفذ حركة الفيديو عند الضغط على أحد أزرار الاقتراحات الثلاثة"""
    global is_listening
    is_listening = False
    outer_ring.configure(fg_color="#111114", 
                         border_color="#1E1E24")
    core_btn.configure(fg_color="#1C1C21", 
                       hover_color="#27272A", 
                       border_color="#2E2E36")
    status_tag.configure(text="●   V O I C E   I N P U T   P A U S E D", 
                         text_color="#6E6E77")
    main_title.configure(text=cmd_text)  # عرض اسم الأمر المختار في المنتصف
    sub_title.configure(text="Press the center button when you're ready.")


# =====================================================================
# تقسيم الواجهة باستخدام الإطارات الأساسية (CTkFrame)
# =====================================================================

# --- أولاً: القائمة الجانبية الرفيعة على اليسار (Sidebar) ---
sidebar = ctk.CTkFrame(app, 
                       width=250, 
                       corner_radius=0, 
                       fg_color="#0D0D0F", 
                       border_width=2, 
                       border_color="#1C1C21")
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

logo_label = ctk.CTkLabel(sidebar, 
                          text="G", 
                          font=("Segoe UI ", 60 ), 
                          text_color="#FFFFFF")
logo_label.pack(pady=(18, 25))

# أزرار التنقل في القائمة الجانبية


# Load sidebar icons
home_icon = ctk.CTkImage(
    light_image=Image.open("icons/history.jpeg"),
    dark_image=Image.open("icons/history.jpeg"),
    size=(24, 24)
)

history_icon = ctk.CTkImage(
    light_image=Image.open("icons/home.jpeg"),
    dark_image=Image.open("icons/home.jpeg"),
    size=(24, 24)
)

terminal_icon = ctk.CTkImage(
    light_image=Image.open("icons/terminal.jpeg"),
    dark_image=Image.open("icons/terminal.jpeg"),
    size=(24, 24)
)

# Home Button
home_btn = ctk.CTkButton(sidebar, 
                         text="",
                         image = home_icon, 
                         width=40, 
                         height=40, 
                         corner_radius=10, 
                         fg_color="#1C1C21", 
                         hover_color="#27272A")
home_btn.pack(pady=6)

# History Button
history_btn = ctk.CTkButton(sidebar, 
                            text="",
                            image = history_icon, 
                            width=40, 
                            height=40, 
                            corner_radius=10, 
                            fg_color="transparent", 
                            text_color="#6E6E77", 
                            hover_color="#1C1C21")
history_btn.pack(pady=6)

# Terminal Button
terminal_icon = ctk.CTkButton(sidebar, 
                           text="",
                           image = terminal_icon, 
                           width=40, 
                           height=40, 
                           corner_radius=10, 
                           fg_color="transparent", 
                           text_color="#6E6E77", 
                           hover_color="#1C1C21")
terminal_icon.pack(pady=6)

settings_btn = ctk.CTkButton(sidebar, 
                             text="⚙", 
                             width=40, 
                             height=40, 
                             corner_radius=10, 
                             fg_color="transparent", 
                             text_color="#6E6E77", 
                             hover_color="#1C1C21")
settings_btn.pack(side="bottom", pady=12)

help_btn = ctk.CTkButton(sidebar, 
                         text="?", 
                         width=40, 
                         height=40, 
                         corner_radius=10, 
                         fg_color="transparent", 
                         text_color="#6E6E77", 
                         hover_color="#1C1C21")
help_btn.pack(side="bottom", pady=4)


# --- ثانياً: الشريط العلوي (Top Header) ---
header = ctk.CTkFrame(app, 
                      height=70, 
                      corner_radius=0, 
                      fg_color="#0D0D0F", 
                      border_width=1, 
                      border_color="#1C1C21")
header.pack(side="top", fill="x")
header.pack_propagate(False)

welcome_box = ctk.CTkFrame(header, 
                           fg_color="transparent")
welcome_box.pack(side="left", padx=25, pady=12)

vc_title = ctk.CTkLabel(welcome_box, 
                        text="VOICE CONTROL", 
                        font=("Arial", 10, "bold"), 
                        text_color="#6E6E77")
vc_title.pack(anchor="w")

user_title = ctk.CTkLabel(welcome_box, 
                          text="Welcome Abo Gaber", 
                          font=("Arial", 16, "bold"), 
                          text_color="#FFFFFF")
user_title.pack(anchor="w")

lang_btn = ctk.CTkButton(header, 
                         text="AR", 
                         width=35, 
                         height=35, 
                         corner_radius=6, 
                         fg_color="#E4E4E7", 
                         text_color="#0D0D0F", 
                         hover_color="#D4D4D8", 
                         font=("Arial", 11, "bold"))
lang_btn.pack(side="right", padx=(10, 25))

linux_ready = ctk.CTkLabel(header, 
                           text="●  Ready on Linux", 
                           font=("Arial", 12), 
                           text_color="#A34709")
linux_ready.pack(side="right", padx=10)


# --- ثالثاً: الشريط السفلي (Bottom Footer) ---
footer = ctk.CTkFrame(app, 
                      height=45, 
                      corner_radius=0, 
                      fg_color="#0D0D0F", 
                      border_width=1, 
                      border_color="#1C1C21")
footer.pack(side="bottom", fill="x")
footer.pack_propagate(False)

space_badge = ctk.CTkLabel(footer, 
                           text=" Space ", 
                           font=("Consolas", 11), 
                           fg_color="#1C1C21", 
                           text_color="#A1A1AA", 
                           corner_radius=4)
space_badge.pack(side="left", padx=(25, 8), pady=10)

space_hint = ctk.CTkLabel(footer, 
                          text="Start or pause", 
                          font=("Arial", 11), 
                          text_color="#52525B")
space_hint.pack(side="left")

privacy_lbl = ctk.CTkLabel(footer, 
                           text="🔒  Voice stays on this device", 
                           font=("Arial", 11), 
                           text_color="#52525B")
privacy_lbl.pack(side="right", padx=25)


# --- رابعاً: منطقة العمل الوسطى (Center Area) ---
center_frame = ctk.CTkFrame(app, 
                            fg_color="#0D0D0F", 
                            corner_radius=0)
center_frame.pack(fill="both", expand=True)

# 1. الدائرة الخارجية (الهالة المحيطة بالزر) باستخدام CTkFrame دائري
outer_ring = ctk.CTkFrame(center_frame, 
                          width=180, 
                          height=180, 
                          corner_radius=90,
                          fg_color="#1A1114", 
                          border_width=2, 
                          border_color="#3A1A20")
outer_ring.pack(pady=(55, 20))
outer_ring.pack_propagate(False)

# 2. الزر الأحمر الدائري في المنتصف
core_btn = ctk.CTkButton(outer_ring,
                         text="🧠",
                         font=("Arial", 38),
                         width=120, 
                         height=120, 
                         corner_radius=60,
                         fg_color="#FF453A", 
                         hover_color="#E0352B",
                         border_width=2, 
                         border_color="#FF695E",
                         command=toggle_listening)
    
core_btn.pack(expand=True)

# 3. نصوص الحالة في المنتصف
status_tag = ctk.CTkLabel(center_frame, 
                          text="●   L I S T E N I N G   N O W", 
                          font=("Arial", 10, "bold"), 
                          text_color="#FF453A")
status_tag.pack(pady=(5, 2))

main_title = ctk.CTkLabel(center_frame, 
                          text="I'm listening", 
                          font=("Arial", 28, "bold"), 
                          text_color="#FFFFFF")
main_title.pack(pady=4)

sub_title = ctk.CTkLabel(center_frame, 
                         text="Speak naturally. GENO will turn your words into action.", 
                         font=("Arial", 12), 
                         text_color="#6E6E77")
sub_title.pack(pady=(2, 28))

# 4. إطار أزرار الاقتراحات السفلية (TRY SAYING)
suggestions_bar = ctk.CTkFrame(center_frame, 
                               fg_color="transparent")
suggestions_bar.pack(pady=5)

try_lbl = ctk.CTkLabel(suggestions_bar, 
                       text="TRY SAYING", 
                       font=("Arial", 10, "bold"), 
                       text_color="#52525B")
try_lbl.pack(side="left", padx=(0, 10))

# الأزرار الثلاثة التفاعلية كما في الفيديو
btn_firefox = ctk.CTkButton(suggestions_bar, 
                            text='"Open Firefox"', 
                            font=("Arial", 11),
                            height=32, 
                            corner_radius=16, 
                            fg_color="#121215", 
                            hover_color="#1C1C21",
                            border_width=1, 
                            border_color="#27272A", 
                            text_color="#A1A1AA",
                            command=lambda: select_command('"Open Firefox"'))
btn_firefox.pack(side="left", padx=5)

btn_read = ctk.CTkButton(suggestions_bar, 
                         text='"Read this screen"', 
                         font=("Arial", 11),
                         height=32, 
                         corner_radius=16, 
                         fg_color="#121215", 
                         hover_color="#1C1C21",
                         border_width=1, 
                         border_color="#27272A", 
                         text_color="#A1A1AA",
                         command=lambda: select_command('"Read this screen"'))
btn_read.pack(side="left", padx=5)

btn_time = ctk.CTkButton(suggestions_bar, 
                         text='"What time is it?"', 
                         font=("Arial", 11),
                         height=32, 
                         corner_radius=16, 
                         fg_color="#121215", 
                         hover_color="#1C1C21",
                         border_width=1, 
                         border_color="#27272A", 
                         text_color="#A1A1AA",
                         command=lambda: select_command('"What time is it?"'))
btn_time.pack(side="left", padx=5)

# ربط زر المسطرة (Space) بالتشغيل والإيقاف
app.bind("<space>", lambda event: toggle_listening())

# تشغيل البرنامج
# دالة تغير ألوان شاشة صديقك لما تدوس على زرار المود في الإعدادات
def update_main_app_theme(mode):
  if mode == "Light":
    app.configure(fg_color="#F4F4F5")
    sidebar.configure(fg_color="#FFFFFF", border_color="#E4E4E7")
    header.configure(fg_color="#FFFFFF", border_color="#E4E4E7")
    footer.configure(fg_color="#FFFFFF", border_color="#E4E4E7")
    center_frame.configure(fg_color="#F4F4F5")
    logo_label.configure(text_color="#18181B")
    user_title.configure(text_color="#18181B")
    main_title.configure(text_color="#18181B")
  else:
    app.configure(fg_color="#0D0D0F")
    sidebar.configure(fg_color="#0D0D0F", border_color="#1C1C21")
    header.configure(fg_color="#0D0D0F", border_color="#1C1C21")
    footer.configure(fg_color="#0D0D0F", border_color="#1C1C21")
    center_frame.configure(fg_color="#0D0D0F")
    logo_label.configure(text_color="#FFFFFF")
    user_title.configure(text_color="#FFFFFF")
    main_title.configure(text_color="#FFFFFF")


# إنشاء صفحة الإعدادات وتمرير دالة تحديث الألوان لها
settings_frame = create_settings_page(app, on_theme_change=update_main_app_theme)


def show_home_page():
  settings_frame.pack_forget()
  center_frame.pack(fill="both", expand=True)
  home_btn.configure(fg_color=("#E4E4E7", "#1C1C21"))
  settings_btn.configure(fg_color="transparent")


def show_settings_page():
  center_frame.pack_forget()
  settings_frame.pack(fill="both", expand=True)
  settings_btn.configure(fg_color=("#E4E4E7", "#1C1C21"))
  home_btn.configure(fg_color="transparent")


home_btn.configure(command=show_home_page)
settings_btn.configure(command=show_settings_page)
app.mainloop()