import math
import tkinter as tk
import customtkinter as ctk
from PIL import Image
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from database import DatabaseManager, UserPreferenceManager
    if not DatabaseManager.is_connected():
        DatabaseManager.connect()
    DB_AVAILABLE = True
except Exception:
    DB_AVAILABLE = False
from help_page import HelpPage
from terminal_page import TerminalPage
from history_page import HistoryPage
from settings_page import SettingsPage

# =====================================================================
# 1. إعدادات المظهر والنافذة (Window Setup)
# =====================================================================

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

app = ctk.CTk()
app.title("GENO - Voice Control")
app.geometry("1020x660")
app.minsize(900, 600)
# استخدام لون أسود فحمي مطابق للتصميم
app.configure(fg_color="#0B0B0D")

# =====================================================================
# 2. متغيرات التحكم (Global Variables)
# =====================================================================
# حالات النظام الأربعة: "waiting", "listening", "reasoning", "speaking"
system_status = "waiting"
# علو الصوت بالديسيبل (أقل من -11 يعني هدوء، حولين -11 أو أعلى يعني كلام)
current_gain = -60.0 

# المتغيرات دي بتاعة الرياضيات عشان نخلي الدوائر تلف والموجات تنبض
angle = 0.0
pulse_phase = 0.0

# القواميس دي (Dictionaries) بنخزن فيها أزرار القائمة الجانبية عشان نقدر نغير لونها بسهولة
sidebar_buttons = {}
sidebar_indicators = {}


# دالة ذكية لتحميل الأيقونات: بتجيب مكان ملف الكود الحقيقي على الجهاز وتدمجه مع مسار الصورة
# عشان الصور تشتغل معاك من أي مكان (سواء من جوه VS Code أو دبل كليك من بره) من غير ما تضرب Error
def load_safe_icon(path, size=(20, 20)):
    # 1. تحديد مسار الفولدر اللي موجود فيه ملف البايثون ده حالياً
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. دمج مسار الفولدر مع مسار الصورة عشان يطلع المسار الكامل المظبوط
    full_path = os.path.join(base_dir, path)
    
    # 3. التأكد إن الصورة موجودة فعلاً قبل ما يفتحها عشان البرنامج ميقفلش فجأة
    if os.path.exists(full_path):
        img = Image.open(full_path)
        return ctk.CTkImage(light_image=img, dark_image=img, size=size)
    return None

# =====================================================================
# 3. الدوال التفاعلية (Functions & Logic)
# =====================================================================

pages = {}

def switch_sidebar_tab(selected_name):
    """بتنور الزرار في السايد بار وبتبدل الصفحة المعروضة في نص الشاشة"""
    for name, btn in sidebar_buttons.items():
        if name == selected_name:
            btn.configure(fg_color="#1A1A1F", text_color="#FFFFFF")
            sidebar_indicators[name].configure(fg_color="#FF453A")
        else:
            btn.configure(fg_color="transparent", text_color="#6E6E77")
            sidebar_indicators[name].configure(fg_color="transparent")

        # لو الصفحة المطلوبة متسجلة في القاموس، اخفي كل الصفحات التانية واظهرها هي
        if selected_name in pages:
            for page_name, frame in pages.items():
                if page_name == selected_name:
                    if page_name == "home":
                        frame.place(relx=0.5, rely=0.5, anchor="center")
                    else:
                        # تحديث صفحة الهيستوري كل ما تفتحها عشان تعرض أحدث أوامر
                        if page_name == "history":
                            pages["history"].destroy()
                            pages["history"] = HistoryPage(center_frame, app)
                            pages["history"].pack(fill="both", expand=True)
                            continue
                        frame.pack(fill="both", expand=True)
                else:
                    frame.place_forget()
                    frame.pack_forget()
    
# =====================================================================
#   بالنافذة الرئيسية(Terminal, History, Settings) ربط دوال الصفحات   
# =====================================================================
app.command_history = []  # Historyقائمة لحفظ سجل الأوامر لصفحة 
def _write_boot_log():
    if hasattr(app, "terminal_log_box"):
        app.terminal_log_box.configure(state="normal")
        app.terminal_log_box.insert("end", "[GENO OS] Voice & CLI Subsystem Initialized...\n", "ok")
        app.terminal_log_box.insert("end", "Type a command below or click a quick chip above.\n\n", "dim")
        app.terminal_log_box.configure(state="disabled")

def run_command(cmd):
    cmd = cmd.strip()
    if not cmd:
        return
    # طباعة الأمر في شاشة التيرمينال
    if hasattr(app, "terminal_log_box"):
        app.terminal_log_box.configure(state="normal")
        app.terminal_log_box.insert("end", f"geno › {cmd}\n", "text")
        app.terminal_log_box.insert("end", f"  ✔ Executing: {cmd}...\n\n", "muted")
        app.terminal_log_box.see("end")
        app.terminal_log_box.configure(state="disabled")
    
    # تحديث شاشة الهوم الرئيسية لو الأمر جالها
    select_command(f'"{cmd}"')

def submit_terminal_command(event=None):
    if hasattr(app, "terminal_entry"):
        cmd = app.terminal_entry.get()
        app.terminal_entry.delete(0, "end")
        run_command(cmd)

def on_theme_change(new_mode):
    # تقدر تربط تغيير ألوان الهيدر والسايد بار هنا مستقبلاً لو حبيت تدعم الـ Light Mode
    pass

#  ربط الدوال بـ app عشان ملفات صاحبك تشوفها وتشتغل بيها علطول
app._write_boot_log = _write_boot_log
app.run_command = run_command
app.submit_terminal_command = submit_terminal_command
app.on_theme_change = on_theme_change  


def set_status(new_status: str):
    """بتستقبل الحالة من main.py وتغير النصوص والألوان في الواجهة"""
    global system_status
    valid_statuses = ("waiting", "listening", "reasoning", "speaking")
    if new_status not in valid_statuses:
        return
    system_status = new_status

    if new_status == "waiting":
        status_tag.configure(text="●   W A I T I N G", text_color="#6E6E77")
        main_title.configure(text="Ready when you are")
        sub_title.configure(text="Press the center button or speak to start.")
        linux_dot.configure(text_color="#10B981")
        linux_text.configure(text="Ready on Linux")
    elif new_status == "listening":
        status_tag.configure(text="●   L I S T E N I N G   N O W", text_color="#FF453A")
        main_title.configure(text="I'm listening")
        sub_title.configure(text="Speak naturally. GENO will turn your words into action.")
        linux_dot.configure(text_color="#FF453A")
        linux_text.configure(text="Recording on Linux")
    elif new_status == "reasoning":
        status_tag.configure(text="●   R E A S O N I N G", text_color="#F59E0B")
        main_title.configure(text="Thinking...")
        sub_title.configure(text="Processing your request and preparing action.")
        linux_dot.configure(text_color="#F59E0B")
        linux_text.configure(text="Processing on Linux")
    elif new_status == "speaking":
        status_tag.configure(text="●   S P E A K I N G", text_color="#3B82F6")
        main_title.configure(text="GENO is speaking")
        sub_title.configure(text="Delivering your response.")
        linux_dot.configure(text_color="#3B82F6")
        linux_text.configure(text="Speaking on Linux")


def set_gain(gain_value: float):
    """بتستقبل مستوى علو الصوت (dB) من محرك الصوت"""
    global current_gain
    try:
        current_gain = float(gain_value)
    except (TypeError, ValueError):
        pass


def toggle_listening():
    """لما تدوس على الدائرة أو Space، بتبدل بين waiting و listening"""
    if system_status == "waiting":
        set_status("listening")
    else:
        set_status("waiting")

def select_command(cmd_text):
    set_status("waiting")
    main_title.configure(text=cmd_text)
    sub_title.configure(text="Press the center button when you're ready.")    


# =====================================================================
# 4. دالة الرسم والأنيميشن (Animation Loop)
# =====================================================================
def animate_home_orb():
    global angle, pulse_phase
    orb_canvas.delete("all")
    cx, cy = 210, 155

    # حساب معامل علو الصوت بناءً على -11 dB
    # لو الصوت -50 (واطي) المعامل يقرب من 0.1، لو -11 يبقى حوالي 1.0، لو -2 (عالي) يوصل لـ 2.0
    voice_intensity = max(0.15, min(2.2, (current_gain + 35.0) / 24.0))

    if system_status == "listening":
        angle += 0.014
        pulse_phase += 0.14
        pulse = math.sin(pulse_phase) * (4.5 * voice_intensity)
        outer_halo_fill, outer_halo_border = "#130D10", "#281519"
        mid_halo_fill, mid_halo_border = "#1C1014", "#421B21"
        core_fill, core_outline = "#FF4B3E", "#FF6B5E"
        brain_stroke, wave_color, action_col = "#3A0D0B", "#1F0706", "#B93832"
        dot_color = "#FF453A"
    elif system_status == "reasoning":
        angle += 0.035  # بتلف أسرع وهو بيفكر
        pulse_phase += 0.18
        pulse = math.sin(pulse_phase) * 3.5
        outer_halo_fill, outer_halo_border = "#14110A", "#2E2310"
        mid_halo_fill, mid_halo_border = "#1F190E", "#4A3616"
        core_fill, core_outline = "#F59E0B", "#FBBF24"
        brain_stroke, wave_color, action_col = "#451A03", "#290F02", "#D97706"
        dot_color = "#F59E0B"
    elif system_status == "speaking":
        angle += 0.015
        pulse_phase += 0.20
        pulse = math.sin(pulse_phase) * (5.0 * max(0.8, voice_intensity))
        outer_halo_fill, outer_halo_border = "#0B111A", "#15253B"
        mid_halo_fill, mid_halo_border = "#101926", "#1E3A5F"
        core_fill, core_outline = "#3B82F6", "#60A5FA"
        brain_stroke, wave_color, action_col = "#0F172A", "#090D16", "#2563EB"
        dot_color = "#3B82F6"
    else:  # "waiting"
        angle += 0.004  # حركة بطيئة هادية في وضع الانتظار
        pulse = 0
        outer_halo_fill, outer_halo_border = "#0E0E11", "#19191E"
        mid_halo_fill, mid_halo_border = "#121216", "#222229"
        core_fill, core_outline = "#1C1C21", "#2C2C35"
        brain_stroke, wave_color, action_col = "#71717A", "#A1A1AA", "#52525B"
        dot_color = "#52525B"

    # الهالات الخارجية
    r_outer = 112 + pulse
    orb_canvas.create_oval(cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer, fill=outer_halo_fill, outline=outer_halo_border, width=1)
    
    r_mid = 86 + (pulse * 0.65)
    orb_canvas.create_oval(cx - r_mid, cy - r_mid, cx + r_mid, cy + r_mid, fill=mid_halo_fill, outline=mid_halo_border, width=1)

    # الكلمات الدوارة
    r_text = r_outer + 26
    orbit_words = [
        ("MIND", "#52525B", 0),
        ("VOICE", "#52525B", (2 * math.pi) / 3),
        ("ACTION", action_col, (4 * math.pi) / 3)
    ]
    for word, col, offset in orbit_words:
        wx = cx + r_text * math.cos(angle + offset)
        wy = cy + r_text * math.sin(angle + offset)
        orb_canvas.create_text(wx, wy, text=word, fill=col, font=("Segoe UI", 8, "bold"))

    # النقاط المدارية
    d1_x, d1_y = cx + r_outer * math.cos(angle), cy + r_outer * math.sin(angle)
    orb_canvas.create_oval(d1_x - 3, d1_y - 3, d1_x + 3, d1_y + 3, fill=dot_color, outline="")

    d2_x, d2_y = cx + r_mid * math.cos(-angle * 0.75 + 2.2), cy + r_mid * math.sin(-angle * 0.75 + 2.2)
    orb_canvas.create_oval(d2_x - 2.5, d2_y - 2.5, d2_x + 2.5, d2_y + 2.5, fill="#71717A" if system_status != "waiting" else "#3F3F46", outline="")

    # المخ
    r_core = 52 + (pulse * 0.2)
    orb_canvas.create_oval(cx - r_core, cy - r_core, cx + r_core, cy + r_core, fill=core_fill, outline=core_outline, width=1.5)

    bumps = [(cx - 17, cy - 11, 12), (cx - 22, cy, 12), (cx - 17, cy + 11, 12), (cx - 8, cy - 15, 11), (cx - 8, cy + 14, 11),
             (cx + 17, cy - 11, 12), (cx + 22, cy, 12), (cx + 17, cy + 11, 12), (cx + 8, cy - 15, 11), (cx + 8, cy + 14, 11)]
    for bx, by, br in bumps:
        orb_canvas.create_oval(bx - br, by - br, bx + br, by + br, fill=core_fill, outline=brain_stroke, width=1.6)
    for bx, by, br in bumps:
        orb_canvas.create_oval(bx - (br - 1.6), by - (br - 1.6), bx + (br - 1.6), by + (br - 1.6), fill=core_fill, outline="")

    # الموجات الـ 5 في النص (بتتفاعل مع current_gain)
    bars_x, base_h = [-12, -6, 0, 6, 12], [3.5, 8.5, 13.5, 8.5, 3.5]
    for i, dx in enumerate(bars_x):
        if system_status == "listening":
            # كل ما الصوت يقرب أو يعلى عن -11، الموجة تكبر أكتر
            dynamic_amp = 3.5 * voice_intensity
            h = max(2, min(22, base_h[i] * max(0.5, voice_intensity * 0.8) + math.sin(pulse_phase * 1.7 + i) * dynamic_amp))
        elif system_status == "speaking":
            h = max(2, base_h[i] + math.sin(pulse_phase * 2.0 + i) * 4.5)
        elif system_status == "reasoning":
            h = max(2, base_h[i] * 0.8 + math.cos(pulse_phase + i) * 2.0)
        else:  # waiting
            h = base_h[i] * 0.45
        orb_canvas.create_line(cx + dx, cy - h, cx + dx, cy + h, fill=wave_color, width=2.4, capstyle="round")

    app.after(30, animate_home_orb)

# =====================================================================
# 5. واجهة المستخدم - الشريط الجانبي (Sidebar)
# =====================================================================
# عمل إطار القائمة الجانبية
sidebar = ctk.CTkFrame(app, 
                       width=68, 
                       corner_radius=0, 
                       fg_color="#0B0B0D")
sidebar.pack(side="left", fill="y")
sidebar.pack_propagate(False)

# خط فاصل رفيع (2 بيكسل) بيفصل القائمة عن نص الشاشة
v_divider = ctk.CTkFrame(app, 
                         width=2, 
                         corner_radius=0, 
                         fg_color="#18181C")
v_divider.pack(side="left", fill="y")

#  (يمين قد شمال وفوق قد تحت)
logo_box = ctk.CTkFrame(sidebar, fg_color="transparent", width=68, height=68)
logo_box.pack(side="top")
logo_box.pack_propagate(False)

main_logo = load_safe_icon("icons/logo.png", size=(80, 80))
logo = ctk.CTkLabel(logo_box, text="", image=main_logo)
logo.place(relx=0.5, rely=0.5, anchor="center")

# خط فاصل تحت اللوجو
sidebar_sep = ctk.CTkFrame(sidebar, 
                           height=1, 
                           fg_color="#18181C")
sidebar_sep.pack(fill="x", pady=(0, 12))

# تحميل أيقوناتك
home_icon = load_safe_icon("icons/home.png")
history_icon = load_safe_icon("icons/history.png")
terminal_icon = load_safe_icon("icons/terminal.png")
help_icon = load_safe_icon("icons/help.png")
setting_icon = load_safe_icon("icons/setting.png")

# دالة بتبني الزرار وبتحط جنبه خط أحمر مخفي (عشان ننوره لما ندوس عليه)
def create_nav_item(name, icon_img, fallback_text, pack_side="top", pady_val=5):
    item_box = ctk.CTkFrame(sidebar, 
                            fg_color="transparent", 
                            width=68, 
                            height=44)
    item_box.pack(side=pack_side, pady=pady_val)
    item_box.pack_propagate(False)

    # ده الخط الأحمر (مخفي شفاف في البداية)
    indicator = ctk.CTkFrame(item_box, 
                             width=3, 
                             height=20, 
                             fg_color="transparent", 
                             corner_radius=2)
    indicator.place(x=0, rely=0.5, anchor="w")

    # ده الزرار نفسه (لو مفيش صورة بيحط الرمز النصي)
    btn = ctk.CTkButton(item_box, 
                        text="" if icon_img else fallback_text, 
                        image=icon_img,
                        font=("Segoe UI", 16), 
                        width=40, 
                        height=40, 
                        corner_radius=10,
                        fg_color="transparent", 
                        text_color="#6E6E77", 
                        hover_color="#16161A",
                        command=lambda: switch_sidebar_tab(name) # ربط الزرار بدالة التبديل
                        )
    btn.place(relx=0.5, rely=0.5, anchor="center")

    # بنحفظهم في القواميس عشان نوصلهم بسهولة بعدين
    sidebar_buttons[name] = btn
    sidebar_indicators[name] = indicator

# رص الأزرار في القائمة
create_nav_item("home", home_icon, "⌂", pack_side="top", pady_val=5)
create_nav_item("history", history_icon, "⟲", pack_side="top", pady_val=5)
create_nav_item("terminal", terminal_icon, "🖵", pack_side="top", pady_val=5)
create_nav_item("settings", setting_icon, "⚙", pack_side="bottom", pady_val=12)
create_nav_item("help", help_icon, "?", pack_side="bottom", pady_val=4)

# نخلي زرار الـ Home هو اللي منور أول ما البرنامج يفتح
switch_sidebar_tab("home")


# =====================================================================
# 6. واجهة المستخدم - الشريط العلوي والسفلي (Header & Footer)
# =====================================================================
# الحاوية اللي شايلة نص الشاشة كله (هيدر وفوتر ومنتصف)
home_container = ctk.CTkFrame(app, 
                              fg_color="#0B0B0D", 
                              corner_radius=0)
home_container.pack(side="left", fill="both", expand=True)

# -------- الشريط العلوي --------
header = ctk.CTkFrame(home_container, 
                      height=68, 
                      corner_radius=0, 
                      fg_color="#0B0B0D")
header.pack(side="top", fill="x")
header.pack_propagate(False)

# خط فاصل تحت الهيدر
header_divider = ctk.CTkFrame(home_container, 
                              height=3,
                              corner_radius=0, 
                              fg_color="#18181C")
header_divider.pack(side="top", fill="x")

# نصوص الترحيب على الشمال
welcome_box = ctk.CTkFrame(header, 
                           fg_color="transparent")
welcome_box.pack(side="left", padx=28, pady=12)

ctk.CTkLabel(welcome_box, 
             text="VOICE CONTROL", 
             font=("Segoe UI", 9, "bold"), 
             text_color="#52525B").pack(anchor="w")

# Welcome Party 
greeting_label = ctk.CTkLabel(welcome_box, 
                              text="Welcome Aboard", 
                              font=("Segoe UI", 15), 
                              text_color="#A1A1AA"  # لون رمادي شيك عشان يدي مساحة للاسم إنه ينور
                              )
greeting_label.pack(side="left", padx=(0, 0)) # مسافة 4 بيكسل بس بينه وبين الاسم

# قراءة الاسم المحفوظ في الداتابيز (لو مفيش اسم محفوظ يرجع "Visionary")
saved_name = "Visionary"
if DB_AVAILABLE:
    try:
        val = UserPreferenceManager.get_value("name", "Visionary")
        if val and val.strip() and val != "Enter your name...":
            saved_name = val.strip()
    except Exception:
        saved_name = "Visionary"

# حقل إدخال الاسم
user_input = ctk.CTkEntry(welcome_box,
                          placeholder_text="Enter your name...",
                          placeholder_text_color="#6E6E77",
                          font=("Segoe UI", 15),
                          text_color="#F5F5F7" if saved_name != "Visionary" else "#A1A1AA",
                          fg_color="transparent",
                          border_width=0,
                          width=170,
                          height=28)
user_input.pack(side="left",padx=(2, 0))
user_input.insert(0, saved_name)

# 1. أول ما تدوس بالماوس على Visionary تختفي وتظهر Enter your name...
def on_click(event):
    if user_input.get() == "Visionary":
        user_input.delete(0, "end")
        user_input.insert(0, "Enter your name...")
        user_input.configure(text_color="#6E6E77")
        user_input.icursor(0)

# 2. أول ما تكتب أول حرف، تتمسح Enter your name... ويكتب اسمك بالأبيض
def on_type(event):
    if user_input.get() == "Enter your name..." and event.char and event.char.isprintable():
        user_input.delete(0, "end")
        user_input.configure(text_color="#F5F5F7")

# 3. أول ما تدوس Enter أو تسيب المربع
def save_user_name(event=None):
    current_val = user_input.get().strip()
    if not current_val or current_val == "Enter your name...":
        user_input.delete(0, "end")
        user_input.insert(0, "Visionary")
        user_input.configure(text_color="#A1A1AA")
    else:
        user_input.configure(text_color="#F5F5F7")
        if current_val != "Visionary" and DB_AVAILABLE:
            try:
                UserPreferenceManager.set_preference("name", current_val)
            except Exception:
                pass
    if event and str(event.type) == "KeyPress":
        app.focus()

user_input.bind("<FocusIn>", on_click)
user_input.bind("<KeyPress>", on_type)
user_input.bind("<FocusOut>", save_user_name)
user_input.bind("<Return>", save_user_name)

# (يمين قد شمال وفوق قد تحت)
linux_badge = ctk.CTkFrame(header, 
                           fg_color="#111315", 
                           corner_radius=14, 
                           border_width=1, 
                           border_color="#1F2421", 
                           height=28) 
linux_badge.place(relx=1.0, rely=0.5, x=-25, anchor="e")

# >>> هدول المتغيرين اللي الفانكشن بتغير لونهم للـ أحمر أو الأخضر <<<
linux_dot = ctk.CTkLabel(linux_badge, 
                         text="●", 
                         font=("Segoe UI", 10), 
                         text_color="#FF453A") # بتبدأ أحمر لأن المايك شغال افتراضياً
linux_dot.pack(side="left", padx=(10, 4), pady=2)

linux_text = ctk.CTkLabel(linux_badge, 
                          text="Recording on Linux", 
                          font=("Segoe UI", 11), 
                          text_color="#A1A1AA")
linux_text.pack(side="left", padx=(0, 10), pady=2)


# -------- الشريط السفلي --------
footer = ctk.CTkFrame(home_container, 
                      height=44, 
                      corner_radius=0, 
                      fg_color="#0B0B0D")
footer.pack(side="bottom", fill="x")
footer.pack_propagate(False)

# خط فاصل فوق الفوتر
footer_divider = ctk.CTkFrame(home_container, 
                              height=3, 
                              corner_radius=0, 
                              fg_color="#18181C")
footer_divider.pack(side="bottom", fill="x")

# معلومات زرار المسطرة والخصوصية
ctk.CTkLabel(footer, 
             text=" Space ", 
             font=("Consolas", 11), 
             text_color="#52525B",
             corner_radius=4).pack(side="left", padx=(28, 8), pady=10)
ctk.CTkLabel(footer, 
             text="Start or pause", 
             font=("Segoe UI", 11), 
             text_color="#52525B").pack(side="left")
ctk.CTkLabel(footer, 
             text="🔒  Voice stays on this device", 
             font=("Segoe UI", 11), 
             text_color="#52525B").pack(side="right", padx=28)


# =====================================================================
# 7. واجهة المستخدم - منطقة الوسط والأنيميشن (Center Area)
# =====================================================================
center_frame = ctk.CTkFrame(home_container, 
                            fg_color="#0B0B0D", 
                            corner_radius=0)
center_frame.pack(fill="both", expand=True)

# الـ Frame ده وظيفته بس إنه يخلي كل حاجة متسنترة (Centered) في نص الشاشة بالمللي
inner_center = ctk.CTkFrame(center_frame, 
                            fg_color="transparent")
inner_center.place(relx=0.5, rely=0.5, anchor="center")

# لوحة الدائرة (Canvas) اللي هترسم فيها الدالة animate_home_orb
orb_canvas = tk.Canvas(inner_center, 
                       width=420, 
                       height=310, 
                       bg="#0B0B0D", 
                       highlightthickness=0, 
                       cursor="hand2")
orb_canvas.pack()
# لو دوسنا عليها بالماوس بتشغل دالة التبديل (إيقاف/تشغيل)
orb_canvas.bind("<Button-1>", lambda event: toggle_listening())

# نصوص الحالة المركزية
status_tag = ctk.CTkLabel(inner_center, 
                          text="●   L I S T E N I N G   N O W", 
                          font=("Segoe UI", 9, "bold"), 
                          text_color="#FF453A")
status_tag.pack(pady=(2, 4))

main_title = ctk.CTkLabel(inner_center, 
                          text="I'm listening", 
                          font=("Segoe UI", 30, "bold"), 
                          text_color="#FFFFFF")
main_title.pack(pady=(0, 4))

sub_title = ctk.CTkLabel(inner_center, 
                         text="Speak naturally. GENO will turn your words into action.", 
                         font=("Segoe UI", 12), 
                         text_color="#6E6E77")
sub_title.pack(pady=(0, 26))

# شريط الاقتراحات السفلي (TRY SAYING)
suggestions_bar = ctk.CTkFrame(inner_center, 
                               fg_color="transparent")
suggestions_bar.pack(pady=4)

ctk.CTkLabel(suggestions_bar, 
             text="TRY SAYING", 
             font=("Segoe UI", 9, "bold"), 
             text_color="#52525B").pack(side="left", padx=(0, 12))

#  select_command عمل أزرار الكلمات الـ 3 برمجياً وربطها بدالة 
for cmd in ['"Open Firefox"', '"Read this screen"', '"What time is it?"']:
    chip = ctk.CTkButton(suggestions_bar, 
                         text=cmd, 
                         font=("Segoe UI", 11), 
                         height=30, 
                         corner_radius=15,
                         fg_color="#111114", 
                         hover_color="#1A1A1F", 
                         border_width=1, 
                         border_color="#232329", 
                         text_color="#A1A1AA",
                         command=lambda c=cmd: select_command(c)
                         )
    chip.pack(side="left", padx=5)

pages["home"] = inner_center
pages["help"] = HelpPage(center_frame)
pages["history"] = HistoryPage(center_frame, app)
pages["terminal"] = TerminalPage(center_frame, app)
pages["settings"] = SettingsPage(center_frame, app)

# =====================================================================
# 8. ربط الكيبورد وتشغيل النظام
# =====================================================================
# ربط زرار الـ Space عشان يوقف ويشغل زيه زي الماوس
def on_space_press(event):
    if isinstance(app.focus_get(), (tk.Entry, ctk.CTkEntry)):
        return
    toggle_listening()

app.bind("<space>", on_space_press)
# بندي أمر الأنيميشن إنه يشتغل، وبعدين بنشغل البرنامج الأساسي
set_status("waiting")
animate_home_orb()
def run_gui():
    app.mainloop()

if __name__ == "__main__":
    run_gui()