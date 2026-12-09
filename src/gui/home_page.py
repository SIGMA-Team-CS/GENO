from collections import deque
from typing import Optional
import math
import platform
import queue
import threading
import time
import tkinter as tk
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageTk
import os, sys

FONT_UI = "Segoe UI" if platform.system() == "Windows" else "Noto Sans"
FONT_MONO = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"
try:
    from ipc import GenoIPCClient
except Exception:
    GenoIPCClient = None
from gui.rtl import fix_arabic, has_arabic, install_linux_entry_bindings
from paths import ensure_desktop_entry, get_app_icon_path, get_asset_path

DB_AVAILABLE = False


def _save_pref_async(key: str, value: str) -> None:
    """Persist a user preference to SQLite off the Tk main thread."""
    def _worker() -> None:
        try:
            from database import DatabaseManager, UserPreferenceManager
            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            UserPreferenceManager.set_preference(key, value)
        except Exception:
            pass
    threading.Thread(target=_worker, name=f"geno-pref-{key}", daemon=True).start()


# =====================================================================
# 1. إعدادات المظهر والنافذة (Window Setup)
# =====================================================================

if os.environ.get("GENO_DESKTOP_READY") != "1":
    ensure_desktop_entry(sys.executable)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

app = ctk.CTk(baseName="geno", className="Geno")
app.title("GENO - Voice Control")
app.geometry("1020x660")
app.minsize(900, 600)
# استخدام لون أسود فحمي مطابق للتصميم
app.configure(fg_color="#0B0B0D")
install_linux_entry_bindings(app)


def _apply_window_icon() -> None:
    """Set multi-size EWMH `_NET_WM_ICON` so Dock/Taskbar always displays GENO's logo (never a gear)."""
    try:
        icon_path = get_app_icon_path()
        if not icon_path.is_file():
            return
        base_img = Image.open(icon_path).convert("RGBA")
        resample = getattr(Image, "Resampling", Image).LANCZOS
        icons = []
        for sz in (256, 128, 64, 48):
            resized = base_img if base_img.size == (sz, sz) else base_img.resize((sz, sz), resample)
            icons.append(ImageTk.PhotoImage(resized, master=app))
        app._window_icons = icons  # keep strong references so GC never clears them
        app.wm_iconphoto(True, *icons)
    except Exception:
        pass


_apply_window_icon()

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
badge_pulse_phase = 0.0

# القواميس دي (Dictionaries) بنخزن فيها أزرار القائمة الجانبية عشان نقدر نغير لونها بسهولة
sidebar_buttons = {}
sidebar_indicators = {}


# دالة ذكية لتحميل الأيقونات بسرعة: بتصغّر الصورة مرة واحدة لـ 2x حجم العرض بدل ما CustomTkinter يعمل LANCZOS على 500x500 كل مرة
def load_safe_icon(path, size=(20, 20)):
    full_path = path if os.path.isabs(path) else str(get_asset_path(path))
    if not os.path.exists(full_path):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        full_path = os.path.join(base_dir, path)
    if os.path.exists(full_path):
        img = Image.open(full_path).convert("RGBA")
        target = (max(1, size[0] * 2), max(1, size[1] * 2))
        if img.width > target[0] or img.height > target[1]:
            img.thumbnail(target, getattr(Image, "Resampling", Image).BILINEAR)
        return ctk.CTkImage(light_image=img, dark_image=img, size=size)
    return None

# =====================================================================
# 3. الدوال التفاعلية (Functions & Logic)
# =====================================================================

pages = {}
_log_buffer: "deque[dict]" = deque(maxlen=300)
_cached_history_sessions = None
_history_hydrated: bool = False
_history_reload_inflight: bool = False
_history_reload_queued: bool = False
_user_edited_name: bool = False
_last_response_ts: float = 0.0
_cached_user_name: str = ""


def _reload_history_async() -> None:
    """Fetch history rows from SQLite in a background thread without blocking Tk."""
    global _history_reload_inflight, _history_reload_queued
    if _history_reload_inflight:
        _history_reload_queued = True
        return
    _history_reload_inflight = True
    _history_reload_queued = False

    def _worker() -> None:
        try:
            from gui.history_page import HistoryBackend
            sessions = HistoryBackend.fetch_sessions_from_sqlite()
            _gui_event_queue.put({"event": "history_loaded", "sessions": sessions})
        except Exception:
            _gui_event_queue.put({"event": "history_loaded", "sessions": None})

    threading.Thread(target=_worker, name="geno-gui-history-load", daemon=True).start()


def _ensure_page(page_name: str):
    """Lazily import & build secondary pages on first click so startup stays instant."""
    if page_name in pages:
        return pages[page_name]
    if "center_frame" not in globals():
        return None

    if page_name == "help":
        from gui.help_page import HelpPage
        pages["help"] = HelpPage(center_frame)
    elif page_name == "history":
        from gui.history_page import HistoryPage

        def run_history_command(cmd):
            switch_sidebar_tab("home")
            app.run_command(cmd)

        pages["history"] = HistoryPage(
            center_frame,
            on_run_again=run_history_command,
            defer_load=not _history_hydrated,
            initial_sessions=_cached_history_sessions if _history_hydrated else None,
        )
        if not _history_hydrated:
            _reload_history_async()
    elif page_name == "terminal":
        from gui.terminal_page import TerminalPage
        t_page = TerminalPage(center_frame, app)
        pages["terminal"] = t_page
        if _log_buffer:
            t_page.load_logs_from_db(list(_log_buffer))
    elif page_name == "settings":
        from gui.settings_page import GenoSettingsPage

        def on_settings_plan_changed(new_plan_id):
            plan_display = "Echo" if new_plan_id == "echo_plan" else "Free"
            _sync_header_upgrade_visibility(new_plan_id == "echo_plan")
            if "help" in pages and hasattr(pages["help"], "set_subscription_plan"):
                pages["help"].set_subscription_plan(plan_display)

        pages["settings"] = GenoSettingsPage(
            center_frame,
            on_plan_changed=on_settings_plan_changed,
            on_require_login=lambda: open_auth_page("login"),
            on_start_echo_checkout=start_echo_checkout_flow,
            on_sys_deps_changed=_refresh_header_deps_async,
        )

    return pages.get(page_name)


def switch_sidebar_tab(selected_name):
    """بتنور الزرار في السايد بار وبتبدل الصفحة المعروضة في نص الشاشة"""
    global _history_dirty
    for name, btn in sidebar_buttons.items():
        if name == selected_name:
            btn.configure(fg_color="#1A1A1F", text_color="#FFFFFF")
            sidebar_indicators[name].configure(fg_color="#FF453A")
        else:
            btn.configure(fg_color="transparent", text_color="#6E6E77")
            sidebar_indicators[name].configure(fg_color="transparent")

    target = _ensure_page(selected_name)
    # إظهار الصفحة المطلوبة مرة واحدة فقط بدون تكرار
    if target is not None:
        for page_name, frame in pages.items():
            if page_name == selected_name:
                if page_name == "home":
                    frame.place(relx=0.5, rely=0.5, anchor="center")
                else:
                    frame.pack(fill="both", expand=True)
            else:
                frame.place_forget()
                frame.pack_forget()
        if selected_name == "history":
            if hasattr(target, "ensure_rendered"):
                target.ensure_rendered()
            if _history_dirty:
                _history_dirty = False
                _reload_history_async()
    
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

_gui_event_queue: "queue.Queue[dict]" = queue.Queue()
_history_dirty: bool = False


def run_command(cmd):
    cmd = (cmd or "").strip().strip('"')
    if not cmd:
        return

    # إرسال الأمر إلى LangChain AI Agent في الـ Background Services Process عبر IPC بدون تجميد الواجهة
    if GenoIPCClient is not None:
        def _send():
            client = GenoIPCClient()
            reply = client.send_text(cmd, speak=True)
            if not reply or not reply.get("ok"):
                # لو الـ daemon لسه بيفتح أو مش شغال، نشغّله ونعيد الإرسال تلقائياً
                try:
                    from app import ensure_background_daemon_running
                    if ensure_background_daemon_running(wait_seconds=5.0):
                        reply = client.send_text(cmd, speak=True)
                except Exception:
                    pass
            if not reply or not reply.get("ok"):
                _gui_event_queue.put(
                    {
                        "event": "command_failed",
                        "message": "GENO Background Service is not running.",
                    }
                )

        threading.Thread(target=_send, name="geno-gui-send-cmd", daemon=True).start()

    set_status("reasoning", detail="Sending command to GENO AI Agent...")
    main_title.configure(text=fix_arabic(f'"{cmd}"', max_line_chars=38))
    sub_title.configure(text="Running through GENO LangChain Agent...")

def submit_terminal_command(event=None):
    if hasattr(app, "terminal_entry"):
        cmd = app.terminal_entry.get()
        app.terminal_entry.delete(0, "end")
        run_command(cmd)

def on_theme_change(new_mode):
    # تقدر تربط تغيير ألوان الهيدر والسايد بار هنا مستقبلاً لو حبيت تدعم الـ Light Mode
    pass

upgrade_overlay = None

def _sync_header_upgrade_visibility(is_echo: bool):
    """Hide the header `Upgrade` button when user already has GENO Echo; show it on Free."""
    try:
        if "upgrade_btn" not in globals() or not upgrade_btn.winfo_exists():
            return
        if is_echo:
            if upgrade_btn.winfo_ismapped():
                upgrade_btn.pack_forget()
        else:
            if not upgrade_btn.winfo_ismapped():
                upgrade_btn.pack(side="left", padx=(0, 14), pady=(22, 0), before=auth_column)
    except Exception:
        pass


def apply_selected_plan(plan_key, *, ends_at: Optional[str] = None):
    """تحديث الباقة في الهيدر وصفحة الإعدادات وصفحة المعلومات في نفس اللحظة"""
    is_echo = plan_key == "echo"
    plan_id = "echo_plan" if is_echo else "free_plan"
    plan_display = "Echo" if is_echo else "Free"
    clean_ends = "" if not is_echo else ends_at

    _sync_header_upgrade_visibility(is_echo)

    if "settings" in pages and hasattr(pages["settings"], "sync_plan_ui"):
        pages["settings"].sync_plan_ui(plan_id, ends_at=clean_ends)

    if "help" in pages and hasattr(pages["help"], "set_subscription_plan"):
        pages["help"].set_subscription_plan(plan_display)


_checkout_bar_frame = None
_checkout_cooldown_timer = None
_checkout_verify_inflight = False
_checkout_active_invoice_id = ""


def _dismiss_checkout_bar() -> None:
    """Close the floating payment verification bar cleanly without restarting GENO."""
    global _checkout_bar_frame, _checkout_cooldown_timer, _checkout_active_invoice_id
    _checkout_active_invoice_id = ""
    if _checkout_cooldown_timer is not None:
        try:
            app.after_cancel(_checkout_cooldown_timer)
        except Exception:
            pass
        _checkout_cooldown_timer = None
    if _checkout_bar_frame is not None and _checkout_bar_frame.winfo_exists():
        _checkout_bar_frame.destroy()
    _checkout_bar_frame = None


def _show_checkout_action_bar(invoice_id: str, amount=None, currency: str = "") -> None:
    """Floating bottom action bar with rate-limited `Check payment` + `Cancel` buttons."""
    global _checkout_bar_frame, _checkout_active_invoice_id, _checkout_verify_inflight
    _dismiss_checkout_bar()
    _checkout_active_invoice_id = str(invoice_id or "").strip()

    price_hint = f" ({amount} {currency})" if amount is not None and currency else ""
    bar = ctk.CTkFrame(
        app,
        fg_color="#1B160D",
        border_width=1,
        border_color="#F59E0B",
        corner_radius=14,
    )
    _checkout_bar_frame = bar

    ctk.CTkLabel(
        bar,
        text="⏳",
        text_color="#F59E0B",
        font=(FONT_UI, 14, "bold"),
    ).pack(side="left", padx=(14, 8), pady=10)

    status_lbl = ctk.CTkLabel(
        bar,
        text=f"Complete payment in browser{price_hint}, then click Check payment.",
        text_color="#F5F5F7",
        font=(FONT_UI, 12, "bold"),
        justify="left",
        anchor="w",
        wraplength=390,
    )
    status_lbl.pack(side="left", padx=(0, 14), pady=10)

    def _tick_cooldown(btn_ref):
        global _checkout_cooldown_timer
        _checkout_cooldown_timer = None
        if not btn_ref.winfo_exists():
            return
        if _checkout_verify_inflight:
            btn_ref.configure(text="Checking...", state="disabled")
            return
        from backend_client import check_verify_payment_cooldown

        allowed, wait_sec = check_verify_payment_cooldown(consume=False)
        if allowed:
            btn_ref.configure(
                text="Check payment",
                state="normal",
                fg_color="#F59E0B",
                hover_color="#D97706",
                text_color="#0B0B0D",
            )
        else:
            btn_ref.configure(
                text=f"Wait {wait_sec}s",
                state="disabled",
                fg_color="#3A2D14",
                hover_color="#3A2D14",
                text_color="#F59E0B",
            )
            _checkout_cooldown_timer = app.after(1000, lambda b=btn_ref: _tick_cooldown(b))

    def _on_check_click():
        global _checkout_verify_inflight
        if _checkout_verify_inflight or not _checkout_active_invoice_id:
            return
        from backend_client import check_verify_payment_cooldown, verify_fawaterak_payment

        allowed, wait_sec = check_verify_payment_cooldown(consume=True)
        if not allowed:
            status_lbl.configure(
                text=f"Please wait {wait_sec}s before checking again (max 2 checks/min).",
                text_color="#FBBF24",
            )
            _tick_cooldown(check_btn)
            return

        _checkout_verify_inflight = True
        inv_id = _checkout_active_invoice_id
        check_btn.configure(text="Checking...", state="disabled", fg_color="#3A2D14", text_color="#F59E0B")
        status_lbl.configure(text="Verifying payment status with server...", text_color="#F5F5F7")

        def _worker():
            ok_v, v_info, v_err = verify_fawaterak_payment(inv_id)

            def _done():
                global _checkout_verify_inflight
                _checkout_verify_inflight = False
                if _checkout_active_invoice_id != inv_id or not bar.winfo_exists():
                    return
                if not ok_v:
                    status_lbl.configure(
                        text=f"Could not verify right now: {(v_err or 'Network error')[:90]}",
                        text_color="#FF6B6B",
                    )
                    _tick_cooldown(check_btn)
                    return

                if v_info.get("paid"):
                    _dismiss_checkout_bar()
                    apply_selected_plan("echo", ends_at=v_info.get("ends_at") or "")
                    _show_global_alert_toast(
                        "Payment verified! GENO Echo subscription is now active.",
                        level="success",
                        duration_ms=6000,
                    )
                    return

                st = str(v_info.get("status") or "pending").lower()
                from backend_client import _is_failed_payment_status

                if _is_failed_payment_status(st):
                    _dismiss_checkout_bar()
                    _show_global_alert_toast(
                        f"Payment was declined or failed ({st}). Please try again.",
                        level="error",
                        duration_ms=7000,
                    )
                    return

                status_lbl.configure(
                    text="Still pending — if paying via Fawry, complete payment then check again.",
                    text_color="#FBBF24",
                )
                _tick_cooldown(check_btn)

            app.after(0, _done)

        threading.Thread(target=_worker, name="geno-manual-verify-payment", daemon=True).start()

    check_btn = ctk.CTkButton(
        bar,
        text="Check payment",
        width=118,
        height=32,
        corner_radius=16,
        fg_color="#F59E0B",
        hover_color="#D97706",
        text_color="#0B0B0D",
        font=(FONT_UI, 11.5, "bold"),
        command=_on_check_click,
    )
    check_btn.pack(side="left", padx=(0, 8), pady=10)

    cancel_btn = ctk.CTkButton(
        bar,
        text="Cancel",
        width=74,
        height=32,
        corner_radius=16,
        fg_color="#23232A",
        hover_color="#32323C",
        border_width=1,
        border_color="#3A3A44",
        text_color="#D4D4DC",
        font=(FONT_UI, 11.5, "bold"),
        command=lambda: (
            _dismiss_checkout_bar(),
            _show_global_alert_toast(
                "Checkout dismissed — if you pay later (e.g. Fawry), click Upgrade or reopen GENO to sync.",
                level="warning",
                duration_ms=5000,
            ),
        ),
    )
    cancel_btn.pack(side="left", padx=(0, 12), pady=10)

    bar.place(relx=0.5, rely=0.92, anchor="s")
    bar.lift()
    _tick_cooldown(check_btn)


def start_echo_checkout_flow():
    """Pre-check live subscription first; if not already Echo, open Fawaterak & show Check/Cancel bar."""
    from backend_client import get_auth_session, start_fawaterak_checkout_session

    if not get_auth_session():
        _show_global_alert_toast(
            "Sign in required: Please log in first to upgrade to GENO Echo.",
            level="warning",
            duration_ms=5500,
        )
        open_auth_page("login")
        return

    _show_global_alert_toast(
        "Checking your subscription & preparing Fawaterak checkout...",
        level="warning",
        duration_ms=7000,
    )

    def _worker():
        ok, info, err = start_fawaterak_checkout_session(
            plan_name="echo",
            open_browser=True,
        )

        def _finish():
            if not ok:
                _show_global_alert_toast(
                    err or "Could not start Fawaterak checkout.",
                    level="error",
                    duration_ms=7000,
                )
                return

            if info.get("already_active"):
                _dismiss_checkout_bar()
                apply_selected_plan("echo", ends_at=info.get("ends_at") or "")
                _show_global_alert_toast(
                    "Your GENO Echo subscription is already active!",
                    level="success",
                    duration_ms=6000,
                )
                return

            # Clear the transient toast and present the interactive Check payment / Cancel bar
            if _global_toast_frame is not None and _global_toast_frame.winfo_exists():
                _global_toast_frame.destroy()
            _show_checkout_action_bar(
                invoice_id=str(info.get("invoice_id") or ""),
                amount=info.get("amount"),
                currency=str(info.get("currency") or ""),
            )

        app.after(0, _finish)

    threading.Thread(target=_worker, name="geno-fawaterak-checkout", daemon=True).start()


def open_upgrade_page():
    global upgrade_overlay
    if upgrade_overlay and upgrade_overlay.winfo_exists():
        return

    def close_upgrade():
        global upgrade_overlay
        if upgrade_overlay and upgrade_overlay.winfo_exists():
            upgrade_overlay.destroy()
        upgrade_overlay = None

    def handle_plan_select(plan_key):
        close_upgrade()
        if plan_key == "echo":
            start_echo_checkout_flow()
        else:
            apply_selected_plan("free")

    from gui.upgrade_page import UpgradePage
    upgrade_overlay = UpgradePage(
        app,
        on_close=close_upgrade,
        on_select=handle_plan_select
    )
    upgrade_overlay.place(x=0, y=0, relwidth=1, relheight=1)
    upgrade_overlay.lift()

auth_overlay = None
current_user = None
_google_auth_cancel_event = None


def close_auth_page():
    global auth_overlay, _google_auth_cancel_event
    if _google_auth_cancel_event is not None:
        _google_auth_cancel_event.set()
        _google_auth_cancel_event = None
    if auth_overlay and auth_overlay.winfo_exists():
        auth_overlay.destroy()
    auth_overlay = None


def set_logged_in_ui(display_name: str, email: str = ""):
    """تحديث الهيدر بعد تسجيل الدخول أو إنشاء حساب جديد"""
    global current_user
    clean_name = (display_name or email.split("@")[0] or "Visionary").strip()
    current_user = {"name": clean_name, "email": email}

    # تحديث اسم الترحيب في الهيدر وحفظه في الداتابيز
    user_input.delete(0, "end")
    user_input.insert(0, clean_name)
    user_input.configure(text_color="#F5F5F7")
    if clean_name != "Visionary":
        _save_pref_async("name", clean_name)

    # تبديل أزرار Log in / Sign up بزرار Log out
    for w in auth_buttons_row.winfo_children():
        w.destroy()

    logout_btn = ctk.CTkButton(
        auth_buttons_row,
        text="Log out",
        font=(FONT_UI, 11, "bold"),
        width=70,
        height=26,
        corner_radius=13,
        fg_color="#0C0405",
        hover_color="#1E1E24",
        border_width=0.7,
        border_color="#2C2C34",
        text_color="#F5F5F7",
        command=handle_logout,
    )
    logout_btn.pack(side="left")


def handle_logout():
    """إعادة الهيدر لحالة الضيف وعرض أزرار Log in و Sign up"""
    global current_user
    current_user = None
    def _clear_session_bg():
        try:
            from backend_client import clear_auth_session
            clear_auth_session()
        except Exception:
            pass
    threading.Thread(target=_clear_session_bg, name="geno-auth-logout", daemon=True).start()
    apply_selected_plan("free", ends_at="")

    default_avatar = load_safe_icon("icons/user_icon.png", size=(60, 60))
    user_avatar_label.configure(image=default_avatar, text="" if default_avatar else "🕵")
    user_avatar_label._avatar_ref = default_avatar
    _save_pref_async("avatar_path", "")
    for w in auth_buttons_row.winfo_children():
        w.destroy()

    btn_in = ctk.CTkButton(
        auth_buttons_row,
        text="Log in",
        font=(FONT_UI, 11, "bold"),
        width=70,
        height=26,
        corner_radius=13,
        fg_color="#0C0405",
        hover_color="#1E1E24",
        border_width=0.7,
        border_color="#2C2C34",
        text_color="#F5F5F7",
        command=open_login_page,
    )
    btn_in.pack(side="left", padx=(0, 6))

    btn_up = ctk.CTkButton(
        auth_buttons_row,
        text="Sign up",
        font=(FONT_UI, 11, "bold"),
        width=70,
        height=26,
        corner_radius=13,
        fg_color="#0C0405",
        hover_color="#2C2C34",
        border_width=0.7,
        border_color="#2C2C34",
        text_color="#FFFFFF",
        command=open_signup_page,
    )
    btn_up.pack(side="left")


def _handle_login_submit(email, password):
    """Authenticate email + password against the Google Apps Script backend off the UI thread."""
    overlay_ref = auth_overlay

    def _worker():
        from backend_client import signin_user

        ok, user, err = signin_user(email, password)

        def _finish():
            if ok:
                close_auth_page()
                disp = user.get("display_name") or email.split("@")[0]
                set_logged_in_ui(disp, user.get("email") or email)
                if user.get("plan_key"):
                    apply_selected_plan(user["plan_key"], ends_at=user.get("ends_at") or "")
                _show_global_alert_toast(f"Welcome back, {disp}!", level="success", duration_ms=3200)
            else:
                if overlay_ref is not None and overlay_ref.winfo_exists():
                    overlay_ref.show_error(err or "Invalid email or password.")

        app.after(0, _finish)

    threading.Thread(target=_worker, name="geno-auth-signin", daemon=True).start()


def _handle_signup_submit(first_name, last_name, email, password):
    """Register a new account against the Google Apps Script backend off the UI thread."""
    overlay_ref = auth_overlay

    def _worker():
        from backend_client import signup_user

        ok, user, err = signup_user(first_name, last_name, email, password)

        def _finish():
            if ok:
                close_auth_page()
                disp = user.get("display_name") or first_name
                set_logged_in_ui(disp, user.get("email") or email)
                _show_global_alert_toast(f"Account created! Welcome, {disp}.", level="success", duration_ms=3600)
            else:
                if overlay_ref is not None and overlay_ref.winfo_exists():
                    overlay_ref.show_error(err or "Could not create account.")

        app.after(0, _finish)

    threading.Thread(target=_worker, name="geno-auth-signup", daemon=True).start()


def _handle_google_auth():
    """Run real Desktop Google OAuth 2.0 (Loopback + PKCE) via Apps Script off the UI thread."""
    global _google_auth_cancel_event
    if _google_auth_cancel_event is not None:
        _google_auth_cancel_event.set()
    cancel_ev = threading.Event()
    _google_auth_cancel_event = cancel_ev
    overlay_ref = auth_overlay

    def _worker():
        from backend_client import authenticate_with_google

        ok, user, err = authenticate_with_google(
            cancel_event=cancel_ev,
            timeout_sec=180.0,
            open_browser=True,
        )

        def _finish():
            global _google_auth_cancel_event
            if _google_auth_cancel_event is cancel_ev:
                _google_auth_cancel_event = None
            if ok:
                close_auth_page()
                disp = user.get("display_name") or user.get("fname") or "Visionary"
                set_logged_in_ui(disp, user.get("email") or "")
                av_path = user.get("avatar_path") or ""
                if av_path:
                    new_av = make_circular_avatar(av_path, size=(60, 60))
                    if new_av is not None:
                        user_avatar_label.configure(image=new_av, text="")
                        user_avatar_label._avatar_ref = new_av
                        _save_pref_async("avatar_path", av_path)
                if user.get("plan_key"):
                    apply_selected_plan(user["plan_key"], ends_at=user.get("ends_at") or "")
                greeting = f"Account created! Welcome, {disp}." if user.get("is_new_user") else f"Welcome back, {disp}!"
                _show_global_alert_toast(greeting, level="success", duration_ms=3600)
            else:
                if overlay_ref is not None and overlay_ref.winfo_exists():
                    overlay_ref.show_error(err or "Google sign-in failed.")

        app.after(0, _finish)

    threading.Thread(target=_worker, name="geno-google-oauth", daemon=True).start()


def _handle_forgot_password(email):
    if auth_overlay and auth_overlay.winfo_exists():
        if email and "@" in email:
            if hasattr(auth_overlay, "show_info"):
                auth_overlay.show_info(f"Reset link sent to {email}")
            else:
                auth_overlay.show_error(f"Reset link sent to {email}")
        else:
            auth_overlay.show_error("Enter your email above first, then click Forgot password.")


def open_login_page():
    global auth_overlay
    close_auth_page()
    from gui.login_page import LoginPage
    auth_overlay = LoginPage(
        app,
        on_close=close_auth_page,
        on_login=_handle_login_submit,
        on_google_login=_handle_google_auth,
        on_signup=open_signup_page,
        on_forgot_password=_handle_forgot_password,
    )
    auth_overlay.place(x=0, y=0, relwidth=1, relheight=1)
    auth_overlay.lift()


def open_signup_page():
    global auth_overlay
    close_auth_page()
    from gui.signup_page import SignUpPage
    auth_overlay = SignUpPage(
        app,
        on_close=close_auth_page,
        on_signup=_handle_signup_submit,
        on_google_signup=_handle_google_auth,
        on_login=open_login_page,
    )
    auth_overlay.place(x=0, y=0, relwidth=1, relheight=1)
    auth_overlay.lift()

#  ربط الدوال بـ app عشان ملفات صاحبك تشوفها وتشتغل بيها علطول
app._write_boot_log = _write_boot_log
app.run_command = run_command
app.submit_terminal_command = submit_terminal_command
app.on_theme_change = on_theme_change  


def set_status(
    new_status: str,
    *,
    preserve_recent_reply: bool = False,
    stage: str = "",
    detail: str = "",
):
    """بتستقبل الحالة من main.py وتغير النصوص والألوان في الواجهة"""
    global system_status
    valid_statuses = ("waiting", "listening", "reasoning", "speaking")
    if new_status not in valid_statuses:
        return
    system_status = new_status
    keep_reply = preserve_recent_reply and (time.monotonic() - _last_response_ts) < 8.0

    if stage == "paused":
        status_tag.configure(text="●   P A U S E D", text_color="#F59E0B")
        main_title.configure(text="Listening paused")
        if not keep_reply:
            sub_title.configure(text="Wake word 'GENO' is paused. Click the orb or Resume from the top bar.")
        linux_text.configure(text="Paused", text_color="#F59E0B")
        return

    if stage == "generating_voice":
        status_tag.configure(text="●   G E N E R A T I N G   V O I C E", text_color="#F59E0B")
        main_title.configure(text="Generating voice...")
        if not keep_reply:
            sub_title.configure(text=detail or "Preparing voice audio...")
        linux_text.configure(text="Generating voice", text_color="#F59E0B")
        return

    if new_status == "waiting":
        status_tag.configure(text="●   W A I T I N G", text_color="#6E6E77")
        main_title.configure(text="Ready when you are")
        if not keep_reply:
            sub_title.configure(text=detail or "Press the center button or speak to start.")
        linux_text.configure(text="Ready", text_color="#6E6E77")
    elif new_status == "listening":
        status_tag.configure(text="●   L I S T E N I N G   N O W", text_color="#FF453A")
        main_title.configure(text="I'm listening")
        if not keep_reply:
            sub_title.configure(text="Speak naturally. GENO will turn your words into action.")
        linux_text.configure(text="Listening", text_color="#4ADE80")
    elif new_status == "reasoning":
        status_tag.configure(text="●   R E A S O N I N G", text_color="#F59E0B")
        main_title.configure(text="Thinking...")
        sub_title.configure(text=detail or "Processing your request and preparing action.")
        linux_text.configure(text="Reasoning", text_color="#F59E0B")
    elif new_status == "speaking":
        status_tag.configure(text="●   S P E A K I N G", text_color="#3B82F6")
        main_title.configure(text="GENO is speaking")
        if not keep_reply:
            sub_title.configure(text=detail or "Delivering your response.")
        linux_text.configure(text="Speaking", text_color="#60A5FA")


def set_gain(gain_value: float):
    """بتستقبل مستوى علو الصوت (dB) من محرك الصوت"""
    global current_gain
    try:
        current_gain = float(gain_value)
    except (TypeError, ValueError):
        pass


def toggle_listening():
    """لما تدوس على الدائرة أو Space:
    - لو جينو بيفكر أو بيتكلم: يقطعه فوراً ويرجع لوضع الانتظار.
    - غير كده: يبدأ أو يوقف تسجيل أمر صوتي فوراً بدون تعطيل كلمة GENO.
    """
    if system_status in ("reasoning", "speaking"):
        set_status("waiting", detail="Stopping...")
        if GenoIPCClient is not None:
            def _interrupt():
                client = GenoIPCClient()
                reply = client.interrupt()
                if reply and reply.get("ok"):
                    if reply.get("still_cancelling"):
                        _gui_event_queue.put(
                            {
                                "event": "status",
                                "status": "reasoning",
                                "detail": "Stopping current request...",
                            }
                        )
                    else:
                        _gui_event_queue.put(
                            {
                                "event": "status",
                                "status": "waiting",
                                "detail": "Stopped. Press Space or click the orb to speak.",
                            }
                        )
            threading.Thread(target=_interrupt, name="geno-gui-interrupt", daemon=True).start()
        return

    if GenoIPCClient is not None:
        def _toggle():
            client = GenoIPCClient()
            reply = client.toggle_recording()
            if not reply:
                try:
                    from app import ensure_background_daemon_running
                    if ensure_background_daemon_running(wait_seconds=4.0):
                        reply = client.toggle_recording()
                except Exception:
                    pass
            if reply and reply.get("ok"):
                action = reply.get("action")
                if action == "start_recording":
                    _gui_event_queue.put({"event": "status", "status": "listening"})
                elif action in ("stop_recording", "interrupted"):
                    _gui_event_queue.put({"event": "status", "status": "waiting"})
            elif reply and reply.get("error") == "busy":
                _gui_event_queue.put(
                    {
                        "event": "log",
                        "level": "INFO",
                        "message": "Still stopping the previous request — try again in a moment.",
                    }
                )
            else:
                _gui_event_queue.put(
                    {
                        "event": "log",
                        "level": "ERR",
                        "message": "Could not toggle recording — check that GENO background service is running.",
                    }
                )

        threading.Thread(target=_toggle, name="geno-gui-toggle-mic", daemon=True).start()
    else:
        set_status("listening" if system_status == "waiting" else "waiting")


def select_command(cmd_text, chip_btn=None):
    clean = (cmd_text or "").strip().strip('"')
    if not clean:
        return
    if chip_btn is not None:
        try:
            chip_btn.configure(border_color="#FF453A", text_color="#FFFFFF")
            app.after(
                450,
                lambda b=chip_btn: b.configure(border_color="#232329", text_color="#A1A1AA")
                if b.winfo_exists()
                else None,
            )
        except Exception:
            pass
    run_command(clean)


# =====================================================================
# 4. دالة الرسم والأنيميشن (Animation Loop)
# =====================================================================
def animate_home_orb():
    global angle, pulse_phase, badge_pulse_phase
    if (
        not orb_canvas.winfo_ismapped()
        or (upgrade_overlay and upgrade_overlay.winfo_exists())
        or (auth_overlay and auth_overlay.winfo_exists())
    ):
        app.after(120, animate_home_orb)
        return
    orb_canvas.delete("all")
    cx, cy = 210, 155

    badge_pulse_phase += 0.16
    pulse_factor = (math.sin(badge_pulse_phase) + 1.0) / 2.0
    linux_dot_canvas.delete("all")
    if system_status == "listening":
        halo_r = 4.5 + pulse_factor * 3.5
        linux_dot_canvas.create_oval(9 - halo_r, 9 - halo_r, 9 + halo_r, 9 + halo_r, fill="#163524", outline="")
        linux_dot_canvas.create_oval(5, 5, 13, 13, fill="#4ADE80", outline="")
    elif system_status == "reasoning":
        halo_r = 4.5 + pulse_factor * 3.5
        linux_dot_canvas.create_oval(9 - halo_r, 9 - halo_r, 9 + halo_r, 9 + halo_r, fill="#33230A", outline="")
        linux_dot_canvas.create_oval(5, 5, 13, 13, fill="#F59E0B", outline="")
    elif system_status == "speaking":
        halo_r = 4.5 + pulse_factor * 3.5
        linux_dot_canvas.create_oval(9 - halo_r, 9 - halo_r, 9 + halo_r, 9 + halo_r, fill="#13253D", outline="")
        linux_dot_canvas.create_oval(5, 5, 13, 13, fill="#3B82F6", outline="")
    else:  # waiting
        linux_dot_canvas.create_oval(4.5, 4.5, 13.5, 13.5, fill="#1E1E24", outline="")
        linux_dot_canvas.create_oval(6, 6, 12, 12, fill="#6E6E77", outline="")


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
        orb_canvas.create_text(wx, wy, text=word, fill=col, font=(FONT_UI, 8, "bold"))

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

    app.after(110 if system_status == "waiting" else 55, animate_home_orb)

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
                        font=(FONT_UI, 16), 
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
                      height=100, 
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
             font=(FONT_UI, 9, "bold"), 
             text_color="#52525B").pack(anchor="w")

# Welcome Party 
greeting_label = ctk.CTkLabel(welcome_box, 
                              text="Welcome Aboard", 
                              font=(FONT_UI, 15), 
                              text_color="#A1A1AA"  # لون رمادي شيك عشان يدي مساحة للاسم إنه ينور
                              )
greeting_label.pack(side="left", padx=(0, 0)) # مسافة 4 بيكسل بس بينه وبين الاسم

# الاسم الافتراضي يظهر فوراً؛ وبعدها الاسم المحفوظ في الداتابيز بيتحمّل في الخلفية بدون تأخير الفتح
saved_name = "Visionary"

# حقل إدخال الاسم
user_input = ctk.CTkEntry(welcome_box,
                          placeholder_text="Enter your name...",
                          placeholder_text_color="#6E6E77",
                          font=(FONT_UI, 15),
                          text_color="#A1A1AA",
                          fg_color="transparent",
                          border_width=0,
                          width=170,
                          height=28)
user_input.pack(side="left",padx=(2, 0))
user_input.insert(0, saved_name)

# 1. أول ما تدوس بالماوس على Visionary تختفي وتظهر Enter your name...
def on_click(event):
    global _user_edited_name
    _user_edited_name = True
    if user_input.get() == "Visionary":
        user_input.delete(0, "end")
        user_input.insert(0, "Enter your name...")
        user_input.configure(text_color="#6E6E77")
        user_input.icursor(0)

# 2. أول ما تكتب أول حرف، تتمسح Enter your name... ويكتب اسمك بالأبيض
def on_type(event):
    global _user_edited_name
    _user_edited_name = True
    if user_input.get() == "Enter your name..." and event.char and event.char.isprintable():
        user_input.delete(0, "end")
        user_input.configure(text_color="#F5F5F7")

# 3. أول ما تدوس Enter أو تسيب المربع
def save_user_name(event=None):
    global _cached_user_name
    current_val = user_input.get().strip()
    if not current_val or current_val == "Enter your name...":
        user_input.delete(0, "end")
        user_input.insert(0, "Visionary")
        user_input.configure(text_color="#A1A1AA")
    else:
        user_input.configure(text_color="#F5F5F7")
        _cached_user_name = current_val
        if current_val != "Visionary":
            _save_pref_async("name", current_val)
    if event and str(event.type) == "KeyPress":
        app.focus()

user_input.bind("<FocusIn>", on_click)
user_input.bind("<KeyPress>", on_type)
user_input.bind("<FocusOut>", save_user_name)
user_input.bind("<Return>", save_user_name)

# أزرار Install Tools و Upgrade و Log in و Sign up والأيقونة على اليمين في الهيدر
header_right_box = ctk.CTkFrame(header, fg_color="transparent")
header_right_box.place(relx=1.0, rely=0.45, x=-25, anchor="e")

_header_deps_installing: bool = False
_header_deps_auto_triggered: bool = False
_header_missing_deps: list = []


def _sync_header_deps_button(missing_list=None) -> None:
    """Show the amber `Install Tools` pill right next to `Upgrade` only when Linux deps are missing."""
    global _header_missing_deps
    if missing_list is not None:
        _header_missing_deps = list(missing_list)
    try:
        if "deps_header_btn" not in globals() or not deps_header_btn.winfo_exists():
            return
        count = len(_header_missing_deps)
        if count <= 0 and not _header_deps_installing:
            if deps_header_btn.winfo_ismapped():
                deps_header_btn.pack_forget()
            return
        if _header_deps_installing:
            deps_header_btn.configure(
                text="Installing...",
                state="disabled",
                fg_color="#26262C",
            )
        else:
            deps_header_btn.configure(
                text=f"⬇ Install Tools ({count})",
                state="normal",
                fg_color="#2A1F0D",
            )
        if not deps_header_btn.winfo_ismapped():
            anchor_before = upgrade_btn if upgrade_btn.winfo_ismapped() else auth_column
            deps_header_btn.pack(side="left", padx=(0, 10), pady=(22, 0), before=anchor_before)
    except Exception:
        pass


def _refresh_header_deps_async() -> None:
    """Check missing Linux helper packages off the Tk main thread."""
    def _worker() -> None:
        bg_running = False
        online = False
        try:
            from system_deps import (
                get_system_deps_status,
                has_internet_connection,
                is_bg_tools_install_running,
            )

            bg_running = is_bg_tools_install_running()
            st = get_system_deps_status()
            missing = list(st.get("missing") or [])
            if missing and not bg_running and not _header_deps_auto_triggered:
                online = has_internet_connection(timeout=2.5)
        except Exception:
            missing = []
        _gui_event_queue.put(
            {
                "event": "sys_deps_status",
                "missing": missing,
                "bg_running": bg_running,
                "online": online,
            }
        )

    threading.Thread(target=_worker, name="geno-header-deps-check", daemon=True).start()


def _install_missing_deps_from_header(*, auto: bool = False) -> None:
    """One-click or automatic `pkexec` installer triggered directly from the top header."""
    global _header_deps_installing, _header_deps_auto_triggered
    if _header_deps_installing:
        return
    _header_deps_installing = True
    _header_deps_auto_triggered = True
    _sync_header_deps_button()
    _show_global_alert_toast(
        (
            "Installing missing Linux tools automatically (enter password if prompted)..."
            if auto
            else "Installing missing Linux tools (enter password if prompted)..."
        ),
        level="warning",
        duration_ms=6500,
    )

    def _worker() -> None:
        ok = False
        msg = "Failed to install missing tools."
        after_missing: list = []
        try:
            from system_deps import get_system_deps_status, install_missing_system_deps

            ok, msg = install_missing_system_deps(use_pkexec=True)
            if ok and GenoIPCClient is not None:
                try:
                    GenoIPCClient().revive_services()
                except Exception:
                    pass
            after_missing = list((get_system_deps_status() or {}).get("missing") or [])
        except Exception as exc:
            msg = str(exc)
        _gui_event_queue.put(
            {
                "event": "sys_deps_install_done",
                "ok": ok,
                "message": msg,
                "missing": after_missing,
            }
        )

    threading.Thread(target=_worker, name="geno-header-deps-install", daemon=True).start()


deps_header_btn = ctk.CTkButton(
    header_right_box,
    text="⬇ Install Tools",
    font=(FONT_UI, 11, "bold"),
    width=126,
    height=30,
    corner_radius=15,
    fg_color="#2A1F0D",
    hover_color="#3B2B11",
    border_width=1,
    border_color="#F59E0B",
    text_color="#FBBF24",
    command=_install_missing_deps_from_header,
)

upgrade_btn = ctk.CTkButton(header_right_box,
                            text="✦ Upgrade",
                            font=(FONT_UI, 12, "bold"),
                            width=88,
                            height=30,
                            corner_radius=15,
                            fg_color="#0C0405",
                            hover_color="#1E1E24",
                            border_width=.7,
                            border_color="#2C2C34",
                            text_color="#FFFFFF",
                            command=open_upgrade_page)
upgrade_btn.pack(side="left", padx=(0, 14), pady=(22, 0))

auth_column = ctk.CTkFrame(header_right_box, fg_color="transparent")
auth_column.pack(side="left")

def _build_circular_avatar_pil(image_path: str, size=(60, 60)):
    """Thread-safe PIL crop & circular alpha mask at 3x HiDPI resolution (never pixelates)."""
    try:
        if not image_path or not os.path.exists(image_path):
            return None
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = Image.open(image_path).convert("RGBA")

        render_size = (size[0] * 3, size[1] * 3)
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize(render_size, resample)

        mask_size = (render_size[0] * 2, render_size[1] * 2)
        mask = Image.new("L", mask_size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, mask_size[0] - 1, mask_size[1] - 1), fill=255)
        mask = mask.resize(render_size, resample)

        out = Image.new("RGBA", render_size, (0, 0, 0, 0))
        out.paste(img, (0, 0), mask)
        return out
    except Exception:
        return None


def make_circular_avatar(image_path: str, size=(60, 60)):
    """بيفتح أي صورة ويقصّها بشكل دائري ناعم بنفس مقاس الأفاتار"""
    out = _build_circular_avatar_pil(image_path, size=size)
    if out is None:
        return None
    return ctk.CTkImage(light_image=out, dark_image=out, size=size)


def choose_profile_picture(_event=None):
    """يفتح نافذة اختيار صورة ويحدث الأفاتار ويحفظ المسار في الداتابيز"""
    file_path = filedialog.askopenfilename(
        title="Select Profile Picture",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp")],
    )
    if not file_path:
        return

    new_avatar = make_circular_avatar(file_path, size=(60, 60))
    if new_avatar is not None:
        user_avatar_label.configure(image=new_avatar, text="")
        user_avatar_label._avatar_ref = new_avatar  # حفظ مرجع للصورة عشان متختفيش من الرام
        _save_pref_async("avatar_path", file_path)


# يفتح بالأيقونة الافتراضية فوراً، وصورة المستخدم المحفوظة تتحدّث في الخلفية
user_avatar_img = load_safe_icon("icons/user_icon.png", size=(60, 60))
user_avatar_label = ctk.CTkLabel(
    auth_column,
    text="" if user_avatar_img else "🕵",
    image=user_avatar_img,
    font=(FONT_UI, 15),
    text_color="#FF453A",
    cursor="hand2",
)
user_avatar_label._avatar_ref = user_avatar_img
user_avatar_label.pack(side="top", pady=(2, 5))
user_avatar_label.bind("<Button-1>", choose_profile_picture)

auth_buttons_row = ctk.CTkFrame(auth_column, fg_color="transparent")
auth_buttons_row.pack(side="top")

login_btn = ctk.CTkButton(auth_buttons_row,
                          text="Log in",
                          font=(FONT_UI, 11, "bold"),
                          width=70,
                          height=26,
                          corner_radius=13,
                          fg_color="#0C0405",
                          hover_color="#1E1E24",
                          border_width=.7,
                          border_color="#2C2C34",
                          text_color="#F5F5F7",
                          command=open_login_page)
login_btn.pack(side="left", padx=(0, 6))

signup_btn = ctk.CTkButton(auth_buttons_row,
                           text="Sign up",
                           font=(FONT_UI, 11, "bold"),
                           width=70,
                           height=26,
                           corner_radius=13,
                           fg_color="#0C0405",
                           hover_color="#2C2C34",
                           border_width=.7,
                           border_color="#2C2C34",
                           text_color="#FFFFFF",
                           command=open_signup_page)
signup_btn.pack(side="left")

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
             font=(FONT_MONO, 11), 
             text_color="#52525B",
             corner_radius=4).pack(side="left", padx=(28, 8), pady=10)
ctk.CTkLabel(footer, 
             text="Start or pause", 
             font=(FONT_UI, 11), 
             text_color="#52525B").pack(side="left")
# مؤشر الحالة على اليمين في الفوتر (Listening / Ready بنقطة بتنبض)
footer_status_box = ctk.CTkFrame(footer, fg_color="transparent")
footer_status_box.pack(side="right", padx=28, pady=8)

linux_dot_canvas = tk.Canvas(footer_status_box,
                             width=18,
                             height=18,
                             bg="#0B0B0D",
                             highlightthickness=0)
linux_dot_canvas.pack(side="left", padx=(0, 6))

linux_text = ctk.CTkLabel(footer_status_box,
                          text="Listening",
                          font=(FONT_UI, 11, "bold"),
                          text_color="#4ADE80")
linux_text.pack(side="left")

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
                          font=(FONT_UI, 9, "bold"), 
                          text_color="#FF453A")
status_tag.pack(pady=(2, 4))

main_title = ctk.CTkLabel(inner_center, 
                          text="I'm listening", 
                          font=(FONT_UI, 30, "bold"), 
                          text_color="#FFFFFF",
                          wraplength=760)
main_title.pack(pady=(0, 4))

sub_title = ctk.CTkLabel(inner_center, 
                         text="Speak naturally. GENO will turn your words into action.", 
                         font=(FONT_UI, 12), 
                         text_color="#6E6E77",
                         wraplength=760)
sub_title.pack(pady=(0, 26))

_center_resize_job = None


def _on_center_resize(_event=None):
    global _center_resize_job
    if _center_resize_job is not None:
        try:
            app.after_cancel(_center_resize_job)
        except Exception:
            pass
    def _apply():
        global _center_resize_job
        _center_resize_job = None
        try:
            w = max(520, center_frame.winfo_width() - 120)
            main_title.configure(wraplength=min(1100, w))
            sub_title.configure(wraplength=min(1100, w))
        except Exception:
            pass
    _center_resize_job = app.after(120, _apply)


center_frame.bind("<Configure>", _on_center_resize, add="+")

# شريط الاقتراحات السفلي (TRY SAYING)
suggestions_bar = ctk.CTkFrame(inner_center, 
                               fg_color="transparent")
suggestions_bar.pack(pady=4)

ctk.CTkLabel(suggestions_bar, 
             text="TRY SAYING", 
             font=(FONT_UI, 9, "bold"), 
             text_color="#52525B").pack(side="left", padx=(0, 12))

#  select_command عمل أزرار الكلمات الـ 3 برمجياً وربطها بدالة LangChain AI Agent
for cmd in ['"Open Firefox"', '"Read this screen"', '"What time is it?"']:
    chip = ctk.CTkButton(suggestions_bar, 
                         text=cmd, 
                         font=(FONT_UI, 11), 
                         height=30, 
                         corner_radius=15,
                         fg_color="#111114", 
                         hover_color="#1A1A1F", 
                         border_width=1, 
                         border_color="#232329", 
                         text_color="#A1A1AA",
                         )
    chip.configure(command=lambda c=cmd, b=chip: select_command(c, b))
    chip.pack(side="left", padx=5)

# الصفحة الرئيسية فقط تتبني عند الفتح؛ باقي الصفحات تتبني Lazy عند أول ضغطة
pages["home"] = inner_center
# =====================================================================
# 8. ربط الكيبورد وتشغيل النظام
# =====================================================================
# ربط زرار الـ Space عشان يوقف ويشغل زيه زي الماوس
def on_space_press(event):
    if isinstance(app.focus_get(), (tk.Entry, ctk.CTkEntry, tk.Text, ctk.CTkTextbox)):
        return
    if (auth_overlay and auth_overlay.winfo_exists()) or (upgrade_overlay and upgrade_overlay.winfo_exists()):
        return
    toggle_listening()

app.bind("<space>", on_space_press)
# المركز يظهر جاهز فوراً ويتحدّث تلقائياً أول ما الـ daemon والداتابيز يتصلوا
status_tag.configure(text="●   W A I T I N G", text_color="#6E6E77")
main_title.configure(text="Ready when you are")
sub_title.configure(text="Press the center button or speak 'GENO' to start.")
linux_text.configure(text="Ready", text_color="#6E6E77")
_ipc_stop_event = threading.Event()


def _on_daemon_event(event: dict) -> None:
    """Thread-safe producer: push daemon IPC events into queue (never touch Tk from worker thread)."""
    _gui_event_queue.put(event)


def _start_async_hydration(*, include_history: bool = True, sync_url: bool = False) -> None:
    """Load DB profile (+ optionally history) off the Tk main thread."""
    def _hydrate_db() -> None:
        name_val = ""
        avatar_pil = None
        sessions = None
        auth_session = None
        local_expired_date = ""
        db_ok = False
        try:
            from database import DatabaseManager, UserPreferenceManager
            from backend_client import (
                enforce_local_subscription_expiry,
                sync_backend_production_url,
                verify_auth_session,
            )

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            db_ok = True
            if sync_url:
                sync_backend_production_url(timeout=8.0)
            auth_session = verify_auth_session()
            was_exp, exp_date = enforce_local_subscription_expiry()
            if was_exp:
                local_expired_date = exp_date
            val = UserPreferenceManager.get_value("name", "")
            if val and val.strip() and val.strip() not in ("Visionary", "Enter your name..."):
                name_val = val.strip()
            av_path = UserPreferenceManager.get_value("avatar_path", "")
            if av_path:
                avatar_pil = _build_circular_avatar_pil(av_path, size=(60, 60))
            if include_history:
                from gui.history_page import HistoryBackend
                sessions = HistoryBackend.fetch_sessions_from_sqlite()
        except Exception:
            pass
        _gui_event_queue.put(
            {
                "event": "db_hydrated",
                "db_ok": db_ok,
                "name": name_val,
                "avatar_pil": avatar_pil,
                "sessions": sessions,
                "auth_session": auth_session,
                "local_expired_date": local_expired_date,
            }
        )

    threading.Thread(target=_hydrate_db, name="geno-gui-db-hydrate", daemon=True).start()


def _append_cached_turn(event: dict) -> None:
    """Keep in-memory history cache up to date even before HistoryPage is opened."""
    global _cached_history_sessions
    if _cached_history_sessions is None:
        return
    import datetime
    now_str = event.get("time") or datetime.datetime.now().strftime("%H:%M")
    user_req = event.get("user_request", "")
    ai_resp = event.get("ai_response", "")
    tools_used = event.get("tools_used") or []
    try:
        from gui.history_page import _format_tools_steps
        steps = _format_tools_steps(tools_used)
    except Exception:
        steps = "1. Responded via GENO AI Agent."

    msg = {
        "you_said": user_req,
        "time": now_str,
        "status": str(event.get("status", "DONE")).upper(),
        "model": str(event.get("model", "GENO")).upper(),
        "reply": ai_resp,
        "how_it_was_done": steps,
    }
    today_list = [s for s in _cached_history_sessions if s.get("group") == "TODAY"]
    if today_list:
        today_list[0]["messages"].append(msg)
        today_list[0]["date_label"] = f"Today · {now_str}"
        today_list[0]["time"] = now_str
    else:
        _cached_history_sessions.insert(
            0,
            {
                "id": "db_today",
                "group": "TODAY",
                "title": (user_req or "Voice session")[:36],
                "date_label": f"Today · {now_str}",
                "time": now_str,
                "messages": [msg],
            },
        )


def _apply_daemon_event(event: dict) -> None:
    """Runs strictly on the Tk main thread via `_poll_daemon_events`."""
    global DB_AVAILABLE, _history_dirty, _history_hydrated, _cached_history_sessions
    global _history_reload_inflight, _cached_user_name, _last_response_ts

    evt_type = event.get("event")

    if evt_type == "db_hydrated":
        DB_AVAILABLE = bool(event.get("db_ok"))
        auth_sess = event.get("auth_session")
        if isinstance(auth_sess, dict) and auth_sess.get("email") and current_user is None:
            set_logged_in_ui(auth_sess.get("display_name") or "", auth_sess.get("email") or "")
            if auth_sess.get("plan_key"):
                apply_selected_plan(auth_sess["plan_key"], ends_at=auth_sess.get("ends_at") or "")
            if auth_sess.get("subscription_expired"):
                _show_global_alert_toast(
                    "Your GENO Echo subscription expired. Click Upgrade to renew.",
                    level="warning",
                    duration_ms=7000,
                )
        elif event.get("local_expired_date"):
            apply_selected_plan("free")
            _show_global_alert_toast(
                f"Your GENO Echo subscription expired on {event['local_expired_date']}. Click Upgrade to renew.",
                level="warning",
                duration_ms=7000,
            )
        name_val = event.get("name") or ""
        if name_val:
            _cached_user_name = name_val
            if not _user_edited_name and user_input.get().strip() in ("", "Visionary"):
                user_input.delete(0, "end")
                user_input.insert(0, name_val)
                user_input.configure(text_color="#F5F5F7")
        avatar_pil = event.get("avatar_pil")
        if avatar_pil is not None:
            new_av = ctk.CTkImage(light_image=avatar_pil, dark_image=avatar_pil, size=(60, 60))
            user_avatar_label.configure(image=new_av, text="")
            user_avatar_label._avatar_ref = new_av

        sessions = event.get("sessions")
        if sessions is not None:
            _cached_history_sessions = list(sessions)
            _history_hydrated = True
            if "history" in pages and hasattr(pages["history"], "set_sessions_data"):
                pages["history"].set_sessions_data(_cached_history_sessions)

        # لو الـ daemon لسه موصلش حالته، نرجّع نص الـ Home للحالة الجاهزة بدل "Starting..."
        if main_title.cget("text") == "Starting GENO...":
            set_status("waiting")
        return

    if evt_type == "history_loaded":
        _history_reload_inflight = False
        sessions = event.get("sessions")
        if sessions is not None:
            _cached_history_sessions = list(sessions)
            _history_hydrated = True
            if "history" in pages and hasattr(pages["history"], "set_sessions_data"):
                pages["history"].set_sessions_data(_cached_history_sessions)
        if _history_reload_queued:
            _reload_history_async()
        return

    if evt_type in ("close_gui", "daemon_exited"):
        _on_gui_close()
        return

    if evt_type == "sys_deps_status":
        global _header_deps_installing, _header_deps_auto_triggered
        missing = list(event.get("missing") or [])
        bg_running = bool(event.get("bg_running"))
        online = bool(event.get("online"))
        if bg_running:
            _header_deps_installing = True
            _sync_header_deps_button(missing)
            try:
                app.after(5000, _refresh_header_deps_async)
            except Exception:
                pass
            return
        if _header_deps_installing and not missing:
            _header_deps_installing = False
            _sync_header_deps_button([])
            _show_global_alert_toast("All Linux helper tools are installed and ready!", level="info", duration_ms=4000)
            return
        if _header_deps_installing:
            _header_deps_installing = False
        _sync_header_deps_button(missing)
        if missing and online and not _header_deps_auto_triggered:
            _header_deps_auto_triggered = True
            try:
                app.after(600, lambda: _install_missing_deps_from_header(auto=True))
            except Exception:
                pass
        return

    if evt_type == "sys_deps_install_done":
        _header_deps_installing = False
        _sync_header_deps_button(event.get("missing") or [])
        if "settings" in pages and hasattr(pages["settings"], "_render_system_deps_row"):
            try:
                pages["settings"]._render_system_deps_row()
            except Exception:
                pass
        ok_flag = bool(event.get("ok"))
        msg_txt = str(event.get("message") or ("Missing tools installed!" if ok_flag else "Install failed."))
        lvl = "success" if ok_flag else ("warning" if "cancelled" in msg_txt.lower() else "error")
        _show_global_alert_toast(
            msg_txt,
            level=lvl,
            duration_ms=6000,
        )
        return

    if evt_type == "status":
        st = event.get("status")
        stage = str(event.get("stage") or "")
        if st == "waiting" and not stage and event.get("listening_enabled") is False:
            stage = "paused"
        if st in ("waiting", "listening", "reasoning", "speaking"):
            set_status(
                st,
                preserve_recent_reply=True,
                stage=stage,
                detail=str(event.get("detail") or ""),
            )
    elif evt_type == "listening_toggled":
        enabled = bool(event.get("enabled", True))
        if system_status in ("waiting", "listening"):
            set_status(
                "waiting",
                preserve_recent_reply=True,
                stage="" if enabled else "paused",
            )
    elif evt_type == "command_failed":
        msg = event.get("message") or "GENO Background Service is not running."
        set_status("waiting")
        sub_title.configure(text=msg)
        entry = {"level": "ERR", "message": msg, "timestamp": time.strftime("%H:%M:%S")}
        _log_buffer.append(entry)
        if "terminal" in pages and hasattr(pages["terminal"], "append_log"):
            pages["terminal"].append_log("ERR", msg, save_to_db=False)
    elif evt_type in ("refresh", "db_updated"):
        scope = set(event.get("scope") or ["history", "profile"])
        want_hist = "history" in scope
        if "profile" in scope:
            _start_async_hydration(include_history=want_hist)
        elif want_hist:
            _reload_history_async()
    elif evt_type == "logs_snapshot":
        entries = event.get("logs") or []
        _log_buffer.clear()
        for rec in entries:
            if isinstance(rec, dict):
                _log_buffer.append(rec)
        if entries and "terminal" in pages and hasattr(pages["terminal"], "load_logs_from_db"):
            pages["terminal"].load_logs_from_db(list(_log_buffer))
    elif evt_type == "log":
        entry = {
            "level": event.get("level", "INFO"),
            "message": event.get("message", ""),
            "timestamp": event.get("timestamp", ""),
        }
        _log_buffer.append(entry)
        if "terminal" in pages and hasattr(pages["terminal"], "append_log"):
            pages["terminal"].append_log(
                entry["level"],
                entry["message"],
                save_to_db=False,
            )
    elif evt_type == "transcript":
        txt = (event.get("text") or "").strip()
        if txt:
            main_title.configure(text=fix_arabic(f'"{txt[:64]}"', max_line_chars=38))
            sub_title.configure(text="Processing your request...", text_color="#6E6E77")
    elif evt_type == "ai_error":
        msg = (event.get("message") or "AI service configuration error.").strip()
        _last_response_ts = time.monotonic()
        set_status("waiting", preserve_recent_reply=True)
        sub_title.configure(text=fix_arabic(msg[:160], max_line_chars=56), text_color="#FF6B6B")
        _show_global_alert_toast(msg, accent="#FF5252", duration_ms=6500)
    elif evt_type == "reminder":
        msg = (event.get("text") or "").strip()
        if msg:
            _last_response_ts = time.monotonic()
            sub_title.configure(
                text=fix_arabic(msg[:160], max_line_chars=56),
                text_color="#6E6E77",
            )
    elif evt_type == "response":
        txt = (event.get("text") or "").strip()
        if txt:
            _last_response_ts = time.monotonic()
            is_err = bool(event.get("error_code"))
            sub_title.configure(
                text=fix_arabic(txt[:160], max_line_chars=56),
                text_color="#FF6B6B" if is_err else "#6E6E77",
            )
    elif evt_type == "turn_completed":
        if "history" in pages and hasattr(pages["history"], "add_live_turn"):
            pages["history"].add_live_turn(
                user_request=event.get("user_request", ""),
                ai_response=event.get("ai_response", ""),
                tools_used=event.get("tools_used") or [],
                model=event.get("model", "GENO"),
                status=event.get("status", "DONE"),
            )
            _cached_history_sessions = pages["history"].backend.sessions
            _history_hydrated = True
        elif _history_hydrated:
            _append_cached_turn(event)
        else:
            _history_dirty = True


def _poll_daemon_events() -> None:
    """Drain queued IPC & DB hydration events strictly on the Tk main thread."""
    if _ipc_stop_event.is_set():
        return
    processed = 0
    while processed < 50:
        try:
            evt = _gui_event_queue.get_nowait()
        except queue.Empty:
            break
        try:
            _apply_daemon_event(evt)
        except Exception:
            pass
        processed += 1
    try:
        app.after(40, _poll_daemon_events)
    except Exception:
        pass


_global_toast_frame = None
_global_toast_timer = None


def _show_global_alert_toast(
    message: str,
    accent: Optional[str] = None,
    duration_ms: int = 6500,
    *,
    level: Optional[str] = None,
) -> None:
    """Display a color-coded floating toast banner across any active tab in the GENO window.

    Levels:
    - `success`: green (`✓`) — e.g. payment confirmed, login succeeded
    - `warning`: amber/yellow (`⏳`) — e.g. generating checkout link, waiting for payment
    - `error`:   red (`⚠`) — actual errors/failures
    """
    global _global_toast_frame, _global_toast_timer
    try:
        if _global_toast_timer is not None:
            app.after_cancel(_global_toast_timer)
            _global_toast_timer = None
        if _global_toast_frame is not None and _global_toast_frame.winfo_exists():
            _global_toast_frame.destroy()

        eff_level = (level or "").strip().lower()
        if not eff_level:
            acc_low = (accent or "").strip().lower()
            if acc_low in ("#4ade80", "#34d399", "#22c55e", "#10b981"):
                eff_level = "success"
            elif acc_low in ("#f59e0b", "#fbbf24", "#eab308"):
                eff_level = "warning"
            else:
                eff_level = "error"

        styles = {
            "success": ("#0F1D16", "#34D399", "✓"),
            "warning": ("#1E180D", "#F59E0B", "⏳"),
            "error": ("#1D1214", "#FF5252", "⚠"),
        }
        bg_col, border_col, icon_char = styles.get(eff_level, styles["error"])
        if accent:
            border_col = accent

        _global_toast_frame = ctk.CTkFrame(
            app,
            fg_color=bg_col,
            border_width=1,
            border_color=border_col,
            corner_radius=12,
        )
        ctk.CTkLabel(
            _global_toast_frame,
            text=icon_char,
            text_color=border_col,
            font=(FONT_UI, 14, "bold"),
        ).pack(side="left", padx=(14, 8), pady=10)
        ctk.CTkLabel(
            _global_toast_frame,
            text=fix_arabic(message, max_line_chars=66),
            text_color="#F5F5F7",
            font=(FONT_UI, 12, "bold"),
            justify="right" if has_arabic(message) else "left",
            wraplength=560,
        ).pack(side="left", padx=(0, 14), pady=10)

        def _dismiss():
            global _global_toast_frame, _global_toast_timer
            if _global_toast_frame is not None and _global_toast_frame.winfo_exists():
                _global_toast_frame.destroy()
            _global_toast_frame = None
            _global_toast_timer = None

        ctk.CTkButton(
            _global_toast_frame,
            text="✕",
            width=26,
            height=26,
            corner_radius=13,
            fg_color="transparent",
            hover_color="#2D1B1E",
            text_color="#A1A1AA",
            font=(FONT_UI, 11, "bold"),
            command=_dismiss,
        ).pack(side="right", padx=(0, 8), pady=6)

        _global_toast_frame.place(relx=0.5, rely=0.92, anchor="s")
        _global_toast_frame.lift()
        _global_toast_timer = app.after(duration_ms, _dismiss)
    except Exception:
        pass


_gui_closing: bool = False


def _on_gui_close() -> None:
    """Close ONLY the GUI Process cleanly (guarantees exit even if a background thread hangs)."""
    global _gui_closing
    if _gui_closing:
        return
    _gui_closing = True
    _ipc_stop_event.set()
    # Watchdog: if Tk or a C extension stalls teardown, force-exit the GUI process after 1.5s
    def _force_exit_watchdog() -> None:
        time.sleep(1.5)
        os._exit(0)
    threading.Thread(target=_force_exit_watchdog, name="geno-gui-exit-wd", daemon=True).start()
    try:
        app.quit()
    except Exception:
        pass
    try:
        app.destroy()
    except Exception:
        pass


app.protocol("WM_DELETE_WINDOW", _on_gui_close)

try:
    import signal as _signal

    def _on_gui_signal(_signum, _frame) -> None:
        try:
            app.after(0, _on_gui_close)
        except Exception:
            os._exit(0)

    _signal.signal(_signal.SIGINT, _on_gui_signal)
    _signal.signal(_signal.SIGTERM, _on_gui_signal)
except Exception:
    pass


def _ensure_daemon_after_paint() -> None:
    """Spawn the Background Services Process off-thread AFTER the GUI is painted on screen."""
    if os.environ.get("GENO_NO_AUTO_DAEMON") == "1":
        return

    def _worker() -> None:
        try:
            from app import ensure_background_daemon_running
            no_voice = os.environ.get("GENO_DAEMON_NO_VOICE") == "1"
            ensure_background_daemon_running(no_voice=no_voice, wait_seconds=0.0)
        except Exception:
            pass

    threading.Thread(target=_worker, name="geno-gui-ensure-daemon", daemon=True).start()


_gui_ready_triggered: bool = False


def _on_gui_ready() -> None:
    """Runs ONLY AFTER the GUI window is actually mapped on screen and idle (no fixed timer!)."""
    _apply_window_icon()
    animate_home_orb()
    if GenoIPCClient is not None:
        GenoIPCClient().subscribe_background(_on_daemon_event, _ipc_stop_event, role="gui")
    _poll_daemon_events()
    _start_async_hydration(sync_url=True)
    _refresh_header_deps_async()
    _ensure_daemon_after_paint()


def _on_window_mapped(event) -> None:
    global _gui_ready_triggered
    if _gui_ready_triggered or event.widget is not app:
        return
    _gui_ready_triggered = True
    # Wait until Tk finishes painting every widget & event queue goes idle,
    # then start background hydration and spawn the daemon (works cleanly on slow HDDs).
    app.after_idle(_on_gui_ready)


def run_gui():
    app.bind("<Map>", _on_window_mapped, add="+")
    app.mainloop()

if __name__ == "__main__":
    run_gui()