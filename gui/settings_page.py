import json
import math
import os
import platform
import sys
import threading
import time
import tkinter as tk
from collections import deque

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageTk

# ضمان إيجاد upgrade_page.py والصور حتى لو تم عمل import من صفحة Home في فولدر أعلى
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

try:
    from upgrade_page import UpgradePage
except ImportError as e:
    UpgradePage = None
    print(f"[GENO Warning] تعذر استيراد upgrade_page.py: {e}")

# ==============================================================================
#  PALETTE & DESIGN TOKENS
# ==============================================================================
BG_MAIN         = "#0D0D0D"
BG_CARD         = "#141416"
BG_CARD_ACTIVE  = "#1B1011"
BG_INPUT        = "#101012"
BG_DROPDOWN     = "#17171A"

BORDER_SUBTLE   = "#26262A"
BORDER_INPUT    = "#2A2A2F"
BORDER_ACTIVE   = "#FF5252"

ACCENT_RED      = "#FF5252"
ACCENT_RED_HOV  = "#FF6B6B"
ACCENT_RED_DIM  = "#783132"
ACCENT_RED_BG   = "#2B1415"

TEXT_PRIMARY    = "#F5F5F7"
TEXT_SECONDARY  = "#8E8E93"
TEXT_DARK       = "#0D0D0D"
TEXT_GREEN      = "#5CE08B"

FONT_FAMILY     = "Segoe UI" if platform.system() == "Windows" else "DejaVu Sans"
FONT_MONO       = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"

AI_PROVIDER_DEFAULTS = {
    "Grok (xAI)": "grok-4",
    "GPT (OpenAI)": "gpt-4o",
    "Claude (Anthropic)": "claude-sonnet-4",
    "Gemini (Google)": "gemini-2.5-pro",
}


# ==============================================================================
#  BACKEND INTEGRATION LAYER (TEAM HOOKS: DB / LINUX / AI / VOICE)
# ==============================================================================
class GenoBackend:
    """
    طبقة الربط بين الواجهة والداتابيز والسيستم والـ AI.
    التيم يقدر يمرر object مخصص لـ GenoSettingsPage(parent, backend=...)
    أو يعدّل الدوال دي مباشرة للربط مع SQLite و Linux و VOSK.
    """
    CONFIG_FILE = os.path.join(_CURRENT_DIR, "geno_settings_state.json")

    def __init__(self):
        self.state = self.load_settings()

    def load_settings(self) -> dict:
        default_state = {
            "voice_style": "Calm",          # Calm | Clear | Warm
            "speaking_speed": 55,           # 0 - 100
            "volume": 70,                   # 0 - 100
            "wake_word": True,
            "speak_responses": True,
            "confirmation_sounds": True,
            "process_offline": True,
            "launch_at_login": False,
            "plan": "free_plan",            # free_plan | echo_plan
            "selected_provider": "Grok (xAI)",
            "provider_configs": {
                k: {"model_name": v, "api_key": ""} for k, v in AI_PROVIDER_DEFAULTS.items()
            },
            "local_models_installed": False,
            "mcp_base_url": "http://127.0.0.1:7421/mcp",
            "mcp_api_key": "geno_mcp_7f3a91c2d84e5b06",
        }
        # [DB TEAM HOOK]: Replace JSON read with SQLite query
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    default_state.update(saved)
            except Exception:
                pass
        return default_state

    def _persist(self):
        # [DB TEAM HOOK]: Replace JSON write with SQLite UPDATE + COMMIT
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception:
            pass

    def update_setting(self, key: str, value):
        self.state[key] = value
        self._persist()
        # [LINUX TEAM HOOK]: ~/.config/autostart/geno.desktop when key == "launch_at_login"
        # [VOICE/AI TEAM HOOK]: Apply voice_style / speaking_speed / volume / wake_word live

    def save_api_key(self, provider: str, model_name: str, api_key: str):
        # [DB/SECURITY TEAM HOOK]: Store encrypted key or OS keyring
        if "provider_configs" not in self.state:
            self.state["provider_configs"] = {}
        self.state["selected_provider"] = provider
        self.state["provider_configs"][provider] = {
            "model_name": model_name,
            "api_key": api_key,
        }
        self._persist()

    def set_plan(self, plan_id: str):
        # [BILLING TEAM HOOK]: Verify payment status before upgrading to "echo_plan"
        self.state["plan"] = plan_id
        self._persist()

    def start_local_model_install(self, on_progress, on_complete):
        """
        [AI/LINUX TEAM HOOK]: استبدل الـ loop ده بتحميل الموديلات الحقيقي
        وابعت النسبة المئوية (0..100) لدالة on_progress(pct).
        """
        def worker():
            for pct in range(0, 101, 2):
                time.sleep(0.055)
                on_progress(pct)
            self.state["local_models_installed"] = True
            self._persist()
            on_complete()

        threading.Thread(target=worker, daemon=True).start()


# ==============================================================================
#  HELPER: LOAD PULSING LOGO FRAMES (pic2a.png)
# ==============================================================================
def load_geno_logo_frames(path="pic2a", base_size=90, steps=24, min_scale=0.93, max_scale=1.06):
    """
    يحمّل pic2a.png ويجهّز فريمات PIL RGBA متدرجة مرة واحدة لأنيميشن نبض ناعم بدون استهلاك CPU.
    """
    stem = os.path.splitext(path)[0]
    candidates = [
        f"{stem}.png", f"{stem}.PNG",
        path,
        f"{stem}.jpeg", f"{stem}.jpg", f"{stem}.JPEG", f"{stem}.JPG",
    ]

    img_path = None
    for name in candidates:
        full = name if os.path.isabs(name) else os.path.join(_CURRENT_DIR, name)
        if os.path.exists(full):
            img_path = full
            break

    if not img_path:
        print(f"[GENO Logo Error] لم يتم العثور على الصورة pic2a.png في: {_CURRENT_DIR}")
        return []

    try:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = Image.open(img_path).convert("RGBA")
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

        orig_w, orig_h = img.size
        scale_base = base_size / max(orig_w, orig_h)

        frames = []
        for i in range(steps):
            t = i / max(1, steps - 1)
            sc = min_scale + (max_scale - min_scale) * t
            nw = max(1, int(round(orig_w * scale_base * sc)))
            nh = max(1, int(round(orig_h * scale_base * sc)))
            frames.append(img.resize((nw, nh), resample))
        return frames
    except Exception as e:
        print(f"[GENO Logo Error] فشل تحميل الصورة ({img_path}): {e}")
        return []


# ==============================================================================
#  CUSTOM WIDGET: SEGMENTED VOICE SELECTOR (Calm | Clear | Warm)
# ==============================================================================
class VoiceSegmentedControl(ctk.CTkFrame):
    def __init__(self, master, values, initial, command=None, **kwargs):
        super().__init__(
            master,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            corner_radius=10,
            **kwargs,
        )
        self.command = command
        self.selected = initial
        self.buttons = {}

        for idx, val in enumerate(values):
            self.grid_columnconfigure(idx, weight=1)
            btn = ctk.CTkButton(
                self,
                text=val,
                height=36,
                corner_radius=8,
                font=(FONT_FAMILY, 13, "bold"),
                command=lambda v=val: self.select(v),
            )
            btn.grid(row=0, column=idx, padx=4, pady=4, sticky="ew")
            self.buttons[val] = btn

        self._refresh_styles()

    def select(self, value, trigger=True):
        self.selected = value
        self._refresh_styles()
        if trigger and self.command:
            self.command(value)

    def _refresh_styles(self):
        for val, btn in self.buttons.items():
            if val == self.selected:
                btn.configure(
                    fg_color=ACCENT_RED,
                    hover_color=ACCENT_RED_HOV,
                    text_color=TEXT_DARK,
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    hover_color="#1D1D22",
                    text_color=TEXT_PRIMARY,
                )


# ==============================================================================
#  CUSTOM WIDGET: SLEEK DARK DROPDOWN MENU
# ==============================================================================
class ModernDropdown(ctk.CTkFrame):
    def __init__(self, master, root_window, options, initial, on_change=None, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.root_window = root_window
        self.options = options
        self.selected = initial
        self.on_change = on_change
        self.popup = None
        self._global_bound = False

        self.trigger = ctk.CTkButton(
            self,
            text=f"  {self.selected}",
            anchor="w",
            height=42,
            corner_radius=10,
            fg_color=BG_INPUT,
            hover_color="#18181D",
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 13, "bold"),
            command=self.toggle_menu,
        )
        self.trigger.pack(fill="x")

        self.arrow_lbl = ctk.CTkLabel(
            self.trigger,
            text="▾",
            text_color=TEXT_SECONDARY,
            font=(FONT_FAMILY, 12),
            fg_color="transparent",
        )
        self.arrow_lbl.place(relx=0.94, rely=0.5, anchor="center")
        self.arrow_lbl.bind("<Button-1>", lambda _e: self.toggle_menu())

    def toggle_menu(self):
        if self.popup and self.popup.winfo_exists():
            self.close_menu()
        else:
            self.open_menu()

    def open_menu(self):
        self.close_menu()
        self.root_window.update_idletasks()
        x = self.trigger.winfo_rootx() - self.root_window.winfo_rootx()
        y = self.trigger.winfo_rooty() - self.root_window.winfo_rooty()
        w = self.trigger.winfo_width()

        menu_h = len(self.options) * 40 + 14
        top_y = max(12, y - menu_h + 32)

        self.popup = ctk.CTkFrame(
            self.root_window,
            width=w,
            fg_color=BG_DROPDOWN,
            border_width=1,
            border_color="#323238",
            corner_radius=12,
        )
        self.popup.place(x=x, y=top_y)
        self.popup.lift()

        for opt in self.options:
            is_sel = opt == self.selected
            btn = ctk.CTkButton(
                self.popup,
                text=f"  {opt}",
                anchor="w",
                width=w - 14,
                height=36,
                corner_radius=8,
                fg_color=ACCENT_RED_BG if is_sel else "transparent",
                hover_color="#2A1718" if is_sel else "#222228",
                text_color=ACCENT_RED if is_sel else TEXT_PRIMARY,
                font=(FONT_FAMILY, 13, "bold" if is_sel else "normal"),
                command=lambda o=opt: self._choose(o),
            )
            btn.pack(padx=7, pady=2, fill="x")

        if not self._global_bound:
            self.root_window.bind("<Button-1>", self._on_global_click, add="+")
            self._global_bound = True

    def _on_global_click(self, event):
        if not self.winfo_exists():
            return
        if not self.popup or not self.popup.winfo_exists():
            return
        curr = event.widget
        while curr:
            if curr in (self.popup, self.trigger, self.arrow_lbl):
                return
            curr = getattr(curr, "master", None)
        self.close_menu()

    def _choose(self, option):
        self.selected = option
        self.trigger.configure(text=f"  {option}")
        self.close_menu()
        if self.on_change:
            self.on_change(option)

    def close_menu(self):
        if self.popup and self.popup.winfo_exists():
            self.popup.destroy()
        self.popup = None

    def destroy(self):
        self.close_menu()
        super().destroy()


# ==============================================================================
#  ANIMATED CANVAS: GENO PULSING ORB + ORBITING DOT + SIGNAL RAYS
# ==============================================================================
# ==============================================================================
#  ANIMATED CANVAS: GENO SMOOTH PIL GLOWING ORB + CURVED ENERGY PULSES
# ==============================================================================
# ==============================================================================
#  ANIMATED CANVAS: GENO PULSING CRIMSON AURA ORB + CURVED ENERGY PULSES
# ==============================================================================
class GenoOrbCanvas(tk.Canvas):
    W, H = 260, 300
    FPS = 24
    ORBIT_PERIOD_SEC = 14.0   # لفة كاملة للكورة الحمراء كل 14 ثانية (مع عقارب الساعة)
    GLOW_PERIOD_SEC  = 4.0    # دورة نبض وتوسّع التوهج الأحمر حوالين الدائرة
    PULSE_PERIOD_SEC = 3.2    # سرعة الشُرَط اللي بتسافر للنقط الـ 3

    def __init__(self, master, plan_text="free_plan", on_click=None, logo_path="pic2a"):
        super().__init__(
            master,
            width=self.W,
            height=self.H,
            bg=BG_MAIN,
            highlightthickness=0,
            bd=0,
        )
        self.plan_text = plan_text
        self.on_click = on_click
        self.expanded = False
        self.active_index = None
        self.hovering = False
        self.paused = False
        self._alive = True
        self._anim_job = None
        self._t0 = time.perf_counter()

        self.cx, self.cy = 112, 150
        self.r_outer = 80
        self.r_inner = 68
        self.node_x = 244
        self.node_ys = [52, 150, 248]

        self._photo = None
        self._img_id = None

        self.logo_frames = load_geno_logo_frames(
          logo_path, base_size=86, steps=16, min_scale=0.93, max_scale=1.06
      )
        self._orb_glow_frames = self._build_pulsing_orb_frames(steps=14)
        self._dot_sprite = self._build_orbit_dot_sprite()
        self._badge_sprite = self._build_badge_sprite(self.plan_text)
        self._paths = self._precompute_curve_paths(samples=54)

        self.bind("<Motion>", self._on_motion)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Leave>", self._on_leave)

        self.after(15, self._animate)

    # --- Public API ---
    def set_plan_text(self, text: str):
        if text != self.plan_text:
            self.plan_text = text
            self._badge_sprite = self._build_badge_sprite(text)

    def set_state(self, expanded: bool, active_index=None):
        self.expanded = expanded
        self.active_index = active_index

    def set_paused(self, paused: bool):
        self.paused = paused

    def destroy(self):
        self._alive = False
        if self._anim_job:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
        super().destroy()

    # --- Mouse Interaction ---
    def _in_orb(self, x, y):
        return math.hypot(x - self.cx, y - self.cy) <= self.r_outer + 8

    def _on_motion(self, event):
        inside = self._in_orb(event.x, event.y)
        self.hovering = inside
        self.configure(cursor="hand2" if inside else "")

    def _on_leave(self, _event):
        self.hovering = False
        self.configure(cursor="")

    def _on_click(self, event):
        if self._in_orb(event.x, event.y) and self.on_click:
            self.on_click()

    # --- Pre-baked Pulsing Orb Frames ---
    def _load_mono_font(self, size: int):
        candidates = (
            ["consolab.ttf", "courbd.ttf", "segoeuib.ttf"]
            if platform.system() == "Windows"
            else ["DejaVuSansMono-Bold.ttf", "DejaVuSans-Bold.ttf"]
        )
        for name in candidates:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
        return ImageFont.load_default()

    def _build_pulsing_orb_frames(self, steps=20):
        """
        يبني فريمات متدرجة للتوهج الأحمر الخارجي + حلقة الإضاءة + الدائرة المنقطة
        بحيث الهالة تتوسع وتقوى وتهدى بنعومة زي الفيديو بالظبط.
        """
        W, H = self.W, self.H
        cx, cy = self.cx, self.cy
        r_out, r_in = self.r_outer, self.r_inner
        resample = getattr(Image, "Resampling", Image).LANCZOS
        SS = 2

        # رسم الدائرة المنقطة مرة واحدة (قالب 2x ناعم)
        dash_mask_hi = Image.new("L", (W * SS, H * SS), 0)
        dmd = ImageDraw.Draw(dash_mask_hi)
        dash_count = 72
        step_deg = 360.0 / dash_count
        box_out = ((cx - r_out) * SS, (cy - r_out) * SS, (cx + r_out) * SS, (cy + r_out) * SS)
        for k in range(dash_count):
            a0 = k * step_deg
            dmd.arc(box_out, start=a0, end=a0 + 2.5, fill=255, width=int(1.3 * SS))
        dash_mask = dash_mask_hi.resize((W, H), resample)

        # جسم الدائرة الداكن الداخلي (قالب 2x ناعم)
        body_mask_hi = Image.new("L", (W * SS, H * SS), 0)
        ImageDraw.Draw(body_mask_hi).ellipse(
            ((cx - r_in) * SS, (cy - r_in) * SS, (cx + r_in) * SS, (cy + r_in) * SS),
            fill=255,
        )
        body_mask = body_mask_hi.resize((W, H), resample)

        frames = []
        for i in range(steps):
            p = i / max(1, steps - 1)  # 0.0 (أهدى لحظة) -> 1.0 (أقوى وأوسع نبضة)
            base = Image.new("RGBA", (W, H), (13, 13, 13, 255))

            # 1) التوهج الأحمر الخارجي الواسع (يتوسع ويقوى مع النبضة)
            aura = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ar = r_in + 10 + p * 14  # يتوسع لحد r_outer + 12
            aura_alpha = int(75 + p * 145)
            ImageDraw.Draw(aura).ellipse(
                (cx - ar, cy - ar, cx + ar, cy + ar),
                fill=(220, 32, 34, aura_alpha),
            )
            aura = aura.filter(ImageFilter.GaussianBlur(14 + p * 6))
            base = Image.alpha_composite(base, aura)

            # 2) توهج مركز قوي حوالين حافة الدائرة الداخلية
            rim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            rim_alpha = int(95 + p * 145)
            ImageDraw.Draw(rim).ellipse(
                (cx - r_in - 2, cy - r_in - 2, cx + r_in + 2, cy + r_in + 2),
                outline=(255, 58, 54, rim_alpha),
                width=int(6 + p * 4),
            )
            rim = rim.filter(ImageFilter.GaussianBlur(6 + p * 2))
            base = Image.alpha_composite(base, rim)

            # 3) ملء قلب الدائرة الداكن مع لمعة حمراء دافئة في المنتصف بتتنفس
            body_fill = Image.new("RGBA", (W, H), (19, 8, 9, 255))
            inner_gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ir = 40 + p * 14
            ImageDraw.Draw(inner_gl).ellipse(
                (cx - ir, cy - ir, cx + ir, cy + ir),
                fill=(135, 22, 24, int(70 + p * 80)),
            )
            inner_gl = inner_gl.filter(ImageFilter.GaussianBlur(16))
            body_fill = Image.alpha_composite(body_fill, inner_gl)
            base.paste(body_fill, (0, 0), body_mask)

            # 4) خط الحافة الدقيقة للدائرة الداخلية (ينوّر مع النبضة)
            edge_hi = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
            edge_col = (int(110 + p * 115), int(34 + p * 36), int(36 + p * 34), int(185 + p * 65))
            ImageDraw.Draw(edge_hi).ellipse(
                ((cx - r_in) * SS, (cy - r_in) * SS, (cx + r_in) * SS, (cy + r_in) * SS),
                outline=edge_col,
                width=int(1.5 * SS),
            )
            base = Image.alpha_composite(base, edge_hi.resize((W, H), resample))

            # 5) الحلقة المنقطة الخارجية (بتقوى سنة مع النبضة)
            dash_col = (int(135 + p * 75), int(44 + p * 28), int(44 + p * 26), int(155 + p * 75))
            dash_layer = Image.new("RGBA", (W, H), dash_col)
            dash_layer.putalpha(
                dash_mask.point([int(v * (dash_col[3] / 255.0)) for v in range(256)])
            )
            base = Image.alpha_composite(base, dash_layer)

            frames.append(base)
        return frames

    def _build_orbit_dot_sprite(self) -> Image.Image:
        S = 44
        c = S // 2
        resample = getattr(Image, "Resampling", Image).LANCZOS

        glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        ImageDraw.Draw(glow).ellipse((c - 9, c - 9, c + 9, c + 9), fill=(255, 62, 58, 200))
        glow = glow.filter(ImageFilter.GaussianBlur(5.8))

        SS = 2
        core = Image.new("RGBA", (S * SS, S * SS), (0, 0, 0, 0))
        cd = ImageDraw.Draw(core)
        cd.ellipse(((c - 4.2) * SS, (c - 4.2) * SS, (c + 4.2) * SS, (c + 4.2) * SS), fill=(255, 86, 80, 255))
        cd.ellipse(((c - 2.1) * SS, (c - 2.1) * SS, (c + 2.1) * SS, (c + 2.1) * SS), fill=(255, 210, 205, 255))
        core = core.resize((S, S), resample)
        return Image.alpha_composite(glow, core)

    def _build_badge_sprite(self, text: str) -> Image.Image:
        bw, bh = 86, 22
        SS = 2
        resample = getattr(Image, "Resampling", Image).LANCZOS
        im = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
        ImageDraw.Draw(im).rounded_rectangle(
            (0, 0, bw * SS - 1, bh * SS - 1),
            radius=(bh * SS) // 2,
            fill=(52, 17, 19, 220),
            outline=(100, 34, 36, 125),
            width=SS,
        )
        im = im.resize((bw, bh), resample)
        ImageDraw.Draw(im).text(
            (bw / 2.0, bh / 2.0),
            text,
            font=self._load_mono_font(11),
            fill=(255, 96, 94, 248),
            anchor="mm",
        )
        return im

    def _precompute_curve_paths(self, samples=54):
        cx, cy, r = self.cx, self.cy, self.r_outer + 3
        ex = self.node_x - 8

        def cubic(p0, p1, p2, p3):
            pts = []
            for k in range(samples + 1):
                t = k / float(samples)
                u = 1.0 - t
                x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
                y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
                pts.append((x, y))
            return pts

        ang_top = -0.56
        p0_t = (cx + r * math.cos(ang_top), cy + r * math.sin(ang_top))
        p3_t = (ex, self.node_ys[0])
        top_pts = cubic(p0_t, (p0_t[0] + 22, p0_t[1] - 18), (p3_t[0] - 28, p3_t[1]), p3_t)

        p0_m = (cx + r, cy)
        p3_m = (ex, self.node_ys[1])
        mid_pts = cubic(p0_m, (p0_m[0] + 20, cy), (p3_m[0] - 20, cy), p3_m)

        ang_bot = 0.56
        p0_b = (cx + r * math.cos(ang_bot), cy + r * math.sin(ang_bot))
        p3_b = (ex, self.node_ys[2])
        bot_pts = cubic(p0_b, (p0_b[0] + 22, p0_b[1] + 18), (p3_b[0] - 28, p3_b[1]), p3_b)

        return [top_pts, mid_pts, bot_pts]

    def _draw_fallback_logo_pil(self, frame: Image.Image):
        d = ImageDraw.Draw(frame)
        cx, cy = self.cx, self.cy - 12
        d.arc((cx - 30, cy - 30, cx + 30, cy + 30), start=35, end=325, fill=(225, 225, 232, 255), width=9)
        for dx, h in [(-13, 8), (-6, 16), (0, 24), (6, 16), (13, 8)]:
            d.line((cx + dx, cy - h // 2, cx + dx, cy + h // 2), fill=(255, 82, 82, 255), width=3)

    # --- Main Smooth Animation Loop (40 FPS) ---
    def _animate(self):
        if not self._alive or not self.winfo_exists():
            return

        if self.paused or not self.winfo_ismapped():
            self._anim_job = self.after(120, self._animate)
            return

        t_start = time.perf_counter()   # <-- لازم يكون هنا بنفس مسافة الـ if مش جواها
        t = t_start - self._t0

        # 1) اختيار فريم التوهج الأحمر النابض (يتوسع ويقوى ويرجع يهدى كل 4 ثواني)
        glow_wave = 0.5 + 0.5 * math.sin(t * (2.0 * math.pi / self.GLOW_PERIOD_SEC))
        if self.hovering:
            glow_wave = min(1.0, 0.35 + glow_wave * 0.65)
        g_idx = int(round(glow_wave * (len(self._orb_glow_frames) - 1)))
        frame = self._orb_glow_frames[g_idx].copy()

        # 2) نبض اللوجو في المنتصف متزامن مع التوهج
        if self.logo_frames:
            l_idx = int(round(glow_wave * (len(self.logo_frames) - 1)))
            lg = self.logo_frames[l_idx]
            frame.alpha_composite(lg, (self.cx - lg.width // 2, (self.cy - 12) - lg.height // 2))
        else:
            self._draw_fallback_logo_pil(frame)

        # 3) بادج الخطة ("free_plan" / "echo_plan")
        frame.alpha_composite(
            self._badge_sprite,
            (self.cx - self._badge_sprite.width // 2, self.cy + 34),
        )

        # 4) النبضات المنحنية الـ 3 والدوائر الفاضية
        overlay = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        for i, pts in enumerate(self._paths):
            ny = self.node_ys[i]
            is_active = self.expanded and (self.active_index == i)

            phase = ((t / self.PULSE_PERIOD_SEC) + i * 0.333) % 1.0
            seg_len = 0.19 if self.expanded else 0.14
            p_start = max(0.0, phase - seg_len)
            p_end = min(1.0, phase)

            fade_in = min(1.0, phase / 0.14)
            fade_out = min(1.0, (1.0 - phase) / 0.16)
            env = max(0.0, min(1.0, fade_in * fade_out))

            if p_end > p_start and env > 0.02:
                n_pts = len(pts) - 1
                i0 = int(p_start * n_pts)
                i1 = max(i0 + 1, int(p_end * n_pts))
                seg_pts = pts[i0 : i1 + 1]

                if len(seg_pts) >= 2:
                    glow_a = int((115 if is_active else 70) * env)
                    od.line(seg_pts, fill=(255, 64, 62, glow_a), width=4, joint="curve")
                    core_a = int((245 if is_active else 195) * env)
                    core_col = (255, 92, 88, core_a) if is_active else (220, 76, 74, core_a)
                    od.line(seg_pts, fill=core_col, width=2 if is_active else 1, joint="curve")

            if self.expanded:
                tick_col = (255, 86, 82, 210) if is_active else (175, 58, 58, 130)
                od.line(pts[:8], fill=tick_col, width=2 if is_active else 1)
                od.line(pts[-6:], fill=tick_col, width=2 if is_active else 1)

            arrival = max(0.0, 1.0 - abs(phase - 0.90) / 0.14)
            nr = 6.0
            if is_active or arrival > 0.15:
                ha = int(95 if is_active else 60 * arrival)
                od.ellipse(
                    (self.node_x - nr - 4, ny - nr - 4, self.node_x + nr + 4, ny + nr + 4),
                    fill=(255, 68, 64, ha),
                )

            ring_a = 245 if is_active else int(145 + 90 * arrival)
            ring_col = (255, 88, 84, ring_a) if is_active else (142, 48, 48, ring_a)
            od.ellipse(
                (self.node_x - nr, ny - nr, self.node_x + nr, ny + nr),
                fill=(13, 13, 13, 255),
                outline=ring_col,
                width=2 if is_active else 1,
            )

        frame = Image.alpha_composite(frame, overlay)

        # 5) الكورة الحمراء المضيئة اللي بتلف على المدار المنقّط
        angle = 0.5 + t * (2.0 * math.pi / self.ORBIT_PERIOD_SEC)
        ox = int(round(self.cx + self.r_outer * math.cos(angle)))
        oy = int(round(self.cy + self.r_outer * math.sin(angle)))
        frame.alpha_composite(
            self._dot_sprite,
            (ox - self._dot_sprite.width // 2, oy - self._dot_sprite.height // 2),
        )

        rgb = frame.convert("RGB")
        if self._photo is None:
            self._photo = ImageTk.PhotoImage(rgb, master=self)
            self._img_id = self.create_image(0, 0, anchor="nw", image=self._photo)
        else:
            self._photo.paste(rgb)

        spent = (time.perf_counter() - t_start) * 1000.0
        self._anim_job = self.after(max(8, int(1000 / self.FPS - spent)), self._animate)
        
# ==============================================================================
#  ANIMATED CANVAS: GLOWING BEZIER CONNECTOR (CARD -> DETAIL PANEL)
# ==============================================================================
class BezierConnectorCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(
            master,
            width=52,
            height=300,
            bg=BG_MAIN,
            highlightthickness=0,
            bd=0,
        )
        self.source_ys = [52, 150, 248]
        self.target_y = 150
        self.active_idx = None
        self.progress = 0.0
        self._job = None

    def connect(self, index):
        self.active_idx = index
        self.progress = 0.0
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
            self._job = None
        if index is None:
            self.delete("all")
            return
        self._step_draw()

    def _cubic_bezier(self, p0, p1, p2, p3, t):
        u = 1 - t
        x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
        y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
        return x, y

    def _step_draw(self):
        if not self.winfo_exists() or self.active_idx is None:
            return
        self.delete("all")
        self.progress = min(1.0, self.progress + 0.14)

        y0 = self.source_ys[self.active_idx]
        y1 = self.target_y
        p0 = (0, y0)
        p1 = (24, y0)
        p2 = (28, y1)
        p3 = (52, y1)

        steps = max(2, int(28 * self.progress))
        coords = []
        for s in range(steps + 1):
            t = s / 28.0
            x, y = self._cubic_bezier(p0, p1, p2, p3, t)
            coords.extend([x, y])

        if len(coords) >= 4:
            self.create_line(*coords, fill="#4D191A", width=5, smooth=True, capstyle=tk.ROUND)
            self.create_line(*coords, fill=ACCENT_RED, width=1.8, smooth=True, capstyle=tk.ROUND)

        if self.progress < 1.0:
            self._job = self.after(18, self._step_draw)

    def destroy(self):
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        super().destroy()


# ==============================================================================
#  MAIN SETTINGS PAGE (EMBEDDABLE CTkFrame FOR TEAMMATE'S HOME APP)
# ==============================================================================
class GenoSettingsPage(ctk.CTkFrame):
    """
    صفحة الإعدادات الكاملة كـ CTkFrame جاهز للتركيب جوه صفحة Home.
    - master: الفريم الأوسط بين الـ Header والـ Sidebar والـ Footer.
    - backend: (اختياري) كائن الداتابيز المشترك من التيم.
    - on_plan_changed: (اختياري) Callback يتنادى لما اليوزر يغير الخطة ("free_plan" | "echo_plan").
    """
    def __init__(self, master, backend=None, on_plan_changed=None, **kwargs):
        super().__init__(master, fg_color=BG_MAIN, corner_radius=0, **kwargs)

        self.backend = backend or GenoBackend()
        self.on_plan_changed = on_plan_changed

        self.hub_expanded = False
        self.active_hub_idx = None
        self.hub_cards = []
        self.copy_timers = {}
        self.toast_frame = None
        self.toast_timer = None
        self.installing_now = False
        self.upgrade_overlay = None
        self.toggle_vars = {}
        self.mcp_inner_entries = set()
        self._mcp_click_bound = False

        # Responsive Scrollable Area
        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=BG_MAIN,
            scrollbar_button_color="#3A3A40",
            scrollbar_button_hover_color="#55555E",
            corner_radius=0,
        )
        self.scroll.pack(fill="both", expand=True)
        self._bind_linux_scroll()

        self.content = ctk.CTkFrame(self.scroll, fg_color="transparent")
        self.content.pack(fill="both", expand=True, padx=24, pady=20)

        self._build_header()
        self._build_top_cards()
        self._build_interactive_hub()
        self._build_mcp_section()

    # --- Public API for Teammate's Home Header / Sidebar ---
    def open_upgrade(self):
        """يمكن لصاحبك ربط زرار Upgrade اللي في الـ Header بهذه الدالة مباشرة."""
        self._open_upgrade_modal()

    def sync_plan_ui(self, plan_id: str):
        """تحديث الخطة في الصفحة لو تم تغييرها من خارج Settings."""
        self.backend.set_plan(plan_id)
        if hasattr(self, "orb_canvas") and self.orb_canvas.winfo_exists():
            self.orb_canvas.set_plan_text(plan_id)
        if hasattr(self, "plan_name_lbl") and self.plan_name_lbl.winfo_exists():
            self.plan_name_lbl.configure(
                text="GENO Echo" if plan_id == "echo_plan" else "GENO Free"
            )

    def destroy(self):
        # تنظيف كل المؤقتات قبل إغلاق أو تبديل الصفحة
        if self.toast_timer:
            try:
                self.after_cancel(self.toast_timer)
            except Exception:
                pass
        for job in list(self.copy_timers.values()):
            if job:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        self._close_upgrade_overlay()
        super().destroy()

    # --- Smooth cross-platform scrolling (Linux safe inside Home) ---
    def _bind_linux_scroll(self):
        if platform.system() == "Linux":
            def _scroll(units):
                if self.winfo_exists() and self.winfo_ismapped():
                    if not (self.upgrade_overlay and self.upgrade_overlay.winfo_exists()):
                        self.scroll._parent_canvas.yview_scroll(units, "units")

            top = self.winfo_toplevel()
            top.bind("<Button-4>", lambda _e: _scroll(-3), add="+")
            top.bind("<Button-5>", lambda _e: _scroll(3), add="+")

    # ==========================================================================
    #  SECTION 1: HEADER & TOP 3 CARDS
    # ==========================================================================
    def _build_header(self):
        hdr = ctk.CTkFrame(self.content, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 20))

        tk.Frame(hdr, width=78, height=1, bg="#5A5A64", bd=0, highlightthickness=0).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(
            hdr,
            text="P R E F E R E N C E S",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Settings",
            font=(FONT_FAMILY, 28, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", pady=(4, 2))
        ctk.CTkLabel(
            hdr,
            text="Tune how GENO listens, speaks, and starts.",
            font=(FONT_FAMILY, 13),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

    def _build_top_cards(self):
        row = ctk.CTkFrame(self.content, fg_color="transparent")
        row.pack(fill="x", pady=(0, 32))
        for col in range(3):
            row.grid_columnconfigure(col, weight=1, uniform="top_cards")

        # --- CARD 1: VOICE ---
        voice_card = self._make_card(row)
        voice_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self._card_section_label(voice_card, "V O I C E")

        self.voice_seg = VoiceSegmentedControl(
            voice_card,
            values=["Calm", "Clear", "Warm"],
            initial=self.backend.state["voice_style"],
            command=lambda val: self.backend.update_setting("voice_style", val),
        )
        self.voice_seg.pack(fill="x", padx=18, pady=(10, 18))

        self._make_slider_row(
            voice_card,
            label="Speaking speed",
            key="speaking_speed",
            initial=self.backend.state["speaking_speed"],
        )
        self._make_slider_row(
            voice_card,
            label="Volume",
            key="volume",
            initial=self.backend.state["volume"],
            bottom_pad=18,
        )

        # --- CARD 2: LISTENING ---
        listen_card = self._make_card(row)
        listen_card.grid(row=0, column=1, sticky="nsew", padx=6)
        self._card_section_label(listen_card, "L I S T E N I N G")

        self._make_toggle_row(
            listen_card,
            title='Wake word “Hey GENO”',
            subtitle="Start listening hands-free",
            key="wake_word",
            divider=True,
        )
        self._make_toggle_row(
            listen_card,
            title="Speak responses",
            subtitle="Read every result aloud",
            key="speak_responses",
            divider=True,
        )
        self._make_toggle_row(
            listen_card,
            title="Confirmation sounds",
            subtitle="Short tone when a command is heard",
            key="confirmation_sounds",
            divider=False,
        )

        # --- CARD 3: SYSTEM ---
        sys_card = self._make_card(row)
        sys_card.grid(row=0, column=2, sticky="nsew", padx=(10, 0))
        self._card_section_label(sys_card, "S Y S T E M")

        self._make_toggle_row(
            sys_card,
            title="Process voice offline",
            subtitle="Audio never leaves this device",
            key="process_offline",
            divider=True,
        )
        self._make_toggle_row(
            sys_card,
            title="Launch at login",
            subtitle="Ready as soon as you sign in",
            key="launch_at_login",
            divider=False,
        )

    def _make_card(self, master):
        return ctk.CTkFrame(
            master,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
        )

    def _card_section_label(self, card, text):
        ctk.CTkLabel(
            card,
            text=text,
            font=(FONT_FAMILY, 10, "bold"),
            text_color=ACCENT_RED,
        ).pack(anchor="w", padx=18, pady=(16, 4))

    def _make_slider_row(self, card, label, key, initial, bottom_pad=12):
        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=18, pady=(6, 4))
        ctk.CTkLabel(hdr, text=label, font=(FONT_FAMILY, 12), text_color=TEXT_SECONDARY).pack(side="left")
        val_lbl = ctk.CTkLabel(hdr, text=f"{int(initial)}%", font=(FONT_FAMILY, 12, "bold"), text_color=TEXT_PRIMARY)
        val_lbl.pack(side="right")

        def on_slide(v):
            iv = int(round(v))
            val_lbl.configure(text=f"{iv}%")
            self.backend.update_setting(key, iv)

        slider = ctk.CTkSlider(
            card,
            from_=0,
            to=100,
            number_of_steps=100,
            progress_color=ACCENT_RED,
            fg_color="#35353B",
            button_color=ACCENT_RED,
            button_hover_color=ACCENT_RED_HOV,
            height=16,
            command=on_slide,
        )
        slider.set(initial)
        slider.pack(fill="x", padx=16, pady=(0, bottom_pad))

    def _make_toggle_row(self, card, title, subtitle, key, divider=True):
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=12)

        txt = ctk.CTkFrame(row, fg_color="transparent")
        txt.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(txt, text=title, font=(FONT_FAMILY, 13, "bold"), text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(txt, text=subtitle, font=(FONT_FAMILY, 11), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(2, 0))

        is_on = bool(self.backend.state[key])
        var = ctk.BooleanVar(value=is_on)
        self.toggle_vars[key] = var

        sw = ctk.CTkSwitch(
            row,
            text="",
            width=46,
            switch_width=44,
            switch_height=24,
            fg_color="#2D2D33",
            progress_color=ACCENT_RED,
            button_color="#FFFFFF",
            button_hover_color="#F0F0F5",
            variable=var,
            command=lambda k=key, v=var: self.backend.update_setting(k, v.get()),
        )
        if is_on:
            sw.select()
        else:
            sw.deselect()
        sw.pack(side="right", padx=(10, 0))

        if divider:
            tk.Frame(card, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", padx=18, pady=2)

    # ==========================================================================
    #  SECTION 2: INTERACTIVE ORB + 3 HUB CARDS + DETAIL PANEL
    # ==========================================================================
    def _build_interactive_hub(self):
        self.hub_wrap = ctk.CTkFrame(self.content, fg_color="transparent")
        self.hub_wrap.pack(fill="x", pady=(4, 34))
        self.hub_wrap.grid_columnconfigure(3, weight=1)

        # Col 0: Glowing Pulsing Orb Canvas
        self.orb_canvas = GenoOrbCanvas(
            self.hub_wrap,
            plan_text=self.backend.state["plan"],
            on_click=self._toggle_hub_cards,
            logo_path="pic2a",
        )
        self.orb_canvas.grid(row=0, column=0, sticky="nw")

        # Col 1: 3 Staggered Hub Cards
        self.cards_col = ctk.CTkFrame(self.hub_wrap, fg_color="transparent", width=278, height=300)
        self.cards_col.grid(row=0, column=1, sticky="nw", padx=(2, 0))
        self.cards_col.grid_propagate(False)

        hub_specs = [
            ("👑", "Membership", "Upgrade your plan, manage billing\nand unlock features."),
            ("☍", "AI Providers", "Connect external AI services\nusing your own API keys."),
            ("▦", "Local Models", "Download, manage and run AI\nmodels directly on your device."),
        ]

        for idx, (icon, title, desc) in enumerate(hub_specs):
            card = self._create_hub_card(self.cards_col, idx, icon, title, desc)
            self.hub_cards.append(card)

        # Col 2: Animated Bezier Connector
        self.bezier_canvas = BezierConnectorCanvas(self.hub_wrap)
        self.bezier_canvas.grid(row=0, column=2, sticky="nw")

        # Col 3: Right Detail Panel Container
        self.detail_container = ctk.CTkFrame(self.hub_wrap, fg_color="transparent")
        self.detail_container.grid(row=0, column=3, sticky="nsew", padx=(0, 4))

    def _create_hub_card(self, parent, idx, icon_char, title, desc):
        card = ctk.CTkFrame(
            parent,
            width=272,
            height=90,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
            cursor="hand2",
        )
        card.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=13, pady=12)

        icon_box = ctk.CTkFrame(inner, width=42, height=42, fg_color=ACCENT_RED_BG, corner_radius=11)
        icon_box.pack(side="left", padx=(0, 12))
        icon_box.pack_propagate(False)
        icon_lbl = ctk.CTkLabel(icon_box, text=icon_char, font=(FONT_FAMILY, 18), text_color=ACCENT_RED)
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        txt = ctk.CTkFrame(inner, fg_color="transparent")
        txt.pack(side="left", fill="both", expand=True)
        t_lbl = ctk.CTkLabel(txt, text=title, font=(FONT_FAMILY, 13, "bold"), text_color=TEXT_PRIMARY, anchor="w")
        t_lbl.pack(anchor="w")
        d_lbl = ctk.CTkLabel(txt, text=desc, font=(FONT_FAMILY, 11), text_color=TEXT_SECONDARY, justify="left", anchor="w")
        d_lbl.pack(anchor="w", pady=(2, 0))

        def on_click(_e):
            self._select_hub_card(idx)

        def on_enter(_e):
            if self.active_hub_idx != idx:
                card.configure(border_color="#4A2627")

        def on_leave(_e):
            if self.active_hub_idx != idx:
                card.configure(border_color=BORDER_SUBTLE)

        for widget in (card, inner, icon_box, icon_lbl, txt, t_lbl, d_lbl):
            widget.bind("<Button-1>", on_click)
            widget.bind("<Enter>", on_enter)
            widget.bind("<Leave>", on_leave)

        return card

    def _toggle_hub_cards(self):
        self.hub_expanded = not self.hub_expanded
        if self.hub_expanded:
            self.orb_canvas.set_state(True, self.active_hub_idx)
            y_positions = [7, 105, 203]
            for i, card in enumerate(self.hub_cards):
                self.after(i * 95, lambda c=card, y=y_positions[i]: self._slide_in_card(c, y))
        else:
            self.active_hub_idx = None
            self.orb_canvas.set_state(False, None)
            self.bezier_canvas.connect(None)
            self._clear_detail_panel()
            for c in self.hub_cards:
                c.configure(fg_color=BG_CARD, border_color=BORDER_SUBTLE)
                c.place_forget()

    def _slide_in_card(self, card, target_y):
        if not self.hub_expanded or not card.winfo_exists():
            return

        def step(x):
            if not self.hub_expanded or not card.winfo_exists():
                return
            card.place(x=x, y=target_y)
            if x < 0:
                self.after(14, lambda: step(min(0, x + 4)))

        step(-16)

    def _select_hub_card(self, idx):
        self.active_hub_idx = idx
        self.orb_canvas.set_state(True, idx)
        self.bezier_canvas.connect(idx)

        for i, card in enumerate(self.hub_cards):
            if i == idx:
                card.configure(fg_color=BG_CARD_ACTIVE, border_color=BORDER_ACTIVE)
            else:
                card.configure(fg_color=BG_CARD, border_color=BORDER_SUBTLE)

        self._clear_detail_panel()
        if idx == 0:
            self._render_membership_panel()
        elif idx == 1:
            self._render_ai_providers_panel()
        elif idx == 2:
            self._render_local_models_panel()

    def _clear_detail_panel(self):
        for w in self.detail_container.winfo_children():
            w.destroy()

    # --- DETAIL PANEL 0: MEMBERSHIP ---
    def _render_membership_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color=BORDER_ACTIVE,
            corner_radius=16,
            height=96,
        )
        panel.pack(fill="x", pady=(102, 0))
        panel.pack_propagate(False)

        left = ctk.CTkFrame(panel, fg_color="transparent")
        left.pack(side="left", padx=22, pady=18)

        ctk.CTkLabel(left, text="YOUR PLAN", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w")
        plan_display = "GENO Echo" if self.backend.state["plan"] == "echo_plan" else "GENO Free"
        self.plan_name_lbl = ctk.CTkLabel(left, text=plan_display, font=(FONT_FAMILY, 18, "bold"), text_color=TEXT_PRIMARY)
        self.plan_name_lbl.pack(anchor="w", pady=(2, 0))

        ctk.CTkButton(
            panel,
            text="Upgrade",
            width=108,
            height=40,
            corner_radius=20,
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOV,
            text_color=TEXT_DARK,
            font=(FONT_FAMILY, 13, "bold"),
            command=self._open_upgrade_modal,
        ).pack(side="right", padx=22)

    def _open_upgrade_modal(self):
        if UpgradePage is None:
            self.show_toast("upgrade_page.py not found!", accent=ACCENT_RED)
            return
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            return

        top = self.winfo_toplevel()
        self.orb_canvas.set_paused(True)
        self.upgrade_overlay = UpgradePage(
            top,
            on_close=self._close_upgrade_overlay,
            on_select=self._on_upgrade_selected,
        )
        self.upgrade_overlay.place(x=0, y=0, relwidth=1, relheight=1)
        self.upgrade_overlay.lift()
        top.bind("<Escape>", self._on_escape_upgrade, add="+")

    def _on_escape_upgrade(self, _event=None):
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            self._close_upgrade_overlay()

    def _close_upgrade_overlay(self):
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            self.upgrade_overlay.destroy()
        self.upgrade_overlay = None
        if hasattr(self, "orb_canvas") and self.orb_canvas.winfo_exists():
            self.orb_canvas.set_paused(False)

    def _on_upgrade_selected(self, plan_key: str):
        plan_map = {"free": "free_plan", "echo": "echo_plan"}
        new_plan_id = plan_map.get(plan_key, "free_plan")
        self._close_upgrade_overlay()
        self._handle_plan_change(new_plan_id)

    def _handle_plan_change(self, new_plan_id: str):
        self.sync_plan_ui(new_plan_id)
        if self.on_plan_changed:
            self.on_plan_changed(new_plan_id)
        plan_title = "GENO Echo" if new_plan_id == "echo_plan" else "GENO Free"
        self.show_toast(f"Active plan updated to {plan_title}", accent=TEXT_GREEN)

    # --- DETAIL PANEL 1: AI PROVIDERS ---
    def _render_ai_providers_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color=BORDER_ACTIVE,
            corner_radius=16,
        )
        panel.pack(fill="x", pady=(6, 0))

        inner = ctk.CTkFrame(panel, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=20, pady=18)

        cur_prov = self.backend.state["selected_provider"]
        prov_cfg = self.backend.state["provider_configs"].get(
            cur_prov, {"model_name": AI_PROVIDER_DEFAULTS[cur_prov], "api_key": ""}
        )

        # SELECT MODEL
        ctk.CTkLabel(inner, text="SELECT MODEL", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 6))
        self.provider_dd = ModernDropdown(
            inner,
            root_window=self.winfo_toplevel(),
            options=list(AI_PROVIDER_DEFAULTS.keys()),
            initial=cur_prov,
            on_change=self._on_provider_changed,
        )
        self.provider_dd.pack(fill="x", pady=(0, 14))

        # MODEL NAME
        ctk.CTkLabel(inner, text="MODEL NAME", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 6))
        self.model_name_entry = ctk.CTkEntry(
            inner,
            height=42,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 13),
        )
        self.model_name_entry.insert(0, prov_cfg["model_name"])
        self.model_name_entry.pack(fill="x", pady=(0, 14))

        # API KEY (Masked with dots •)
        ctk.CTkLabel(inner, text="API KEY", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 6))
        self.api_key_entry = ctk.CTkEntry(
            inner,
            height=42,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            placeholder_text="Paste your API key",
            placeholder_text_color="#6E6E74",
            show="•",
            font=(FONT_FAMILY, 13),
        )
        if prov_cfg.get("api_key"):
            self.api_key_entry.insert(0, prov_cfg["api_key"])
        self.api_key_entry.pack(fill="x", pady=(0, 16))

        self.api_key_entry.bind("<FocusIn>", lambda _e: self.api_key_entry.configure(border_color=ACCENT_RED))
        self.api_key_entry.bind("<FocusOut>", lambda _e: self.api_key_entry.configure(border_color=BORDER_INPUT))
        self.api_key_entry.bind("<KeyRelease>", lambda _e: self._sync_save_key_button())

        self.save_key_btn = ctk.CTkButton(
            inner,
            text="Save key",
            width=106,
            height=38,
            corner_radius=19,
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_DARK,
            command=self._save_provider_key,
        )
        self.save_key_btn.pack(anchor="e")
        self._sync_save_key_button()

    def _on_provider_changed(self, provider: str):
        cfg = self.backend.state["provider_configs"].get(
            provider, {"model_name": AI_PROVIDER_DEFAULTS[provider], "api_key": ""}
        )
        self.model_name_entry.delete(0, "end")
        self.model_name_entry.insert(0, cfg.get("model_name") or AI_PROVIDER_DEFAULTS[provider])

        self.api_key_entry.delete(0, "end")
        if cfg.get("api_key"):
            self.api_key_entry.insert(0, cfg["api_key"])
        self._sync_save_key_button()

    def _sync_save_key_button(self):
        has_key = len(self.api_key_entry.get().strip()) > 0
        if has_key:
            self.save_key_btn.configure(fg_color=ACCENT_RED, hover_color=ACCENT_RED_HOV, state="normal")
        else:
            self.save_key_btn.configure(fg_color=ACCENT_RED_DIM, hover_color=ACCENT_RED_DIM, state="disabled")

    def _save_provider_key(self):
        provider = self.provider_dd.selected
        model_name = self.model_name_entry.get().strip() or AI_PROVIDER_DEFAULTS[provider]
        api_key = self.api_key_entry.get().strip()
        if not api_key:
            return
        self.backend.save_api_key(provider, model_name, api_key)
        self.show_toast(f"API key saved for {provider} ({model_name})", accent=TEXT_GREEN)

    # --- DETAIL PANEL 2: LOCAL MODELS ---
    def _render_local_models_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color=BORDER_ACTIVE,
            corner_radius=16,
        )
        panel.pack(fill="x", pady=(68, 0))

        self.local_inner = ctk.CTkFrame(panel, fg_color="transparent")
        self.local_inner.pack(fill="both", expand=True, padx=22, pady=20)
        self._draw_local_models_state()

    def _draw_local_models_state(self):
        for w in self.local_inner.winfo_children():
            w.destroy()

        ctk.CTkLabel(
            self.local_inner,
            text="LOCAL STATE",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

        if self.backend.state["local_models_installed"]:
            ctk.CTkLabel(
                self.local_inner,
                text="Installed and ready",
                font=(FONT_FAMILY, 18, "bold"),
                text_color=TEXT_GREEN,
            ).pack(anchor="w", pady=(4, 4))
            ctk.CTkLabel(
                self.local_inner,
                text="GENO now runs models on this device.",
                font=(FONT_FAMILY, 12),
                text_color=TEXT_SECONDARY,
            ).pack(anchor="w")
            return

        ctk.CTkLabel(
            self.local_inner,
            text="Not installed",
            font=(FONT_FAMILY, 18, "bold"),
            text_color=ACCENT_RED,
        ).pack(anchor="w", pady=(4, 4))
        ctk.CTkLabel(
            self.local_inner,
            text="Install the models to run GENO fully on this device.",
            font=(FONT_FAMILY, 12),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w", pady=(0, 14))

        self.local_progress = ctk.CTkProgressBar(
            self.local_inner,
            height=6,
            corner_radius=3,
            fg_color="#2D2D33",
            progress_color=ACCENT_RED,
        )
        self.local_progress.set(0)

        self.install_btn = ctk.CTkButton(
            self.local_inner,
            text="Install",
            width=96,
            height=38,
            corner_radius=19,
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOV,
            text_color=TEXT_DARK,
            font=(FONT_FAMILY, 13, "bold"),
            command=self._trigger_local_install,
        )
        self.install_btn.pack(anchor="w")

    def _trigger_local_install(self):
        if self.installing_now:
            return
        self.installing_now = True

        self.install_btn.pack_forget()
        self.local_progress.pack(fill="x", pady=(0, 14))
        self.install_btn.configure(
            text="Installing 0%",
            width=138,
            fg_color=ACCENT_RED_DIM,
            hover_color=ACCENT_RED_DIM,
            state="disabled",
        )
        self.install_btn.pack(anchor="w")

        def on_progress(pct):
            if self.winfo_exists():
                self.after(0, lambda p=pct: self._update_install_ui(p))

        def on_done():
            if self.winfo_exists():
                self.after(0, self._finish_install_ui)

        self.backend.start_local_model_install(on_progress, on_done)

    def _update_install_ui(self, pct):
        if hasattr(self, "local_progress") and self.local_progress.winfo_exists():
            self.local_progress.set(pct / 100.0)
        if hasattr(self, "install_btn") and self.install_btn.winfo_exists():
            self.install_btn.configure(text=f"Installing {pct}%")

    def _finish_install_ui(self):
        self.installing_now = False
        if hasattr(self, "local_inner") and self.local_inner.winfo_exists():
            self._draw_local_models_state()
        self.show_toast("Local models installed and ready", accent=TEXT_GREEN)

# ==========================================================================
    #  SECTION 3: CONNECT AS MCP
    # ==========================================================================
    def _build_mcp_section(self):
        card = self._make_card(self.content)
        card.pack(fill="x", pady=(0, 24))

        self._card_section_label(card, "C O N N E C T   A S   M C P")

        self._make_mcp_row(card, "BASE URL", self.backend.state["mcp_base_url"], row_key="url")
        self._make_mcp_row(card, "API KEY", self.backend.state["mcp_api_key"], row_key="key", bottom_pad=18)

        if not self._mcp_click_bound:
            self.winfo_toplevel().bind("<Button-1>", self._on_mcp_outside_click, add="+")
            self._mcp_click_bound = True

    def _on_mcp_outside_click(self, event):
        if not self.winfo_exists():
            return
        # لو داس على أي خانة كتابة تانية متسحبش منها الفوكس
        if isinstance(event.widget, tk.Entry):
            return
        if self.focus_get() in self.mcp_inner_entries:
            self.focus_set()

    def _make_mcp_row(self, card, label_text, value_text, row_key, bottom_pad=10):
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(8, bottom_pad))
        row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            row,
            text=label_text,
            width=84,
            anchor="w",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))

        # فريم خارجي شفاف بيعمل هالة حمراء ناعمة وقت الضغط
        halo = ctk.CTkFrame(
            row,
            fg_color=BG_CARD,
            corner_radius=12,
        )
        halo.grid(row=0, column=1, sticky="ew", padx=(0, 12))

        val_entry = ctk.CTkEntry(
            halo,
            height=40,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            corner_radius=10,
            font=(FONT_MONO, 12),
            text_color=TEXT_PRIMARY,
        )
        val_entry.pack(fill="both", expand=True, padx=2, pady=2)
        val_entry.insert(0, value_text)
        val_entry.configure(state="readonly")

        # تظبيط لون التحديد الأزرق والخلفية الداخلية
        inner = val_entry._entry
        inner.configure(
            readonlybackground=BG_INPUT,
            selectbackground="#2563EB",
            selectforeground="#FFFFFF",
            cursor="xterm",
        )
        self.mcp_inner_entries.add(inner)

        def select_all(_e=None):
            if val_entry.winfo_exists():
                inner.select_range(0, "end")
                inner.icursor("end")

        def on_focus_in(_e=None):
            if val_entry.winfo_exists():
                halo.configure(fg_color="#3B1516")
                val_entry.configure(border_width=1, border_color=ACCENT_RED)
                self.after(10, select_all)

        def on_focus_out(_e=None):
            if val_entry.winfo_exists():
                halo.configure(fg_color=BG_CARD)
                val_entry.configure(border_color=BORDER_INPUT)
                inner.select_clear()

        inner.bind("<FocusIn>", on_focus_in, add="+")
        inner.bind("<FocusOut>", on_focus_out, add="+")
        inner.bind("<Button-1>", lambda _e: self.after(10, select_all), add="+")

        copy_btn = ctk.CTkButton(
            row,
            text="Copy",
            width=76,
            height=40,
            corner_radius=20,
            fg_color=BG_CARD,
            hover_color="#232329",
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
        )
        copy_btn.configure(
            command=lambda: self._copy_mcp_value(row_key, value_text, copy_btn, val_entry, halo)
        )
        copy_btn.grid(row=0, column=2, sticky="e")

    def _copy_mcp_value(self, row_key, text, btn, entry, halo):
        top = self.winfo_toplevel()
        top.clipboard_clear()
        top.clipboard_append(text)
        top.update()

        if row_key in self.copy_timers and self.copy_timers[row_key]:
            self.after_cancel(self.copy_timers[row_key])

        btn.configure(text="Copied", border_color=ACCENT_RED, text_color=ACCENT_RED)
        halo.configure(fg_color=BG_CARD)
        entry.configure(border_width=0)

        def reset():
            if btn.winfo_exists():
                btn.configure(text="Copy", border_color=BORDER_INPUT, text_color=TEXT_PRIMARY)
            if entry.winfo_exists():
                is_focused = (self.focus_get() == entry._entry)
                halo.configure(fg_color="#3B1516" if is_focused else BG_CARD)
                entry.configure(
                    border_width=1,
                    border_color=ACCENT_RED if is_focused else BORDER_INPUT,
                )
            self.copy_timers[row_key] = None

        self.copy_timers[row_key] = self.after(3000, reset)

    # ==========================================================================
    #  BOTTOM-LEFT TOAST NOTIFICATION
    # ==========================================================================
    def show_toast(self, message: str, accent=ACCENT_RED, duration_ms=3000):
        if self.toast_timer:
            self.after_cancel(self.toast_timer)
        if self.toast_frame and self.toast_frame.winfo_exists():
            self.toast_frame.destroy()

        self.toast_frame = ctk.CTkFrame(
            self,
            fg_color="#18181D",
            border_width=1,
            border_color=accent,
            corner_radius=12,
        )
        ctk.CTkLabel(self.toast_frame, text="●", text_color=accent, font=(FONT_FAMILY, 11)).pack(side="left", padx=(14, 6), pady=10)
        ctk.CTkLabel(self.toast_frame, text=message, text_color=TEXT_PRIMARY, font=(FONT_FAMILY, 12, "bold")).pack(side="left", padx=(0, 16), pady=10)

        def slide(rely_val):
            if not self.toast_frame or not self.toast_frame.winfo_exists():
                return
            self.toast_frame.place(relx=0.02, rely=rely_val, anchor="sw")
            self.toast_frame.lift()
            if rely_val > 0.96:
                self.after(14, lambda: slide(round(rely_val - 0.01, 3)))

        slide(1.02)

        def dismiss():
            if self.toast_frame and self.toast_frame.winfo_exists():
                self.toast_frame.destroy()
            self.toast_timer = None

        self.toast_timer = self.after(duration_ms, dismiss)


# ==============================================================================
#  STANDALONE TEST RUNNER (للتجربة لوحدك قبل الدمج مع Home)
# ==============================================================================
if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("GENO — Preferences & Settings")
    root.geometry("1180x760")
    root.minsize(960, 620)
    root.configure(fg_color=BG_MAIN)

    page = GenoSettingsPage(root)
    page.pack(fill="both", expand=True)
    root.mainloop()