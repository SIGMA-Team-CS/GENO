import json
import math
import os
import platform
import threading
import time
import tkinter as tk
from collections import deque
import customtkinter as ctk
from PIL import Image, ImageTk
from upgrade_page import UpgradePage
import numpy as np  # ضيف السطر ده مع الـ imports في أول الملف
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
    الطبقة المسؤولة عن ربط الواجهة بالداتابيز والسيستم والـ AI.
    أصحابك هيعدلوا الدوال دي فقط للربط الحقيقي (SQLite / Linux / VOSK / Ollama).
    حالياً بتحفظ وتقرأ من ملف JSON محلي عشان التغييرات تثبت لما تقفل البرنامج وتفتحه.
    """
    CONFIG_FILE = "geno_settings_state.json"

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
        # [DB TEAM HOOK]: Replace file read with SQLite query (e.g. user_preference.get_all())
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    default_state.update(saved)
            except Exception:
                pass
        return default_state

    def _persist(self):
        # [DB TEAM HOOK]: Replace with SQLite UPDATE / COMMIT
        try:
            with open(self.CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
        except Exception:
            pass

    def update_setting(self, key: str, value):
        self.state[key] = value
        self._persist()
        # [LINUX TEAM HOOK]: Handle autostart (.desktop in ~/.config/autostart/)
        if key == "launch_at_login":
            pass
        # [VOICE/AI TEAM HOOK]: Apply live volume/speed/wake_word to VOSK & TTS engine

    def save_api_key(self, provider: str, model_name: str, api_key: str):
        # [DB/SECURITY TEAM HOOK]: Prefer OS keyring or encrypted SQLite column
        if "provider_configs" not in self.state:
            self.state["provider_configs"] = {}
        self.state["selected_provider"] = provider
        self.state["provider_configs"][provider] = {
            "model_name": model_name,
            "api_key": api_key,
        }
        self._persist()

    def set_plan(self, plan_id: str):
        # [BILLING TEAM HOOK]: Verify payment token/webhook before setting "echo_plan"
        self.state["plan"] = plan_id
        self._persist()

    def start_local_model_install(self, on_progress, on_complete):
        """
        [AI/LINUX TEAM HOOK]: استبدل الـ loop ده بتحميل الموديلات الحقيقي
        (مثل ollama pull أو تحميل موديل VOSK/Whisper) وابعت النسبة لـ on_progress(pct).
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
#  HELPER: LOAD & CLEAN WHITE BACKGROUND FROM pic2a.jpeg
# ==============================================================================
def load_geno_logo(path="pic2a", size=(96, 96), master=None):
    """
    يحمل صورة اللوجو بدون تآكل للحرف الفضي:
    - لو الصورة PNG بخلفية شفافة، بيحملها مباشرة زي ما هي.
    - لو JPEG بخلفية بيضاء، بيفرّغ الخلفية على الدقة الأصلية مع حماية الحواف الفضية.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    stem = os.path.splitext(path)[0]
    # الأولوية للـ PNG الشفاف لو موجود
    candidates = [
        f"{stem}.png", f"{stem}.PNG",
        path,
        f"{stem}.jpeg", f"{stem}.jpg", f"{stem}.JPEG", f"{stem}.JPG",
    ]

    img_path = None
    for name in candidates:
        full = name if os.path.isabs(name) else os.path.join(base_dir, name)
        if os.path.exists(full):
            img_path = full
            break

    if not img_path:
        print(f"[GENO Logo Error] لم يتم العثور على الصورة pic2a في: {base_dir}")
        return None

    try:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = Image.open(img_path).convert("RGBA")
        arr = np.array(img, dtype=np.int16)

        # لو الصورة أصلاً مفرّغة (PNG شفاف) متعملش فيها أي تفريغ
        has_alpha = (arr[:, :, 3] < 250).any()
        if not has_alpha:
            h, w, _ = arr.shape
            # قياس لون الخلفية الحقيقي من الـ 4 أركان
            corners = np.array([arr[0, 0, :3], arr[0, w - 1, :3],
                                arr[h - 1, 0, :3], arr[h - 1, w - 1, :3]])
            bg = np.median(corners, axis=0)

            rgb = arr[:, :, :3]
            dist = np.max(np.abs(rgb - bg), axis=2)
            sat = np.max(rgb, axis=2) - np.min(rgb, axis=2)

            # شرط صارم عشان ميتعداش الحافة الرمادية بتاعة حرف الـ G
            bg_mask = ((dist <= 14) & (sat <= 14)).tolist()
            visited = [[False] * w for _ in range(h)]
            removed = [[False] * w for _ in range(h)]
            q = deque()

            # البداية من الأطراف الأربعة
            for x in range(w):
                q.append((x, 0))
                q.append((x, h - 1))
            for y in range(h):
                q.append((0, y))
                q.append((w - 1, y))

            # تفريغ الجيوب المغلقة جوه الحلقة وحرف الـ G (لو لونها مطابق للخلفية تماماً)
            inner_seeds = [
                (int(w * 0.22), int(h * 0.54)),  # الجيب الشمال جوه الحلقة
                (int(w * 0.74), int(h * 0.41)),  # الجيب اليمين جوه الحلقة
                (int(w * 0.50), int(h * 0.36)),  # جوه الحرف فوق الموجات
                (int(w * 0.48), int(h * 0.62)),  # جوه الحرف تحت الموجات
            ]
            for sx, sy in inner_seeds:
                if 0 <= sx < w and 0 <= sy < h and dist[sy, sx] <= 6 and sat[sy, sx] <= 6:
                    q.append((sx, sy))

            while q:
                x, y = q.popleft()
                if x < 0 or x >= w or y < 0 or y >= h or visited[y][x]:
                    continue
                visited[y][x] = True
                if bg_mask[y][x]:
                    removed[y][x] = True
                    q.append((x + 1, y))
                    q.append((x - 1, y))
                    q.append((x, y + 1))
                    q.append((x, y - 1))

            rem_np = np.array(removed, dtype=bool)
            out = arr.astype(np.uint8)
            out[rem_np, 3] = 0

            # تنعيم خفيف لحافة 1 بكسل بس عشان ميبقاش فيه أطراف بيضاء خشنة
            adj = np.zeros_like(rem_np)
            adj[1:, :]  |= rem_np[:-1, :]
            adj[:-1, :] |= rem_np[1:, :]
            adj[:, 1:]  |= rem_np[:, :-1]
            adj[:, :-1] |= rem_np[:, 1:]
            fringe = adj & (~rem_np) & (dist <= 42) & (sat <= 18)
            out[fringe, 3] = np.clip((dist[fringe] / 42.0) * 255, 0, 255).astype(np.uint8)

            img = Image.fromarray(out, "RGBA")

        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        img.thumbnail(size, resample)
        return ImageTk.PhotoImage(img, master=master)
    except Exception as e:
        print(f"[GENO Logo Error] فشل تحميل الصورة ({img_path}): {e}")
        return None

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
#  CUSTOM WIDGET: SLEEK DARK DROPDOWN MENU (Matches pic9a)
# ==============================================================================
class ModernDropdown(ctk.CTkFrame):
    def __init__(self, master, root_window, options, initial, on_change=None, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.root_window = root_window
        self.options = options
        self.selected = initial
        self.on_change = on_change
        self.popup = None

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
        self.arrow_lbl.bind("<Button-1>", lambda e: self.toggle_menu())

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
        # Open slightly upward like pic9a if space allows, else right below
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

        self.root_window.bind("<Button-1>", self._on_global_click, add="+")

    def _on_global_click(self, event):
        if not self.popup or not self.popup.winfo_exists():
            return
        widget = event.widget
        # Ignore clicks inside popup or trigger
        curr = widget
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


# ==============================================================================
#  ANIMATED CANVAS: GENO GLOWING ORB + ORBITING DOT + SIGNAL RAYS
# ==============================================================================
class GenoOrbCanvas(tk.Canvas):
    def __init__(self, master, plan_text="free_plan", on_click=None, logo_path="pic2a.jpeg"):
        super().__init__(
            master,
            width=265,
            height=300,
            bg=BG_MAIN,
            highlightthickness=0,
            bd=0,
        )
        self.paused = False
        self.logo_img = load_geno_logo(logo_path, size=(96, 96), master=self)
        self.plan_text = plan_text
        self.on_click = on_click
        self.expanded = False
        self.active_index = None  # 0, 1, 2 or None
        self.angle = 2.6          # Starting angle for orbiting red dot
        self.pulse_t = 0.0        # Pulse wave animation progress (0.0 -> 1.0)
        self.hovering = False

        self.cx, self.cy = 108, 150
        self.r_outer = 84
        self.r_inner = 74
        self.node_x = 248
        self.node_ys = [52, 150, 248]  # Aligned vertically with the 3 Hub cards

        self.logo_img = load_geno_logo(logo_path, size=(92, 92))
        self.bind("<Motion>", self._on_motion)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Leave>", self._on_leave)

        self._animate()
    def set_paused(self, paused: bool):
        self.paused = paused
    def set_plan_text(self, text: str):
        self.plan_text = text

    def set_state(self, expanded: bool, active_index=None):
        self.expanded = expanded
        self.active_index = active_index

    def _in_orb(self, x, y):
        return math.hypot(x - self.cx, y - self.cy) <= self.r_outer + 6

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

    def _draw_rounded_pill(self, x1, y1, x2, y2, r, fill, outline=""):
        pts = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
        self.create_polygon(pts, smooth=True, fill=fill, outline=outline)

    def _draw_fallback_logo(self):
        # Clean vector fallback in case pic2a.jpeg is missing
        cx, cy = self.cx, self.cy - 14
        self.create_arc(
            cx - 32, cy - 32, cx + 32, cy + 32,
            start=40, extent=290, style="arc", outline="#E0E0E5", width=11,
        )
        for dx, h in [(-14, 8), (-7, 16), (0, 24), (7, 16), (14, 8)]:
            self.create_line(cx + dx, cy - h // 2, cx + dx, cy + h // 2,
                             fill=ACCENT_RED, width=3, capstyle=tk.ROUND)

    def _animate(self):
        if not self.winfo_exists():
            return
        if self.paused:
            self.after(100, self._animate)
            return

        self.delete("all")
        cx, cy = self.cx, self.cy

        # 1) Soft Radial Glow Aura behind the orb
        glow_layers = [
            (self.r_outer + 18, "#140809"),
            (self.r_outer + 10, "#1A0A0B"),
            (self.r_outer + 2,  "#220C0D"),
            (self.r_inner,      "#17090A"),
        ]
        for rad, col in glow_layers:
            self.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=col, outline="")

        # Inner dark ring border
        ring_col = "#6E2A2B" if self.hovering else "#421B1C"
        self.create_oval(
            cx - self.r_inner, cy - self.r_inner,
            cx + self.r_inner, cy + self.r_inner,
            fill="#150809", outline=ring_col, width=1.4,
        )

        # 2) Outer Dashed Ring
        self.create_oval(
            cx - self.r_outer, cy - self.r_outer,
            cx + self.r_outer, cy + self.r_outer,
            outline="#6B2828", width=1.2, dash=(3, 4),
        )

        # 3) Animated Rays & 3 Target Node Circles
        ray_angles = [-0.52, 0.0, 0.52]  # Top, Mid, Bottom exit angles from orb
        for i, ny in enumerate(self.node_ys):
            ang = ray_angles[i]
            sx = cx + (self.r_outer + 3) * math.cos(ang)
            sy = cy + (self.r_outer + 3) * math.sin(ang)
            ex, ey = self.node_x - 8, ny

            is_active = self.expanded and (self.active_index == i)

            # Subtle animated energy dashes travelling from orb to node
            seg_len = 0.24 if self.expanded else 0.14
            t0 = (self.pulse_t + i * 0.22) % 1.0
            t1 = min(1.0, t0 + seg_len)

            px0 = sx + (ex - sx) * t0
            py0 = sy + (ey - sy) * t0
            px1 = sx + (ex - sx) * t1
            py1 = sy + (ey - sy) * t1

            ray_col = ACCENT_RED if is_active else ("#B84444" if self.expanded else "#6B2929")
            self.create_line(px0, py0, px1, py1, fill=ray_col, width=1.6 if is_active else 1.2, capstyle=tk.ROUND)

            # When expanded, add crisp anchor ticks near orb & near node (like pic3/pic6)
            if self.expanded:
                ax = sx + (ex - sx) * 0.16
                ay = sy + (ey - sy) * 0.16
                self.create_line(sx, sy, ax, ay, fill="#D94B4B", width=1.4, capstyle=tk.ROUND)

                bx = ex - 12
                self.create_line(bx, ey, ex, ey, fill=ACCENT_RED if is_active else "#8C3333", width=1.4)

            # Hollow target node circle
            nr = 6
            if is_active:
                self.create_oval(
                    self.node_x - nr - 4, ny - nr - 4,
                    self.node_x + nr + 4, ny + nr + 4,
                    fill="#2D1212", outline="",
                )
            self.create_oval(
                self.node_x - nr, ny - nr,
                self.node_x + nr, ny + nr,
                fill=BG_MAIN,
                outline=ACCENT_RED if is_active else "#6E2A2A",
                width=1.6,
            )

        # 4) Center GENO Logo
        if self.logo_img:
            self.create_image(cx, cy - 12, image=self.logo_img)
        else:
            self._draw_fallback_logo()

        # 5) Plan Pill Badge inside Orb ("free_plan" / "echo_plan")
        self._draw_rounded_pill(cx - 44, cy + 36, cx + 44, cy + 58, 9, fill="#2A1213")
        self.create_text(
            cx, cy + 47,
            text=self.plan_text,
            fill="#FF5E5E",
            font=(FONT_MONO, 9, "bold"),
        )

        # 6) Glowing Orbiting Red Sphere on Outer Dashed Ring
        ox = cx + self.r_outer * math.cos(self.angle)
        oy = cy + self.r_outer * math.sin(self.angle)
        self.create_oval(ox - 10, oy - 10, ox + 10, oy + 10, fill="#3D1415", outline="")
        self.create_oval(ox - 6,  oy - 6,  ox + 6,  oy + 6,  fill="#A83232", outline="")
        self.create_oval(ox - 3.5, oy - 3.5, ox + 3.5, oy + 3.5, fill="#FF6666", outline="")

        # Advance animation counters
        self.angle = (self.angle + 0.038) % (2 * math.pi)
        self.pulse_t = (self.pulse_t + 0.018) % 1.0

        self.after(25, self._animate)


# ==============================================================================
#  ANIMATED CANVAS: GLOWING BEZIER CONNECTOR (CARD -> DETAIL PANEL)
# ==============================================================================
class BezierConnectorCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(
            master,
            width=66,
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
            self.after_cancel(self._job)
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
        p1 = (32, y0)
        p2 = (34, y1)
        p3 = (66, y1)

        steps = max(2, int(28 * self.progress))
        coords = []
        for s in range(steps + 1):
            t = (s / 28.0)
            x, y = self._cubic_bezier(p0, p1, p2, p3, t)
            coords.extend([x, y])

        if len(coords) >= 4:
            # Outer soft glow stroke
            self.create_line(*coords, fill="#4D191A", width=5, smooth=True, capstyle=tk.ROUND)
            # Crisp glowing coral stroke
            self.create_line(*coords, fill=ACCENT_RED, width=1.8, smooth=True, capstyle=tk.ROUND)

        if self.progress < 1.0:
            self._job = self.after(18, self._step_draw)





# ==============================================================================
#  MAIN SETTINGS APPLICATION
# ==============================================================================
class GenoSettingsApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")

        self.backend = GenoBackend()
        self.title("GENO — Preferences & Settings")
        self.geometry("1180x760")
        self.minsize(960, 620)
        self.configure(fg_color=BG_MAIN)

        self.hub_expanded = False
        self.active_hub_idx = None
        self.hub_cards = []
        self.copy_timers = {}
        self.toast_frame = None
        self.toast_timer = None
        self.installing_now = False
        self.toggle_vars = {}
        self.upgrade_overlay = None
        # Responsive Scrollable Root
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
        self.content.pack(fill="both", expand=True, padx=32, pady=24)

        self._build_header()
        self._build_top_cards()
        self._build_interactive_hub()
        self._build_mcp_section()

    # --- Smooth cross-platform scrolling (Windows & Linux) ---
    def _bind_linux_scroll(self):
        if platform.system() == "Linux":
            self.bind_all("<Button-4>", lambda _e: self.scroll._parent_canvas.yview_scroll(-3, "units"))
            self.bind_all("<Button-5>", lambda _e: self.scroll._parent_canvas.yview_scroll(3, "units"))

    # ==========================================================================
    #  SECTION 1: HEADER & TOP 3 CARDS (pic1)
    # ==========================================================================
    def _build_header(self):
        hdr = ctk.CTkFrame(self.content, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 22))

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
        row.pack(fill="x", pady=(0, 34))
        for col in range(3):
            row.grid_columnconfigure(col, weight=1, uniform="top_cards")

        # --- CARD 1: VOICE ---
        voice_card = self._make_card(row)
        voice_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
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
        sys_card.grid(row=0, column=2, sticky="nsew", padx=(12, 0))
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
    #  SECTION 2: INTERACTIVE ORB + 3 HUB CARDS + DETAIL PANEL (pic2..pic11b)
    # ==========================================================================
    def _build_interactive_hub(self):
        self.hub_wrap = ctk.CTkFrame(self.content, fg_color="transparent")
        self.hub_wrap.pack(fill="x", pady=(6, 36))
        self.hub_wrap.grid_columnconfigure(3, weight=1)

        # Col 0: Glowing Orb Canvas
        self.orb_canvas = GenoOrbCanvas(
            self.hub_wrap,
            plan_text=self.backend.state["plan"],
            on_click=self._toggle_hub_cards,
            logo_path="pic2a.jpeg",
        )
        self.orb_canvas.grid(row=0, column=0, sticky="nw")

        # Col 1: Container for the 3 Staggered Hub Cards
        self.cards_col = ctk.CTkFrame(self.hub_wrap, fg_color="transparent", width=290, height=300)
        self.cards_col.grid(row=0, column=1, sticky="nw", padx=(4, 0))
        self.cards_col.grid_propagate(False)

        hub_specs = [
            ("👑", "Membership", "Upgrade your plan, manage billing\nand unlock features."),
            ("☍", "AI Providers", "Connect external AI services\nusing your own API keys."),
            ("▦", "Local Models", "Download, manage and run AI\nmodels directly on your device."),
        ]

        for idx, (icon, title, desc) in enumerate(hub_specs):
            card = self._create_hub_card(self.cards_col, idx, icon, title, desc)
            self.hub_cards.append(card)
            # Starts hidden until the user clicks the GENO orb (matches pic2 -> pic3)

        # Col 2: Animated Bezier Connector Canvas
        self.bezier_canvas = BezierConnectorCanvas(self.hub_wrap)
        self.bezier_canvas.grid(row=0, column=2, sticky="nw")

        # Col 3: Right Detail Panel Container
        self.detail_container = ctk.CTkFrame(self.hub_wrap, fg_color="transparent")
        self.detail_container.grid(row=0, column=3, sticky="nsew", padx=(0, 8))

    def _create_hub_card(self, parent, idx, icon_char, title, desc):
        card = ctk.CTkFrame(
            parent,
            width=282,
            height=90,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
            cursor="hand2",
        )
        card.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=14, pady=12)

        icon_box = ctk.CTkFrame(inner, width=44, height=44, fg_color=ACCENT_RED_BG, corner_radius=11)
        icon_box.pack(side="left", padx=(0, 12))
        icon_box.pack_propagate(False)
        icon_lbl = ctk.CTkLabel(icon_box, text=icon_char, font=(FONT_FAMILY, 19), text_color=ACCENT_RED)
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        txt = ctk.CTkFrame(inner, fg_color="transparent")
        txt.pack(side="left", fill="both", expand=True)
        t_lbl = ctk.CTkLabel(txt, text=title, font=(FONT_FAMILY, 13, "bold"), text_color=TEXT_PRIMARY, anchor="w")
        t_lbl.pack(anchor="w")
        d_lbl = ctk.CTkLabel(txt, text=desc, font=(FONT_FAMILY, 11), text_color=TEXT_SECONDARY, justify="left", anchor="w")
        d_lbl.pack(anchor="w", pady=(2, 0))

        # Bind click to card and all children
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
            # Staggered reveal animation (one card after another)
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
        if not self.hub_expanded:
            return
        # Quick horizontal slide-in from x=-14 to x=0
        def step(x):
            if not self.hub_expanded:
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

    # --- DETAIL PANEL 0: MEMBERSHIP (pic6, pic8) ---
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
     if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
        return
     # إيقاف مؤقت لأنيميشن الكورة في الخلفية لأعلى أداء في صفحة الـ Upgrade
     self.orb_canvas.set_paused(True)
     self.upgrade_overlay = UpgradePage(
         self,
         on_close=self._close_upgrade_overlay,
         on_select=self._on_upgrade_selected,
    )
     self.upgrade_overlay.place(x=0, y=0, relwidth=1, relheight=1)
     self.upgrade_overlay.lift()
     self.bind("<Escape>", lambda _e: self._close_upgrade_overlay())

    def _close_upgrade_overlay(self):
     self.unbind("<Escape>")
     if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
         self.upgrade_overlay.destroy()
     self.upgrade_overlay = None
     self.orb_canvas.set_paused(False)

    def _on_upgrade_selected(self, plan_key: str):
    # تحويل مفاتيح UpgradePage ("free" / "echo") لمفاتيح مشروع GENO
     plan_map = {"free": "free_plan", "echo": "echo_plan"}
     new_plan_id = plan_map.get(plan_key, "free_plan")
     self._close_upgrade_overlay()
     self._handle_plan_change(new_plan_id)

    def _handle_plan_change(self, new_plan_id: str):
        self.backend.set_plan(new_plan_id)
        self.orb_canvas.set_plan_text(new_plan_id)
        if hasattr(self, "plan_name_lbl") and self.plan_name_lbl.winfo_exists():
            self.plan_name_lbl.configure(text="GENO Echo" if new_plan_id == "echo_plan" else "GENO Free")
        plan_title = "GENO Echo" if new_plan_id == "echo_plan" else "GENO Free"
        self.show_toast(f"Active plan updated to {plan_title}", accent=TEXT_GREEN)

    # --- DETAIL PANEL 1: AI PROVIDERS (pic9, pic10, pic9a, pic9b, pic9c) ---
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
        inner.pack(fill="both", expand=True, padx=22, pady=18)

        cur_prov = self.backend.state["selected_provider"]
        prov_cfg = self.backend.state["provider_configs"].get(
            cur_prov, {"model_name": AI_PROVIDER_DEFAULTS[cur_prov], "api_key": ""}
        )

        # SELECT MODEL
        ctk.CTkLabel(inner, text="SELECT MODEL", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 6))
        self.provider_dd = ModernDropdown(
            inner,
            root_window=self,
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

        # Highlight API Key border in red on focus (matches pic10)
        self.api_key_entry.bind("<FocusIn>", lambda _e: self.api_key_entry.configure(border_color=ACCENT_RED))
        self.api_key_entry.bind("<FocusOut>", lambda _e: self.api_key_entry.configure(border_color=BORDER_INPUT))
        self.api_key_entry.bind("<KeyRelease>", lambda _e: self._sync_save_key_button())

        # Save key button (Right aligned)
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
        # Bottom-left toast notification
        self.show_toast(f"API key saved for {provider} ({model_name})", accent=TEXT_GREEN)

    # --- DETAIL PANEL 2: LOCAL MODELS (pic11, pic11a, pic11b) ---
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

        installed = self.backend.state["local_models_installed"]
        if installed:
            # pic11b: Installed and ready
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

        # pic11 / pic11a: Not installed or currently installing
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

        # Show progress bar above button (matches pic11a)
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
            self.after(0, lambda p=pct: self._update_install_ui(p))

        def on_done():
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
    #  SECTION 3: CONNECT AS MCP (pic4)
    # ==========================================================================
    def _build_mcp_section(self):
        card = self._make_card(self.content)
        card.pack(fill="x", pady=(0, 24))

        self._card_section_label(card, "C O N N E C T   A S   M C P")

        self._make_mcp_row(card, "BASE URL", self.backend.state["mcp_base_url"], row_key="url")
        self._make_mcp_row(card, "API KEY", self.backend.state["mcp_api_key"], row_key="key", bottom_pad=18)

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

        val_box = ctk.CTkFrame(
            row,
            height=42,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            corner_radius=10,
        )
        val_box.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        val_box.pack_propagate(False)

        val_lbl = ctk.CTkLabel(
            val_box,
            text=value_text,
            anchor="w",
            font=(FONT_MONO, 12),
            text_color=TEXT_PRIMARY,
        )
        val_lbl.pack(fill="both", expand=True, padx=14)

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
        copy_btn.configure(command=lambda: self._copy_mcp_value(row_key, value_text, copy_btn, val_box))
        copy_btn.grid(row=0, column=2, sticky="e")

    def _copy_mcp_value(self, row_key, text, btn, box):
        # Copy to OS clipboard
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update()

        # Cancel existing reset timer if clicked again quickly
        if row_key in self.copy_timers and self.copy_timers[row_key]:
            self.after_cancel(self.copy_timers[row_key])

        # Switch button to "Copied" and hide/fade the box border cleanly for 3s
        btn.configure(text="Copied", border_color=ACCENT_RED, text_color=ACCENT_RED)
        box.configure(border_width=0)

        def reset():
            if btn.winfo_exists():
                btn.configure(text="Copy", border_color=BORDER_INPUT, text_color=TEXT_PRIMARY)
            if box.winfo_exists():
                box.configure(border_width=1, border_color=BORDER_INPUT)
            self.copy_timers[row_key] = None

        self.copy_timers[row_key] = self.after(3000, reset)

    # ==========================================================================
    #  BOTTOM-LEFT TOAST NOTIFICATION (When saving API Key / Plan / Models)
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
        dot = ctk.CTkLabel(self.toast_frame, text="●", text_color=accent, font=(FONT_FAMILY, 11))
        dot.pack(side="left", padx=(14, 6), pady=10)
        msg = ctk.CTkLabel(self.toast_frame, text=message, text_color=TEXT_PRIMARY, font=(FONT_FAMILY, 12, "bold"))
        msg.pack(side="left", padx=(0, 16), pady=10)

        # Slide-up entry animation at bottom-left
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


if __name__ == "__main__":
    app = GenoSettingsApp()
    app.mainloop()