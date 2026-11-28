"""
GENO - Upgrade / "Choose your plan" page
=========================================
customtkinter + Pillow + numpy

الصفحة كلها بتترسم في Canvas واحد (frame-by-frame بـ PIL) عشان نحقق:
  * glow أحمر بيتبع الماوس
  * هالة + حلقات (ripples) ورا المخ
  * مخ من particles بيتجمع ويتنفس
  * كروت زجاجية بتتحول من غامق -> أزرق فاتح مع الإضاءة
  * hover / click على الأزرار والكروت

التثبيت:
    pip install customtkinter pillow numpy

الاستخدام (اربطها بزرار Upgrade بتاعك):

    from upgrade_page import UpgradePage

    def open_plans(self):
        self.plans = UpgradePage(
            self,
            on_close=self.close_plans,
            on_select=lambda plan: print("selected:", plan),   # "free" | "echo"
        )
        self.plans.place(x=0, y=0, relwidth=1, relheight=1)    # فوق كل حاجة

    def close_plans(self):
        self.plans.destroy()

    ...  CTkButton(text="Upgrade", command=self.open_plans)

فونت اختياري: حط ملفات .ttf (مثلاً Syne-ExtraBold.ttf و DMSans-Regular.ttf / DMSans-Bold.ttf)
في فولدر اسمه fonts/ جنب الملف ده. لو مش موجودة بيستخدم Segoe UI / Arial.
"""

import math
import os
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

# ───────────────────────────── Palette (من الفيديو) ─────────────────────────────
BG_TOP = (7, 9, 21)
BG_MID = (13, 15, 34)
BG_BOT = (36, 22, 58)
CORAL = (255, 90, 78)
CORAL_SOFT = (255, 128, 112)
HOT_RED = (255, 52, 56)
MAGENTA = (150, 40, 110)
WHITE = (244, 247, 255)
DARK_TEXT = (28, 31, 52)

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_TITLE_FONTS = [
    "Syne-ExtraBold.ttf",
    "Syne-Bold.ttf",
    "DMSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "segoeuib.ttf",
    "arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]
_BOLD_FONTS = [
    "DMSans-Bold.ttf",
    "DMSans-SemiBold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "segoeuib.ttf",
    "arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]
_BODY_FONTS = [
    "DMSans-Regular.ttf",
    "DMSans-Medium.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "segoeui.ttf",
    "arial.ttf",
    "DejaVuSans.ttf",
]
_font_cache = {}


def _font(kind, size):
    size = max(6, int(round(size)))
    key = (kind, size)
    if key in _font_cache:
        return _font_cache[key]
    names = {"title": _TITLE_FONTS, "bold": _BOLD_FONTS, "body": _BODY_FONTS}[kind]
    font = None
    for n in names:
        for p in (os.path.join(FONT_DIR, n), n):
            try:
                font = ImageFont.truetype(p, size)
                break
            except OSError:
                continue
        if font:
            break
    font = font or ImageFont.load_default()
    _font_cache[key] = font
    return font


# ───────────────────────────── helpers ─────────────────────────────
def clamp01(x):
    return 0.0 if x < 0 else 1.0 if x > 1 else x


def ease_out_cubic(x):
    x = clamp01(x)
    return 1 - (1 - x) ** 3


def ease_in_out(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    """progress 0..1 of t inside [a, b]"""
    return clamp01((t - a) / (b - a))


def scale_alpha(img, k):
    """ضرب قناة الـ alpha في k (0..1)"""
    if k >= 0.999:
        return img
    a = img.getchannel("A").point([int(i * k) for i in range(256)])
    out = img.copy()
    out.putalpha(a)
    return out


# ───────────────────────────── Brain particles ─────────────────────────────
def _brain_mask(W=400, H=340):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.ellipse((28, 14, 372, 236), fill=255)           # cerebrum
    d.ellipse((90, 150, 310, 262), fill=255)          # temporal lobe
    d.ellipse((238, 196, 366, 286), fill=255)         # cerebellum
    d.polygon([(196, 220), (250, 220), (244, 330), (214, 330)], fill=255)  # stem
    return m


def build_brain_points(n_inside=430, n_edge=170, seed=7):
    """نقاط في إحداثيات 0..1 (x) و 0..1 (y) جوه شكل مخ."""
    rng = np.random.default_rng(seed)
    W, H = 400, 340
    mask = _brain_mask(W, H)
    inner = mask.filter(ImageFilter.MinFilter(21))
    M = np.array(mask) > 128
    I = np.array(inner) > 128
    edge = M & ~I
    pts = []

    ys, xs = np.nonzero(M)
    idx = rng.choice(len(xs), n_inside)
    pts += list(zip(xs[idx], ys[idx]))
    ys, xs = np.nonzero(edge)
    idx = rng.choice(len(xs), n_edge)
    pts += list(zip(xs[idx], ys[idx]))

    # تلافيف (sulci) كنقاط على منحنيات
    for k in range(7):
        cx = 70 + k * 44 + rng.uniform(-8, 8)
        amp = rng.uniform(12, 26)
        ph = rng.uniform(0, 6.28)
        for j in range(26):
            u = j / 25
            y = 40 + u * 170
            x = cx + math.sin(u * 7 + ph) * amp
            if 0 <= int(x) < W and 0 <= int(y) < H and M[int(y), int(x)]:
                pts.append((x, y))
    for u in np.linspace(0, 1, 30):  # الشق الطولي
        x = 215 + math.sin(u * 5) * 6
        y = 30 + u * 190
        pts.append((x, y))

    p = np.array(pts, dtype=np.float32)
    p[:, 0] /= W
    p[:, 1] /= H
    return p


# ───────────────────────────── Renderer (pure PIL/numpy) ─────────────────────────────
PLANS = [
    dict(key="free", name="GENO Free", price="$0", unit="forever",
         desc=["Everything you need to start controlling your", "computer by voice."],
         bullets=["Basic Actions", "Free AI tokens", "Start before sign in",
                  "Control Using AT-SPI2 and Playwright"],
         button="Choose Free", popular=False),
    dict(key="echo", name="GENO Echo", price="$15", unit="per month",
         desc=["Deeper control across all your devices."],
         bullets=["Everything in Free", "Sync across devices", "Connect MCP",
                  "Control Using images and pointer", "Higher AI tokens"],
         button="Choose Echo", popular=True),
]


class PlansRenderer:
    REF_W, REF_H = 1000, 760

    def __init__(self, w, h):
        self.w, self.h = int(w), int(h)
        self.s = max(0.55, min(1.7, min(self.w / self.REF_W, self.h / self.REF_H)))
        s = self.s
        self.cx = self.w / 2
        content_h = 700 * s
        self.y0 = max(14 * s, (self.h - content_h) / 2)

        # layout
        self.brain_w = 104 * s
        self.brain_h = self.brain_w * 340 / 400
        self.brain_top = self.y0 + 6 * s
        self.brain_cy = self.brain_top + self.brain_h / 2
        self.label_y = self.brain_top + self.brain_h + 12 * s
        self.title_y = self.label_y + 50 * s
        self.sub_y = self.title_y + 36 * s
        self.card_w = int(338 * s)
        self.card_h = int(420 * s)
        self.gap = 30 * s
        self.card_top = self.sub_y + 40 * s
        self.pad = int(34 * s)  # مساحة للـ glow والـ badge حوالين الكارت
        total = self.card_w * 2 + self.gap
        self.card_x = [self.cx - total / 2, self.cx - total / 2 + self.card_w + self.gap]
        self.card_dy = [0, -4 * s]  # Echo أعلى شوية زي الفيديو

        # buttons rect (local to card, without pad)
        self.btn_h = 46 * s
        self.btn_rect = (26 * s, self.card_h - 26 * s - self.btn_h,
                         self.card_w - 26 * s, self.card_h - 26 * s)
        self.close_rect = (self.w - 96 * s, 14 * s, self.w - 14 * s, 50 * s)

        # state
        self.card_hover = [0.0, 0.0]
        self.btn_hover = [False, False]
        self.close_hover = False
        self.mouse = None
        self.mouse_amp = 0.0
        self.blob = [self.cx, self.h * 0.6]
        self.press = None
        self._last_t = 0.0

        self._build_static()

    # ---- static layers ----
    def _build_static(self):
        w, h, s = self.w, self.h, self.s
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        top = np.array(BG_TOP, np.float32)
        mid = np.array(BG_MID, np.float32)
        bot = np.array(BG_BOT, np.float32)
        k1 = np.clip(yy / 0.55, 0, 1)[..., None]
        k2 = np.clip((yy - 0.55) / 0.45, 0, 1)[..., None]
        col = top + (mid - top) * k1
        col = col + (bot - mid) * k2
        arr = np.broadcast_to(col, (h, w, 3)).copy()
        # لمسة لافندر خفيفة تحت (زي الفيديو)
        gx = np.linspace(0, w, w, dtype=np.float32)[None, :]
        gy = np.linspace(0, h, h, dtype=np.float32)[:, None]
        g = np.exp(-(((gx - w / 2) / (w * 0.55)) ** 2 + ((gy - h * 1.02) / (h * 0.32)) ** 2))
        arr += g[..., None] * np.array([85, 55, 120], np.float32) * 0.55
        # vignette
        v = 1 - 0.35 * (((gx - w / 2) / (w / 2)) ** 2 * 0.6 + ((gy - h / 2) / (h / 2)) ** 2 * 0.4)
        arr *= v[..., None]
        self.bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

        # low-res grid للـ glow
        self.q = 6
        self.gw, self.gh = max(8, w // self.q), max(8, h // self.q)
        self.gX = (np.arange(self.gw, dtype=np.float32) * self.q)[None, :]
        self.gY = (np.arange(self.gh, dtype=np.float32) * self.q)[:, None]

        self._build_header()
        self._build_brain()
        self._build_close()
        self._card_cache = {}
        self._echo_glow = self._make_echo_glow()
        # قناع تلاشي للحلقات (بتختفي تحت العنوان)
        ring_h = int(self.title_y - self.brain_top + 60 * s)
        grad = np.clip(1 - (np.arange(ring_h, dtype=np.float32) / ring_h) ** 1.6, 0, 1)
        self._ring_fade = Image.fromarray((np.repeat(grad[:, None], int(w), 1) * 255).astype(np.uint8), "L")
        self._ring_h = ring_h

    def _text_centered(self, d, xy, text, font, fill, spacing=0):
        if spacing:
            tw = sum(d.textlength(c, font=font) for c in text) + spacing * (len(text) - 1)
            x = xy[0] - tw / 2
            for c in text:
                d.text((x, xy[1]), c, font=font, fill=fill, anchor="ls")
                x += d.textlength(c, font=font) + spacing
        else:
            d.text(xy, text, font=font, fill=fill, anchor="ms")

    def _build_header(self):
        w, s = self.w, self.s
        top = int(self.brain_top + self.brain_h)
        H = int(self.sub_y + 24 * s - top)
        layer = Image.new("RGBA", (w, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        ly = self.label_y - top
        d.line((self.cx - 24 * s, ly - 8 * s, self.cx + 24 * s, ly - 8 * s), fill=(235, 238, 255, 170), width=max(1, int(s)))
        self._text_centered(d, (self.cx, ly + 6 * s), "UPGRADE", _font("bold", 10.5 * s), (235, 238, 255, 230), spacing=2.2 * s)
        ty = self.title_y - top
        # ظل ناعم
        sh = Image.new("RGBA", (w, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        self._text_centered(sd, (self.cx, ty), "Choose your plan", _font("title", 38 * s), (255, 90, 78, 150))
        sh = sh.filter(ImageFilter.GaussianBlur(10 * s))
        layer = Image.alpha_composite(sh, layer)
        d = ImageDraw.Draw(layer)
        self._text_centered(d, (self.cx, ty), "Choose your plan", _font("title", 38 * s), WHITE)
        self._text_centered(d, (self.cx, self.sub_y - top), "Start free. Upgrade whenever you are ready.",
                            _font("body", 15 * s), (232, 236, 250, 235))
        self.header = layer
        self.header_top = top

    def _build_close(self):
        s = self.s
        self.close_imgs = []
        for hov in (False, True):
            r = self.close_rect
            W, H = int(r[2] - r[0]), int(r[3] - r[1])
            im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            if hov:
                d.rounded_rectangle((0, 0, W - 1, H - 1), radius=H // 2, fill=(255, 255, 255, 30))
            d.text((W / 2, H / 2), "Close", font=_font("body", 14 * s), fill=(255, 255, 255, 255 if hov else 205), anchor="mm")
            self.close_imgs.append(im)

    def _build_brain(self):
        s = self.s
        self.pts = build_brain_points()
        n = len(self.pts)
        rng = np.random.default_rng(3)
        self.p_delay = rng.uniform(0, 1.0, n).astype(np.float32)
        self.p_phase = rng.uniform(0, 6.28, n).astype(np.float32)
        self.p_freq = rng.uniform(1.2, 3.2, n).astype(np.float32)
        self.p_size = rng.uniform(0.8, 1.7, n).astype(np.float32)
        ang = rng.uniform(0, 6.28, n)
        dist = rng.uniform(40, 170, n) * s
        self.p_off = np.stack([np.cos(ang) * dist, np.sin(ang) * dist * 0.8 + 40 * s], 1).astype(np.float32)
        self.bm = int(26 * s)  # margin حوالين المخ
        self.bl_w = int(self.brain_w) + 2 * self.bm
        self.bl_h = int(self.brain_h) + 2 * self.bm

    def _make_echo_glow(self):
        cw, ch, p, s = self.card_w, self.card_h, self.pad, self.s
        im = Image.new("RGBA", (cw + 2 * p, ch + 2 * p), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((p, p, p + cw, p + ch), radius=int(22 * s), outline=CORAL + (255,), width=max(3, int(7 * s)))
        im = im.filter(ImageFilter.GaussianBlur(11 * s))
        return im

    # ---- card building ----
    def _make_card(self, idx, lit, btn_hover):
        key = (idx, lit, btn_hover)
        if key in self._card_cache:
            return self._card_cache[key]
        plan = PLANS[idx]
        s, cw, ch, p = self.s, self.card_w, self.card_h, self.pad
        SS = 2
        R = int(22 * s)
        W, H = cw + 2 * p, ch + 2 * p
        # glass fill
        if lit:
          ct, cb, a_t, a_b = np.array((76, 100, 146)), np.array((42, 58, 96)), 0.84, 0.88
        else:
            ct, cb, a_t, a_b = np.array((34, 42, 72)), np.array((18, 22, 42)), 0.66, 0.74
        yy = np.linspace(0, 1, ch * SS, dtype=np.float32)[:, None, None]
        col = ct + (cb - ct) * yy
        col = np.broadcast_to(col, (ch * SS, cw * SS, 3))
        alpha = (a_t + (a_b - a_t) * np.linspace(0, 1, ch * SS, dtype=np.float32))[:, None]
        alpha = np.broadcast_to(alpha, (ch * SS, cw * SS))
        fill = np.dstack([col, alpha * 255]).astype(np.uint8)
        fill_im = Image.fromarray(fill, "RGBA")
        mask = Image.new("L", (cw * SS, ch * SS), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, cw * SS - 1, ch * SS - 1), radius=R * SS, fill=255)
        glass = Image.new("RGBA", (cw * SS, ch * SS), (0, 0, 0, 0))
        glass.paste(fill_im, (0, 0), mask)
        gd = ImageDraw.Draw(glass)
        if plan["popular"]:
            gd.rounded_rectangle((0, 0, cw * SS - 1, ch * SS - 1), radius=R * SS, outline=CORAL + (255,), width=int(2.4 * SS))
        else:
            gd.rounded_rectangle((0, 0, cw * SS - 1, ch * SS - 1), radius=R * SS, outline=(255, 255, 255, 70 if not lit else 90), width=SS)
        glass = glass.resize((cw, ch), Image.LANCZOS)

        d = ImageDraw.Draw(glass)
        x0 = 26 * s
        d.text((x0, 46 * s), plan["name"], font=_font("title", 20 * s), fill=WHITE, anchor="ls")
        py = 98 * s
        d.text((x0, py), plan["price"], font=_font("title", 34 * s), fill=WHITE, anchor="ls")
        pw = d.textlength(plan["price"], font=_font("title", 34 * s))
        d.text((x0 + pw + 8 * s, py - 2 * s), plan["unit"], font=_font("body", 13 * s), fill=(225, 231, 248, 225), anchor="ls")
        dy = 134 * s
        for i, line in enumerate(plan["desc"]):
            d.text((x0, dy + i * 19 * s), line, font=_font("body", 13 * s), fill=(232, 237, 250, 235), anchor="ls")
        by = 192 * s
        for i, b in enumerate(plan["bullets"]):
            y = by + i * 28 * s
            r = 2.6 * s
            d.ellipse((x0 + 1 * s - r, y - 5 * s - r, x0 + 1 * s + r, y - 5 * s + r), fill=CORAL_SOFT + (255,))
            d.text((x0 + 18 * s, y), b, font=_font("bold", 13 * s), fill=WHITE, anchor="ls")
        # button
        bx0, by0, bx1, by1 = self.btn_rect
        bw, bh = int(bx1 - bx0), int(by1 - by0)
        bs = Image.new("RGBA", (bw * SS, bh * SS), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bs)
        if plan["popular"]:
            bd.rounded_rectangle((0, 0, bw * SS - 1, bh * SS - 1), radius=bh * SS // 2,
                                 fill=(255, 236, 232, 255) if btn_hover else (252, 252, 255, 255))
            tcol = (230, 60, 52) if btn_hover else DARK_TEXT
        else:
            bd.rounded_rectangle((0, 0, bw * SS - 1, bh * SS - 1), radius=bh * SS // 2,
                                 fill=(255, 255, 255, 46 if btn_hover else 0),
                                 outline=(238, 244, 255, 255), width=int(2 * SS))
            tcol = WHITE
        bs = bs.resize((bw, bh), Image.LANCZOS)
        glass.alpha_composite(bs, (int(bx0), int(by0)))
        d = ImageDraw.Draw(glass)
        d.text((bx0 + bw / 2, by0 + bh / 2 + 1), plan["button"], font=_font("bold", 15 * s), fill=tcol, anchor="mm")

        full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        full.alpha_composite(glass, (p, p))
        if plan["popular"]:  # badge
            f = _font("bold", 11 * s)
            tw = d.textlength("Most popular", font=f)
            bwid, bhei = int(tw + 26 * s), int(24 * s)
            bd = Image.new("RGBA", (bwid * SS, bhei * SS), (0, 0, 0, 0))
            ImageDraw.Draw(bd).rounded_rectangle((0, 0, bwid * SS - 1, bhei * SS - 1), radius=bhei * SS // 2, fill=(255, 205, 196, 255))
            bd = bd.resize((bwid, bhei), Image.LANCZOS)
            bx, byy = p + cw - bwid - 16 * s, p - bhei / 2 - 1 * s
            full.alpha_composite(bd, (int(bx), int(byy)))
            ImageDraw.Draw(full).text((bx + bwid / 2, byy + bhei / 2), "Most popular", font=f, fill=(226, 58, 48), anchor="mm")
        self._card_cache[key] = full
        return full

    # ---- interaction ----
    def hit(self, x, y):
        r = self.close_rect
        if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
            return ("close", None)
        for i in range(2):
            cx0 = self.card_x[i]
            cy0 = self.card_top + self.card_dy[i] - self.card_hover[i] * 6 * self.s
            if cx0 <= x <= cx0 + self.card_w and cy0 <= y <= cy0 + self.card_h:
                bx0, by0, bx1, by1 = self.btn_rect
                if bx0 <= x - cx0 <= bx1 and by0 <= y - cy0 <= by1:
                    return ("button", i)
                return ("card", i)
        return (None, None)

    # ---- main render ----
    def render(self, t, mouse=None, press=False):
        w, h, s = self.w, self.h, self.s
        dt = max(0.0, min(0.1, t - self._last_t))
        self._last_t = t

        # mouse blob smoothing
        if mouse is not None:
            self.mouse = mouse
            self.mouse_amp += (1 - self.mouse_amp) * min(1, dt * 5)
            self.blob[0] += (mouse[0] - self.blob[0]) * min(1, dt * 7)
            self.blob[1] += (mouse[1] - self.blob[1]) * min(1, dt * 7)
        else:
            self.mouse_amp += (0 - self.mouse_amp) * min(1, dt * 3)
        kind, which = self.hit(*mouse) if mouse else (None, None)
        for i in range(2):
            tgt = 1.0 if (which == i and kind in ("card", "button")) else 0.0
            self.card_hover[i] += (tgt - self.card_hover[i]) * min(1, dt * 10)
            self.btn_hover[i] = (kind == "button" and which == i)
        self.close_hover = (kind == "close")
        self.press = (kind, which) if press else None

        lit = ease_in_out(seg(t, 0.9, 4.2))   # الإضاءة بتطلع تدريجي
        breathe = 0.5 + 0.5 * math.sin(t * 1.6)

        # ---- glow (low-res numpy) ----
        acc = np.zeros((self.gh, self.gw, 3), np.float32)

        def blob(cx, cy, sx, sy, col, amp):
            g = np.exp(-(((self.gX - cx) / sx) ** 2 + ((self.gY - cy) / sy) ** 2))
            acc.__iadd__(g[..., None] * (np.array(col, np.float32) * amp))

        halo = lit * (0.55 + 0.08 * breathe)
        blob(self.cx, self.brain_cy + 10 * s, w * 0.20, h * 0.20, CORAL, halo * 0.55)
        blob(self.cx, self.card_top + self.card_h * 0.55, w * 0.34, h * 0.30, MAGENTA, lit * 0.50)
        blob(self.card_x[1] + self.card_w / 2, self.card_top + self.card_h * 0.5, w * 0.16, h * 0.30, CORAL, lit * 0.32)
        blob(self.cx, h * 0.98, w * 0.5, h * 0.2, (120, 80, 160), 0.22 * (1 - lit * 0.4))
        if self.mouse_amp > 0.01:
            blob(self.blob[0], self.blob[1], 95 * s, 95 * s, HOT_RED, 0.62 * self.mouse_amp * (0.4 + 0.6 * lit))
        glow = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), "RGB").resize((w, h), Image.BILINEAR)
        frame = ImageChops.add(self.bg, glow).convert("RGBA")

        # ---- ripple rings حوالين المخ ----
        ring_a = seg(t, 1.6, 3.0)
        if ring_a > 0:
            box_top = int(self.brain_top - 30 * s)
            ov = Image.new("RGBA", (w, self._ring_h), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            cyl = self.brain_cy - box_top
            for k in range(3):
                ph = ((t * 0.28) + k / 3.0) % 1.0
                r = (95 + ph * 230) * s
                a = int(120 * (1 - ph) ** 1.5 * ring_a)
                od.ellipse((self.cx - r, cyl - r, self.cx + r, cyl + r), outline=(255, 120, 110, a), width=max(1, int(1.6 * s)))
            r = 150 * s  # القوس الثابت
            od.ellipse((self.cx - r, cyl - r, self.cx + r, cyl + r), outline=(255, 140, 130, int(60 * ring_a)), width=max(1, int(1.4 * s)))
            a = ov.getchannel("A")
            ov.putalpha(ImageChops.multiply(a, self._ring_fade))
            frame.alpha_composite(ov, (0, box_top))

        # ---- cards ----
        for i in range(2):
            appear = ease_out_cubic(seg(t, 0.35 + i * 0.18, 1.35 + i * 0.18))
            if appear <= 0:
                continue
            lift = self.card_hover[i]
            dark = self._make_card(i, False, self.btn_hover[i])
            light = self._make_card(i, True, self.btn_hover[i])
            img = Image.blend(dark, light, lit) if 0 < lit < 1 else (light if lit >= 1 else dark)
            img = scale_alpha(img, appear)
            ox = self.card_x[i] - self.pad
            oy = self.card_top + self.card_dy[i] - self.pad - lift * 6 * s + (1 - appear) * 36 * s
            if self.press and self.press[0] == "button" and self.press[1] == i:
                oy += 1.5 * s
            if PLANS[i]["popular"]:
                ga = (0.55 + 0.35 * breathe + 0.25 * lift) * appear * (0.5 + 0.5 * lit)
                frame.alpha_composite(scale_alpha(self._echo_glow, min(1, ga)), (int(ox), int(oy)))
            frame.alpha_composite(img, (int(ox), int(oy)))

        # ---- brain particles ----
        self._draw_brain(frame, t, lit)

        # ---- header ----
        ha = ease_out_cubic(seg(t, 0.15, 1.0))
        if ha > 0:
            hy = self.header_top + (1 - ha) * 18 * s
            frame.alpha_composite(scale_alpha(self.header, ha), (0, int(hy)))

        # ---- close ----
        ca = seg(t, 0.8, 1.5)
        if ca > 0:
            r = self.close_rect
            frame.alpha_composite(scale_alpha(self.close_imgs[1 if self.close_hover else 0], ca), (int(r[0]), int(r[1])))

        out = frame.convert("RGB")
        fade = ease_in_out(seg(t, 0.0, 0.6))
        if fade < 1:
            out = Image.blend(Image.new("RGB", out.size, (0, 0, 0)), out, fade)
        return out

    def _draw_brain(self, frame, t, lit):
        s = self.s
        T0, DUR = 0.5, 1.7
        prog = np.clip((t - T0 - self.p_delay * 1.0) / DUR, 0, 1)
        e = 1 - (1 - prog) ** 3
        if prog.max() <= 0:
            return
        bw, bh = self.brain_w, self.brain_h
        base = np.stack([self.pts[:, 0] * bw + self.bm, self.pts[:, 1] * bh + self.bm], 1)
        pos = base + self.p_off * (1 - e)[:, None]
        wob = np.stack([np.sin(t * 1.3 + self.p_phase), np.cos(t * 1.1 + self.p_phase * 1.7)], 1) * (0.7 * s) * e[:, None]
        pos = pos + wob

        wave_y = 1.2 - ((t * 0.32) % 1.5)
        dist = np.abs(self.pts[:, 1] - wave_y)
        wave = np.exp(-(dist / 0.12) ** 2)
        tw = 0.5 + 0.5 * np.sin(t * self.p_freq + self.p_phase)
        a = np.clip((0.35 + 0.5 * tw + 0.9 * wave) * np.sqrt(prog), 0, 1) * (0.6 + 0.4 * lit)

        sharp = Image.new("RGBA", (self.bl_w, self.bl_h), (0, 0, 0, 0))
        d = ImageDraw.Draw(sharp)
        for (x, y), al, sz, wv in zip(pos, a, self.p_size, wave):
            r = sz * s * (1 + 0.4 * wv)
            cr = (255, int(120 + 100 * wv), int(125 + 90 * wv))
            d.ellipse((x - r, y - r, x + r, y + r), fill=cr + (int(255 * al),))

        ox = int(self.cx - self.bl_w / 2)
        oy = int(self.brain_top - self.bm)
        frame.alpha_composite(sharp, (ox, oy))


# ───────────────────────────── customtkinter page ─────────────────────────────
def _make_page_class():
    import tkinter as tk
    import customtkinter as ctk
    from PIL import ImageTk

    class UpgradePage(ctk.CTkFrame):
        """صفحة Choose your plan. on_close() و on_select(plan_key) اختياريين."""

        MAX_W = 3840
        FPS = 24

        def __init__(self, master, on_close=None, on_select=None, **kw):
            super().__init__(master, fg_color="#070915", corner_radius=0, **kw)
            self.on_close, self.on_select = on_close, on_select
            self.canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg="#070915")
            self.canvas.pack(fill="both", expand=True)
            self._r = None
            self._photo = None
            self._img_id = None
            self._size = (0, 0)
            self._k = 1.0
            self._mouse = None
            self._down = None
            self._t0 = time.perf_counter()
            self._job = None
            self._resize_job = None
            self._alive = True

            self.canvas.bind("<Configure>", self._on_configure)
            self.canvas.bind("<Motion>", self._on_motion)
            self.canvas.bind("<Leave>", self._on_leave)
            self.canvas.bind("<ButtonPress-1>", self._on_down)
            self.canvas.bind("<ButtonRelease-1>", self._on_up)

            self.after(20, self._force_init_render)

        def _force_init_render(self):
            if not self._alive:
                return
            self.update_idletasks()
            top = self.winfo_toplevel()
            cw, ch = top.winfo_width(), top.winfo_height()
            if cw >= 50 and ch >= 50:
                self._size = (cw, ch)
                self._t0 = time.perf_counter()
                self._rebuild()
                if not self._job:
                    self._tick()
            else:
                self.after(30, self._force_init_render)

        # --- public ---
        def replay(self):
            self._t0 = time.perf_counter()

        def destroy(self):
            self._alive = False
            if self._job:
                try:
                    self.after_cancel(self._job)
                except Exception:
                    pass
            super().destroy()

        # --- internals ---
        def _on_configure(self, e):
            if (e.width, e.height) == self._size or e.width < 50 or e.height < 50:
                return
            self._size = (e.width, e.height)
            if self._resize_job:
                self.after_cancel(self._resize_job)
            self._resize_job = self.after(60, self._rebuild)

        def _rebuild(self):
            cw, ch = self._size
            rw = min(cw, self.MAX_W)
            rh = max(50, round(ch * rw / cw))
            self._k = rw / cw
            self._r = PlansRenderer(rw, rh)
            self._photo = None

        def _pos(self, e):
            return (e.x * self._k, e.y * self._k)

        def _on_motion(self, e):
            self._mouse = self._pos(e)
            if self._r:
                kind, _ = self._r.hit(*self._mouse)
                self.canvas.configure(cursor="hand2" if kind in ("button", "close") else "")

        def _on_leave(self, e):
            self._mouse = None
            self._down = None
            self.canvas.configure(cursor="")

        def _on_down(self, e):
            if self._r:
                self._down = self._r.hit(*self._pos(e))

        def _on_up(self, e):
            if not self._r:
                return
            up = self._r.hit(*self._pos(e))
            down, self._down = self._down, None
            if up != down:
                return
            if up[0] == "close" and self.on_close:
                self.on_close()
            elif up[0] == "button" and self.on_select:
                self.on_select(PLANS[up[1]]["key"])

        def _tick(self):
            if not self._alive:
                return
            t_start = time.perf_counter()
            if self._r is not None:
                t = t_start - self._t0
                frame = self._r.render(t, self._mouse, self._down is not None)
                cw, ch = self._size
                if frame.size != (cw, ch):
                    frame = frame.resize((cw, ch), Image.BILINEAR)
                if self._photo is None or self._photo.width() != cw or self._photo.height() != ch:
                    self._photo = ImageTk.PhotoImage(frame, master=self.canvas)
                    if self._img_id is None:
                        self._img_id = self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
                    else:
                        self.canvas.itemconfigure(self._img_id, image=self._photo)
                else:
                    self._photo.paste(frame)
            spent = (time.perf_counter() - t_start) * 1000
            self._job = self.after(max(8, int(1000 / self.FPS - spent)), self._tick)

    return UpgradePage


def __getattr__(name):  # lazy: from upgrade_page import UpgradePage
    if name == "UpgradePage":
        cls = _make_page_class()
        globals()["UpgradePage"] = cls
        return cls
    raise AttributeError(name)


# ───────────────────────────── demo ─────────────────────────────
if __name__ == "__main__":
    import customtkinter as ctk

    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("GENO")
    root.geometry("1100x760")
    root.configure(fg_color="#070915")

    page = None

    def close():
        global page
        page.destroy()

    page = __getattr__("UpgradePage")(root, on_close=close, on_select=lambda p: print("selected plan:", p))
    page.pack(fill="both", expand=True)
    root.mainloop()