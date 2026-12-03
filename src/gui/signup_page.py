import math
import os
import time
import tkinter as tk
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageTk
from gui.rtl import ArabicAwareEntryMixin, fix_arabic, has_arabic

# ==============================================================================
#  PALETTE & FONTS (Matched to GENO Dark Crimson Theme)
# ==============================================================================
BG_EDGE        = (10, 5, 6)
BG_CENTER      = (24, 9, 10)
CRIMSON_GLOW   = (170, 32, 34)
CORAL          = (255, 93, 88)
CORAL_HOVER    = (255, 118, 112)
HOT_RED        = (230, 48, 52)
WHITE          = (245, 242, 242)
MUTED_TEXT     = (155, 138, 140)
LINK_RED       = (216, 82, 82)
LINK_RED_HOV   = (255, 118, 114)
DARK_BTN_TEXT  = (20, 10, 11)

INPUT_BG_HEX   = "#160C0D"
INPUT_FG_HEX   = "#F5F2F2"
CARET_HEX      = "#FF5D58"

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
_font_cache  = {}


def _font(kind: str, size: float):
    size = max(7, int(round(size)))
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


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def seg(t: float, a: float, b: float) -> float:
    return clamp01((t - a) / max(1e-5, b - a))


def scale_alpha(img: Image.Image, k: float) -> Image.Image:
    if k >= 0.999:
        return img
    a = img.getchannel("A").point([int(i * k) for i in range(256)])
    out = img.copy()
    out.putalpha(a)
    return out


# ==============================================================================
#  BRAIN PARTICLE GENERATOR (Assembling + Breathing Silhouette)
# ==============================================================================
def _brain_mask(W=400, H=340):
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.ellipse((32, 16, 366, 232), fill=255)                               # cerebrum
    d.ellipse((92, 146, 306, 258), fill=255)                              # temporal lobe
    d.ellipse((236, 192, 360, 282), fill=255)                             # cerebellum
    d.polygon([(204, 222), (256, 222), (248, 326), (220, 326)], fill=255) # brain stem
    return m


def build_brain_points(n_inside=400, n_edge=165, seed=11):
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

    for k in range(7):
        cx = 72 + k * 42 + rng.uniform(-7, 7)
        amp = rng.uniform(11, 24)
        ph = rng.uniform(0, 6.28)
        for j in range(24):
            u = j / 23.0
            y = 40 + u * 168
            x = cx + math.sin(u * 6.8 + ph) * amp
            if 0 <= int(x) < W and 0 <= int(y) < H and M[int(y), int(x)]:
                pts.append((x, y))

    p = np.array(pts, dtype=np.float32)
    p[:, 0] /= W
    p[:, 1] /= H
    return p


def make_google_g_icon(size_px: int) -> Image.Image:
    """Draws a crisp anti-aliased multi-color Google 'G' logo."""
    SS = 4
    S = max(16, int(size_px)) * SS
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)

    pad = int(S * 0.08)
    box = (pad, pad, S - pad, S - pad)
    stroke = max(4, int(S * 0.21))

    d.arc(box, start=214, end=318, fill=(234, 67, 53, 255), width=stroke)   # Red
    d.arc(box, start=142, end=218, fill=(251, 188, 5, 255), width=stroke)   # Yellow
    d.arc(box, start=48,  end=146, fill=(52, 168, 83, 255), width=stroke)   # Green
    d.arc(box, start=-4,  end=52,  fill=(66, 133, 244, 255), width=stroke)  # Blue

    cx, cy = S // 2, S // 2
    bar_h = int(stroke * 0.90)
    d.rectangle(
        (cx, cy - bar_h // 2, S - pad, cy + bar_h // 2),
        fill=(66, 133, 244, 255),
    )

    resample = getattr(Image, "Resampling", Image).LANCZOS
    return im.resize((size_px, size_px), resample)


# ==============================================================================
#  SIGN UP PAGE RENDERER (PIL + numpy)
# ==============================================================================
class SignUpRenderer:
    REF_W, REF_H = 1280, 760

    def __init__(self, w: int, h: int):
        self.w, self.h = int(w), int(h)
        self.s = max(0.60, min(1.55, min(self.w / self.REF_W, self.h / self.REF_H)))
        s = self.s

        self.cx = self.w / 2.0
        self.form_w = 408.0 * s
        self.col_gap = 16.0 * s
        self.half_w = (self.form_w - self.col_gap) / 2.0
        self.fx0 = self.cx - self.form_w / 2.0
        self.fx1 = self.cx + self.form_w / 2.0
        self.right_x0 = self.fx0 + self.half_w + self.col_gap

        # Vertical layout (centered cleanly like the video)
        total_h = 576.0 * s
        self.y0 = max(20.0 * s, (self.h - total_h) / 2.0)

        self.brain_w = 102.0 * s
        self.brain_h = self.brain_w * 340.0 / 400.0
        self.brain_top = self.y0
        self.brain_cy = self.brain_top + self.brain_h / 2.0

        self.title_y = self.brain_top + self.brain_h + 36.0 * s
        self.sub_y = self.title_y + 26.0 * s

        self.input_h = 42.0 * s

        # Row 1: First name | Last name
        self.row1_lbl_y = self.sub_y + 34.0 * s
        r1_y0 = self.row1_lbl_y + 9.0 * s
        r1_y1 = r1_y0 + self.input_h
        self.first_rect = (self.fx0, r1_y0, self.fx0 + self.half_w, r1_y1)
        self.last_rect  = (self.right_x0, r1_y0, self.fx1, r1_y1)

        # Row 2: Email (full width)
        self.row2_lbl_y = r1_y1 + 22.0 * s
        r2_y0 = self.row2_lbl_y + 9.0 * s
        r2_y1 = r2_y0 + self.input_h
        self.email_rect = (self.fx0, r2_y0, self.fx1, r2_y1)

        # Row 3: Password | Confirm password
        self.row3_lbl_y = r2_y1 + 22.0 * s
        r3_y0 = self.row3_lbl_y + 9.0 * s
        r3_y1 = r3_y0 + self.input_h
        self.pass_rect    = (self.fx0, r3_y0, self.fx0 + self.half_w, r3_y1)
        self.confirm_rect = (self.right_x0, r3_y0, self.fx1, r3_y1)

        self.field_rects = {
            "first": self.first_rect,
            "last": self.last_rect,
            "email": self.email_rect,
            "password": self.pass_rect,
            "confirm": self.confirm_rect,
        }

        # Error message line (subtle, between Password row and Sign up button)
        self.error_y = r3_y1 + 14.0 * s

        # Sign up button (full width)
        self.btn_h = 44.0 * s
        self.signup_rect = (
            self.fx0,
            r3_y1 + 26.0 * s,
            self.fx1,
            r3_y1 + 26.0 * s + self.btn_h,
        )

        # "or" divider
        self.or_y = self.signup_rect[3] + 22.0 * s

        # Continue with Google button (centered, compact pill width like the video)
        google_w = 258.0 * s
        self.google_rect = (
            self.cx - google_w / 2.0,
            self.or_y + 16.0 * s,
            self.cx + google_w / 2.0,
            self.or_y + 16.0 * s + self.btn_h,
        )

        # Bottom link: "Already have an account? Log in"
        self.login_y = self.google_rect[3] + 26.0 * s
        self.login_rect = (
            self.cx - 118.0 * s,
            self.login_y - 12.0 * s,
            self.cx + 118.0 * s,
            self.login_y + 12.0 * s,
        )

        # Close pill button (Top-Right)
        self.close_rect = (self.w - 92.0 * s, 22.0 * s, self.w - 22.0 * s, 56.0 * s)

        # Center of concentric ambient rings
        self.ring_cy = self.y0 + total_h * 0.45

        # Interactive state
        self.mouse = None
        self.mouse_amp = 0.0
        self.blob = [self.cx, self.h * 0.48]
        self.hover_target = None
        self.press_target = None
        self.focused_field = "first"   # "first" | "last" | "email" | "password" | "confirm" | None
        self.google_connecting = False
        self.signing_up = False
        self.error_text = ""
        self._last_t = 0.0

        self._build_static()

    def _build_static(self):
        w, h, s = self.w, self.h, self.s
        gx = np.linspace(0, w, w, dtype=np.float32)[None, :]
        gy = np.linspace(0, h, h, dtype=np.float32)[:, None]

        dx = (gx - self.cx) / (w * 0.56)
        dy = (gy - self.ring_cy) / (h * 0.58)
        radial = np.exp(-(dx * dx + dy * dy))
        edge = np.array(BG_EDGE, np.float32)
        center = np.array(BG_CENTER, np.float32)
        arr = edge + (center - edge) * radial[..., None]
        self.bg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

        self.q = 8
        self.gw, self.gh = max(8, w // self.q), max(8, h // self.q)
        self.gX = (np.arange(self.gw, dtype=np.float32) * self.q)[None, :]
        self.gY = (np.arange(self.gh, dtype=np.float32) * self.q)[:, None]

        self._build_brain()
        self._build_static_ui_layer()
        self._build_cached_controls()

    def _build_brain(self):
        s = self.s
        self.pts = build_brain_points()
        n = len(self.pts)
        rng = np.random.default_rng(23)
        self.p_delay = rng.uniform(0.0, 0.95, n).astype(np.float32)
        self.p_phase = rng.uniform(0.0, 6.28, n).astype(np.float32)
        self.p_freq = rng.uniform(1.3, 3.0, n).astype(np.float32)
        self.p_size = rng.uniform(0.85, 1.65, n).astype(np.float32)

        ang = rng.uniform(-2.6, 0.9, n)
        dist = rng.uniform(45.0, 175.0, n) * s
        self.p_off = np.stack([np.cos(ang) * dist, np.sin(ang) * dist * 0.72 - 18.0 * s], 1).astype(np.float32)

        self.bm = int(28 * s)
        self.bl_w = int(self.brain_w) + 2 * self.bm
        self.bl_h = int(self.brain_h) + 2 * self.bm

    def _build_static_ui_layer(self):
        s = self.s
        layer = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))

        sh = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        ImageDraw.Draw(sh).text(
            (self.cx, self.title_y),
            "Create your account",
            font=_font("title", 28 * s),
            fill=(255, 85, 80, 95),
            anchor="ms",
        )
        sh = sh.filter(ImageFilter.GaussianBlur(8 * s))
        layer = Image.alpha_composite(sh, layer)
        d = ImageDraw.Draw(layer)

        d.text((self.cx, self.title_y), "Create your account", font=_font("title", 28 * s), fill=WHITE + (255,), anchor="ms")
        d.text((self.cx, self.sub_y), "Your first name is how GENO will greet you.", font=_font("body", 13.5 * s), fill=MUTED_TEXT + (230,), anchor="ms")

        lbl_font = _font("body", 11.5 * s)
        lbl_col = (178, 164, 166, 235)
        d.text((self.fx0 + 2 * s, self.row1_lbl_y), "First name", font=lbl_font, fill=lbl_col, anchor="ls")
        d.text((self.right_x0 + 2 * s, self.row1_lbl_y), "Last name", font=lbl_font, fill=lbl_col, anchor="ls")
        d.text((self.fx0 + 2 * s, self.row2_lbl_y), "Email", font=lbl_font, fill=lbl_col, anchor="ls")
        d.text((self.fx0 + 2 * s, self.row3_lbl_y), "Password", font=lbl_font, fill=lbl_col, anchor="ls")
        d.text((self.right_x0 + 2 * s, self.row3_lbl_y), "Confirm password", font=lbl_font, fill=lbl_col, anchor="ls")
        d.text((self.cx, self.or_y), "or", font=_font("body", 12 * s), fill=(138, 120, 122, 220), anchor="mm")

        bbox = layer.getbbox()
        self.static_text_pos = (bbox[0], bbox[1]) if bbox else (0, 0)
        self.static_text_layer = layer.crop(bbox) if bbox else layer

    def _make_input_box(self, iw: int, ih: int, focused: bool) -> Image.Image:
        s = self.s
        SS = 2
        pad = self.input_pad
        rad = int(round(11 * s))
        W, H = iw + 2 * pad, ih + 2 * pad

        full = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        if focused:
            gl = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
            ImageDraw.Draw(gl).rounded_rectangle(
                (pad * SS, pad * SS, (pad + iw) * SS, (pad + ih) * SS),
                radius=rad * SS,
                outline=CORAL + (210,),
                width=int(4.0 * SS),
            )
            gl = gl.filter(ImageFilter.GaussianBlur(5.0 * s * SS))
            full = Image.alpha_composite(full, gl)

        d = ImageDraw.Draw(full)
        border_col = CORAL + (255,) if focused else (68, 46, 48, 220)
        bw = int(1.6 * SS) if focused else int(1.2 * SS)
        d.rounded_rectangle(
            (pad * SS, pad * SS, (pad + iw) * SS, (pad + ih) * SS),
            radius=rad * SS,
            fill=(22, 12, 13, 255),
            outline=border_col,
            width=bw,
        )
        return full.resize((W, H), Image.LANCZOS)

    def _build_cached_controls(self):
        s = self.s
        SS = 2
        self.input_pad = int(round(14 * s))
        self.btn_pad = int(round(14 * s))
        self._g_icon = make_google_g_icon(max(14, int(round(18 * s))))

        # Cached input boxes: half-width (First, Last, Password, Confirm) & full-width (Email)
        hw = int(round(self.first_rect[2] - self.first_rect[0]))
        fw = int(round(self.email_rect[2] - self.email_rect[0]))
        ih = int(round(self.first_rect[3] - self.first_rect[1]))

        self._half_input_imgs = {
            False: self._make_input_box(hw, ih, False),
            True: self._make_input_box(hw, ih, True),
        }
        self._full_input_imgs = {
            False: self._make_input_box(fw, ih, False),
            True: self._make_input_box(fw, ih, True),
        }

        # --- Sign up pill button ---
        bw = int(round(self.signup_rect[2] - self.signup_rect[0]))
        bh = int(round(self.signup_rect[3] - self.signup_rect[1]))
        bpad = self.btn_pad
        self._signup_imgs = {}
        for state in ("normal", "hover", "loading"):
            W, H = bw + 2 * bpad, bh + 2 * bpad
            im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
            if state in ("normal", "hover"):
                gl = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
                ImageDraw.Draw(gl).rounded_rectangle(
                    (bpad * SS, bpad * SS, (bpad + bw) * SS, (bpad + bh) * SS),
                    radius=(bh * SS) // 2,
                    fill=CORAL + (105 if state == "hover" else 65,),
                )
                gl = gl.filter(ImageFilter.GaussianBlur(7.0 * s * SS))
                im = Image.alpha_composite(im, gl)

            fill_col = (
                CORAL_HOVER + (255,) if state == "hover"
                else (196, 86, 84, 255) if state == "loading"
                else CORAL + (255,)
            )
            ImageDraw.Draw(im).rounded_rectangle(
                (bpad * SS, bpad * SS, (bpad + bw) * SS, (bpad + bh) * SS),
                radius=(bh * SS) // 2,
                fill=fill_col,
            )
            im = im.resize((W, H), Image.LANCZOS)
            txt = "Creating account..." if state == "loading" else "Sign up"
            ImageDraw.Draw(im).text(
                (W / 2.0, H / 2.0 + 0.5 * s),
                txt,
                font=_font("bold", 14 * s),
                fill=DARK_BTN_TEXT + (255,),
                anchor="mm",
            )
            self._signup_imgs[state] = im

        # --- Continue with Google pill button (centered narrower white pill) ---
        gw = int(round(self.google_rect[2] - self.google_rect[0]))
        gh = int(round(self.google_rect[3] - self.google_rect[1]))
        self._google_imgs = {}
        for state in ("normal", "hover", "connecting"):
            im = Image.new("RGBA", (gw * SS, gh * SS), (0, 0, 0, 0))
            fill_col = (
                (212, 206, 206, 255) if state == "connecting"
                else (255, 255, 255, 255) if state == "hover"
                else (246, 246, 248, 255)
            )
            ImageDraw.Draw(im).rounded_rectangle(
                (0, 0, gw * SS - 1, gh * SS - 1),
                radius=(gh * SS) // 2,
                fill=fill_col,
            )
            im = im.resize((gw, gh), Image.LANCZOS)
            d = ImageDraw.Draw(im)
            txt = "Connecting..." if state == "connecting" else "Continue with Google"
            f = _font("bold", 13 * s)
            tw = d.textlength(txt, font=f)
            icon_w = self._g_icon.width
            gap = 9.0 * s
            start_x = (gw - (icon_w + gap + tw)) / 2.0

            icon = scale_alpha(self._g_icon, 0.72) if state == "connecting" else self._g_icon
            im.alpha_composite(icon, (int(round(start_x)), int(round((gh - icon.height) / 2.0))))
            tcol = (72, 68, 70, 255) if state == "connecting" else (24, 24, 30, 255)
            d.text((start_x + icon_w + gap, gh / 2.0 + 0.5 * s), txt, font=f, fill=tcol, anchor="lm")
            self._google_imgs[state] = im

        # --- Top-right Close pill button (coral border glow on hover, matches video 00:36) ---
        cw = int(round(self.close_rect[2] - self.close_rect[0]))
        ch = int(round(self.close_rect[3] - self.close_rect[1]))
        cpad = int(round(8 * s))
        self.close_pad = cpad
        self._close_imgs = {}
        for hov in (False, True):
            W, H = cw + 2 * cpad, ch + 2 * cpad
            im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
            if hov:
                gl = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
                ImageDraw.Draw(gl).rounded_rectangle(
                    (cpad * SS, cpad * SS, (cpad + cw) * SS, (cpad + ch) * SS),
                    radius=(ch * SS) // 2,
                    outline=CORAL + (190,),
                    width=int(3.0 * SS),
                )
                gl = gl.filter(ImageFilter.GaussianBlur(4.0 * s * SS))
                im = Image.alpha_composite(im, gl)

            ImageDraw.Draw(im).rounded_rectangle(
                (cpad * SS, cpad * SS, (cpad + cw) * SS, (cpad + ch) * SS),
                radius=(ch * SS) // 2,
                fill=(34, 17, 18, 230) if hov else (20, 12, 13, 195),
                outline=CORAL + (245,) if hov else (68, 48, 50, 200),
                width=int(1.4 * SS if hov else 1.2 * SS),
            )
            im = im.resize((W, H), Image.LANCZOS)
            ImageDraw.Draw(im).text(
                (W / 2.0, H / 2.0),
                "Close",
                font=_font("bold", 12 * s),
                fill=(255, 255, 255, 255 if hov else 225),
                anchor="mm",
            )
            self._close_imgs[hov] = im

    # ---- Hit testing ----
    def hit(self, x: float, y: float):
        checks = [
            ("close", self.close_rect),
            ("first", self.first_rect),
            ("last", self.last_rect),
            ("email", self.email_rect),
            ("password", self.pass_rect),
            ("confirm", self.confirm_rect),
            ("signup", self.signup_rect),
            ("google", self.google_rect),
            ("login", self.login_rect),
        ]
        for name, r in checks:
            if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
                return name
        return None

    # ---- Main per-frame render ----
    def render(self, t: float, mouse=None, press=False) -> Image.Image:
        w, h, s = self.w, self.h, self.s
        dt = max(0.0, min(0.1, t - self._last_t))
        self._last_t = t

        if mouse is not None:
            self.mouse = mouse
            self.mouse_amp += (1.0 - self.mouse_amp) * min(1.0, dt * 5.0)
            self.blob[0] += (mouse[0] - self.blob[0]) * min(1.0, dt * 7.0)
            self.blob[1] += (mouse[1] - self.blob[1]) * min(1.0, dt * 7.0)
        else:
            self.mouse_amp += (0.0 - self.mouse_amp) * min(1.0, dt * 3.0)

        self.hover_target = self.hit(*mouse) if mouse else None
        self.press_target = self.hover_target if press else None

        lit = ease_out_cubic(seg(t, 0.4, 3.0))
        breathe = 0.5 + 0.5 * math.sin(t * 1.5)

        # 1) Ambient Crimson Glows
        acc = np.zeros((self.gh, self.gw, 3), np.float32)

        def add_blob(cx, cy, sx, sy, col, amp):
            g = np.exp(-(((self.gX - cx) / sx) ** 2 + ((self.gY - cy) / sy) ** 2))
            acc.__iadd__(g[..., None] * (np.array(col, np.float32) * amp))

        add_blob(self.cx, self.brain_cy + 30 * s, w * 0.22, h * 0.26, CRIMSON_GLOW, (0.48 + 0.08 * breathe) * lit)
        add_blob(self.cx, self.ring_cy + 40 * s, w * 0.30, h * 0.34, (130, 22, 24), 0.34 * lit)
        if self.mouse_amp > 0.01:
            add_blob(self.blob[0], self.blob[1], 115 * s, 115 * s, HOT_RED, 0.36 * self.mouse_amp)

        glow = Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), "RGB").resize((w, h), Image.BILINEAR)
        frame = ImageChops.add(self.bg, glow).convert("RGBA")

        # 2) Concentric Subtle Red Rings & Soft Ripple Waves
        ring_alpha = seg(t, 1.1, 2.7)
        if ring_alpha > 0:
            ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)

            for base_r, alpha_base in [(228 * s, 85), (328 * s, 55)]:
                r = base_r + 3.0 * s * math.sin(t * 1.1)
                a = int(alpha_base * ring_alpha)
                od.ellipse(
                    (self.cx - r, self.ring_cy - r, self.cx + r, self.ring_cy + r),
                    outline=(235, 78, 76, a),
                    width=max(1, int(1.3 * s)),
                )

            for k in range(2):
                ph = ((t * 0.22) + k * 0.5) % 1.0
                r = (155 + ph * 240) * s
                a = int(58 * ((1.0 - ph) ** 1.6) * ring_alpha)
                if a > 2:
                    od.ellipse(
                        (self.cx - r, self.ring_cy - r, self.cx + r, self.ring_cy + r),
                        outline=(255, 92, 88, a),
                        width=max(1, int(1.2 * s)),
                    )

            frame = Image.alpha_composite(frame, ov)

        # 3) Assembling & Breathing Particle Brain
        self._draw_brain(frame, t, lit)

        # 4) Static Labels
        frame.alpha_composite(self.static_text_layer, self.static_text_pos)

        # 5) All 5 Input Boxes (coral glow on active focused field)
        ep = self.input_pad
        for name, rect in self.field_rects.items():
            img_map = self._full_input_imgs if name == "email" else self._half_input_imgs
            frame.alpha_composite(
                img_map[self.focused_field == name],
                (int(round(rect[0])) - ep, int(round(rect[1])) - ep),
            )

        # 6) Inline validation / backend error text
        if self.error_text:
            d_err = ImageDraw.Draw(frame)
            e_font = _font("body", 11.5 * s)
            err_raw = self.error_text
            if has_arabic(err_raw):
                try:
                    e_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(9, int(round(11.5 * s))))
                except OSError:
                    pass
                err_disp = fix_arabic(err_raw)
            else:
                err_disp = err_raw
            max_err_w = self.form_w - 4 * s
            while len(err_disp) > 8 and d_err.textlength(err_disp, font=e_font) > max_err_w:
                err_disp = err_disp[:-4].rstrip() + "..."
            d_err.text(
                (self.cx, self.error_y),
                err_disp,
                font=e_font,
                fill=CORAL + (255,),
                anchor="mm",
            )

        # 7) Sign up Button
        s_state = "loading" if self.signing_up else ("hover" if self.hover_target == "signup" else "normal")
        dy_s = 1.5 * s if (self.press_target == "signup" and not self.signing_up) else 0.0
        bp = self.btn_pad
        frame.alpha_composite(
            self._signup_imgs[s_state],
            (int(round(self.signup_rect[0])) - bp, int(round(self.signup_rect[1] + dy_s)) - bp),
        )

        # 8) Continue with Google Button
        g_state = "connecting" if self.google_connecting else ("hover" if self.hover_target == "google" else "normal")
        dy_g = 1.5 * s if (self.press_target == "google" and not self.google_connecting) else 0.0
        frame.alpha_composite(
            self._google_imgs[g_state],
            (int(round(self.google_rect[0])), int(round(self.google_rect[1] + dy_g))),
        )

        # 9) "Already have an account? Log in" underlined coral link
        d = ImageDraw.Draw(frame)
        l_col = LINK_RED_HOV if self.hover_target == "login" else LINK_RED
        l_font = _font("body", 12 * s)
        ltxt = "Already have an account? Log in"
        d.text((self.cx, self.login_y), ltxt, font=l_font, fill=l_col + (240,), anchor="mm")
        lw = d.textlength(ltxt, font=l_font)
        d.line((self.cx - lw / 2, self.login_y + 8 * s, self.cx + lw / 2, self.login_y + 8 * s), fill=l_col + (200,), width=1)

        # 10) Close Pill Button
        cp = self.close_pad
        frame.alpha_composite(
            self._close_imgs[self.hover_target == "close"],
            (int(round(self.close_rect[0])) - cp, int(round(self.close_rect[1])) - cp),
        )

        # Smooth entry fade-in
        out = frame.convert("RGB")
        fade = ease_out_cubic(seg(t, 0.0, 0.35))
        if fade < 1.0:
            out = Image.blend(Image.new("RGB", out.size, BG_EDGE), out, fade)
        return out

    def _draw_brain(self, frame: Image.Image, t: float, lit: float):
        s = self.s
        SS = 2
        T0, DUR = 0.65, 1.55
        prog = np.clip((t - T0 - self.p_delay * 0.9) / DUR, 0.0, 1.0)
        if prog.max() <= 0.0:
            return

        e = 1.0 - (1.0 - prog) ** 3
        bw, bh = self.brain_w, self.brain_h
        base = np.stack([self.pts[:, 0] * bw + self.bm, self.pts[:, 1] * bh + self.bm], 1)
        pos = base + self.p_off * (1.0 - e)[:, None]

        wob = np.stack([
            np.sin(t * 1.25 + self.p_phase),
            np.cos(t * 1.05 + self.p_phase * 1.6),
        ], 1) * (0.65 * s) * e[:, None]
        pos = pos + wob

        wave_y = 1.2 - ((t * 0.30) % 1.55)
        dist = np.abs(self.pts[:, 1] - wave_y)
        wave = np.exp(-((dist / 0.13) ** 2))
        tw = 0.5 + 0.5 * np.sin(t * self.p_freq + self.p_phase)
        alpha = np.clip((0.36 + 0.45 * tw + 0.85 * wave) * np.sqrt(prog), 0.0, 1.0) * (0.65 + 0.35 * lit)

        sharp = Image.new("RGBA", (self.bl_w * SS, self.bl_h * SS), (0, 0, 0, 0))
        d = ImageDraw.Draw(sharp)
        for (x, y), al, sz, wv in zip(pos, alpha, self.p_size, wave):
            if al < 0.03:
                continue
            r = sz * s * SS * (1.0 + 0.45 * wv)
            cr = (255, int(115 + 95 * wv), int(120 + 85 * wv))
            d.ellipse((x * SS - r, y * SS - r, x * SS + r, y * SS + r), fill=cr + (int(255 * al),))

        sharp = sharp.resize((self.bl_w, self.bl_h), Image.BOX)
        glow = scale_alpha(sharp.filter(ImageFilter.GaussianBlur(3.0 * s)), 0.85)
        ox = int(round(self.cx - self.bl_w / 2.0))
        oy = int(round(self.brain_top - self.bm))
        frame.alpha_composite(glow, (ox, oy))
        frame.alpha_composite(sharp, (ox, oy))


# ==============================================================================
#  SEAMLESS DARK ENTRY (Clean input matching the video boxes)
# ==============================================================================
class _SignUpEntry(ArabicAwareEntryMixin, tk.Entry):
    def __init__(self, master, is_password=False, on_focus_change=None, on_submit=None):
        super().__init__(
            master,
            bg=INPUT_BG_HEX,
            fg=INPUT_FG_HEX,
            insertbackground=CARET_HEX,
            selectbackground="#4D1E20",
            selectforeground="#FFFFFF",
            show="•" if is_password else "",
            bd=0,
            highlightthickness=0,
            relief="flat",
        )
        self._ar_active_fg = INPUT_FG_HEX
        self.on_focus_change = on_focus_change
        self.on_submit = on_submit
        self.bind("<FocusIn>", lambda _e: self.on_focus_change(True) if self.on_focus_change else None)
        self.bind("<FocusOut>", lambda _e: self.on_focus_change(False) if self.on_focus_change else None)
        self._init_arabic_entry(is_password=is_password)
        self.bind("<Return>", lambda _e: self.on_submit() if self.on_submit else None)

    def get_value(self) -> str:
        return self.get_logical_value()


# ==============================================================================
#  EMBEDDABLE CUSTOMTKINTER PAGE (SignUpPage)
# ==============================================================================
class SignUpPage(ctk.CTkFrame):
    """
    صفحة Sign Up كاملة مستقلة (CTkFrame Overlay).
    الـ Callbacks المتاحة لصاحبك:
      - on_close()                                         : عند الضغط على Close أو Esc
      - on_signup(first_name, last_name, email, password)  : عند الضغط على Sign up بعد التحقق
      - on_google_signup()                                 : عند الضغط على Continue with Google
      - on_login()                                         : عند الضغط على "Already have an account? Log in"
    """

    MAX_W = 3840
    FPS = 24

    def __init__(
        self,
        master,
        on_close=None,
        on_signup=None,
        on_google_signup=None,
        on_login=None,
        **kwargs,
    ):
        super().__init__(master, fg_color="#0A0506", corner_radius=0, **kwargs)
        self.on_close = on_close
        self.on_signup = on_signup
        self.on_google_signup = on_google_signup
        self.on_login = on_login

        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg="#0A0506")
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
        self._google_job = None
        self._alive = True

        # 5 real interactive inputs matching the exact video layout
        self.entries = {}
        order = [
            ("first", False, lambda: self._focus_field("last")),
            ("last", False, lambda: self._focus_field("email")),
            ("email", False, lambda: self._focus_field("password")),
            ("password", True, lambda: self._focus_field("confirm")),
            ("confirm", True, self._submit_signup),
        ]
        for key, is_pwd, submit_fn in order:
            self.entries[key] = _SignUpEntry(
                self.canvas,
                is_password=is_pwd,
                on_focus_change=lambda f, k=key: self._set_focus_state(k, f),
                on_submit=submit_fn,
            )

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Motion>", self._on_motion)
        self.canvas.bind("<Leave>", self._on_leave)
        self.canvas.bind("<ButtonPress-1>", self._on_down)
        self.canvas.bind("<ButtonRelease-1>", self._on_up)
        self.winfo_toplevel().bind("<Escape>", self._on_escape, add="+")

        self.after(90, lambda: self._focus_field("first"))
        self.after(15, self._tick)

    # --- Public helpers for teammate ---
    def show_error(self, message: str):
        """يعرض رسالة خطأ ناعمة فوق زرار Sign up (مثلاً لو الإيميل مسجّل قبل كده)."""
        if self._r:
            self._r.error_text = message
            self._r.signing_up = False
            self._r.google_connecting = False

    def clear_error(self):
        if self._r:
            self._r.error_text = ""

    def set_loading(self, loading: bool):
        if self._r:
            self._r.signing_up = loading
            if not loading:
                self._r.google_connecting = False

    def replay(self):
        self._t0 = time.perf_counter()

    def destroy(self):
        self._alive = False
        for job in (self._job, self._resize_job, self._google_job):
            if job:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        super().destroy()

    # --- Focus & Submit ---
    def _focus_field(self, key: str):
        ent = self.entries.get(key)
        if self._alive and ent and ent.winfo_exists():
            ent.focus_set()

    def _set_focus_state(self, field: str, is_focused: bool):
        if not self._r:
            return
        if is_focused:
            self._r.focused_field = field
            self.clear_error()
        elif self._r.focused_field == field:
            self._r.focused_field = None

    def _submit_signup(self):
        if not self._r or self._r.signing_up or self._r.google_connecting:
            return

        first = self.entries["first"].get_value()
        last = self.entries["last"].get_value()
        email = self.entries["email"].get_value()
        password = self.entries["password"].get()
        confirm = self.entries["confirm"].get()

        if not first:
            self.show_error("Please enter your first name.")
            self._focus_field("first")
            return
        if not email or "@" not in email or "." not in email.split("@")[-1]:
            self.show_error("Please enter a valid email address.")
            self._focus_field("email")
            return
        if len(password) < 6:
            self.show_error("Password must be at least 6 characters.")
            self._focus_field("password")
            return
        if password != confirm:
            self.show_error("Passwords do not match.")
            self._focus_field("confirm")
            return

        self.clear_error()
        self._r.signing_up = True
        if self.on_signup:
            self.on_signup(first, last, email, password)
        else:
            self.after(700, lambda: self.on_close() if self.on_close else self.set_loading(False))

    def _start_google_connect(self):
        if not self._r or self._r.google_connecting or self._r.signing_up:
            return
        self.clear_error()
        self._r.google_connecting = True

        if self.on_google_signup:
            self.on_google_signup()
        else:
            def finish():
                if not self._alive:
                    return
                if self._r:
                    self._r.google_connecting = False
                if self.on_close:
                    self.on_close()
            self._google_job = self.after(1150, finish)

    # --- Layout & Events ---
    def _on_escape(self, _e=None):
        if self._alive and self.winfo_exists() and self.winfo_ismapped():
            if self.on_close:
                self.on_close()

    def _on_configure(self, e: tk.Event):
        if (e.width, e.height) == self._size or e.width < 80 or e.height < 80:
            return
        self._size = (e.width, e.height)
        if self._resize_job:
            self.after_cancel(self._resize_job)
            self._resize_job = None
        if self._r is None:
            self._rebuild()
        else:
            self._resize_job = self.after(40, self._rebuild)

    def _rebuild(self):
        if not self._alive:
            return
        cw, ch = self._size
        rw = min(cw, self.MAX_W)
        rh = max(80, round(ch * rw / cw))
        self._k = rw / cw

        prev_focus = self._r.focused_field if self._r else "first"
        prev_err = self._r.error_text if self._r else ""
        prev_g = self._r.google_connecting if self._r else False
        prev_s = self._r.signing_up if self._r else False

        self._r = SignUpRenderer(rw, rh)
        self._r.focused_field = prev_focus
        self._r.error_text = prev_err
        self._r.google_connecting = prev_g
        self._r.signing_up = prev_s
        self._photo = None
        self._place_entries()

    def _place_entries(self):
        if not self._r:
            return
        inv = 1.0 / self._k
        font_sz = max(9, int(round(11 * self._r.s * inv)))
        entry_font = ("Segoe UI" if os.name == "nt" else "DejaVu Sans", font_sz)
        pad_x = 13.0 * self._r.s * inv
        pad_y = 9.0 * self._r.s * inv

        for key, rect in self._r.field_rects.items():
            widget = self.entries[key]
            x0, y0, x1, y1 = [v * inv for v in rect]
            widget.configure(font=entry_font)
            widget.place(
                x=int(round(x0 + pad_x)),
                y=int(round(y0 + pad_y)),
                width=max(40, int(round((x1 - x0) - 2 * pad_x))),
                height=max(18, int(round((y1 - y0) - 2 * pad_y))),
            )

    def _pos(self, e):
        return (e.x * self._k, e.y * self._k)

    def _on_motion(self, e):
        self._mouse = self._pos(e)
        if self._r:
            hit = self._r.hit(*self._mouse)
            if hit in ("close", "signup", "google", "login"):
                self.canvas.configure(cursor="hand2")
            elif hit in self.entries:
                self.canvas.configure(cursor="xterm")
            else:
                self.canvas.configure(cursor="")

    def _on_leave(self, _e):
        self._mouse = None
        self._down = None
        self.canvas.configure(cursor="")

    def _on_down(self, e):
        if not self._r:
            return
        hit = self._r.hit(*self._pos(e))
        self._down = hit
        if hit in self.entries:
            self._focus_field(hit)
        else:
            self.canvas.focus_set()

    def _on_up(self, e):
        if not self._r:
            return
        up = self._r.hit(*self._pos(e))
        down, self._down = self._down, None
        if up != down or up is None:
            return

        if up == "close" and self.on_close:
            self.on_close()
        elif up == "signup":
            self._submit_signup()
        elif up == "google":
            self._start_google_connect()
        elif up == "login" and self.on_login:
            self.on_login()

    def _tick(self):
        if not self._alive:
            return
        t0 = time.perf_counter()
        if self._r is not None and self.winfo_ismapped():
            frame = self._r.render(t0 - self._t0, self._mouse, self._down is not None)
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

        spent = (time.perf_counter() - t0) * 1000.0
        self._job = self.after(max(8, int(1000 / self.FPS - spent)), self._tick)


# ==============================================================================
#  STANDALONE TEST RUNNER (شغّل الملف لوحده للتجربة)
# ==============================================================================
if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("GENO — Create your account")
    root.geometry("1180x740")
    root.minsize(860, 620)
    root.configure(fg_color="#0A0506")

    def demo_signup(first, last, email, password):
        print(f"[SIGN UP] name={first} {last} | email={email} | pwd={'*' * len(password)}")
        root.after(600, lambda: page.show_error(f"Welcome, {first}! (Demo mode)"))

    page = SignUpPage(
        root,
        on_close=root.destroy,
        on_signup=demo_signup,
        on_google_signup=lambda: print("[GOOGLE SIGN UP] Connected!"),
        on_login=lambda: print("[NAV] Switch to Log In page"),
    )
    page.pack(fill="both", expand=True)
    root.mainloop()