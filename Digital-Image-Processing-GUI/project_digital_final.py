
import os
import sys
import time
import queue
import threading
import subprocess

import cv2
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops

APP_TITLE = "DIGITAL IMAGE PROCESSING | Denoising & Segmentation"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TINT_A = (222, 224, 246)  
TINT_B = (242, 224, 242)  
TINT_C = (212, 230, 248)  

INK = (42, 40, 80)
MUTED = (110, 108, 147)
PURPLE = (123, 92, 240)
PINK = (240, 100, 155)
MINT = (52, 205, 176)
MINT_D = (22, 150, 128)
CORAL = (244, 133, 90)
BLUE = (75, 125, 232)
AMBER = (255, 179, 71)
RED = (239, 91, 107)
STAGE_COLORS = [PURPLE, CORAL, MINT, PINK, BLUE, AMBER, (143, 123, 255), (37, 182, 210)]


def hx(c):
    return "#%02x%02x%02x" % tuple(c)


LANCZOS = getattr(Image, "Resampling", Image).LANCZOS

#1
def add_salt_pepper(image, amount=0.025):
    noisy = image.copy()
    h, w = image.shape[:2]
    count = int(amount * h * w)
    rng = np.random.default_rng()
    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)
    half = count // 2
    noisy[ys[:half], xs[:half]] = (0, 0, 0)
    noisy[ys[half:], xs[half:]] = (255, 255, 255)
    return noisy


# GUI
_font_cache = {}


def get_font(size, bold=False, mono=False):
    key = (size, bold, mono)
    if key in _font_cache:
        return _font_cache[key]
    sans = (["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf", "Helvetica.ttc"] if bold
            else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Helvetica.ttc"])
    names = ((["consolab.ttf", "DejaVuSansMono-Bold.ttf"] if bold
              else ["consola.ttf", "DejaVuSansMono.ttf"]) + sans) if mono else sans
    font = None
    for name in names:
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    _font_cache[key] = font
    return font


def draw_text(d, xy, text, font, fill, anchor="la"):
    try:
        d.text(xy, text, font=font, fill=fill, anchor=anchor)
    except (ValueError, TypeError):
        d.text(xy, text, font=font, fill=fill)


def rounded_sprite(w, h, r, fill, outline=None, ow=1, ss=3):
    """Anti-aliased rounded rectangle as an RGBA image."""
    w, h = max(1, int(w)), max(1, int(h))
    big = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), r * ss, fill=fill,
                        outline=outline, width=(ow * ss if outline else 0))
    return big.resize((w, h), LANCZOS)


def gradient_img(w, h, colors):
    """Horizontal multi-stop gradient (RGB)."""
    w, h = max(1, int(w)), max(1, int(h))
    stops = np.linspace(0, 1, len(colors))
    xs = np.linspace(0, 1, w)
    row = np.stack([np.interp(xs, stops, [c[i] for c in colors]) for i in range(3)], axis=1)
    arr = np.repeat(row[None, :, :], h, axis=0).astype(np.uint8)
    return Image.fromarray(arr, "RGB")

#2
def apply_median(noisy, ksize=5):
    """Stage 03: 5x5 median filter removes the salt & pepper noise."""
    return cv2.medianBlur(noisy, ksize)


def make_foreground_mask(denoised):
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, normal = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([inv[0, :], inv[-1, :], inv[:, 0], inv[:, -1]])
    mask = normal if np.mean(border > 0) > 0.5 else inv
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


#  GUI
def cube_sprite(size):
    """Small isometric cube (the visual motif of the theme image)."""
    ss = 4
    S = size * ss
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy, R = S / 2, S / 2, S * 0.46
    k = 0.866
    top, bot = (cx, cy - R), (cx, cy + R)
    ur, lr = (cx + k * R, cy - R / 2), (cx + k * R, cy + R / 2)
    ul, ll = (cx - k * R, cy - R / 2), (cx - k * R, cy + R / 2)
    c = (cx, cy)
    d.polygon([top, ur, c, ul], fill=(125, 234, 214, 255))
    d.polygon([ur, lr, bot, c], fill=PINK + (255,))
    d.polygon([ul, c, bot, ll], fill=PURPLE + (255,))
    for a, b in ((top, ur), (ur, lr), (lr, bot), (bot, ll), (ll, ul), (ul, top), (ul, c), (c, ur), (c, bot)):
        d.line([a, b], fill=(255, 255, 255, 190), width=ss)
    return img.resize((size, size), LANCZOS)


def draw_icon(d, kind, cx, cy, color):
    if kind == "plus":
        d.line((cx - 8, cy, cx + 8, cy), fill=color, width=3)
        d.line((cx, cy - 8, cx, cy + 8), fill=color, width=3)
    elif kind == "play":
        d.polygon([(cx - 6, cy - 9), (cx - 6, cy + 9), (cx + 9, cy)], fill=color)
    elif kind == "folder":
        d.rounded_rectangle((cx - 10, cy - 6, cx + 10, cy + 9), 3, outline=color, width=2)
        d.rectangle((cx - 10, cy - 9, cx - 2, cy - 5), fill=color)


def button_sprite(text, icon, w, h, kind, c1, c2=None, state="normal"):
    """Pill-shaped button. kind: 'grad' (gradient) or 'glass'. state: normal/hover/disabled."""
    r = h // 2
    disabled = state == "disabled"
    if kind == "grad" and not disabled:
        base = gradient_img(w, h, [c1, c2]).convert("RGBA")
        base.putalpha(rounded_sprite(w, h, r, (255, 255, 255, 255)).getchannel("A"))
        gloss = rounded_sprite(w, h // 2, r, (255, 255, 255, 95 if state == "hover" else 50))
        base.alpha_composite(gloss, (0, 0))
        fg = (255, 255, 255, 255)
    elif disabled:
        base = rounded_sprite(w, h, r, (255, 255, 255, 105), (175, 175, 205, 200), 2)
        fg = (150, 150, 182, 255)
    else:
        base = rounded_sprite(w, h, r, (255, 255, 255, 235 if state == "hover" else 175), c1 + (255,), 2)
        fg = c1 + (255,)
    
    k = 2
    content = Image.new("RGBA", (w * k, h * k), (0, 0, 0, 0))
    d = ImageDraw.Draw(content)
    font = get_font(13 * k, bold=True)
    tw = d.textlength(text, font=font)
    icon_box = 22 * k
    x0 = (w * k - (icon_box + 10 * k + tw)) / 2
    ic = Image.new("RGBA", (icon_box, icon_box), (0, 0, 0, 0))
    draw_icon(ImageDraw.Draw(ic), icon, icon_box // 2, icon_box // 2, fg)
    content.alpha_composite(ic, (int(x0), int(h * k / 2 - icon_box / 2)))
    draw_text(d, (x0 + icon_box + 10 * k, h * k / 2), text, font, fg, "lm")
    content = content.resize((w, h), LANCZOS)
    base.alpha_composite(content)
    return base


def split_rgba(arr):
    a = arr[..., 3]
    rgb = arr[..., :3].astype(np.uint16)
    P = (rgb * a[..., None].astype(np.uint16) // 255).astype(np.uint8)
    inv = np.repeat((255 - a)[..., None], 3, axis=2)
    m = np.minimum(255, a.astype(np.uint16) * 2).astype(np.uint8)   # how much blur shows through
    M = np.repeat(m[..., None], 3, axis=2)
    return {"P": np.ascontiguousarray(P), "inv": np.ascontiguousarray(inv),
            "M": np.ascontiguousarray(M), "invM": np.ascontiguousarray(255 - M)}


def to_pil(img):
    if img.ndim == 2:
        return Image.fromarray(img).convert("RGB")
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

#3
def apply_erosion(binary, kernel):
    """Stage 04: erosion shrinks the white objects."""
    return cv2.erode(binary, kernel, iterations=1)


# GUI
class RendererLayoutMixin:
    

    def __init__(self):
        self.W = self.H = 0
        self.results = {}
        self.scroll = 0.0
        self.target = 0.0
        self.max_scroll = 0
        self.gal = None
        self.gal_h = 0
        self.dots = [((i * 0.6180339 % 1.0), ((i * 0.3819660 + 0.17) % 1.0), i * 1.9) for i in range(26)]

    def resize(self, W, H):
        self.W, self.H = int(W), int(H)
        m = 20
        self.r_header = (m, 14, W - m, 98)
        self.r_action = (m, 110, W - m, 174)
        self.r_status = (m, 186, W - m, 224)
        self.vp = (m, 238, W - m, H - 16)
        self.build_tint()
        self.build_static()
        self.build_gallery()
        self.assemble()

    def build_tint(self):
        W, H = self.W, self.H
        xs = np.linspace(0, 1, W, dtype=np.float32)[None, :]
        ys = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        t = (xs * 0.55 + ys * 0.45)[..., None]
        c0, c1, c2 = (np.array(c, np.float32) for c in (TINT_A, TINT_B, TINT_C))
        a = np.clip(t * 2, 0, 1)
        b = np.clip(t * 2 - 1, 0, 1)
        img = np.where(t < 0.5, c0 + (c1 - c0) * a, c1 + (c2 - c1) * b)
        self.tint = np.ascontiguousarray(img.astype(np.uint8))  
        base = cv2.cvtColor(self.tint, cv2.COLOR_RGB2BGR).copy()
        step = 96
        col = (222, 214, 232)
        for x in range(-H * 2, W + H * 2, step):
            cv2.line(base, (x, 0), (x + H * 2, H), col, 1, cv2.LINE_AA)
            cv2.line(base, (x, 0), (x - H * 2, H), col, 1, cv2.LINE_AA)
        self.fb_base = base

    def build_static(self):
        W, H = self.W, self.H
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        def glass(rect, r, alpha):
            x0, y0, x1, y1 = rect
            lay.alpha_composite(rounded_sprite(x1 - x0, y1 - y0, r, (255, 255, 255, alpha),
                                               (255, 255, 255, 205), 1), (x0, y0))

        glass(self.r_header, 24, 135)
        glass(self.r_action, 20, 125)
        glass(self.r_status, 16, 100)
        x0, y0, x1, y1 = self.r_header
        strip = gradient_img(x1 - x0 - 60, 3, [PINK, PURPLE, BLUE]).convert("RGBA")
        lay.alpha_composite(strip, (x0 + 30, y1 - 6))
        lay.alpha_composite(cube_sprite(56), (x0 + 18, y0 + 12))
        self.st = split_rgba(np.asarray(lay))

#4
def apply_dilation(binary, kernel):
    """Stage 05: dilation grows the white objects."""
    return cv2.dilate(binary, kernel, iterations=1)


# GUI
class RendererGalleryMixin:
    

    def set_results(self, results):
        self.results = results or {}
        self.scroll = self.target = 0.0
        self.build_gallery()
        self.assemble()

    def build_gallery(self):
        vx0, vy0, vx1, vy1 = self.vp
        gw = max(200, vx1 - vx0 - 14)
        vh = max(100, vy1 - vy0)
        gap, head_h = 16, 44
        ink = INK + (255,)
        rects = []

        if not self.results:
            ph_h = int(max(260, min(vh - head_h - gap - 6, 420)))
            gh = head_h + gap + ph_h + 30
        else:
            cw = (gw - gap) // 2
            bw = cw - 28
            bh = int(max(170, min(340, cw * 0.52)))
            ch = 14 + 28 + 8 + bh + 14
            rows = (len(self.results) + 1) // 2
            gh = head_h + gap + rows * ch + (rows - 1) * gap + 30

        base = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
        cards = []

        if not self.results:
            rects.append((0, head_h + gap, gw, head_h + gap + ph_h))
            s = rounded_sprite(gw, ph_h, 24, (255, 255, 255, 140), (255, 255, 255, 230), 1)
            s.alpha_composite(cube_sprite(110), (gw // 2 - 55, ph_h // 2 - 105))
            d = ImageDraw.Draw(s, "RGBA")
            draw_text(d, (gw // 2, ph_h // 2 + 30), "NO PROCESSING DATA", get_font(21, True, True), ink, "mm")
            draw_text(d, (gw // 2, ph_h // 2 + 66),
                      "Load an image, then run the pipeline to view all 8 stages.",
                      get_font(15), MUTED + (255,), "mm")
            cards.append((s, 0, head_h + gap))
        else:
            for i, (title, img) in enumerate(self.results.items()):
                row, col = divmod(i, 2)
                x = col * (cw + gap)
                y = head_h + gap + row * (ch + gap)
                rects.append((x, y, x + cw, y + ch))
                cards.append((self.card_sprite(cw, ch, bw, bh, i, len(self.results), title, img), x, y))

    
        shadow = Image.new("RGBA", (gw, gh), (0, 0, 0, 0))
        hole = Image.new("L", (gw, gh), 0)
        sd, hd = ImageDraw.Draw(shadow), ImageDraw.Draw(hole)
        for (x0, y0, x1, y1) in rects:
            sd.rounded_rectangle((x0 + 10, y0 + 10, x1 - 10, y1 + 6), 20, fill=(96, 80, 190, 55))
            hd.rounded_rectangle((x0, y0, x1, y1), 20, fill=255)
        shadow = shadow.filter(ImageFilter.GaussianBlur(9))
        shadow.putalpha(ImageChops.multiply(shadow.getchannel("A"), ImageChops.invert(hole)))
        base.alpha_composite(shadow)

        hb = rounded_sprite(gw, head_h, 16, (255, 255, 255, 130), (255, 255, 255, 215), 1)
        d = ImageDraw.Draw(hb, "RGBA")
        hb.alpha_composite(rounded_sprite(8, 8, 4, PINK + (255,)), (18, head_h // 2 - 4))
        draw_text(d, (34, head_h // 2), "PROCESSING OUTPUT", get_font(17, True), ink, "lm")
        draw_text(d, (gw - 18, head_h // 2), "LIVE PREVIEW  /  RESULT GALLERY", get_font(12, False, True),
                  MUTED + (255,), "rm")
        base.alpha_composite(hb, (0, 0))

        for s, x, y in cards:
            base.alpha_composite(s, (x, y))

        self.gal = split_rgba(np.asarray(base))
        self.gal_h = gh
        self.gal_w = gw
        self.max_scroll = max(0, gh - vh)
        self.target = min(self.target, self.max_scroll)
        self.scroll = min(self.scroll, self.max_scroll)

#5
def apply_opening(binary, kernel):
    
    return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)


# GUI
class RendererOverlayMixin:
    """Renderer part 3: cards, scrolling, animated background, final frame."""

    ORBS = [  
        ((240, 190, 215), 0.18, 0.25, 0.30, 0.35, 0.0),
        ((255, 200, 170), 0.80, 0.22, 0.26, 0.28, 1.7),
        ((210, 240, 225), 0.55, 0.70, 0.30, 0.31, 3.1),
        ((250, 175, 200), 0.15, 0.80, 0.24, 0.40, 4.4),
        ((245, 215, 190), 0.88, 0.75, 0.22, 0.33, 5.5),
    ]

    def card_sprite(self, cw, ch, bw, bh, idx, total, title, img):
        accent = STAGE_COLORS[idx % len(STAGE_COLORS)]
        if "  " in title:
            num, name = title.split("  ", 1)
        else:
            num, name = f"{idx + 1:02d}", title
        s = rounded_sprite(cw, ch, 18, (255, 255, 255, 150), (255, 255, 255, 235), 1)
        d = ImageDraw.Draw(s, "RGBA")
        s.alpha_composite(rounded_sprite(28, 28, 14, accent + (255,)), (14, 12))
        draw_text(d, (28, 26), str(int(num)) if num.isdigit() else num, get_font(13, True),
                  (255, 255, 255, 255), "mm")
        draw_text(d, (52, 26), name, get_font(15, True), INK + (255,), "lm")
        draw_text(d, (cw - 16, 26), f"STAGE {idx + 1:02d}/{total:02d}", get_font(11, False, True),
                  MUTED + (255,), "rm")
        bx, by = 14, 14 + 28 + 8
        s.alpha_composite(rounded_sprite(bw, bh, 12, (247, 246, 253, 238), (255, 255, 255, 255), 1), (bx, by))
        th = to_pil(img)
        th.thumbnail((bw - 12, bh - 12), LANCZOS)
        mask = rounded_sprite(th.width, th.height, 8, (255, 255, 255, 255)).getchannel("A")
        s.paste(th, (bx + (bw - th.width) // 2, by + (bh - th.height) // 2), mask)
        s.alpha_composite(rounded_sprite(bw - 60, 3, 1, accent + (200,)), (bx + 30, by + bh + 5))
        return s

    def assemble(self):
        
        ov = {k: v.copy() for k, v in self.st.items()}
        vx0, vy0, vx1, vy1 = self.vp
        off = int(round(self.scroll))
        vh = vy1 - vy0
        ch = min(vh, self.gal_h - off)
        if ch > 0:
            for k in ov:
                ov[k][vy0:vy0 + ch, vx0:vx0 + self.gal_w] = self.gal[k][off:off + ch]
        if self.max_scroll > 0:
            thumb_h = max(40, int(vh * vh / self.gal_h))
            ty = vy0 + int((vh - thumb_h) * (self.scroll / self.max_scroll))
            self._paint(ov, vx1 - 9, vy0, vx1 - 4, vy1, (255, 255, 255), 90)
            self._paint(ov, vx1 - 9, ty, vx1 - 4, ty + thumb_h, PURPLE, 225)
        self.ov = ov

    @staticmethod
    def _paint(ov, x0, y0, x1, y1, rgb, a):
        ov["P"][y0:y1, x0:x1] = [c * a // 255 for c in rgb]
        ov["inv"][y0:y1, x0:x1] = 255 - a
        m = min(255, a * 2)
        ov["M"][y0:y1, x0:x1] = m
        ov["invM"][y0:y1, x0:x1] = 255 - m

    def scroll_by(self, delta):
        self.target = float(np.clip(self.target + delta, 0, self.max_scroll))

    def update_scroll(self):
        if abs(self.target - self.scroll) > 0.5:
            self.scroll += (self.target - self.scroll) * 0.3
            self.assemble()
        elif self.scroll != self.target:
            self.scroll = self.target
            self.assemble()

    def fallback(self, t):
        """Animated pastel background."""
        W, H = self.W, self.H
        sw, sh = max(8, W // 4), max(8, H // 4)
        small = cv2.resize(self.fb_base, (sw, sh), interpolation=cv2.INTER_AREA)
        over = small.copy()
        for col, fx, fy, fr, sp, ph in self.ORBS:
            cx = int((fx + 0.12 * np.sin(t * sp + ph)) * sw)
            cy = int((fy + 0.10 * np.cos(t * sp * 0.8 + ph)) * sh)
            cv2.circle(over, (cx, cy), int(fr * min(sw, sh)), col, -1, cv2.LINE_AA)
        over = cv2.GaussianBlur(over, (0, 0), max(6, sw * 0.045))
        small = cv2.addWeighted(small, 0.35, over, 0.65, 0)
        frame = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)
        for fx, fy, ph in self.dots:
            a = 0.5 + 0.5 * np.sin(t * 1.6 + ph)
            cv2.circle(frame, (int(fx * W), int(fy * H)), 2 + int(a * 2), (150, 205, 255), -1, cv2.LINE_AA)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def frame(self, t):
        W, H = self.W, self.H
        bg = self.fallback(t)
        small = cv2.resize(bg, (max(1, W // 8), max(1, H // 8)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 2.5)
        blur = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        ov = self.ov
        mixed = cv2.add(cv2.multiply(bg, ov["invM"], scale=1 / 255.0),
                        cv2.multiply(blur, ov["M"], scale=1 / 255.0))
        return cv2.add(cv2.multiply(mixed, ov["inv"], scale=1 / 255.0), ov["P"])

#6
def apply_closing(opening, kernel):
    
    return cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=2)


# GUI
class AppSetupMixin:
    

    BTN_H = 44

    def __init__(self, root):
        from PIL import ImageTk  
        self.ImageTk = ImageTk
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1450x920")
        root.minsize(1100, 720)
        root.configure(bg=hx(TINT_A))

        self.original_bgr = None
        self.image_path = None
        self.result_images = {}
        self.busy = False
        self.q = queue.Queue()
        self.r = Renderer()
        self.frame_ms = 40
        self.t0 = time.perf_counter()
        self.photo = None
        self.started = False
        self._cfg_job = None
        self.status_full = ""
        self.file_full = "NO IMAGE LOADED  |  Select an image to start"

        self.canvas = tk.Canvas(root, highlightthickness=0, bd=0, bg=hx(TINT_A))
        self.canvas.pack(fill="both", expand=True)
        self.bg_item = self.canvas.create_image(0, 0, anchor="nw")

        self.f_kicker = tkfont.Font(family="Segoe UI", size=10, weight="bold")
        self.f_title = tkfont.Font(family="Segoe UI", size=21, weight="bold")
        self.f_mono_b = tkfont.Font(family="Consolas", size=10, weight="bold")
        self.f_mono = tkfont.Font(family="Consolas", size=10)
        self.f_mono_s = tkfont.Font(family="Consolas", size=9)
        self.f_mono_sb = tkfont.Font(family="Consolas", size=9, weight="bold")

        c = self.canvas
        self.t_kicker = c.create_text(0, 0, text="DIGITAL IMAGE PROCESSING", font=self.f_kicker,
                                      fill=hx(PURPLE), anchor="nw")
        self.t_title = c.create_text(0, 0, text="Denoising & Morphological Segmentation", font=self.f_title,
                                     fill=hx(INK), anchor="nw")
        self.t_ws = c.create_text(0, 0, text="IMAGE ANALYSIS WORKSTATION", font=self.f_mono_b,
                                  fill=hx(MUTED), anchor="ne")
        self.t_ready = c.create_text(0, 0, text="●  SYSTEM READY", font=self.f_mono_b,
                                     fill=hx(MINT_D), anchor="ne")
        self.t_file = c.create_text(0, 0, text=self.file_full, font=self.f_mono, fill=hx(MUTED), anchor="w")
        self.t_dot = c.create_text(0, 0, text="●", font=self.f_mono_b, fill=hx(AMBER), anchor="w")
        self.t_status = c.create_text(0, 0, text="", font=self.f_mono_s, fill=hx(MUTED), anchor="w")
        self.t_pipe = c.create_text(0, 0, text="PIPELINE: 8 OUTPUT STAGES", font=self.f_mono_sb,
                                    fill=hx(PURPLE), anchor="e")

        self.build_buttons()
        self.set_status("Waiting for input image", "wait")

        c.bind("<Configure>", self.on_configure)
        root.bind_all("<MouseWheel>", self.on_wheel)
        root.bind_all("<Button-4>", lambda e: self.r.scroll_by(-90))
        root.bind_all("<Button-5>", lambda e: self.r.scroll_by(90))
        root.bind("<Up>", lambda e: self.r.scroll_by(-90))
        root.bind("<Down>", lambda e: self.r.scroll_by(90))
        root.bind("<Prior>", lambda e: self.r.scroll_by(-500))
        root.bind("<Next>", lambda e: self.r.scroll_by(500))
        root.bind("<Home>", lambda e: self.r.scroll_by(-1e9))
        root.bind("<End>", lambda e: self.r.scroll_by(1e9))
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        root.after(60, self.relayout)

    def build_buttons(self):
        specs = {
            "load": ("LOAD IMAGE", "plus", 172, "glass", PURPLE, None, self.choose_image),
            "run": ("RUN PROCESSING", "play", 202, "grad", MINT, BLUE, self.process_image),
            "open": ("OUTPUTS", "folder", 132, "glass", BLUE, None, self.open_output_folder),
        }
        self.btns = {}
        for name, (text, icon, w, kind, c1, c2, cmd) in specs.items():
            imgs = {s: self.ImageTk.PhotoImage(button_sprite(text, icon, w, self.BTN_H, kind, c1, c2, s))
                    for s in ("normal", "hover", "disabled")}
            item = self.canvas.create_image(0, 0, anchor="nw", image=imgs["normal"])
            self.btns[name] = {"imgs": imgs, "item": item, "w": w, "cmd": cmd, "enabled": True}
            self.canvas.tag_bind(item, "<Button-1>", lambda e, n=name: self.on_btn(n))
            self.canvas.tag_bind(item, "<Enter>", lambda e, n=name: self.hover(n, True))
            self.canvas.tag_bind(item, "<Leave>", lambda e, n=name: self.hover(n, False))
        self.set_btn("run", False)
        self.set_btn("open", False)

    def set_btn(self, name, enabled):
        b = self.btns[name]
        b["enabled"] = enabled
        self.canvas.itemconfigure(b["item"], image=b["imgs"]["normal" if enabled else "disabled"])

    def hover(self, name, inside):
        b = self.btns[name]
        if not b["enabled"]:
            return
        self.canvas.itemconfigure(b["item"], image=b["imgs"]["hover" if inside else "normal"])
        self.canvas.configure(cursor="hand2" if inside else "")

    def on_btn(self, name):
        b = self.btns[name]
        if b["enabled"]:
            b["cmd"]()

#7
def apply_watershed(img, closing, kernel):
    
    sure_bg = cv2.dilate(closing, kernel, iterations=3)
    dist = cv2.distanceTransform(closing, cv2.DIST_L2, 5)
    if dist.max() > 0:
        _, sure_fg = cv2.threshold(dist, 0.38 * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
    else:
        sure_fg = np.zeros_like(closing)
    unknown = cv2.subtract(sure_bg, sure_fg)
    count, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    watershed = img.copy()
    if count > 1:
        markers = cv2.watershed(watershed, markers)
        watershed[markers == -1] = (0, 0, 255)
    else:
        contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(watershed, contours, -1, (0, 0, 255), 2)
    return watershed


# GUI
class AppLayoutMixin:

    def on_configure(self, event):
        if self._cfg_job:
            self.root.after_cancel(self._cfg_job)
        self._cfg_job = self.root.after(90, self.relayout)

    def relayout(self):
        self._cfg_job = None
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        if W < 300 or H < 300:
            self.root.after(60, self.relayout)
            return
        if (W, H) != (self.r.W, self.r.H):
            self.r.resize(W, H)
            self.photo = None
        self.place_items()
        if not self.started:
            self.started = True
            self.tick()

    @staticmethod
    def fit(text, font, maxw):
        if font.measure(text) <= maxw:
            return text
        while text and font.measure(text + "…") > maxw:
            text = text[:-1]
        return text + "…"

    def place_items(self):
        r, c = self.r, self.canvas
        hx0, hy0, hx1, hy1 = r.r_header
        c.coords(self.t_kicker, hx0 + 86, hy0 + 14)
        c.coords(self.t_title, hx0 + 86, hy0 + 32)
        c.coords(self.t_ws, hx1 - 26, hy0 + 22)
        c.coords(self.t_ready, hx1 - 26, hy0 + 44)

        ax0, ay0, ax1, ay1 = r.r_action
        x = ax1 - 14
        for name in ("open", "run", "load"):
            b = self.btns[name]
            x -= b["w"]
            c.coords(b["item"], x, ay0 + (ay1 - ay0 - self.BTN_H) // 2)
            x -= 10
        c.coords(self.t_file, ax0 + 22, (ay0 + ay1) // 2)
        self._file_maxw = x - ax0 - 30
        self.refresh_file_label()

        sx0, sy0, sx1, sy1 = r.r_status
        ym = (sy0 + sy1) // 2
        c.coords(self.t_dot, sx0 + 16, ym)
        c.coords(self.t_status, sx0 + 36, ym)
        c.coords(self.t_pipe, sx1 - 18, ym)
        self._status_maxw = sx1 - sx0 - 36 - 240
        self.refresh_status_text()

    def refresh_file_label(self):
        maxw = getattr(self, "_file_maxw", 400)
        self.canvas.itemconfigure(self.t_file, text=self.fit(self.file_full, self.f_mono, maxw))

    def refresh_status_text(self):
        maxw = getattr(self, "_status_maxw", 600)
        self.canvas.itemconfigure(self.t_status, text=self.fit(self.status_full, self.f_mono_s, maxw))

    def set_status(self, text, state="wait"):
        colors = {"wait": AMBER, "ready": PURPLE, "busy": CORAL, "done": MINT_D, "error": RED}
        self.status_full = text
        self.canvas.itemconfigure(self.t_dot, fill=hx(colors[state]))
        self.refresh_status_text()
        if state == "busy":
            self.canvas.itemconfigure(self.t_ready, text="●  PROCESSING", fill=hx(CORAL))
        elif state == "error":
            self.canvas.itemconfigure(self.t_ready, text="●  ERROR", fill=hx(RED))
        else:
            self.canvas.itemconfigure(self.t_ready, text="●  SYSTEM READY", fill=hx(MINT_D))

    def tick(self):
        t_start = time.perf_counter()
        try:
            self.poll_queue()
            self.r.update_scroll()
            frame = self.r.frame(time.perf_counter() - self.t0)
            self.show(frame)
        except Exception as exc:  # keep the UI alive
            print("render error:", exc)
        elapsed = (time.perf_counter() - t_start) * 1000
        self.root.after(max(1, int(self.frame_ms - elapsed)), self.tick)

    def show(self, frame):
        img = Image.fromarray(frame)
        if self.photo is None or self.photo.width() != img.width or self.photo.height() != img.height:
            self.photo = self.ImageTk.PhotoImage(img)
            self.canvas.itemconfigure(self.bg_item, image=self.photo)
        else:
            self.photo.paste(img)


#8
def save_results(results):
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for title, result in results.items():
        filename = title.split("  ", 1)[1].lower().replace(" & ", "_").replace(" ", "_") + ".png"
        cv2.imwrite(os.path.join(OUTPUT_DIR, filename), result)


def run_pipeline(img):
    noisy = add_salt_pepper(img)                      
    denoised = apply_median(noisy)                    
    binary = make_foreground_mask(denoised)           
    kernel = np.ones((3, 3), np.uint8)

    erosion = apply_erosion(binary, kernel)           
    dilation = apply_dilation(binary, kernel)         
    opening = apply_opening(binary, kernel)           
    closing = apply_closing(opening, kernel)          
    watershed = apply_watershed(img, closing, kernel) 

    results = {
        "01  ORIGINAL IMAGE": img,
        "02  SALT & PEPPER NOISE": noisy,
        "03  MEDIAN FILTER": denoised,
        "04  EROSION": erosion,
        "05  DILATION": dilation,
        "06  OPENING": opening,
        "07  CLOSING": closing,
        "08  WATERSHED SEGMENTATION": watershed,
    }
    save_results(results)
    return results


#GUI
class AppActionsMixin:
    """App part 3: queue polling, mouse wheel, load image, run, outputs folder, close."""

    def poll_queue(self):
        while True:
            try:
                kind, payload = self.q.get_nowait()
            except queue.Empty:
                return
            if kind == "done":
                self.busy = False
                self.result_images = payload
                self.r.set_results(payload)
                self.set_btn("run", True)
                self.set_btn("open", True)
                self.set_status(f"Pipeline completed. 8 result images saved to: {OUTPUT_DIR}", "done")
            elif kind == "error":
                self.busy = False
                self.set_btn("run", True)
                self.set_status("Processing failed. Check the selected image and try again.", "error")
                messagebox.showerror("Processing error", payload)

    def on_wheel(self, event):
        if sys.platform == "darwin":
            self.r.scroll_by(-event.delta * 12)
        else:
            self.r.scroll_by(-event.delta / 120 * 90)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="Load image for processing",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not path:
            return
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            image = None
        if image is None:
            messagebox.showerror("Image load error", "The selected file could not be read.")
            return
        self.image_path = path
        self.original_bgr = image
        self.file_full = f"INPUT: {os.path.basename(path)}  |  {image.shape[1]} × {image.shape[0]} px"
        self.canvas.itemconfigure(self.t_file, fill=hx(INK))
        self.refresh_file_label()
        self.set_btn("run", True)
        self.set_status("Image loaded successfully. Ready to execute processing pipeline.", "ready")

    def process_image(self):
        if self.original_bgr is None or self.busy:
            return
        self.busy = True
        self.set_btn("run", False)
        self.set_status("Running pipeline...", "busy")
        img = self.original_bgr.copy()

        def work():
            try:
                self.q.put(("done", run_pipeline(img)))
            except Exception as exc:
                self.q.put(("error", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def open_output_folder(self):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(OUTPUT_DIR)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", OUTPUT_DIR])
            else:
                subprocess.Popen(["xdg-open", OUTPUT_DIR])
        except Exception:
            messagebox.showinfo("Outputs folder", OUTPUT_DIR)

    def on_close(self):
        self.root.destroy()


class Renderer(RendererLayoutMixin, RendererGalleryMixin, RendererOverlayMixin):
    """Everything visual except Tk widgets: animated background, glass panels, gallery."""


class ImageProcessingApp(AppSetupMixin, AppLayoutMixin, AppActionsMixin):
    """The window."""


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageProcessingApp(root)
    root.mainloop()
