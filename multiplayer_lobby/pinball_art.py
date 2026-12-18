"""
The pinball tables' art, made with numpy and Pillow (no Blender needed), one table's look at a time
(pinball_layout.THEMES: Neon Nights, Star Voyager, Hot Rod):

    arcade_pinball_<n>.jpg        its playfield (1024 x 2048): from LEFT to OUTER across, from FOOT to
                                  LENGTH up, painted round where the game lights its inserts (a ring round
                                  each), the labels by them (2X to 5X, LOCK, JACKPOT, EXTRA BALL), the
                                  table's name between the slingshots
    arcade_pinball_<n>_cab.jpg    its cabinet (1024 x 1536): the backglass, the score panel under it (the
                                  game lights the score's digits in its windows), the sides, the front with
                                  its coin door, the apron (PINBALL_CAB says where each lies)

n is 1 to 3. arcade_art.py's write_all writes them with the arcade's other textures; arcade_room.py's
pinball lays them on.

    python pinball_art.py [out_dir]
"""

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arcade_art as ART  # noqa: E402
import pinball_layout as PL  # noqa: E402

OUT = os.path.join(HERE, "textures")

# the playfield's picture: pixels a metre as it is drawn (then made 1024 x 2048)
FIELD_PPM = 1800
FIELD_SIZE = (1024, 2048)
# where each part of a cabinet lies on its art (1024 x 1536), in pixels: x, y, width, height from the top left
PINBALL_CAB = {
    "BACKGLASS": (0, 0, 1024, 880),     # the backglass, over the score (0.63 x 0.55 m)
    "SCORE": (0, 880, 1024, 180),       # the score panel (0.63 x 0.17 m): the digits' windows
    "SIDE": (0, 1060, 1024, 280),       # a side of the cabinet (1.48 x 0.42 m)
    "FRONT": (0, 1340, 512, 196),       # its front, the coin door (0.67 x 0.37 m)
    "APRON": (512, 1340, 512, 196),     # the apron over the drain (0.48 x 0.2 m)
}
CAB_SIZE = (1024, 1536)
# what each part covers, in metres (across, up): the art is drawn that shape, then fitted to its region
CAB_PARTS = {"BACKGLASS": (0.631, 0.55), "SCORE": (0.631, 0.17), "SIDE": (1.475, 0.42), "FRONT": (0.671, 0.37),
             "APRON": (0.476, 0.20)}
# the backglass's and the score panel's place on the backbox's face (heights over the mark; across from
# CAB_LEFT + FACE_IN to CAB_RIGHT - FACE_IN)
FACE_IN = 0.02
SCORE_Y0, SCORE_Y1, GLASS_Y1 = 0.22, 0.39, 0.94


def col(c, k=1.0):
    return np.array(c[:3], float) / 255 * k


def mix(a, b, t):
    t = np.asarray(t, float)
    if t.ndim:
        t = t[..., None]
    return np.array(a, float) * (1 - t) + np.array(b, float) * t


class Canvas:
    """A picture being painted (floats 0..1), its shapes soft-edged (a pixel's width)."""

    def __init__(self, w, h, base=(0, 0, 0)):
        self.w, self.h = w, h
        self.img = np.zeros((h, w, 3))
        self.img[:] = col(base)

    def window(self, x0, y0, x1, y1):
        x0, y0 = max(0, int(math.floor(x0))), max(0, int(math.floor(y0)))
        x1, y1 = min(self.w, int(math.ceil(x1)) + 1), min(self.h, int(math.ceil(y1)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(float)
        return (slice(y0, y1), slice(x0, x1)), xx + 0.5, yy + 0.5

    def lay(self, sl, cover, c, a=1.0):
        reg = self.img[sl]
        m = (np.clip(cover, 0, 1) * a)[..., None]
        reg[:] = reg * (1 - m) + col(c) * m

    def glow_at(self, sl, cover, c, k=1.0):
        reg = self.img[sl]
        reg += np.clip(cover, 0, None)[..., None] * col(c) * k
        np.clip(reg, 0, 1, out=reg)

    def disc(self, cx, cy, r, c, a=1.0, glow=0.0):
        pad = r * (3 if glow else 1) + 2
        win = self.window(cx - pad, cy - pad, cx + pad, cy + pad)
        if win is None:
            return
        sl, xx, yy = win
        d = np.hypot(xx - cx, yy - cy)
        if glow:
            self.glow_at(sl, np.exp(-((d / (r * 1.6)) ** 2)) * glow, c)
        self.lay(sl, 0.5 - (d - r), c, a)

    def ring(self, cx, cy, r, width, c, a=1.0, glow=0.0):
        pad = r + width + (r if glow else 0) + 2
        win = self.window(cx - pad, cy - pad, cx + pad, cy + pad)
        if win is None:
            return
        sl, xx, yy = win
        d = np.abs(np.hypot(xx - cx, yy - cy) - r) - width / 2
        if glow:
            self.glow_at(sl, np.exp(-((np.maximum(d, 0) / (width * 2.5)) ** 2)) * glow, c)
        self.lay(sl, 0.5 - d, c, a)

    def capsule(self, ax, ay, bx, by, r, c, a=1.0, glow=0.0):
        pad = r * (4 if glow else 1) + 2
        win = self.window(min(ax, bx) - pad, min(ay, by) - pad, max(ax, bx) + pad, max(ay, by) + pad)
        if win is None:
            return
        sl, xx, yy = win
        dx, dy = bx - ax, by - ay
        ll = max(1e-9, dx * dx + dy * dy)
        t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / ll, 0, 1)
        d = np.hypot(xx - (ax + t * dx), yy - (ay + t * dy)) - r
        if glow:
            self.glow_at(sl, np.exp(-((np.maximum(d, 0) / (r * 3 + 2)) ** 2)) * glow, c)
        self.lay(sl, 0.5 - d, c, a)

    def polygon(self, pts, c, a=1.0, glow=0.0):
        """A filled polygon (pixel points), drawn four times larger and brought down for its edges."""
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = 3 + (20 if glow else 0)
        x0, y0 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
        x1, y1 = min(self.w, int(max(xs)) + pad + 1), min(self.h, int(max(ys)) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            return
        k = 4
        m = Image.new("L", ((x1 - x0) * k, (y1 - y0) * k), 0)
        ImageDraw.Draw(m).polygon([((x - x0) * k, (y - y0) * k) for x, y in pts], fill=255)
        m = m.resize((x1 - x0, y1 - y0), Image.LANCZOS)
        cover = np.asarray(m, float) / 255
        sl = (slice(y0, y1), slice(x0, x1))
        if glow:
            g = np.asarray(m.filter(ImageFilter.GaussianBlur(8)), float) / 255
            self.glow_at(sl, g * glow, c)
        self.lay(sl, cover, c, a)

    def text(self, s, cx, cy, height, c, glow=0.6, turn=0, shade=True):
        """Lettering in the arcade's pixel font, centred on (cx, cy), height pixels tall (turn: a quarter turn
        anticlockwise, read upward), a dark shadow under it and a glow round it."""
        m = ART.text_mask(s, 1, 1).astype(float)
        if turn:
            m = np.rot90(m)
        scale = height / (m.shape[1] if turn else m.shape[0])
        h, w = max(1, int(round(m.shape[0] * scale))), max(1, int(round(m.shape[1] * scale)))
        big = Image.fromarray((m * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)
        cover = np.asarray(big, float) / 255
        x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        pad = int(height * 0.6) + 2
        X0, Y0 = max(0, x0 - pad), max(0, y0 - pad)
        X1, Y1 = min(self.w, x0 + w + pad), min(self.h, y0 + h + pad)
        if X1 <= X0 or Y1 <= Y0:
            return
        layer = np.zeros((Y1 - Y0, X1 - X0))
        ys, xs = max(0, y0 - Y0), max(0, x0 - X0)
        sub = cover[max(0, Y0 - y0):max(0, Y0 - y0) + layer.shape[0] - ys, max(0, X0 - x0):max(0, X0 - x0) + layer.shape[1] - xs]
        layer[ys:ys + sub.shape[0], xs:xs + sub.shape[1]] = sub
        sl = (slice(Y0, Y1), slice(X0, X1))
        img8 = Image.fromarray((layer * 255).astype(np.uint8))
        if shade:
            sh = np.asarray(img8.filter(ImageFilter.GaussianBlur(max(1, height * 0.08))), float) / 255
            self.lay(sl, np.clip(sh * 1.6, 0, 1), (0, 0, 0), 0.75)
        if glow:
            g = np.asarray(img8.filter(ImageFilter.GaussianBlur(max(1.5, height * 0.18))), float) / 255
            self.glow_at(sl, g * glow * 1.4, c)
        light = tuple(min(255, int(v * 0.45 + 255 * 0.55)) for v in c)
        self.lay(sl, layer, light)

    def stars(self, r, n, size, cols, x0=0, y0=0, w=None, h=None, glow=0.0):
        sub = self.img[y0:y0 + (h or self.h - y0), x0:x0 + (w or self.w - x0)]
        ART._stars(sub, r, n, size, cols, glow=glow)

    def noise(self, k, seed, cells=24):
        self.img += (ART.noise(self.h, self.w, cells, seed) - 0.5)[..., None] * k
        np.clip(self.img, 0, 1, out=self.img)

    def done(self, size=None):
        out = Image.fromarray(ART.to8(self.img))
        return out.resize(size, Image.LANCZOS) if size else out


# ------------------------------------------------------------------ the playfield

def field_px(u, w):
    """The playfield's point (u, w) on its picture as drawn (pixels from the top left)."""
    return (u - PL.LEFT) * FIELD_PPM, (PL.LENGTH - w) * FIELD_PPM


def playfield(n, seed=60):
    """Table n's playfield (0, 1, 2: pinball_layout.THEMES)."""
    title, main, second = PL.THEMES[n]
    r = ART.rng(seed + n)
    W, H = int(round((PL.OUTER - PL.LEFT) * FIELD_PPM)), int(round((PL.LENGTH - PL.FOOT) * FIELD_PPM))
    cv = Canvas(W, H)
    M = FIELD_PPM
    P = field_px
    yy = np.linspace(0, 1, H)[:, None, None]
    xx = np.linspace(0, 1, W)[None, :, None]
    # the ground: each table its own
    if n == 0:
        # Neon Nights: a violet dusk, a striped sun going down behind the bumpers, a grid running to it
        cv.img[:] = (col((34, 6, 60)) * (1 - yy) + col((10, 2, 26)) * yy)
        sx, sy = P(-0.03, 0.70)
        rad = 0.17 * M
        win = cv.window(sx - rad * 1.8, sy - rad * 1.8, sx + rad * 1.8, sy + rad * 1.8)
        sl, X, Y = win
        d = np.hypot(X - sx, Y - sy)
        t = np.clip((Y - (sy - rad)) / (2 * rad), 0, 1)
        sun = mix((255, 214, 80), (255, 50, 160), t) / 255
        band = ((Y - sy) > -rad * 0.1) & ((((Y - sy) / (rad * 0.11)) % 2) < 0.75 + (Y - sy) / rad * 0.5)
        cover = np.clip(0.5 - (d - rad), 0, 1) * (~band)
        reg = cv.img[sl]
        reg[:] = reg * (1 - cover[..., None] * 0.8) + sun * cover[..., None] * 0.8
        cv.glow_at(sl, np.exp(-((np.maximum(d - rad, 0) / (rad * 0.3)) ** 2)) * 0.3 * (d > rad - 1), (255, 60, 170))
        # the grid: lines to the horizon under the sun
        hy = P(0, 0.60)[1]
        pil = Image.fromarray(ART.to8(cv.img))
        dr = ImageDraw.Draw(pil)
        for k in range(-9, 10):
            dr.line([(sx + k * 18, hy), (sx + k * 150, H)], fill=(170, 40, 200), width=2)
        for k in range(1, 16):
            y = hy + (H - hy) * (k / 15) ** 2.2
            dr.line([(0, y), (W, y)], fill=(150, 30, 190), width=2)
        cv.img = np.asarray(pil, float) / 255
        cv.img[:int(hy)] = np.maximum(cv.img[:int(hy)], 0)
        cv.stars(r, 60, 2.5, [(255, 255, 255), (255, 120, 220)], h=int(hy) - 20)
        # palm silhouettes either side of the horizon
        for px, k in ((P(-0.19, 0.60)[0], 1), (P(0.19, 0.60)[0], -1)):
            cv.capsule(px, hy, px + k * 14, hy - 0.11 * M, 5, (12, 2, 22))
            for a in range(6):
                ang = math.radians(-160 + a * 30 + (20 if k < 0 else 0))
                tx, ty = px + k * 14, hy - 0.11 * M
                cv.capsule(tx, ty, tx + math.cos(ang) * 0.05 * M, ty + math.sin(ang) * 0.035 * M + 12, 4,
                           (12, 2, 22))
    elif n == 1:
        # Star Voyager: deep space, a nebula, a ringed planet, a comet
        cv.img[:] = (col((4, 8, 30)) * (1 - yy) + col((2, 3, 14)) * yy)
        neb = ART.noise(H, W, 6, seed + 11, octaves=4)
        neb2 = ART.noise(H, W, 9, seed + 12, octaves=4)
        cv.img += np.clip(neb - 0.45, 0, 1)[..., None] * col((40, 120, 255)) * 1.1
        cv.img += np.clip(neb2 - 0.55, 0, 1)[..., None] * col((150, 60, 255)) * 1.2
        np.clip(cv.img, 0, 1, out=cv.img)
        cv.stars(r, 260, 2.2, [(255, 255, 255), (160, 230, 255), (255, 240, 200)], glow=0.2)
        px, py = P(0.13, 0.80)
        rad = 0.065 * M
        win = cv.window(px - rad * 2.4, py - rad * 2.4, px + rad * 2.4, py + rad * 2.4)
        sl, X, Y = win
        d = np.hypot(X - px, Y - py)
        lit = np.clip(1 - np.hypot(X - px + rad * 0.45, Y - py + rad * 0.45) / (rad * 1.9), 0.12, 1)
        bands = 0.85 + 0.15 * np.sin((Y - py) / rad * 9)
        body = mix((60, 200, 255), (40, 60, 200), np.clip((Y - py) / rad * 0.5 + 0.5, 0, 1)) / 255
        cover = np.clip(0.5 - (d - rad), 0, 1)
        reg = cv.img[sl]
        reg[:] = reg * (1 - cover[..., None]) + body * (lit * bands)[..., None] * cover[..., None]
        # its ring, tilted
        rx, ry = (X - px) / (rad * 2.1), (Y - py) / (rad * 0.55)
        rd_ = np.hypot(rx * math.cos(0.3) + ry * math.sin(0.3) * 0.26, -rx * math.sin(0.3) * 3.8 + ry * math.cos(0.3))
        ringc = np.clip(1 - np.abs(rd_ - 0.82) / 0.12, 0, 1) * ((Y > py - rad * 0.15) | (d > rad))
        reg[:] = reg * (1 - ringc[..., None] * 0.85) + col((200, 230, 255)) * ringc[..., None] * 0.85
        # a moon, and a comet across the middle
        cv.disc(*P(-0.17, 0.95), 0.018 * M, (200, 200, 220))
        cv.disc(*P(-0.165, 0.953), 0.016 * M, (40, 50, 90), 0.5)
        ax, ay = P(-0.20, 0.40)
        bx, by = P(-0.05, 0.47)
        for k in range(24):
            t = k / 23
            cv.disc(ax + (bx - ax) * t, ay + (by - ay) * t, 2 + 9 * t, (120, 240, 255), 0.08 + 0.25 * t)
        cv.disc(bx, by, 11, (230, 255, 255), glow=1.2)
    else:
        # Hot Rod: dark red to black, flames licking up from the flippers, a checkered band across
        cv.img[:] = (col((22, 6, 4)) * (1 - yy) + col((56, 10, 4)) * yy)
        fl = ART.noise(H, W, 10, seed + 21, octaves=4)
        height = np.clip(1 - yy[..., 0] / 1.0, 0, 1)
        flame = np.clip((yy[..., 0] - 0.58) * 2.0 + (fl - 0.5) * 1.4, 0, 1) * 0.8
        f3 = flame[..., None]
        cv.img = cv.img * (1 - f3) + (col((255, 70, 10)) * (1 - f3) + col((255, 200, 40)) * f3) * f3
        np.clip(cv.img, 0, 1, out=cv.img)
        del height
        # flame tongues up the sides
        for k in range(9):
            u0 = PL.LEFT + 0.03 + k * 0.058
            x0, y0 = P(u0, 0.08)
            pts = [(x0 - 22, y0), (x0 + 22, y0), (x0 + 30 + r.random() * 20, y0 - 0.18 * M * (0.6 + r.random() * 0.5)),
                   (x0 + 4, y0 - 0.10 * M), (x0 - 10, y0 - 0.26 * M * (0.6 + r.random() * 0.5))]
            cv.polygon(pts, (255, 120, 20), 0.55, glow=0.25)
        # the checkered band
        cy0, cy1 = P(0, 0.635)[1], P(0, 0.605)[1]
        sq = (cy1 - cy0) / 2
        for i in range(int(W / sq) + 1):
            for j in range(2):
                if (i + j) % 2 == 0:
                    cv.img[int(cy0 + j * sq):int(cy0 + (j + 1) * sq), int(i * sq):int((i + 1) * sq)] = 0.92
                else:
                    cv.img[int(cy0 + j * sq):int(cy0 + (j + 1) * sq), int(i * sq):int((i + 1) * sq)] = 0.05
    cv.noise(0.03, seed + n)

    # the shooter lane: darker, a long arrow up it, SKILL SHOT up it
    x0, _ = P(PL.LANE_WALL_U, 0)
    cv.img[:, int(x0):] = cv.img[:, int(x0):] * 0.35 + col((10, 10, 14)) * 0.65
    lx = P(PL.SHOOTER_U, 0)[0]
    cv.text("SKILL SHOT", lx, P(0, 0.52)[1], 0.022 * M, main, glow=0.5, turn=1)
    cv.polygon([(lx, P(0, 0.74)[1]), (lx - 0.012 * M, P(0, 0.70)[1]), (lx + 0.012 * M, P(0, 0.70)[1])], main, glow=0.4)
    # the top lanes: a stripe down each, between the guides
    for i in range(3):
        a, b = PL.LANE_GUIDES[i] + 0.006, PL.LANE_GUIDES[i + 1] - 0.006
        xa, ya = P(a, PL.LANE_W1 + 0.04)
        xb, yb = P(b, 0.86)
        cv.img[int(ya):int(yb), int(xa):int(xb)] = cv.img[int(ya):int(yb), int(xa):int(xb)] * 0.45
        mx = (xa + xb) / 2
        cv.polygon([(mx, P(0, 0.915)[1]), (mx - 9, P(0, 0.928)[1]), (mx + 9, P(0, 0.928)[1])], second, 0.9)
    # round the bumpers: a burst of light each (their bodies stand on it)
    for bu, bw in PL.BUMPERS:
        x, y = P(bu, bw)
        cv.disc(x, y, PL.BUMPER_R * M * 1.25, second, 0.35, glow=0.7)
        for k in range(12):
            a = 2 * math.pi * k / 12
            cv.capsule(x + math.cos(a) * 0.036 * M, y + math.sin(a) * 0.036 * M, x + math.cos(a) * 0.05 * M,
                       y + math.sin(a) * 0.05 * M, 2.5, main, 0.8)
    # the saucer's ring of light
    sx, sy = P(PL.SAUCER_U, PL.SAUCER_W)
    cv.disc(sx, sy, 0.028 * M, main, 0.25, glow=0.8)
    # the inserts: a dark well with a ring round each (the game lights the insert over it), the labels by them
    def insert(u, w, c=None, k=1.0):
        x, y = P(u, w)
        rr = PL.INSERT_R * k * M
        cv.disc(x, y, rr + 6, (0, 0, 0), 0.55)
        cv.ring(x, y, rr + 3, 2.2, c or main, 0.95, glow=0.35)
        cv.disc(x, y, rr, (20, 16, 24))
    for u, w in PL.LANE_LIGHTS:
        insert(u, w)
    for i, (u, w) in enumerate(PL.MULT_LIGHTS):
        insert(u, w)
        cv.text(f"{i + 2}X", *P(u, w - 0.024), 0.012 * M, (255, 255, 255), glow=0.4)
    for u, w in PL.TARGET_LIGHTS + PL.STANDUP_LIGHTS:
        insert(u, w, k=0.8)
    insert(*PL.JACKPOT_LIGHT, k=1.5, c=(255, 230, 80))
    insert(*PL.EXTRA_LIGHT, k=0.9, c=(90, 255, 140))
    insert(*PL.LOCK_LIGHT, k=1.0)
    insert(*PL.AGAIN_LIGHT, k=1.1, c=(255, 255, 255))
    for u, w in PL.LOW_LIGHTS:
        insert(u, w, k=0.8, c=second)
    cv.text("JACKPOT", *P(PL.JACKPOT_LIGHT[0], PL.JACKPOT_LIGHT[1] - 0.030), 0.011 * M, (255, 230, 80))
    cv.text("EXTRA", *P(PL.EXTRA_LIGHT[0] + 0.008, PL.EXTRA_LIGHT[1] - 0.022), 0.009 * M, (90, 255, 140))
    cv.text("BALL", *P(PL.EXTRA_LIGHT[0] + 0.008, PL.EXTRA_LIGHT[1] - 0.034), 0.009 * M, (90, 255, 140))
    cv.text("LOCK", *P(PL.LOCK_LIGHT[0] - 0.042, PL.LOCK_LIGHT[1] + 0.004), 0.010 * M, main)
    cv.text("LITE", *P(PL.TARGET_LIGHTS[1][0] + 0.045, PL.TARGET_LIGHTS[1][1] + 0.008), 0.009 * M, main)
    cv.text("LOCK", *P(PL.TARGET_LIGHTS[1][0] + 0.045, PL.TARGET_LIGHTS[1][1] - 0.006), 0.009 * M, main)
    # the table's name, large between the slingshots
    words = title.upper().split()
    for i, word in enumerate(words):
        cv.text(word, *P(0, 0.305 - i * 0.052), 0.040 * M if len(word) <= 4 else 0.034 * M, main, glow=0.9)
    cv.text("5 TOKENS - 3 BALLS", *P(0, 0.180), 0.008 * M, (255, 255, 255), glow=0.2)
    # outside the arch: the cabinet's dark (covered by its corners)
    ax, ay = P(PL.ARCH_U, PL.ARCH_W)
    Y, X = np.mgrid[0:int(ay) + 1, 0:W]
    outside = np.hypot(X - ax, Y - ay) > PL.ARCH_R * M + 4
    cv.img[:int(ay) + 1][outside] = 0.03
    # under the apron: dark
    cv.img[int(P(0, 0.04)[1]):] *= 0.25
    return cv.done(FIELD_SIZE)


# ------------------------------------------------------------------ the cabinet

def _part(name):
    """A canvas the shape of a part (pixels as its region has across), and the region."""
    x, y, w, h = PINBALL_CAB[name]
    mw, mh = CAB_PARTS[name]
    return Canvas(w, int(round(w * mh / mw))), (x, y, w, h)


def backglass(n, seed=70):
    title, main, second = PL.THEMES[n]
    r = ART.rng(seed + n)
    cv, _ = _part("BACKGLASS")
    W, H = cv.w, cv.h
    yy = np.linspace(0, 1, H)[:, None, None]
    if n == 0:
        cv.img[:] = col((40, 6, 70)) * (1 - yy) + col((255, 70, 150)) * yy * 0.9
        cx, cy, rad = W / 2, H * 0.66, W * 0.24
        win = cv.window(cx - rad, cy - rad, cx + rad, cy + rad)
        sl, X, Y = win
        d = np.hypot(X - cx, Y - cy)
        band = ((Y - cy) > 0) & ((((Y - cy) / 16) % 2) > 1.2 - (Y - cy) / rad)
        cover = np.clip(0.5 - (d - rad), 0, 1) * (~band)
        sun = mix((255, 225, 90), (255, 60, 150), np.clip((Y - (cy - rad)) / (2 * rad), 0, 1)) / 255
        cv.img[sl] = cv.img[sl] * (1 - cover[..., None]) + sun * cover[..., None]
        hy = int(H * 0.80)
        cv.img[hy:] = col((20, 2, 40))
        pil = Image.fromarray(ART.to8(cv.img))
        dr = ImageDraw.Draw(pil)
        for k in range(-14, 15):
            dr.line([(W / 2 + k * 30, hy), (W / 2 + k * 160, H)], fill=(0, 226, 255), width=2)
        for k in range(1, 8):
            y = hy + (H - hy) * (k / 7) ** 2
            dr.line([(0, y), (W, y)], fill=(0, 226, 255), width=2)
        cv.img = np.asarray(pil, float) / 255
        # a skyline on the horizon
        x = 0
        while x < W:
            bw_ = 30 + r.random() * 50
            bh = 30 + r.random() * 110
            if abs(x + bw_ / 2 - W / 2) > rad * 0.8:
                cv.img[int(hy - bh):hy, int(x):int(x + bw_)] = col((14, 2, 26))
                for wy in range(int(hy - bh + 8), hy - 6, 14):
                    for wx in range(int(x + 6), int(x + bw_ - 6), 12):
                        if r.random() < 0.35:
                            cv.img[wy:wy + 5, wx:wx + 4] = col((255, 200, 90))
            x += bw_ + 4
        cv.stars(r, 40, 3.0, [(255, 255, 255), (255, 150, 230)], h=int(H * 0.5))
    elif n == 1:
        cv.img[:] = col((6, 10, 40)) * (1 - yy) + col((2, 2, 12)) * yy
        neb = ART.noise(H, W, 5, seed + 31, octaves=4)
        cv.img += np.clip(neb - 0.45, 0, 1)[..., None] * col((60, 120, 255)) * 1.3
        np.clip(cv.img, 0, 1, out=cv.img)
        cv.stars(r, 140, 2.6, [(255, 255, 255), (150, 230, 255)], glow=0.25)
        # a big planet low on the right, a rocket climbing on the left
        px, py, rad = W * 0.78, H * 0.92, W * 0.33
        win = cv.window(px - rad, py - rad, px + rad, py + rad)
        sl, X, Y = win
        d = np.hypot(X - px, Y - py)
        lit = np.clip(1 - np.hypot(X - px + rad * 0.5, Y - py + rad * 0.6) / (rad * 1.8), 0.1, 1)
        body = mix((60, 230, 255), (30, 50, 170), np.clip((Y - (py - rad)) / (2 * rad), 0, 1)) / 255
        cover = np.clip(0.5 - (d - rad), 0, 1)
        cv.img[sl] = cv.img[sl] * (1 - cover[..., None]) + body * lit[..., None] * cover[..., None]
        rx, ry = W * 0.3, H * 0.62
        cv.polygon([(rx, ry - 150), (rx - 34, ry - 70), (rx - 34, ry + 60), (rx + 34, ry + 60), (rx + 34, ry - 70)],
                   (235, 240, 250))
        cv.polygon([(rx - 34, ry + 10), (rx - 70, ry + 75), (rx - 34, ry + 60)], (255, 70, 90))
        cv.polygon([(rx + 34, ry + 10), (rx + 70, ry + 75), (rx + 34, ry + 60)], (255, 70, 90))
        cv.disc(rx, ry - 40, 16, (60, 200, 255))
        cv.ring(rx, ry - 40, 16, 4, (120, 130, 150))
        cv.polygon([(rx - 22, ry + 62), (rx + 22, ry + 62), (rx, ry + 190)], (255, 180, 60), glow=1.2)
        cv.polygon([(rx - 12, ry + 62), (rx + 12, ry + 62), (rx, ry + 130)], (255, 255, 200))
    else:
        cv.img[:] = col((20, 4, 2)) * (1 - yy) + col((120, 20, 4)) * yy
        fl = ART.noise(H, W, 8, seed + 41, octaves=4)
        flame = np.clip((yy[..., 0] - 0.45) * 2.4 + (fl - 0.5) * 1.6, 0, 1)[..., None]
        cv.img = cv.img * (1 - flame) + (col((255, 80, 10)) * (1 - flame) + col((255, 220, 60)) * flame) * flame
        np.clip(cv.img, 0, 1, out=cv.img)
        # a checkered flag, waving, top left and right
        for side in (-1, 1):
            for i in range(8):
                for j in range(5):
                    x = W / 2 + side * (W * 0.22 + i * 22) + math.sin(i * 0.8) * 6
                    y = H * 0.50 + j * 22 + math.sin(i * 0.9) * 10
                    c = (240, 240, 240) if (i + j) % 2 == 0 else (10, 10, 10)
                    cv.polygon([(x, y), (x + 22 * side, y + 3), (x + 22 * side, y + 25), (x, y + 22)], c)
        # speed lines
        for k in range(10):
            y = H * (0.78 + k * 0.02)
            cv.capsule(W * 0.1 + k * 20, y, W * 0.9 - k * 20, y, 2, (255, 230, 120), 0.5)
    # the name, large across the top, in neon
    words = title.upper().split()
    if len(words) == 1:
        cv.text(words[0], W / 2, H * 0.2, H * 0.17, main, glow=1.4)
    else:
        cv.text(words[0], W / 2, H * 0.14, H * 0.12, main, glow=1.4)
        cv.text(words[1], W / 2, H * 0.30, H * 0.14, second if n != 0 else (0, 226, 255), glow=1.4)
    # bulbs round its edge
    pts = [(x, 14) for x in np.linspace(24, W - 24, 22)] + [(x, H - 14) for x in np.linspace(24, W - 24, 22)]
    pts += [(14, y) for y in np.linspace(40, H - 40, 16)] + [(W - 14, y) for y in np.linspace(40, H - 40, 16)]
    ART._bulbs(cv.img, pts, 6, [ART.YELLOW, (255, 255, 255)])
    return cv


def score_panel(n):
    """The panel the score is lit on: dark, its digits' windows (a faint 8 in each, as an old display has), SCORE
    and BALL over them."""
    title, main, second = PL.THEMES[n]
    cv, _ = _part("SCORE")
    W, H = cv.w, cv.h
    cv.img[:] = col((18, 16, 22))
    cv.img[6:H - 6, 6:W - 6] = col((6, 5, 8))
    k = W / CAB_PARTS["SCORE"][0]
    face0 = PL.CAB_LEFT + FACE_IN

    def x_of(u):
        return (u - face0) * k

    cy = H - (PL.SCORE_RISE - SCORE_Y0) * k
    dh, dw = PL.DIGIT_H * k, PL.DIGIT_W * k
    # the windows
    xa, xb = x_of(PL.SCORE_U0) - dw, x_of(PL.SCORE_U0 + (PL.SCORE_DIGITS - 1) * PL.DIGIT_STEP) + dw
    cv.img[int(cy - dh * 0.75):int(cy + dh * 0.75), int(xa):int(xb)] = col((2, 1, 3))
    bx = x_of(PL.BALL_DIGIT_U)
    cv.img[int(cy - dh * 0.75):int(cy + dh * 0.75), int(bx - dw):int(bx + dw)] = col((2, 1, 3))
    # a faint 8 in each (unlit segments)
    ghost = tuple(int(v * 0.10) for v in main)
    for i in range(PL.SCORE_DIGITS + 1):
        x = x_of(PL.SCORE_U0 + i * PL.DIGIT_STEP) if i < PL.SCORE_DIGITS else bx
        for sx, sy, up in ((0, 0.5, 0), (0, 0, 0), (0, -0.5, 0), (-0.5, 0.25, 1), (0.5, 0.25, 1), (-0.5, -0.25, 1),
                           (0.5, -0.25, 1)):
            px, py = x + sx * dw, cy - sy * dh
            if up:
                cv.capsule(px, py - dh * 0.21, px, py + dh * 0.21, 3, ghost)
            else:
                cv.capsule(px - dw * 0.4, py, px + dw * 0.4, py, 3, ghost)
    cv.text("SCORE", (xa + xb) / 2, cy - dh * 0.75 - 12, 14, main, glow=0.4, shade=False)
    cv.text("BALL", bx, cy - dh * 0.75 - 12, 14, main, glow=0.4, shade=False)
    # chrome edges
    cv.img[:3] = cv.img[-3:] = 0.7
    return cv


def side_art(n, seed=80):
    """A side of the cabinet: the table's colours, the name along it, its own pattern."""
    title, main, second = PL.THEMES[n]
    r = ART.rng(seed + n)
    cv, _ = _part("SIDE")
    W, H = cv.w, cv.h
    yy = np.linspace(0, 1, H)[:, None, None]
    cv.img[:] = col((12, 8, 18)) * (1 - yy) + col(second, 0.35) * yy
    pil = Image.fromarray(ART.to8(cv.img))
    dr = ImageDraw.Draw(pil)
    if n == 0:
        for k in range(4):
            dr.line([(0, H * (0.55 + k * 0.1)), (W, H * (0.35 + k * 0.1))], fill=main if k % 2 == 0 else (0, 226, 255),
                    width=6)
    elif n == 1:
        pass
    else:
        for k in range(14):
            x = k * W / 13
            dr.polygon([(x - 30, H), (x + 30, H), (x + 10 + r.random() * 20, H * (0.25 + r.random() * 0.3))],
                       fill=(255, 120 + int(r.random() * 80), 20))
    cv.img = np.asarray(pil, float) / 255
    if n == 1:
        cv.stars(r, 80, 3.0, [(255, 255, 255), main], glow=0.2)
    cv.text(title.upper(), W * 0.42, H * 0.42, H * 0.26, main, glow=1.0)
    # (the edge along its top and its foot: chrome-ish)
    cv.img[:4] = 0.75
    cv.img[-4:] = 0.4
    return cv


def front_art(n):
    """The cabinet's front: dark, the coin door in the middle (two lit slots, 5 TOKENS A GAME), the name small."""
    title, main, second = PL.THEMES[n]
    cv, _ = _part("FRONT")
    W, H = cv.w, cv.h
    cv.img[:] = col((14, 10, 20))
    k = W / CAB_PARTS["FRONT"][0]
    dw, dh = 0.24 * k, 0.24 * k
    x0, y0 = W / 2 - dw / 2, H * 0.14
    cv.img[int(y0):int(y0 + dh), int(x0):int(x0 + dw)] = col((70, 70, 80))
    cv.img[int(y0 + 4):int(y0 + dh - 4), int(x0 + 4):int(x0 + dw - 4)] = col((36, 36, 44))
    for sx in (0.3, 0.7):
        x = x0 + dw * sx
        cv.capsule(x, y0 + dh * 0.22, x, y0 + dh * 0.40, 4, (255, 150, 40), glow=1.0)
    cv.text("5 TOKENS", W / 2, y0 + dh * 0.62, 10, (255, 230, 90), glow=0.5, shade=False)
    cv.text("A GAME", W / 2, y0 + dh * 0.78, 8, (255, 255, 255), glow=0.3, shade=False)
    cv.img[int(H - 6):] = col(main, 0.9)
    return cv


def apron_art(n):
    """The apron over the drain: the name, and the game's two cards - how it plays, and what it pays."""
    title, main, second = PL.THEMES[n]
    cv, _ = _part("APRON")
    W, H = cv.w, cv.h
    cv.img[:] = col((20, 18, 26))
    cv.img[:5] = col(main)
    for x0 in (0.05, 0.62):
        a, b = int(W * x0), int(W * (x0 + 0.33))
        cv.img[int(H * 0.18):int(H * 0.86), a:b] = col((232, 230, 220))
    cv.text("LOCK A BALL", W * 0.215, H * 0.34, 8, (40, 40, 60), glow=0, shade=False)
    cv.text("FOR MULTIBALL", W * 0.215, H * 0.50, 8, (40, 40, 60), glow=0, shade=False)
    cv.text("3 BALLS", W * 0.215, H * 0.70, 8, (40, 40, 60), glow=0, shade=False)
    cv.text("1 TICKET", W * 0.785, H * 0.34, 8, (40, 40, 60), glow=0, shade=False)
    cv.text("PER 3000", W * 0.785, H * 0.50, 8, (40, 40, 60), glow=0, shade=False)
    cv.text("POINTS", W * 0.785, H * 0.70, 8, (40, 40, 60), glow=0, shade=False)
    cv.text(title.upper(), W / 2, H * 0.52, 12, main, glow=0.6, shade=False)
    return cv


def cabinet(n):
    """Table n's cabinet art: each part drawn its own shape, then fitted to its region."""
    out = Image.new("RGB", CAB_SIZE, (0, 0, 0))
    for name, make in (("BACKGLASS", backglass), ("SCORE", score_panel), ("SIDE", side_art), ("FRONT", front_art),
                       ("APRON", apron_art)):
        cv = make(n)
        x, y, w, h = PINBALL_CAB[name]
        out.paste(cv.done((w, h)), (x, y))
    return out


def save(img, name, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    img.convert("RGB").save(path, quality=90, optimize=True)
    return path


def write_all(out_dir=OUT):
    paths = {}
    for n in range(len(PL.THEMES)):
        paths[f"arcade_pinball_{n + 1}.jpg"] = save(playfield(n), f"arcade_pinball_{n + 1}.jpg", out_dir)
        paths[f"arcade_pinball_{n + 1}_cab.jpg"] = save(cabinet(n), f"arcade_pinball_{n + 1}_cab.jpg", out_dir)
    return paths


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    for name, path in write_all(out).items():
        print("wrote", path)
