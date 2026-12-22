"""The looter-shooter's screen layout, drawn over a picture the way the arcade draws its own panels: dark glass, plain letters.

  screen.py picture.jpg out.jpg
"""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = "/usr/share/fonts/opentype/inter/"
K = 2                                                          # drawn at twice the size, then halved: smooth edges
WHITE, SOFT, DIM = (240, 244, 252, 255), (196, 206, 224, 255), (142, 154, 176, 255)
GLASS = (10, 12, 22, 150)
FIRE, ICE, ELECTRIC, KINETIC = (255, 122, 48), (120, 208, 255), (255, 222, 84), (206, 210, 220)


class Sheet:
    def __init__(self, size):
        self.w, self.h = size
        self.u = self.h / 1080 * K
        self.im = Image.new("RGBA", (self.w * K, self.h * K), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.fonts = {}

    def font(self, px, weight):
        k = (px, weight)
        if k not in self.fonts:
            f = os.path.join(FONTS, f"Inter-{weight}.otf")
            self.fonts[k] = ImageFont.truetype(f, int(px * self.u)) if os.path.exists(f) else ImageFont.load_default(int(px * self.u))
        return self.fonts[k]

    def box(self, x, y, w, h, fill=GLASS, r=10, line=None, width=1.5):
        u = self.u
        layer = Image.new("RGBA", self.im.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle([x * u, y * u, (x + w) * u, (y + h) * u], r * u, fill, line, int(width * u) if line else 0)
        self.im.alpha_composite(layer)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, px=20, c=WHITE, weight="Medium", anchor="ls"):
        u = self.u
        f = self.font(px, weight)
        self.d.text((x * u, y * u + 1.5 * u), s, font=f, fill=(0, 0, 0, 170), anchor=anchor)
        self.d.text((x * u, y * u), s, font=f, fill=c, anchor=anchor)
        return self.d.textlength(s, font=f) / u

    def bar(self, x, y, w, h, part, c, back=(255, 255, 255, 40), notch=0):
        self.box(x, y, w, h, back, h / 2)
        if part > 0.02:
            self.box(x, y, max(h, w * part), h, (*c[:3], 255), h / 2)
        for i in range(1, notch):
            q = (x + w * i / notch) * self.u
            self.d.line([(q, y * self.u), (q, (y + h) * self.u)], fill=(10, 12, 22, 190), width=int(1.6 * self.u))

    def line(self, pts, c, width=2):
        self.d.line([(x * self.u, y * self.u) for x, y in pts], fill=c, width=max(1, int(width * self.u)), joint="curve")

    def poly(self, pts, c):
        self.d.polygon([(x * self.u, y * self.u) for x, y in pts], fill=c)

    def disc(self, x, y, r, c, line=None, width=2):
        u = self.u
        self.d.ellipse([(x - r) * u, (y - r) * u, (x + r) * u, (y + r) * u], fill=c, outline=line, width=int(width * u) if line else 0)


def element(s, x, y, r, kind, on=True):
    """The sign of an ammo kind: flame, flake, bolt, or a shell."""
    a = 255 if on else 120
    if kind == "fire":
        s.poly([(x, y - r), (x + 0.55 * r, y - 0.15 * r), (x + 0.62 * r, y + 0.45 * r), (x + 0.25 * r, y + r), (x - 0.25 * r, y + r), (x - 0.62 * r, y + 0.45 * r), (x - 0.35 * r, y - 0.1 * r), (x - 0.15 * r, y + 0.05 * r)], (*FIRE, a))
    elif kind == "ice":
        for k in range(3):
            t = k * math.pi / 3 + math.pi / 6
            s.line([(x - math.cos(t) * r, y - math.sin(t) * r), (x + math.cos(t) * r, y + math.sin(t) * r)], (*ICE, a), 2.4)
    elif kind == "electric":
        s.poly([(x + 0.25 * r, y - r), (x - 0.55 * r, y + 0.15 * r), (x - 0.05 * r, y + 0.15 * r), (x - 0.25 * r, y + r), (x + 0.55 * r, y - 0.2 * r), (x + 0.05 * r, y - 0.2 * r)], (*ELECTRIC, a))
    else:
        s.poly([(x - 0.42 * r, y + r), (x - 0.42 * r, y - 0.25 * r), (x, y - r), (x + 0.42 * r, y - 0.25 * r), (x + 0.42 * r, y + r)], (*KINETIC, a))


GUNS = {                                                       # outlines, 0..100 across, seen from the side with the barrel to the left
    "shotgun": [(0, 34), (58, 34), (60, 30), (78, 30), (82, 36), (88, 46), (90, 66), (83, 68), (79, 52), (72, 52), (70, 60), (64, 60), (63, 52), (58, 52), (56, 48), (44, 48), (44, 52), (22, 52), (22, 44), (0, 42)],
    "sniper": [(0, 38), (40, 38), (40, 35), (46, 35), (46, 28), (43, 28), (43, 22), (68, 22), (68, 28), (62, 28), (62, 35), (74, 35), (80, 40), (100, 42), (100, 62), (94, 62), (80, 50), (76, 52), (78, 64), (71, 64), (68, 52), (58, 52), (56, 62), (50, 62), (50, 50), (30, 47), (0, 42)],
    "pistol": [(22, 32), (70, 32), (74, 36), (74, 44), (71, 46), (76, 72), (62, 72), (58, 50), (52, 54), (46, 54), (45, 46), (22, 45)]}


def gun_mark(s, x, y, w, kind, c):
    s.poly([(x + a * w / 100, y + (b - 45) * w / 100) for a, b in GUNS[kind]], c)


def key(s, x, y, letter):
    """A key to press."""
    s.box(x, y, 26, 25, (255, 255, 255, 40), 6, (255, 255, 255, 150), 1.4)
    s.text(x + 13, y + 19, letter, 15, WHITE, "SemiBold", "ms")


def shown(rgb):
    return (*rgb, 255)


def draw(img, rgb):
    """The layout over a picture; rgb: the colour of the gun in hand."""
    img = img.convert("RGBA")
    s = Sheet(img.size)
    W = s.w / s.h * 1080
    # top left: where we are, and the party
    s.box(28, 26, 330, 92)
    s.text(48, 62, "Room 7", 27, WHITE, "SemiBold")
    s.text(158, 62, "Hall", 20, SOFT)
    s.text(338, 62, "14 left", 20, (255, 196, 120, 255), "SemiBold", "rs")
    s.bar(48, 84, 290, 9, 0.58, (255, 166, 84))
    for i, (name, hp, c) in enumerate((("Player 2", 0.92, (150, 226, 160)), ("Player 3", 0.55, (240, 208, 110)), ("Player 4", 0.0, (240, 96, 88)))):
        y = 132 + i * 38
        s.box(28, y, 236, 31, (10, 12, 22, 120), 8)
        s.text(42, y + 22, name, 17, SOFT if hp else (240, 120, 110, 255))
        if hp:
            s.bar(134, y + 12, 116, 7, hp, c)
        else:
            s.text(250, y + 22, "down  24 s", 16, (240, 120, 110, 255), "SemiBold", "rs")
    # top right: score and coins
    s.box(W - 28 - 240, 26, 240, 76)
    for y, k, v, c in ((56, "Score", "4,310", WHITE), (86, "Coins", "268", (255, 212, 110, 255))):
        s.text(W - 250, y, k, 18, DIM)
        s.text(W - 46, y, v, 22, c, "SemiBold", "rs")
    # bottom left: health, and the shield over it
    s.box(28, 1080 - 28 - 92, 372, 92)
    s.text(48, 1080 - 72, "76", 42, WHITE, "SemiBold")
    s.text(48, 1080 - 42, "health", 15, DIM)
    s.bar(118, 1080 - 92, 262, 9, 0.40, (120, 208, 255))
    s.bar(118, 1080 - 74, 262, 20, 0.76, (236, 84, 76), notch=4)
    s.text(380, 1080 - 36, "shield 30", 15, (150, 214, 255, 255), "Medium", "rs")
    # bottom middle: ten slots; the mouse wheel moves along them, and Q uses the chosen one
    n, a = 10, 58
    x0 = W / 2 - (n * a + (n - 1) * 7) / 2
    items = {0: ("health", 2), 1: ("shield", 1), 2: ("grenade", 3), 3: ("speed", 1), 4: ("pistol", 0), 5: ("aim", 1)}
    for i in range(n):
        x, y = x0 + i * (a + 7), 1080 - 28 - a
        s.box(x, y, a, a, (10, 12, 22, 165 if i in items else 105), 9, (255, 255, 255, 190) if i == 2 else (255, 255, 255, 34), 2 if i == 2 else 1.2)
        cx, cy = x + a / 2, y + a / 2
        k, q = items.get(i, (None, 0))
        if k == "health":
            s.poly([(cx - 5, cy - 15), (cx + 5, cy - 15), (cx + 5, cy - 5), (cx + 15, cy - 5), (cx + 15, cy + 5), (cx + 5, cy + 5), (cx + 5, cy + 15), (cx - 5, cy + 15), (cx - 5, cy + 5), (cx - 15, cy + 5), (cx - 15, cy - 5), (cx - 5, cy - 5)], (236, 92, 84, 255))
        elif k == "shield":
            s.poly([(cx, cy - 17), (cx + 14, cy - 11), (cx + 13, cy + 4), (cx, cy + 17), (cx - 13, cy + 4), (cx - 14, cy - 11)], (120, 208, 255, 255))
        elif k == "grenade":
            s.disc(cx, cy + 4, 12, (*FIRE, 255))
            s.poly([(cx - 5, cy - 14), (cx + 5, cy - 14), (cx + 5, cy - 6), (cx - 5, cy - 6)], (210, 214, 224, 255))
            s.line([(cx + 5, cy - 13), (cx + 13, cy - 7), (cx + 13, cy)], (210, 214, 224, 255), 2.6)
        elif k == "speed":
            for q_ in (-9, 3):
                s.line([(cx + q_ - 3, cy - 12), (cx + q_ + 8, cy), (cx + q_ - 3, cy + 12)], (168, 236, 130, 255), 4.4)
        elif k == "aim":
            s.disc(cx, cy, 12, None, (214, 150, 255, 255), 2.8)
            for t in range(4):
                c_, s_ = math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)
                s.line([(cx + c_ * 7, cy + s_ * 7), (cx + c_ * 17, cy + s_ * 17)], (214, 150, 255, 255), 2.8)
        elif k == "pistol":
            gun_mark(s, cx - 24, cy - 2, 48, "pistol", (214, 70, 96, 255))
        if q > 1:
            s.text(x + a - 6, y + a - 6, str(q), 15, WHITE, "SemiBold", "rs")
        if i == 2:
            key(s, cx - 13, y - 34, "Q")
    # bottom right: the three guns, what is loaded, the four ammos
    x = W - 28 - 372
    s.box(x, 1080 - 28 - 150, 372, 150)
    for i, (k, c) in enumerate((("shotgun", rgb), ("sniper", (196, 120, 226)), ("pistol", (89, 89, 89)))):
        xx = x + 14 + i * 118
        s.box(xx, 1080 - 168, 110, 44, (255, 255, 255, 34 if i == 0 else 10), 7, shown(c) if i == 0 else None, 1.8)
        gun_mark(s, xx + 17, 1080 - 145, 76, k, shown(c))
        s.text(xx + 6, 1080 - 154, str(i + 1), 11, DIM)
    s.text(x + 18, 1080 - 78, "9", 50, WHITE, "SemiBold")
    s.text(x + 54, 1080 - 78, "/ 11", 24, SOFT)
    s.text(x + 18, 1080 - 48, "20 ammo a shot", 14, DIM)
    for i, (k, v) in enumerate((("kinetic", 312), ("fire", 140), ("ice", 96), ("electric", 208))):
        xx = x + 140 + i * 56
        s.box(xx, 1080 - 112, 50, 70, (255, 255, 255, 40 if i == 1 else 12), 7, (*FIRE, 255) if i == 1 else None, 1.8)
        element(s, xx + 25, 1080 - 90, 12, k)
        s.text(xx + 25, 1080 - 52, str(v), 15, WHITE if i == 1 else SOFT, "SemiBold", "ms")
    # the middle: a cross that opens as wide as the gun shoots
    cx, cy, r = W / 2, 540, 25
    for k in range(4):
        c_, s_ = math.cos(k * math.pi / 2), math.sin(k * math.pi / 2)
        s.line([(cx + c_ * r, cy + s_ * r), (cx + c_ * (r + 13), cy + s_ * (r + 13))], (255, 255, 255, 225), 2.6)
    s.disc(cx, cy, 2.2, (255, 255, 255, 235))
    return s


def tag(s, x, y, rgb, rows, to=None):
    """What a gun lying ahead is like, against the one in hand. rows: (what, value, better +1, worse -1 or 0)."""
    w, h = 268, 58 + 27 * len(rows) + 40
    if to:
        s.line([to, (x + 1, min(max(to[1], y + 30), y + h - 30))], (*rgb, 200), 2)
        s.disc(*to, 4, (*rgb, 255))
    s.box(x, y, w, h, (10, 12, 22, 178), 10, (*rgb, 220), 1.8)
    s.box(x + 14, y + 13, 26, 26, (*rgb, 255), 6)
    s.text(x + 50, y + 34, "Shotgun", 22, WHITE, "SemiBold")
    s.text(x + w - 14, y + 33, "#%02X%02X%02X" % rgb, 15, DIM, "Medium", "rs")
    for i, (k, v, d, c) in enumerate(rows):
        yy = y + 66 + 27 * i
        s.box(x + 14, yy - 13, 5, 17, (*c, 255), 2)
        s.text(x + 28, yy, k, 16, SOFT)
        s.text(x + w - 34, yy, v, 16, WHITE, "SemiBold", "rs")
        q = x + w - 20
        if d > 0:
            s.poly([(q - 6, yy - 2), (q + 6, yy - 2), (q, yy - 12)], (128, 226, 128, 255))
        elif d < 0:
            s.poly([(q - 6, yy - 11), (q + 6, yy - 11), (q, yy - 1)], (240, 104, 92, 255))
        else:
            s.line([(q - 5, yy - 6), (q + 5, yy - 6)], DIM, 2.4)
    yy = y + h - 14
    key(s, x + 14, yy - 19, "E")
    s.text(x + 50, yy, "take, and drop yours", 15, SOFT)


RED, GREEN, BLUE = (240, 92, 84), (112, 220, 112), (98, 150, 255)


def lay(img, sheet):
    """The sheet over the picture, with the picture a little blurred where dark glass lies on it."""
    top = sheet.im.resize(img.size, Image.LANCZOS)
    a = top.getchannel("A").point(lambda v: 255 if v > 90 else 0).filter(ImageFilter.GaussianBlur(1))
    base = Image.composite(img.convert("RGB").filter(ImageFilter.GaussianBlur(9)), img.convert("RGB"), a).convert("RGBA")
    base.alpha_composite(top)
    return base.convert("RGB")


def whole(img, rgb, found, to):
    """The gun-in-hand picture with everything on it. to: where the found gun is on the picture, in 1080ths of its height."""
    s = draw(img, rgb)
    rows = (("Damage", "13 × 9", 1, RED), ("Shots a second", "1.2", 1, RED), ("Spread", "1.8°", 1, GREEN), ("Kick", "1.7°", 1, GREEN), ("Handling", "0.52 s", -1, BLUE), ("Reload", "3.2 s", -1, BLUE), ("Magazine", "5", -1, BLUE))
    tag(s, to[0] + 130, to[1] - 430, found, rows, to)
    return lay(img, s)


if __name__ == "__main__":
    picture = Image.open(sys.argv[1]).convert("RGB")
    whole(picture, (92, 214, 236), (118, 236, 84), (1180, 600)).save(sys.argv[2], quality=93)
