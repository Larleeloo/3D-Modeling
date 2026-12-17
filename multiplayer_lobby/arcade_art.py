"""
The arcade's textures, made with numpy and Pillow (no Blender needed): the
room's carpet, walls and ceiling, its posters and signs, the dance floor's
tiles, a vending machine's front - and the arcade cabinet's art, with the
template that shows where each part of the cabinet lies on it.

    python arcade_art.py [out_dir] [--new-art]    # writes every texture as a PNG

The cabinet's art (arcade_cabinet_art.png, arcade_cabinet_screen.png) is
written only when it is not there yet, so art painted over it is kept;
--new-art draws the default art again over it.

Each maker returns an (h, w, 3) or (h, w, 4) uint8 array. What tiles (the
carpet, the walls, the ceiling) carries on at one edge where it stops at the
other. Lettering is a small pixel font of this file's own, so nothing
depends on the fonts a machine happens to have.
"""

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "textures")

# The arcade's neon: pink, cyan, yellow, violet, green, orange.
PINK = (255, 64, 170)
CYAN = (0, 226, 255)
YELLOW = (255, 222, 60)
VIOLET = (150, 80, 255)
GREEN = (60, 255, 140)
ORANGE = (255, 140, 40)
NEON = [PINK, CYAN, YELLOW, VIOLET, GREEN, ORANGE]


def rng(seed):
    return np.random.default_rng(seed)


def noise(h, w, cells, seed, octaves=3):
    """Tileable value noise in 0..1."""
    r = rng(seed)
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
    cy, cx = cells, max(1, round(cells * w / h))
    for _ in range(octaves):
        grid = r.random((cy, cx))
        ys = np.arange(h) * cy / h
        xs = np.arange(w) * cx / w
        y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
        fy, fx = ys - y0, xs - x0
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        y1, x1 = (y0 + 1) % cy, (x0 + 1) % cx
        a = grid[y0][:, x0] * (1 - fx) + grid[y0][:, x1] * fx
        b = grid[y1][:, x0] * (1 - fx) + grid[y1][:, x1] * fx
        out += amp * (a * (1 - fy)[:, None] + b * fy[:, None])
        total += amp
        amp *= 0.5
        cy, cx = cy * 2, cx * 2
    return out / total


def save(arr, name, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    Image.fromarray(arr).save(path, optimize=True)
    return path


# ------------------------------------------------------------------ a pixel font

# 5 x 7, one string of five characters a row ("#" lit)
FONT = {
    "A": [" ### ", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    "B": ["#### ", "#   #", "#   #", "#### ", "#   #", "#   #", "#### "],
    "C": [" ### ", "#   #", "#    ", "#    ", "#    ", "#   #", " ### "],
    "D": ["#### ", "#   #", "#   #", "#   #", "#   #", "#   #", "#### "],
    "E": ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#####"],
    "F": ["#####", "#    ", "#    ", "#### ", "#    ", "#    ", "#    "],
    "G": [" ### ", "#   #", "#    ", "# ###", "#   #", "#   #", " ####"],
    "H": ["#   #", "#   #", "#   #", "#####", "#   #", "#   #", "#   #"],
    "I": [" ### ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    "J": ["  ###", "   # ", "   # ", "   # ", "   # ", "#  # ", " ##  "],
    "K": ["#   #", "#  # ", "# #  ", "##   ", "# #  ", "#  # ", "#   #"],
    "L": ["#    ", "#    ", "#    ", "#    ", "#    ", "#    ", "#####"],
    "M": ["#   #", "## ##", "# # #", "# # #", "#   #", "#   #", "#   #"],
    "N": ["#   #", "##  #", "# # #", "#  ##", "#   #", "#   #", "#   #"],
    "O": [" ### ", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    "P": ["#### ", "#   #", "#   #", "#### ", "#    ", "#    ", "#    "],
    "Q": [" ### ", "#   #", "#   #", "#   #", "# # #", "#  # ", " ## #"],
    "R": ["#### ", "#   #", "#   #", "#### ", "# #  ", "#  # ", "#   #"],
    "S": [" ####", "#    ", "#    ", " ### ", "    #", "    #", "#### "],
    "T": ["#####", "  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "  #  "],
    "U": ["#   #", "#   #", "#   #", "#   #", "#   #", "#   #", " ### "],
    "V": ["#   #", "#   #", "#   #", "#   #", "#   #", " # # ", "  #  "],
    "W": ["#   #", "#   #", "#   #", "# # #", "# # #", "# # #", " # # "],
    "X": ["#   #", "#   #", " # # ", "  #  ", " # # ", "#   #", "#   #"],
    "Y": ["#   #", "#   #", " # # ", "  #  ", "  #  ", "  #  ", "  #  "],
    "Z": ["#####", "    #", "   # ", "  #  ", " #   ", "#    ", "#####"],
    "0": [" ### ", "#   #", "#  ##", "# # #", "##  #", "#   #", " ### "],
    "1": ["  #  ", " ##  ", "  #  ", "  #  ", "  #  ", "  #  ", " ### "],
    "2": [" ### ", "#   #", "    #", "   # ", "  #  ", " #   ", "#####"],
    "3": ["#### ", "    #", "    #", " ### ", "    #", "    #", "#### "],
    "4": ["   # ", "  ## ", " # # ", "#  # ", "#####", "   # ", "   # "],
    "5": ["#####", "#    ", "#### ", "    #", "    #", "#   #", " ### "],
    "6": [" ### ", "#    ", "#    ", "#### ", "#   #", "#   #", " ### "],
    "7": ["#####", "    #", "   # ", "  #  ", " #   ", " #   ", " #   "],
    "8": [" ### ", "#   #", "#   #", " ### ", "#   #", "#   #", " ### "],
    "9": [" ### ", "#   #", "#   #", " ####", "    #", "    #", " ### "],
    " ": ["     "] * 7,
    "-": ["     ", "     ", "     ", " ### ", "     ", "     ", "     "],
    ".": ["     ", "     ", "     ", "     ", "     ", " ##  ", " ##  "],
    "!": ["  #  ", "  #  ", "  #  ", "  #  ", "  #  ", "     ", "  #  "],
    "'": ["  #  ", "  #  ", " #   ", "     ", "     ", "     ", "     "],
    ":": ["     ", " ##  ", " ##  ", "     ", " ##  ", " ##  ", "     "],
    "?": [" ### ", "#   #", "    #", "   # ", "  #  ", "     ", "  #  "],
    "/": ["    #", "    #", "   # ", "  #  ", " #   ", "#    ", "#    "],
    "+": ["     ", "  #  ", "  #  ", "#####", "  #  ", "  #  ", "     "],
    "*": ["     ", "# # #", " ### ", "#####", " ### ", "# # #", "     "],
}


def text_mask(text, scale=1, spacing=1):
    """The pixel font's lettering as a boolean mask, each dot scale x scale."""
    text = text.upper()
    w = len(text) * (5 + spacing) - spacing
    m = np.zeros((7, max(1, w)), bool)
    for i, ch in enumerate(text):
        g = FONT.get(ch, FONT["?"])
        for y, row in enumerate(g):
            for x, c in enumerate(row):
                if c == "#":
                    m[y, i * (5 + spacing) + x] = True
    if scale > 1:
        m = np.kron(m, np.ones((scale, scale), bool))
    return m


def paste_mask(img, mask, x, y, color, alpha=1.0):
    """Lay mask's lit dots on img (float RGB 0..1, h x w x 3) at (x, y), clipped."""
    h, w = img.shape[:2]
    mh, mw = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + mw), min(h, y + mh)
    if x1 <= x0 or y1 <= y0:
        return
    sub = mask[y0 - y:y1 - y, x0 - x:x1 - x]
    c = np.array(color[:3], float) / 255
    region = img[y0:y1, x0:x1]
    region[sub] = region[sub] * (1 - alpha) + c * alpha


def glow_text(img, text, cx, cy, scale, color, glow=1.0, spacing=1):
    """Lettering centred on (cx, cy) in the pixel font, with a soft glow round it (neon)."""
    m = text_mask(text, scale, spacing)
    x, y = int(cx - m.shape[1] / 2), int(cy - m.shape[0] / 2)
    if glow > 0:
        h, w = img.shape[:2]
        layer = np.zeros((h, w), float)
        mh, mw = m.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + mw), min(h, y + mh)
        if x1 > x0 and y1 > y0:
            layer[y0:y1, x0:x1] = m[y0 - y:y1 - y, x0 - x:x1 - x]
        blur = np.asarray(Image.fromarray((layer * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(scale * 2.2)), float) / 255
        c = np.array(color[:3], float) / 255
        img += blur[..., None] * c * glow * 1.6
        np.clip(img, 0, 1, out=img)
    paste_mask(img, m, x, y, tuple(min(255, int(v * 0.35 + 255 * 0.65)) for v in color))


def to8(img):
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ the room

def carpet(n=1024, seed=7):
    """The arcade's carpet, as arcades had it: neon shapes scattered on deep
    navy - rings, zigzags, triangles, squiggles and stars. Tiles."""
    r = rng(seed)
    base = np.array([14, 12, 38], float)
    nz = noise(n, n, 16, seed, 3)
    img = np.ones((n, n, 3)) * base[None, None, :] * (0.85 + 0.3 * nz[..., None])
    im = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(im)

    def wrap(fn):
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                fn(ox, oy)

    for i in range(70):
        kind = i % 5
        col = NEON[r.integers(len(NEON))]
        col = tuple(int(c * 0.9) for c in col)
        x, y = r.random() * n, r.random() * n
        s = 18 + r.random() * 46
        a = r.random() * math.pi * 2
        if kind == 0:       # a ring
            wrap(lambda ox, oy: d.ellipse([x + ox - s, y + oy - s, x + ox + s, y + oy + s], outline=col, width=6))
        elif kind == 1:     # a zigzag
            pts = [(x + k * s * 0.45 * math.cos(a) - (8 if k % 2 else -8) * math.sin(a),
                    y + k * s * 0.45 * math.sin(a) + (8 if k % 2 else -8) * math.cos(a)) for k in range(7)]
            wrap(lambda ox, oy: d.line([(p[0] + ox, p[1] + oy) for p in pts], fill=col, width=6))
        elif kind == 2:     # a triangle, outlined
            pts = [(x + s * math.cos(a + k * 2.094), y + s * math.sin(a + k * 2.094)) for k in range(3)]
            wrap(lambda ox, oy: d.polygon([(p[0] + ox, p[1] + oy) for p in pts], outline=col, width=5))
        elif kind == 3:     # a squiggle
            pts = [(x + t * 2.2 * math.cos(a) - 12 * math.sin(t * 0.25) * math.sin(a),
                    y + t * 2.2 * math.sin(a) + 12 * math.sin(t * 0.25) * math.cos(a)) for t in range(0, 50, 2)]
            wrap(lambda ox, oy: d.line([(p[0] + ox, p[1] + oy) for p in pts], fill=col, width=5))
        else:               # a four-pointed star
            ss = s * 0.6
            pts = []
            for k in range(8):
                rr = ss if k % 2 == 0 else ss * 0.3
                pts.append((x + rr * math.cos(a + k * math.pi / 4), y + rr * math.sin(a + k * math.pi / 4)))
            wrap(lambda ox, oy: d.polygon([(p[0] + ox, p[1] + oy) for p in pts], fill=col))
    # small dots scattered between
    for i in range(260):
        col = NEON[r.integers(len(NEON))]
        x, y, s = r.random() * n, r.random() * n, 2 + r.random() * 3
        wrap(lambda ox, oy: d.ellipse([x + ox - s, y + oy - s, x + ox + s, y + oy + s], fill=col))
    out = np.asarray(im, float) / 255
    # the pile: fine noise, a little darker where it is trodden
    fine = rng(seed + 1).random((n, n))
    out *= (0.86 + 0.14 * fine)[..., None]
    return to8(out)


def wall(n=512, seed=3):
    """The walls above the panelling: deep violet paint, panels a metre wide."""
    nz = noise(n, n, 8, seed, 4)
    c = np.array([38, 22, 64], float) / 255
    img = c[None, None, :] * (0.82 + 0.3 * nz[..., None])
    img[:, :3] *= 0.55
    img[:, -2:] *= 0.75
    return to8(img)


def wainscot(n=512, seed=4):
    """The panelling below: near black with ribs, worn a little."""
    nz = noise(n, n, 6, seed, 4)
    x = np.arange(n)
    ribs = 0.75 + 0.25 * (np.abs(((x % 64) - 32) / 32.0) ** 0.5)
    c = np.array([22, 18, 34], float) / 255
    img = c[None, None, :] * ribs[None, :, None] * (0.85 + 0.3 * nz[..., None])
    return to8(img)


def ceiling(n=512, seed=5):
    """Ceiling tiles: dark, speckled, in a grid of 60 cm."""
    r = rng(seed)
    img = np.ones((n, n, 3)) * np.array([34, 33, 42], float) / 255
    img *= (0.85 + 0.25 * r.random((n, n)))[..., None]
    t = n // 2
    for k in range(0, n, t):
        img[k:k + 3, :] *= 0.35
        img[:, k:k + 3] *= 0.35
    return to8(img)


def stage(n=512, cells=4, seed=9):
    """The dance floor's lit tiles: each its own colour in a dark grout (an emissive map)."""
    r = rng(seed)
    img = np.zeros((n, n, 3))
    s = n // cells
    for j in range(cells):
        for i in range(cells):
            col = np.array(NEON[(i + 2 * j + r.integers(3)) % len(NEON)], float) / 255
            y0, x0 = j * s + 6, i * s + 6
            yy, xx = np.mgrid[0:s - 12, 0:s - 12]
            # brighter in the middle of the tile
            cx = (xx - (s - 12) / 2) / (s - 12)
            cy = (yy - (s - 12) / 2) / (s - 12)
            k = 0.65 + 0.35 * (1 - np.clip(np.hypot(cx, cy) * 1.4, 0, 1))
            img[y0:y0 + s - 12, x0:x0 + s - 12] = col * k[..., None]
    return to8(img)


# the air hockey table's two ends' colours (Larsons-Multiplayer-Game's mp/HockeyProps: its mallets, its digits)
HOCKEY_RED, HOCKEY_BLUE = (255, 50, 70), (40, 130, 255)


def hockey(w=1040, h=560, seed=17):
    """The air hockey table's playing surface (arcade_room.py's air_hockey: 2.08 x 1.12 m inside the rails, at
    500 pixels a metre), end 0's on the left: an icy white with a wash of each end's colour toward its end, the
    air holes every 4 cm, the centre line and circle in red, each end's crease round its goal and a bar across
    its goal's mouth in its colour."""
    px = w / 2.08
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    u = (xx + 0.5) / px - 1.04             # metres from the middle, along the table
    v = (yy + 0.5) / px - 0.56             # and across it
    img = np.zeros((h, w, 3))
    img[:] = np.array([226, 236, 248], float) / 255
    for side, col in ((-1, HOCKEY_RED), (1, HOCKEY_BLUE)):
        k = (np.clip(u * side / 1.04, 0, 1) ** 1.6 * 0.12)[..., None]
        img = img * (1 - k) + np.array(col, float) / 255 * k

    def paint(mask, col, a=1.0):
        img[mask] = img[mask] * (1 - a) + np.array(col, float) / 255 * a

    # the air holes, every 4 cm
    du = (u + 1.04) % 0.04 - 0.02
    dv = (v + 0.56) % 0.04 - 0.02
    holes = np.hypot(du, dv) < 0.0034
    img[holes] *= 0.6
    # the centre line and circle; each end's crease and goal mouth
    line = (225, 40, 60)
    paint(np.abs(u) < 0.006, line)
    paint(np.abs(np.hypot(u, v) - 0.16) < 0.005, line)
    for side, col in ((-1, HOCKEY_RED), (1, HOCKEY_BLUE)):
        paint(np.abs(np.hypot(u - side * 1.04, v) - 0.22) < 0.005, col)
        paint((np.abs(u - side * 1.04) < 0.014) & (np.abs(v) < 0.15), col, 0.85)
    # (a little grain, as a printed top has)
    img += (noise(h, w, 20, seed) - 0.5)[..., None] * 0.035
    return to8(img)


def poster(kind, w=512, h=768, seed=11):
    """A poster for a game the arcade does not have (yet): 'drive' (a road to
    the sunset), 'robots' (pixel robots and a score), 'space' (a ship among stars)."""
    r = rng(seed)
    img = np.zeros((h, w, 3))
    yy = np.linspace(0, 1, h)[:, None]
    if kind == "drive":
        top, bot = np.array([40, 8, 70]) / 255, np.array([255, 90, 120]) / 255
        img[:] = top * (1 - yy[..., None]) + bot * yy[..., None]
        # the sun, striped
        cx, cy, rad = w / 2, h * 0.47, w * 0.3
        Y, X = np.mgrid[0:h, 0:w]
        sun = (X - cx) ** 2 + (Y - cy) ** 2 < rad ** 2
        stripes = ((Y - cy) > 0) & (((Y - cy) // 14) % 2 == 1)
        sun_col = np.array([255, 220, 80]) / 255 * (1 - (Y - (cy - rad)) / (2 * rad))[..., None] + \
            np.array([255, 70, 150]) / 255 * ((Y - (cy - rad)) / (2 * rad))[..., None]
        img[sun & ~stripes] = sun_col[sun & ~stripes]
        # the ground: a grid running to the horizon
        hor = int(h * 0.58)
        img[hor:] = np.array([20, 4, 40]) / 255
        for k in range(-12, 13):
            x0 = w / 2 + k * 18
            x1 = w / 2 + k * 160
            im = Image.fromarray(to8(img))
            ImageDraw.Draw(im).line([(x0, hor), (x1, h)], fill=CYAN, width=2)
            img = np.asarray(im, float) / 255
        for k in range(1, 14):
            y = hor + (h - hor) * (k / 13) ** 2
            img[int(y):int(y) + 2] = np.array(CYAN) / 255
        glow_text(img, "TURBO", w / 2, h * 0.12, 9, PINK, 1.0)
        glow_text(img, "DRIVE", w / 2, h * 0.24, 9, CYAN, 1.0)
    elif kind == "robots":
        img[:] = np.array([8, 10, 30]) / 255
        bot = ["    #    ", "  #####  ", "  # # #  ", "  #####  ", " ####### ", "# ##### #", "  ## ##  ", "  #   #  "]
        for i, col in enumerate((GREEN, PINK, CYAN, YELLOW)):
            m = np.array([[c == "#" for c in row] for row in bot])
            m = np.kron(m, np.ones((10, 10), bool))
            x = int(w * (0.12 + 0.2 * (i % 2)) + 140 * (i // 2))
            y = int(h * (0.34 + 0.16 * (i % 2)))
            paste_mask(img, m, x, y, col)
        glow_text(img, "ROBO", w / 2, h * 0.11, 10, GREEN, 1.0)
        glow_text(img, "RUMBLE", w / 2, h * 0.22, 8, YELLOW, 1.0)
        glow_text(img, "HI 099950", w / 2, h * 0.86, 5, PINK, 0.8)
    else:   # space
        img[:] = np.array([4, 4, 16]) / 255
        for i in range(300):
            x, y = r.integers(w), r.integers(h)
            b = 0.4 + 0.6 * r.random()
            img[y, x] = b
            if r.random() < 0.1 and 0 < x < w - 1 and 0 < y < h - 1:
                img[y, x - 1] = img[y, x + 1] = img[y - 1, x] = img[y + 1, x] = b * 0.6
        # a planet
        Y, X = np.mgrid[0:h, 0:w]
        cx, cy, rad = w * 0.75, h * 0.72, w * 0.35
        d = np.hypot(X - cx, Y - cy)
        pl = d < rad
        shade = np.clip(1 - ((X - cx + rad * 0.4) ** 2 + (Y - cy + rad * 0.4) ** 2) ** 0.5 / (rad * 1.9), 0.15, 1)
        img[pl] = (np.array([150, 80, 255]) / 255 * shade[..., None])[pl]
        ship = ["    #    ", "   ###   ", "   # #   ", "  #####  ", " ### ### ", "#########", "##  #  ##"]
        m = np.kron(np.array([[c == "#" for c in row] for row in ship]), np.ones((12, 12), bool))
        paste_mask(img, m, int(w * 0.22), int(h * 0.45), CYAN)
        glow_text(img, "STAR", w / 2, h * 0.11, 10, CYAN, 1.0)
        glow_text(img, "RANGER", w / 2, h * 0.22, 8, ORANGE, 1.0)
    # a white border, as printed
    img[:8], img[-8:], img[:, :8], img[:, -8:] = 0.92, 0.92, 0.92, 0.92
    return to8(img)


def vending(w=512, h=1024, seed=13):
    """A vending machine's lit front: rows of snacks behind the glass, the
    keypad and the coin slot (an emissive map and its colour at once)."""
    r = rng(seed)
    img = np.zeros((h, w, 3))
    img[:] = np.array([16, 16, 26]) / 255
    win = (24, 24, int(w * 0.70), int(h * 0.80))
    img[win[1]:win[3], win[0]:win[2]] = np.array([210, 230, 255]) / 255 * 0.35
    rows, cols = 6, 4
    cw, ch = (win[2] - win[0]) / cols, (win[3] - win[1]) / rows
    for j in range(rows):
        y = int(win[1] + j * ch)
        img[y + int(ch) - 10:y + int(ch) - 4, win[0]:win[2]] = np.array([200, 200, 210]) / 255 * 0.6
        for i in range(cols):
            col = np.array(NEON[r.integers(len(NEON))], float) / 255
            x = int(win[0] + i * cw)
            bx0, bx1 = x + 10, x + int(cw) - 10
            by0, by1 = y + 16, y + int(ch) - 12
            img[by0:by1, bx0:bx1] = col * 0.9
            img[by0 + 6:by0 + 14, bx0 + 6:bx1 - 6] = 1.0
    # the keypad
    kx = int(w * 0.75)
    img[60:220, kx:w - 24] = np.array([40, 40, 52]) / 255
    for j in range(4):
        for i in range(3):
            y, x = 72 + j * 36, kx + 10 + i * 30
            img[y:y + 26, x:x + 22] = np.array([200, 200, 220]) / 255 * 0.8
    img[260:300, kx + 20:kx + 60] = np.array([255, 120, 40]) / 255
    glow_text(img, "SNACKS", w / 2, h * 0.90, 8, GREEN, 0.9)
    return to8(img)


def token_front(w=256, h=512):
    """The token machine's lit panel."""
    img = np.zeros((h, w, 3))
    img[:] = np.array([20, 16, 40]) / 255
    glow_text(img, "TOKENS", w / 2, 70, 6, YELLOW, 1.0)
    for k in range(4):
        y = 150 + k * 60
        img[y:y + 40, 40:w - 40] = np.array(NEON[k], float) / 255 * 0.5
        glow_text(img, f"{(k + 1) * 5}", w / 2, y + 20, 4, (255, 255, 255), 0.3)
    img[h - 110:h - 40, w // 2 - 50:w // 2 + 50] = 0.02
    return to8(img)


def sign_board(text, color, w=1024, h=256):
    """A lit sign's face: the words in neon on black (for the smaller signs)."""
    img = np.zeros((h, w, 3))
    img[:] = 0.02
    scale = max(2, int(min(w * 0.86 / (len(text) * 6), h * 0.6 / 7)))
    glow_text(img, text, w / 2, h / 2, scale, color, 1.2)
    return to8(img)


# ------------------------------------------------------------------ the cabinet

# Where each part of the cabinet lies on its art (2048 x 2048), in pixels:
# x, y, width, height, from the top left. The side's front is on its right.
CABINET = {
    "SIDE": (0, 0, 902, 2048),
    "MARQUEE": (920, 0, 1120, 470),
    "BEZEL": (920, 480, 1120, 957),
    "CONTROL PANEL": (920, 1447, 720, 580),
    "KICK PANEL": (1650, 1447, 390, 541),
}
CABINET_SIZE = 2048


def cabinet_art(n=CABINET_SIZE, seed=21):
    """The cabinet's own art: a synthwave side - violet to pink, a striped sun,
    a grid to the horizon -, a lit marquee, the bezel, the control panel's
    deck and the kick panel."""
    img = np.zeros((n, n, 3))
    img[:] = 0.03
    # --- the side
    x, y, w, h = CABINET["SIDE"]
    Y, X = np.mgrid[0:h, 0:w]
    t = Y / h
    top, mid, bot = np.array([18, 6, 40]) / 255, np.array([120, 20, 140]) / 255, np.array([255, 70, 140]) / 255
    k = np.clip(t * 1.6, 0, 1)[..., None]
    k2 = np.clip((t - 0.62) / 0.38, 0, 1)[..., None]
    side = top * (1 - k) + mid * k
    side = side * (1 - k2) + bot * k2 * 0.6 + side * k2 * 0.4
    # the sun, behind the cabinet's middle, striped below its centre
    cx, cy, rad = w * 0.52, h * 0.52, w * 0.36
    d = np.hypot(X - cx, Y - cy)
    sun = d < rad
    stripes = (Y > cy) & (((Y - cy) // 22) % 2 == 1)
    sc = (np.array([255, 230, 90]) / 255 * (1 - (Y - cy + rad) / (2 * rad))[..., None]
          + np.array([255, 60, 160]) / 255 * ((Y - cy + rad) / (2 * rad))[..., None])
    side[sun & ~stripes] = sc[sun & ~stripes]
    # the grid on the ground below the horizon
    hor = int(h * 0.70)
    side[hor:] = np.array([16, 4, 34]) / 255
    sim = Image.fromarray(to8(side))
    dd = ImageDraw.Draw(sim)
    for kk in range(-10, 11):
        dd.line([(w / 2 + kk * 30, hor), (w / 2 + kk * 260, h)], fill=CYAN, width=4)
    for kk in range(1, 12):
        yy = hor + (h - hor) * (kk / 11) ** 2
        dd.line([(0, yy), (w, yy)], fill=CYAN, width=4)
    # a bold slash of colour across the top
    dd.polygon([(0, int(h * 0.10)), (w, int(h * 0.02)), (w, int(h * 0.07)), (0, int(h * 0.15))], fill=CYAN)
    dd.polygon([(0, int(h * 0.17)), (w, int(h * 0.09)), (w, int(h * 0.11)), (0, int(h * 0.19))], fill=PINK)
    img[y:y + h, x:x + w] = np.asarray(sim, float) / 255
    # --- the marquee (lit from behind)
    x, y, w, h = CABINET["MARQUEE"]
    m = np.zeros((h, w, 3))
    yy = np.linspace(0, 1, h)[:, None, None]
    m[:] = np.array([30, 6, 60]) / 255 * (1 - yy) + np.array([90, 10, 90]) / 255 * yy
    glow_text(m, "LARSON'S", w / 2, h * 0.30, 11, CYAN, 1.0)
    glow_text(m, "ARCADE", w / 2, h * 0.68, 17, PINK, 1.2)
    img[y:y + h, x:x + w] = m
    # --- the bezel: black glass with lines of colour round where the screen is
    x, y, w, h = CABINET["BEZEL"]
    b = np.zeros((h, w, 3))
    b[:] = 0.02
    bim = Image.fromarray(to8(b))
    bd = ImageDraw.Draw(bim)
    bd.rectangle([70, 80, w - 70, h - 80], outline=CYAN, width=6)
    bd.rectangle([52, 62, w - 52, h - 62], outline=PINK, width=4)
    b = np.asarray(bim, float) / 255
    glow_text(b, "1 OR 2 PLAYERS", w / 2, h - 32, 4, YELLOW, 0.6)
    img[y:y + h, x:x + w] = b
    # --- the control panel: from the front lip (bottom) to the deck's back (top)
    x, y, w, h = CABINET["CONTROL PANEL"]
    c = np.zeros((h, w, 3))
    c[:] = np.array([20, 12, 40]) / 255
    rr = rng(seed)
    for i in range(140):
        px, py = rr.integers(w), rr.integers(h)
        c[max(0, py - 1):py + 2, max(0, px - 1):px + 2] = np.array(NEON[rr.integers(len(NEON))]) / 255 * 0.8
    cim = Image.fromarray(to8(c))
    cd = ImageDraw.Draw(cim)
    cd.rectangle([0, 0, w - 1, int(h * 0.62)], outline=PINK, width=5)
    c = np.asarray(cim, float) / 255
    glow_text(c, "1P", w * 0.30, h * 0.10, 4, CYAN, 0.6)
    glow_text(c, "START", w * 0.62, h * 0.10, 4, YELLOW, 0.6)
    img[y:y + h, x:x + w] = c
    # --- the kick panel
    x, y, w, h = CABINET["KICK PANEL"]
    kk = np.zeros((h, w, 3))
    kk[:] = np.array([16, 8, 32]) / 255
    for j in range(0, h, 40):
        kk[j:j + 3] = np.array(VIOLET) / 255 * 0.7
    glow_text(kk, "PLAY", w / 2, h * 0.5, 9, PINK, 1.0)
    img[y:y + h, x:x + w] = kk
    return to8(img)


def cabinet_template(n=CABINET_SIZE):
    """The cabinet's art laid flat with each part outlined and named, a
    10 cm grid on each: paint over it (or over the art) and save it as
    arcade_cabinet_art.png to give the cabinet a look of its own."""
    img = np.ones((n, n, 3)) * 0.18
    im = Image.fromarray(to8(img))
    d = ImageDraw.Draw(im)
    # how many pixels a metre is in each part (the cabinet's sizes, cabinet.py)
    metres = {"SIDE": (0.82, 1.86), "MARQUEE": (0.62, 0.26), "BEZEL": (0.62, 0.53),
              "CONTROL PANEL": (0.62, 0.50), "KICK PANEL": (0.62, 0.86)}
    for name, (x, y, w, h) in CABINET.items():
        d.rectangle([x, y, x + w - 1, y + h - 1], fill=(235, 235, 240))
        mw, mh = metres[name]
        for k in range(1, int(mw * 10) + 1):
            gx = x + w * k / (mw * 10)
            d.line([(gx, y), (gx, y + h)], fill=(200, 205, 220), width=1)
        for k in range(1, int(mh * 10) + 1):
            gy = y + h * k / (mh * 10)
            d.line([(x, gy), (x + w, gy)], fill=(200, 205, 220), width=1)
        d.rectangle([x, y, x + w - 1, y + h - 1], outline=(255, 40, 140), width=6)
    img = np.asarray(im, float) / 255
    for name, (x, y, w, h) in CABINET.items():
        s = max(3, min(10, int(w * 0.8 / (len(name) * 6))))
        m = text_mask(name, s)
        paste_mask(img, m, int(x + w / 2 - m.shape[1] / 2), int(y + 30), (30, 30, 60))
    # what is where, on the side and the control panel
    x, y, w, h = CABINET["SIDE"]
    for label, fy in (("TOP", 0.06), ("FLOOR", 0.96)):
        m = text_mask(label, 4)
        paste_mask(img, m, int(x + w / 2 - m.shape[1] / 2), int(y + h * fy), (90, 90, 120))
    m = text_mask("FRONT", 4)
    m = np.rot90(m)
    paste_mask(img, m, int(x + w - 60), int(y + h / 2 - m.shape[0] / 2), (90, 90, 120))
    x, y, w, h = CABINET["CONTROL PANEL"]
    for label, fy in (("BACK", 0.12), ("DECK", 0.34), ("FRONT LIP", 0.70), ("UNDER", 0.86)):
        m = text_mask(label, 3)
        paste_mask(img, m, int(x + w / 2 - m.shape[1] / 2), int(y + h * fy + 30), (90, 90, 120))
    x, y, w, h = CABINET["BEZEL"]
    m = text_mask("SCREEN GOES HERE", 3)
    paste_mask(img, m, int(x + w / 2 - m.shape[1] / 2), int(y + h / 2), (90, 90, 120))
    return to8(img)


def cabinet_screen(w=1024, h=768, seed=31):
    """What the screen shows while no one plays: the attract mode - a title,
    stars, a high-score table and INSERT COIN."""
    r = rng(seed)
    img = np.zeros((h, w, 3))
    img[:] = np.array([2, 2, 10]) / 255
    for i in range(160):
        x, y = r.integers(w), r.integers(h)
        img[y:y + 3, x:x + 3] = 0.3 + 0.7 * r.random()
    glow_text(img, "COMING", w / 2, h * 0.18, 12, PINK, 1.0)
    glow_text(img, "SOON", w / 2, h * 0.33, 12, CYAN, 1.0)
    rows = [("1ST", "AAA", "099950"), ("2ND", "LAR", "087210"), ("3RD", "SON", "065400"), ("4TH", "ACE", "042000")]
    for i, (pos, name, score) in enumerate(rows):
        glow_text(img, f"{pos}  {name}  {score}", w / 2, h * (0.50 + i * 0.08), 5, NEON[i + 2], 0.4)
    glow_text(img, "INSERT COIN", w / 2, h * 0.88, 7, YELLOW, 1.0)
    # scanlines
    img[::4] *= 0.72
    return to8(img)


# The cabinet's own art: once it is in textures/, a run keeps it (it may be
# painted by hand), unless asked for new art.
PAINTED = ("arcade_cabinet_art.png", "arcade_cabinet_screen.png")


def write_all(out_dir=OUT, new_art=False):
    made = {
        "arcade_carpet.png": carpet,
        "arcade_wall.png": wall,
        "arcade_wainscot.png": wainscot,
        "arcade_ceiling.png": ceiling,
        "arcade_stage.png": stage,
        "arcade_hockey.png": hockey,
        "arcade_poster_drive.png": lambda: poster("drive"),
        "arcade_poster_robots.png": lambda: poster("robots"),
        "arcade_poster_space.png": lambda: poster("space"),
        "arcade_vending.png": vending,
        "arcade_tokens.png": token_front,
        "arcade_cabinet_art.png": cabinet_art,
        "arcade_cabinet_screen.png": cabinet_screen,
    }
    paths = {}
    for name, make in made.items():
        path = os.path.join(out_dir, name)
        if name in PAINTED and not new_art and os.path.isfile(path):
            paths[name] = path  # (kept as it is)
            continue
        paths[name] = save(make(), name, out_dir)
    paths["cabinet_template.png"] = save(cabinet_template(), "cabinet_template.png", out_dir)
    return paths


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = args[0] if args else OUT
    for name, path in write_all(out, new_art="--new-art" in sys.argv).items():
        print("wrote", path)
