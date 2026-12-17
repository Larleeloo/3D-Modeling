"""
The casino's textures, made with numpy and Pillow (no Blender needed): its
carpets, damask walls, mahogany, marble, the coffered ceiling and the dome's
painted sky; the tables' felts with their layouts printed on (Texas hold'em,
blackjack, craps, roulette and the big wheel's), the roulette wheel's numbers,
the big wheel's face, the slot machines' art (topper, the bezel round the
reels, the belly glass with what each pays, the cabinet's face), the symbols on
their reels and the glass over them, playing cards and chips, velvet, and the
paintings in their gilt frames; and for the game's own screen at the roulette
tables, the wheel's bowl, the layout to bet on and each stool's chips.

    python casino_art.py [out_dir]      # writes every texture (casino_room.py runs it)

Each maker returns a Pillow image. What tiles (carpets, walls, wood, marble)
carries on at one edge where it stops at the other. The lettering is Liberation
Serif, kept in fonts/ (SIL Open Font License, fonts/OFL.txt), so the textures
come out the same on any machine.
"""

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "textures")
FONTS = os.path.join(HERE, "fonts")

# the casino's colours
BURGUNDY = (112, 16, 30)
WINE = (66, 8, 18)
GOLD = (214, 170, 78)
GOLD_LIGHT = (250, 222, 140)
GOLD_DARK = (138, 96, 34)
TEAL = (18, 104, 104)
TEAL_DARK = (8, 52, 58)
CREAM = (238, 226, 202)
IVORY = (250, 244, 228)
FELT_GREEN = (22, 98, 56)
FELT_BLUE = (18, 56, 120)
PRINT = (240, 212, 112)         # the gold-yellow the felts' layouts are printed in
RED = (196, 22, 32)
BLACK = (18, 16, 18)
GREEN = (0, 128, 64)

_fonts = {}


def font(size, kind="bold"):
    """Liberation Serif in a size (pixels): bold, regular or italic."""
    key = (size, kind)
    if key not in _fonts:
        name = {"bold": "LiberationSerif-Bold.ttf", "regular": "LiberationSerif-Regular.ttf",
                "italic": "LiberationSerif-Italic.ttf"}[kind]
        _fonts[key] = ImageFont.truetype(os.path.join(FONTS, name), size)
    return _fonts[key]


def rng(seed):
    return np.random.default_rng(seed)


def noise(h, w, cells, seed, octaves=3):
    """Tileable value noise in 0..1."""
    return noise2(h, w, cells, max(1, round(cells * w / h)), seed, octaves)


def noise2(h, w, cy, cx, seed, octaves=3):
    """Tileable value noise in 0..1 with its own number of cells down (cy) and across (cx): few cells
    across and many down draws streaks along the width."""
    r = rng(seed)
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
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


def smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    """Colour a to colour b by t (an array): an (h, w, 3) float array."""
    a = np.asarray(a, float)
    b = np.asarray(b, float) if np.ndim(b) else np.full(3, float(b))
    t = np.asarray(t, float)[..., None]
    if a.ndim == 1:
        a = a[None, None, :]
    if b.ndim == 1:
        b = b[None, None, :]
    return a * (1 - t) + b * t


def to_image(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save(img, name, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    if name.endswith(".jpg"):
        img.convert("RGB").save(path, quality=90, optimize=True)
    else:
        img.save(path, optimize=True)
    return path


def down(img, size):
    """A picture drawn large, made its size (smooth edges)."""
    return img.resize(size, Image.LANCZOS)


def wrapped(u, v, cx, cy):
    """(dx, dy) from (cx, cy) to (u, v) the short way round a tile."""
    return (u - cx + 0.5) % 1.0 - 0.5, (v - cy + 0.5) % 1.0 - 0.5


def band(d, half, soft):
    """1 within half of 0 (|d|), falling to 0 over soft."""
    return 1.0 - smooth(half, half + soft, np.abs(d))


def inside(d, soft):
    """1 where d < 0, 0 where d > soft."""
    return 1.0 - smooth(-soft, soft, d)


# ------------------------------------------------------------------ the floors

def carpet(n=1024, base=BURGUNDY, ground=WINE, accent=TEAL, accent_dark=TEAL_DARK, gold=GOLD, seed=3):
    """The casino's carpet, a tile of it: great medallions (scalloped gold rings round eight teal
    petals and a gold star), rosettes between, gold scrolls with leaves joining them, a fine
    lattice in the ground, and the fibre's own speckle."""
    s = 2
    N = n * s
    v, u = np.mgrid[0:N, 0:N] / N
    px = 1.0 / N
    col = mix(base, ground, 0.0) * np.ones((N, N, 1))
    # the ground's lattice: fine diagonal lines a shade darker
    lat = np.minimum(np.abs(((u + v) * 12) % 1.0 - 0.5), np.abs(((u - v) * 12) % 1.0 - 0.5))
    col = mix(col, ground, 0.55 * smooth(0.06, 0.03, lat))
    # small gold four-pointed stars in the lattice's crossings
    for cx, cy in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)):
        dx, dy = wrapped(u, v, cx, cy)
        st = np.abs(dx) * np.abs(dy) * 900 + (dx * dx + dy * dy) * 60
        col = mix(col, gold, 0.85 * smooth(0.035, 0.02, st) * (np.hypot(dx, dy) < 0.05))
    # the scrolls: wavy gold lines on u, v = 0.25, 0.75, leaves along them
    for along, across in ((u, v), (v, u)):
        for c in (0.25, 0.75):
            wave = c + 0.022 * np.sin(2 * np.pi * along * 4)
            d = (across - wave + 0.5) % 1.0 - 0.5
            col = mix(col, gold, band(d, 0.0035, 2 * px))
            # leaves: teal ellipses either side, alternately
            ph = (along * 8) % 1.0
            side = np.where(((along * 8) // 1) % 2 == 0, 1.0, -1.0)
            lx = (ph - 0.5) / 0.22
            ly = (d - side * 0.018) / 0.010
            leaf = lx * lx + ly * ly
            col = mix(col, accent, inside(leaf - 1.0, 0.25))
            col = mix(col, gold, band(np.sqrt(np.maximum(leaf, 0)) - 1.0, 0.06, 0.08) * (leaf < 1.6))
    # the rosettes between the medallions
    for cx, cy in ((0.75, 0.25), (0.25, 0.75)):
        dx, dy = wrapped(u, v, cx, cy)
        r, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        edge = 0.075 * (0.55 + 0.45 * np.abs(np.cos(3 * a)))
        col = mix(col, ground, inside(r - 0.088, 2 * px))
        col = mix(col, GOLD_DARK, inside(r - edge, 2 * px))
        col = mix(col, gold, band(r - edge, 0.002, 2 * px))
        col = mix(col, accent, inside(r - 0.022, 2 * px))
        col = mix(col, gold, band(r - 0.03, 0.0025, 2 * px))
    # the medallions
    for cx, cy in ((0.25, 0.25), (0.75, 0.75)):
        dx, dy = wrapped(u, v, cx, cy)
        r, a = np.hypot(dx, dy), np.arctan2(dy, dx)
        rim = 0.175 * (1 + 0.05 * np.cos(16 * a))
        col = mix(col, ground, inside(r - rim, 2 * px))
        col = mix(col, gold, band(r - rim, 0.004, 2 * px))
        col = mix(col, gold, band(r - rim + 0.013, 0.0016, 2 * px))
        # sixteen gold beads inside the rim
        bead = np.hypot(r - (rim - 0.026), (((a / (2 * np.pi) * 16) % 1.0) - 0.5) * 2 * np.pi * r / 16)
        col = mix(col, gold, inside(bead - 0.005, 2 * px))
        # eight petals, teal, edged in gold, a darker vein down each
        petal = 0.145 * (0.42 + 0.58 * np.abs(np.cos(4 * a)) ** 0.8)
        col = mix(col, accent, inside(r - petal, 2 * px) * (r > 0.03))
        col = mix(col, gold, band(r - petal, 0.0022, 2 * px) * (r > 0.03))
        vein = np.abs(np.sin(4 * a)) * r
        col = mix(col, accent_dark, band(vein, 0.0018, 2 * px) * (r < petal - 0.01) * (r > 0.05))
        # the star in the middle, and its jewel
        star = 0.07 * (0.5 + 0.5 * np.abs(np.cos(4 * a + np.pi / 4)) ** 3)
        col = mix(col, gold, inside(r - star, 2 * px))
        col = mix(col, GOLD_LIGHT, inside(r - star * 0.55, 2 * px) * 0.6)
        col = mix(col, base, inside(r - 0.016, 2 * px))
        col = mix(col, gold, band(r - 0.016, 0.002, 2 * px))
    # the fibre: a speckle, a little light and dark
    fib = rng(seed).normal(0, 1, (N, N))
    fib = np.asarray(Image.fromarray(((fib * 18) + 128).clip(0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.7)), float) / 128 - 1
    col *= (1 + 0.10 * fib)[..., None]
    col *= (0.93 + 0.12 * noise(N, N, 6, seed + 1))[..., None]
    return down(to_image(col), (n, n))


def marble_field(h, w, seed, light=(236, 230, 218), vein=(150, 138, 124), gold_vein=(196, 160, 90), scale=1.0):
    """Marble: a light stone, soft grey veins wandering through it and now and then a gold one."""
    t1 = noise(h, w, 4, seed, 5)
    t2 = noise(h, w, 3, seed + 7, 4)
    v, u = np.mgrid[0:h, 0:w]
    u, v = u / w, v / h
    f = np.sin(2 * np.pi * (u * 2 * scale + v * 1 * scale + 3.2 * t1))
    veins = np.exp(-(f / 0.07) ** 2)
    f2 = np.sin(2 * np.pi * (u * 1 * scale - v * 2 * scale + 2.6 * t2))
    veins2 = np.exp(-(f2 / 0.035) ** 2)
    col = mix(light, (light[0] - 14, light[1] - 16, light[2] - 18), noise(h, w, 8, seed + 3, 4))
    col = mix(col, vein, np.clip(veins * 0.75 + veins2 * 0.35, 0, 1))
    g = np.exp(-(np.sin(2 * np.pi * (u * 3 * scale + v * 3 * scale + 1.8 * t2)) / 0.025) ** 2)
    col = mix(col, gold_vein, g * 0.6 * (noise(h, w, 2, seed + 11) > 0.55))
    return col


def marble(n=512, seed=21):
    """Cream marble, tiling."""
    return to_image(marble_field(n, n, seed))


def marble_floor(n=1024, seed=23):
    """Floor tiles of marble, cream and black in a chequer, two of each to a tile, with thin gold
    strips between them."""
    h = w = n
    cream = marble_field(h, w, seed)
    black = marble_field(h, w, seed + 40, light=(30, 28, 30), vein=(120, 112, 104), gold_vein=(170, 130, 60))
    v, u = np.mgrid[0:h, 0:w] / n
    chk = (((u * 2) // 1 + (v * 2) // 1) % 2)[..., None]
    col = cream * (1 - chk) + black * chk
    edge = np.minimum(np.abs(((u * 2) % 1.0) - 0.5), np.abs(((v * 2) % 1.0) - 0.5))
    col = mix(col, GOLD, smooth(0.493, 0.4975, edge))
    return to_image(col)


def medallion_floor(n=1024, seed=29):
    """The entrance's floor: a compass star of inlaid marble in a ring of gold, on cream marble."""
    s = 2
    N = n * s
    col = marble_field(N, N, seed, scale=0.6)
    black = marble_field(N, N, seed + 5, light=(34, 30, 32), vein=(110, 100, 96))
    red = marble_field(N, N, seed + 9, light=(126, 26, 34), vein=(80, 12, 20), gold_vein=(200, 150, 80))
    v, u = (np.mgrid[0:N, 0:N] + 0.5) / N - 0.5
    r, a = np.hypot(u, v) * 2, np.arctan2(v, u)
    px = 2.0 / N
    ring = (r > 0.86) & (r < 0.97)
    col = np.where(ring[..., None], black, col)
    col = mix(col, GOLD, band(r - 0.86, 0.004, px) + band(r - 0.97, 0.006, px))
    col = mix(col, GOLD, band(r - 0.915, 0.0025, px))
    # a sixteen-pointed star: eight long points in red, eight short in black, gold edges
    for k, (points, length, stone) in enumerate(((8, 0.84, red), (8, 0.56, black))):
        off = 0 if k == 0 else np.pi / 8
        aa = ((a - off) % (2 * np.pi / points)) - np.pi / points
        width = (length - r) / length * 0.42
        inside_star = (np.abs(aa) * r < width * np.tan(np.pi / points) * 2.0) & (r < length)
        half = np.where(aa > 0, 1.0, 0.78)[..., None]
        col = np.where(inside_star[..., None], stone * half + col * 0, col)
    col = mix(col, GOLD, inside(r - 0.12, px))
    col = mix(col, (240, 236, 226), inside(r - 0.08, px))
    col = mix(col, GOLD, band(r - 0.08, 0.004, px))
    return down(to_image(col), (n, n))


# ------------------------------------------------------------------ the walls and the ceiling

def damask(n=512, base=(118, 18, 32), motif=(140, 28, 42), line=(176, 128, 52), seed=5):
    """Damask wallpaper, a tile: a flame-topped lily with curling leaves, mirrored, in a richer red
    on the red, thinly edged in gold, a second one half a tile down and across (a half drop)."""
    s = 2
    N = n * s
    v, u = np.mgrid[0:N, 0:N] / N
    px = 1.0 / N
    col = np.ones((N, N, 1)) * np.array(base, float)

    def lily(cx, cy, sc):
        dx, dy = wrapped(u, v, cx, cy)
        x, y = np.abs(dx) / sc, dy / sc          # mirrored about its upright
        m = np.zeros_like(x)
        # the bud and the body
        m = np.maximum(m, inside(((x / 0.07) ** 2 + ((y + 0.02) / 0.13) ** 2) - 1, 0.15))
        # the flame on top
        fy = (y + 0.17) / 0.16
        flame = (fy > -1) & (fy < 0) & (x < 0.055 * (1 + fy) * (1 - 0.6 * np.sin(np.pi * (1 + fy))))
        m = np.maximum(m, flame.astype(float))
        # leaves curling out and down
        for ax, ay, rx, ry, tilt in ((0.11, 0.02, 0.10, 0.035, 0.6), (0.09, 0.12, 0.08, 0.03, -0.5),
                                     (0.16, -0.08, 0.06, 0.022, 1.1)):
            cs, sn = math.cos(tilt), math.sin(tilt)
            lx, ly = (x - ax) * cs + (y - ay) * sn, -(x - ax) * sn + (y - ay) * cs
            m = np.maximum(m, inside((lx / rx) ** 2 + (ly / ry) ** 2 - 1, 0.2))
        # curls: rings at the foot
        cr = np.hypot(x - 0.12, y - 0.2)
        m = np.maximum(m, band(cr - 0.045, 0.012, 2 * px / sc))
        m = np.maximum(m, inside(np.hypot(x - 0.12, y - 0.2) - 0.018, 2 * px / sc))
        # the stem below
        m = np.maximum(m, ((x < 0.012) & (y > 0.1) & (y < 0.3)).astype(float))
        return np.clip(m, 0, 1)

    m = np.maximum(lily(0.5, 0.48, 1.0), lily(0.0, 0.98, 1.0))
    # small diamonds between
    for cx, cy in ((0.0, 0.48), (0.5, 0.98)):
        dx, dy = wrapped(u, v, cx, cy)
        m = np.maximum(m, inside(np.abs(dx) / 0.03 + np.abs(dy) / 0.05 - 1, 0.1))
    col = mix(col, motif, m)
    edge = np.clip(np.abs(np.gradient(m, axis=0)) + np.abs(np.gradient(m, axis=1)), 0, 1) * 6
    col = mix(col, line, np.clip(edge, 0, 1) * 0.8)
    col *= (0.94 + 0.08 * noise(N, N, 8, seed))[..., None]
    return down(to_image(col), (n, n))


def wood_field(h, w, seed, dark=(66, 20, 12), light=(138, 52, 28), rings=5):
    """Mahogany: its grain along the width. A few broad rings pushed about by noise (the figure), long
    fine streaks along the grain over them, and short dark pores."""
    t = noise(h, w, 3, seed, 4)
    v, u = np.mgrid[0:h, 0:w]
    u, v = u / w, v / h
    g = 0.5 + 0.5 * np.sin(2 * np.pi * (v * rings + 1.8 * t + 0.25 * np.sin(2 * np.pi * u)))
    g = g ** 2.0
    streak = noise2(h, w, 72, 2, seed + 3, 3)
    pores = noise2(h, w, 192, 10, seed + 2, 2)
    col = mix(dark, light, np.clip(0.22 + 0.5 * g + 0.55 * (streak - 0.5), 0.0, 1.0))
    col *= (0.9 + 0.16 * pores)[..., None]
    return col


def wood(n=512, seed=7):
    """Polished mahogany, tiling."""
    return to_image(wood_field(n, n, seed))


def planks(n=512, seed=21, rows=8):
    """Floorboards of mahogany: rows boards up the texture, two boards along each row, their butt joints
    staggered, each board its own shade, dark seams between them."""
    one = wood_field(n, n, seed, rings=9)
    two = wood_field(n, n, seed + 5, rings=9)
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n
    row = np.minimum((v * rows).astype(int), rows - 1)
    r = rng(seed)
    offs = r.random(rows)
    shade = 0.82 + 0.3 * r.random(rows * 2)
    ju = (u - offs[row]) % 1.0
    k = row * 2 + (ju >= 0.5)
    col = np.where((k % 2 == 0)[..., None], one, two) * shade[k][..., None]
    fv = v * rows - row
    seam = (fv < 0.035) | (fv > 0.965) | (np.minimum(np.minimum(ju, np.abs(ju - 0.5)), 1.0 - ju) < 0.003)
    col = np.where(seam[..., None], col * 0.35, col)
    return to_image(col)


def wainscot(n=512, seed=9):
    """The panelling below the dado rail: a raised panel of mahogany in its frame, a gold line
    inlaid round the panel (a texture across is one panel; up, the panelling's height)."""
    col = wood_field(n, n, seed)
    cross = np.transpose(wood_field(n, n, seed + 1), (1, 0, 2))
    v, u = (np.mgrid[0:n, 0:n] + 0.5) / n
    frame = (u < 0.09) | (u > 0.91) | (v < 0.1) | (v > 0.9)
    rails = (v < 0.1) | (v > 0.9)
    # the stiles' grain runs up, the rails' and the panel's across
    col = np.where((frame & ~rails)[..., None], cross * 0.92, np.where(frame[..., None], col * 0.92, col))
    # the panel's bevel: light along its top and left, dark along its bottom and right
    dx = np.minimum(u - 0.09, 0.91 - u)
    dy = np.minimum(v - 0.1, 0.9 - v)
    bev = (~frame) & (np.minimum(dx, dy) < 0.035)
    lit = (u - 0.5) * 0.3 + (v - 0.5) * 0.3 < 0
    col = np.where((bev & lit)[..., None], col * 1.18, np.where(bev[..., None], col * 0.72, col))
    gold = (~frame) & (np.abs(np.minimum(dx, dy) - 0.06) < 0.0045)
    col = np.where(gold[..., None], np.array(GOLD, float), col)
    return to_image(col)


def coffer(n=512, seed=11):
    """A coffer of the ceiling: cream plaster, shaded deeper toward its middle, a gilt rosette in it
    and a gold bead round its edge."""
    s = 2
    N = n * s
    v, u = (np.mgrid[0:N, 0:N] + 0.5) / N - 0.5
    px = 1.0 / N
    col = np.ones((N, N, 1)) * np.array(CREAM, float)
    edge = np.maximum(np.abs(u), np.abs(v))
    col *= (1.0 - 0.18 * smooth(0.5, 0.2, edge))[..., None]
    col = mix(col, GOLD, band(edge - 0.44, 0.006, px))
    r, a = np.hypot(u, v), np.arctan2(v, u)
    petal = 0.16 * (0.55 + 0.45 * np.abs(np.cos(6 * a)))
    col = mix(col, GOLD, inside(r - petal, px * 2))
    col = mix(col, GOLD_LIGHT, inside(r - petal * 0.5, px * 2) * 0.7)
    col = mix(col, GOLD_DARK, band(r - petal, 0.0025, px * 2))
    col = mix(col, CREAM, inside(r - 0.03, px * 2))
    col = mix(col, GOLD, band(r - 0.03, 0.004, px * 2))
    col *= (0.96 + 0.06 * noise(N, N, 6, seed))[..., None]
    return down(to_image(col), (n, n))


def fresco(w=2048, h=512, seed=13):
    """The dome's painted sky, round it (across) and from its rim (bottom) to its top: blue deepening
    upward, warm clouds lit from below, gold stars high up, a band of gold leaf at the rim."""
    v, u = (np.mgrid[0:h, 0:w] + 0.5) / np.array([h, w])[:, None, None]
    up = 1 - v                                      # 0 at the rim, 1 at the top
    sky = mix((246, 196, 140), (120, 160, 214), smooth(0.0, 0.45, up))
    sky = mix(sky, (32, 54, 120), smooth(0.45, 1.0, up))
    cl = noise(h, w, 5, seed, 5)
    cl2 = noise(h, w, 9, seed + 1, 3)
    cloud = smooth(0.52, 0.68, cl * 0.8 + cl2 * 0.2) * (1 - smooth(0.55, 0.8, up))
    lit = mix((255, 236, 210), (236, 170, 150), smooth(0.3, 0.0, cl2))
    sky = mix(sky, lit, cloud * 0.9)
    stars = (rng(seed + 2).random((h, w)) > 0.9985) & (up > 0.6)
    img = to_image(sky)
    d = ImageDraw.Draw(img)
    ys, xs = np.nonzero(stars)
    for y, x in zip(ys, xs):
        rr = 2 + (x * 7 + y * 3) % 3
        d.polygon([(x, y - rr * 2), (x + rr * 0.5, y - rr * 0.5), (x + rr * 2, y), (x + rr * 0.5, y + rr * 0.5),
                   (x, y + rr * 2), (x - rr * 0.5, y + rr * 0.5), (x - rr * 2, y), (x - rr * 0.5, y - rr * 0.5)],
                  fill=GOLD_LIGHT)
    d.rectangle([0, h - 34, w, h], fill=GOLD)
    d.rectangle([0, h - 38, w, h - 34], fill=GOLD_DARK)
    for k in range(64):
        x = (k + 0.5) * w / 64
        d.ellipse([x - 6, h - 23, x + 6, h - 11], fill=GOLD_LIGHT, outline=GOLD_DARK)
    return img


def velvet(w=256, h=512, base=(120, 10, 24), seed=15):
    """Velvet drapes: deep red in soft folds, a gold fringe along the foot."""
    v, u = (np.mgrid[0:h, 0:w] + 0.5) / np.array([h, w])[:, None, None]
    t = noise(h, w, 4, seed, 3)
    fold = 0.5 + 0.5 * np.cos(2 * np.pi * (u * 5 + 0.25 * t))
    col = mix((base[0] * 0.35, base[1] * 0.35, base[2] * 0.35), base, fold ** 1.3)
    col = mix(col, (min(255, base[0] * 1.6), base[1] * 1.6, base[2] * 1.6), smooth(0.85, 1.0, fold) * 0.35)
    fringe = v > 0.94
    tass = (np.sin(2 * np.pi * u * 24) > 0) & (v > 0.955)
    col = np.where(fringe[..., None], np.array(GOLD_DARK, float), col)
    col = np.where(tass[..., None], np.array(GOLD, float), col)
    return to_image(col)


def painting(kind, w=512, h=384, seed=17):
    """A painting for a gilt frame: a landscape at sunset, or a harbour at night; laid on in
    strokes."""
    v, u = (np.mgrid[0:h, 0:w] + 0.5) / np.array([h, w])[:, None, None]
    t = noise(h, w, 6, seed, 4)
    if kind == "sunset":
        sky = mix((252, 196, 110), (210, 90, 70), smooth(0.65, 0.2, v))
        sky = mix(sky, (70, 50, 110), smooth(0.25, 0.0, v))
        sun = np.hypot((u - 0.62) * w / h, v - 0.52)
        sky = mix(sky, (255, 240, 190), smooth(0.09, 0.04, sun))
        hills = 0.55 + 0.05 * np.sin(u * 7 + 1) + 0.04 * noise(h, w, 3, seed + 1)[:, :] - 0.02
        far = (v > hills)
        col = np.where(far[..., None], mix((90, 70, 100), (60, 50, 70), t), sky)
        lake = v > 0.72
        refl = mix((230, 150, 90), (90, 70, 110), smooth(0.72, 1.0, v))
        col = np.where(lake[..., None], refl * (0.85 + 0.2 * np.sin(v * 140 + t * 6))[..., None], col)
        near = v > 0.82 + 0.05 * np.sin(u * 11) + 0.04 * t
        col = np.where(near[..., None], mix((40, 54, 30), (20, 30, 18), t), col)
    else:
        sky = mix((20, 28, 70), (60, 70, 120), smooth(0.0, 0.6, v))
        moon = np.hypot((u - 0.25) * w / h, v - 0.22)
        sky = mix(sky, (250, 246, 220), smooth(0.07, 0.05, moon))
        sky = mix(sky, (120, 130, 170), smooth(0.2, 0.07, moon) * 0.4)
        col = sky
        city = v > 0.5 + 0.12 * (((u * 14) // 1 * 7.31) % 1) * (np.sin(u * 3) * 0.3 + 0.7)
        col = np.where(city[..., None], np.array((16, 18, 34), float), col)
        lights = city & (rng(seed).random((h, w)) > 0.985) & (v < 0.66)
        col = np.where(lights[..., None], np.array((255, 214, 120), float), col)
        sea = v > 0.66
        col = np.where(sea[..., None], mix((14, 20, 50), (40, 44, 80), t) * (0.9 + 0.2 * np.sin(v * 160 + t * 9))[
            ..., None], col)
        # the moon's path on the water: short broken glints, spreading toward the shore
        spread = 0.02 + 0.12 * (v - 0.66)
        wob = 0.012 * np.sin(v * 90 + t * 8)
        near = smooth(spread, spread * 0.25, np.abs(u - 0.25 + wob))
        dash = noise(h, w, 48, seed + 7, 1)
        ripple = 0.5 + 0.5 * np.sin(v * 300 + t * 10 + dash * 9)
        glint = sea * near * smooth(0.6, 0.9, ripple) * (0.6 + 0.4 * dash)
        col = mix(col, (232, 224, 190), np.clip(glint * 1.3, 0, 1))
    strokes = noise(h, w, 40, seed + 5, 2)
    col *= (0.9 + 0.2 * strokes)[..., None]
    return to_image(col)


# ------------------------------------------------------------------ lettering

def text_size(d, text, f):
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    return r - l, b - t, l, t


def centred(d, x, y, text, f, fill, stroke=0, stroke_fill=None):
    w, h, l, t = text_size(d, text, f)
    d.text((x - w / 2 - l, y - h / 2 - t), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)


def arc_text(img, text, cx, cy, r, mid, f, fill, outward=False, spacing=1.0):
    """Lettering along a circle round (cx, cy), radius r, centred on angle mid (radians, 0 along +x,
    counted toward +y): its tops toward the middle (the felt's arcs read from the players' side) or,
    outward, away from it."""
    d = ImageDraw.Draw(img)
    widths = [text_size(d, ch, f)[0] + (f.size * 0.08) for ch in text]
    widths = [w if ch != " " else f.size * 0.3 for w, ch in zip(widths, text)]
    total = sum(widths) * spacing
    sign = -1 if outward else 1
    a = mid + sign * total / r / 2
    for ch, w in zip(text, widths):
        step = w * spacing / r
        ac = a - sign * step / 2
        if ch != " ":
            size = int(f.size * 1.6)
            tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            centred(ImageDraw.Draw(tile), size / 2, size / 2, ch, f, fill)
            # its foot toward the rim (outward: toward the middle), turned to the circle
            deg = math.degrees(ac) + (-90 if not outward else 90)
            tile = tile.rotate(-deg, resample=Image.BICUBIC, expand=False)
            x, y = cx + r * math.cos(ac), cy + r * math.sin(ac)
            img.alpha_composite(tile, (int(x - size / 2), int(y - size / 2)))
        a -= sign * step


def felt(w, h, color=FELT_GREEN, seed=31):
    """Baize: the colour, a fine nap, a little lighter and darker in patches."""
    nap = rng(seed).normal(0, 1, (h, w))
    nap = np.asarray(Image.fromarray(((nap * 20) + 128).clip(0, 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.6)), float) / 128 - 1
    col = np.ones((h, w, 1)) * np.array(color, float)
    col *= (1 + 0.06 * nap)[..., None]
    col *= (0.95 + 0.08 * noise(h, w, 5, seed + 1))[..., None]
    return to_image(col).convert("RGBA")


def crest(d, cx, cy, r, line=PRINT, w=3):
    """The casino's crest: LC in a ring of laurels."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=line, width=w)
    d.ellipse([cx - r * 0.86, cy - r * 0.86, cx + r * 0.86, cy + r * 0.86], outline=line, width=max(1, w // 2))
    for k in range(18):
        a = 2 * math.pi * k / 18
        for side in (-1, 1):
            x, y = cx + math.cos(a) * r * 0.93, cy + math.sin(a) * r * 0.93
            d.ellipse([x - r * 0.05, y - r * 0.05, x + r * 0.05, y + r * 0.05], fill=line)
    centred(d, cx, cy, "LC", font(int(r * 0.9)), line)


# ------------------------------------------------------------------ the felts

def felt_poker(w=2048, h=1024):
    """Texas hold'em: blue baize for the oval inside the rail (the whole texture over it), the
    betting line round it, the name and the crest, the community cards' places."""
    s = 2
    img = felt(w * s, h * s, FELT_BLUE, seed=33)
    d = ImageDraw.Draw(img)
    W, H = w * s, h * s
    for inset, width in ((0.13, 10), (0.15, 4)):
        d.ellipse([W * inset * 0.62, H * inset, W * (1 - inset * 0.62), H * (1 - inset)], outline=PRINT, width=width)
    centred(d, W / 2, H * 0.30, "TEXAS HOLD'EM", font(int(H * 0.085)), PRINT)
    centred(d, W / 2, H * 0.385, "LARSON'S CASINO", font(int(H * 0.04), "italic"), PRINT)
    crest(d, W / 2, H * 0.71, H * 0.085, PRINT, 6)
    cw, ch = H * 0.095, H * 0.135
    for k in range(5):
        x = W / 2 + (k - 2) * cw * 1.25
        d.rounded_rectangle([x - cw / 2, H * 0.52 - ch / 2, x + cw / 2, H * 0.52 + ch / 2], radius=10,
                            outline=(PRINT[0], PRINT[1], PRINT[2], 150), width=4)
    return down(img, (w, h)).convert("RGB")


def felt_blackjack(w=2048, h=1024):
    """Blackjack: green baize for the half-moon (the dealer's straight edge along the top, its middle
    the circle's centre; the arc reaches the foot), printed as a casino's is."""
    s = 2
    img = felt(w * s, h * s, FELT_GREEN, seed=35)
    d = ImageDraw.Draw(img)
    W, H = w * s, h * s
    cx, cy, R = W / 2, 0.0, H * 0.98
    arc_text(img, "BLACKJACK PAYS 3 TO 2", cx, cy, R * 0.40, math.pi / 2, font(int(H * 0.07)), PRINT + (255,))
    arc_text(img, "Dealer must draw to 16 and stand on all 17s", cx, cy, R * 0.50, math.pi / 2,
             font(int(H * 0.034), "italic"), (236, 236, 226, 255))
    for rr in (R * 0.57, R * 0.67):
        d.arc([cx - rr, cy - rr, cx + rr, cy + rr], 25, 155, fill=PRINT, width=6)
    arc_text(img, "INSURANCE PAYS 2 TO 1", cx, cy, R * 0.62, math.pi / 2, font(int(H * 0.045)), PRINT + (255,))
    for k in range(7):
        a = math.radians(35 + 110 * k / 6)
        x, y = cx + math.cos(a) * R * 0.82, cy + math.sin(a) * R * 0.82
        rr = H * 0.055
        d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=PRINT, width=6)
        d.ellipse([x - rr * 0.78, y - rr * 0.78, x + rr * 0.78, y + rr * 0.78], outline=(236, 236, 226), width=3)
    crest(d, cx, H * 0.16, H * 0.07, PRINT, 5)
    return down(img, (w, h)).convert("RGB")


def felt_roulette(w=2048, h=1024):
    """Roulette's layout (the felt beside the wheel): 0 and 00, the numbers in three rows of twelve
    on red and black, the columns' 2 to 1, the dozens, and the even-money bets under them; the
    players stand along the foot (the texture's bottom)."""
    s = 2
    img = felt(w * s, h * s, FELT_GREEN, seed=37)
    d = ImageDraw.Draw(img)
    W, H = w * s, h * s
    reds = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}
    x0, x1 = W * 0.13, W * 0.86
    y0, y1 = H * 0.08, H * 0.58
    cw, ch = (x1 - x0) / 12, (y1 - y0) / 3
    lw = 6
    fnum = font(int(ch * 0.5))
    for n in range(1, 37):
        c, row = (n - 1) // 3, 2 - (n - 1) % 3
        bx, by = x0 + c * cw, y0 + row * ch
        fill = RED if n in reds else BLACK
        d.rectangle([bx, by, bx + cw, by + ch], outline=(236, 236, 226), width=lw)
        d.ellipse([bx + cw * 0.18, by + ch * 0.16, bx + cw * 0.82, by + ch * 0.84], fill=fill)
        centred(d, bx + cw / 2, by + ch / 2, str(n), fnum, (250, 248, 240))
    # 0 and 00
    zx = W * 0.04
    d.polygon([(x0, y0), (x0, y0 + ch * 1.5), (zx, y0 + ch * 1.5), (zx, y0 + ch * 0.4)], outline=(236, 236, 226),
              width=lw)
    d.polygon([(x0, y0 + ch * 1.5), (x0, y1), (zx, y1 - ch * 0.4), (zx, y0 + ch * 1.5)], outline=(236, 236, 226),
              width=lw)
    centred(d, (x0 + zx) / 2, y0 + ch * 0.8, "0", fnum, (90, 230, 140))
    centred(d, (x0 + zx) / 2, y0 + ch * 2.2, "00", fnum, (90, 230, 140))
    # the columns
    for row in range(3):
        by = y0 + row * ch
        d.rectangle([x1, by, x1 + cw, by + ch], outline=(236, 236, 226), width=lw)
        centred(d, x1 + cw / 2, by + ch / 2, "2 to 1", font(int(ch * 0.26)), PRINT)
    # the dozens
    dy0, dy1 = y1, y1 + ch * 0.8
    for k, label in enumerate(("1st 12", "2nd 12", "3rd 12")):
        bx = x0 + k * cw * 4
        d.rectangle([bx, dy0, bx + cw * 4, dy1], outline=(236, 236, 226), width=lw)
        centred(d, bx + cw * 2, (dy0 + dy1) / 2, label, font(int(ch * 0.4)), PRINT)
    # the even money
    ey0, ey1 = dy1, dy1 + ch * 0.8
    for k, label in enumerate(("1 to 18", "EVEN", "RED", "BLACK", "ODD", "19 to 36")):
        bx = x0 + k * cw * 2
        d.rectangle([bx, ey0, bx + cw * 2, ey1], outline=(236, 236, 226), width=lw)
        mx, my = bx + cw, (ey0 + ey1) / 2
        if label in ("RED", "BLACK"):
            rw, rh = cw * 0.7, (ey1 - ey0) * 0.36
            d.polygon([(mx - rw, my), (mx, my - rh), (mx + rw, my), (mx, my + rh)],
                      fill=RED if label == "RED" else BLACK, outline=(236, 236, 226))
        else:
            centred(d, mx, my, label, font(int(ch * 0.34)), PRINT)
    centred(d, W * 0.5, H * 0.93, "LARSON'S CASINO  ·  DOUBLE ZERO", font(int(H * 0.045), "italic"), PRINT)
    return down(img, (w, h)).convert("RGB")


def felt_craps(w=2048, h=1024):
    """Craps: the bed's layout, the same at both ends (the pass line round them, don't pass, come, the
    field, the place numbers, big 6 and 8) with the propositions in the middle."""
    s = 2
    img = felt(w * s, h * s, FELT_GREEN, seed=39)
    d = ImageDraw.Draw(img)
    W, H = w * s, h * s
    white = (238, 238, 228)
    lw = 6
    f_big = font(int(H * 0.075))
    f_mid = font(int(H * 0.05))
    f_small = font(int(H * 0.034))

    def end(flip):
        # coordinates in a frame where the end is at the left: x 0..0.42 W
        def X(x):
            return W - x if flip else x

        def box(x0, y0, x1, y1, **kw):
            xa, xb = sorted((X(x0), X(x1)))
            d.rectangle([xa, y0, xb, y1], outline=white, width=lw, **kw)

        # the pass line: a band along the foot and up the end
        d.line([(X(W * 0.02), H * 0.06), (X(W * 0.02), H * 0.94), (X(W * 0.40), H * 0.94)], fill=white, width=lw)
        d.line([(X(W * 0.07), H * 0.06), (X(W * 0.07), H * 0.84), (X(W * 0.40), H * 0.84)], fill=white, width=lw)
        centred(d, X(W * 0.23), H * 0.89, "PASS LINE", f_mid, white)
        # don't pass bar
        box(W * 0.07, H * 0.74, W * 0.40, H * 0.84)
        centred(d, X(W * 0.23), H * 0.79, "DON'T PASS BAR", f_small, white)
        # the field
        box(W * 0.07, H * 0.52, W * 0.40, H * 0.74)
        centred(d, X(W * 0.235), H * 0.59, "2 · 3 · 4 · 9 · 10 · 11 · 12", f_mid, PRINT)
        centred(d, X(W * 0.235), H * 0.68, "FIELD", f_big, white)
        # come
        box(W * 0.07, H * 0.33, W * 0.40, H * 0.52)
        centred(d, X(W * 0.235), H * 0.425, "COME", font(int(H * 0.12)), RED)
        # the place numbers along the far side
        for k, label in enumerate(("4", "5", "SIX", "8", "NINE", "10")):
            bx0 = W * 0.07 + k * (W * 0.33 / 6)
            box(bx0, H * 0.06, bx0 + W * 0.33 / 6, H * 0.33)
            centred(d, X(bx0 + W * 0.33 / 12), H * 0.2, label, f_mid if len(label) > 2 else f_big, white)
        # big 6 and 8, in the corner
        cx, cy = X(W * 0.045), H * 0.2
        centred(d, cx, cy, "6", f_mid, RED)
        centred(d, cx, cy + H * 0.08, "8", f_mid, RED)

    end(False)
    end(True)
    # the propositions in the middle
    px0, px1, py0, py1 = W * 0.42, W * 0.58, H * 0.08, H * 0.92
    d.rectangle([px0, py0, px1, py1], outline=PRINT, width=lw)
    centred(d, W / 2, H * 0.14, "SEVEN 4 TO 1", f_small, RED)
    d.line([(px0, H * 0.19), (px1, H * 0.19)], fill=PRINT, width=lw - 2)
    pips = {2: [(0.3, 0.3), (0.7, 0.7)], 3: [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)],
            4: [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)],
            5: [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)]}

    def die(x, y, sz, n):
        d.rounded_rectangle([x, y, x + sz, y + sz], radius=sz * 0.18, fill=(245, 240, 230), outline=(30, 30, 30))
        for px, py in pips[n]:
            rr = sz * 0.09
            d.ellipse([x + px * sz - rr, y + py * sz - rr, x + px * sz + rr, y + py * sz + rr], fill=(200, 20, 30))

    sz = H * 0.07
    for k, n in enumerate((3, 5, 2, 4)):
        col, row = k % 2, k // 2
        bx = px0 + (0.08 + col * 0.46) * (px1 - px0)
        by = H * 0.22 + row * H * 0.17
        die(bx, by, sz, n)
        die(bx + sz * 1.1, by, sz, n)
        centred(d, bx + sz * 1.05, by + sz * 1.45, "9 TO 1" if n in (3, 5) else "7 TO 1", f_small, PRINT)
    d.line([(px0, H * 0.57), (px1, H * 0.57)], fill=PRINT, width=lw - 2)
    centred(d, W / 2, H * 0.62, "ANY CRAPS 7 TO 1", f_small, RED)
    for k, label in enumerate(("2", "3", "11", "12")):
        cx = px0 + (0.15 + 0.233 * k) * (px1 - px0)
        rr = H * 0.04
        d.ellipse([cx - rr, H * 0.72 - rr, cx + rr, H * 0.72 + rr], outline=white, width=4)
        centred(d, cx, H * 0.72, label, f_small, white)
    for k, (label, col) in enumerate((("C", white), ("E", RED))):
        cx = px0 + (0.3 + 0.4 * k) * (px1 - px0)
        rr = H * 0.045
        d.ellipse([cx - rr, H * 0.84 - rr, cx + rr, H * 0.84 + rr], outline=PRINT, width=4)
        centred(d, cx, H * 0.84, label, f_mid, col)
    return down(img, (w, h)).convert("RGB")


def felt_wheel(w=1024, h=512):
    """The big wheel's betting layout: a box for each sign on the wheel, a banknote in it, and what
    it pays."""
    s = 2
    img = felt(w * s, h * s, FELT_GREEN, seed=41)
    d = ImageDraw.Draw(img)
    W, H = w * s, h * s
    signs = [("$1", "1 TO 1", (232, 222, 170)), ("$2", "2 TO 1", (170, 206, 236)), ("$5", "5 TO 1", (240, 170, 190)),
             ("$10", "10 TO 1", (176, 230, 170)), ("$20", "20 TO 1", (206, 180, 240)),
             ("★", "45 TO 1", (30, 26, 24)), ("LC", "45 TO 1", GOLD)]
    bw = W * 0.86 / len(signs)
    x0 = W * 0.07
    for k, (sign, pays, colour) in enumerate(signs):
        bx = x0 + k * bw
        d.rectangle([bx, H * 0.2, bx + bw, H * 0.8], outline=PRINT, width=6)
        d.rounded_rectangle([bx + bw * 0.12, H * 0.3, bx + bw * 0.88, H * 0.58], radius=12, fill=colour,
                            outline=(250, 248, 240), width=3)
        f = font(int(H * 0.13)) if sign != "★" else ImageFont.truetype(os.path.join(FONTS, "LiberationSerif-Bold.ttf"), int(H * 0.15))
        centred(d, bx + bw / 2, H * 0.44, sign if sign != "★" else "JOKER",
                f if sign != "★" else font(int(H * 0.07)), GOLD_LIGHT if sign in ("★", "LC") else (40, 40, 40))
        centred(d, bx + bw / 2, H * 0.69, pays, font(int(H * 0.06)), PRINT)
    centred(d, W / 2, H * 0.1, "THE BIG SIX", font(int(H * 0.09)), PRINT)
    centred(d, W / 2, H * 0.9, "LARSON'S CASINO", font(int(H * 0.06), "italic"), PRINT)
    return down(img, (w, h)).convert("RGB")


# ------------------------------------------------------------------ the wheels

ROULETTE_ORDER = [0, 28, 9, 26, 30, 11, 7, 20, 32, 17, 5, 22, 34, 15, 3, 24, 36, 13, 1, -1, 27, 10, 25, 29, 12, 8,
                  19, 31, 18, 6, 21, 33, 16, 4, 23, 35, 14, 2]       # (-1: 00)
ROULETTE_REDS = {1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36}


def roulette_wheel(n=1024):
    """The roulette wheel's turning part seen from above, round the texture's middle (out to its edge:
    the wheel's radius): wood round the turret, gold diamonds, the pockets, the numbers on red, black
    and green, and a gold rim."""
    s = 2
    N = n * s
    img = Image.new("RGB", (N, N), (60, 26, 14))
    wood_img = to_image(wood_field(N, N, 51, dark=(80, 30, 14), light=(150, 74, 34), rings=30))
    img.paste(wood_img)
    d = ImageDraw.Draw(img)
    c = N / 2
    R = N / 2
    k = len(ROULETTE_ORDER)

    def wedge(r0, r1, a0, a1, fill):
        pts = [(c + r0 * math.cos(a), c + r0 * math.sin(a)) for a in np.linspace(a0, a1, 6)]
        pts += [(c + r1 * math.cos(a), c + r1 * math.sin(a)) for a in np.linspace(a1, a0, 6)]
        d.polygon(pts, fill=fill)

    def colour(num):
        return (0, 120, 60) if num in (0, -1) else (RED if num in ROULETTE_REDS else BLACK)

    step = 2 * math.pi / k
    for i, num in enumerate(ROULETTE_ORDER):
        a0, a1 = i * step - step / 2, i * step + step / 2
        wedge(R * 0.80, R * 0.94, a0, a1, colour(num))           # the numbers' ring
        wedge(R * 0.64, R * 0.80, a0, a1, tuple(int(v * 0.6) for v in colour(num)))     # the pockets
    for i in range(k):
        a = i * step - step / 2
        d.line([(c + R * 0.64 * math.cos(a), c + R * 0.64 * math.sin(a)),
                (c + R * 0.94 * math.cos(a), c + R * 0.94 * math.sin(a))], fill=GOLD_LIGHT, width=5)
    for rr, wdt in ((R * 0.64, 8), (R * 0.80, 6), (R * 0.94, 10)):
        d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=GOLD, width=wdt)
    d.ellipse([c - R * 0.995, c - R * 0.995, c + R * 0.995, c + R * 0.995], outline=GOLD_DARK, width=int(R * 0.05))
    # the numbers, upright toward the rim
    fnum = font(int(R * 0.085))
    for i, num in enumerate(ROULETTE_ORDER):
        a = i * step
        label = "00" if num == -1 else str(num)
        size = int(R * 0.2)
        tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        centred(ImageDraw.Draw(tile), size / 2, size / 2, label, fnum, (250, 248, 240))
        tile = tile.rotate(-math.degrees(a) - 90, resample=Image.BICUBIC)
        x, y = c + R * 0.87 * math.cos(a), c + R * 0.87 * math.sin(a)
        img.paste(tile, (int(x - size / 2), int(y - size / 2)), tile)
    # gold diamonds on the wood inside, and spokes
    for i in range(8):
        a = i * math.pi / 4
        x, y = c + R * 0.5 * math.cos(a), c + R * 0.5 * math.sin(a)
        dl, dw = R * 0.07, R * 0.03
        ca, sa = math.cos(a), math.sin(a)
        d.polygon([(x + ca * dl, y + sa * dl), (x - sa * dw, y + ca * dw), (x - ca * dl, y - sa * dl),
                   (x + sa * dw, y - ca * dw)], fill=GOLD)
    for i in range(4):
        a = i * math.pi / 2 + math.pi / 4
        d.line([(c + R * 0.16 * math.cos(a), c + R * 0.16 * math.sin(a)),
                (c + R * 0.6 * math.cos(a), c + R * 0.6 * math.sin(a))], fill=GOLD_DARK, width=10)
    d.ellipse([c - R * 0.16, c - R * 0.16, c + R * 0.16, c + R * 0.16], fill=GOLD, outline=GOLD_DARK, width=8)
    return down(img, (n, n))


BIG_SIX = ["LC", "$1", "$2", "$1", "$5", "$1", "$2", "$1", "$10", "$1", "$2", "$1", "$5", "$1", "$20", "$1", "$2",
           "$1", "$5", "$2", "$1", "$10", "$1", "$2", "$1", "$2", "$5", "★", "$1", "$2", "$1", "$5", "$1", "$2",
           "$1", "$10", "$1", "$2", "$1", "$5", "$1", "$2", "$20", "$1", "$2", "$1", "$5", "$1", "$10", "$1", "$2",
           "$1", "$2", "$1"]
assert len(BIG_SIX) == 54


def big_six(n=2048):
    """The big wheel's face, round the texture's middle (to its edge: the wheel's radius): fifty-four
    wedges, each a banknote's colour with what it is ($1, $2, $5, $10, $20, the joker's star and the
    casino's crest), gold lines between, a gold sunburst in the hub."""
    s = 1
    N = n * s
    img = Image.new("RGB", (N, N), GOLD_DARK)
    d = ImageDraw.Draw(img)
    c = R = N / 2
    colours = {"$1": (236, 226, 176), "$2": (176, 210, 238), "$5": (240, 176, 196), "$10": (180, 232, 176),
               "$20": (210, 186, 242), "★": (24, 22, 26), "LC": (226, 180, 80)}
    k = len(BIG_SIX)
    step = 2 * math.pi / k
    for i, sign in enumerate(BIG_SIX):
        a0, a1 = i * step - step / 2, i * step + step / 2
        pts = [(c + R * 0.2 * math.cos(a), c + R * 0.2 * math.sin(a)) for a in np.linspace(a0, a1, 4)]
        pts += [(c + R * 0.95 * math.cos(a), c + R * 0.95 * math.sin(a)) for a in np.linspace(a1, a0, 8)]
        d.polygon(pts, fill=colours[sign])
    for i in range(k):
        a = i * step - step / 2
        d.line([(c + R * 0.2 * math.cos(a), c + R * 0.2 * math.sin(a)),
                (c + R * 0.95 * math.cos(a), c + R * 0.95 * math.sin(a))], fill=GOLD, width=6)
    d.ellipse([c - R * 0.95, c - R * 0.95, c + R * 0.95, c + R * 0.95], outline=GOLD, width=14)
    for i, sign in enumerate(BIG_SIX):
        a = i * step
        size = int(R * 0.6)
        tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        dark = (40, 40, 40)
        if sign == "★":
            # the joker: a gold star
            sx, sy, sr = size / 2, size / 2, size * 0.13
            pts = [(sx + (sr if j % 2 == 0 else sr * 0.42) * math.cos(-math.pi / 2 + j * math.pi / 5),
                    sy + (sr if j % 2 == 0 else sr * 0.42) * math.sin(-math.pi / 2 + j * math.pi / 5)) for j in range(10)]
            td.polygon(pts, fill=GOLD_LIGHT)
        else:
            # the value (or the crest's LC) written along the wedge, reading from the hub out: the
            # wedges are too narrow for it across
            ink = (90, 20, 30) if sign == "LC" else dark
            centred(td, size / 2, size / 2, sign, font(int(R * 0.075)), ink)
            # a banknote's frame round it
            tw = text_size(td, sign, font(int(R * 0.075)))[0]
            td.rounded_rectangle([size / 2 - tw / 2 - R * 0.025, size / 2 - R * 0.032,
                                  size / 2 + tw / 2 + R * 0.025, size / 2 + R * 0.032], radius=6,
                                 outline=ink, width=3)
        tile = tile.rotate(-math.degrees(a), resample=Image.BICUBIC)
        x, y = c + R * 0.62 * math.cos(a), c + R * 0.62 * math.sin(a)
        img.paste(tile, (int(x - size / 2), int(y - size / 2)), tile)
    # the hub: a sunburst
    for i in range(24):
        a0 = i * math.pi / 12
        fill = GOLD_LIGHT if i % 2 == 0 else GOLD
        d.polygon([(c, c), (c + R * 0.2 * math.cos(a0), c + R * 0.2 * math.sin(a0)),
                   (c + R * 0.2 * math.cos(a0 + math.pi / 12), c + R * 0.2 * math.sin(a0 + math.pi / 12))], fill=fill)
    d.ellipse([c - R * 0.07, c - R * 0.07, c + R * 0.07, c + R * 0.07], fill=(110, 16, 30), outline=GOLD_LIGHT, width=8)
    d.ellipse([c - R * 0.2, c - R * 0.2, c + R * 0.2, c + R * 0.2], outline=GOLD_DARK, width=10)
    return img


# ------------------------------------------------------------------ slot machines

# The game's casino/Reels.java plays the reels these pictures are of: the symbols in its order (SLOT_SYMBOLS:
# the cells of slot_symbols.png, four to a row, then a blurred cell for a reel turning too fast to see), and
# each theme's pays as its THEMES have them (the belly glass says what pays) - change the two together.
SLOT_SYMBOLS = ["blank", "seven", "bar", "double_bar", "triple_bar", "cherry", "bell", "lemon", "plum", "coin",
                "diamond", "star", "horseshoe", "clover", "grapes", "gold_bar", "crown", "melon"]
SLOT_CELL = (320, 216)          # a symbol's cell (the reels' tiles are 0.149 x 0.1035 m: about the same shape)
SLOT_COLS, SLOT_ROWS = 4, 5
REEL_IVORY = (248, 243, 230)
# the five lines' colours, 1 to 5 (the game's mp/SlotPanel draws them the same)
SLOT_LINES = [(232, 44, 44), (250, 192, 40), (54, 190, 86), (64, 134, 240), (214, 72, 204)]

SLOT_THEMES = [
    # (name on the topper, its colours top and bottom, what pays: (symbols, how many from the left, times the
    # line's bet), the most first)
    ("777", (190, 16, 26), (90, 6, 14),
     [(["seven"], 3, 1000), (["triple_bar"], 3, 100), (["double_bar"], 3, 60), (["cherry"], 3, 40),
      (["bar"], 3, 30), (["bar", "double_bar", "triple_bar"], 3, 12), (["cherry"], 2, 6), (["cherry"], 1, 3)]),
    ("JACKPOT", (210, 140, 20), (110, 50, 8),
     [(["coin"], 3, 2000), (["seven"], 3, 100), (["bell"], 3, 30), (["plum"], 3, 10), (["lemon"], 3, 5),
      (["cherry"], 3, 4), (["cherry"], 2, 2), (["cherry"], 1, 1)]),
    ("DIAMONDS", (30, 80, 190), (10, 24, 80),
     [(["diamond"], 3, 750), (["seven"], 3, 120), (["star"], 3, 35), (["bell"], 3, 15), (["bar"], 3, 8),
      (["cherry"], 3, 6), (["cherry"], 2, 2), (["cherry"], 1, 1)]),
    ("LUCKY STARS", (120, 30, 170), (44, 8, 80),
     [(["star"], 3, 250), (["horseshoe"], 3, 80), (["clover"], 3, 25), (["bell"], 3, 14), (["grapes"], 3, 8),
      (["cherry"], 3, 5), (["cherry"], 2, 2), (["cherry"], 1, 1)]),
    ("GOLD RUSH", (20, 120, 70), (6, 50, 30),
     [(["gold_bar"], 3, 1200), (["crown"], 3, 100), (["seven"], 3, 60), (["bell"], 3, 18), (["melon"], 3, 5),
      (["cherry"], 3, 4), (["cherry"], 2, 2), (["cherry"], 1, 1)]),
]


def _grad(w, h, top, bottom, x0=0.0, y0=0.0, x1=0.0, y1=1.0):
    """An opaque picture w x h shading from top to bottom along (x0, y0) -> (x1, y1) (fractions of it)."""
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = x1 - x0, y1 - y0
    t = ((xx / max(1, w - 1) - x0) * dx + (yy / max(1, h - 1) - y0) * dy) / max(1e-9, dx * dx + dy * dy)
    t = np.clip(t, 0, 1)[..., None]
    col = np.array(top, float)[None, None, :] * (1 - t) + np.array(bottom, float)[None, None, :] * t
    a = np.full((h, w, 1), 255.0)
    return Image.fromarray(np.concatenate([col, a], axis=2).clip(0, 255).astype(np.uint8), "RGBA")


def _mask(w, h, draw):
    """A mask w x h: what draw(d) fills with 255."""
    m = Image.new("L", (w, h), 0)
    draw(ImageDraw.Draw(m))
    return m


def _fill(layer, mask, top, bottom, **along):
    """Paint mask on layer in a shading from top to bottom."""
    layer.paste(_grad(layer.width, layer.height, top, bottom, **along), (0, 0), mask)


def _outline(layer, mask, colour, width):
    """A line round mask's edge, outside it, width wide."""
    grown = mask.filter(ImageFilter.MaxFilter(width * 2 + 1))
    ring_ = Image.fromarray(np.clip(np.asarray(grown, int) - np.asarray(mask, int), 0, 255).astype(np.uint8))
    layer.paste(Image.new("RGBA", layer.size, (*colour, 255)), (0, 0), ring_)


def _gloss(layer, mask, box, strength=0.55):
    """A soft shine within mask: a white ellipse over box, blurred, kept inside the shape."""
    w, h = layer.size
    shine = Image.new("L", (w, h), 0)
    ImageDraw.Draw(shine).ellipse(box, fill=int(255 * strength))
    shine = shine.filter(ImageFilter.GaussianBlur(max(2, (box[2] - box[0]) * 0.12)))
    shine = Image.fromarray((np.asarray(shine, float) * np.asarray(mask, float) / 255).astype(np.uint8))
    layer.paste(Image.new("RGBA", (w, h), (255, 255, 255, 255)), (0, 0), shine)


def _shape(layer, draw, top, bottom, line, width, gloss=None, **along):
    """A shape (what draw fills): shaded top to bottom, outlined, with a shine over gloss (a box)."""
    m = _mask(layer.width, layer.height, draw)
    _outline(layer, m, line, width)
    _fill(layer, m, top, bottom, **along)
    if gloss is not None:
        _gloss(layer, m, gloss)
    return m


def _text_mask(w, h, cx, cy, text, f, stroke=0):
    m = Image.new("L", (w, h), 0)
    centred(ImageDraw.Draw(m), cx, cy, text, f, 255, stroke=stroke, stroke_fill=255)
    return m


def _bar_plate(layer, cx, cy, pw, ph, plate, plate_dark, letters="BAR"):
    """One bar: a rounded plate, gilt-edged, BAR across it."""
    w, h = layer.size
    box = [cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2]
    m = _shape(layer, lambda d: d.rounded_rectangle(box, radius=ph * 0.22, fill=255), plate, plate_dark,
               GOLD_DARK, max(3, int(ph * 0.06)))
    inner = [box[0] + ph * 0.1, box[1] + ph * 0.1, box[2] - ph * 0.1, box[3] - ph * 0.1]
    ImageDraw.Draw(layer).rounded_rectangle(inner, radius=ph * 0.16, outline=GOLD, width=max(2, int(ph * 0.05)))
    f = font(int(ph * 0.62))
    t = _text_mask(w, h, cx, cy + ph * 0.02, letters, f)
    layer.paste(_grad(w, h, (255, 252, 240), (226, 214, 190), y0=(cy - ph / 2) / h, y1=(cy + ph / 2) / h),
                (0, 0), t)
    _gloss(layer, m, [box[0] + pw * 0.05, box[1] - ph * 0.25, box[2] - pw * 0.05, cy - ph * 0.05], 0.3)


def _star_points(cx, cy, r, inner=0.45, n=5, turn=-math.pi / 2):
    return [(cx + (r if j % 2 == 0 else r * inner) * math.cos(turn + j * math.pi / n),
             cy + (r if j % 2 == 0 else r * inner) * math.sin(turn + j * math.pi / n)) for j in range(2 * n)]


def slot_symbol(kind, w, h):
    """One symbol for the reels, drawn large on a clear picture w x h (its cell, at the scale it is drawn):
    bold, outlined, shaded, with a shine - to be set on the reel's ivory."""
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cx, cy = w / 2, h / 2
    s = h / 2 * 0.84                    # about the symbol's half height
    ow = max(3, int(h * 0.018))         # the dark line round it
    d = ImageDraw.Draw(layer)
    if kind == "blank":
        return layer
    if kind == "seven":
        f = font(int(h * 1.06))
        m = _text_mask(w, h, cx, cy + h * 0.01, "7", f, stroke=int(h * 0.012))
        gold = m.filter(ImageFilter.MaxFilter(ow * 3 // 2 * 2 + 1))
        _outline(layer, gold, (70, 0, 6), ow)
        layer.paste(_grad(w, h, GOLD_LIGHT, GOLD_DARK), (0, 0),
                    Image.fromarray(np.clip(np.asarray(gold, int) - np.asarray(m, int), 0, 255).astype(np.uint8)))
        _fill(layer, m, (246, 44, 40), (150, 0, 12))
        _gloss(layer, m, [cx - s * 0.6, cy - s * 1.05, cx + s * 0.8, cy - s * 0.35], 0.3)
    elif kind in ("bar", "double_bar", "triple_bar"):
        n = {"bar": 1, "double_bar": 2, "triple_bar": 3}[kind]
        plate, dark = {1: ((52, 50, 58), (12, 12, 16)), 2: ((44, 86, 190), (14, 30, 92)),
                       3: ((206, 34, 40), (110, 8, 16))}[n]
        ph = {1: h * 0.44, 2: h * 0.34, 3: h * 0.245}[n]
        gap = ph * 0.14
        total = n * ph + (n - 1) * gap
        for i in range(n):
            y = cy - total / 2 + ph / 2 + i * (ph + gap)
            _bar_plate(layer, cx, y, w * (0.62 if n == 1 else 0.56), ph, plate, dark)
    elif kind == "cherry":
        # two cherries on stems joined at the top, a leaf
        stem = (40, 110, 30)
        for (x0, y0) in ((cx - s * 0.52, cy + s * 0.18), (cx + s * 0.46, cy + s * 0.32)):
            d.line([(x0, y0 - s * 0.35), (cx + s * 0.1, cy - s * 0.78)], fill=(20, 60, 16), width=int(s * 0.13))
            d.line([(x0, y0 - s * 0.35), (cx + s * 0.1, cy - s * 0.78)], fill=stem, width=int(s * 0.08))
        _shape(layer, lambda dd: dd.polygon([(cx + s * 0.08, cy - s * 0.8), (cx + s * 0.5, cy - s * 1.0),
                                             (cx + s * 0.95, cy - s * 0.86), (cx + s * 0.55, cy - s * 0.62)], fill=255),
               (110, 200, 70), (30, 110, 30), (16, 60, 14), ow)
        d.line([(cx + s * 0.12, cy - s * 0.79), (cx + s * 0.85, cy - s * 0.86)], fill=(20, 80, 20), width=max(2, ow // 2))
        for (x0, y0) in ((cx - s * 0.52, cy + s * 0.18), (cx + s * 0.46, cy + s * 0.32)):
            r = s * 0.5
            box = [x0 - r, y0 - r, x0 + r, y0 + r]
            _shape(layer, lambda dd, b=box: dd.ellipse(b, fill=255), (240, 50, 56), (130, 0, 18), (70, 0, 8), ow,
                   gloss=[x0 - r * 0.7, y0 - r * 0.85, x0 + r * 0.05, y0 - r * 0.1],
                   x0=0.3, y0=(y0 - r) / h, x1=0.6, y1=(y0 + r) / h)
    elif kind == "bell":
        def bell(dd):
            dd.pieslice([cx - s * 0.62, cy - s * 0.95, cx + s * 0.62, cy + s * 0.3], 180, 360, fill=255)
            dd.polygon([(cx - s * 0.62, cy - s * 0.33), (cx + s * 0.62, cy - s * 0.33), (cx + s * 0.92, cy + s * 0.55),
                        (cx - s * 0.92, cy + s * 0.55)], fill=255)
            dd.rounded_rectangle([cx - s * 0.98, cy + s * 0.45, cx + s * 0.98, cy + s * 0.68], radius=s * 0.1, fill=255)
        d.ellipse([cx - s * 0.22, cy + s * 0.5, cx + s * 0.22, cy + s * 0.92], fill=(120, 80, 6), outline=(60, 36, 0),
                  width=ow)
        m = _shape(layer, bell, (255, 226, 96), (196, 128, 12), (96, 58, 0), ow,
                   gloss=[cx - s * 0.5, cy - s * 0.85, cx - s * 0.05, cy + s * 0.3], x0=0.2, y0=0.1, x1=0.8, y1=0.9)
        d.ellipse([cx - s * 0.12, cy - s * 1.08, cx + s * 0.12, cy - s * 0.84], fill=(196, 128, 12), outline=(96, 58, 0),
                  width=ow)
        d.line([(cx - s * 0.9, cy + s * 0.47), (cx + s * 0.9, cy + s * 0.47)], fill=(150, 96, 6), width=max(2, ow))
    elif kind == "lemon":
        def lemon(dd):
            dd.ellipse([cx - s * 0.95, cy - s * 0.62, cx + s * 0.95, cy + s * 0.62], fill=255)
            dd.ellipse([cx - s * 1.12, cy - s * 0.12, cx - s * 0.8, cy + s * 0.12], fill=255)
            dd.ellipse([cx + s * 0.8, cy - s * 0.12, cx + s * 1.12, cy + s * 0.12], fill=255)
        _shape(layer, lemon, (255, 240, 90), (222, 176, 10), (120, 92, 0), ow,
               gloss=[cx - s * 0.7, cy - s * 0.55, cx + s * 0.2, cy - s * 0.05])
        for k in range(14):
            a = 2 * math.pi * k / 14
            x, y = cx + math.cos(a) * s * 0.5, cy + math.sin(a) * s * 0.32
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(214, 168, 8))
    elif kind == "plum":
        _shape(layer, lambda dd: dd.polygon([(cx + s * 0.05, cy - s * 0.62), (cx + s * 0.45, cy - s * 1.02),
                                             (cx + s * 0.85, cy - s * 0.92), (cx + s * 0.4, cy - s * 0.62)], fill=255),
               (110, 200, 70), (30, 110, 30), (16, 60, 14), ow)
        _shape(layer, lambda dd: dd.ellipse([cx - s * 0.8, cy - s * 0.7, cx + s * 0.8, cy + s * 0.85], fill=255),
               (170, 80, 200), (62, 10, 90), (34, 0, 50), ow,
               gloss=[cx - s * 0.6, cy - s * 0.55, cx - s * 0.05, cy + s * 0.15], x0=0.2, y0=0.1, x1=0.8, y1=0.9)
        d.arc([cx - s * 0.2, cy - s * 0.6, cx + s * 0.5, cy + s * 0.8], 200, 280, fill=(80, 20, 110), width=max(2, ow))
    elif kind == "coin":
        r = s * 0.95
        _shape(layer, lambda dd: dd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255), GOLD_LIGHT, (170, 110, 20),
               (90, 54, 0), ow, x0=0.2, y0=0.0, x1=0.8, y1=1.0)
        _shape(layer, lambda dd: dd.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8], fill=255),
               (196, 136, 30), (248, 210, 110), (150, 100, 20), max(2, ow // 2), x0=0.2, y0=0.0, x1=0.8, y1=1.0)
        for k in range(24):
            a = 2 * math.pi * k / 24
            x, y = cx + math.cos(a) * r * 0.9, cy + math.sin(a) * r * 0.9
            d.ellipse([x - r * 0.035, y - r * 0.035, x + r * 0.035, y + r * 0.035], fill=(255, 236, 170))
        f = font(int(r * 0.95))
        centred(d, cx + r * 0.03, cy + r * 0.05, "LC", f, (120, 74, 6))
        centred(d, cx, cy, "LC", f, (255, 232, 150))
        _gloss(layer, _mask(w, h, lambda dd: dd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)),
               [cx - r * 0.8, cy - r * 0.9, cx + r * 0.2, cy - r * 0.1], 0.35)
    elif kind == "diamond":
        top_y, girdle, bottom = cy - s * 0.6, cy - s * 0.12, cy + s * 0.95
        tw, gw = s * 0.62, s * 1.12
        outline_ = [(cx - tw, top_y), (cx + tw, top_y), (cx + gw, girdle), (cx, bottom), (cx - gw, girdle)]
        m = _mask(w, h, lambda dd: dd.polygon(outline_, fill=255))
        _outline(layer, m, (10, 34, 90), ow)
        facets = [
            ([(cx - tw, top_y), (cx - tw * 0.3, top_y), (cx - gw * 0.45, girdle), (cx - gw, girdle)], (150, 210, 255)),
            ([(cx - tw * 0.3, top_y), (cx + tw * 0.3, top_y), (cx + gw * 0.45, girdle), (cx - gw * 0.45, girdle)],
             (214, 240, 255)),
            ([(cx + tw * 0.3, top_y), (cx + tw, top_y), (cx + gw, girdle), (cx + gw * 0.45, girdle)], (90, 160, 240)),
            ([(cx - gw, girdle), (cx - gw * 0.45, girdle), (cx, bottom)], (60, 130, 230)),
            ([(cx - gw * 0.45, girdle), (cx + gw * 0.45, girdle), (cx, bottom)], (120, 190, 255)),
            ([(cx + gw * 0.45, girdle), (cx + gw, girdle), (cx, bottom)], (30, 84, 190)),
        ]
        for pts, col in facets:
            d.polygon(pts, fill=(*col, 255))
        for pts, _ in facets:
            d.line(pts + [pts[0]], fill=(230, 246, 255), width=max(2, ow // 2))
        _gloss(layer, m, [cx - tw * 0.9, top_y - s * 0.1, cx + tw * 0.2, girdle + s * 0.1], 0.4)
        for (x, y, r) in ((cx + gw * 0.55, top_y + s * 0.05, s * 0.16), (cx - gw * 0.8, bottom - s * 0.35, s * 0.1)):
            d.polygon(_star_points(x, y, r, inner=0.18, n=4), fill=(255, 255, 255, 255))
    elif kind == "star":
        pts = _star_points(cx, cy + s * 0.06, s * 1.02, inner=0.46)
        m = _mask(w, h, lambda dd: dd.polygon(pts, fill=255))
        _outline(layer, m, (110, 64, 0), ow)
        # each arm: a light half and a dark half, as if bevelled
        c = (cx, cy + s * 0.06)
        for j in range(10):
            a, b = pts[j], pts[(j + 1) % 10]
            col = (255, 230, 110) if j % 2 == 0 else (226, 150, 20)
            d.polygon([c, a, b], fill=(*col, 255))
        _gloss(layer, m, [cx - s * 0.6, cy - s * 0.9, cx + s * 0.1, cy - s * 0.1], 0.35)
    elif kind == "horseshoe":
        def shoe(dd):
            dd.ellipse([cx - s * 0.85, cy - s * 0.6, cx + s * 0.85, cy + s * 1.0], fill=255)
        def hole(dd):
            dd.ellipse([cx - s * 0.48, cy - s * 0.25, cx + s * 0.48, cy + s * 0.66], fill=255)
            dd.rectangle([cx - s * 0.48, cy - s * 0.95, cx + s * 0.48, cy + s * 0.2], fill=255)
        outer = _mask(w, h, shoe)
        cut = _mask(w, h, hole)
        m = Image.fromarray(np.clip(np.asarray(outer, int) - np.asarray(cut, int), 0, 255).astype(np.uint8))
        # (the arms carry on up past the round)
        arms = _mask(w, h, lambda dd: [dd.rectangle([cx - s * 0.85, cy - s * 0.95, cx - s * 0.48, cy + s * 0.2], fill=255),
                                       dd.rectangle([cx + s * 0.48, cy - s * 0.95, cx + s * 0.85, cy + s * 0.2], fill=255)])
        m = Image.fromarray(np.maximum(np.asarray(m), np.asarray(arms)))
        _outline(layer, m, (60, 60, 70), ow)
        _fill(layer, m, (236, 236, 244), (130, 132, 146), x0=0.3, y0=0.0, x1=0.7, y1=1.0)
        for side in (-1, 1):
            for (x, y) in ((cx + side * s * 0.665, cy - s * 0.55), (cx + side * s * 0.665, cy - s * 0.12),
                           (cx + side * s * 0.56, cy + s * 0.42), (cx + side * s * 0.26, cy + s * 0.74)):
                d.ellipse([x - s * 0.055, y - s * 0.055, x + s * 0.055, y + s * 0.055], fill=(70, 70, 84))
        _gloss(layer, m, [cx - s * 0.85, cy - s * 0.95, cx - s * 0.5, cy + s * 0.3], 0.5)
        for side in (-1, 1):
            d.rectangle([cx + side * s * 0.665 - s * 0.2, cy - s * 0.99, cx + side * s * 0.665 + s * 0.2, cy - s * 0.86],
                        fill=(196, 160, 60), outline=(90, 64, 0), width=max(2, ow // 2))
    elif kind == "clover":
        green_l, green_d = (110, 214, 96), (20, 120, 40)
        d.line([(cx, cy + s * 0.1), (cx + s * 0.35, cy + s * 1.0)], fill=(16, 70, 20), width=int(s * 0.16))
        d.line([(cx, cy + s * 0.1), (cx + s * 0.35, cy + s * 1.0)], fill=(40, 140, 50), width=int(s * 0.09))
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            lx, ly = cx + math.cos(a) * s * 0.42, cy - s * 0.08 + math.sin(a) * s * 0.42
            # a heart: two rounds and a point toward the middle
            r = s * 0.3
            px, py = -math.cos(a), -math.sin(a)          # toward the middle
            qx, qy = -py, px
            c1 = (lx + qx * r * 0.55 - px * r * 0.15, ly + qy * r * 0.55 - py * r * 0.15)
            c2 = (lx - qx * r * 0.55 - px * r * 0.15, ly - qy * r * 0.55 - py * r * 0.15)
            tip = (lx + px * r * 1.25, ly + py * r * 1.25)

            def leaf(dd, c1=c1, c2=c2, tip=tip, r=r, qx=qx, qy=qy):
                dd.ellipse([c1[0] - r * 0.62, c1[1] - r * 0.62, c1[0] + r * 0.62, c1[1] + r * 0.62], fill=255)
                dd.ellipse([c2[0] - r * 0.62, c2[1] - r * 0.62, c2[0] + r * 0.62, c2[1] + r * 0.62], fill=255)
                dd.polygon([(c1[0] + qx * r * 0.6, c1[1] + qy * r * 0.6), tip, (c2[0] - qx * r * 0.6, c2[1] - qy * r * 0.6),
                            c2, c1], fill=255)
            _shape(layer, leaf, green_l, green_d, (10, 60, 20), ow, x0=0.2, y0=0.0, x1=0.8, y1=1.0)
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            d.line([(cx, cy - s * 0.08), (cx + math.cos(a) * s * 0.5, cy - s * 0.08 + math.sin(a) * s * 0.5)],
                   fill=(150, 230, 130), width=max(2, ow // 2))
        _gloss(layer, layer.getchannel("A"), [cx - s * 0.7, cy - s * 0.9, cx, cy - s * 0.2], 0.2)
    elif kind == "grapes":
        _shape(layer, lambda dd: dd.polygon([(cx - s * 0.05, cy - s * 0.78), (cx + s * 0.5, cy - s * 1.04),
                                             (cx + s * 0.95, cy - s * 0.84), (cx + s * 0.45, cy - s * 0.66)], fill=255),
               (110, 200, 70), (30, 110, 30), (16, 60, 14), ow)
        d.line([(cx - s * 0.1, cy - s * 0.72), (cx - s * 0.25, cy - s * 1.02)], fill=(70, 50, 20), width=int(s * 0.1))
        rows_ = [(-0.62, 4), (-0.22, 3), (0.18, 3), (0.56, 2), (0.9, 1)]
        r = s * 0.25
        for ry, n in rows_:
            for i in range(n):
                x = cx + (i - (n - 1) / 2) * r * 1.75
                y = cy + ry * s
                _shape(layer, lambda dd, x=x, y=y: dd.ellipse([x - r, y - r, x + r, y + r], fill=255),
                       (176, 96, 210), (70, 16, 110), (40, 0, 60), max(2, ow * 2 // 3),
                       gloss=[x - r * 0.75, y - r * 0.8, x + r * 0.1, y - r * 0.05], x0=0.2, y0=(y - r) / h, x1=0.8,
                       y1=(y + r) / h)
    elif kind == "gold_bar":
        # an ingot: its sloping top lighter, its front, stamped
        tx0, tx1, ty = cx - s * 0.72, cx + s * 0.72, cy - s * 0.55
        bx0, bx1, by = cx - s * 1.08, cx + s * 1.08, cy + s * 0.05
        fy = cy + s * 0.62
        top = [(tx0, ty), (tx1, ty), (bx1, by), (bx0, by)]
        front = [(bx0, by), (bx1, by), (bx1 - s * 0.06, fy), (bx0 + s * 0.06, fy)]
        m = _mask(w, h, lambda dd: [dd.polygon(top, fill=255), dd.polygon(front, fill=255)])
        _outline(layer, m, (96, 58, 0), ow)
        _fill(layer, _mask(w, h, lambda dd: dd.polygon(top, fill=255)), (255, 240, 150), (232, 182, 60))
        _fill(layer, _mask(w, h, lambda dd: dd.polygon(front, fill=255)), (214, 150, 30), (150, 96, 10))
        d.line([(bx0, by), (bx1, by)], fill=(255, 248, 200), width=max(2, ow // 2))
        f = font(int(s * 0.42))
        centred(d, cx, (by + fy) / 2 + s * 0.02, "GOLD", f, (120, 74, 6))
        d.rectangle([cx - s * 0.32, ty + s * 0.14, cx + s * 0.32, by - s * 0.14], outline=(200, 150, 40),
                    width=max(2, ow // 2))
        _gloss(layer, m, [tx0, ty - s * 0.1, cx, by], 0.35)
    elif kind == "crown":
        base_y, band_top, peak = cy + s * 0.72, cy + s * 0.32, cy - s * 0.82
        xs = [cx - s * 1.0, cx - s * 0.5, cx, cx + s * 0.5, cx + s * 1.0]
        outline_ = [(cx - s * 0.92, base_y), (cx - s * 1.02, peak + s * 0.3)]
        for i, x in enumerate(xs):
            outline_.append((x, peak + (s * 0.3 if i in (0, 4) else s * 0.12 if i in (1, 3) else 0)))
            if i < 4:
                outline_.append(((x + xs[i + 1]) / 2, cy - s * 0.05))
        outline_ += [(cx + s * 1.02, peak + s * 0.3), (cx + s * 0.92, base_y)]
        m = _shape(layer, lambda dd: dd.polygon(outline_, fill=255), (255, 226, 96), (196, 128, 12), (96, 58, 0), ow,
                   gloss=[cx - s * 0.8, peak, cx - s * 0.1, band_top])
        _shape(layer, lambda dd: dd.rounded_rectangle([cx - s * 0.96, band_top, cx + s * 0.96, base_y], radius=s * 0.08,
                                                      fill=255), (240, 190, 60), (170, 110, 10), (96, 58, 0), ow)
        for i, x in enumerate(xs):
            y = peak + (s * 0.3 if i in (0, 4) else s * 0.12 if i in (1, 3) else 0)
            r = s * (0.13 if i == 2 else 0.1)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 250, 230), outline=(96, 58, 0), width=max(2, ow // 2))
        for x, col in ((cx - s * 0.55, (40, 110, 230)), (cx, (220, 30, 40)), (cx + s * 0.55, (40, 170, 80))):
            r = s * 0.15
            yy = (band_top + base_y) / 2
            _shape(layer, lambda dd, x=x, r=r, yy=yy: dd.ellipse([x - r, yy - r * 0.8, x + r, yy + r * 0.8], fill=255),
                   tuple(min(255, c + 70) for c in col), col, (40, 20, 0), max(2, ow // 2),
                   gloss=[x - r * 0.7, yy - r * 0.8, x, yy - r * 0.1])
    elif kind == "melon":
        r = s * 1.15
        oy = cy - s * 0.38
        _shape(layer, lambda dd: dd.pieslice([cx - r, oy - r, cx + r, oy + r], 0, 180, fill=255), (80, 170, 60),
               (20, 90, 30), (10, 50, 14), ow)
        r2 = r * 0.9
        d.pieslice([cx - r2, oy - r2, cx + r2, oy + r2], 0, 180, fill=(236, 240, 210, 255))
        r3 = r * 0.82
        m = _mask(w, h, lambda dd: dd.pieslice([cx - r3, oy - r3, cx + r3, oy + r3], 0, 180, fill=255))
        _fill(layer, m, (255, 110, 110), (214, 30, 50))
        for k, (fx, fy) in enumerate(((-0.45, 0.2), (0.0, 0.32), (0.45, 0.2), (-0.22, 0.5), (0.22, 0.5),
                                      (-0.62, 0.08), (0.62, 0.08))):
            x, y = cx + fx * r3, oy + fy * r3
            d.ellipse([x - s * 0.05, y - s * 0.09, x + s * 0.05, y + s * 0.09], fill=(30, 20, 20, 255))
        _gloss(layer, m, [cx - r3 * 0.8, oy, cx, oy + r3 * 0.45], 0.25)
    return layer


def _on_reel(layer, w, h):
    """A symbol's picture on the reel's ivory, with a soft shadow under it."""
    cell = Image.new("RGBA", (w, h), (*REEL_IVORY, 255))
    a = layer.getchannel("A")
    shadow = Image.new("L", (w, h), 0)
    shadow.paste(a, (int(w * 0.01), int(h * 0.035)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(h * 0.025)).point(lambda v: int(v * 0.4))
    cell.paste(Image.new("RGBA", (w, h), (60, 40, 30, 255)), (0, 0), shadow)
    cell.alpha_composite(layer)
    return cell


def slot_symbols():
    """The reels' symbols, slot_symbols.png: SLOT_SYMBOLS in order, four to a row, each on the reel's plain ivory
    (no shading: the reels are drawn round, and lit); then a reel turning too fast to see - the symbols smeared
    down it, the same at its top as at its foot, so the cells follow one another round a reel without a seam."""
    cw, ch = SLOT_CELL
    k = 3
    W, H = cw * k, ch * k
    atlas = Image.new("RGB", (cw * SLOT_COLS, ch * SLOT_ROWS), REEL_IVORY)
    for i, kind in enumerate(SLOT_SYMBOLS):
        cell = _on_reel(slot_symbol(kind, W, H), W, H)
        atlas.paste(down(cell, (cw, ch)).convert("RGB"), ((i % SLOT_COLS) * cw, (i // SLOT_COLS) * ch))
    # the blur: symbols scattered over a cell (round: what leaves at its foot comes in at its top), smeared down
    mix = Image.new("RGBA", (W, H), (*REEL_IVORY, 255))
    for kind, fx, fy, sc in (("seven", 0.34, 0.1, 0.8), ("cherry", 0.7, 0.42, 0.75), ("bar", 0.48, 0.7, 0.75),
                             ("bell", 0.2, 0.52, 0.65), ("plum", 0.84, 0.02, 0.6), ("star", 0.6, 0.25, 0.55),
                             ("diamond", 0.12, 0.85, 0.6), ("clover", 0.88, 0.75, 0.55)):
        sym = slot_symbol(kind, int(W * sc), int(H * sc))
        x, y = int(W * fx - sym.width / 2), int(H * fy - sym.height / 2)
        for dy in (-H, 0, H):
            mix.paste(sym, (x, y + dy), sym)
    arr = np.asarray(mix.convert("RGB"), float)
    out = np.zeros_like(arr)
    n = 40
    for t in range(n):
        out += np.roll(arr, int(t * H * 0.7 / n), axis=0)
    out /= n
    streak = 0.94 + 0.06 * noise(1, W, 60, 77)[0][None, :, None]
    out = out * 0.78 + np.array(REEL_IVORY, float)[None, None, :] * 0.22
    blur = to_image(np.clip(out * streak + 6, 0, 255)).resize((cw, ch), Image.LANCZOS)
    b = len(SLOT_SYMBOLS)
    atlas.paste(blur, ((b % SLOT_COLS) * cw, (b // SLOT_COLS) * ch))
    return atlas


def slot_bezel_uv(x, y):
    """Where a point of the bezel round the reels (metres: x across, -0.28 to 0.28; y up, 1.18 to 1.52) is on a
    machine's art (UVs, v up): in its second quarter from the top, a hair in from that quarter's top and foot (so
    the topper's and the glass's colours never bleed onto it)."""
    return (x + 0.28) / 0.56, 0.5025 + (y - 1.18) / 0.34 * 0.245


def _reels_bezel(img, d, y0, q, W, top, bottom):
    """The reels' quarter of a machine's art: the bezel round the three openings onto the reels (the openings
    themselves are holes in casino_room.py's bezel; behind them, the game turns the reels), gold round each, the
    lines' numbers down both sides in their colours."""
    # (in the bezel's own metres, as slot_bezel_uv lays them on the picture)
    def px(x):
        return slot_bezel_uv(x, 1.18)[0] * W

    def py(y):
        return y0 + (0.75 - slot_bezel_uv(0.0, y)[1]) / 0.25 * q
    grad = np.linspace(0, 1, q)[:, None]
    band_ = (np.array(bottom, float)[None, None, :] * 0.35 * (1 - grad[..., None])
             + np.array(bottom, float) * 0.7 * grad[..., None])
    img.paste(to_image(np.repeat(band_, W, axis=1)), (0, y0))
    for c in SLOT_REEL_X:
        x0, x1 = px(c - SLOT_REEL_W / 2), px(c + SLOT_REEL_W / 2)
        y_top, y_bot = py(SLOT_OPEN[1]), py(SLOT_OPEN[0])
        d.rounded_rectangle([x0 - 14, y_top - 14, x1 + 14, y_bot + 14], radius=18, outline=GOLD, width=10)
        d.rounded_rectangle([x0 - 4, y_top - 4, x1 + 4, y_bot + 4], radius=8, outline=GOLD_DARK, width=6)
    f = font(int(q * 0.085))
    for side in (-1, 1):
        cx = px(side * (0.28 - SLOT_MARGIN / 2))
        for line, tabs in enumerate(SLOT_TABS):
            row, nudge = tabs[0] if side < 0 else tabs[1]
            y = py(SLOT_ROW_Y[row] + nudge)
            col = SLOT_LINES[line]
            r = q * 0.052
            d.rounded_rectangle([cx - r * 1.05, y - r * 0.78, cx + r * 1.05, y + r * 0.78], radius=r * 0.4,
                                fill=tuple(int(v * 0.85) for v in col), outline=GOLD_LIGHT, width=4)
            centred(d, cx, y, str(line + 1), f, (255, 252, 240), stroke=3, stroke_fill=tuple(int(v * 0.4) for v in col))


# where the reels' openings are in the bezel (metres, in a machine's axes - x across its front, y up, z out of it
# - as casino_room.py's slot_machine builds it and the game's mp/SlotProps turns the reels behind them): each
# reel's middle across, its width; the openings' foot and top; the margins holding the lines' numbers; the rows'
# middles (top, middle, bottom); the bezel's face
SLOT_REEL_X = (-0.161, 0.0, 0.161)
SLOT_REEL_W = 0.149
SLOT_OPEN = (1.205, 1.495)
SLOT_MARGIN = 0.0445
SLOT_ROW_Y = (1.45, 1.35, 1.25)
SLOT_BEZEL_Z = 0.17
# the reels themselves (casino_props.py's slot_symbol_<n>): each turns round an axis along x, SLOT_AXIS high
# and out from the machine's middle, a drum SLOT_DRUM_R round with a symbol every SLOT_STEP degrees (the middle
# row's at 0, the top row's 30 up), each symbol SLOT_TILE_W across
SLOT_AXIS = (1.35, -0.045)
SLOT_DRUM_R = 0.2
SLOT_STEP = 30.0
SLOT_TILE_W = 0.145
# each line's number tabs: its row at the left and how far up or down from the row's middle (where two share a
# row), then the same at the right
SLOT_TABS = [((1, 0.0), (1, 0.0)), ((0, -0.024), (0, -0.024)), ((2, 0.024), (2, 0.024)),
             ((0, 0.024), (2, -0.024)), ((2, -0.024), (0, 0.024))]


def slot_glass(w=128, h=256):
    """The glass over a machine's reels, slot_glass.png: clear in the middle, darker toward the top and the foot
    (the reels curving away into the dark), a faint sheen across it."""
    v, u = np.mgrid[0:h, 0:w]
    t = np.abs(v / (h - 1) * 2 - 1)
    dark = 0.8 * t ** 2.2
    sheen = 0.09 * np.exp(-(((u / (w - 1)) * 0.45 + v / (h - 1) - 0.3) / 0.07) ** 2)
    a = dark + sheen * (1 - dark)
    col = (sheen * (1 - dark))[..., None] * np.array([255.0, 250, 240]) + dark[..., None] * np.array([6.0, 4, 4])
    col = col / np.maximum(a, 1e-6)[..., None]
    rgba = np.concatenate([col, (a * 255)[..., None]], axis=2)
    return Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA")


def slot_art(k, w=512, h=1024):
    """A slot machine's lit art, one theme (SLOT_THEMES[k]), from the top: its topper (a quarter of
    the height), the bezel round its three reels, the belly glass with what pays (as the game pays it),
    and the cabinet's face below."""
    name, top, bottom, pays = SLOT_THEMES[k]
    s = 2
    W, H = w * s, h * s
    img = Image.new("RGB", (W, H), (10, 10, 12))
    d = ImageDraw.Draw(img)
    q = H // 4
    # the topper: a gradient in its colours, bulbs round its edge, its name
    grad = np.linspace(0, 1, q)[:, None]
    band_ = (np.array(top, float)[None, None, :] * (1 - grad[..., None]) + np.array(bottom, float) * grad[..., None])
    img.paste(to_image(np.repeat(band_, W, axis=1)), (0, 0))
    d.rounded_rectangle([12, 12, W - 12, q - 12], radius=40, outline=GOLD, width=14)
    for j in range(22):
        x = 40 + (W - 80) * j / 21
        for y in (34, q - 34):
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(255, 244, 200))
    size = int(q * 0.46)
    while size > 20 and text_size(d, name, font(size))[0] > W * 0.82:
        size -= 4
    f = font(size)
    glow = Image.new("RGBA", (W, q), (0, 0, 0, 0))
    centred(ImageDraw.Draw(glow), W / 2, q / 2, name, f, (255, 230, 150, 255), stroke=10, stroke_fill=(255, 200, 80, 255))
    glow = glow.filter(ImageFilter.GaussianBlur(14))
    img.paste(glow, (0, 0), glow)
    centred(d, W / 2, q / 2, name, f, (255, 250, 236), stroke=6, stroke_fill=GOLD_DARK)
    # the bezel round the reels
    _reels_bezel(img, d, q, q, W, top, bottom)
    # the belly glass: what pays, times the line's bet, in two columns
    y0 = 2 * q
    grad = np.linspace(0, 1, q)[:, None]
    band_ = (np.array(bottom, float)[None, None, :] * (1 - grad[..., None]) + np.array(top, float) * 0.6 * grad[..., None])
    img.paste(to_image(np.repeat(band_, W, axis=1)), (0, y0))
    d.rounded_rectangle([16, y0 + 16, W - 16, y0 + q - 16], radius=24, outline=GOLD, width=8)
    centred(d, W / 2, y0 + q * 0.1, "PAYS  ×  LINE BET", font(int(q * 0.07)), GOLD_LIGHT)
    cw, ch = SLOT_CELL
    icon_h = int(q * 0.145)
    icon_w = int(icon_h * cw / ch)
    icons = {}

    def icon(kind):
        if kind not in icons:
            icons[kind] = down(_on_reel(slot_symbol(kind, cw * 2, ch * 2), cw * 2, ch * 2), (icon_w, icon_h))
        return icons[kind]
    per = (len(pays) + 1) // 2
    for j, (symbols, count, times) in enumerate(pays):
        col_, row = j // per, j % per
        cx0 = W * (0.06 + 0.47 * col_)
        cy = y0 + q * (0.27 + 0.19 * row)
        for t in range(3):
            x = int(cx0 + t * (icon_w + 6))
            y = int(cy - icon_h / 2)
            if t < count:
                kind = symbols[t % len(symbols)] if len(symbols) > 1 else symbols[0]
                img.paste(icon(kind).convert("RGB"), (x, y))
                d.rectangle([x, y, x + icon_w, y + icon_h], outline=GOLD_DARK, width=2)
            else:
                d.rectangle([x, y, x + icon_w, y + icon_h], fill=REEL_IVORY, outline=GOLD_DARK, width=2)
                centred(d, x + icon_w / 2, cy, "ANY", font(int(icon_h * 0.3)), (150, 130, 110))
        if len(symbols) > 1:
            centred(d, cx0 + 1.5 * icon_w + 6, cy - icon_h / 2 - 2, "ANY MIX", font(int(icon_h * 0.26)), GOLD_LIGHT,
                    stroke=2, stroke_fill=(30, 10, 10))
        centred(d, cx0 + 3 * (icon_w + 6) + W * 0.065, cy, f"{times:,}", font(int(q * 0.088)), GOLD_LIGHT,
                stroke=2, stroke_fill=(30, 10, 10))
    # the cabinet's face: its colour, gold lines, the casino's crest
    y0 = 3 * q
    d.rectangle([0, y0, W, H], fill=tuple(int(v * 0.55) for v in bottom))
    d.rectangle([20, y0 + 20, W - 20, H - 20], outline=GOLD, width=8)
    crest(d, W / 2, y0 + q / 2, q * 0.25, GOLD, 8)
    return down(img, (w, h))


# ------------------------------------------------------------------ cards and chips

SUITS = {"S": BLACK, "C": BLACK, "H": RED, "D": RED}
CARDS = ["AS", "KH", "QC", "JD", "10S", "9H", "8C", "7D", "AH", "KS", "QD", "JC", "10H", "5S", "3D", "BACK"]


def suit(d, kind, cx, cy, r, fill):
    if kind == "H":
        d.ellipse([cx - r, cy - r * 0.7, cx, cy + r * 0.25], fill=fill)
        d.ellipse([cx, cy - r * 0.7, cx + r, cy + r * 0.25], fill=fill)
        d.polygon([(cx - r * 0.98, cy - r * 0.1), (cx + r * 0.98, cy - r * 0.1), (cx, cy + r * 1.0)], fill=fill)
    elif kind == "D":
        d.polygon([(cx, cy - r), (cx + r * 0.75, cy), (cx, cy + r), (cx - r * 0.75, cy)], fill=fill)
    elif kind == "S":
        d.ellipse([cx - r, cy - r * 0.2, cx, cy + r * 0.75], fill=fill)
        d.ellipse([cx, cy - r * 0.2, cx + r, cy + r * 0.75], fill=fill)
        d.polygon([(cx - r * 0.98, cy + r * 0.22), (cx + r * 0.98, cy + r * 0.22), (cx, cy - r * 1.0)], fill=fill)
        d.polygon([(cx, cy + r * 0.2), (cx + r * 0.35, cy + r * 1.05), (cx - r * 0.35, cy + r * 1.05)], fill=fill)
    else:
        for ox, oy in ((0, -0.45), (-0.48, 0.15), (0.48, 0.15)):
            d.ellipse([cx + (ox - 0.42) * r, cy + (oy - 0.42) * r, cx + (ox + 0.42) * r, cy + (oy + 0.42) * r], fill=fill)
        d.polygon([(cx, cy), (cx + r * 0.35, cy + r * 1.05), (cx - r * 0.35, cy + r * 1.05)], fill=fill)


def cards(w=1024, h=512):
    """Playing cards, eight to a row in two rows (each a 128 x 256 cell, the card in its top 180):
    faces (drawn as the deck's are: face()), and the casino's red back last."""
    s = 2
    img = Image.new("RGB", (w * s, h * s), (240, 236, 226))
    d = ImageDraw.Draw(img)
    cw, chh = 128 * s, 256 * s
    for i, card in enumerate(CARDS):
        x0, y0 = (i % 8) * cw, (i // 8) * chh
        x1, y1 = x0 + cw, y0 + 180 * s
        if card == "BACK":
            bw, bh = x1 - x0, y1 - y0
            back = Image.new("RGB", (bw, bh), (150, 14, 30))
            bd = ImageDraw.Draw(back)
            for k in range(-24, 24):
                bd.line([(k * 16, 0), (k * 16 + bh, bh)], fill=(180, 40, 50), width=3)
                bd.line([(k * 16, 0), (k * 16 - bh, bh)], fill=(180, 40, 50), width=3)
            bd.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=10, outline=GOLD, width=6)
            crest(bd, bw / 2, bh / 2, 36, GOLD, 4)
            d.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], radius=14, fill=(250, 248, 240))
            inner = Image.new("L", (bw - 20, bh - 20), 0)
            ImageDraw.Draw(inner).rounded_rectangle([0, 0, bw - 21, bh - 21], radius=10, fill=255)
            img.paste(back.crop((10, 10, bw - 10, bh - 10)), (x0 + 10, y0 + 10), inner)
            d.rounded_rectangle([x0 + 10, y0 + 10, x1 - 10, y1 - 10], radius=10, outline=GOLD, width=6)
            continue
        face(d, img, x0, y0, x1, y1, card, s)
    return down(img, (w, h))


# The whole deck, for the games the casino deals (Larsons-Multiplayer-Game's casino/Cards numbers a
# card rank * 4 + suit: ranks 2 to ace, suits spades, hearts, diamonds, clubs): a column a rank and a
# row a suit, 128 x 180 each, and a fifth row with the casino's red back and the dealer's button.
DECK_RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
DECK_SUITS = ["S", "H", "D", "C"]
DECK_CELL = (128, 180)


# A card's face is laid out as a real card's is, so it reads the same either way up: the rank and suit in
# the top left corner and again, turned round, in the bottom right; the pips in their usual places, those in the
# lower half upside down; and the jack, queen and king double-headed - the top half of the court drawn again,
# turned round, below the line across its middle. All in units of the 128 x 180 card.
INDEX_X, INDEX_TOP, INDEX_SIZE, INDEX_PIP = 13, 5, 25, 11
PIP_SIZE, PIP_TOP, PIP_BOTTOM, PIP_SIDE = 22, 32, 148, 25
ACE_SIZE = 62
COURT_X0, COURT_Y0, COURT_W = 25, 24, 78          # the court's frame: its left, its top, its width (to the middle)
COURT_RED, COURT_BLUE, COURT_GOLD = (196, 30, 42), (36, 66, 152), (236, 184, 56)
COURT_BLACK, COURT_SKIN, COURT_CREAM = (28, 26, 30), (250, 224, 198), (251, 246, 230)
COURT_SILVER = (206, 210, 218)
# each suit's courts in their colours: the robe, its trim
COURT_ROBES = {"H": (COURT_RED, COURT_GOLD), "D": (COURT_GOLD, COURT_RED), "S": (COURT_BLUE, COURT_GOLD),
               "C": (COURT_BLACK, COURT_RED)}
COURT_VEILS = {"H": COURT_BLUE, "D": COURT_BLUE, "S": COURT_RED, "C": COURT_GOLD}
COURT_HAIR = {"K": {"S": (232, 232, 226), "H": (226, 168, 52), "D": (124, 76, 40), "C": (46, 36, 32)},
              "Q": {"S": (58, 40, 30), "H": (226, 168, 52), "D": (150, 64, 34), "C": (40, 32, 30)},
              "J": {"S": (226, 168, 52), "H": (124, 76, 40), "D": (232, 196, 110), "C": (150, 64, 34)}}
# where the pips go: (column -1, 0, 1; how far down the pips' field, 0 to 1). Those past the middle are upside down.
PIPS = {
    2: [(0, 0), (0, 1)],
    3: [(0, 0), (0, 0.5), (0, 1)],
    4: [(-1, 0), (1, 0), (-1, 1), (1, 1)],
    5: [(-1, 0), (1, 0), (0, 0.5), (-1, 1), (1, 1)],
    6: [(-1, 0), (1, 0), (-1, 0.5), (1, 0.5), (-1, 1), (1, 1)],
    7: [(-1, 0), (1, 0), (0, 0.25), (-1, 0.5), (1, 0.5), (-1, 1), (1, 1)],
    8: [(-1, 0), (1, 0), (0, 0.25), (-1, 0.5), (1, 0.5), (0, 0.75), (-1, 1), (1, 1)],
    9: [(-1, 0), (1, 0), (-1, 1 / 3), (1, 1 / 3), (0, 0.5), (-1, 2 / 3), (1, 2 / 3), (-1, 1), (1, 1)],
    10: [(-1, 0), (1, 0), (0, 1 / 6), (-1, 1 / 3), (1, 1 / 3), (-1, 2 / 3), (1, 2 / 3), (0, 5 / 6), (-1, 1), (1, 1)],
}


def _bez(p0, p1, p2, n=14):
    """A quadratic curve from p0 to p2, pulled toward p1, as points."""
    out = []
    for i in range(n + 1):
        t = i / n
        out.append(((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                    (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))
    return out


_pip_masks = {}


def pip_mask(kind, size):
    """A suit's shape (S, H, D, C), white on black in a square size pixels across: drawn four times larger and
    brought down, so its curves are smooth."""
    key = (kind, size)
    if key in _pip_masks:
        return _pip_masks[key]
    n = size * 4
    m = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(m)

    def circle(cx, cy, r):
        d.ellipse([(cx - r) * n, (cy - r) * n, (cx + r) * n, (cy + r) * n], fill=255)

    def poly(pts):
        d.polygon([(x * n, y * n) for x, y in pts], fill=255)

    def stem(top):
        poly(_bez((0.47, top), (0.46, 0.9), (0.29, 0.985)) + _bez((0.71, 0.985), (0.54, 0.9), (0.53, top)))

    if kind == "H":
        circle(0.285, 0.31, 0.265)
        circle(0.715, 0.31, 0.265)
        poly(_bez((0.022, 0.39), (0.1, 0.68), (0.5, 0.975)) + _bez((0.5, 0.975), (0.9, 0.68), (0.978, 0.39))
             + [(0.5, 0.3)])
    elif kind == "S":
        circle(0.28, 0.555, 0.235)
        circle(0.72, 0.555, 0.235)
        poly(_bez((0.05, 0.53), (0.12, 0.27), (0.5, 0.015)) + _bez((0.5, 0.015), (0.88, 0.27), (0.95, 0.53))
             + [(0.5, 0.62)])
        stem(0.6)
    elif kind == "D":
        poly(_bez((0.5, 0.0), (0.66, 0.29), (0.9, 0.5)) + _bez((0.9, 0.5), (0.66, 0.71), (0.5, 1.0))
             + _bez((0.5, 1.0), (0.34, 0.71), (0.1, 0.5)) + _bez((0.1, 0.5), (0.34, 0.29), (0.5, 0.0)))
    else:
        circle(0.5, 0.255, 0.215)
        circle(0.255, 0.585, 0.215)
        circle(0.745, 0.585, 0.215)
        circle(0.5, 0.5, 0.13)
        stem(0.55)
    m = m.resize((size, size), Image.LANCZOS)
    _pip_masks[key] = m
    return m


def put(img, layer, x, y):
    """layer (RGBA) laid over img at (x, y): over a clear deck (RGBA) or a printed one (RGB)."""
    x, y = int(round(x)), int(round(y))
    if img.mode == "RGBA":
        img.alpha_composite(layer, (x, y))
    else:
        img.paste(layer, (x, y), layer)


def pip(img, kind, cx, cy, size, colour, flip=False):
    """A suit's pip size pixels high, its middle at (cx, cy); flip: upside down, as the lower half's are."""
    m = pip_mask(kind, max(2, int(round(size))))
    if flip:
        m = m.transpose(Image.ROTATE_180)
    layer = Image.new("RGBA", m.size, tuple(colour) + (255,))
    layer.putalpha(m)
    put(img, layer, cx - m.size[0] / 2, cy - m.size[1] / 2)


def corner(img, rank, kind, s, colour):
    """The rank, and the suit under it, in the card's top left corner (img is the card, s pixels a unit)."""
    f = font(int(INDEX_SIZE * s))
    probe = ImageDraw.Draw(img)
    l, t, r, b = probe.textbbox((0, 0), rank, font=f)
    tile = Image.new("RGBA", (r - l + 4, b - t + 4), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((2 - l, 2 - t), rank, font=f, fill=tuple(colour) + (255,))
    if len(rank) > 1:
        # (a ten is set narrow, as on a real card, to fit the corner)
        tile = tile.resize((int(tile.width * 0.72), tile.height), Image.LANCZOS)
    put(img, tile, INDEX_X * s - tile.width / 2, INDEX_TOP * s)
    pip(img, kind, INDEX_X * s, INDEX_TOP * s + tile.height + (INDEX_PIP / 2 + 1.5) * s, INDEX_PIP * s, colour)


def court_half(rank, kind, k):
    """The top half of a jack's, queen's or king's frame (COURT_W wide, down to the card's middle), k pixels a
    unit: the court to the waist in the suit's colours, what they hold, the suit's pip in the corner."""
    w, h = COURT_W, 90 - COURT_Y0
    img = Image.new("RGBA", (int(round(w * k)), int(round(h * k))), COURT_CREAM + (255,))
    d = ImageDraw.Draw(img)
    robe, trim = COURT_ROBES[kind]
    hair = COURT_HAIR[rank][kind]
    jewel = COURT_RED if kind in "SC" else COURT_BLUE
    line = max(1, int(0.8 * k))
    c = w / 2

    def pts(p):
        return [(x * k, y * k) for x, y in p]

    def shape(p, fill, outline=COURT_BLACK, width=0.8):
        d.polygon(pts(p), fill=fill)
        if outline is not None:
            d.line(pts(list(p) + [p[0]]), fill=outline, width=max(1, int(width * k)), joint="curve")

    def oval(cx, cy, rx, ry, fill, outline=COURT_BLACK):
        d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=fill, outline=outline,
                  width=line if outline is not None else 0)

    def stroke(p, fill, width):
        d.line(pts(p), fill=fill, width=max(1, int(width * k)), joint="curve")

    def mirror(p):
        return [(w - x, y) for x, y in p]

    # what they hold, behind them: the king a sword and the jack a halberd at his left, the queen a rose
    if rank == "K":
        shape([(c + 24.6, 44), (c + 24.6, 9), (c + 26, 3.5), (c + 27.4, 9), (c + 27.4, 44)], COURT_SILVER)
        stroke([(c + 26, 10), (c + 26, 42)], (150, 156, 168), 0.6)
        shape([(c + 20, 43.5), (c + 32, 43.5), (c + 32, 46), (c + 20, 46)], COURT_GOLD)
        shape([(c + 25, 46), (c + 27, 46), (c + 27, 54), (c + 25, 54)], (120, 70, 36))
        oval(c + 26, 55.3, 1.8, 1.8, COURT_GOLD)
    elif rank == "J":
        stroke([(c + 27, h), (c + 27, 5)], (128, 84, 44), 1.8)
        shape([(c + 27.7, 9), (c + 35, 6), (c + 36.5, 13), (c + 35, 20), (c + 27.7, 17)], COURT_SILVER)
        shape([(c + 26.3, 11), (c + 21.5, 9.5), (c + 21.5, 15.5), (c + 26.3, 14)], COURT_SILVER)
        shape([(c + 25.8, 6), (c + 27, 0.6), (c + 28.2, 6)], COURT_SILVER)
    else:
        stroke([(13, 50), (13.6, 40), (13, 31)], (46, 112, 58), 1.4)
        shape([(13.4, 42), (7, 37.5), (8.4, 43.5)], (60, 134, 70), width=0.5)
        shape([(13.2, 36), (19.5, 33), (18.4, 38.5)], (60, 134, 70), width=0.5)
        for a in range(5):
            ang = a * 2 * math.pi / 5 - math.pi / 2
            oval(13 + 3.3 * math.cos(ang), 27.5 + 3.3 * math.sin(ang), 2.6, 2.6, COURT_RED)
        oval(13, 27.5, 2.1, 2.1, COURT_GOLD)
    # the queen's veil, and the hair behind the head
    if rank == "Q":
        shape([(c - 11, 15), (c - 18, 46), (c + 18, 46), (c + 11, 15)], COURT_VEILS[kind])
        shape([(c - 11, 20), (c - 14, 44), (c - 8, 44), (c - 8, 26)], hair)
        shape(mirror([(c - 11, 20), (c - 14, 44), (c - 8, 44), (c - 8, 26)]), hair)
    elif rank == "K":
        shape([(c - 11.5, 18), (c - 13, 40), (c + 13, 40), (c + 11.5, 18)], hair)
    else:
        shape([(c - 11, 19), (c - 12, 33), (c + 12, 33), (c + 11, 19)], hair)
    # the robe down to the line across the middle: its trim down the front, ermine over the shoulders, a sleeve
    shape([(5, h), (6, 52), (c - 17, 44.5), (c + 17, 44.5), (w - 6, 52), (w - 5, h)], robe)
    shape([(c - 5.5, 44.5), (c + 5.5, 44.5), (c + 7.5, h), (c - 7.5, h)], trim)
    for y in (49, 54, 59, 64):
        oval(c, y, 1.3, 1.3, robe, None)
    for side in (-1, 1):
        a, b = (c + side * 32, 53), (c + side * 17, 46)
        stroke([a, b], (252, 250, 244), 2.6)
        for t in (0.2, 0.5, 0.8):
            oval(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.5, 0.8, COURT_BLACK, None)
    hand = (c + 26, 50.5) if rank in "KJ" else (13, 51)
    sleeve = [(c + 17, 46), (c + 29, 52.5), (c + 25.5, 57), (c + 13, 52)]
    shape(sleeve if rank in "KJ" else mirror(sleeve), trim)
    oval(hand[0], hand[1], 2.9, 2.5, COURT_SKIN)
    # the neck, the ruff and the head
    shape([(c - 3.8, 33), (c + 3.8, 33), (c + 3.8, 44), (c - 3.8, 44)], COURT_SKIN, outline=None)
    oval(c, 44.5, 15.5, 3.5, (252, 252, 248))
    for x in range(int(c - 13), int(c + 14), 3):
        d.arc([(x - 1.5) * k, 42 * k, (x + 1.5) * k, 47 * k], 20, 160, fill=COURT_BLACK, width=max(1, line // 2))
    oval(c, 24.5, 10, 11.8, COURT_SKIN)
    # the face
    for side in (-1, 1):
        oval(c + side * 3.7, 23.6, 2.1, 1.25, (255, 255, 255), None)
        oval(c + side * 3.7, 23.7, 1.05, 1.05, COURT_BLACK, None)
    brow = tuple(int(v * 0.55) for v in hair)
    stroke([(c - 6.2, 20.9), (c - 2.2, 20.3)], brow, 0.8)
    stroke([(c + 2.2, 20.3), (c + 6.2, 20.9)], brow, 0.8)
    stroke([(c + 0.3, 24.2), (c - 0.9, 28.8), (c + 1, 29)], (176, 120, 100), 0.6)
    if rank == "K":
        shape([(c - 10, 25.5), (c - 9, 33), (c - 5, 39.5), (c, 43), (c + 5, 39.5), (c + 9, 33), (c + 10, 25.5),
               (c + 6.5, 30.5), (c, 33), (c - 6.5, 30.5)], hair)
        shape([(c - 5, 30.6), (c, 29.2), (c + 5, 30.6), (c, 31.8)], hair, width=0.5)
        stroke([(c - 1.6, 32.8), (c + 1.6, 32.8)], COURT_RED, 0.8)
    else:
        stroke([(c - 2.2, 31.8), (c + 2.2, 31.8)], COURT_RED, 1.0)
        for side in (-1, 1):
            oval(c + side * 5, 28.2, 1.7, 1.1, (246, 192, 182), None)
    # the hair over the brow, and the crown, coronet or cap
    if rank == "K":
        shape([(c - 10, 19.5), (c - 8.5, 14.5), (c + 8.5, 14.5), (c + 10, 19.5), (c, 17.5)], hair)
        shape([(c - 11, 15), (c - 11, 6.5), (c - 6.8, 10.5), (c - 3.5, 2.5), (c, 9), (c + 3.5, 2.5), (c + 6.8, 10.5),
               (c + 11, 6.5), (c + 11, 15)], COURT_GOLD)
        for x in (-6, 0, 6):
            oval(c + x, 12.6, 1.25, 1.25, jewel, None)
        for x, y in ((-11, 5.6), (-3.5, 1.8), (3.5, 1.8), (11, 5.6)):
            oval(c + x, y, 1.0, 1.0, COURT_GOLD)
    elif rank == "Q":
        shape([(c - 10, 21.5), (c - 8, 15), (c + 8, 15), (c + 10, 21.5), (c + 5, 18.6), (c, 20), (c - 5, 18.6)], hair)
        shape([(c - 9.5, 16), (c - 9.5, 10.5), (c - 5, 13.5), (c, 6.5), (c + 5, 13.5), (c + 9.5, 10.5), (c + 9.5, 16)],
              COURT_GOLD)
        oval(c, 12, 1.3, 1.3, jewel, None)
    else:
        shape([(c - 10, 20), (c - 9, 15), (c + 9, 15), (c + 10, 20), (c + 5, 18), (c, 19.5), (c - 5, 18)], hair)
        shape([(c - 13, 17), (c - 11.5, 9.5), (c - 1, 5.5), (c + 11, 9), (c + 13, 17)], trim)
        stroke([(c - 12.7, 16.2), (c + 12.7, 16.2)], robe, 1.8)
        shape([(c - 8, 10), (c - 16, 3), (c - 21.5, 2), (c - 15.5, 8.5), (c - 10.5, 13)], jewel, width=0.6)
    # the suit's pip in the frame's corner, and the frame's edge (its foot is the line across the middle)
    pip(img, kind, 7 * k, 8 * k, 9.5 * k, SUITS[kind])
    d.rectangle([0, 0, img.width - 1, img.height - 1], outline=COURT_BLACK, width=max(1, int(1.0 * k)))
    d.rectangle([2 * k, 2 * k, img.width - 1 - 2 * k, img.height + 4 * k], outline=COURT_GOLD,
                width=max(1, int(0.8 * k)))
    return img


def face(d, img, x0, y0, x1, y1, card, s):
    """One card's face (rank and suit: "10H") over the box (x0, y0)-(x1, y1), s pixels a unit (see PIPS)."""
    rank, st = card[:-1], card[-1]
    colour = SUITS[st]
    d.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], radius=7 * s, fill=(252, 250, 244), outline=(180, 176, 170),
                        width=s)
    cw, ch = int(round(x1 - x0)), int(round(y1 - y0))
    # what is drawn once and again turned round: the corner, and the court's top half
    half = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    corner(half, rank, st, s, colour)
    if rank in ("K", "Q", "J"):
        top = court_half(rank, st, 2 * s)
        top = top.resize((int(round(COURT_W * s)), int(round((90 - COURT_Y0) * s))), Image.LANCZOS)
        put(half, top, COURT_X0 * s, COURT_Y0 * s)
    card_img = half.copy()
    card_img.alpha_composite(half.transpose(Image.ROTATE_180))
    if rank == "A":
        pip(card_img, st, cw / 2, ch / 2, ACE_SIZE * s, colour)
    elif rank not in ("K", "Q", "J"):
        for col, down_frac in PIPS[int(rank)]:
            px = cw / 2 + col * PIP_SIDE * s
            py = (PIP_TOP + down_frac * (PIP_BOTTOM - PIP_TOP)) * s
            pip(card_img, st, px, py, PIP_SIZE * s, colour, flip=down_frac > 0.5)
    put(img, card_img, x0, y0)


def back(img, x0, y0, x1, y1, s, whole=False):
    """The casino's red back over the box (whole: its lattice to every corner; the felt's own cards keep the
    lattice they have always had, missing from the bottom right in one direction)."""
    bw, bh = int(x1 - x0), int(y1 - y0)
    b = Image.new("RGB", (bw, bh), (150, 14, 30))
    bd = ImageDraw.Draw(b)
    step = 8 * s
    for k in (range(-bh // step - 1, (bw + bh) // step + 2) if whole else range(-24, 24)):
        bd.line([(k * 8 * s, 0), (k * 8 * s + bh, bh)], fill=(180, 40, 50), width=2 * s)
        bd.line([(k * 8 * s, 0), (k * 8 * s - bh, bh)], fill=(180, 40, 50), width=2 * s)
    bd.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=5 * s, outline=GOLD, width=3 * s)
    crest(bd, bw / 2, bh / 2, 18 * s, GOLD, 2 * s)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], radius=7 * s, fill=(250, 248, 240))
    m = 5 * s
    mask = Image.new("L", (bw - 2 * m, bh - 2 * m), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, bw - 2 * m - 1, bh - 2 * m - 1], radius=5 * s, fill=255)
    img.paste(b.crop((m, m, bw - m, bh - m)), (int(x0) + m, int(y0) + m), mask)


def button(d, cx, cy, r, s):
    """The dealer's button: an ivory disc, DEALER round its rim."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(246, 242, 230), outline=(40, 36, 34), width=2 * s)
    d.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8], outline=(160, 120, 50), width=2 * s)
    centred(d, cx, cy, "D", font(int(r * 1.0)), (30, 26, 24))


# The same deck large, for the game's own screen (Larsons-Multiplayer-Game's assets/casino/poker_cards_large.png:
# a player's two cards and the five on the table drawn big over the felt): 256 x 360 a card, drawn at four
# times the 128 x 180 card's size and brought down, clear round each card's rounded corners so nothing of its
# cell shows past them.
DECK_CELL_LARGE = (256, 360)


def deck(large=False):
    """The whole deck (see DECK_RANKS): 13 x 5 cells of 128 x 180, drawn at twice the size and brought down;
    large: 256 x 360 cells drawn at four times the size, clear round each card (DECK_CELL_LARGE)."""
    s = 4 if large else 2
    cw, chh = DECK_CELL
    if large:
        # (clear, but the card's own ivory, so its edge stays ivory as it is brought down)
        img = Image.new("RGBA", (13 * cw * s, 5 * chh * s), (252, 250, 244, 0))
    else:
        img = Image.new("RGB", (13 * cw * s, 5 * chh * s), (24, 70, 40))
    d = ImageDraw.Draw(img)
    for si, st in enumerate(DECK_SUITS):
        for ri, rank in enumerate(DECK_RANKS):
            x0, y0 = ri * cw * s, si * chh * s
            face(d, img, x0, y0, x0 + cw * s, y0 + chh * s, rank + st, s)
    back(img, 0, 4 * chh * s, cw * s, 5 * chh * s, s, whole=large)
    d = ImageDraw.Draw(img)
    button(d, cw * s * 1.5, 4.5 * chh * s, cw * s * 0.45, s)
    size = DECK_CELL_LARGE if large else DECK_CELL
    return down(img, (13 * size[0], 5 * size[1]))


CHIPS = [("1", (240, 238, 232), (30, 60, 160)), ("5", (200, 24, 32), (250, 248, 240)),
         ("25", (24, 130, 60), (250, 248, 240)), ("100", (22, 22, 24), (250, 248, 240)),
         ("500", (110, 40, 160), (250, 248, 240)), ("1K", (230, 180, 40), (110, 16, 30))]


def chips(w=1024, h=256):
    """Casino chips, six of them (1, 5, 25, 100, 500, 1K): a top in each cell of the first row (128
    across), the edge's stripes under it in the second."""
    s = 2
    img = Image.new("RGB", (w * s, h * s), (0, 0, 0))
    d = ImageDraw.Draw(img)
    cs = 128 * s
    for i, (value, body, spot) in enumerate(CHIPS):
        x0 = i * cs
        cx, cy, r = x0 + cs / 2, cs / 2, cs / 2 - 2
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=body)
        for k in range(8):
            a0 = k * 45 - 8
            d.pieslice([cx - r, cy - r, cx + r, cy + r], a0, a0 + 16, fill=spot)
        d.ellipse([cx - r * 0.72, cy - r * 0.72, cx + r * 0.72, cy + r * 0.72], fill=body, outline=spot, width=6)
        d.ellipse([cx - r * 0.6, cy - r * 0.6, cx + r * 0.6, cy + r * 0.6], outline=GOLD, width=4)
        centred(d, cx, cy, value, font(int(r * (0.62 if len(value) < 3 else 0.48))), spot)
        # the edge: the body's colour, the spots as stripes
        y0 = cs
        d.rectangle([x0, y0, x0 + cs, y0 + cs], fill=body)
        for k in range(8):
            sx = x0 + (k + 0.5) * cs / 8
            d.rectangle([sx - cs / 40, y0, sx + cs / 40, y0 + cs], fill=spot)
    return down(img, (w, h))


# ------------------------------------------------------------------ roulette close up (the game's own screen)

# The layout's part of felt_roulette's picture (pixels of its 2048 x 1024: left, top, right, bottom), the part
# the game shows large to bet on (its casino/Wheel works out the spots in the felt's own fractions)
LAYOUT_CROP = (57, 66, 1911, 884)

# The colours of roulette's own chips, a colour for each stool ("wheel checks": worth what their player bets)
WHEEL_CHIPS = [(230, 60, 140), (60, 160, 235), (245, 140, 40), (150, 90, 220), (240, 210, 60), (40, 190, 170),
               (235, 235, 235), (150, 95, 60)]


def roulette_layout():
    """Roulette's layout as the game shows it large to bet on (its assets/casino/roulette_layout.png): cut from
    the felt on the table (felt_roulette, LAYOUT_CROP), so the two are one and the same."""
    return felt_roulette().crop(LAYOUT_CROP)


def roulette_chips(w=1024, h=256):
    """Roulette's chips, one colour for each stool (WHEEL_CHIPS), as casino_chips.png lays chips out: the top of
    each in a cell of the first row (128 across), the edge's stripes under it. No value on them: a gold ring and
    the casino's diamond in the middle, cream inlays round the rim."""
    s = 2
    img = Image.new("RGB", (w * s, h * s), (0, 0, 0))
    d = ImageDraw.Draw(img)
    cs = 128 * s
    cream = (246, 238, 220)
    for i, body in enumerate(WHEEL_CHIPS):
        x0 = i * cs
        cx, cy, r = x0 + cs / 2, cs / 2, cs / 2 - 2
        shade = tuple(int(v * 0.72) for v in body)
        inlay = (60, 54, 50) if sum(body) > 600 else cream
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=body)
        for k in range(4):
            a0 = k * 90 + 45 - 11
            d.pieslice([cx - r, cy - r, cx + r, cy + r], a0, a0 + 22, fill=inlay)
        d.ellipse([cx - r * 0.8, cy - r * 0.8, cx + r * 0.8, cy + r * 0.8], fill=shade)
        d.ellipse([cx - r * 0.74, cy - r * 0.74, cx + r * 0.74, cy + r * 0.74], fill=body)
        d.ellipse([cx - r * 0.56, cy - r * 0.56, cx + r * 0.56, cy + r * 0.56], outline=GOLD, width=5)
        dl, dw = r * 0.3, r * 0.2
        d.polygon([(cx, cy - dl), (cx + dw, cy), (cx, cy + dl), (cx - dw, cy)], fill=GOLD, outline=GOLD_DARK)
        # the edge: the body's colour, the inlays as stripes
        y0 = cs
        d.rectangle([x0, y0, x0 + cs, y0 + cs], fill=body)
        for k in range(4):
            sx = x0 + (k + 0.5) * cs / 4
            d.rectangle([sx - cs / 22, y0, sx + cs / 22, y0 + cs], fill=inlay)
    return down(img, (w, h))


def roulette_bowl(n=1024):
    """The wheel's bowl round its turning part, seen from above, the half metre of its radius out to the
    picture's edge (clear inside it, where roulette_wheel.png turns, and outside it): the gilt lip over the
    turning part (0.405 to 0.42 m), the slope with its eight gold diamonds that knock the ball about (to 0.455),
    the ball's track (to 0.476), the polished rim - as casino_room.py turns the bowl itself."""
    s = 2
    N = n * s
    c = (N - 1) / 2
    yy, xx = np.mgrid[0:N, 0:N]
    rho = np.hypot(xx - c, yy - c) / (N / 2) * 0.5             # metres from the wheel's middle
    ang = np.arctan2(yy - c, xx - c)
    grain = noise2(N, N, 6, 90, 57, octaves=3)
    # polished mahogany going round the bowl (its grain along the round), darker toward the inside
    wood = mix((70, 24, 12), (150, 66, 30), 0.35 + 0.5 * grain)
    out = np.zeros((N, N, 3))
    alpha = np.zeros((N, N))
    rim = rho >= 0.476
    track = (rho >= 0.455) & (rho < 0.476)
    slope = (rho >= 0.42) & (rho < 0.455)
    lip = (rho >= 0.405) & (rho < 0.42)
    # the rim: wood lit along its round top, a gold line at its outer edge
    lit = 1.0 - np.abs(rho - 0.488) / 0.012
    out[rim] = (wood * (0.85 + 0.35 * np.clip(lit, 0, 1))[..., None])[rim]
    gold_line = (rho >= 0.494) & (rho < 0.4985)
    out[gold_line] = np.array(GOLD, float)
    # the track: darker, polished smooth (a soft sheen down the middle of it), its wall a dark ring
    sheen = np.clip(1.0 - np.abs(rho - 0.465) / 0.01, 0, 1)
    tr = mix((52, 18, 8), (120, 56, 28), 0.3 + 0.4 * grain) * (0.8 + 0.45 * sheen)[..., None]
    out[track] = tr[track]
    wall = (rho >= 0.472) & (rho < 0.477)
    out[wall] = (wood * 0.45)[wall]
    # the slope: wood, shaded down toward the turning part
    k = np.clip((rho - 0.42) / 0.035, 0, 1)
    out[slope] = (wood * (0.62 + 0.3 * k)[..., None])[slope]
    # the gilt lip
    g = np.clip((rho - 0.405) / 0.015, 0, 1)
    out[lip] = mix(GOLD_DARK, GOLD_LIGHT, 0.25 + 0.6 * np.sin(np.pi * g))[lip]
    alpha[(rho >= 0.405) & (rho <= 0.5)] = 255
    img = Image.fromarray(np.dstack([np.clip(out, 0, 255), alpha]).astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(img)
    # the eight diamonds on the slope, standing one way and the next across
    px = N / 2 / 0.5
    for i in range(8):
        a = (i + 0.5) * math.pi / 4
        x, y = c + 0.4375 * px * math.cos(a), c + 0.4375 * px * math.sin(a)
        ca, sa = math.cos(a), math.sin(a)
        if i % 2:
            ca, sa = -sa, ca
        dl, dw = 0.011 * px, 0.0045 * px
        pts = [(x + ca * dl, y + sa * dl), (x - sa * dw, y + ca * dw), (x - ca * dl, y - sa * dl), (x + sa * dw, y - ca * dw)]
        d.polygon(pts, fill=GOLD, outline=GOLD_DARK)
        d.line([pts[0], pts[2]], fill=GOLD_LIGHT, width=3)
    return down(img, (n, n))


# ------------------------------------------------------------------ all of them

def write_all(out_dir=OUT):
    made = {
        "casino_carpet.png": carpet(),
        "casino_carpet_blue.png": carpet(base=(20, 34, 86), ground=(10, 18, 50), accent=(150, 26, 40),
                                         accent_dark=(90, 10, 22), seed=4),
        "casino_marble.jpg": marble(),
        "casino_marble_floor.jpg": marble_floor(),
        "casino_medallion.jpg": medallion_floor(),
        "casino_damask.jpg": damask(),
        "casino_wood.jpg": wood(),
        "casino_wainscot.jpg": wainscot(),
        "casino_planks.jpg": planks(),
        "casino_coffer.jpg": coffer(),
        "casino_fresco.jpg": fresco(),
        "casino_velvet.png": velvet(),
        "casino_painting_sunset.jpg": painting("sunset"),
        "casino_painting_harbour.jpg": painting("harbour", seed=19),
        "felt_poker.jpg": felt_poker(),
        "felt_blackjack.jpg": felt_blackjack(),
        "felt_roulette.jpg": felt_roulette(),
        "felt_craps.jpg": felt_craps(),
        "felt_wheel.jpg": felt_wheel(),
        "roulette_wheel.png": roulette_wheel(),
        "roulette_bowl.png": roulette_bowl(),
        "roulette_layout.png": roulette_layout(),
        "roulette_chips.png": roulette_chips(),
        "big_six_wheel.png": big_six(),
        "casino_cards.png": cards(),
        "casino_chips.png": chips(),
        "poker_cards.png": deck(),
        "poker_cards_large.png": deck(large=True),
    }
    made["slot_symbols.png"] = slot_symbols()
    made["slot_glass.png"] = slot_glass()
    for k in range(len(SLOT_THEMES)):
        made[f"slot_art_{k}.png"] = slot_art(k)
    paths = {}
    for name, img in made.items():
        paths[name] = save(img, name, out_dir)
    return paths


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    for name, path in write_all(out).items():
        print("[casino art]", path)
