"""
The textures of the rooms a player can unlock at the prize counter (Larsons-Multiplayer-Game's
tokens/Unlockables: room_office, room_medieval, room_beach), made with numpy and Pillow as
arcade_art's are:

    python arcade_theme_art.py [out_dir]          # writes every one of them

The office: carpet tiles, painted walls, a ceiling of tiles, the city seen from its windows, a
whiteboard and a clock. The castle: stone walls and a flagged floor, oak boards, three banners, a
torch's flame, a stained glass window and a long rug. The beach: sand, the sea, the sky all round,
weathered and painted boards, a palm's frond and the arcade's sign.

Opaque ones are JPEG (a fraction of a PNG's size in the room's .glb); those with cut-out edges (a
banner's tails, a flame, a frond, a window's arch) are PNG with alpha. What tiles tiles both ways.
"""

import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import arcade_art as ART  # noqa: E402
from arcade_art import noise, rng, text_mask, to8  # noqa: E402

OUT = os.path.join(HERE, "textures")


def save(arr, name, out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    im = Image.fromarray(arr)
    if name.endswith(".jpg"):
        im.convert("RGB").save(path, quality=88, optimize=True)
    else:
        im.save(path, optimize=True)
    return path


def courses(w, h, rows, min_w, max_w, seed):
    """Blocks laid in rows (a wall's stones, a floor's flags, boards), tiling both ways: for each
    pixel the block it is in (0..n-1) and how far it is from that block's edge, in pixels."""
    r = rng(seed)
    ids = np.zeros((h, w), np.int32)
    edge = np.zeros((h, w))
    n = 0
    for i in range(rows):
        y0, y1 = int(round(i * h / rows)), int(round((i + 1) * h / rows))
        ws = []
        while sum(ws) < w:
            ws.append(int(r.integers(min_w, max_w + 1)))
        ws[-1] -= sum(ws) - w
        if ws[-1] < min_w // 2 and len(ws) > 1:
            last = ws.pop()
            ws[-1] += last
        x = int(r.integers(0, w))
        dy = np.minimum(np.arange(y1 - y0) + 0.5, (y1 - y0) - np.arange(y1 - y0) - 0.5)
        for bw in ws:
            xs = np.arange(x, x + bw) % w
            dx = np.minimum(np.arange(bw) + 0.5, bw - np.arange(bw) - 0.5)
            ids[y0:y1, xs] = n
            edge[y0:y1, xs] = np.minimum(dy[:, None], dx[None, :])
            n += 1
            x += bw
    return ids, edge, n


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ the office

def office_carpet(n=1024, seed=41):
    """Carpet tiles, 50 cm, a 2 m repeat: blue-grey tweed, each tile's pile laid a quarter turn from
    its neighbours', so the floor shows a faint chequer."""
    r = rng(seed)
    t = n // 4
    y, x = np.mgrid[0:n, 0:n]
    tile = (y // t) * 4 + x // t
    shade = (0.95 + 0.1 * r.random(16))[tile]
    turn = ((y // t + x // t) % 2).astype(bool)
    along = np.where(turn, x, y)
    grain = 0.93 + 0.07 * np.sin(along * 2 * math.pi / 5.0 + 3 * noise(n, n, 32, seed + 1, 2))
    fine = 0.88 + 0.24 * r.random((n, n))
    fleck = r.random((n, n)) < 0.03
    base = np.array([66, 76, 92], float) / 255
    img = base[None, None, :] * (shade * grain * fine)[..., None]
    img[fleck] = img[fleck] * 0.6 + np.array([0.55, 0.6, 0.7]) * 0.4
    seam = (np.minimum(x % t, t - 1 - x % t) < 1) | (np.minimum(y % t, t - 1 - y % t) < 1)
    img[seam] *= 0.72
    return to8(img)


def office_wall(n=512, seed=42):
    """Painted plaster, a warm grey (greige: dark enough for the sun to show on it)."""
    nz = noise(n, n, 8, seed, 4)
    c = np.array([196, 190, 178], float) / 255
    img = c[None, None, :] * (0.96 + 0.06 * nz[..., None])
    return to8(img)


def office_ceiling(n=512, seed=43):
    """Ceiling tiles, 60 cm, two by two in the texture (a 1.2 m repeat), in their white T-bars."""
    r = rng(seed)
    img = np.ones((n, n, 3)) * np.array([232, 231, 225], float) / 255
    pits = np.asarray(Image.fromarray(((r.random((n, n)) < 0.05) * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(0.7)), float) / 255
    img *= (1.0 - 0.35 * pits)[..., None]
    img *= (0.97 + 0.05 * noise(n, n, 16, seed, 3))[..., None]
    t = n // 2
    y, x = np.mgrid[0:n, 0:n]
    dx = np.minimum(x % t, t - x % t)
    dy = np.minimum(y % t, t - y % t)
    d = np.minimum(dx, dy)
    img[d < 5] = np.array([240, 240, 238]) / 255
    img[(d >= 5) & (d < 7)] *= 0.8
    return to8(img)


def office_view(w=1024, h=512, seed=44):
    """The city from an office window by day: the sky, a few clouds, towers of glass and stone, trees."""
    r = rng(seed)
    v = np.linspace(1, 0, h)[:, None]
    top = np.array([86, 146, 228], float) / 255
    low = np.array([206, 226, 244], float) / 255
    img = np.broadcast_to(low + (top - low) * (v ** 0.8)[..., None], (h, w, 3)).copy()
    cl = noise(h, w, 4, seed, 4)
    cl = smoothstep(0.55, 0.75, cl) * smoothstep(0.35, 0.65, v)
    img = img * (1 - cl[..., None]) + np.array([1.0, 1.0, 1.0]) * cl[..., None]
    im = Image.fromarray(to8(img))
    d = ImageDraw.Draw(im)
    # the far towers, paler, then the near ones
    for layer, (count, hmin, hmax, tint) in enumerate(((26, 0.30, 0.62, 0.62), (16, 0.25, 0.72, 0.85))):
        xs = np.sort(r.random(count)) * w
        for x in xs:
            bw = 40 + r.random() * 90
            bh = (hmin + r.random() * (hmax - hmin)) * h
            col = np.array([150, 165, 185]) * (0.8 + 0.25 * r.random())
            if r.random() < 0.4:
                col = np.array([196, 180, 160]) * (0.8 + 0.2 * r.random())
            c = tuple(int(min(255, k * tint + 255 * (1 - tint) * 0.8)) for k in col)
            x0, y0 = int(x - bw / 2), int(h - bh)
            d.rectangle([x0, y0, x0 + bw, h], fill=c)
            # its windows
            wc = tuple(int(k * 0.8 + 40) for k in c)
            for yy in range(y0 + 8, h - 10, 14):
                for xx in range(x0 + 6, int(x0 + bw) - 8, 12):
                    d.rectangle([xx, yy, xx + 6, yy + 8], fill=wc)
    # trees along the street
    for x in range(-20, w + 20, 18):
        rr = 14 + r.random() * 16
        yc = h - 10 - r.random() * 18
        g = (int(60 + r.random() * 40), int(120 + r.random() * 40), int(50 + r.random() * 30))
        d.ellipse([x - rr, yc - rr, x + rr, yc + rr], fill=g)
    d.rectangle([0, h - 8, w, h], fill=(90, 96, 100))
    return np.asarray(im)


def office_whiteboard(w=1024, h=512, seed=45):
    """A whiteboard: this quarter's high scores, a bar chart going up, an arrow and a goal."""
    r = rng(seed)
    img = np.ones((h, w, 3)) * 0.96
    img *= (0.985 + 0.02 * noise(h, w, 6, seed, 3))[..., None]
    blue, red, black, green = (30, 60, 170), (190, 30, 40), (30, 30, 34), (20, 130, 60)
    ART.paste_mask(img, text_mask("HIGH SCORES - Q4", 5), 40, 30, blue)
    rows = [("1. LARSON", "99990"), ("2. PLAYER 2", "87650"), ("3. AAA", "54320")]
    for i, (name, score) in enumerate(rows):
        ART.paste_mask(img, text_mask(name, 3), 50, 110 + i * 42, black)
        ART.paste_mask(img, text_mask(score, 3), 330, 110 + i * 42, red)
    # the chart: bars climbing, an arrow over them
    im = Image.fromarray(to8(img))
    d = ImageDraw.Draw(im)
    x0, y0 = 600, 440
    d.line([(x0, y0), (x0 + 360, y0)], fill=black, width=4)
    d.line([(x0, y0), (x0, y0 - 300)], fill=black, width=4)
    for k in range(6):
        bh = 40 + k * 42 + r.random() * 20
        d.rectangle([x0 + 18 + k * 56, y0 - bh, x0 + 54 + k * 56, y0 - 4], outline=blue, width=4)
    d.line([(x0 + 20, y0 - 80), (x0 + 330, y0 - 320)], fill=green, width=6)
    d.polygon([(x0 + 342, y0 - 330), (x0 + 300, y0 - 318), (x0 + 326, y0 - 288)], fill=green)
    img = np.asarray(im, float) / 255
    ART.paste_mask(img, text_mask("GOAL: BEAT LEVEL 9!", 3), 50, 300, green)
    ART.paste_mask(img, text_mask("NO CABINETS AT LUNCH", 2), 50, 360, red)
    return to8(img)


def office_clock(n=256):
    """A wall clock's face: twelve marks, the hands at ten past ten."""
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    rr = np.hypot(x, y)
    img = np.ones((n, n, 3)) * 0.97
    img[rr > 0.9] = 0.12
    im = Image.fromarray(to8(img))
    d = ImageDraw.Draw(im)
    c = n / 2
    for k in range(12):
        a = k * math.pi / 6
        r0, r1 = (0.62, 0.82) if k % 3 == 0 else (0.7, 0.82)
        d.line([(c + math.sin(a) * r0 * c, c - math.cos(a) * r0 * c),
                (c + math.sin(a) * r1 * c, c - math.cos(a) * r1 * c)], fill=(20, 20, 24), width=6 if k % 3 == 0 else 3)
    for a, length, width in ((math.radians(305), 0.45, 8), (math.radians(60), 0.68, 5)):
        d.line([(c, c), (c + math.sin(a) * length * c, c - math.cos(a) * length * c)], fill=(20, 20, 24), width=width)
    d.ellipse([c - 7, c - 7, c + 7, c + 7], fill=(190, 30, 40))
    return np.asarray(im)


# ------------------------------------------------------------------ the castle

def castle_stone(n=1024, seed=51):
    """A castle's wall: courses of dressed stone, 25 cm high, a 2 m repeat, in grey-brown mortar."""
    r = rng(seed)
    ids, edge, count = courses(n, n, 8, 150, 360, seed)
    tone = 0.72 + 0.4 * r.random(count)
    hue = r.normal(0, 0.012, (count, 3)) + r.normal(0, 0.02, (count, 1))
    base = np.array([132, 124, 112], float) / 255
    img = (base[None, None, :] + hue[ids]) * tone[ids][..., None]
    img *= (0.82 + 0.3 * noise(n, n, 24, seed + 1, 4))[..., None]
    img *= (0.9 + 0.12 * r.random((n, n)))[..., None]
    bevel = np.clip(edge / 12.0, 0, 1) ** 0.5
    img *= (0.62 + 0.38 * bevel)[..., None]
    mortar = edge < 4.5
    img[mortar] = (np.array([82, 77, 70], float) / 255) * (0.85 + 0.2 * r.random((int(mortar.sum()), 1)))
    return to8(img)


def castle_floor(n=1024, seed=52):
    """Flagstones, worn smooth: 75 cm rows of slabs, a 3 m repeat."""
    r = rng(seed)
    ids, edge, count = courses(n, n, 4, 190, 340, seed)
    tone = 0.75 + 0.35 * r.random(count)
    base = np.array([104, 100, 96], float) / 255
    img = base[None, None, :] * tone[ids][..., None]
    img *= (0.84 + 0.26 * noise(n, n, 12, seed + 1, 4))[..., None]
    cracks = np.abs(noise(n, n, 6, seed + 2, 3) - 0.5) < 0.008
    img[cracks] *= 0.6
    bevel = np.clip(edge / 8.0, 0, 1) ** 0.6
    img *= (0.7 + 0.3 * bevel)[..., None]
    img[edge < 4] = np.array([44, 41, 38], float) / 255
    return to8(img)


def wood_boards(n, rows, base, seed, grain=0.12, gap=(0.35, 3)):
    """Boards running across (u), rows of them down (v), their grain and the gaps between."""
    r = rng(seed)
    ids, edge, count = courses(n, n, rows, n // 3, n, seed)
    tone = 0.8 + 0.35 * r.random(count)
    y, x = np.mgrid[0:n, 0:n]
    wav = noise(n, n, 4, seed + 1, 3)
    lines = 0.5 + 0.5 * np.sin((y + 14 * wav) * 2 * math.pi / 9.0 + ids * 1.7)
    img = np.array(base, float)[None, None, :] / 255 * tone[ids][..., None]
    img *= (1 - grain + grain * lines)[..., None]
    img *= (0.9 + 0.15 * noise(n, n, 32, seed + 2, 2))[..., None]
    k, width = gap
    img[edge < width] *= k
    return img


def castle_wood(n=512, seed=53):
    """Dark oak boards, 17 cm wide, a 1 m repeat: the ceiling, its beams and the doors."""
    return to8(wood_boards(n, 6, (84, 56, 34), seed, grain=0.18))


def castle_banner(kind, w=256, h=640, seed=54):
    """A banner with a swallowtail: its field, a gold border and a charge - a chevron and three
    stars (crimson), a cross and a crown (blue), a tower (green). Alpha: cut round its tails."""
    fields = {0: (150, 18, 26), 1: (24, 48, 140), 2: (22, 104, 52)}
    gold, silver = (226, 182, 60), (214, 214, 220)
    trim = silver if kind == 1 else gold
    im = Image.new("RGBA", (w, h), fields[kind] + (255,))
    d = ImageDraw.Draw(im)
    notch = int(h * 0.16)
    d.polygon([(0, h), (w // 2, h - notch), (w, h), (w, h + 1), (0, h + 1)], fill=(0, 0, 0, 0))
    b = 12
    d.line([(b // 2, 0), (b // 2, h - 4)], fill=trim, width=b)
    d.line([(w - b // 2, 0), (w - b // 2, h - 4)], fill=trim, width=b)
    d.line([(0, b // 2), (w, b // 2)], fill=trim, width=b)
    d.line([(4, h - 2), (w // 2, h - notch - 2)], fill=trim, width=b)
    d.line([(w // 2, h - notch - 2), (w - 4, h - 2)], fill=trim, width=b)
    cx, cy = w / 2, h * 0.42

    def star(x, y, r, col):
        pts = []
        for k in range(10):
            rr = r if k % 2 == 0 else r * 0.42
            a = -math.pi / 2 + k * math.pi / 5
            pts.append((x + rr * math.cos(a), y + rr * math.sin(a)))
        d.polygon(pts, fill=col)
    if kind == 0:
        d.polygon([(30, cy + 60), (cx, cy - 40), (w - 30, cy + 60), (w - 30, cy + 110), (cx, cy + 10),
                   (30, cy + 110)], fill=gold)
        star(cx, cy - 120, 34, gold)
        star(70, cy + 180, 30, gold)
        star(w - 70, cy + 180, 30, gold)
    elif kind == 1:
        d.rectangle([cx - 16, 60, cx + 16, h - notch - 40], fill=silver)
        d.rectangle([40, cy - 16, w - 40, cy + 16], fill=silver)
        # the crown over the cross
        d.polygon([(cx - 50, 150), (cx - 50, 100), (cx - 28, 126), (cx, 88), (cx + 28, 126), (cx + 50, 100),
                   (cx + 50, 150)], fill=gold)
        d.rectangle([cx - 50, 150, cx + 50, 164], fill=gold)
    else:
        x0, x1, y0, y1 = cx - 60, cx + 60, cy - 70, cy + 150
        d.rectangle([x0, y0, x1, y1], fill=gold)
        for k in range(5):
            if k % 2 == 0:
                d.rectangle([x0 + k * 24, y0 - 26, x0 + k * 24 + 24, y0], fill=gold)
        d.chord([cx - 26, y1 - 90, cx + 26, y1 - 38], 180, 360, fill=fields[kind])
        d.rectangle([cx - 26, y1 - 64, cx + 26, y1], fill=fields[kind])
        for wx in (x0 + 22, x1 - 36):
            d.rectangle([wx, y0 + 30, wx + 14, y0 + 58], fill=fields[kind])
    a = np.asarray(im, float) / 255
    # cloth: soft folds hanging down it, and its weave
    x = np.arange(w)
    folds = 0.86 + 0.14 * np.cos(x * 2 * math.pi * 2.5 / w)
    a[..., :3] *= folds[None, :, None] * (0.94 + 0.08 * noise(h, w, 24, seed, 2))[..., None]
    return to8(a)


def castle_flame(w=128, h=256, seed=55):
    """A torch's flame: white-yellow at its heart, orange to red at its edge; cut out round it."""
    y, x = np.mgrid[0:h, 0:w]
    t = 1 - (y + 0.5) / h                       # 0 at the bottom, 1 at the tip
    u = (x + 0.5) / w * 2 - 1
    wob = (noise(h, w, 4, seed, 2) - 0.5) * 0.25
    width = 0.78 * np.sin(np.clip(t, 0, 1) ** 0.7 * math.pi) ** 0.8 * (1 - 0.55 * t) + 0.02
    d = np.abs(u + wob * t) / np.maximum(width, 1e-3)
    inside = d < 1.0
    core = np.clip(1 - d, 0, 1) * np.clip(1.1 - t, 0, 1)
    img = np.zeros((h, w, 4))
    img[..., 0] = 1.0
    img[..., 1] = 0.35 + 0.6 * core
    img[..., 2] = 0.05 + 0.6 * core ** 2
    img[..., 3] = inside
    return to8(img)


def castle_glass(w=256, h=640, seed=56):
    """A lancet of stained glass: jewel-coloured panes in their leading, a rose at the top; cut out
    round its pointed arch."""
    r = rng(seed)
    pal = np.array([(170, 20, 30), (30, 60, 170), (220, 170, 40), (30, 130, 70), (110, 40, 140), (40, 140, 170)],
                   float) / 255
    pts = np.stack([r.random(70) * w, r.random(70) * h], 1)
    y, x = np.mgrid[0:h, 0:w]
    dist = np.stack([np.hypot(x - px, y - py) for px, py in pts], -1)
    order = np.argsort(dist, -1)
    near, second = np.take_along_axis(dist, order[..., :1], -1)[..., 0], np.take_along_axis(dist, order[..., 1:2], -1)[..., 0]
    cell = order[..., 0]
    img = pal[r.integers(len(pal), size=len(pts))][cell] * (0.85 + 0.3 * r.random(len(pts)))[cell][..., None]
    lead = (second - near) < 3.0
    # the rose: a ring of petals round the top's middle
    cx, cy = w / 2, h * 0.3
    rr = np.hypot(x - cx, y - cy)
    ang = np.arctan2(y - cy, x - cx)
    rose = rr < w * 0.33
    petal = (np.cos(ang * 8) * 0.5 + 0.5) * w * 0.12 + w * 0.16
    img[rose] = np.where((rr < petal)[rose][:, None], pal[2] * 1.05, pal[1] * 0.9)
    lead |= rose & ((np.abs(rr - w * 0.33) < 3) | (np.abs(rr - petal) < 2.5))
    img[lead] = 0.06
    # the pointed arch: two arcs as wide as the window, each from the other side's springing
    ys = 0.866 * w + 4
    da = w - np.hypot(x - w, y - ys)             # inside the left arc (centred on the right)
    db = w - np.hypot(x - 0.0, y - ys)
    above = y < ys
    inside = ~above | ((da > 0) & (db > 0))
    frame = 7
    edge = (x < frame) | (x >= w - frame) | (y >= h - frame) | (above & (np.minimum(da, db) < frame))
    img[edge] = 0.06
    out = np.zeros((h, w, 4))
    out[..., :3] = img
    out[..., 3] = inside
    return to8(out)


def castle_rug(w=256, h=1024, seed=57):
    """A long rug: deep red, a gold border, diamonds down its middle."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.ones((h, w, 3)) * np.array([120, 16, 24], float) / 255
    border = (np.minimum(x, w - 1 - x) < 22) | (np.minimum(y, h - 1 - y) < 22)
    inner = (np.minimum(x, w - 1 - x) < 30) | (np.minimum(y, h - 1 - y) < 30)
    img[inner & ~border] = np.array([40, 8, 12]) / 255
    img[border] = np.array([196, 150, 52]) / 255
    cy = (y % 200) - 100
    dmd = (np.abs(x - w / 2) / 70 + np.abs(cy) / 90) < 1.0
    dmd2 = (np.abs(x - w / 2) / 40 + np.abs(cy) / 55) < 1.0
    img[dmd & ~inner] = np.array([196, 150, 52]) / 255
    img[dmd2 & ~inner] = np.array([30, 40, 110]) / 255
    img *= (0.85 + 0.2 * noise(h, w, 32, seed, 2))[..., None]
    return to8(img)


# ------------------------------------------------------------------ the beach

def beach_sand(n=1024, seed=61):
    """Dry sand, a 4 m repeat: soft ripples, scattered grains a shade lighter and darker."""
    r = rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    base = np.array([224, 200, 152], float) / 255
    big = noise(n, n, 6, seed, 4)
    phase = 3.0 * noise(n, n, 8, seed + 1, 3)
    rip = 0.5 + 0.5 * np.sin((x * 0.8 + y * 0.6) * 2 * math.pi / 22.0 + phase * 2 * math.pi)
    img = base[None, None, :] * (0.86 + 0.16 * big + 0.05 * rip)[..., None]
    g = r.random((n, n))
    img[g < 0.04] *= 0.86
    img[g > 0.97] = img[g > 0.97] * 0.7 + 0.3
    return to8(img)


def beach_sea(n=1024, seed=62):
    """The sea, an 8 m repeat: deep blue-green, lighter streaks of the waves, glints of the sun."""
    r = rng(seed)
    deep = np.array([18, 88, 132], float) / 255
    shallow = np.array([44, 150, 182], float) / 255
    nz = noise(n, n, 6, seed, 4)
    img = deep + (shallow - deep) * nz[..., None]
    streak = noise(n, n // 1, 32, seed + 1, 2)
    streak = np.asarray(Image.fromarray(to8(streak)).resize((n // 8, n)).resize((n, n), Image.BILINEAR),
                        float) / 255
    crest = smoothstep(0.62, 0.8, streak)
    img = img * (1 - 0.35 * crest[..., None]) + 0.35 * crest[..., None] * np.array([0.75, 0.9, 0.95])
    glint = r.random((n, n)) < 0.0015
    img[glint] = 1.0
    return to8(img)


SUN_AZIMUTH, SUN_ELEVATION = 0.11, 0.6    # where the sky's sun is: turns of azimuth (u, from +z toward +x), elevation 0..1 (v)


def beach_sky(w=2048, h=512, seed=63):
    """The sky all round, from the horizon (the bottom row) to overhead (the top): pale at the
    horizon, deep blue above, fair-weather clouds low down, the sun's glow (an emissive map)."""
    v = np.linspace(1, 0, h)[:, None]           # elevation: 1 overhead, 0 the horizon
    zen = np.array([52, 112, 204], float) / 255
    mid = np.array([120, 178, 236], float) / 255
    hor = np.array([214, 232, 246], float) / 255
    t = np.clip(v, 0, 1) ** 0.55
    img = np.where((t < 0.5)[..., None], hor + (mid - hor) * (t / 0.5)[..., None],
                   mid + (zen - mid) * ((t - 0.5) / 0.5)[..., None])
    img = np.broadcast_to(img, (h, w, 3)).copy()
    cl = noise(h, w, 3, seed, 5)
    band = smoothstep(0.02, 0.12, v) * (1 - smoothstep(0.35, 0.6, v))
    dens = smoothstep(0.5, 0.72, cl * (0.6 + 0.6 * band)) * band
    shade = 0.82 + 0.18 * smoothstep(0.5, 0.8, noise(h, w, 6, seed + 1, 3))
    cloud = np.array([1.0, 1.0, 1.0]) * shade[..., None]
    img = img * (1 - dens[..., None]) + cloud * dens[..., None]
    # the sun's glow: by angle on the sphere
    y, x = np.mgrid[0:h, 0:w]
    az = (x + 0.5) / w * 2 * math.pi
    el = (1 - (y + 0.5) / h) * math.pi / 2
    saz, sel = SUN_AZIMUTH * 2 * math.pi, SUN_ELEVATION * math.pi / 2
    cosd = np.sin(el) * math.sin(sel) + np.cos(el) * math.cos(sel) * np.cos(az - saz)
    ang = np.arccos(np.clip(cosd, -1, 1))
    glow = np.exp(-(ang / 0.25) ** 2) * 0.45 + np.exp(-(ang / 0.06) ** 2) * 0.6
    img = img + glow[..., None] * np.array([1.0, 0.95, 0.8])
    img[ang < 0.035] = 1.0
    return to8(img)


def beach_wood(n=512, seed=64):
    """Weathered boards, silver-brown, 14 cm wide, a 1 m repeat: posts, rails, the boardwalk."""
    return to8(wood_boards(n, 7, (164, 146, 120), seed, grain=0.16, gap=(0.45, 3)))


def beach_panel(n=512, seed=65):
    """Boards painted white, the grain showing through, a 1 m repeat: a beach hut's walls."""
    img = wood_boards(n, 8, (236, 234, 226), seed, grain=0.07, gap=(0.6, 2))
    return to8(img)


def beach_frond(w=128, h=512, seed=66):
    """A palm's frond: its rib down the middle, leaflets either side swept toward the tip, which
    narrows; cut out round it. The tip is the top."""
    r = rng(seed)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    cx = w / 2
    for k in range(34):
        t = k / 34                                  # 0 at the base (bottom), 1 at the tip
        y = h - 12 - t * (h - 30)
        length = (w / 2 - 4) * (0.55 + 0.45 * math.sin(math.pi * min(1.0, t * 1.1 + 0.08)))
        g = int(110 + r.random() * 50)
        col = (int(40 + r.random() * 30), g, int(30 + r.random() * 20), 255)
        for side in (-1, 1):
            x1 = cx + side * length
            y1 = y - length * 0.75
            d.line([(cx, y), (x1, y1)], fill=col, width=6)
    d.line([(cx, h - 2), (cx, 14)], fill=(96, 110, 50, 255), width=5)
    return np.asarray(im)


def beach_sign(w=1024, h=256, seed=67):
    """The arcade's sign over the way in, painted on boards: LARSON'S, BEACH ARCADE."""
    img = wood_boards(h, 4, (178, 132, 84), seed, grain=0.14, gap=(0.5, 3))
    img = np.asarray(Image.fromarray(to8(img)).resize((w, h)), float) / 255
    for text, scale, y, col in (("LARSON'S", 11, 30, (230, 60, 120)), ("BEACH ARCADE", 9, 140, (20, 120, 170))):
        m = text_mask(text, scale, 2)
        x = (w - m.shape[1]) // 2
        ART.paste_mask(img, m, x + 4, y + 4, (60, 40, 20), alpha=0.6)
        ART.paste_mask(img, m, x, y, col)
    return to8(img)


def beach_stripes(w=256, h=64):
    """Wide stripes, red and white: an umbrella's cloth, a cabana's."""
    x = np.arange(w)
    red = (x // (w // 8)) % 2 == 0
    img = np.ones((h, w, 3))
    img[:, red] = np.array([216, 40, 52]) / 255
    img[:, ~red] = np.array([246, 244, 236]) / 255
    return to8(img)


MADE = {
    "office_carpet.jpg": office_carpet,
    "office_wall.jpg": office_wall,
    "office_ceiling.jpg": office_ceiling,
    "office_view.jpg": office_view,
    "office_whiteboard.jpg": office_whiteboard,
    "office_clock.jpg": office_clock,
    "castle_stone.jpg": castle_stone,
    "castle_floor.jpg": castle_floor,
    "castle_wood.jpg": castle_wood,
    "castle_banner_0.png": lambda: castle_banner(0),
    "castle_banner_1.png": lambda: castle_banner(1),
    "castle_banner_2.png": lambda: castle_banner(2),
    "castle_flame.png": castle_flame,
    "castle_glass.png": castle_glass,
    "castle_rug.jpg": castle_rug,
    "beach_sand.jpg": beach_sand,
    "beach_sea.jpg": beach_sea,
    "beach_sky.jpg": beach_sky,
    "beach_wood.jpg": beach_wood,
    "beach_panel.jpg": beach_panel,
    "beach_frond.png": beach_frond,
    "beach_sign.jpg": beach_sign,
    "beach_stripes.jpg": beach_stripes,
}


def write_all(out_dir=OUT, only=None):
    return {name: save(make(), name, out_dir) for name, make in MADE.items()
            if only is None or name.split("_")[0] in only}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for name, path in write_all(args[0] if args else OUT).items():
        print("wrote", path)
