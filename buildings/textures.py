"""
The surfaces of Larson's Game's buildings: tiling pixel-art patterns - brick,
stone, planks, logs, thatch, shingles, slate, tiles, floorboards - each a
64 x 64 tile of four TONES (0 the groove or mortar, 1 dark, 2 the surface,
3 its highlight), with no colour of their own. The game colours a building
part with any colour ramp and lays the part's pattern over its shading, so
any part takes any colour with any pattern (as the Sims' walls do).

A texel is a sprite pixel: 3.75 cm, the scenery's pixel (a tree's 4.8 m over
128 pixels), so a wall seen square on shows its pattern pixel for pixel.

    python buildings/textures.py OUT_DIR [preview=buildings/previews/textures.png]

writes OUT_DIR/<name>.png (8-bit grey: tone x 85) and OUT_DIR/textures.json
(the list, in order, with what each is for).
"""

import json
import os
import sys

import numpy as np

N = 64
TEXEL = 0.0375

# name: (label, what it suits)
TEXTURES = {}


def texture(name, label, suits):
    def wrap(fn):
        TEXTURES[name] = (label, suits, fn)
        return fn
    return wrap


def rng(name):
    return np.random.default_rng(abs(hash(name)) % (2 ** 32) if False else sum(map(ord, name)) * 7919)


def blank(v=2):
    return np.full((N, N), v, np.int8)


@texture("smooth", "Smooth", "any")
def smooth(r):
    return blank()


@texture("plaster", "Plaster", "walls")
def plaster(r):
    t = blank()
    # a few specks and cracks, sparse: plaster is mostly plain
    for _ in range(70):
        y, x = r.integers(0, N, 2)
        t[y, x] = 1
    for _ in range(26):
        y, x = r.integers(0, N, 2)
        t[y, x] = 3
    for _ in range(3):
        y, x = r.integers(0, N, 2)
        for k in range(r.integers(3, 7)):
            t[(y + k) % N, (x + (k // 2) * r.choice([-1, 1])) % N] = 1
    return t


@texture("brick", "Brick", "walls, chimneys")
def brick(r):
    t = np.zeros((N, N), np.int8)
    bh, bw = 4, 8                       # 15 x 30 cm a brick and its mortar
    for row in range(N // bh):
        off = (bw // 2) * (row % 2)
        for col in range(-1, N // bw + 1):
            x0 = col * bw + off
            tone = r.choice([2, 2, 2, 1, 3])
            for y in range(row * bh, row * bh + bh - 1):
                for x in range(x0, x0 + bw - 1):
                    t[y % N, x % N] = tone
            # the top edge catches the light, unless dark already
            if tone >= 2:
                for x in range(x0, x0 + bw - 1):
                    if r.random() < 0.5:
                        t[(row * bh) % N, x % N] = 3
    return t


@texture("stone_blocks", "Stone blocks", "walls, castles")
def stone_blocks(r):
    t = np.zeros((N, N), np.int8)
    rows = [8, 8, 8, 8, 8, 8, 8, 8]
    y = 0
    for i, h in enumerate(rows):
        x = int(r.integers(0, 16))
        while x < N + 16:
            w = int(r.choice([10, 12, 14, 16]))
            tone = int(r.choice([2, 2, 1, 3]))
            for yy in range(y, y + h - 1):
                for xx in range(x, x + w - 1):
                    t[yy % N, xx % N] = tone
            for xx in range(x, x + w - 1):           # top edge lit, bottom edge dark
                t[y % N, xx % N] = min(3, tone + 1)
                t[(y + h - 2) % N, xx % N] = max(1, tone - 1)
            for yy in range(y, y + h - 1):
                t[yy % N, (x + w - 2) % N] = max(1, tone - 1)
            for _ in range(3):
                t[(y + int(r.integers(1, h - 2))) % N, (x + int(r.integers(1, w - 2))) % N] = 1
            x += w
        y += h
    return t


@texture("fieldstone", "Fieldstone", "walls, foundations, cottages")
def fieldstone(r):
    # rounded stones of every size, set in mortar: Voronoi cells, shaded as bumps
    pts = r.random((46, 2)) * N
    yy, xx = np.mgrid[0:N, 0:N]
    best = np.full((N, N), 1e9)
    second = np.full((N, N), 1e9)
    owner = np.zeros((N, N), int)
    for i, (py, px) in enumerate(pts):
        for oy in (-N, 0, N):
            for ox in (-N, 0, N):
                d = np.hypot(yy - (py + oy), (xx - (px + ox)) * 0.8)
                closer = d < best
                second = np.where(closer, best, np.minimum(second, d))
                owner = np.where(closer, i, owner)
                best = np.where(closer, d, best)
    edge = second - best
    t = np.full((N, N), 2, np.int8)
    tone = r.choice([1, 2, 2, 3], len(pts))
    t[:] = tone[owner]
    # each stone lit at its top left, dark at its bottom right
    for i, (py, px) in enumerate(pts):
        pass
    gy = np.roll(owner, 1, axis=0) != owner
    gx = np.roll(owner, 1, axis=1) != owner
    t[(gy | gx)] = np.where(t[(gy | gx)] >= 2, 3, t[(gy | gx)])
    hy = np.roll(owner, -1, axis=0) != owner
    hx = np.roll(owner, -1, axis=1) != owner
    t[(hy | hx)] = 1
    t[edge < 1.6] = 0
    return t


@texture("cobble", "Cobbles", "floors, paths")
def cobble(r):
    t = np.zeros((N, N), np.int8)
    for row in range(N // 6):
        off = 3 * (row % 2)
        for col in range(N // 6 + 1):
            x0, y0 = col * 6 + off, row * 6
            tone = int(r.choice([2, 2, 1, 3]))
            for y in range(5):
                for x in range(5):
                    if (y in (0, 4)) and (x in (0, 4)):
                        continue
                    v = tone
                    if y == 0 or x == 0:
                        v = min(3, tone + 1)
                    if y == 4 or x == 4:
                        v = max(1, tone - 1)
                    t[(y0 + y) % N, (x0 + x) % N] = v
    return t


@texture("clapboard", "Clapboard", "walls")
def clapboard(r):
    t = blank()
    h = 5                                  # 19 cm boards, each overlapping the one below
    for row in range(N // h):
        y = row * h
        t[y % N, :] = 0
        t[(y + 1) % N, :] = 3
        t[(y + h - 1) % N, :] = 1
        for _ in range(4):
            x = int(r.integers(0, N))
            L = int(r.integers(4, 12))
            for k in range(L):
                t[(y + 2 + int(r.integers(0, 2))) % N, (x + k) % N] = 1 if r.random() < 0.7 else 2
    return t


@texture("boards", "Boards", "walls, doors, barns")
def boards(r):
    t = blank()
    w = 6                                   # 22 cm upright boards, battens over the joins
    for col in range(N // w):
        x = col * w
        t[:, x % N] = 0
        t[:, (x + 1) % N] = 3
        t[:, (x + w - 1) % N] = 1
        for _ in range(3):
            y = int(r.integers(0, N))
            for k in range(int(r.integers(5, 14))):
                t[(y + k) % N, (x + 3) % N] = 1
        if r.random() < 0.5:
            y = int(r.integers(0, N))
            t[y % N, (x + 2) % N] = 0          # a knot
    return t


@texture("logs", "Logs", "cabins")
def logs(r):
    t = blank()
    h = 8                                   # 30 cm logs, round: dark under, lit on top
    prof = [0, 1, 3, 3, 2, 2, 2, 1]
    for row in range(N // h):
        for k, v in enumerate(prof):
            t[(row * h + k) % N, :] = v
        for _ in range(5):
            x = int(r.integers(0, N))
            for k in range(int(r.integers(6, 16))):
                t[(row * h + 4 + int(r.integers(0, 2))) % N, (x + k) % N] = 1
    return t


@texture("timber", "Timber", "trim, beams, doors")
def timber(r):
    t = blank()
    for _ in range(90):
        y = int(r.integers(0, N))
        x = int(r.integers(0, N))
        L = int(r.integers(4, 18))
        v = 1 if r.random() < 0.8 else 3
        for k in range(L):
            t[y, (x + k) % N] = v
    return t


@texture("thatch", "Thatch", "roofs")
def thatch(r):
    t = np.full((N, N), 2, np.int8)
    # straw in courses 16 cm deep, each strand a streak down the slope
    for x in range(N):
        for y in range(N):
            t[y, x] = 2 if r.random() < 0.55 else (3 if r.random() < 0.5 else 1)
    # streaks along v (rows of the texture are along the roof, so strands run along y)
    for x in range(N):
        run = 2
        for y in range(N):
            if r.random() < 0.18:
                run = int(r.choice([1, 2, 2, 3]))
            t[y, x] = run
    for row in range(N // 8):
        y = row * 8
        t[y % N, :] = np.where(r.random(N) < 0.8, 0, 1)
        t[(y + 1) % N, :] = np.where(r.random(N) < 0.6, 1, t[(y + 1) % N, :])
    return t


@texture("shingles", "Shingles", "roofs")
def shingles(r):
    t = blank()
    h = 5
    for row in range(N // h):
        y = row * h
        off = int(r.integers(0, 5))
        x = off
        while x < N + 6:
            w = int(r.choice([4, 5, 6]))
            tone = int(r.choice([2, 2, 1, 3]))
            for yy in range(y, y + h):
                for xx in range(x, x + w):
                    t[yy % N, xx % N] = tone
            for yy in range(y, y + h):
                t[yy % N, (x + w - 1) % N] = 0
            x += w
        t[(y + h - 1) % N, :] = 0              # the course's lower edge, in shadow
        t[(y + h - 2) % N, :] = np.minimum(t[(y + h - 2) % N, :], 1) * 0 + \
            np.where(t[(y + h - 2) % N, :] == 0, 0, 1)
    return t


@texture("slate", "Slate", "roofs, castles")
def slate(r):
    t = blank()
    h = 4
    for row in range(N // h):
        y = row * h
        off = 4 * (row % 2)
        for col in range(N // 8 + 1):
            x = col * 8 + off
            tone = int(r.choice([2, 2, 1, 3]))
            for yy in range(y, y + h):
                for xx in range(x, x + 8):
                    t[yy % N, xx % N] = tone
            for yy in range(y, y + h):
                t[yy % N, (x + 7) % N] = 1
        t[(y + h - 1) % N, :] = 0
    return t


@texture("clay_tiles", "Clay tiles", "roofs")
def clay_tiles(r):
    t = blank()
    w, h = 6, 8                              # barrel tiles: rounded across, overlapping down
    prof = [1, 2, 3, 3, 2, 1]
    for row in range(N // h):
        y = row * h
        for col in range(N // w):
            x = col * w
            for k, v in enumerate(prof):
                t[y:y + h, (x + k) % N] = v
        t[(y + h - 1) % N, :] = 0
        t[(y + h - 2) % N, :] = np.where(t[(y + h - 2) % N, :] > 1, 1, t[(y + h - 2) % N, :])
    for _ in range(30):
        yy, xx = r.integers(0, N, 2)
        t[yy, xx] = max(1, t[yy, xx] - 1)
    return t


@texture("floorboards", "Floorboards", "floors")
def floorboards(r):
    t = blank()
    h = 5
    for row in range(N // h):
        y = row * h
        t[y % N, :] = 0
        x = int(r.integers(0, 32))
        while x < N + 32:
            L = int(r.choice([24, 32, 40]))
            t[y:y + h, x % N] = 0
            tone = int(r.choice([2, 2, 3, 1]))
            for yy in range(y + 1, y + h):
                for xx in range(x + 1, x + L):
                    t[yy % N, xx % N] = tone
            x += L
        for _ in range(4):
            xx = int(r.integers(0, N))
            for k in range(int(r.integers(4, 10))):
                t[(y + 2) % N, (xx + k) % N] = 1
    return t


@texture("flagstones", "Flagstones", "floors, castles")
def flagstones(r):
    t = np.zeros((N, N), np.int8)
    y = 0
    for h in (16, 12, 20, 16):
        x = int(r.integers(0, 10))
        while x < N + 20:
            w = int(r.choice([14, 18, 22]))
            tone = int(r.choice([2, 2, 1, 3]))
            for yy in range(y, y + h - 1):
                for xx in range(x, x + w - 1):
                    t[yy % N, xx % N] = tone
            for xx in range(x, x + w - 1):
                t[y % N, xx % N] = min(3, tone + 1)
            for _ in range(6):
                t[(y + int(r.integers(1, h - 2))) % N, (x + int(r.integers(1, w - 2))) % N] = max(1, tone - 1)
            x += w
        y += h
    return t


@texture("checker", "Checker tiles", "floors")
def checker(r):
    yy, xx = np.mgrid[0:N, 0:N]
    t = np.where(((yy // 8) + (xx // 8)) % 2 == 0, 3, 1).astype(np.int8)
    t[(yy % 8 == 0) | (xx % 8 == 0)] = 0
    return t


@texture("woven", "Woven", "rugs, carpets")
def woven(r):
    yy, xx = np.mgrid[0:N, 0:N]
    t = np.where(((yy // 2) + (xx // 2)) % 2 == 0, 2, 3).astype(np.int8)
    t[(yy % 16 < 2)] = 1
    return t


@texture("panes", "Panes", "windows")
def panes(r):
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    t[(yy % 8 == 0) | (xx % 6 == 0)] = 0       # leading
    t[((xx + yy) % 8 == 3) & (yy % 8 != 0) & (xx % 6 != 0)] = 3   # glints
    return t


@texture("metal", "Metal", "bands, portcullis")
def metal(r):
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    t[(yy % 16 == 0)] = 1
    t[(yy % 16 == 1)] = 3
    t[(xx % 16 == 8) & (yy % 16 == 8)] = 3
    return t


# --- the city's: dressed stone, riveted iron, glazed tiles, copper sheeting, corrugated iron

@texture("ashlar", "Ashlar (dressed stone)", "banks, churches, grand fronts")
def ashlar(r):
    # big smooth blocks of pale stone - 60 x 30 cm, a thin joint - in courses, each a little different
    t = np.full((N, N), 2, np.int8)
    bh, bw = 8, 16
    for row in range(N // bh):
        off = (bw // 2) * (row % 2)
        y0 = row * bh
        t[y0 % N, :] = 0                                     # the bed joint
        for col in range(-1, N // bw + 1):
            x0 = col * bw + off
            t[y0:y0 + bh, x0 % N] = 0                        # the head joint
            tone = int(r.choice([2, 2, 2, 3]))
            for y in range(y0 + 1, y0 + bh):
                for x in range(x0 + 1, x0 + bw):
                    t[y % N, x % N] = tone
            for x in range(x0 + 1, x0 + bw):                 # its top catches the light
                t[(y0 + 1) % N, x % N] = 3
            for _ in range(2):                              # a speck of weather
                t[(y0 + int(r.integers(2, bh))) % N, (x0 + int(r.integers(2, bw))) % N] = 1
    return t


@texture("riveted", "Riveted iron", "steam works, boilers, bridges")
def riveted(r):
    # iron plates 60 cm square, lapped, a row of rivets along each seam
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    t[(yy % 16 == 0) | (xx % 16 == 0)] = 0
    t[(yy % 16 == 1) & (xx % 16 != 0)] = 3
    t[(xx % 16 == 1) & (yy % 16 != 0)] = 1
    rivets = ((yy % 16 == 3) | (yy % 16 == 13)) & (xx % 4 == 2)
    rivets |= ((xx % 16 == 3) | (xx % 16 == 13)) & (yy % 4 == 2)
    t[rivets] = 3
    t[np.roll(rivets, 1, axis=0) & (t == 2)] = 1             # each rivet's little shadow under it
    for _ in range(18):                                     # streaks of rust
        y, x = r.integers(0, N, 2)
        for k in range(int(r.integers(2, 6))):
            if t[(y + k) % N, x] == 2:
                t[(y + k) % N, x] = 1
    return t


@texture("glazed_tiles", "Glazed tiles", "taverns, shop fronts, stations")
def glazed_tiles(r):
    # small glossy tiles, 15 x 7.5 cm, each with a glint at its corner
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    t[(yy % 2 == 0) & (yy % 4 == 0)] = 0
    t[(xx % 4 == 0)] = 0
    t[(yy % 4 == 1) & (xx % 4 == 1)] = 3
    t[(yy % 4 == 3) & (xx % 4 == 3)] = 1
    for _ in range(14):                                     # a tile of another glaze here and there
        y, x = r.integers(0, N // 4, 2)
        blk = t[y * 4 + 1:y * 4 + 4, x * 4 + 1:x * 4 + 4]
        blk[blk == 2] = int(r.choice([1, 3]))
    return t


@texture("standing_seam", "Copper sheeting", "domes, spires, steam roofs")
def standing_seam(r):
    # sheets of copper with a raised seam every 45 cm, a cross joint here and there, weathering
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    t[xx % 12 == 0] = 3
    t[xx % 12 == 1] = 1
    for col in range(N // 12 + 1):
        y = int(r.integers(0, N))
        t[y, col * 12 + 2:col * 12 + 12] = 1
    noise = r.random((N // 4, N // 4))
    patch = np.kron(noise, np.ones((4, 4)))[:N, :N]
    t[(patch > 0.8) & (t == 2)] = 3
    t[(patch < 0.12) & (t == 2)] = 1
    return t


@texture("corrugated", "Corrugated iron", "sheds, factories, gas works")
def corrugated(r):
    t = np.full((N, N), 2, np.int8)
    yy, xx = np.mgrid[0:N, 0:N]
    w = xx % 4
    t[w == 0] = 3
    t[w == 2] = 1
    t[yy % 32 == 0] = 0                                     # where one sheet laps the next
    for _ in range(10):
        y, x = r.integers(0, N, 2)
        t[y:y + int(r.integers(2, 5)), x] = 1
    return t


def build():
    out = {}
    for name, (label, suits, fn) in TEXTURES.items():
        t = np.asarray(fn(rng(name)), np.int8)
        assert t.shape == (N, N) and t.min() >= 0 and t.max() <= 3, name
        out[name] = t
    return out


RAMPS = {   # preview colours: dark to light, five each
    "smooth": ["#3a3a46", "#6a6a78", "#9a9aa8", "#c8c8d2", "#eeeef4"],
    "warm": ["#3b2418", "#6e3f26", "#a0603a", "#c98a58", "#e8b884"],
    "stone": ["#2e2f38", "#585a66", "#878a94", "#b4b6bc", "#dcdde0"],
    "wood": ["#2a1a10", "#5a3820", "#86562e", "#b07a44", "#d4a46a"],
    "straw": ["#3a2c12", "#7a5e26", "#b08c3c", "#d6b45a", "#f0d888"],
    "red": ["#3a1414", "#6e2420", "#a03a2e", "#c85c42", "#e88a64"],
    "slate": ["#1e2230", "#343b52", "#4e5874", "#6e7a98", "#98a4bc"],
}
PREVIEW_RAMP = {"brick": "red", "clay_tiles": "red", "thatch": "straw", "logs": "wood", "timber": "wood",
                "boards": "wood", "clapboard": "warm", "floorboards": "wood", "shingles": "wood",
                "slate": "slate", "plaster": "warm", "stone_blocks": "stone", "fieldstone": "stone",
                "cobble": "stone", "flagstones": "stone", "checker": "stone", "woven": "red",
                "panes": "slate", "metal": "slate", "smooth": "smooth", "ashlar": "stone", "riveted": "slate",
                "glazed_tiles": "red", "standing_seam": "warm", "corrugated": "stone"}


def preview(tex, path):
    from PIL import Image, ImageDraw
    cell = N * 2 + 8
    cols = 5
    rows = (len(tex) + cols - 1) // cols
    img = Image.new("RGB", (cols * cell, rows * (cell + 14)), (40, 40, 44))
    d = ImageDraw.Draw(img)
    for i, (name, t) in enumerate(tex.items()):
        ramp = RAMPS[PREVIEW_RAMP.get(name, "smooth")]
        cols_rgb = [tuple(int(h[k:k + 2], 16) for k in (1, 3, 5)) for h in ramp]
        # tone 0 the groove (darkest), 1 dark, 2 the surface, 3 lit
        lut = np.array([cols_rgb[0], cols_rgb[1], cols_rgb[2], cols_rgb[3]], np.uint8)
        rgb = lut[np.tile(t, (2, 2))]
        im = Image.fromarray(rgb).resize((N * 2, N * 2), Image.NEAREST)
        x, y = (i % cols) * cell + 4, (i // cols) * (cell + 14) + 4
        img.paste(im, (x, y))
        d.text((x, y + N * 2 + 1), name, fill=(230, 230, 230))
    img.save(path)


def main(argv):
    if not argv:
        print(__doc__)
        return
    out_dir = argv[0]
    opts = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    os.makedirs(out_dir, exist_ok=True)
    tex = build()
    from PIL import Image
    listing = []
    for name, t in tex.items():
        Image.fromarray((t.astype(np.uint8) * 85)).save(os.path.join(out_dir, name + ".png"))
        label, suits, _ = TEXTURES[name]
        listing.append({"name": name, "label": label, "suits": suits})
    with open(os.path.join(out_dir, "textures.json"), "w") as fh:
        json.dump({"tile": N, "texel": TEXEL, "textures": listing}, fh, indent=1)
    if "preview" in opts:
        preview(tex, opts["preview"])
    print(f"{len(tex)} textures -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1:])
