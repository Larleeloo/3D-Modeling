"""
Textures for the multiplayer lobby's mid-poly people and their clothes, made
with numpy (no Blender needed): tileable fabrics drawn light and neutral, so
that the game tints them to the colour each player picks, and the prints,
trims and hair that keep their own colours.

    python lobby_textures.py [out_dir]      # writes every texture as a PNG

Each maker returns an (h, w, 3 or 4) uint8 array. Fabrics tile: whatever is
drawn at one edge carries on at the other.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "textures")


def rng(seed):
    return np.random.default_rng(seed)


def tile_noise(n, cells, seed, octaves=4, persistence=0.5):
    """Tileable value noise in 0..1, n x n, starting with cells x cells."""
    r = rng(seed)
    out = np.zeros((n, n))
    amp, total = 1.0, 0.0
    c = cells
    for _ in range(octaves):
        grid = r.random((c, c))
        x = np.arange(n) * c / n
        i0 = np.floor(x).astype(int)
        f = x - i0
        f = f * f * (3 - 2 * f)
        i1 = (i0 + 1) % c
        a = grid[i0][:, i0] * (1 - f)[None, :] + grid[i0][:, i1] * f[None, :]
        b = grid[i1][:, i0] * (1 - f)[None, :] + grid[i1][:, i1] * f[None, :]
        out += amp * (a * (1 - f)[:, None] + b * f[:, None])
        total += amp
        amp *= persistence
        c *= 2
    return out / total


def shade(gray, rgb):
    """A gray 0..1 field coloured: rgb (0..255) times the field."""
    g = np.clip(gray, 0, 1)[..., None]
    return np.clip(g * np.array(rgb, float)[None, None, :], 0, 255).astype(np.uint8)


def jersey(n=512, seed=1):
    """Cotton jersey knit: fine vertical knit loops and a little slub."""
    y, x = np.mgrid[0:n, 0:n] / n
    loops = 0.5 + 0.5 * np.cos(2 * np.pi * x * 96) * np.cos(2 * np.pi * y * 128)
    slub = tile_noise(n, 8, seed, 5)
    g = 0.86 + 0.06 * loops + 0.10 * (slub - 0.5)
    return shade(g, (250, 250, 250))


def fleece(n=512, seed=2):
    """Brushed fleece (sweatshirts, joggers): soft, mottled."""
    g = 0.84 + 0.16 * (tile_noise(n, 16, seed, 6, 0.6) - 0.5) * 1.6
    return shade(g, (248, 248, 248))


def rib(n=512, seed=3, count=48):
    """Ribbed knit (cuffs, collars, socks, beanies): ridges running along v."""
    y, x = np.mgrid[0:n, 0:n] / n
    ridge = 0.5 + 0.5 * np.cos(2 * np.pi * x * count)
    g = 0.80 + 0.16 * ridge ** 0.6 + 0.06 * (tile_noise(n, 8, seed, 4) - 0.5)
    return shade(g, (250, 250, 250))


def denim(n=512, seed=4):
    """Twill denim: diagonal wale, white weft flecks; light, for any colour."""
    y, x = np.mgrid[0:n, 0:n] / n
    wale = 0.5 + 0.5 * np.sin(2 * np.pi * (x * 80 + y * 80))
    fleck = tile_noise(n, 64, seed, 2) > 0.62
    mott = tile_noise(n, 6, seed + 1, 4)
    g = 0.72 + 0.14 * wale + 0.16 * (mott - 0.5) + 0.12 * fleck
    return shade(g, (236, 242, 250))


def canvas(n=512, seed=5):
    """Plain-weave canvas (sneakers, the jacket's lining)."""
    y, x = np.mgrid[0:n, 0:n] / n
    warp = 0.5 + 0.5 * np.cos(2 * np.pi * x * 64)
    weft = 0.5 + 0.5 * np.cos(2 * np.pi * y * 64)
    check = (np.floor(x * 64) + np.floor(y * 64)) % 2
    g = 0.80 + 0.07 * np.where(check > 0, warp, weft) + 0.08 * (tile_noise(n, 8, seed, 4) - 0.5)
    return shade(g, (248, 246, 240))


def leather(n=512, seed=6):
    """Pebbled leather: a fine, faint cellular grain (coarse and strong, it read as fleece on a boot)."""
    r = rng(seed)
    pts = r.random((640, 2))
    y, x = np.mgrid[0:n, 0:n] / n
    d = np.full((n, n), 9.0)
    for px, py in pts:
        dx = np.abs(x - px)
        dy = np.abs(y - py)
        dx = np.minimum(dx, 1 - dx)
        dy = np.minimum(dy, 1 - dy)
        d = np.minimum(d, dx * dx + dy * dy)
    cell = np.sqrt(d) * 24
    g = 0.86 + 0.08 * np.clip(cell, 0, 1) + 0.04 * (tile_noise(n, 8, seed, 4) - 0.5)
    return shade(g, (240, 236, 232))


def rubber(n=256, seed=7):
    """A sneaker's sole: off-white with a fine tread line."""
    y, x = np.mgrid[0:n, 0:n] / n
    lines = (np.sin(2 * np.pi * y * 24) > 0.85) * 0.08
    g = 0.95 - lines + 0.04 * (tile_noise(n, 8, seed, 3) - 0.5)
    return shade(g, (246, 244, 236))


def hair(n=512, seed=8):
    """Hair strands running along v, with darker roots between clumps."""
    r = rng(seed)
    x = np.arange(n) / n
    strands = np.zeros(n)
    for k in (40, 90, 170, 260):
        strands += r.random(k).repeat(n // k + 1)[:n] * (90.0 / k)
    strands = (strands - strands.min()) / (np.ptp(strands) + 1e-9)
    along = tile_noise(n, 4, seed, 3)
    g = 0.55 + 0.45 * strands[None, :] * (0.85 + 0.3 * (along - 0.5))
    clump = 0.5 + 0.5 * np.cos(2 * np.pi * x * 14)
    g *= 0.82 + 0.18 * clump[None, :]
    return shade(g, (255, 255, 255))


def knit_hat(n=512, seed=9):
    """A beanie's cable knit: chevrons in columns."""
    y, x = np.mgrid[0:n, 0:n] / n
    col = (x * 24) % 1.0
    chev = np.abs(((y * 48 + np.abs(col - 0.5) * 2) % 1.0) - 0.5) * 2
    g = 0.78 + 0.18 * chev + 0.05 * (tile_noise(n, 8, seed, 3) - 0.5)
    return shade(g, (250, 250, 250))


# ------------------------------------------------------------------ prints and trims (their own colours)
FONT = {  # 5 x 7 pixel letters, rows top to bottom
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    " ": ["00000"] * 7,
}


def text_mask(text, px):
    cols = []
    for ch in text:
        glyph = FONT[ch]
        cols.append(np.array([[c == "1" for c in row] for row in glyph]))
        cols.append(np.zeros((7, 1), bool))
    m = np.concatenate(cols[:-1], axis=1)
    return np.kron(m, np.ones((px, px), bool))


def stamp(img, mask, x, y, rgba):
    h, w = mask.shape
    region = img[y:y + h, x:x + w]
    region[mask] = rgba


def print_joystick(n=512):
    """A chest print: a pixel-art joystick in a sunset disc, 'PLAY' under it."""
    img = np.zeros((n, n, 4), np.uint8)
    yy, xx = np.mgrid[0:n, 0:n]
    cx, cy, r = n / 2, n * 0.40, n * 0.30
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    band = ((yy - (cy - r)) / (2 * r) * 6).astype(int)
    sunset = np.array([[255, 214, 84], [255, 170, 60], [255, 120, 70], [240, 70, 110], [180, 50, 150],
                       [110, 40, 170]], np.uint8)
    stripes = disc & ((yy - (cy - r)) % (2 * r / 6) > 2 * r / 6 * (0.18 + 0.1 * band))
    for i in range(6):
        sel = stripes & (band == i)
        img[sel, :3] = sunset[i]
        img[sel, 3] = 255
    # the joystick: base, stick, ball - in pixels of 16
    P = n // 32
    art = ["..........", "....RR....", "...RRRR...", "...RRRR...", "....RR....", ".....K....", ".....K....",
           ".....K....", "..KKKKKKK.", ".KWWWWWWWK", ".KKKKKKKKK"]
    colours = {"R": (235, 40, 60, 255), "K": (25, 25, 35, 255), "W": (235, 235, 240, 255)}
    ox, oy = int(cx - 5 * P), int(cy - 5 * P)
    for j, row in enumerate(art):
        for i, c in enumerate(row):
            if c in colours:
                img[oy + j * P:oy + (j + 1) * P, ox + i * P:ox + (i + 1) * P] = colours[c]
    m = text_mask("PLAY", n // 64)
    stamp(img, m, int(cx - m.shape[1] / 2), int(n * 0.78), (25, 25, 35, 255))
    return img


def print_arcade(n=512):
    """A chest print: 'ARCADE' over two neon lines."""
    img = np.zeros((n, n, 4), np.uint8)
    m = text_mask("ARCADE", n // 48)
    x0, y0 = int(n / 2 - m.shape[1] / 2), int(n * 0.38)
    shadow = np.zeros_like(m)
    shadow[2:, 2:] = m[:-2, :-2]
    stamp(img, np.pad(shadow, ((0, 4), (0, 4)))[:m.shape[0], :m.shape[1]], x0 + 6, y0 + 6, (40, 20, 80, 255))
    stamp(img, m, x0, y0, (60, 240, 255, 255))
    for k, col in ((0, (255, 60, 200, 255)), (1, (255, 220, 60, 255))):
        y = int(n * 0.62) + k * n // 24
        img[y:y + n // 64, int(n * 0.18):int(n * 0.82)] = col
    return img


def print_1up(n=512):
    """A chest print: '1UP' in a heart."""
    img = np.zeros((n, n, 4), np.uint8)
    heart = ["..RR...RR..", ".RRRR.RRRR.", "RRRRRRRRRRR", "RRRRRRRRRRR", ".RRRRRRRRR.", "..RRRRRRR..",
             "...RRRRR...", "....RRR....", ".....R....."]
    P = n // 16
    ox, oy = n // 2 - 11 * P // 2, n // 2 - 9 * P // 2 - P
    for j, row in enumerate(heart):
        for i, c in enumerate(row):
            if c == "R":
                img[oy + j * P:oy + (j + 1) * P, ox + i * P:ox + (i + 1) * P] = (230, 40, 70, 255)
    m = text_mask("1UP", n // 80)
    stamp(img, m, n // 2 - m.shape[1] // 2, oy + 2 * P, (255, 255, 255, 255))
    return img


def stripes_trim(n=256):
    """Two bands for a sock's or a cuff's top: white, a colour, white."""
    img = np.zeros((n, n, 3), np.uint8)
    img[:] = (245, 245, 245)
    y = np.arange(n) / n
    red = ((y > 0.30) & (y < 0.42)) | ((y > 0.58) & (y < 0.70))
    img[red] = (215, 40, 50)
    return img


def mesh_net(n=256, cells=8, thread=0.36):
    """A glowing mesh's net (RGBA): diamond holes (clear) between round threads, light and neutral (the
    game tints them). The threads cover a little over half of it, so that from far off, where the
    texture is averaged, the net stays (a cut-out under half covered would vanish)."""
    y, x = np.mgrid[0:n, 0:n] / n * cells
    u, v = (x + y) % 1.0, (x - y) % 1.0
    d = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v))     # to the nearest thread's middle
    half = thread / 2
    alpha = np.clip((half - d) / 0.03 + 0.5, 0.0, 1.0)
    # round threads: lighter along their middles, a knot brighter where two cross
    shade = 0.78 + 0.22 * np.clip(1.0 - d / half, 0.0, 1.0)
    knot = np.clip(1.0 - (np.minimum(u, 1 - u) + np.minimum(v, 1 - v)) / (thread * 1.2), 0.0, 1.0)
    shade = np.clip(shade + 0.12 * knot, 0.0, 1.0)
    img = np.zeros((n, n, 4), np.uint8)
    img[..., 0] = img[..., 1] = img[..., 2] = (shade * 245).astype(np.uint8)
    img[..., 3] = (alpha * 255).astype(np.uint8)
    return img


def snaps_pearl(n=64):
    """A pearl snap's face: a pearly disc, lighter to the top left, a ring round its edge."""
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    r = np.sqrt(x * x + y * y)
    lit = np.clip(0.75 + 0.25 * (-x - y) / 1.4 - 0.25 * r * r, 0.0, 1.0)
    ring = (r > 0.80) & (r < 0.95)
    img = np.zeros((n, n, 3), np.uint8)
    img[..., 0] = (lit * 246).astype(np.uint8)
    img[..., 1] = (lit * 240).astype(np.uint8)
    img[..., 2] = (lit * 232).astype(np.uint8)
    img[ring] = (176, 170, 160)
    return img


TEXTURES = {
    "jersey": jersey, "fleece": fleece, "rib": rib, "denim": denim, "canvas": canvas, "leather": leather,
    "rubber": rubber, "hair": hair, "knit_hat": knit_hat,
    "print_joystick": print_joystick, "print_arcade": print_arcade, "print_1up": print_1up,
    "stripes_trim": stripes_trim, "mesh_net": mesh_net, "snaps_pearl": snaps_pearl,
}


def save(name, out=OUT):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    arr = TEXTURES[name]()
    path = os.path.join(out, name + ".png")
    Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB").save(path, optimize=True)
    return path


def make_all(out=OUT):
    return {name: save(name, out) for name in TEXTURES}


if __name__ == "__main__":
    for n, p in make_all(sys.argv[1] if len(sys.argv) > 1 else OUT).items():
        print(n, p)
