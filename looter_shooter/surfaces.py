"""The looter-shooter's surfaces: tileable stone, floor, mud, iron, wood, bone, linen and so on, made from arithmetic.

Each surface is four pictures in <out>/, which repeat without a seam:

    <name>_albedo.jpg    its colour with no light in it (sRGB)
    <name>_rough.jpg     how dull it is: black is wet or polished, white is chalk
    <name>_height.png    16-bit: how far it stands out; Blender's target pictures take their bumps from this
    <name>_normal.jpg    the same bumps as the game's shaders want them (OpenGL, +Y up)

SURFACES gives the metres one tile covers, so everything has the same fineness: 512 pixels a metre up close (what the
style guide asks for), half that for the ground.

    python looter_shooter/surfaces.py [out_dir] [name ...]      # all of them, about two minutes; default out: textures/

Needs numpy, scipy and Pillow. The noise is seeded: running it again makes the same pictures.
"""
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
N = 2048


# ------------------------------------------------------------------------------------------------ noise that repeats

def noise(seed, lo, hi, slope=1.8, stretch=(1.0, 1.0), angle=0.0, n=N):
    """Cloudy noise that tiles: waves from ``lo`` to ``hi`` across the tile, each size weaker by ``slope``.

    ``stretch`` draws it out along x or y after turning it by ``angle`` (grain, brush marks). Mean 0, deviation 1.
    """
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(n, 1.0 / n)[:, None]
    fx = np.fft.rfftfreq(n, 1.0 / n)[None, :]
    c, s = np.cos(angle), np.sin(angle)
    u, v = (fx * c + fy * s) * stretch[0], (-fx * s + fy * c) * stretch[1]
    f = np.sqrt(u * u + v * v)
    amp = np.where((f >= lo) & (f <= hi), np.maximum(f, 1e-6) ** (-slope), 0.0)
    amp *= np.exp(-(f / hi) ** 4)
    spec = amp * np.exp(2j * np.pi * rng.random((n, n // 2 + 1)))
    out = np.fft.irfft2(spec, s=(n, n)).astype(np.float32)
    out -= out.mean()
    return out / (out.std() + 1e-9)


def cells(seed, count, jitter=1.0, square=False, n=N):
    """Cracked-mud cells that tile: distance to the nearest middle, to the next nearest, and which cell (0..1)."""
    rng = np.random.default_rng(seed)
    side = int(round(np.sqrt(count)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    pts = np.stack([gx.ravel(), gy.ravel()], 1) + 0.5 + jitter * (rng.random((side * side, 2)) - 0.5)
    pts /= side
    ids = rng.random(len(pts)).astype(np.float32)
    wrap = np.concatenate([pts + (i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    d, k = cKDTree(wrap).query(np.stack([x.ravel(), y.ravel()], 1), k=2, workers=4, p=np.inf if square else 2)
    return ((d[:, 0] * side).reshape(n, n).astype(np.float32), (d[:, 1] * side).reshape(n, n).astype(np.float32),
            ids[k[:, 0] % len(pts)].reshape(n, n))


def warp(img, dx, dy):
    """Pushes a picture about by so many pixels; it still tiles."""
    n = img.shape[0]
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    return map_coordinates(img, [y + dy, x + dx], order=1, mode="grid-wrap").astype(np.float32)


def blur(img, s):
    return gaussian_filter(img, s, mode="wrap")


def step(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cavity(h, *sizes):
    """How deep each point lies below what is round it, 0..1."""
    out = np.zeros_like(h)
    for s in sizes:
        d = blur(h, s) - h
        out += np.clip(d / (d.std() * 2.5 + 1e-9), -1, 1)
    return np.clip(out / len(sizes), 0, 1)


def ramp(t, *stops):
    """Colours along 0..1; each stop is (place, '#rrggbb'). Returns linear light."""
    t = np.clip(t, 0, 1)
    at = [s[0] for s in stops]
    cols = np.array([linear(s[1]) for s in stops], np.float32)
    return np.stack([np.interp(t, at, cols[:, i]) for i in range(3)], -1).astype(np.float32)


def linear(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def mix(a, b, t):
    t = t[..., None] if a.ndim == 3 and t.ndim == 2 else t
    return a * (1 - t) + b * t


def unit(h):
    lo, hi = np.percentile(h, 0.2), np.percentile(h, 99.8)
    return np.clip((h - lo) / (hi - lo), 0, 1)


# --------------------------------------------------------------------------------------------------- the surfaces

def stone(seed=10, base="#8b8577", dark="#4b4842", light="#a9a291", damp=0.3):
    """Dressed limestone: soft swells, a mason's tool marks, pits and hairline cracks, damp stains."""
    swell, mid, fine = noise(seed, 1, 9, 1.6), noise(seed + 1, 8, 90, 1.5), noise(seed + 2, 80, 800, 1.0)
    tool = noise(seed + 3, 30, 260, 0.9, (0.18, 1.0), 0.7) * step(noise(seed + 4, 1, 6), -0.6, 1.2)
    pits = step(noise(seed + 5, 40, 420, 1.15), 1.7, 2.9) * step(noise(seed + 14, 2, 24, 1.5), -0.5, 1.1)
    a, b, _ = cells(seed + 6, 30)
    wob = noise(seed + 7, 4, 60, 1.6) * 16, noise(seed + 8, 4, 60, 1.6) * 16
    crack = (1 - step(warp(b - a, *wob), 0.0, 0.022)) * step(noise(seed + 9, 1, 5), 0.35, 1.0)
    h = 0.50 * swell + 0.42 * mid + 0.16 * fine + 0.30 * tool - 1.7 * pits - 2.6 * crack
    dirt = cavity(h, 3, 10)
    tone = 0.5 + 0.17 * swell + 0.12 * mid + 0.05 * fine
    col = ramp(tone, (0.0, dark), (0.45, base), (0.75, base), (1.0, light))
    col *= (1 - 0.55 * dirt[..., None]) * (1 - 0.65 * crack[..., None])
    wet = step(noise(seed + 11, 1, 14, 1.7), 0.5, 1.5) * damp
    col = mix(col, col * np.array([0.55, 0.56, 0.52], np.float32), wet)
    lichen = step(noise(seed + 12, 6, 220, 1.35), 1.35, 2.0) * step(noise(seed + 13, 1, 5), 0.0, 1.0)
    col = mix(col, ramp(0.5 + 0.2 * fine, (0, "#6d7459"), (1, "#9aa07c")), 0.55 * lichen)
    rough = 0.86 + 0.05 * fine * 0.5 - 0.38 * wet + 0.05 * dirt
    return col, rough, h * 0.004


def blocks(seed=30):
    """A wall of squared stones in courses, two metres to a tile: for walls too far off to be worth modelling."""
    n, courses = N, 5
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    wx, wy = noise(seed + 1, 3, 50, 1.6) * 0.0022, noise(seed + 2, 3, 50, 1.6) * 0.0022
    x, y = (x + wx) % 1, (y + wy) % 1
    row = np.minimum((y * courses).astype(int), courses - 1)
    gap = np.full((n, n), 9.0, np.float32)
    who = np.zeros((n, n), np.float32)
    for r in range(courses):
        cuts = np.cumsum(rng.uniform(0.7, 1.4, 4))
        cuts = (cuts / cuts[-1] + rng.random()) % 1
        cuts.sort()
        on = row == r
        xs = x[on]
        near = np.min(np.abs(((xs[:, None] - cuts[None]) + 0.5) % 1 - 0.5), 1)
        gap[on] = np.minimum(near, np.abs(((y[on] * courses) + 0.5) % 1 - 0.5) / courses)
        who[on] = ((np.searchsorted(cuts, xs) % len(cuts)) * 0.271 + r * 0.613) % 1
    body, rough, h = stone(seed + 5, damp=0.45)
    edge = step(gap + 0.0025 * noise(seed + 3, 10, 120, 1.3), 0.004, 0.022)
    col = body * (0.72 + 0.5 * who[..., None])
    mortar = ramp(0.5 + 0.2 * noise(seed + 4, 20, 400, 1.0), (0, "#2a2723"), (1, "#5a5348"))
    col = mix(mortar, col, step(gap, 0.004, 0.009))
    h = h * edge + 0.016 * edge + 0.005 * (who - 0.5) * edge
    return col, np.clip(rough + 0.06 * (1 - edge), 0, 1), h


def flags(seed=50):
    """A floor of worn flagstones with muddy joints, wet in the low places."""
    n = N
    swell = noise(seed, 1, 5, 1.6)
    f1, f2, who = cells(seed + 1, 16, 0.55, square=True)
    wob = noise(seed + 2, 3, 40, 1.7) * 14, noise(seed + 3, 3, 40, 1.7) * 14
    gap = warp(f2 - f1, *wob)
    who = warp(who, *wob)
    top = step(gap, 0.015, 0.11)
    body, rough, h = stone(seed + 4, "#77736a", "#45433e", "#918b7e", 0.2)
    a, b, _ = cells(seed + 6, 60)
    crack = (1 - step(warp(b - a, wob[0] * 1.5, wob[1] * 1.5), 0.0, 0.02)) * (who > 0.55)
    col = body * (0.70 + 0.55 * who[..., None]) * (1 - 0.7 * crack[..., None])
    mud = ramp(0.5 + 0.25 * noise(seed + 7, 20, 500, 1.1), (0, "#1c1712"), (1, "#3f3427"))
    col = mix(mud, col, step(gap, 0.02, 0.05))
    worn = noise(seed + 8, 2, 30, 1.8)
    h = h * 0.6 * top + 0.013 * top + 0.004 * (who - 0.5) * top - 0.008 * crack + 0.0016 * worn * top
    low = step(swell * 0.8 + noise(seed + 9, 3, 60, 1.6) * 0.45, 0.35, 1.0)
    low = np.maximum(low * step(-h, -0.013, -0.002), 0.65 * low)
    col = col * (1 - 0.5 * low[..., None])
    rough = np.clip(rough * (1 - low) + 0.07 * low, 0.05, 1)
    return col, rough, h * (1 - 0.8 * step(low, 0.6, 1.0))


def rock(seed=70):
    """Broken rock and rubble."""
    a = noise(seed, 1, 14, 1.7)
    f1, f2, who = cells(seed + 1, 40)
    wob = noise(seed + 2, 2, 60, 1.6) * 40, noise(seed + 3, 2, 60, 1.6) * 40
    facet = warp(f1, *wob)
    ridge = 1 - np.abs(noise(seed + 4, 3, 80, 1.6)) / 2
    fine = noise(seed + 5, 40, 800, 1.1)
    h = 0.9 * a - 1.4 * facet + 0.7 * ridge + 0.14 * fine + 0.35 * noise(seed + 6, 10, 160, 1.4)
    dirt = cavity(h, 4, 16)
    col = ramp(0.45 + 0.16 * a + 0.10 * fine + 0.2 * (warp(who, *wob) - 0.5), (0, "#393631"), (0.5, "#6f6a5e"), (1, "#968f80"))
    col *= 1 - 0.65 * dirt[..., None]
    return col, 0.88 - 0.12 * dirt + 0.04 * fine * 0.4, h * 0.012


def mud(seed=90):
    """Churned mud: ruts and lumps, water standing in the low places."""
    a, b = noise(seed, 1, 10, 1.6), noise(seed + 1, 6, 90, 1.5)
    fine = noise(seed + 2, 60, 900, 1.0)
    f1, _, who = cells(seed + 3, 900)
    clods = (1 - step(warp(f1, b * 9, a * 9), 0.1, 0.55)) * (who > 0.5) * who
    h = 1.0 * a + 0.75 * b + 0.12 * fine + 1.3 * clods
    water = 1 - step(h, -1.0, -0.45)
    dirt = cavity(h, 3, 12)
    col = ramp(0.45 + 0.13 * a + 0.12 * b + 0.05 * fine, (0, "#17120c"), (0.5, "#3a2d1f"), (1, "#5e4c37"))
    col *= 1 - 0.5 * dirt[..., None]
    col = mix(col, ramp(0.5 + 0.1 * a, (0, "#120f0b"), (1, "#211b14")), water)
    rough = np.clip(0.55 - 0.10 * b * 0.5 + 0.05 * fine, 0.3, 0.85) * (1 - water) + 0.035 * water
    flat = np.maximum(h, -0.8)
    return col, rough, flat * 0.016


def soil(seed=110):
    """Dead grass, leaves and dirt, for the graveyard's ground."""
    a, fine = noise(seed, 1, 12, 1.6), noise(seed + 1, 60, 900, 0.9)
    h = 0.6 * a + 0.2 * fine
    col = ramp(0.45 + 0.15 * a + 0.10 * fine, (0, "#1d1710"), (0.5, "#3b3021"), (1, "#5a4a33"))
    for i in range(7):                                                   # layers of blades, each its own way
        ang = np.pi * i / 7 + 0.3
        blade = noise(seed + 10 + i, 14, 200, 0.7, (0.12, 1.0), ang)
        on = step(blade, 0.9, 1.7) * step(noise(seed + 30 + i, 1, 16, 1.4), -0.4, 0.8)
        shade = ramp(0.5 + 0.25 * noise(seed + 50 + i, 4, 60), (0, "#3f3d22"), (0.6, "#6b6238"), (1, "#8d8055"))
        col = mix(col, shade, 0.8 * on)
        h = h * (1 - 0.3 * on) + on * (0.9 + 0.12 * i)
    dirt = cavity(h, 2, 8)
    col *= 1 - 0.6 * dirt[..., None]
    return col, 0.9 - 0.1 * dirt, h * 0.007


def wood(seed=130, dark="#1d130c", mid="#4a3221", light="#6e4e34"):
    """Old oak: grain up the picture, rings that wander, long checks, worn pale on the high places."""
    pores = noise(seed, 8, 260, 1.0, (0.05, 1.0))
    wave = noise(seed + 1, 1, 9, 1.7, (0.45, 1.0))
    ring = np.sin(noise(seed + 2, 1, 6, 1.8, (0.16, 1.0)) * 11 + wave * 4)
    check = step(noise(seed + 3, 3, 60, 1.2, (0.05, 1.0)), 1.6, 2.3) * step(noise(seed + 5, 1, 6), -0.3, 0.9)
    fine = noise(seed + 4, 60, 900, 0.9, (0.2, 1.0))
    h = 0.35 * pores + 0.35 * ring + 0.16 * fine - 2.6 * check + 0.4 * wave
    col = ramp(0.48 + 0.09 * pores + 0.13 * ring + 0.12 * wave + 0.04 * fine, (0, dark), (0.5, mid), (1, light))
    col *= (1 - 0.75 * check[..., None]) * (1 - 0.3 * cavity(h, 3)[..., None])
    return col, np.clip(0.62 + 0.05 * pores + 0.2 * check, 0.3, 1), h * 0.0022


def iron(seed=150, rust=0.5):
    """Wrought iron: hammered, near black, rust in the pits."""
    ham, _, _ = cells(seed, 500)
    a, fine = noise(seed + 1, 2, 40, 1.6), noise(seed + 2, 60, 900, 1.0)
    pit = step(noise(seed + 3, 20, 300, 1.3), 0.9, 2.0)
    h = -0.8 * ham + 0.3 * a + 0.10 * fine - 0.7 * pit
    rusty = np.clip(step(noise(seed + 4, 2, 120, 1.5) + 0.7 * pit, 1.4 - 2 * rust, 2.4 - 2 * rust), 0, 1)
    bare = ramp(0.5 + 0.15 * a + 0.06 * fine, (0, "#2b2a2b"), (1, "#6a686a"))
    red = ramp(0.45 + 0.2 * noise(seed + 5, 6, 400, 1.2), (0, "#24120a"), (0.5, "#5b2c14"), (1, "#94512a"))
    return mix(bare, red, rusty), np.clip(0.42 + 0.05 * fine + 0.42 * rusty, 0.2, 1), h * 0.0016, 1 - rusty


def brass(seed=170):
    """Old brass: scratched, brown in the low places, rubbed bright on the high ones."""
    a, fine = noise(seed, 2, 60, 1.5), noise(seed + 1, 80, 900, 0.9)
    scratch = step(noise(seed + 2, 40, 900, 0.6, (0.04, 1), 0.4), 2.0, 3.0) + step(noise(seed + 3, 40, 900, 0.6, (0.04, 1), 2.1), 2.2, 3.2)
    tarnish = step(noise(seed + 4, 2, 90, 1.4), 0.0, 1.6)
    h = 0.3 * a + 0.08 * fine - 0.5 * scratch
    col = mix(ramp(0.5 + 0.1 * a, (0, "#a67c33"), (1, "#e0b765")), ramp(0.5 + 0.2 * fine, (0, "#2e2010"), (1, "#6a4c22")), 0.85 * tarnish)
    return col, np.clip(0.26 + 0.34 * tarnish + 0.05 * fine + 0.1 * scratch, 0.12, 1), h * 0.0007, 1 - 0.45 * tarnish


def bone(seed=190):
    """Old bone: ivory, brown in the cracks."""
    a, fine = noise(seed, 2, 40, 1.6), noise(seed + 1, 50, 800, 1.0, (0.5, 1))
    crack = step(noise(seed + 2, 10, 260, 1.2, (0.09, 1.0)), 1.6, 2.4)
    pit = step(noise(seed + 3, 40, 500, 1.1), 1.5, 2.4)
    h = 0.4 * a + 0.12 * fine - 1.2 * crack - 0.7 * pit
    stain = step(noise(seed + 4, 1, 30, 1.6), -0.3, 1.6)
    col = mix(ramp(0.55 + 0.12 * a + 0.05 * fine, (0, "#8d7a58"), (0.6, "#c9b88f"), (1, "#e2d6b4")),
              ramp(0.5 + 0.15 * fine, (0, "#3a2a18"), (1, "#7a6140")), np.clip(0.55 * stain + 0.7 * crack + 0.4 * pit, 0, 1))
    return col, 0.62 + 0.12 * stain, h * 0.0014


def linen(seed=210, threads=190):
    """Grave linen: a loose weave, some threads thick, some gone, stained with age."""
    n = N
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    x = x + noise(seed, 2, 24, 1.6) * 0.0011
    y = y + noise(seed + 1, 2, 24, 1.6) * 0.0011
    rng = np.random.default_rng(seed)
    wide = gaussian_filter(rng.random((2, threads)), (0, 0.6), mode="wrap") * 0.8 + 0.6
    u, v = (x * threads) % threads, (y * threads) % threads
    iu, iv = u.astype(int) % threads, v.astype(int) % threads
    over = ((iu + iv) % 2 == 0)
    warp_ = np.sqrt(np.clip(1 - ((u % 1 - 0.5) / (0.5 * np.minimum(wide[0][iu], 1))) ** 2, 0, 1))
    weft = np.sqrt(np.clip(1 - ((v % 1 - 0.5) / (0.5 * np.minimum(wide[1][iv], 1))) ** 2, 0, 1))
    lift = 0.35 * np.cos(np.pi * (u % 1 - 0.5)) * np.cos(np.pi * (v % 1 - 0.5))
    h = np.maximum(warp_ * 0.8 + np.where(over, lift, -lift), weft * 0.8 + np.where(over, -lift, lift))
    fuzz = noise(seed + 2, 100, 1000, 0.8)
    old = noise(seed + 3, 1, 26, 1.6)
    stain = step(noise(seed + 4, 1, 40, 1.6), 0.2, 1.7)
    col = ramp(0.5 + 0.14 * old + 0.06 * fuzz, (0, "#6a5a3f"), (0.5, "#a08d68"), (1, "#c9b993"))
    col = mix(col, ramp(0.5 + 0.2 * fuzz, (0, "#21170d"), (1, "#54402a")), 0.7 * stain)
    col *= (0.35 + 0.65 * np.clip(h, 0, 1))[..., None]
    return col, 0.92 - 0.04 * h, (h + 0.12 * fuzz + 0.35 * old) * 0.0011


def hide(seed=230):
    """Dried skin over bone: leathery, creased, near black in the folds."""
    a = noise(seed, 2, 30, 1.6)
    f1, f2, _ = cells(seed + 1, 1600)
    wob = noise(seed + 2, 4, 90, 1.5) * 9, noise(seed + 3, 4, 90, 1.5) * 9
    crease = 1 - step(warp(f2 - f1, *wob), 0.0, 0.30)
    fold = np.abs(noise(seed + 4, 4, 70, 1.6, (0.35, 1.0)))
    fine = noise(seed + 5, 80, 900, 0.9)
    h = 0.5 * a - 0.8 * crease - 0.9 * (1 - step(fold, 0, 0.35)) + 0.12 * fine
    col = ramp(0.5 + 0.17 * a + 0.05 * fine, (0, "#150e09"), (0.5, "#3c2a1b"), (1, "#6b4e33"))
    col *= (1 - 0.5 * crease[..., None]) * (1 - 0.4 * cavity(h, 4, 12)[..., None])
    return col, np.clip(0.52 + 0.1 * a * 0.4 + 0.12 * crease, 0.3, 1), h * 0.0024


def slate(seed=250):
    """A roof of slates in rows."""
    n, rows, cols_ = N, 16, 12
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    x = (x + noise(seed + 1, 3, 40, 1.6) * 0.0012) % 1
    r = np.minimum((y * rows).astype(int), rows - 1)
    sx = (x * cols_ + 0.5 * (r % 2)) % cols_
    i = sx.astype(int) % cols_
    rng = np.random.default_rng(seed)
    who = rng.random((rows, cols_)).astype(np.float32)[r, i]
    low = rng.random((rows, cols_)).astype(np.float32)[r, (i + 3) % cols_]
    fy, fx = (y * rows) % 1, sx % 1
    side = np.minimum(fx, 1 - fx)
    tip = step(fy + 0.05 * low, 0.965, 1.0)
    fine = noise(seed + 2, 20, 700, 1.2, (1.0, 0.4))
    h = fy * 1.0 + 0.10 * who + 0.05 * fine - 0.9 * (1 - step(side, 0.0, 0.035)) - tip * 1.0
    col = ramp(0.45 + 0.35 * (who - 0.5) + 0.08 * fine, (0, "#22252a"), (0.5, "#40454b"), (1, "#5e6263"))
    moss = step(noise(seed + 4, 2, 120, 1.5), 0.8, 1.9)
    col = mix(col, ramp(0.5 + 0.2 * fine, (0, "#23291a"), (1, "#4a5230")), 0.7 * moss)
    col *= (1 - 0.6 * (1 - step(side, 0.0, 0.05)))[..., None]
    return col, 0.62 + 0.25 * moss, h * 0.010


def bark(seed=270):
    """A dead tree's bark, the grain up the picture."""
    plate = np.abs(noise(seed, 3, 90, 1.4, (0.16, 1.0)))
    fine = noise(seed + 1, 40, 900, 1.0, (0.4, 1))
    a = noise(seed + 2, 1, 12, 1.6)
    h = step(plate, 0.0, 0.9) * 1.6 + 0.16 * fine + 0.2 * a
    col = ramp(0.2 + 0.45 * step(plate, 0, 0.9) + 0.08 * fine + 0.06 * a, (0, "#0d0a08"), (0.5, "#37302a"), (1, "#665c50"))
    return col, 0.9 - 0.06 * fine * 0.4, h * 0.008


def leather(seed=290):
    """Dark worn leather: grip, sling and glove."""
    f1, f2, _ = cells(seed, 6400)
    grain = 1 - step(warp(f2 - f1, noise(seed + 1, 8, 90) * 3, noise(seed + 2, 8, 90) * 3), 0, 0.4)
    a, fine = noise(seed + 3, 2, 40, 1.6), noise(seed + 4, 80, 900, 0.9)
    crease = step(noise(seed + 5, 6, 90, 1.4, (0.2, 1), 0.5), 1.4, 2.4)
    h = -0.8 * grain + 0.3 * a - 0.8 * crease + 0.05 * fine
    worn = step(a + 0.4 * fine, 0.6, 2.0)
    col = mix(ramp(0.5 + 0.1 * fine, (0, "#120c08"), (1, "#2e1f15")), ramp(0.5 + 0.1 * fine, (0, "#3b281a"), (1, "#6b4c33")), 0.6 * worn)
    return col * (1 - 0.35 * grain[..., None]), np.clip(0.5 + 0.12 * grain - 0.12 * worn, 0.25, 1), h * 0.0007


# name: (maker, metres a tile covers)
SURFACES = {
    "stone": (stone, 2.0), "granite": (lambda: stone(400, "#6f7170", "#3f4143", "#8b8c88", 0.35), 2.0), "blocks": (blocks, 2.0),
    "flags": (flags, 4.0), "rock": (rock, 2.0), "mud": (mud, 4.0), "soil": (soil, 3.0), "wood": (wood, 1.5), "iron": (iron, 1.0),
    "brass": (brass, 0.5), "steel": (lambda: iron(420, 0.16), 0.6), "bone": (bone, 0.6), "linen": (linen, 0.36), "hide": (hide, 0.6),
    "slate": (slate, 3.0), "bark": (bark, 1.5), "leather": (leather, 0.5), "walnut": (lambda: wood(440, "#1a0d07", "#4f2a16", "#7d4a28"), 0.8),
}


def save(out, name):
    maker, metres = SURFACES[name]
    col, rough, h = (made := maker())[:3]
    Image.fromarray((srgb(col) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"{name}_albedo.jpg"), quality=93)
    Image.fromarray((np.clip(rough, 0.02, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"{name}_rough.jpg"), quality=93)
    if len(made) > 3:
        Image.fromarray((np.clip(made[3], 0, 1) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"{name}_metal.jpg"), quality=93)
    lo, hi = float(h.min()), float(h.max())
    Image.fromarray(((h - lo) / (hi - lo) * 65535 + 0.5).astype(np.uint16)).save(os.path.join(out, f"{name}_height.png"))
    px = metres / N
    gx, gy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px), (np.roll(h, 1, 0) - np.roll(h, -1, 0)) / (2 * px)
    nrm = np.stack([-gx, -gy, np.ones_like(h)], -1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    Image.fromarray(((nrm * 0.5 + 0.5) * 255 + 0.5).astype(np.uint8)).save(os.path.join(out, f"{name}_normal.jpg"), quality=95)
    with open(os.path.join(out, f"{name}.txt"), "w") as f:
        f.write(f"{metres} {hi - lo:.6f}\n")                              # metres a tile, metres the height spans
    print(f"{name}: {metres} m a tile, {1000 * (hi - lo):.1f} mm deep")


def main(args):
    out = os.path.join(HERE, "textures")
    names = [a for a in args if a in SURFACES]
    for a in args:
        if a not in SURFACES:
            out = a
    os.makedirs(out, exist_ok=True)
    for name in names or SURFACES:
        save(out, name)


if __name__ == "__main__":
    main(sys.argv[1:])
