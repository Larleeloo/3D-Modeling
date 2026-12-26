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


def brick(seed=310):
    """Thin old bricks in wide joints, some burnt black, lime that has run down over them. Twenty-four courses to 2.1 metres."""
    n, rows, across = N, 24, 7
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    x, y = (x + noise(seed + 1, 3, 60, 1.5) * 0.0010) % 1, (y + noise(seed + 2, 3, 60, 1.5) * 0.0009) % 1
    r = np.minimum((y * rows).astype(int), rows - 1)
    shift = rng.uniform(-0.12, 0.12, rows) + 0.5 * (np.arange(rows) % 2)
    u = (x * across + shift[r]) % across
    i = np.minimum(u.astype(int), across - 1)
    long = 0.5 + rng.uniform(-0.07, 0.07, (rows, across))                                                    # (no two joints stand in line)
    fx, fy = u % 1, (y * rows) % 1
    side = np.minimum(fx, 1 - fx) * (2.1 / across) * (2 * long[r, i])
    up = np.minimum(fy, 1 - fy) * (2.1 / rows)
    who, low = rng.random((rows, across)).astype(np.float32)[r, i], rng.random((rows, across)).astype(np.float32)[r, i]
    gap = np.minimum(side, up) + 0.0013 * noise(seed + 3, 30, 260, 1.2)
    body = step(gap, 0.0078, 0.0135)
    swell, fine = noise(seed + 4, 2, 30, 1.6), noise(seed + 5, 60, 900, 1.0)
    pits = step(noise(seed + 6, 50, 500, 1.1), 1.5, 2.6)
    gone = step(noise(seed + 7, 2, 40, 1.5) + 0.8 * (who - 0.5), 1.35, 1.9) * body                            # (weathered away)
    col = ramp(0.5 + 0.60 * (who - 0.5) + 0.08 * swell + 0.05 * fine, (0, "#29211d"), (0.3, "#4f413a"), (0.6, "#655148"), (1, "#7f6a5a"))
    col = mix(col, ramp(0.5 + 0.2 * fine, (0, "#191615"), (1, "#332c29")), 0.8 * (low > 0.88))
    col *= (1 - 0.35 * gone - 0.35 * pits)[..., None]
    mortar = ramp(0.5 + 0.18 * swell + 0.12 * fine, (0, "#3b372f"), (0.5, "#6d665a"), (1, "#8d8676"))
    col = mix(mortar, col, step(gap, 0.0065, 0.0095))
    lime = step(noise(seed + 8, 2, 60, 1.5, (1.0, 7.0)) + 0.6 * noise(seed + 9, 1, 8), 1.0, 2.6)
    col = mix(col, ramp(0.5 + 0.2 * fine, (0, "#7c786d"), (1, "#a19c8f")), 0.42 * lime)
    h = body * (0.0075 + 0.0030 * (low - 0.5)) - 0.0050 * gone - 0.0016 * pits * body + 0.0006 * fine + 0.0012 * swell * (1 - body) + 0.0012 * lime
    return col * (1 - 0.45 * cavity(h, 5, 14))[..., None], np.clip(0.86 + 0.05 * fine - 0.22 * lime, 0.2, 1), h


def picked(seed, count, long, wide, way, n=N):
    """Grooves as a pick leaves them, one across the other: how deep each point lies, 0..1, and a number of the last that went through it.

    ``way`` says for a point (in pixels) at what angle one swings there. Each groove bites in sharply and runs out; one side of it is steep.
    """
    rng = np.random.default_rng(seed)
    deep, which = np.zeros((n, n), np.float32), np.full((n, n), 0.5, np.float32)
    for _ in range(count):
        x, y = rng.integers(0, n, 2)
        a, l, w = way(x, y) + rng.normal(0, 0.13), long * rng.uniform(0.55, 1.35), wide * rng.uniform(0.6, 1.35)
        r = int(np.hypot(l, w) / 2) + 2
        gy, gx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        u, v = (gx * np.cos(a) + gy * np.sin(a)) / l + 0.5, (gy * np.cos(a) - gx * np.sin(a)) / w * 2
        v = v + rng.uniform(-0.5, 0.5) * (2 * u - 1) ** 2                                                    # (no arm swings quite straight)
        along = np.clip(u / 0.10, 0, 1) * np.clip((1 - u) / 0.75, 0, 1) ** 0.7
        across = np.where(v < -0.45, (v + 1) / 0.55, (1 - v) / 1.45)
        d = np.clip(across, 0, 1) ** 0.8 * along * rng.uniform(0.55, 1.0)
        at = (y + gy.astype(int)) % n, (x + gx.astype(int)) % n
        over = d > deep[at]
        deep[at] = np.where(over, d, deep[at])
        which[at] = np.where(over, rng.random(), which[at])
    return deep, which


def hewn(seed=330):
    """Soft rock as the pick has left it: grooves side by side, now this way and now that, through the layers it was laid down in."""
    swell, mid, fine = noise(seed, 1, 8, 1.6), noise(seed + 1, 10, 120, 1.4), noise(seed + 2, 90, 900, 0.9)
    _, _, who = cells(seed + 3, 16, 0.9)
    ways = np.array([1.05, 2.15, 0.80, 2.35, 1.25])
    deep, which = picked(seed + 4, 1150, 360, 60, lambda x, y: ways[int(who[y, x] * 4.999)])
    more, _ = picked(seed + 5, 260, 200, 30, lambda x, y: ways[int(who[y, x] * 4.999)] + 0.9)
    deep = np.maximum(deep, 0.8 * more)
    deep = blur(deep, 1.6)
    bed = warp(noise(seed + 6, 2, 30, 0.9, (12.0, 1.0)), 0 * swell, 22 * swell + 5 * mid)
    pits = step(noise(seed + 7, 30, 260, 1.1), 1.9, 2.8)
    a, b, _ = cells(seed + 8, 9)
    crack = (1 - step(warp(b - a, noise(seed + 9, 3, 60, 1.5) * 26, noise(seed + 10, 3, 60, 1.5) * 26), 0.0, 0.011)) * step(noise(seed + 11, 1, 6), 0.55, 1.25)
    h = 0.6 * swell + 0.22 * mid - 1.9 * deep + 0.10 * fine + 0.22 * bed - 0.9 * pits - 2.0 * crack
    dirt = cavity(h, 3, 11)
    edge = cavity(-h, 3, 8)                                                                                   # (where one groove cuts the next the rock is bruised and pale)
    tone = 0.50 + 0.07 * swell + 0.05 * mid + 0.07 * fine + 0.075 * bed + 0.16 * (which - 0.5)
    col = ramp(tone, (0.0, "#51493d"), (0.42, "#81745f"), (0.70, "#978a73"), (1.0, "#b5a88f"))
    col *= (1 - 0.62 * dirt[..., None]) * (1 - 0.7 * crack[..., None]) * (1 - 0.35 * pits[..., None])
    col = mix(col, ramp(0 * h + 1, (0, "#b0a389"), (1, "#bcb098")), 0.34 * edge)
    stones = step(noise(seed + 12, 40, 420, 1.0), 2.0, 2.7)                                                    # (what fell into the ash while it was soft)
    col = mix(col, ramp(0.5 + 0.3 * mid, (0, "#3a332c"), (1, "#5d5347")), 0.6 * stones)
    wet = step(noise(seed + 13, 1, 14, 1.7), 0.8, 1.7)
    return mix(col, col * np.array([0.60, 0.60, 0.57], np.float32), wet), 0.90 + 0.04 * fine - 0.40 * wet, h * 0.0050


def trodden(seed=390):
    """Earth that has been trodden hard for a thousand years, with stones in it that feet have polished."""
    swell, mid, fine = noise(seed, 1, 9, 1.6), noise(seed + 1, 10, 140, 1.3), noise(seed + 2, 90, 900, 0.8)
    out = np.zeros((N, N), np.float32)
    shade = np.zeros((N, N), np.float32)
    for k, (many, big, share) in enumerate(((36 ** 2, 0.42, 0.10), (70 ** 2, 0.40, 0.13), (130 ** 2, 0.38, 0.16))):
        d, _, who = cells(seed + 10 + k, many, 0.8)
        d = warp(d, noise(seed + 20 + k, 20, 200, 1.0) * 3, noise(seed + 30 + k, 20, 200, 1.0) * 3)
        size = big * (0.55 + 0.45 * np.modf(who * 37.7)[0])
        dome = np.sqrt(np.clip(1 - (d / size) ** 2, 0, 1)) * (who < share) * (3.2 / (1 + 1.3 * k))
        over = dome > out
        out, shade = np.where(over, dome, out), np.where(over, np.modf(who * 91.3)[0], shade)
    a, b, _ = cells(seed + 3, 121)
    crack = (1 - step(warp(b - a, noise(seed + 4, 6, 90, 1.4) * 13, noise(seed + 5, 6, 90, 1.4) * 13), 0.0, 0.030)) * step(noise(seed + 6, 1, 8), 0.6, 1.3)
    lumps = step(noise(seed + 7, 20, 200, 1.1), 0.9, 2.4) * step(noise(seed + 8, 1, 9), -0.3, 0.9)
    h = 0.75 * swell + 0.42 * mid + 0.13 * fine + 0.55 * lumps + 0.55 * out - 1.0 * crack
    stone_ = step(out, 0.02, 0.35)
    deep = cavity(h, 3, 12)
    col = ramp(0.46 + 0.11 * swell + 0.10 * mid + 0.07 * fine, (0, "#33291f"), (0.45, "#5f5140"), (0.75, "#76664f"), (1, "#8f7f66"))
    col = mix(col, ramp(shade, (0, "#5b554b"), (0.5, "#8b8272"), (1, "#a49a87")), 0.85 * stone_)
    col *= (1 - 0.60 * deep[..., None]) * (1 - 0.6 * crack[..., None])
    wet = step(noise(seed + 9, 1, 12, 1.7), 0.6, 1.5)
    return mix(col, col * np.array([0.56, 0.55, 0.52], np.float32), wet), 0.93 + 0.04 * fine - 0.30 * wet - 0.12 * stone_, h * 0.0042


def ossuary(seed=350):
    """The bones of thousands, stacked as they do it in Paris: ends of thigh bones, and between every four rows of those one of skulls. Five times that in 2.1 metres."""
    rng = np.random.default_rng(seed)
    wide = 2.1
    y, x = np.mgrid[0:N, 0:N].astype(np.float32) * (wide / N)
    y = wide - y                                                                                            # (up the picture)
    x, y = (x + noise(seed + 1, 2, 30, 1.6) * 0.0022) % wide, (y + noise(seed + 2, 2, 30, 1.6) * 0.0022) % wide
    unit_ = 0.42
    v = y % unit_
    band = np.minimum((y / unit_).astype(int), 4)
    h = np.full((N, N), -0.045, np.float32)
    tone = np.zeros((N, N), np.float32)
    dark = np.zeros((N, N), np.float32)

    def over(new, shade, where=None):
        nonlocal h, tone
        on = new > h if where is None else (new > h) & where
        h, tone = np.where(on, new, h), np.where(on, shade, tone)

    # thigh bones: two knobs each, turned any way
    count, rows = 37, 5
    tall = 0.281 / rows
    a = rng.random((5, rows, count, 6)).astype(np.float32)
    row = np.floor(v / tall).astype(int)
    for dr in (-1, 0, 1):
        q = row + dr
        ok = (q >= 0) & (q < rows)
        qq = np.clip(q, 0, rows - 1)
        s = x / (wide / count) - 0.5 * (qq % 2)
        for dc in (-1, 0, 1):
            c = np.floor(s).astype(int) + dc
            z = a[band, qq, c % count]
            cx = (c + 0.5 + 0.5 * (qq % 2)) * (wide / count) + 0.014 * (z[..., 0] - 0.5)
            cy = (qq + 0.5) * tall + 0.014 * (z[..., 1] - 0.5)
            dx = (x - cx + wide / 2) % wide - wide / 2
            dy = v - cy
            t = z[..., 2] * np.pi
            u, w = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
            deep = 0.022 * z[..., 3]
            for off, r in ((0.0125, 0.0215 + 0.005 * z[..., 4]), (-0.0135, 0.0185 + 0.006 * z[..., 5])):
                d = r * r - (u - off) ** 2 - (w * 0.90) ** 2
                over(np.where(d > 0, np.sqrt(np.maximum(d, 0)) * 1.1 - deep, -1).astype(np.float32), 0.30 + 0.5 * (1 - z[..., 3]), ok)
    # skulls: every one looks out at whoever comes by
    many, foot = 16, 0.283
    b = rng.random((5, many, 6)).astype(np.float32)
    s = x / (wide / many)
    for dc in (-1, 0, 1):
        c = np.floor(s).astype(int) + dc
        z = b[band, c % many]
        size = (0.0650 + 0.0065 * z[..., 0]).astype(np.float32)
        cx, cy = (c + 0.5) * (wide / many) + 0.012 * (z[..., 1] - 0.5), foot + 0.90 * size + 0.004 * z[..., 2]
        dx, dy = ((x - cx + wide / 2) % wide - wide / 2) / size, (v - cy) / size
        t = 0.36 * (z[..., 3] - 0.5)
        u, w = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
        look = 0.40 * (z[..., 4] - 0.5)                                                                      # (a little to the side)
        f = u - look
        dome = lambda px, py, rx, ry, up: up * np.sqrt(np.maximum(0, 1 - (px / rx) ** 2 - (py / ry) ** 2))
        some = [dome(u, w - 0.22, 0.84, 0.76, 0.86), dome(f, w - 0.02, 0.70, 0.27, 0.88), dome(f + 0.50, w + 0.34, 0.25, 0.16, 0.70), dome(f - 0.50, w + 0.34, 0.25, 0.16, 0.70),
                dome(f, w + 0.54, 0.43, 0.44, 0.82), dome(f, w + 0.12, 0.13, 0.30, 0.92)]
        k = np.log(sum(np.exp(14.0 * q) for q in some) - (len(some) - 1)) / 14.0
        there = np.any([q > 0 for q in some], 0)
        far = lambda px, py, rx, ry, e: (np.abs(px / rx) ** e + np.abs(py / ry) ** e) ** (1 / e)
        hole = np.maximum(1 - step(far(f + 0.345, w + 0.13, 0.265, 0.225, 2.5), 0.70, 1.06), 1 - step(far(f - 0.345, w + 0.13, 0.265, 0.225, 2.5), 0.70, 1.06))
        nose = 1 - step(far(f, np.minimum(w + 0.46, 0) * 2.2 + np.maximum(w + 0.46, 0), 0.145 - 0.24 * np.clip(w + 0.46, 0, 0.4), 0.26, 2.0), 0.65, 1.05)
        hole = np.maximum(hole, nose * (np.abs(f) < 0.2))
        teeth = (w < -0.70) & (np.abs(f) < 0.33)
        k = k - 0.62 * hole - 0.09 * teeth * (np.abs(((f * 7.5) % 1) - 0.5) > 0.38)
        there &= (z[..., 5] > 0.025) & (w > -0.93) & (v > foot - 0.004)
        new = (k * size * 0.95 - 0.010 - 0.012 * z[..., 0]).astype(np.float32)
        on = there & (new > h - 0.05 * (hole > 0.3))
        h, tone, dark = np.where(on, new, h), np.where(on, 0.50 + 0.40 * z[..., 0], tone), np.where(on, hole + 0.35 * teeth * (np.abs(((f * 7.5) % 1) - 0.5) > 0.40), dark)
    fine, old = noise(seed + 3, 60, 900, 1.0), noise(seed + 4, 2, 50, 1.5)
    deep = np.clip((blur(h, 24) - h) / 0.022 + 0.10, 0, 1) * 0.65 + np.clip((blur(h, 7) - h) / 0.010, 0, 1) * 0.45
    col = ramp(0.16 + 0.62 * tone + 0.10 * old + 0.04 * fine, (0, "#3a2f20"), (0.4, "#7d6c4e"), (0.75, "#a29070"), (1, "#c0b192"))
    col *= (1 - 0.86 * np.clip(deep, 0, 1))[..., None]
    col *= (1 - 0.90 * np.clip(dark, 0, 1))[..., None]
    col *= np.where(h < -0.035, 0.10, 1.0)[..., None]
    return col, np.clip(0.80 + 0.05 * fine + 0.10 * deep, 0, 1), h + 0.0006 * fine


def tiles(seed=370):
    """A floor of black and white marble squares, 0.42 metres each: worn, cracked, some of them sunk a little."""
    n, m = N, 10
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    i, k = np.minimum((x * m).astype(int), m - 1), np.minimum((y * m).astype(int), m - 1)
    fx, fy = (x * m) % 1, (y * m) % 1
    gap = np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)) * 0.42 + 0.0007 * noise(seed + 1, 20, 300, 1.2)
    who, two, three = (rng.random((m, m)).astype(np.float32)[k, i] for _ in range(3))
    pale = (i + k) % 2 == 0
    swell, fine = noise(seed + 2, 1, 12, 1.6), noise(seed + 3, 40, 800, 1.0)
    vein = np.zeros((n, n), np.float32)
    for j in range(2):
        flow = noise(seed + 4 + j, 2, 60, 1.75, (0.55, 1.0), 0.8 + 1.4 * j)
        flow = np.where(who > 0.5, np.roll(flow, 311 + 97 * j, 0), np.roll(flow, 701, 1))                     # (each square is cut from another block)
        vein = np.maximum(vein, 1 - step(np.abs(flow), 0.0, 0.085))
    white = ramp(0.55 + 0.35 * (who - 0.5) + 0.12 * swell + 0.03 * fine, (0, "#6d675b"), (0.5, "#96907f"), (1, "#b6b09f"))
    white = mix(white, linear("#55544f"), 0.24 * vein)
    black = ramp(0.40 + 0.45 * (who - 0.5) + 0.10 * swell + 0.03 * fine, (0, "#131415"), (0.5, "#262729"), (1, "#3d3d3e"))
    black = mix(black, linear("#7d7b74"), 0.17 * vein)
    col = np.where(pale[..., None], white, black)
    a, b, _ = cells(seed + 8, 40)
    crack = (1 - step(warp(b - a, noise(seed + 9, 4, 60, 1.6) * 16, noise(seed + 10, 4, 60, 1.6) * 16), 0.0, 0.014)) * (two > 0.72)
    chip = step(noise(seed + 11, 10, 160, 1.3) - gap * 60, 1.0, 1.6)
    joint = 1 - step(gap, 0.0016, 0.0042)
    dirt = np.clip(step(noise(seed + 12, 1, 50, 1.6), 0.0, 1.8) * 0.8 + 0.7 * step(0.05 - gap, 0.0, 0.05) * step(noise(seed + 13, 2, 40, 1.5), -0.5, 1.4), 0, 1)
    col = mix(col, ramp(0.5 + 0.2 * fine, (0, "#241f19"), (1, "#4a4136")), 0.62 * dirt)
    col = mix(col, linear("#15120f"), np.clip(joint + 0.8 * crack + 0.6 * chip, 0, 1))
    tilt = ((fx - 0.5) * (two - 0.5) + (fy - 0.5) * (three - 0.5)) * 0.0085 + 0.0022 * (who - 0.5)
    h = tilt + 0.0009 * swell - 0.0028 * joint - 0.0020 * crack - 0.0026 * chip - 0.00005 * fine
    rough = np.clip(0.20 + 0.10 * np.abs(swell) * 0.6 + 0.50 * dirt + 0.45 * np.clip(joint + crack + chip, 0, 1) + 0.02 * fine, 0.06, 1)
    return col, rough, h


# name: (maker, metres a tile covers)
def plaster(seed=410):
    """A church wall: lime plaster with stones painted on it in thin red lines, a flower in each; half of that has faded, and here and there the plaster has come down."""
    n, rows, across = N, 10, 5
    swell, mid, fine = noise(seed, 1, 8, 1.6), noise(seed + 1, 8, 90, 1.4), noise(seed + 2, 80, 900, 0.9)
    y, x = np.mgrid[0:n, 0:n].astype(np.float32) / n
    wob = noise(seed + 3, 3, 40, 1.6) * 0.0011, noise(seed + 4, 3, 40, 1.6) * 0.0011
    px, py = (x + wob[0]) % 1, (y + wob[1]) % 1
    r = np.minimum((py * rows).astype(int), rows - 1)
    u, v = ((px * across + 0.5 * (r % 2)) % 1) * 0.84, ((py * rows) % 1) * 0.42                             # (metres from the corner of the painted stone)
    side, up = np.minimum(u, 0.84 - u), np.minimum(v, 0.42 - v)
    line = lambda d, at, wide: 1 - step(np.abs(d - at), wide * 0.5, wide)
    lines_ = np.maximum(np.maximum(line(side, 0.012, 0.0042), line(up, 0.012, 0.0042)), 0.0)
    du, dv = u - 0.42, v - 0.21
    far, turn = np.hypot(du, dv), np.arctan2(dv, du)
    flower = (1 - step(far, 0.046 * (0.62 + 0.38 * np.abs(np.cos(3 * turn))), 0.050 * (0.62 + 0.38 * np.abs(np.cos(3 * turn))))) * step(far, 0.010, 0.014)
    left = step(noise(seed + 5, 1, 14, 1.5) + 0.35 * noise(seed + 6, 14, 200, 1.0), -0.55, 1.1)              # (what is left of the paint)
    trowel = noise(seed + 7, 4, 60, 1.2, (3.2, 1.0), 0.35)
    a, b, _ = cells(seed + 8, 64)
    crack = (1 - step(warp(b - a, noise(seed + 9, 4, 70, 1.5) * 22, noise(seed + 10, 4, 70, 1.5) * 22), 0.0, 0.013)) * step(noise(seed + 11, 1, 6), 0.0, 0.9)
    # where it has come down one sees the stones
    down = noise(seed + 12, 1, 9, 1.5) + 0.20 * noise(seed + 13, 9, 120, 1.2)
    gone = step(down, 1.42, 1.50)
    body, rough, under = stone(seed + 14, "#7d776b", "#3f3c36", "#9b9485", 0.3)
    q = np.minimum((py * 10).astype(int), 9)
    s_ = np.abs(((px * 6 + 0.37 * q) % 1) - 0.5) * 0.7
    w = np.abs(((py * 10) % 1) - 0.5) * 0.42
    joint = step(np.minimum(0.35 - s_, 0.21 - w) + 0.002 * mid, 0.006, 0.016)
    body = body * (0.45 + 0.55 * joint[..., None])
    run = step(noise(seed + 15, 2, 50, 1.4, (1.0, 9.0)) + 0.8 * noise(seed + 16, 1, 6), 0.7, 2.4)             # (water has run down it)
    tone = 0.52 + 0.10 * swell + 0.03 * mid + 0.04 * trowel + 0.03 * fine
    col = ramp(tone, (0, "#6f6758"), (0.45, "#a09784"), (0.75, "#b2a996"), (1, "#c6beac"))
    col = mix(col, linear("#6b3527"), 0.62 * left * lines_)
    col = mix(col, linear("#5e3a2c"), 0.50 * left * flower)
    h = 0.0016 * swell + 0.0005 * mid + 0.0006 * trowel + 0.00012 * fine - 0.0030 * crack
    dirt = cavity(h, 4, 14)
    col *= (1 - 0.22 * dirt[..., None]) * (1 - 0.62 * crack[..., None])
    col = mix(col, col * np.array([0.52, 0.52, 0.46], np.float32), 0.75 * run)
    rim = step(down, 1.10, 1.44) * (1 - gone)                                                                # (dirty and loose round the edge)
    col = mix(col, col * np.array([0.70, 0.66, 0.58], np.float32), 0.7 * rim)
    col = mix(col, body, gone)
    h = h * (1 - gone) + gone * (-0.013 + 0.35 * under + 0.006 * joint)
    return col, np.clip(0.90 + 0.03 * fine - 0.25 * run * (1 - gone), 0.3, 1), h


def straw(seed=430):
    """Straw as it lies in a bale or a sack: stalks over stalks, most of them one way (up the picture), here and there one across; some are split, some have gone dark."""
    rng, n = np.random.default_rng(seed), N
    h, own = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for i in range(6400):
        x, y = rng.integers(0, n, 2)
        a, long, wide = rng.normal(0, 0.17) + (rng.choice((-1, 1)) * rng.uniform(0.5, 1.4) if rng.random() < 0.10 else 0), n * rng.uniform(0.07, 0.24), n * rng.uniform(0.0036, 0.0064)
        rx, ry = int(abs(np.sin(a)) * long / 2 + wide) + 2, int(abs(np.cos(a)) * long / 2 + wide) + 2
        gy, gx = np.mgrid[-ry:ry + 1, -rx:rx + 1].astype(np.float32)
        u, v = (gx * np.sin(a) + gy * np.cos(a)) / long * 2, (gx * np.cos(a) - gy * np.sin(a)) / wide * 2
        v = v + rng.normal(0, 1.2) * (u * u - 0.4)                                                           # (no stalk is quite straight)
        inside = (np.abs(u) < 1) & (np.abs(v) < 1)
        level = i / 6400 * 0.62 + 0.05 * rng.random() - 0.05 * u * u
        d = level + 0.34 * np.sqrt(np.clip(1 - v * v, 0, 1)) * (0.75 + 0.25 * np.clip((1 - np.abs(u)) / 0.12, 0, 1)) - (0.16 * (np.abs(v) < 0.16) if rng.random() < 0.22 else 0)
        at = (y + gy.astype(int)) % n, (x + gx.astype(int)) % n
        over = inside & (d > h[at])
        h[at] = np.where(over, d, h[at])
        own[at] = np.where(over, rng.random(), own[at])
    stain, fine = noise(seed + 1, 1, 14, 1.6), noise(seed + 2, 90, 900, 0.9)
    col = ramp(own, (0, "#3a2d18"), (0.18, "#6b5429"), (0.55, "#96783f"), (0.85, "#b79a5c"), (1, "#c9b47c"))
    col = mix(col, col * np.array([0.52, 0.50, 0.46], np.float32), 0.75 * step(stain, 0.5, 1.9))
    col = col * (1 + 0.05 * fine)[..., None] * (1 - 0.72 * cavity(h, 3, 9, 24))[..., None] * (0.35 + 0.65 * step(h, 0.10, 0.55))[..., None]
    return np.clip(col, 0, 1), np.clip(0.80 + 0.12 * (1 - own) + 0.03 * fine, 0.3, 1), h * 0.0105


SURFACES = {
    "stone": (stone, 2.0), "granite": (lambda: stone(400, "#6f7170", "#3f4143", "#8b8c88", 0.35), 2.0), "blocks": (blocks, 2.0),
    "flags": (flags, 4.0), "rock": (rock, 2.0), "mud": (mud, 4.0), "soil": (soil, 3.0), "wood": (wood, 1.5), "iron": (iron, 1.0),
    "brass": (brass, 0.5), "steel": (lambda: iron(420, 0.16), 0.6), "bone": (bone, 0.6), "linen": (linen, 0.36), "hide": (hide, 0.6),
    "slate": (slate, 3.0), "bark": (bark, 1.5), "leather": (leather, 0.5), "walnut": (lambda: wood(440, "#1a0d07", "#4f2a16", "#7d4a28"), 0.8),
    # (these fit the grid of masonry.py: a span is twice as long as a tile of them, or as long)
    "brick": (brick, 2.1), "hewn": (hewn, 2.1), "ossuary": (ossuary, 2.1), "tiles": (tiles, 4.2), "trodden": (trodden, 2.1), "plaster": (plaster, 4.2),
    "straw": (straw, 1.0),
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
