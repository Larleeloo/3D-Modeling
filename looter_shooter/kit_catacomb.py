"""Catacombs, as pieces: the same names as in the crypt (kit_crypt.py), so that the same plans can be built of them, but cut out of the rock.

Nobody laid these walls: a pick went through soft stone and left its marks. The dead lie in shelves, some behind a slab, or are stacked to walls;
where the roof was not to be trusted it stands on logs and boards.
"""
import math

import numpy as np

import graves as g
import kit
import kit_crypt as kc
from masonry import BAND, CLEAR, EDGE, HALF, HIGH, LAYER, LOW, MORE, SPAN, TOP, WALL

DOOR = (1.80, 2.42)                                                       # a way from one part to the next: how wide, how high
SIDES = kc.SIDES


def pieces(k):
    pillars(k)
    ceilings(k)
    arches(k)
    walls(k)
    wides(k)
    uppers(k)
    ways(k)
    floors(k)


ease = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))


def up(t):
    """The curve of a cut tunnel over -1..1: steep at its foot, flat at its crown."""
    return (1 - np.clip(np.abs(t), 0, 1) ** 2.5) ** (1 / 1.9)


# --------------------------------------------------------------------------------------------------------------- rock

def sheet(p, P, mat=0, flip=False, gone=None, uv=None):
    """A skin over a grid of points, P[row][column]. gone(column, row): that square is left out. It looks to whoever sees its rows go up and its columns to the right."""
    m, n = P.shape[:2]
    F, T = [], []
    for k in range(m - 1):
        for i in range(n - 1):
            if gone is None or not gone(i, k):
                f = [(k, i), (k, i + 1), (k + 1, i + 1), (k + 1, i)]
                f = f[::-1] if flip else f
                F.append(tuple(a * n + b for a, b in f))
                T.append([tuple(uv[a, b]) for a, b in f] if uv is not None else None)
    return p.add(P.reshape(-1, 3), F, mat, UV=T, seed=0.0)


def lines(lo, hi, fixed, step):
    """From lo to hi in steps no longer than that, with a line at each of these places."""
    at = sorted({round(float(v), 4) for v in (lo, hi, *fixed) if lo - 1e-6 <= v <= hi + 1e-6})
    out = [at[0]]
    for a, b in zip(at[:-1], at[1:]):
        n = max(1, int(math.ceil((b - a) / step - 0.25)))
        out += [a + (b - a) * (i + 1) / n for i in range(n)]
    return np.array(out)


def noise(P, scale, octaves, seed):
    """kit.noise, for a grid of points as well."""
    return kit.noise(P.reshape(-1, 3), scale, octaves, seed).reshape(P.shape[:-1])


def rough(P, seed, much):
    """How far the pick went too deep, or not deep enough."""
    n = 0.8 * noise(P, 0.75, 3, seed) + 0.40 * noise(P * [1.0, 1.0, 1.7], 2.0, 2, seed + 1)
    return much * (n + 0.35 * (np.round(n * 2.5) / 2.5 - n))                 # (in planes more than in waves)


def cliff(a, holes=(), low=0.0, high=LAYER, wide=SPAN, much=0.13, step=0.20, out=0.0):
    """A face of cut rock that looks toward -y. holes: each a dict: "x" and "z" (from, to), "deep" (0: only the hole), "back" (False: none), "arch": the points
    (x, z) of its top from the left to the right; "taper": so much narrower at its back; "rise": so much higher there."""
    p, half = a["hewn"], wide / 2
    X = lines(-half, half, [v for h in holes for v in h["x"]], step)
    Z = lines(low, high, [v for h in holes for v in h["z"]], step)
    G = np.stack(np.broadcast_arrays(X[None, :], 0.0, Z[:, None]), -1).astype(float)

    def push(P):
        x, z = P[..., 0], P[..., 2]
        w = ease((half - np.abs(x)) / 0.35) * ease((high - z) / 0.3) * (ease((z - low) / 0.3) if low > 0 else 1.0)
        for h in holes:
            if "arch" in h:                                                 # (two skins meet round it)
                far = np.hypot(np.maximum(0, np.maximum(h["x"][0] - x, x - h["x"][1])), np.maximum(0, np.maximum(h["z"][0] - z, z - h["z"][1])))
                w = w * ease(far / 0.35)
        return -BAND - out + rough(P, a.seed, much) * w - (0.15 * np.exp(-z / 0.15) if low == 0 else 0.0)

    G[..., 1] = push(G)
    at = lambda v, L: int(np.argmin(np.abs(L - v)))
    cut = [(at(h["x"][0], X), at(h["x"][1], X), at(h["z"][0], Z), at(h["z"][1], Z)) for h in holes]
    sheet(p, G, gone=lambda i, k: any(q[0] <= i < q[1] and q[2] <= k < q[3] for q in cut))
    for h, (i0, i1, k0, k1) in zip(holes, cut):
        if "arch" in h:
            arch = np.asarray(h["arch"], float)
            foot = [G[k0, i] for i in range(i0, i1 + 1)]
            spring = arch[-1][1]
            sides = [z for z in Z if h["z"][0] + 1e-6 < z < spring - 1e-6]
            y = -BAND - out
            loop = np.array(foot + [(h["x"][1], y - 0.15 * math.exp(-z / 0.15) * (low == 0), z) for z in sides] + [(x, y, z) for x, z in arch[::-1]]
                            + [(h["x"][0], y - 0.15 * math.exp(-z / 0.15) * (low == 0), z) for z in sides[::-1]])
            top = h["z"][1]
            S = np.array([[(x, y, z) for x, z in arch], [(x, y, top) for x, z in arch]])
            sheet(p, S)
        else:
            loop = np.concatenate([G[k0, i0:i1], G[k0:k1, i1], G[k1, i1:i0:-1], G[k1:k0:-1, i0]])
        deep = h.get("deep", 0.0)
        if not deep:
            continue
        m, n = max(1, round(deep / 0.35)), len(loop)
        mid = np.array([(h["x"][0] + h["x"][1]) / 2, 0, (h["z"][0] + h["z"][1]) / 2])
        rings = []
        for j in range(m + 1):
            R = loop.copy()
            u = j / m
            R[:, 1] = loop[:, 1] * (1 - u) + (-BAND - out + deep) * u
            R[:, 2] += h.get("rise", 0.0) * u ** 1.15
            if h.get("back", True):
                R[:, [0, 2]] = mid[[0, 2]] + (R[:, [0, 2]] - mid[[0, 2]]) * (1 - h.get("taper", 0.06) * u)
                if 0 < j:
                    R[:, [0, 2]] += (0.4 * much * np.stack([kit.noise(R, 1.6, 2, a.seed + 5), kit.noise(R, 1.6, 2, a.seed + 6)], 1)) * (R[:, 2:] > h["z"][0] + 0.02)
            rings.append(np.concatenate([R, R[:1]]))
        sheet(p, np.array(rings))
        if h.get("back", True):
            x0, x1, z0, z1 = h["x"][0] - 0.1, h["x"][1] + 0.1, h["z"][0] - 0.1, h["z"][1] + 0.1
            B = np.stack(np.broadcast_arrays(np.linspace(x0, x1, max(2, round((x1 - x0) / 0.4) + 1))[None, :], 0.0, np.linspace(z0, z1, max(2, round((z1 - z0) / 0.4) + 1))[:, None]), -1).astype(float)
            B[..., 1] = -BAND - out + deep - 0.02 + 0.5 * rough(B, a.seed + 7, much)
            sheet(p, B)


def vaulted(x, wide, spring, rise, n=9):
    """The top of a hole that was cut round."""
    t = np.linspace(-1, 1, n)
    return [(x + wide / 2 * s, spring + rise * math.sqrt(max(0, 1 - s * s))) for s in t]


def tapers(a, at, n, spread=0.12, flames=None, tall=(0.05, 0.26)):
    """Candles stuck together, simple ones (graves.candles has finer ones). Adds each flame's place to ``flames``."""
    at, p, rng = np.asarray(at, float), a["wax"], a.rng
    for i in range(n):
        t, d = rng.uniform(0, 6.3), spread * math.sqrt((i + 0.3) / n)
        r, h = rng.uniform(0.016, 0.030), rng.uniform(*tall)
        c = at + [math.cos(t) * d, math.sin(t) * d * 0.7, 0]
        p.turned([(r * 1.7, 0), (r * 1.15, 0.015), (r, h * 0.8), (r * 1.08, h - 0.004), (r * 0.7, h), (0, h - 0.008)], c, 8, 0)
        if flames is not None:
            flames.append((c + [0, 0, h + 0.012], rng.uniform(0.035, 0.055)))


def boulder(p, at, size, rng, mat=0):
    V, F = kit.rock((size, size * rng.uniform(0.7, 1.0), size * rng.uniform(0.55, 0.8)), int(rng.integers(1 << 30)), 2)
    p.add(V, F, mat, at, (rng.normal(0, 0.3), rng.normal(0, 0.3), rng.uniform(0, 6.3)), flat=True)


def log(a, one, two, r=0.09, sag=0.0, key="wood"):
    """A log from here to there."""
    one, two = np.asarray(one, float), np.asarray(two, float)
    rng = a.rng
    P = [one + (two - one) * u + np.array([0, 0, -sag * math.sin(math.pi * u)]) + (rng.normal(0, 0.012, 3) if 0 < u < 1 else 0) for u in (0, 0.33, 0.67, 1)]
    a[key].tube(P, [r * 1.06, r, r * 0.97, r * 0.94], 8, 0, rng.random())


def board(a, one, two, wide, thick=0.035, across=(0, 1, 0), key="wood"):
    """A board from here to there; ``across``: which way it is broad."""
    one, two, c = np.asarray(one, float), np.asarray(two, float), kit.unit(np.asarray(across, float))
    d = kit.unit(two - one)
    n = np.cross(d, c)
    L, rng = np.linalg.norm(two - one), a.rng
    w, s = wide / 2, rng.uniform(0, 3)
    V = [e + sx * c * w + sy * n * thick / 2 for e in (one, two) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    F = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0), (4, 5, 6, 7)]
    t = [(s, 0), (s + wide, 0), (s + wide, L), (s, L)]
    e = [(s, 0), (s + thick, 0), (s + thick, L), (s, L)]
    end = [(s, 0), (s + wide, 0), (s + wide, thick), (s, thick)]
    if kit.signed_volume(np.array(V), F) < 0:
        F = [f[::-1] for f in F]
    a[key].add(V, F, 0, UV=[t, e, t, e, end, end], flat=True)


# ------------------------------------------------------------------------------------------------------------- pillars

def pillars(k):
    for name, sides in (("column", "nesw"), ("pier", ""), ("pier 1", "s"), ("pier 2", "se"), ("pier 2 across", "ew"), ("pier 3", "ews")):
        a = k.piece("catacomb " + name)
        n = 18
        t = 2 * np.pi * (np.arange(n) + 0.5) / n
        box = lambda q: 1 / np.maximum(np.abs(np.cos(t)) ** q + np.abs(np.sin(t)) ** q, 1e-9) ** (1 / q)      # 2: round; more: a square
        rings = []
        for z, r, q in ((-0.02, 0.66, 3.0), (0.10, 0.55, 3.2), (0.32, 0.47, 3.4), (0.62, 0.43, 3.6), (1.00, 0.42, 3.6), (1.40, 0.41, 3.6), (1.80, 0.42, 4.0), (2.15, 0.44, 4.0), (2.45, 0.46, 5.0), (2.80, 0.52, 7.0), (3.10, 0.58, 8.0)):
            R = np.stack([np.cos(t) * box(q) * r, np.sin(t) * box(q) * r, np.full(n, z)], 1)
            w = 0.085 * (z > 0) * (z < 2.6)
            R[:, :2] *= 1 + (w / r * (kit.noise(R, 1.1, 3, a.seed) + 0.5 * kit.noise(R, 3.1, 2, a.seed + 1)))[:, None]
            rings.append(R)
        G = np.array([np.concatenate([R, R[:1]]) for R in rings])
        sheet(a["hewn"], G)
        for _ in range(3):                                                  # what fell off it
            b = a.rng.uniform(0, 6.3)
            boulder(a["rubble"], (0.58 * math.cos(b), 0.58 * math.sin(b), 0.03), a.rng.uniform(0.08, 0.16), a.rng)
        a.hull.box("columns", "STONE", (0, 0, 0), (0.82, 0.82, TOP + 0.1))
        a.beside(*[((min(0.3 * x, 2.1 * x) - 0.3 * abs(y), min(0.3 * y, 2.1 * y) - 0.3 * abs(x), 0), (max(0.3 * x, 2.1 * x) + 0.3 * abs(y), max(0.3 * y, 2.1 * y) + 0.3 * abs(x), 5)) for s, (x, y) in SIDES.items() if s not in sides])
    a = k.piece("catacomb lesene")                                          # a log against the wall, where two pieces of it meet
    log(a, (0, -BAND - 0.10, 0), (0.02, -BAND - 0.08, LAYER + 0.1), 0.11)
    log(a, (-0.5, -BAND - 0.12, 2.75), (0.5, -BAND - 0.12, 2.79), 0.09)
    a.hull.box("columns", "WOOD", (0, -BAND - 0.06, 0), (0.24, 0.24, LAYER))
    a.beside(WALL(z=8))


# ------------------------------------------------------------------------------------------------------------ ceilings

def roof(a, wide, deep, rise, hole=None, much=0.17, step=0.23):
    """The rock over a cell or several, as the pick left it."""
    if hole:
        step *= 0.72
    X, Y = np.linspace(-wide, wide, round(2 * wide / step) + 1), np.linspace(-deep, deep, round(2 * deep / step) + 1)
    x, y = np.meshgrid(X, Y)
    s, t = x / wide, y / deep
    z = np.maximum(up(s), up(t))
    w = ease((1 - np.abs(s)) * wide / 0.6) * ease((1 - np.abs(t)) * deep / 0.6)
    G = np.stack([x, y, TOP + rise * z], -1)
    G[..., 2] -= w * (np.abs(rough(G, a.seed + 3, much * (1 + 0.25 * rise))) * 0.8 + 0.02)
    G = np.pad(G, ((1, 1), (1, 1), (0, 0)), "edge")                         # (it goes on a little into what is round it)
    G[:, 0, 0] -= kc.LAP
    G[:, -1, 0] += kc.LAP
    G[0, :, 1] -= kc.LAP
    G[-1, :, 1] += kc.LAP
    gone = None
    if hole:
        hx, hy, r = hole
        c = (G[:-1, :-1] + G[1:, 1:]) / 2
        off = np.hypot(c[..., 0] - hx, c[..., 1] - hy) < r * (1 + 0.22 * np.sin(5 * np.arctan2(c[..., 1] - hy, c[..., 0] - hx) + 1))
        gone = lambda i, k: off[k, i]
    sheet(a["hewn"], G, flip=True, gone=gone)
    kc.lid(a.hull, wide, deep, rise)
    if hole:
        kc.sky(a, hole, TOP + rise - 0.10, 0.75 if hole[2] < 1.0 else 1.0 if hole[2] < 1.5 else 1.4)


def ceilings(k):
    roof(k.piece("catacomb vault"), EDGE, EDGE, LOW)
    roof(k.piece("catacomb vault open"), EDGE, EDGE, LOW, (0.25, -0.15, 0.85))
    wide = EDGE + HALF
    roof(k.piece("catacomb wide vault"), wide, EDGE, HIGH)
    roof(k.piece("catacomb wide vault open"), wide, EDGE, HIGH, (0.4, 0.1, 1.15))
    roof(k.piece("catacomb great vault"), wide, wide, HIGH, step=0.30)
    roof(k.piece("catacomb great vault open"), wide, wide, HIGH, (0.45, -0.35, 1.75), step=0.38)
    a = k.piece("catacomb vault plain")                                     # shored up: logs, and boards on them
    low = 3.22
    for y in (-1.25, 0.05, 1.3):
        log(a, (-EDGE - 0.1, y, low - 0.10), (EDGE + 0.1, y + 0.03, low - 0.10), 0.105, 0.03)
    for i in range(12):
        x = -EDGE + (i + 0.5) * 2 * EDGE / 12
        if i in (4, 8):                                                     # (one is gone, one hangs)
            if i == 8:
                board(a, (x, -EDGE, low + 0.02), (x + 0.05, 0.9, low - 0.55), 0.27, 0.035, (1, 0, 0))
            continue
        board(a, (x, -EDGE - 0.05, low + 0.02 + a.rng.uniform(0, 0.02)), (x + a.rng.normal(0, 0.01), EDGE + 0.05, low + 0.02 + a.rng.uniform(0, 0.02)), 0.285, 0.035, (1, 0, 0))
    a["dark"].add([(-EDGE, -EDGE, low + 0.10), (EDGE, -EDGE, low + 0.10), (EDGE, EDGE, low + 0.10), (-EDGE, EDGE, low + 0.10)], [(3, 2, 1, 0)], 0, seed=0.0)
    for d in range(4):                                                      # (what one sees of it from the cell beside it)
        c, s = math.cos(d * math.pi / 2), math.sin(d * math.pi / 2)
        at = lambda x, y, z: (x * c - y * s, x * s + y * c, z)
        for i in range(5):
            z = low + 0.17 + i * 0.34
            board(a, at(-EDGE - 0.05, -EDGE + 0.03, z + a.rng.uniform(-0.015, 0.015)), at(EDGE + 0.05, -EDGE + 0.03, z + a.rng.uniform(-0.015, 0.015)), 0.325, 0.035, (0, 0, 1))
        log(a, at(-EDGE - 0.1, -EDGE - 0.02, low - 0.02), at(EDGE + 0.1, -EDGE - 0.02, low - 0.02), 0.10, 0.02)
        a["dark"].add([at(-EDGE - 0.1, -EDGE + 0.07, low - 0.02), at(EDGE + 0.1, -EDGE + 0.07, low - 0.02), at(EDGE + 0.1, -EDGE + 0.07, low + 1.85), at(-EDGE - 0.1, -EDGE + 0.07, low + 1.85)], [(0, 1, 2, 3)], 0, seed=0.0)
    a.hull.box("vault", "WOOD", (0, 0, low - 0.1), (2 * EDGE + 0.1, 2 * EDGE + 0.1, 0.2), under=True)
    kc.lid(a.hull, EDGE, EDGE, LOW)


RIB = [(-0.33, 0.16), (-0.34, -0.02), (-0.25, -0.17), (-0.09, -0.23), (0.09, -0.23), (0.25, -0.17), (0.34, -0.02), (0.33, 0.16)]


def span(a, half, rise, n):
    """What was left standing between two cells."""
    t = np.linspace(-1, 1, n)
    x, z = half * t, TOP + rise * up(t)
    dx, dz = np.gradient(x), np.gradient(z)
    l = np.hypot(dx, dz)
    nx, nz = -dz / l, dx / l
    rows = []
    for y, o in RIB:
        P = np.stack([x + nx * o, np.full(n, y), z + nz * o], 1)
        w = ease((1 - np.abs(t)) * half / 0.5)
        P[:, 2] += w * 0.6 * rough(P, a.seed, 0.07) * (1 if o < 0 else 0)
        P[:, 1] += w * rough(P, a.seed + 9, 0.05)
        P[[0, -1], 2] -= 0.25                                               # (into the pillar)
        rows.append(P)
    sheet(a["hewn"], np.array(rows))


def arches(k):
    a = k.piece("catacomb arch")
    span(a, EDGE, LOW, 15)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("catacomb arch under")                                      # ... beside a higher cell: the rock over it, seen from both sides
    span(a, EDGE, LOW, 15)
    t = np.linspace(-1, 1, 17)
    x = HALF * t
    foot = TOP + LOW * up(x / EDGE) - 0.05
    foot[np.abs(x) > EDGE] = TOP - 0.2
    for side in (-1, 1):
        G = np.array([[(p, 0.0, f + (LAYER - f) * u) for p, f in zip(x, foot)] for u in (0, 0.33, 0.67, 1.0)])
        w = ease((HALF - np.abs(G[..., 0])) / 0.35) * ease((LAYER - G[..., 2]) / 0.3)
        G[..., 1] = side * (BAND + w * rough(G, a.seed + side, 0.05))
        sheet(a["hewn"], G, flip=side > 0)
    a.hull.box("walls", "STONE", (0, 0, TOP + LOW - 0.1), (SPAN, 2 * BAND, LAYER - TOP - LOW + 0.1), under=True)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("catacomb wide arch")
    span(a, EDGE + HALF, HIGH, 25)
    kc.arch_hull(a.hull, EDGE + HALF, HIGH)


# --------------------------------------------------------------------------------------------------------------- walls

BEHIND = ((-2.6, 0.95, 0), (2.6, 1.4, 5))


def shelves(a, at, wide=2.0, rows=((0.30, 0.84), (1.00, 1.54), (1.70, 2.24), (2.40, 2.88)), deep=0.66):
    """Holes for the dead, one over the other."""
    return [{"x": (at - wide / 2, at + wide / 2), "z": r, "deep": deep, "taper": 0.05} for r in rows]


def asleep(a, h, what):
    """Who lies in one of them, or what closes it."""
    (x0, x1), (z0, z1), rng = h["x"], h["z"], a.rng
    x, wide, high, y = (x0 + x1) / 2, x1 - x0, z1 - z0, -BAND + 0.36
    if what == "slab":                                                      # shut, as it was meant to be
        a["carved"].block((wide + 0.03, 0.06, high + 0.03), (x, -BAND + 0.06, (z0 + z1) / 2), 0.012, (rng.normal(0, 0.02), 0, 0))
    elif what == "tiles":                                                   # three tiles, set in mortar; one has come away
        for i in range(3):
            if i == 1 and rng.random() < 0.6:
                continue
            a["clay"].block((wide / 3 - 0.01, 0.045, high + 0.02), (x0 + (i + 0.5) * wide / 3, -BAND + 0.07, (z0 + z1) / 2), 0.008, (rng.normal(0, 0.03), rng.normal(0, 0.02), 0))
    elif what == "broken":
        w = wide * 0.48
        a["carved"].block((w, 0.06, high + 0.02), (x0 + w / 2, -BAND + 0.06, (z0 + z1) / 2), 0.012)
        a["carved"].block((wide * 0.40, 0.06, high * 0.8), (x1 - wide * 0.22, -BAND + 0.02, z0 + high * 0.30), 0.012, (0.35, 0.22, 0.05))
        g.bones(a["bone"], (x1 - 0.5, y, z0 + 0.02), 0.35, 5)
    elif what == "linen":
        g.shrouded(a["linen"], (x, y, z0 + 0.03), (rng.normal(0, 0.03), 0, (math.pi if rng.random() < 0.5 else 0) + rng.normal(0, 0.03)), rng.uniform(0.92, 0.99), seed=int(rng.integers(3)), faces=640)
    elif what == "skulls":
        n = int(wide / 0.19)
        for j in range(n):
            if rng.random() < 0.88:
                g.skull(a["bone"], (x0 + (j + 0.5) * wide / n + rng.normal(0, 0.01), -BAND + 0.20 + rng.normal(0, 0.03), z0 + 0.095), (rng.normal(0, 0.12), rng.normal(0, 0.12), rng.normal(0, 0.3)), rng.uniform(0.92, 1.05), 0, 170, False, fine=0.6)
        a["ossuary"].add([(x0, -BAND + 0.40, z0), (x1, -BAND + 0.40, z0), (x1, -BAND + 0.36, z1), (x0, -BAND + 0.36, z1)], [(0, 1, 2, 3)], 0, UV=[[(x0, 0), (x1, 0), (x1, z1 - z0), (x0, z1 - z0)]], seed=0.0)
    elif what == "bones":
        g.bones(a["bone"], (x, y - 0.05, z0 + 0.02), 0.6, 9)
        g.skull(a["bone"], (x + rng.uniform(-0.6, 0.6), y - 0.12, z0 + 0.10), (0.15, 0.2, rng.normal(0, 0.5)), 1.0, 0, 380, True, fine=0.55)


def walls(k):
    a = k.piece("catacomb wall")
    cliff(a, [{"x": (-0.62, -0.34), "z": (1.50, 1.82), "deep": 0.22}])
    kc.solid(a)
    a.beside(WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
    a = k.piece("catacomb wall 2")                                          # logs hold it up on either side, boards over them
    cliff(a, much=0.11)
    for x in (-1.32, 1.36):
        log(a, (x, -BAND - 0.13, 0), (x + 0.03, -BAND - 0.10, 2.96), 0.10)
    log(a, (-1.66, -BAND - 0.13, 3.02), (1.72, -BAND - 0.12, 3.05), 0.105, 0.02)
    for i in range(3):
        board(a, (-1.6, -BAND - 0.03, 3.28 + 0.29 * i), (1.6 - 0.25 * i, -BAND - 0.03, 3.29 + 0.29 * i), 0.27, 0.035, (0, 0, 1))
    kc.solid(a)
    for x in (-1.32, 1.36):
        a.hull.box("walls", "WOOD", (x, -BAND - 0.10, 0), (0.2, 0.22, 3.0))
    a.beside(WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
    for i, lies in enumerate((("linen", "skulls", "slab", "bones"), ("slab", "linen", "tiles", "slab"), ("bones", "slab", "linen", "broken"), ("skulls", "broken", "slab", "linen"))):
        a = k.piece(f"catacomb niches {i + 1}")
        x = (-0.42, 0.42)[i % 2]
        holes = shelves(a, x)
        small = [{"x": (-x * 2.6 - 0.31, -x * 2.6 + 0.31), "z": z, "deep": 0.5} for z in ((0.36, 0.78), (1.06, 1.48), (1.76, 2.18))]
        cliff(a, holes + small)
        for h, what in zip(holes, lies):
            asleep(a, h, what)
        for j, h in enumerate(small):                                       # the short ones: an urn, a skull, nothing
            c = (sum(h["x"]) / 2, -BAND + 0.2, h["z"][0])
            if (i + j) % 3 == 0:
                g.urn(a["clay"], c, 0.72)
            elif (i + j) % 3 == 1:
                g.skull(a["bone"], (c[0], c[1] - 0.05, c[2] + 0.09), (0.05, 0, a.rng.normal(0, 0.3)), 1.0, 0, 360, False, fine=0.55)
        kc.solid(a, deep=0.34)
        a.beside(BEHIND)
    a = k.piece("catacomb blind arches")                                    # a wall of the dead themselves
    stacked(a, SPAN, 2.52)
    cliff(a, much=0.06)
    kc.solid(a)
    a.hull.box("walls", "STONE", (0, -BAND - 0.10, 0), (SPAN, 0.26, 2.5))
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))
    a = k.piece("catacomb wall tomb")
    recess(a)
    a = k.piece("catacomb broken wall")
    fallen(a)
    a = k.piece("catacomb candle wall")                                     # a small hole for every light
    at = ((-1.18, 1.42), (-0.62, 1.86), (0.0, 1.50), (0.02, 2.20), (0.62, 1.84), (1.16, 1.40), (-1.10, 2.26), (1.14, 2.30))
    cliff(a, [{"x": (x - 0.14, x + 0.14), "z": (z, z + 0.30), "deep": 0.24} for x, z in at])
    for x, z in at:
        f = []
        tapers(a, (x, -BAND + 0.10, z), 1 + int(a.rng.integers(3)), 0.05, f, (0.04, 0.10))
        a.flames += [(c, h, "candle") for c, h in f]
    for x in (-0.62, 0.62):                                                 # (well off the wall, or it shines like a lamp itself)
        a.lamps.append((np.array([x, -BAND - 0.55, 1.90]), (1.0, 0.59, 0.29), 19.0 * 0.89 * 1.2, "candle", {}))
    kc.solid(a)
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))
    a = k.piece("catacomb high window")                                     # a shaft to the day, or to the moon
    shaft(a, 0.0, 3.05, 1.0, 1.05, LAYER, SPAN, 0.0)
    kc.solid(a)
    a.beside()


def stacked(a, wide, high, y=-BAND - 0.20, step=0.42, heads=True, x0=None):
    """Bones and skulls, stacked: a picture of them on a wall that bulges, and real ones along its top."""
    X, Z = np.linspace(-wide / 2, wide / 2, round(wide / step) + 1), np.linspace(0, high, round(high / step) + 1)
    G = np.stack(np.broadcast_arrays(X[None, :], 0.0, Z[:, None]), -1).astype(float)
    G[..., 1] = y + 0.05 * (Z / high)[:, None] + 0.035 * noise(G, 0.9, 2, a.seed) * ease((wide / 2 - np.abs(G[..., 0])) / 0.4)
    uv = G[..., [0, 2]]
    sheet(a["ossuary"], G, uv=uv)
    T = np.array([[(x, y + 0.05, high) for x in X], [(x, -BAND + 0.12, high + 0.03) for x in X]])
    sheet(a["ossuary"], T, uv=np.array([[(x, 0.0) for x in X], [(x, 0.25) for x in X]]))
    if heads:
        n = round(wide / 0.32)
        for i in range(n):
            if a.rng.random() < 0.78:
                g.skull(a["bone"], (-wide / 2 + (i + 0.5) * wide / n + a.rng.normal(0, 0.05), y + 0.15 + a.rng.normal(0, 0.02), high + 0.085), (a.rng.normal(0, 0.10), a.rng.normal(0, 0.12), a.rng.normal(0, 0.35)), a.rng.uniform(0.92, 1.05), 0, 170, False, fine=0.6)


def recess(a):
    """A vaulted niche over a tomb that was cut out of the same rock. Needs earth behind it."""
    wide, spring, rise, deep = 2.5, 1.25, 1.15, 1.05
    cliff(a, [{"x": (-wide / 2, wide / 2), "z": (0.0, spring + rise + 0.12), "arch": vaulted(0, wide, spring, rise, 11), "deep": deep, "taper": 0.03}])
    p = a["carved"]
    p.block((wide - 0.12, 0.62, 0.72), (0, -BAND + 0.62, 0.36), 0.03)
    p.block((wide - 0.02, 0.74, 0.13), (0.10, -BAND + 0.58, 0.79), 0.03, (0, 0, 0.05))
    for x in (-0.75, 0.0, 0.75):                                            # plain panels on its side
        p.block((0.58, 0.05, 0.44), (x, -BAND + 0.30, 0.37), 0.02)
    g.shrouded(a["linen"], (0.05, -BAND + 0.58, 0.87), (0, 0, 0.05), 1.0, seed=1, faces=900)
    for x, n in ((-0.98, 5), (0.98, 6)):
        f = []
        tapers(a, (x, -BAND + 0.02, 0), n, 0.12, f)
        a.candles(f, 13.0)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, 0.28, 0), (HALF - wide / 2, 1.16, LAYER))
    a.hull.box("walls", "STONE", (0, 0.28, 2.2), (wide, 1.16, LAYER - 2.2), under=True)
    a.hull.box("tombs", "STONE", (0, 0.28, 0), (wide, 0.78, 0.9))
    a.hull.box("walls", "STONE", (0, 0.76, 0), (wide, 0.2, LAYER))
    a.beside(((-2.6, 0.95, 0), (2.6, 1.6, 5)))


def slope(a, wide, high, out, key="cut", at=0.0):
    """Earth that has slid down a wall."""
    n, m = 13, 9
    G = np.zeros((m + 1, n + 1, 3))
    for j in range(m + 1):
        for i in range(n + 1):
            u, v = 2 * i / n - 1, j / m
            top = high * (1 - 0.75 * u * u)
            z = top * v
            y = -BAND + 0.06 - out * (1 - v) ** 1.4 * (1 - u * u) ** 0.8 + a.rng.normal(0, 0.02) * (0 < v < 1)
            G[j, i] = (at + u * wide / 2, y, z - 0.02)
    sheet(a[key], G)


def fallen(a):
    """Part of it has come down, and the logs that were to hold it are broken."""
    cliff(a, much=0.16)
    slope(a, 3.3, 2.5, 1.05)
    for i in range(22):
        u = a.rng.uniform(-1, 1)
        r = a.rng.uniform(0.12, 0.42)
        v = a.rng.random() ** 1.5
        boulder(a["rubble"], (1.55 * u, -BAND + 0.04 - 1.05 * (1 - v) ** 1.4 * (1 - u * u) ** 0.8, 2.5 * (1 - 0.75 * u * u) * v + 0.02), r, a.rng)
    log(a, (-1.42, -BAND - 0.16, 0), (-1.36, -BAND - 0.12, 2.9), 0.10)
    log(a, (-1.55, -BAND - 0.14, 2.95), (0.55, -BAND - 0.75, 1.25), 0.10)
    log(a, (1.25, -BAND - 0.95, 0.05), (0.75, -BAND - 0.10, 1.5), 0.09)
    for x, z in ((-0.5, 2.2), (0.3, 2.3), (0.9, 1.7)):
        g.root(a["bark"], (x, -BAND + 0.05, z), (a.rng.normal(0, 0.3), -0.9, -0.6), a.rng.uniform(0.6, 1.2), a.rng.uniform(0.014, 0.03), 0, 0.9, 0.5, 1)
    kc.solid(a)
    a.hull.heap("rubble", "STONE", (0, -BAND - 0.30), 1.0, 0.55, seed=7)
    a.beside(((-2.6, 0.4, 0), (2.6, 0.9, 5)))


def shaft(a, x, z, wide, high, top, w, low, much=0.12):
    """A hole high up that slants to the sky: one sees its floor in the moonlight, and little of the night itself. There must be nothing behind such a wall."""
    deep, rise = 1.35, 1.15
    cliff(a, [{"x": (x - wide / 2, x + wide / 2), "z": (z, z + high + 0.06), "deep": deep, "rise": rise, "back": False, "arch": vaulted(x, wide, z + high * 0.45, high * 0.55, 11)}], low=low, high=top, wide=w, much=much)
    y, z0, z1 = -BAND + deep - 0.02, z + rise - 0.3, z + rise + high + 0.4
    a["night"].add([(x - wide, y, z0), (x + wide, y, z0), (x + wide, y, z1), (x - wide, y, z1)], [(0, 1, 2, 3)], 0, seed=0.0)
    for i in range(3):
        g.root(a["bark"], (x - wide / 3 + i * wide / 3, -BAND + 0.45, z + high + 0.28), (0.1 * (i - 1), -0.5, -1), a.rng.uniform(0.35, 0.8), 0.016, 0, 0.9, 0.5, 1)
    for i in range(5):                                                      # stones and dead grass on its lip
        u = (i + 0.5) / 5 - 0.5 + a.rng.normal(0, 0.05)
        boulder(a["rubble"], (x + u * wide, y - 0.10, z + rise - 0.04), a.rng.uniform(0.10, 0.24), a.rng)
    q = a["reed"]
    for i in range(16):
        u, h, b = a.rng.uniform(-0.48, 0.48), a.rng.uniform(0.14, 0.42), a.rng.normal(0, 0.10, 2)
        c = np.array([x + u * wide, y - 0.06, z + rise - 0.06])
        q.add([c + (-0.010, 0, 0), c + (0.010, 0, 0), c + (b[0], b[1] * 0.4, h)], [(0, 1, 2)], 0, seed=0.0, flat=True)
        q.add([c + (-0.010, 0, 0), c + (0.010, 0, 0), c + (b[0], b[1] * 0.4, h)], [(2, 1, 0)], 0, seed=0.0, flat=True)
    a.moon((x + 0.08, -BAND + deep - 0.06, z + high * 0.86 + rise), (-0.10, -1, -1.05), 90.0, 0.50)


def wides(k):
    wide = 2 * SPAN
    a = k.piece("catacomb wide wall")                                       # the great wall of bones, and a cross of skulls on it
    stacked(a, wide, 2.94)
    cliff(a, wide=wide, much=0.11, step=0.25)
    at = [(0, 0.62 + 0.24 * i) for i in range(8)] + [(s * 0.23 * (i + 1), 1.82) for s in (-1, 1) for i in range(3)]
    for x, z in at:
        g.skull(a["bone"], (x + a.rng.normal(0, 0.01), -BAND - 0.24 + 0.05 * z / 2.94, z), (a.rng.normal(0, 0.08), a.rng.normal(0, 0.10), a.rng.normal(0, 0.18)), 1.08, 0, 220, False, fine=0.6)
    kc.torches(a, 2.30, 2.12)
    kc.solid(a, wide=wide)
    a.hull.box("walls", "STONE", (0, -BAND - 0.10, 0), (wide, 0.26, 2.9))
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))

    a = k.piece("catacomb wide niches")
    holes = [h for x in (-2.75, -0.30, 2.15) for h in shelves(a, x, rows=((0.30, 0.84), (1.02, 1.56), (1.74, 2.28)))]
    small = [{"x": (3.32, 3.86), "z": z, "deep": 0.5} for z in ((0.36, 0.82), (1.08, 1.54), (1.80, 2.22))]
    cliff(a, holes + small, wide=wide, step=0.25)
    for h, what in zip(holes, ("slab", "linen", "broken", "bones", "slab", "slab", "linen", "tiles", "skulls")):
        asleep(a, h, what)
    for h in small[::2]:
        g.urn(a["clay"], (sum(h["x"]) / 2, -BAND + 0.2, h["z"][0]), 0.75)
    kc.solid(a, deep=0.34, wide=wide)
    a.beside(((-4.7, 0.95, 0), (4.7, 1.4, 5)))

    a = k.piece("catacomb wide shrine")                                     # a chapel in the rock: an apse with a table in it, candles on every ledge
    w, spring, rise, deep = 3.1, 1.75, 1.5, 0.95
    cliff(a, [{"x": (-w / 2, w / 2), "z": (0.0, spring + rise + 0.12), "arch": vaulted(0, w, spring, rise, 13), "deep": deep, "taper": 0.10}]
          + [{"x": (s * 2.65 - 0.42, s * 2.65 + 0.42), "z": z, "deep": 0.34} for s in (-1, 1) for z in ((0.95, 1.50), (1.80, 2.35))], wide=wide, step=0.25)
    p = a["carved"]
    p.block((2.3, 0.50, 0.16), (0, -BAND + 0.40, 0.92), 0.03)
    for x in (-0.8, 0.8):
        p.block((0.34, 0.40, 0.84), (x, -BAND + 0.42, 0.42), 0.03)
    q = a["iron"]                                                           # a cross that hangs in it
    q.block((0.09, 0.05, 1.15), (0, -BAND + 0.78, 2.12), 0.01, seed=0.3)
    q.block((0.66, 0.05, 0.09), (0, -BAND + 0.78, 2.36), 0.01, seed=0.3)
    f = []
    for x, n in ((-0.85, 6), (-0.2, 3), (0.5, 4), (1.0, 5)):
        tapers(a, (x, -BAND + 0.36, 1.0), n, 0.11, f, (0.06, 0.28))
    a.candles(f, 26.0, 0.20)
    for s in (-1, 1):
        f = []
        for z in (0.95, 1.80):
            tapers(a, (s * 2.65 + 0.12, -BAND + 0.12, z), 3, 0.09, f, (0.05, 0.16))
            g.skull(a["bone"], (s * 2.65 - 0.18, -BAND + 0.12, z + 0.095), (0.05, 0, a.rng.normal(0, 0.3)), 1.0, 0, 400, False, fine=0.6)
        a.candles(f, 13.0, 0.10)
    kc.solid(a, wide=wide)
    a.beside(((-4.7, 0.0, 0), (-1.6, 0.3, 5)), ((1.6, 0.0, 0), (4.7, 0.3, 5)))

    a = k.piece("catacomb wide gate")
    gw, spring, rise = kc.GATE
    cliff(a, [gap(gw, spring, rise)], wide=wide, step=0.25)
    kc.gateway(a)
    for s in (-1, 1):
        log(a, (s * 1.95, -BAND - 0.14, 0), (s * 1.93, -BAND - 0.10, LAYER), 0.13)
    kc.torches(a, 2.55, 2.05)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (gw / 2 + SPAN) / 2, -BAND / 2, 0), (SPAN - gw / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (gw, BAND, LAYER - 3.6), under=True)
    a.beside(((-4.7, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (4.7, 1.4, 5)))


def gap(wide, spring, rise):
    """The hole a gate's own stones stand in."""
    q = kit.pointed(wide + 0.10, rise + 0.06, 9)
    return {"x": (-wide / 2 - 0.05, wide / 2 + 0.05), "z": (0.0, spring + rise + 0.20), "arch": [(x - wide / 2 - 0.05, spring + z) for x, z in q]}


def uppers(k):
    """What is over the walls of the high places."""
    top = LAYER + MORE
    for name, wide, made in (("upper wall", SPAN, 0), ("upper window", SPAN, 1), ("upper arches", SPAN, 2), ("wide upper", 2 * SPAN, 1), ("wide upper rose", 2 * SPAN, 3), ("wide upper arches", 2 * SPAN, 2)):
        a = k.piece("catacomb " + name)
        if made == 0:
            cliff(a, low=LAYER, high=top, wide=wide)
        elif made == 2:                                                     # graves up there as well, and nobody knows how they got to them
            n = round(wide / 1.4)
            holes = [{"x": ((i + 0.5) * wide / n - wide / 2 - 0.42, (i + 0.5) * wide / n - wide / 2 + 0.42), "z": (LAYER + 0.45, LAYER + 1.05), "deep": 0.6} for i in range(n) if a.rng.random() < 0.85]
            cliff(a, holes, low=LAYER, high=top, wide=wide, step=0.25)
            for h in holes:
                if a.rng.random() < 0.35:
                    asleep(a, h, "slab")
                elif a.rng.random() < 0.5:
                    g.skull(a["bone"], (sum(h["x"]) / 2, -BAND + 0.15, h["z"][0] + 0.09), (0.1, 0, a.rng.normal(0, 0.3)), 1.0, 0, 260, False, fine=0.6)
        else:
            shaft(a, 0.0, LAYER + 0.35, 1.1 if made == 1 else 2.0, 1.1 if made == 1 else 1.35, top, wide, LAYER)
        a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (wide, BAND, MORE))
        a.beside(floor=False)


# ---------------------------------------------------------------------------------------------- the ways through, and floors

def ways(k):
    a = k.piece("catacomb door")                                            # shored up with three logs on either side
    w, h = DOOR
    cliff(a, [{"x": (-w / 2, w / 2), "z": (0.0, h), "deep": 2 * BAND, "back": False}])
    q = kit.Piece(a.seed * 31)
    keep = a.pieces["hewn"]
    a.pieces["hewn"] = q
    cliff(a, [{"x": (-w / 2, w / 2), "z": (0.0, h)}])
    a.pieces["hewn"] = keep
    kc.merge(keep, q, math.pi)
    for s in (-1, 1):
        for x in (-1, 1):
            log(a, (x * (w / 2 + 0.02), s * (BAND + 0.08), 0), (x * (w / 2 - 0.04), s * (BAND + 0.06), h - 0.02), 0.105)
        log(a, (-w / 2 - 0.34, s * (BAND + 0.08), h + 0.06), (w / 2 + 0.36, s * (BAND + 0.08), h + 0.08), 0.12, 0.015)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (w / 2 + HALF) / 2, 0, 0), (HALF - w / 2, 2 * BAND, LAYER))
    a.hull.box("walls", "STONE", (0, 0, h - 0.05), (w, 2 * BAND, LAYER - h + 0.05), under=True)

    a = k.piece("catacomb gate")
    wide, spring, rise = kc.GATE
    cliff(a, [gap(wide, spring, rise)])
    kc.gateway(a)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, -BAND / 2, 0), (HALF - wide / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (wide, BAND, LAYER - 3.6), under=True)
    a.beside(((-2.6, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (2.6, 1.4, 5)))

    a = k.piece("catacomb parapet")                                         # stones piled up as high as one's belt
    for r in range(4):
        n = 7 - r % 2
        for i in range(n):
            x = -1.62 + 3.24 * (i + 0.5) / n + a.rng.normal(0, 0.02)
            a["rubble"].block((3.24 / n - 0.012, 0.36 - 0.03 * r, 0.232), (x, a.rng.normal(0, 0.012), 0.116 + 0.235 * r), 0.035, (a.rng.normal(0, 0.02), a.rng.normal(0, 0.015), a.rng.normal(0, 0.03)))
    a.hull.box("parapets", "STONE", (0, 0, 0), (3.36, 0.34, 0.95))
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))

    a = k.piece("catacomb grille")                                          # stakes across the way: one sees and shoots through, and does not get through
    n = 9
    for i in range(n):
        x = -1.55 + 3.1 * i / (n - 1)
        if i == 5:
            continue
        log(a, (x, 0, 0), (x + a.rng.normal(0, 0.04), a.rng.normal(0, 0.02), min(TOP + LOW * float(up(x / EDGE)) - 0.1, 4.6)), 0.052)
    for z in (0.75, 1.95, 3.0):
        log(a, (-1.75, 0.09, z), (1.75, 0.09, z + a.rng.normal(0, 0.04)), 0.06)
    for i in range(8):
        a.hull.box("iron", "WOOD", (-1.55 + 3.1 * i / 7, 0, 0), (0.09, 0.09, 4.2))
    for z in (0.70, 1.90, 2.95):
        a.hull.box("iron", "WOOD", (0, 0.05, z), (3.3, 0.08, 0.12), under=True)
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))


def floors(k):
    for name, sides in (("", ""), (" 1", "n"), (" 2", "ne"), (" 2 across", "ns"), (" 3", "wne"), (" 4", "nesw")):
        a = k.piece("catacomb floor" + name)
        kc.tile(a["cut"], -HALF, HALF, -HALF, HALF)
        kc.flat(a)
        kc.round_(a, sides)
    a = k.piece("catacomb floor grave")
    w, d = 0.46, 0.98
    kc.tile(a["cut"], -HALF, HALF, -HALF, HALF, 0.28, lambda x, y: abs(x) < w + 0.05 and abs(y) < d + 0.05)
    p = a["flag soil"]
    for s in (-1, 1):
        p.block((0.16, 2 * d + 0.36, 0.20), (s * (w + 0.10), 0, -0.086), 0.02, None, 0, 0.5)
        p.block((2 * w + 0.36, 0.16, 0.20), (0, s * (d + 0.10), -0.087), 0.02, None, 0, 0.5)
        p.block((0.10, 2 * d + 0.1, 1.3), (s * (w + 0.05), 0, -0.80), 0.01, None, 1, 0)
        p.block((2 * w + 0.1, 0.10, 1.3), (0, s * (d + 0.05), -0.80), 0.01, None, 1, 0)
    p.block((2 * w, 2 * d, 0.1), (0, 0, -1.42), 0.01, None, 1, 0)
    kc.flat(a)
    kc.round_(a, "")
    a.spot("grave", 0, 0, 0, (0, -1))
    a = k.piece("catacomb floor drain")                                     # where the water stands
    kc.tile(a["cut"], -HALF, HALF, -HALF, HALF)
    n = 22
    t = 2 * np.pi * np.arange(n) / n
    r = 1.05 * (1 + 0.22 * np.sin(2 * t + 0.6) + 0.10 * np.sin(5 * t))
    a["water"].add([(0.1, 0.0, 0.012)] + [(0.1 + 1.25 * math.cos(b) * q, math.sin(b) * q, 0.012) for b, q in zip(t, r)], [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)], 0, seed=0.0)
    kc.flat(a)
    kc.round_(a, "")
    a = k.piece("catacomb floor broken")                                    # what came down from above, and who lay in it
    kc.tile(a["cut"], -HALF, HALF, -HALF, HALF)
    for i in range(18):
        b, q = a.rng.uniform(0, 6.3), 1.5 * math.sqrt(a.rng.random())
        boulder(a["rubble"], (q * math.cos(b), q * math.sin(b), 0.02), a.rng.uniform(0.08, 0.26), a.rng)
    g.bones(a["bone"], (0.3, -0.4, 0.01), 0.7, 8)
    g.skull(a["bone"], (-0.5, 0.35, 0.09), (0.2, 0.3, 1.0), 1.0, 0, 360, False, fine=0.55)
    kc.flat(a)
    kc.round_(a, "")
