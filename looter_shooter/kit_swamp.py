"""What stands in a swamp: ways of planks on piles, a hut on stilts, boats, trees whose roots reach wide, reeds; and the bones of something
that was far larger than anything that lives there now.

The planks of its ways lie at height 0 of their pieces: the game puts them as high above the water as it wants them.
"""
import math

import numpy as np

import graves as g
import graveyard as gy
import kit
from kit import noise, rot, unit
from kit_things import cloth
from masonry import HALF, SPAN

WIDE = 1.70                                                                 # a way of planks


def pieces(k):
    ways(k)
    hut(k)
    boats(k)
    trees(k)
    plants(k)
    beasts(k)
    people(k)


# ------------------------------------------------------------------------------------------------------------ ways of planks

def pile(p, x, y, top, r=0.085, deep=2.2, lean=(0.0, 0.0), mat=0):
    """A post driven into the ground, its head worn round."""
    p.tube([(x - lean[0] * deep, y - lean[1] * deep, -deep), (x, y, 0.0), (x + lean[0] * top, y + lean[1] * top, top - 0.03), (x + lean[0] * top, y + lean[1] * top, top)], [r * 1.05, r, r * 0.97, r * 0.75], 8, mat)


def boards(p, rng, x0, x1, y0, y1, n, z=0.0, thick=0.05, gone=(), mat=0, wild=1.0):
    """Planks side by side along y, each lying across from x0 to x1."""
    for i in range(n):
        if i in gone:
            continue
        w = (y1 - y0) / n
        over = rng.normal(0, 0.05 * wild)
        p.block((x1 - x0 + rng.normal(0, 0.05 * wild), w - 0.020, thick), ((x0 + x1) / 2 + over * 0.5, y0 + (i + 0.5) * w, z - thick / 2 + rng.normal(0, 0.006 * wild)), 0.008, (rng.normal(0, 0.014 * wild), rng.normal(0, 0.010 * wild), rng.normal(0, 0.022 * wild)), mat)


def rope(p, a, b, sag=0.16, r=0.014, mat=0, n=9):
    t = np.linspace(0, 1, n)
    a, b = np.asarray(a, float), np.asarray(b, float)
    p.tube([a + (b - a) * u - [0, 0, sag * 4 * u * (1 - u)] for u in t], r, 5, mat, ends=False)


def ways(k):
    for name, gone in (("deck 1", ()), ("deck 2", ()), ("deck 3", (5,))):
        a = k.piece(name)
        p, rng = a["swamp"], a.rng
        boards(p, rng, -WIDE / 2, WIDE / 2, -HALF / 2 - 0.05, HALF / 2 + 0.05, 9, gone=gone, wild=1.0 if name != "deck 3" else 1.7)
        for s in (-1, 1):
            p.block((0.12, HALF + 0.12, 0.14), (s * 0.62, 0, -0.12), 0.012, None, 0)
            pile(p, s * 0.78, -0.45 + 0.3 * rng.random(), 0.16 if name != "deck 2" or s < 0 else 1.02, 0.08, lean=(rng.normal(0, 0.03), rng.normal(0, 0.03)))
        p.block((WIDE - 0.15, 0.12, 0.12), (0, -0.40, -0.24), 0.012, None, 0)
        if name == "deck 2":                                                                       # a rope to hold on to
            pile(p, 0.80, 0.86, 0.98, 0.065, 0.5)
            rope(a["leather"], (0.79, -HALF / 2 - 0.1, 0.80), (0.79, -0.35, 0.92), 0.05)
            rope(a["leather"], (0.79, -0.35, 0.92), (0.80, 0.86, 0.90), 0.12)
            a["leather"].turned([(0.09, -0.03), (0.10, 0.0), (0.09, 0.03)], (0.79, -0.35, 0.92), 8, 0)
        a.hull.box("planks", "WOOD", (0, 0, -0.16), (WIDE, HALF + 0.10, 0.16), under=True)
        a.beside(((-12, -12, -2.0), (12, 12, -0.5)), floor=False)
    a, f = k.piece("platform"), []                                                                 # where ways meet
    p, rng, w = a["swamp"], a.rng, SPAN + 0.20
    boards(p, rng, -w / 2, -0.01, -w / 2, w / 2, 17, wild=0.8)
    boards(p, rng, 0.01, w / 2, -w / 2, w / 2, 17, wild=0.8, gone=(11,))
    for x in (-1.75, 0.0, 1.75):
        p.block((0.14, w, 0.16), (x, 0, -0.13), 0.014, None, 0)
    for x in (-1, 1):
        for y in (-1, 1):
            pile(p, x * (w / 2 - 0.02), y * (w / 2 - 0.02), 1.0 if (x, y) != (1, 1) else 2.25, 0.10, lean=(rng.normal(0, 0.02), rng.normal(0, 0.02)))
        pile(p, x * (w / 2 - 0.02), 0, 0.2, 0.09)
    q = np.array([w / 2 - 0.48, w / 2 - 0.02, 1.62])
    p.block((0.70, 0.08, 0.08), (w / 2 - 0.30, w / 2 - 0.02, 2.06), 0.010, (0, 0.05, 0), 0)
    gy.lamp_house(a["iron glass wax"], q, f, 0, 1)
    a["iron glass wax"].tube([q + [0, 0, 0.27], q + [0, 0, 0.42]], 0.006, 5, 0)
    a.candles(f, 44.0, 0.05, "lantern")
    a.hull.box("planks", "WOOD", (0, 0, -0.18), (w, w, 0.18), under=True)
    for x in (-1, 1):
        for y in (-1, 1):
            a.hull.post("wood", "WOOD", (x * (w / 2 - 0.02), y * (w / 2 - 0.02), -1.6), 0.10, 2.6 if (x, y) != (1, 1) else 3.8, 6)
    a.beside(((-12, -12, -2.0), (12, 12, -0.5)), floor=False)


# -------------------------------------------------------------------------------------------------------------- who lived here

def hut(k):
    a, f = k.piece("hut"), []                                                                      # looks toward -y, over its porch; the steps come up from there
    p, rng, z0 = a["swamp"], a.rng, 1.12
    X, Y0, Y1, PORCH, HIGH = 2.15, -1.30, 2.20, -2.75, 2.25                                        # half as wide; the room from Y0 to Y1; the porch before it
    for x in (-X + 0.12, 0, X - 0.12):
        for y in (PORCH + 0.12, Y0, 0.6, Y1 - 0.10):
            if x == 0 and y == 0.6:
                continue
            pile(p, x, y, z0 - 0.16 + 0.05, 0.11, 2.0 + z0, (rng.normal(0, 0.015), rng.normal(0, 0.015)))
    for x in (-X + 0.12, 0, X - 0.12):
        p.block((0.14, Y1 - PORCH + 0.2, 0.17), (x, (Y1 + PORCH) / 2, z0 - 0.14), 0.014, None, 0)
    boards(p, rng, -X - 0.10, X + 0.10, PORCH - 0.05, Y1 + 0.05, 14, z0, 0.05, (2,), wild=0.7)
    # its walls, board by board; a door, two holes for windows
    def wall(p0, p1, holes=(), top=lambda s: HIGH, n=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = np.linalg.norm(p1 - p0)
        t = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        n = n or int(round(L / 0.39))
        for i in range(n):
            s = (i + 0.5) / n
            lows = [(0.0, top(s))]
            for u0, u1, h0, h1 in holes:
                if u0 < s * L < u1:
                    lows = [q for lo, hi in lows for q in ((lo, min(hi, h0)), (max(lo, h1), hi)) if q[1] - q[0] > 0.06]
            c = p0 + (p1 - p0) * s
            for lo, hi in lows:
                e = rng.normal(0, 0.03) if lo > 0 or hi < top(s) else rng.uniform(-0.10, 0.02)
                p.block((L / n - 0.012, 0.032, hi - lo), (c[0], c[1], z0 + (lo + hi) / 2 + e), 0.005, (rng.normal(0, 0.010), rng.normal(0, 0.012), t), 0)
    gable = lambda s: HIGH + 1.12 * (1 - abs(2 * s - 1))
    wall((-X, Y0), (-0.68, Y0), top=lambda s: gable(s * 0.342))
    wall((0.68, Y0), (X, Y0), top=lambda s: gable(0.658 + s * 0.342))
    wall((-0.68, Y0), (0.68, Y0), ((0, 1.4, -0.1, 2.0),), top=lambda s: gable(0.342 + s * 0.316))
    wall((-X, Y1), (X, Y1), ((2.6, 3.4, 0.95, 1.65),), top=gable)
    wall((-X, Y0), (-X, Y1), ((1.2, 2.1, 0.95, 1.70),))
    wall((X, Y0), (X, Y1), (), lambda s: HIGH if s < 0.62 else 1.25)                               # (some of it is gone)
    for x in (-X, X):
        for y in (Y0, Y1):
            p.block((0.13, 0.13, HIGH + 0.05), (x, y, z0 + HIGH / 2), 0.012, None, 0)
    for x, h in ((-X + 0.05, HIGH + 0.02), (X - 0.05, HIGH + 0.02)):
        p.block((0.12, 0.12, h), (x, PORCH + 0.08, z0 + h / 2), 0.012, (rng.normal(0, 0.02), rng.normal(0, 0.02), 0.1), 0)
    for y in (PORCH + 0.08, Y0, Y1):
        p.block((2 * X + 0.5, 0.11, 0.12), (0, y, z0 + HIGH + 0.02), 0.012, None, 0)
    # the roof: long boards from its ridge down over the eaves, moss hanging from them
    slope, L = math.atan2(1.12, X), math.hypot(1.12, X) + 0.55
    n, y0, y1 = 13, PORCH - 0.35, Y1 + 0.35
    for s in (-1, 1):
        for i in range(n):
            if (s, i) in ((1, 8), (1, 9), (-1, 4)):
                continue
            y = y0 + (i + 0.5) * (y1 - y0) / n
            c = np.array([s * (L / 2 * math.cos(slope) + 0.02), y, z0 + HIGH + 1.12 - L / 2 * math.sin(slope) + 0.09 + rng.normal(0, 0.010)])
            p.block((L + rng.normal(0, 0.06), (y1 - y0) / n + 0.02, 0.030), c, 0.006, (0, s * slope, rng.normal(0, 0.012)), 0)
    p.block((0.16, y1 - y0, 0.10), (0, (y0 + y1) / 2, z0 + HIGH + 1.12 + 0.10), 0.014, None, 0)
    m = a["strands"]
    for _ in range(38):
        s = rng.choice((-1, 1))
        strand(m, (s * (X + 0.50), rng.uniform(y0, y1), z0 + HIGH - 0.14), rng.uniform(0.25, 0.75), rng, 0.030, 3)
    # steps, a rail along the porch
    for i in range(5):
        p.block((1.45, 0.30, 0.05), (0, PORCH - 0.20 - 0.30 * i, z0 - 0.20 * (i + 1)), 0.010, (rng.normal(0, 0.015), rng.normal(0, 0.015), 0), 0)
    for s in (-1, 1):
        d = math.hypot(1.62, 1.12)
        p.block((0.06, d, 0.18), (s * 0.70, PORCH - 0.80, z0 / 2 - 0.06), 0.010, (math.atan2(1.12, 1.62), 0, 0), 0)
        x0, x1 = s * 0.80, s * (X - 0.05)
        p.block((abs(x1 - x0) + 0.1, 0.07, 0.08), ((x0 + x1) / 2, PORCH + 0.05, z0 + 0.92), 0.010, (0, rng.normal(0, 0.02), 0), 0)
        p.block((0.08, 0.08, 0.95), (x0, PORCH + 0.05, z0 + 0.47), 0.010, None, 0)
        p.block((0.07, abs(Y0 - PORCH), 0.08), (s * (X - 0.03), (Y0 + PORCH) / 2, z0 + 0.92), 0.010, (rng.normal(0, 0.02), 0, 0), 0)
        a.hull.box("rail", "WOOD", ((x0 + x1) / 2, PORCH + 0.05, z0), (abs(x1 - x0), 0.09, 0.96))
        a.hull.box("rail", "WOOD", (s * (X - 0.03), (Y0 + PORCH) / 2, z0), (0.09, abs(Y0 - PORCH), 0.96))
    # inside: a table with candles, a shelf, something that hangs from the beam
    wo = a["wood"]
    wo.block((1.25, 0.72, 0.05), (-1.10, 1.25, z0 + 0.78), 0.010, (0, 0, 0.12), 0)
    for x, y in ((-1.62, 0.98), (-0.60, 1.10), (-1.58, 1.52), (-0.62, 1.55)):
        wo.block((0.07, 0.07, 0.76), (x, y, z0 + 0.38), 0.008, None, 0)
    a.hull.box("table", "WOOD", (-1.29, 1.52, z0), (1.63, 1.29, 0.81))                       # (to the walls: nobody falls in behind it)
    g.candles(a["wax"], (-1.25, 1.25, z0 + 0.805), 6, 0.20, 0, f)
    a.candles(f, 26.0, 0.3)
    g.skull(a["bone"], (-0.80, 1.20, z0 + 0.90), (0, 0, 0.4), 1.0, 0, 500)
    lamp, f2 = np.array([1.35, PORCH + 0.10, z0 + 1.62]), []
    gy.lamp_house(a["iron glass wax"], lamp, f2, 0, 1)
    a["iron glass wax"].tube([lamp + [0, 0, 0.27], lamp + [0, 0, 0.62]], 0.006, 5, 0)
    a.candles(f2, 48.0, 0.05, "lantern")
    for x, y, L in ((0.9, -0.2, 0.7), (1.2, 0.9, 0.5), (0.5, 1.5, 0.6)):
        a["leather"].tube([(x, y, z0 + HIGH + 0.05), (x, y, z0 + HIGH - L)], 0.006, 4, 0, ends=False)
        g.bone(a["bone"], (x - 0.10, y, z0 + HIGH - L), (x + 0.12, y + 0.02, z0 + HIGH - L - 0.04), 0.016)
    a.hull.box("floor", "WOOD", (0, (PORCH + Y1) / 2, z0 - 0.22), (2 * X + 0.2, Y1 - PORCH + 0.1, 0.22), under=True)
    for x in (-X + 0.12, X - 0.12):
        for y in (PORCH + 0.12, Y0, Y1 - 0.1):
            a.hull.post("wood", "WOOD", (x, y, -1.6), 0.11, 1.6 + z0 - 0.2, 6)
    a.hull.prism("steps", "WOOD", [(-0.72, PORCH - 1.66), (0.72, PORCH - 1.66), (0.72, PORCH), (-0.72, PORCH)], -0.8, np.array([0.0, 0.0, z0, z0]))
    W = lambda x, y, w, d, h=HIGH, z=0.0: a.hull.box("walls", "WOOD", (x, y, z0 + z), (w, d, h))
    W(-(X + 0.68) / 2, Y0, X - 0.68, 0.10)
    W((X + 0.68) / 2, Y0, X - 0.68, 0.10)
    a.hull.box("walls", "WOOD", (0, Y0, z0 + 2.0), (1.36, 0.10, 0.9), under=True)
    W(0, Y1, 2 * X, 0.10)
    W(-X, (Y0 + Y1) / 2, 0.10, Y1 - Y0)
    W(X, Y0 + (Y1 - Y0) * 0.31, 0.10, (Y1 - Y0) * 0.62)
    W(X, Y0 + (Y1 - Y0) * 0.81, 0.10, (Y1 - Y0) * 0.38, 1.25)
    e = X + 0.45
    drop = 1.12 * (0.45 / X)
    for s in (-1, 1):
        a.hull.prism("roof", "WOOD", [(0, y0), (s * e, y0), (s * e, y1), (0, y1)][::s], z0 + HIGH - drop - 0.02, np.array([z0 + HIGH + 1.18, z0 + HIGH - drop + 0.10, z0 + HIGH - drop + 0.10, z0 + HIGH + 1.18][::s]), under=True)
    a.beside(((-3, -4, -2), (3, 3, -0.6)), floor=False)

    a = k.piece("hut fallen")                                                                      # the roof of another one, on what is left of its piles
    p, rng = a["swamp"], a.rng
    slope, L, y0, y1, n = 0.52, 2.9, -2.4, 2.4, 13
    R = rot(0.14, 0.10, 0)
    for s in (-1, 1):
        for i in range(n):
            if (s, i) in ((1, 2), (1, 3), (-1, 8), (1, 9)):
                continue
            c = np.array([s * L / 2 * math.cos(slope), y0 + (i + 0.5) * (y1 - y0) / n, 1.62 - L / 2 * math.sin(slope) + rng.normal(0, 0.015)])
            p.block((L + rng.normal(0, 0.12), (y1 - y0) / n + 0.02, 0.032), R @ c, 0.006, R @ rot(0, s * slope, rng.normal(0, 0.03)), 0)
    p.block((0.16, y1 - y0 + 0.1, 0.11), R @ np.array([0, 0, 1.66]), 0.014, R, 0)
    for x, y, h in ((-2.4, -2.1, 1.0), (2.3, -2.3, 1.5), (-2.3, 2.2, 0.7), (2.5, 1.9, 1.2), (0.2, 2.8, 0.9)):
        pile(p, x, y, h, 0.11, 1.6, (rng.normal(0, 0.06), rng.normal(0, 0.06)))
        a.hull.post("wood", "WOOD", (x, y, -0.8), 0.12, 0.8 + h, 6)
    for _ in range(7):
        p.block((rng.uniform(1.0, 2.2), 0.26, 0.035), (rng.uniform(-2.6, 2.6), rng.uniform(-3.0, -2.2), rng.uniform(0.0, 0.10)), 0.006, (rng.normal(0, 0.06), rng.normal(0, 0.06), rng.uniform(0, 3)), 0)
    for _ in range(16):
        s = rng.choice((-1, 1))
        strand(a["strands"], R @ np.array([s * 1.6, rng.uniform(y0, y1), 0.70]), rng.uniform(0.2, 0.5), rng)
    for s in (-1, 1):
        a.hull.prism("roof", "WOOD", [(0, y0), (s * 2.45, y0), (s * 2.45, y1), (0, y1)][::s], -0.5, np.array([1.62, 0.22, 0.22, 1.62][::s]) + 0.12)
    a.beside()
    a = k.piece("rack")                                                                            # for nets, once
    p, rng = a["swamp"], a.rng
    for s in (-1, 1):
        pile(p, s * 1.35, 0, 2.05, 0.06, 1.2, (s * 0.03, 0.02))
        a.hull.post("wood", "WOOD", (s * 1.35, 0, -0.6), 0.08, 2.6, 6)
    p.tube([(-1.60, 0.03, 1.94), (0, 0.03, 1.86), (1.62, 0.03, 1.96)], 0.035, 7, 0)
    for i in range(9):
        x = -1.15 + i * 0.29
        strand(a["leather"], (x, 0.03, 1.88), rng.uniform(0.6, 1.4), rng, 0.05)
    a.beside()


def strand(p, at, long, rng, wide=0.055, n=4):
    """Something that hangs in a strip and frays: seen from both sides."""
    at, t = np.asarray(at, float), rng.uniform(0, math.pi)
    d = np.array([math.cos(t), math.sin(t), 0]) * wide
    V, off = [], np.zeros(3)
    for i in range(n + 1):
        u = i / n
        off = off + [rng.normal(0, 0.018), rng.normal(0, 0.018), 0]
        w = d * (1.0 - 0.80 * u ** 1.4)
        V += [at + off - w - [0, 0, long * u], at + off + w - [0, 0, long * u]]
    F = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)]
    s = rng.random()
    p.add(V, F, 0, seed=s)
    p.add(V, [f[::-1] for f in F], 0, seed=s)


# --------------------------------------------------------------------------------------------------------------------- boats

def shell(p, length=3.5, wide=0.66, deep=0.46, thick=0.035, mat=0):
    """An open boat along y, its keel at z = 0."""
    n, m = 13, 6
    out, inn = [], []
    for i in range(n):
        t = -1 + 2 * i / (n - 1)
        w = wide * (1 - abs(t) ** 2.6) ** 0.75 if abs(t) < 1 else 0.0
        w, lift = max(w, 0.035), 0.20 * abs(t) ** 3
        for j in range(-m, m + 1):
            u = j / m
            q = math.copysign(abs(u) ** 0.75, u)
            z = deep * (abs(u) ** 2.4) * (1 + 0.35 * abs(t) ** 2) + lift
            out.append((q * w, t * length / 2, z))
            inn.append((q * max(w - thick, 0.01), t * (length / 2 - thick), z + (thick if abs(j) < m else 0)))
    k = 2 * m + 1
    V, F = np.array(out + inn), []
    for i in range(n - 1):
        for j in range(k - 1):
            q = (i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j)
            F.append(q[::-1])
            F.append(tuple(v + n * k for v in q))
    for i in range(n - 1):
        for j, flip in ((0, False), (k - 1, True)):
            q = (i * k + j, (i + 1) * k + j, (i + 1) * k + j + n * k, i * k + j + n * k)
            F.append(q[::-1] if flip else q)
    p.add(V, F, mat, seed=0.4)
    for s in (0, k - 1):                                                                           # what one holds on to
        p.tube([np.array(out[i * k + s]) + [0, 0, 0.012] for i in range(n)], 0.028, 5, mat)


def boats(k):
    a = k.piece("boat")                                                                            # drawn up, or in shallow water
    p, rng = a["swamp"], a.rng
    shell(p)
    for y, w in ((-0.85, 1.05), (0.15, 1.24), (1.05, 0.95)):
        p.block((w, 0.24, 0.032), (0, y, 0.34), 0.008, None, 0)
    for s in (-1, 1):
        q0, q1 = np.array([s * 0.30, -1.35, 0.42]), np.array([s * 0.42, 1.05, 0.44])
        a["wood"].tube([q0, q1], 0.019, 6, 0)
        a["wood"].block((0.11, 0.50, 0.018), q0 + [0, -0.22, 0], 0.006, (0, 0.1, 0.05 * s), 0)
    a["leather"].turned([(0.0, 0.0), (0.24, 0.0), (0.26, 0.05), (0.20, 0.09), (0.12, 0.07), (0.0, 0.07)], (0.02, 1.25, 0.24), 12, 0)
    a.hull.prism("boat", "WOOD", [(-0.62, -0.9), (0, -1.72), (0.62, -0.9), (0.62, 0.9), (0, 1.72), (-0.62, 0.9)], -0.1, 0.50)
    a.beside()
    a = k.piece("boat sunk")                                                                       # its bow out of the water, nothing else
    p = a["swamp"]
    q = kit.Piece(3)
    shell(q)
    R = rot(0.42, 0.22, 0)
    for V, N in zip(q.V, q.N):
        V[:] = V @ R.T + [0, 0.1, -0.18]
        N[:] = N @ R.T
    from kit_crypt import merge
    merge(p, q)
    a.hull.prism("boat", "WOOD", [(-0.55, 0.0), (0.55, 0.0), (0.15, 1.75), (-0.15, 1.75)], -0.5, np.array([0.30, 0.30, 0.98, 0.98]))
    a.beside()
    a, f = k.piece("raft"), []                                                                     # somebody is to be taken away on it
    p, rng = a["swamp"], a.rng
    for i in range(7):
        x = -0.78 + i * 0.26
        p.tube([(x, -1.45 + rng.normal(0, 0.10), 0.0), (x + rng.normal(0, 0.01), 0, 0.01), (x, 1.45 + rng.normal(0, 0.10), 0.0)], 0.125, 8, 0)
    for y in (-0.95, 0.95):
        p.block((1.80, 0.12, 0.07), (0, y, 0.15), 0.010, (0, 0, rng.normal(0, 0.02)), 0)
    g.coffin(a["wood iron"], (0, 0.0, 0.19), (0, 0, 0.03), 0.98, True, 0, 1)
    for x, y in ((-0.72, -1.15), (0.70, 1.10)):
        g.candles(a["wax"], (x, y, 0.10), 4, 0.12, 0, f)
    a.candles(f, 26.0, 0.2)
    a.hull.box("raft", "WOOD", (0, 0, -0.4), (1.85, 2.9, 0.54))
    a.hull.box("coffins", "WOOD", (0, 0, 0.1), (0.72, 2.0, 0.50))
    a.beside()


# --------------------------------------------------------------------------------------------------------------------- trees

def trees(k):
    for i, (high, r, seed, hold) in enumerate(((11.5, 0.42, 3, 7), (9.6, 0.36, 8, 6), (10.4, 0.40, 14, 8))):
        a = k.piece(f"swamp tree {i + 1}")
        great(a, high, r, seed, hold, props=i == 2)
        a.beside()
    a = k.piece("knees")                                                                           # what those trees send up out of the water round them
    p, rng = a["tree"], a.rng
    for i in range(9):
        t, d, h = rng.uniform(0, 6.283), 0.9 * math.sqrt(rng.random()), rng.uniform(0.25, 0.85)
        x, y = math.cos(t) * d, math.sin(t) * d
        p.tube([(x, y, -0.5), (x, y, 0.0), (x + rng.normal(0, 0.03), y + rng.normal(0, 0.03), h * 0.7), (x + rng.normal(0, 0.05), y + rng.normal(0, 0.05), h)], [0.14, 0.11, 0.07, 0.035], 6, 0)
    a.hull.post("trees", "WOOD", (0, 0, -0.4), 0.55, 0.75, 6)
    a.beside()
    a = k.piece("log")                                                                             # an old trunk, moss all over it
    p, rng = a["tree"], a.rng
    p.tube([(-2.6, 0.10, 0.22), (-1.2, 0.0, 0.26), (0.3, -0.06, 0.26), (1.6, 0.04, 0.24), (2.7, 0.10, 0.18)], [0.46, 0.44, 0.42, 0.38, 0.33], 14, 0)
    for x, t, L in ((-1.6, 0.6, 0.9), (0.6, -0.5, 0.7), (1.7, 0.9, 0.8)):
        g.root(p, (x, 0.02, 0.45), (0.3, math.sin(t), 0.8), L, 0.07, 0, -0.1, 0.3, 1)
    for _ in range(12):
        x, s = rng.uniform(-2.4, 2.4), rng.choice((-1, 1))
        strand(a["strands"], (x, s * 0.40, 0.42), rng.uniform(0.12, 0.35), rng, 0.05, 2)
    a.hull.box("trees", "WOOD", (0, 0.02, -0.4), (5.2, 0.74, 1.04))
    a.beside()


def great(a, high, r, seed, hold, props=False):
    """A tree of the swamp: its foot spreads into buttresses (or stands on roots like legs), its branches reach out flat, moss hangs from all of them."""
    p, rng = a["tree"], np.random.default_rng(seed)
    n, lift = 20, 1.25 if props else 0.0
    bend = lambda z: np.array([0.35 * math.sin(z * 0.33 + seed), 0.30 * math.sin(z * 0.27 + 2 * seed), 0]) * min(1, z / 3)
    zs = np.array([-0.7, -0.1, 0.25, 0.7, 1.3, 2.1, 3.2, 4.6, 6.2, 7.6]) * (high * 0.68 / 7.6)
    zs = np.concatenate([zs[:7], zs[7:]]) if not props else np.linspace(lift - 0.25, high * 0.68, 9)
    ph = rng.uniform(0, 6.283)
    rings = []
    for z in zs:
        t = np.arange(n) * 2 * math.pi / n
        body = r * (1.08 - 0.42 * max(0, z) / (high * 0.68))
        if props:
            out = body * (1 + 0.55 * math.exp(-max(0, z - lift) * 1.6)) * (0.75 if z < lift else 1)
            rad = out * (1 + 0.10 * np.cos(hold * t + ph))
        else:
            flare = 1.05 * math.exp(-max(0, z) * 1.25)
            rad = body * (1 + 0.07 * np.cos(hold * t + ph)) + flare * np.abs(np.cos(hold * t / 2 + ph)) ** 2.2 * 0.95
        c = bend(z)
        rings.append(np.stack([c[0] + np.cos(t) * rad, c[1] + np.sin(t) * rad, np.full(n, z)], 1))
    p.loft(rings, 0, seed=0.3)
    if props:                                                                                      # it stands on its roots, as if it were about to walk off
        for j in range(hold):
            t = ph + 2 * math.pi * j / hold + rng.normal(0, 0.10)
            d, out = np.array([math.cos(t), math.sin(t), 0]), rng.uniform(1.25, 1.9)
            p.tube([bend(lift) + d * 0.10 + [0, 0, lift + 0.55], bend(lift) + d * 0.34 + [0, 0, lift + 0.18], d * out * 0.55 + [0, 0, lift * 0.80], d * out * 0.90 + [0, 0, 0.32], d * out + [0, 0, -0.55]], [0.17, 0.16, 0.12, 0.10, 0.08], 7, 0)
        a.hull.post("trees", "WOOD", (0, 0, -0.6), 0.95, 1.9, 8)
        a.hull.post("trees", "WOOD", (0, 0, 1.2), r * 1.2, 3.4, 8)
    else:
        a.hull.post("trees", "WOOD", (0, 0, -0.6), 1.00, 1.25, 8)
        a.hull.post("trees", "WOOD", (0, 0, 0.5), r * 1.35, 3.8, 8)
    tips = []

    def limb(at, d, L, thick, level):
        m = [7, 5, 4][level]
        P, R = [at], [thick]
        for i in range(m):
            d = unit(d + rng.normal(0, 0.20, 3) + [0, 0, -0.05 if level == 0 else -0.02])
            P.append(P[-1] + d * L / m)
            R.append(thick * (1 - 0.85 * (i + 1) / m))
        p.tube(P, R, [8, 5, 3][level], 0)
        tips.extend(P[2:])
        if level < 2:
            for _ in range([3, 2][level]):
                i = int(rng.integers(2, m + 1))
                side = unit(np.cross(d, rng.normal(size=3)))
                limb(P[i], unit(d * 0.7 + side * 0.8 + [0, 0, 0.12]), L * rng.uniform(0.45, 0.65), max(R[i] * 0.75, 0.018), level + 1)
    top = zs[-1]
    for j in range(8):
        z = top * rng.uniform(0.58, 1.0) if j else top
        t = ph + j * 2.4 + rng.normal(0, 0.3)
        limb(bend(z) + [0, 0, z], unit(np.array([math.cos(t), math.sin(t), rng.uniform(0.15, 0.55) if j else 1.5])), high * rng.uniform(0.26, 0.40), r * rng.uniform(0.34, 0.46) if j else r * 0.62, 0)
    m = a["strands"]
    for i in rng.choice(len(tips), min(len(tips), 46), replace=False):
        for _ in range(3):
            strand(m, tips[i] + [rng.normal(0, 0.05), rng.normal(0, 0.05), 0], rng.uniform(0.35, 1.9), rng, rng.uniform(0.022, 0.045), 3)


def plants(k):
    for i, (n, tall, wide, heads) in enumerate(((26, 1.65, 0.62, 5), (19, 1.15, 0.80, 0))):
        a = k.piece(f"reeds {i + 1}")
        p, rng = a["reed bark"], a.rng
        for _ in range(n):
            t, d = rng.uniform(0, 6.283), wide * math.sqrt(rng.random())
            o = np.array([math.cos(t) * d, math.sin(t) * d, -0.25])
            u, h = rng.uniform(0, 6.283), tall * rng.uniform(0.65, 1.1)
            out, s = np.array([math.cos(u), math.sin(u), 0]), np.array([-math.sin(u), math.cos(u), 0]) * 0.016
            b = rng.uniform(0.10, 0.42) * h
            q = [o, o + out * b * 0.18 + [0, 0, (h + 0.25) * 0.55], o + out * b + [0, 0, (h + 0.25) * 0.97]]
            V = np.array([q[0] - s, q[0] + s, q[1] + s * 0.9, q[1] - s * 0.9, q[2]])
            shade = rng.random()
            p.add(V, [(0, 1, 2, 3), (3, 2, 4)], 0, seed=shade)
            p.add(V, [(3, 2, 1, 0), (4, 2, 3)], 0, seed=shade)
        for _ in range(heads):
            t, d = rng.uniform(0, 6.283), wide * 0.7 * math.sqrt(rng.random())
            o, h = np.array([math.cos(t) * d, math.sin(t) * d, -0.2]), tall * rng.uniform(1.0, 1.25)
            e = o + [rng.normal(0, 0.10), rng.normal(0, 0.10), h]
            p.tube([o, e], 0.007, 3, 0, ends=False)
            p.tube([e - [0, 0, 0.02], e + [0, 0, 0.02], e + [0, 0, 0.17], e + [0, 0, 0.20]], [0.008, 0.024, 0.024, 0.005], 6, 1)
        a.beside()
    a = k.piece("lilies")                                                                          # on the water, which is at 0
    p, rng = a["lily"], a.rng
    for _ in range(15):
        t, d, r = rng.uniform(0, 6.283), 1.1 * math.sqrt(rng.random()), rng.uniform(0.09, 0.21)
        c, u = np.array([math.cos(t) * d, math.sin(t) * d, 0.012 + rng.uniform(0, 0.006)]), rng.uniform(0, 6.283)
        b = np.linspace(0.22, 2 * math.pi - 0.22, 9) + u
        V = np.array([c] + [c + [math.cos(x) * r, math.sin(x) * r, 0.004 * math.sin(3 * x)] for x in b])
        p.add(V, [(0, i, i + 1) for i in range(1, 9)], 0, N=np.tile([0, 0, 1.0], (10, 1)), seed=rng.random())
    a.beside()


# ---------------------------------------------------------------------------------------------- something died here, long ago

def beasts(k):
    a = k.piece("great rib")                                                                       # one bone of its back, and the two ribs on it: they go up and close over one's head
    p, rng = a["bone"], a.rng

    def back(P):
        d = kit.d_limb(P, (0, -0.42, 0.05), (0, 0.42, 0.05), 0.34, 0.34)
        d = kit.join(d, kit.d_box(P, (0, 0.05, 0.42), (0.07, 0.24, 0.30), 0.06), 0.10)
        Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
        d = kit.join(d, kit.d_limb(Q, (0.2, 0.0, 0.12), (0.62, 0.06, 0.20), 0.15, 0.10), 0.10)
        d = kit.cut(d, kit.d_ball(Q, (0, 0.62, 0.05), (0.22, 0.16, 0.22)), 0.06)
        return d + 0.018 * noise(P, 3.0, 3, 5)
    V, F = kit.carve(back, (-0.85, -0.9, -0.45), (0.85, 0.9, 0.85), 0.05, 620)
    p.add(V, F, 0)
    for s in (-1, 1):
        t = np.linspace(0, 1, 11)
        way = np.stack([s * (0.42 + 1.62 * np.sin(np.pi * (0.10 + 0.72 * t)) - 0.55 * t ** 3), 0.05 + 0.24 * t - 0.10 * s * t, 0.10 + 4.15 * t ** 0.92 - 0.65 * t ** 4], 1)
        p.tube(way, 0.17 * (1 - 0.62 * t ** 1.6) * (1 + 0.05 * np.sin(t * 9 + s)), 9, 0)
        for i in range(0, 10, 2):
            u, v = way[i], way[min(10, i + 2)]
            c, L = (u + v) / 2, v - u
            a.hull.box("bones", "STONE", (c[0], c[1], min(u[2], v[2]) - 0.1), (abs(L[0]) + 0.26, 0.34, abs(L[2]) + 0.2), under=u[2] > 1.0)
    a.hull.box("bones", "STONE", (0, 0, -0.4), (0.86, 1.05, 0.85))
    a.beside()

    a = k.piece("great skull")                                                                     # it looks toward -y, its lower jaw deep in the mud

    def head(P):
        X, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        Q = np.stack([X, y, z], 1)
        d = kit.d_ball(P, (0, 0.95, 1.10), (0.92, 1.15, 0.86))
        d = kit.join(d, kit.d_limb(Q, (0.18, 0.3, 0.95), (0.16, -1.75, 0.62), 0.56, 0.34), 0.28)   # its snout
        d = kit.join(d, kit.d_limb(Q, (0.30, -0.15, 1.42), (0.66, 0.55, 1.52), 0.17, 0.20), 0.14)  # brows
        d = kit.join(d, kit.d_limb(Q, (0.50, -0.35, 0.72), (1.02, 0.85, 0.72), 0.16, 0.18), 0.12)  # cheekbones
        d = kit.join(d, kit.d_limb(P, (0, 1.2, 1.75), (0, 2.0, 1.95), 0.16, 0.10), 0.22)           # a crest at the back
        d = kit.cut(d, kit.d_ball(Q, (0.74, 0.08, 1.14), (0.36, 0.34, 0.26)), 0.08)                # eyes
        d = kit.cut(d, kit.d_ball(Q, (0.98, 1.05, 1.02), (0.30, 0.50, 0.42)), 0.12)
        d = kit.cut(d, kit.d_ball(Q, (0.15, -1.80, 0.86), (0.11, 0.30, 0.15)), 0.05)               # nostrils
        for i in range(8):
            yy = -1.85 + i * 0.24
            x = 0.20 + 0.36 * (i / 7) ** 0.8
            d = kit.join(d, kit.d_limb(Q, (x, yy, 0.44), (x + 0.02, yy - 0.02, 0.14 - 0.12 * (i in (1, 2))), 0.075, 0.022), 0.03)
        d = np.minimum(d, kit.d_limb(Q, (0.14, -1.55, -0.10), (0.78, 0.95, 0.12), 0.15, 0.20))     # the lower jaw
        crack = np.abs(P @ unit((0.7, 0.2, 0.5)) - 0.95 + 0.10 * noise(P, 2.2, 2, 3)) - 0.010
        return kit.cut(d, crack, 0.01) + 0.018 * noise(P, 3.2, 3, 8)
    V, F = kit.carve(head, (-1.35, -2.35, -0.45), (1.35, 2.30, 2.25), 0.048, 5200)
    turn = rot(0.10, 0.12, 0)
    p = a["bone"]
    p.add(V, F, 0, (0, 0, 0.05), turn)
    for s in (-1, 1):                                                                              # horns that sweep back
        t = np.linspace(0, 1, 9)
        way = np.stack([s * (0.62 + 1.05 * np.sin(t * 2.0)), 1.05 + 1.5 * t ** 1.3, 1.62 + 0.95 * np.sin(t * 2.6)], 1) @ turn.T
        p.tube(way, 0.19 * (1 - 0.86 * t ** 1.2) * (1 + 0.05 * np.sin(t * 34)), 9, 0)
    a.hull.box("bones", "STONE", (0.05, 0.95, -0.4), (1.75, 1.9, 2.25))
    a.hull.box("bones", "STONE", (0, -1.0, -0.4), (1.0, 2.0, 1.55))
    a.beside()

    for i, seed in enumerate((5, 11)):                                                             # whoever put these up meant them for others to see
        a, f = k.piece(f"idol {i + 1}"), []
        p, rng = a["swamp"], np.random.default_rng(seed)
        pile(p, 0, 0, 2.55 if i == 0 else 2.1, 0.075, 1.2, (0.02, 0.03))
        p.block((1.45, 0.08, 0.10), (0.04, 0.05, 2.02 if i == 0 else 1.66), 0.012, (0.02, 0.06, 0.05), 0)
        top = np.array([0.05, 0.02, 2.62 if i == 0 else 2.18])
        g.skull(a["bone"], top, (0.1, 0.05, 0.1), 1.25, 0, 700)
        if i == 0:                                                                                 # antlers
            for s in (-1, 1):
                g.root(a["bone"], top + [s * 0.05, 0.02, 0.08], (s * 0.9, 0.1, 0.8), 0.95, 0.026, 0, -0.35, 0.35, 2)
        for j in range(9):
            x = -0.62 + j * 0.155
            strand(a["linen"] if j % 3 else a["leather"], (x + 0.04, 0.05, (2.00 if i == 0 else 1.64) - 0.03 * x), rng.uniform(0.35, 1.15), rng, 0.05)
        for x, L in ((-0.52, 0.55), (0.50, 0.42), (0.28, 0.70)):
            z = 2.0 if i == 0 else 1.64
            a["leather"].tube([(x, 0.05, z), (x, 0.05, z - L)], 0.005, 4, 0, ends=False)
            g.bone(a["bone"], (x - 0.02, 0.05, z - L), (x + 0.02, 0.03, z - L - 0.30), 0.016)
        g.candles(a["wax"], (0.1, -0.42, 0.0), 5, 0.22, 0, f)
        a.candles(f, 15.0, 0.2)
        a.hull.post("wood", "WOOD", (0, 0, -0.5), 0.10, 3.0, 6)
        a.beside()


# --------------------------------------------------------------------------------------------------- what people left there

def people(k):
    for i, (n, high, gone) in enumerate(((15, 2.95, ()), (15, 2.75, (4,)), (14, 2.3, (6, 7, 8)))):  # a wall of stakes, SPAN long: the way it looks is -y
        a = k.piece(f"palisade {i + 1}")
        p, rng = a["swamp"], a.rng
        for j in range(n):
            if j in gone:
                continue
            x, h, r = -HALF + (j + 0.5) * SPAN / n, high * rng.uniform(0.90, 1.08), SPAN / n / 2 * rng.uniform(0.92, 1.06)
            if gone and min(abs(j - q) for q in gone) == 1 and i == 2:
                h *= 0.62
            p.turned([(r * 1.02, -1.5), (r, 0.0), (r * 0.94, h - 0.40), (r * 0.50, h - 0.12), (0.012, h)], (x, rng.normal(0, 0.02), 0), 8, 0, (rng.normal(0, 0.014), rng.normal(0, 0.014), 0), spin=rng.uniform(0, 1))
        for z in (0.75, 1.85):
            p.tube([(-HALF, 0.17, z + rng.normal(0, 0.04)), (0, 0.18, z), (HALF, 0.17, z + rng.normal(0, 0.04))], 0.055, 6, 0)
        a.hull.box("palisade", "WOOD", (0, 0.03, -1.0), (SPAN, 0.34, 1.0 + high * (0.9 if i < 2 else 0.6)))
        a.beside(((-HALF - 4, -0.15, -2), (-HALF, 0.15, 2.6)), ((HALF, -0.15, -2), (HALF + 4, 0.15, 2.6)))
    a = k.piece("palisade post")
    p, rng = a["swamp"], a.rng
    p.turned([(0.26, -1.6), (0.24, 0.0), (0.215, 3.05), (0.12, 3.40), (0.02, 3.55)], (0, 0, 0), 10, 0, spin=0.2)
    for z in (0.75, 1.85, 2.75):
        a["leather"].turned([(0.23, -0.10), (0.255, -0.06), (0.255, 0.06), (0.23, 0.10)], (0, 0, z), 10, 0)
    a.hull.post("palisade", "WOOD", (0, 0, -1.0), 0.24, 4.3, 7)
    a.beside()
    for i, (kind, wide, high, turn) in enumerate((("round", 0.62, 1.05, (0.35, 0.10, 0.0)), ("point", 0.56, 1.15, (-0.20, 0.24, 0.0)), ("shouldered", 0.66, 1.00, (0.12, -0.38, 0.0)))):
        a = k.piece(f"drowned stone {i + 1}")                                                      # it leans, and goes down a little every year
        g.headstone(a["grave"], (0, 0, -0.20), kind, (wide, 0.15, high), turn)
        a.hull.box("headstones", "STONE", (0, 0, -0.5), (wide, 0.30, 0.42 + high))
        a.beside()
    a = k.piece("effigy")                                                                          # straw and rags on a cross of wood, and a skull for a face
    p, rng = a["swamp"], a.rng
    pile(p, 0, 0.05, 1.95, 0.06, 1.1, (0.0, 0.03))
    p.block((1.55, 0.07, 0.08), (0, 0.02, 1.52), 0.010, (0, 0.09, 0), 0)
    q = [np.array([0, 0, z]) for z in (0.42, 0.75, 1.15, 1.50, 1.68)]
    rings = []
    for z, r in ((0.42, 0.40), (0.80, 0.33), (1.20, 0.25), (1.52, 0.27), (1.72, 0.09)):
        t = np.arange(16) * 2 * math.pi / 16
        w = r * (1 + 0.12 * np.sin(5 * t + z * 4) + 0.05 * rng.normal(size=16))
        rings.append(np.stack([np.cos(t) * w, np.sin(t) * w * 0.72, np.full(16, z) + (0.10 * np.sin(3 * t) if z < 0.5 else 0)], 1))
    a["linen"].loft(rings, 0, seed=0.1)
    for s in (-1, 1):
        for j in range(5):
            strand(a["linen"], (s * (0.30 + 0.10 * j), 0.0, 1.50 - 0.09 * s * (0.3 + 0.1 * j)), rng.uniform(0.35, 0.75), rng, 0.08)
    g.skull(a["bone"], (0, -0.06, 1.90), (0.25, 0.12, 0.15), 1.1, 0, 700)
    a["leather"].turned([(0.42, 0.0), (0.40, 0.02), (0.16, 0.05), (0.13, 0.20), (0.02, 0.26)], (0, 0.02, 1.98), 12, 0, (0.12, 0.10, 0))
    a.hull.post("wood", "WOOD", (0, 0, -0.4), 0.26, 2.4, 7)
    a.beside()
