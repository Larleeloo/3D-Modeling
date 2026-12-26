"""The pieces of flooded tombs: the same that a crypt has (kit_crypt.py), so that every plan can be built of these as well, and a few more for what
stands in water (masonry.py says how they fit).

Thin old bricks with courses of stone between them, round arches on round columns, brick vaults. Half of the floor lies under dark water: whoever
plans the room says which cells do, and sets a quay along every edge of that and a plinth under every column in it.
"""
import math

import numpy as np

import graves as g
import kit
import kit_chapel as ch
import kit_crypt as kc
from masonry import BAND, COURSE, EDGE, HALF, HIGH, LAYER, LOW, MORE, Recut, SPAN, TOP, WALL

ROUND = 1.66                                                              # half as wide as an arch between two columns is; and so high it rises
FAR = 2 * HALF - BAND - 0.14                                              # ... and one over two cells
SOFFIT = [(-0.33, 0.34), (-0.33, 0.035), (-0.295, 0.0), (0.295, 0.0), (0.33, 0.035), (0.33, 0.34)]
RING = [(-0.006, 0.12), (-0.006, -0.032), (0.012, -0.05), (0.262, -0.05), (0.28, -0.032), (0.28, 0.12)]                          # the stones round a hole in a wall
OLD = {"stone": "band", "carved": "band", "rubble": "band", "floor": "wetfloor", "flag": "band"}                                 # what a crypt's stones are here
CEILING = LAYER + MORE
WATER, DEEP, SHALLOW = -0.12, -0.42, -0.22                                # how high the water stands; the floor under it where it is deep, and where not
KERB, PLINTH = 0.47, 1.24                                                 # how wide a quay is from its line on; how wide the foot of a column in water


def pieces(k):
    pillars(k)
    ceilings(k)
    arches(k)
    walls(k)
    niches(k)
    wides(k)
    uppers(k)
    ways(k)
    kc.floors(k, "cistern", OLD)
    waters(k)


# ------------------------------------------------------------------------------------------------------------ brickwork

def hole(x, wide, low, spring, n=13):
    """A round-headed hole: its middle, how wide, where it begins, where its arch begins."""
    return ch.arched(x, wide, low, spring, wide / 2, n)


def band(p, z, wide=SPAN, high=0.17, gaps=(), y=-BAND, out=0.018):
    """A course of stone in the bricks, but not across these: (from, to)."""
    runs, x = [], -wide / 2
    for a, b in sorted(gaps):
        runs.append((x, a))
        x = b
    for a, b in runs + [(x, wide / 2)]:
        if b - a < 0.08:
            continue
        n = max(1, round((b - a) / 0.70))
        cuts = np.linspace(a, b, n + 1)
        cuts[1:-1] += p.rng.uniform(-0.10, 0.10, n - 1)
        for u, v in zip(cuts[:-1], cuts[1:]):
            p.block((v - u - 0.006, 0.12, high), ((u + v) / 2, y - out + 0.06 + p.rng.uniform(-0.004, 0.004), z + high / 2), 0.012)


BANDS = (1.40, 2.63, 3.86)


def bricks(a, holes=(), wide=SPAN, low=0.0, high=LAYER, foot=2, bands=BANDS, gaps=()):
    """A brick wall. foot: how many courses of large stones it stands on; gaps: where those do not go; bands: where courses of stone run, but not over a hole."""
    ch.plane(a["brick"], -wide / 2, wide / 2, low, high, holes=holes)
    p = a["band"]
    if foot:
        kit.wall(p, wide, foot * COURSE, (-wide / 2, -BAND - 0.045, 0), None, COURSE, 0.35, [(x + wide / 2, y + wide / 2, -0.01, foot * COURSE + 0.01) for x, y in gaps], bevel=0.022)
    for z in bands:
        band(p, z, wide, gaps=[(h["top"][0][0] - 0.24, h["top"][-1][0] + 0.24) for h in holes if h["low"] < z + 0.1 and max(v for _, v in h["top"]) + 0.26 > z])


def ring(p, h, y=-BAND, joints=11, jambs=True, big=1.0):
    """The stones round such a hole: its arch, and what that stands on."""
    top = h["top"]
    p.rib([(u * big, v) for u, v in RING], [(x, y, z) for x, z in top], 0, joints, up=(0, 1, 0))
    if jambs:
        n = max(1, round((top[0][1] - h["low"]) / 0.40))
        for s, x in ((-1, top[0][0]), (1, top[-1][0])):
            for i in range(n):
                w, t = (0.30 if i % 2 else 0.22) * big, (top[0][1] - h["low"]) / n
                p.block((w, 0.17, t - 0.006), (x + s * (w / 2 - 0.006), y + 0.035, h["low"] + t * (i + 0.5)), 0.014)


def recess(a, h, deep, mat="brick", stones=11, jambs=True, big=1.0):
    """Such a hole that does not go through the wall."""
    top = h["top"]
    ch.reveal(a[mat], h, -BAND, -BAND + deep)
    ch.plane(a[mat], top[0][0] - 0.02, top[-1][0] + 0.02, h["low"] - 0.02, max(z for _, z in top) + 0.02, -BAND + deep)
    if stones:
        ring(a["band"], h, joints=stones, jambs=jambs, big=big)
    return h


def god_shape(P):
    """The face of an old god of springs, looking toward -y, his hair and beard in waves all round it: 1 is half as wide as all of it. Behind y = 0 there is nothing."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    Q = np.stack([np.abs(x), y, z], 1)
    d = kit.d_ball(Q, (0, -0.02, 0.12), (0.60, 0.56, 0.80))
    d = kit.join(d, kit.d_ball(Q, (0, -0.16, -0.36), (0.40, 0.40, 0.36)), 0.14)
    d = kit.join(d, kit.d_ball(Q, (0.31, -0.40, -0.05), (0.17, 0.15, 0.14)), 0.10)                     # cheeks
    d = kit.join(d, kit.d_limb(Q, (0.05, -0.560, 0.295), (0.44, -0.430, 0.385), 0.080, 0.045), 0.05)     # the brow, knit
    d = kit.cut(d, kit.d_ball(Q, (0.235, -0.61, 0.160), (0.170, 0.17, 0.095)), 0.045)
    d = kit.join(d, kit.d_ball(Q, (0.235, -0.440, 0.160), (0.110, 0.085, 0.082)), 0.012)               # eyes, and their lids
    for a, b in (((0.115, -0.525, 0.180), (0.235, -0.545, 0.238)), ((0.235, -0.545, 0.238), (0.365, -0.465, 0.165))):
        d = kit.join(d, kit.d_limb(Q, a, b, 0.024), 0.014)
    for a, b in (((0.125, -0.515, 0.125), (0.245, -0.525, 0.092)), ((0.245, -0.525, 0.092), (0.355, -0.465, 0.135))):
        d = kit.join(d, kit.d_limb(Q, a, b, 0.018), 0.014)
    d = kit.join(d, kit.d_limb(Q, (0, -0.55, 0.30), (0, -0.735, -0.045), 0.060, 0.090), 0.06)              # the nose
    d = kit.join(d, kit.d_ball(Q, (0.090, -0.645, -0.070), (0.060, 0.080, 0.052)), 0.025)
    d = kit.cut(d, kit.d_ball(Q, (0.048, -0.705, -0.128), (0.030, 0.045, 0.028)), 0.012)
    d = kit.cut(d, kit.d_ball(Q, (0, -0.60, -0.335), (0.185, 0.36, 0.100)), 0.03)                          # the mouth
    for a, b, r, q in (((0, -0.625, -0.222), (0.205, -0.520, -0.300), 0.040, 0.020), ((0, -0.595, -0.448), (0.195, -0.520, -0.365), 0.046, 0.022)):
        d = kit.join(d, kit.d_limb(Q, a, b, r, q), 0.02)
    locks = [[(0.04, -0.655, -0.165), (0.20, -0.590, -0.215), (0.36, -0.470, -0.200), (0.50, -0.360, -0.090)]]    # his moustache
    for i in range(7):                                                      # his beard, from the chin to the ears
        t = i / 6
        way = np.array([0.10 + 0.72 * t, 0.12, -0.62 + 0.52 * t])
        root = np.array([0.02 + 0.50 * t ** 0.8, -0.47 + 0.27 * t, -0.545 + 0.42 * t ** 1.6])
        side = np.array([-way[2], 0, way[0]]) / np.hypot(way[0], way[2])
        locks.append([root + way * u + side * 0.075 * math.sin(u * 6.3 + i * 2.2) - [0, 0.13 * math.sin(u * 3.0), 0] for u in np.linspace(0, 1, 6)])
    for i in range(7):                                                      # and his hair
        t = i / 6
        way = np.array([0.22 + 0.42 * math.sin(t * 2.0), 0.16, 0.36 - 0.52 * t])
        root = np.array([0.03 + 0.50 * t ** 0.9, -0.42 + 0.16 * t, 0.78 - 0.40 * t ** 1.5])
        side = np.array([-way[2], 0, way[0]]) / np.hypot(way[0], way[2])
        locks.append([root + way * u + side * 0.070 * math.sin(u * 6.0 + i * 1.9 + 1) - [0, 0.14 * math.sin(u * 3.0), 0] for u in np.linspace(0, 1, 6)])
    for n, line in enumerate(locks):
        for i, (a, b) in enumerate(zip(line[:-1], line[1:])):
            thick = lambda u: (0.055 if n == 0 else 0.108) * (1 - 0.68 * u)
            d = kit.join(d, kit.d_limb(Q, a, b, thick(i / (len(line) - 1)), thick((i + 1) / (len(line) - 1))), 0.016)
    return np.maximum(d, y - 0.03)


def mask(p, at, r, faces):
    """That face, half as wide as ``r`` says, its back at ``at``."""
    V, F = g.kept(("god", faces), lambda: kit.carve(god_shape, (-1.12, -0.90, -1.32), (1.12, 0.08, 1.22), 0.030 if faces < 4000 else 0.024, faces))
    return p.add(np.asarray(V) * r, F, 0, at, seed=0.37)


def spout(a, x, y, z, floor, far=0.34, thick=0.030):
    """Water that runs out there and falls as far as ``floor``."""
    n = 9
    t = np.linspace(0, 1, n)
    a["water"].tube([(x + 0.006 * math.sin(i * 1.7), y - far * v, z - (z - floor) * v ** 2) for i, v in enumerate(t)], [thick * (0.8 + 0.35 * v) for v in t], 7, 0, seed=0.2, ends=False)


def basin(a, x, r, high, y=-BAND):
    """Half a bowl of stone against the wall, full of water."""
    s, h = r / 0.76, high / 0.64
    a["band"].turned([(u * s, v * h) for u, v in ((0.56, 0.0), (0.56, 0.07), (0.44, 0.12), (0.40, 0.30), (0.56, 0.42), (0.72, 0.50), (0.76, 0.56), (0.76, 0.64), (0.67, 0.64), (0.64, 0.56))], (x, y, 0), 22, seed=0.4)
    a["water"].turned([(0.66 * s, high - 0.055), (0.0, high - 0.055)], (x, y, 0), 22, seed=0.2)
    a.hull.post("walls", "STONE", (x, y, 0), r * 0.94, high)


# ------------------------------------------------------------------------------------------------------------- pillars

def round_column(p):
    """A round shaft, a capital that is round below and square on top, with a disc on each side of it."""
    p.block((0.96, 0.96, 0.18), (0, 0, 0.09), 0.03)
    p.turned([(0.44, 0.17), (0.465, 0.21), (0.45, 0.26), (0.375, 0.285), (0.365, 0.315), (0.40, 0.345), (0.39, 0.385), (0.315, 0.415), (0.290, 0.45), (0.286, 0.9), (0.280, 1.5), (0.262, 2.09), (0.300, 2.115), (0.308, 2.145), (0.262, 2.18)], (0, 0, 0), 24)
    n, t = 32, np.linspace(0, 2 * np.pi, 33)[:-1]
    sign = lambda v, e: np.sign(v) * np.abs(v) ** e
    rings = []
    for u in np.linspace(0, 1, 7):                                          # from round to square
        e = 1 - 0.86 * u ** 0.7
        r = 0.262 + (0.475 - 0.262) * (0.35 * u + 0.65 * math.sin(u * math.pi / 2))
        rings.append([(r * sign(math.cos(b), e), r * sign(math.sin(b), e), 2.18 + 0.45 * u) for b in t])
    p.loft(rings, 0)
    for i in range(4):
        q = kit.Piece(i)
        q.turned([(0.105, -0.02), (0.105, 0.022), (0.080, 0.032), (0.070, 0.012), (0.035, 0.012), (0.026, 0.030), (0.0, 0.032)], (0, 0, 0), 14)
        R = kit.rot(0, 0, i * math.pi / 2) @ kit.rot(math.pi / 2 + 0.43, 0, 0)
        for V, N, F, UV in ((np.concatenate(q.V), np.concatenate(q.N), q.F, q.UV),):
            p.add(V, F, 0, kit.rot(0, 0, i * math.pi / 2) @ np.array([0, -0.402, 2.44]), R, N=N, UV=UV, seed=0.5)
    p.block((1.04, 1.04, 0.17), (0, 0, TOP - 0.085), 0.030)


def square(a, half, z0, z1, at=(0, 0), mat="brick"):
    """Four faces of brick round a pillar."""
    for i in range(4):
        q = kit.Piece(7 + i)
        ch.plane(q, -half, half, z0, z1, -half)
        kc.merge(a[mat], q, i * math.pi / 2, (*at, 0))


def pillars(k):
    a = k.piece("cistern column")
    round_column(a["temple"])
    a.hull.post("columns", "STONE", (0, 0, 0), 0.34, TOP - 0.2)
    a.hull.box("columns", "STONE", (0, 0, TOP - 0.2), (1.0, 1.0, 0.3), under=True)
    for name, sides in (("", ""), (" 1", "s"), (" 2", "se"), (" 2 across", "ew"), (" 3", "ews")):
        a = k.piece("cistern pier" + name)
        p = a["band"]
        square(a, 0.41, 0.40, TOP - 0.28)
        p.block((0.98, 0.98, 0.42), (0, 0, 0.21), 0.035)
        for z in (1.40, 2.10):
            p.block((0.85, 0.85, 0.17), (0, 0, z + 0.085), 0.016)
        p.block((0.92, 0.92, 0.11), (0, 0, TOP - 0.235), 0.022)
        p.block((1.06, 1.06, 0.18), (0, 0, TOP - 0.09), 0.030)
        a.hull.box("columns", "STONE", (0, 0, 0), (0.84, 0.84, TOP))
        a.beside(*[((min(0.3 * x, 2.1 * x) - 0.3 * abs(y), min(0.3 * y, 2.1 * y) - 0.3 * abs(x), 0), (max(0.3 * x, 2.1 * x) + 0.3 * abs(y), max(0.3 * y, 2.1 * y) + 0.3 * abs(x), 5)) for n, (x, y) in kc.SIDES.items() if n not in sides])
    a = k.piece("cistern lesene")                                           # a flat pillar on a wide wall
    p, y = a["band"], -BAND - 0.13
    ch.plane(a["brick"], -0.31, 0.31, 0.40, LAYER - 0.30, y)
    for s in (-1, 1):
        a["brick"].add([(s * 0.31, y, 0.4), (s * 0.31, -BAND + 0.02, 0.4), (s * 0.31, -BAND + 0.02, LAYER - 0.3), (s * 0.31, y, LAYER - 0.3)], [(0, 1, 2, 3) if s > 0 else (3, 2, 1, 0)], 0, seed=0.0)
    p.block((0.76, 0.34, 0.44), (0, -BAND - 0.04, 0.22), 0.03)
    for z in (*BANDS, TOP - 0.17):
        p.block((0.66, 0.24, 0.17), (0, -BAND - 0.035, z + 0.085), 0.016)
    p.block((0.70, 0.30, 0.12), (0, -BAND - 0.04, LAYER - 0.25), 0.02)
    p.block((0.80, 0.38, 0.17), (0, -BAND - 0.05, LAYER - 0.10), 0.03)
    a.hull.box("columns", "STONE", (0, -BAND - 0.02, 0), (0.64, 0.28, LAYER))
    a.beside(WALL(z=8))


# ------------------------------------------------------------------------------------------------------------ ceilings

def groin(a, X, Y, rise, n, m, gone=None, dome=0.24):
    """Two round vaults that cross, of bricks laid along each: over -X..X and -Y..Y, their arches along the walls so high. gone: (x, y, r), where it has come in."""
    p = a["bricks"]
    arc = np.sin(np.linspace(-np.pi / 2, np.pi / 2, n + 1))
    for way in range(4):
        A, B = (X, Y) if way % 2 == 0 else (Y, X)                           # along which the vault goes, and across that
        s = np.repeat(arc[None, :], m + 2, 0)
        t = np.abs(s) + (1 - np.abs(s)) * np.minimum(np.arange(m + 2) / m, 1)[:, None]
        z = TOP + rise * np.sqrt(np.clip(1 - s * s, 0, 1)) + dome * (1 - t * t) * (1 - s * s)
        t[-1] += kc.LAP / A                                                 # (it goes on a little into the arch or the wall there)
        P = np.stack([t * A, s * B, z], -1)                                 # (looks to +x; turned as the others go)
        long = np.concatenate([[0], np.cumsum(np.hypot(np.diff(arc * B), np.diff(rise * np.sqrt(np.clip(1 - arc ** 2, 0, 1)))))])
        F, UV = [], []
        c, d = math.cos(way * math.pi / 2), math.sin(way * math.pi / 2)
        V = np.stack([P[..., 0] * c - P[..., 1] * d, P[..., 0] * d + P[..., 1] * c, P[..., 2]], -1).round(6)
        at = lambda j, i: j * (n + 1) + i
        for j in range(m + 1):
            for i in range(n):
                q = [(j, i), (j + 1, i), (j + 1, i + 1), (j, i + 1)]
                w = np.array([V[e] for e in q])
                if gone and np.all(np.hypot(w[:, 0] - gone[0], w[:, 1] - gone[1]) < gone[2] * 1.12):
                    continue
                keep = [q[e] for e in range(4) if np.linalg.norm(w[e] - w[e - 1]) > 1e-4]
                if len(keep) < 3:
                    continue
                F.append(tuple(at(*e) for e in keep[::-1]))
                UV.append([(float(P[e][0]), float(long[e[1]])) for e in keep[::-1]])
        p.add(V.reshape(-1, 3), F, 0, UV=UV, seed=0.0)


def bowl(a, X):
    """A dome that comes down into the four corners, its bricks in rings, and a boss of stone in the midst."""
    p, n, m, r0 = a["bricks"], 40, 7, 0.34
    t = np.arange(n + 1) * 2 * np.pi / n
    out = X / np.maximum(np.abs(np.cos(t)), np.abs(np.sin(t)))
    r = r0 + (out - r0) * np.minimum(np.arange(m + 2) / m, 1)[:, None]
    big = math.sqrt(2) * X
    z = TOP + np.sqrt(np.clip(big ** 2 - r ** 2, 0, None)) + 0.02
    r[-1] *= 1 + kc.LAP / X                                                 # (it goes on a little into the arches round it)
    V = np.stack([r * np.cos(t), r * np.sin(t), z], -1).reshape(-1, 3)
    v = big * np.arcsin(np.clip(r / big, 0, 1))
    F, UV = [], []
    for j in range(m + 1):
        for i in range(n):
            q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            F.append(tuple(j_ * (n + 1) + i_ for j_, i_ in q[::-1]))
            UV.append([(float(t[i_]) * 8.4 / (2 * np.pi), float(v[j_, i_])) for j_, i_ in q[::-1]])
    p.add(V, F, 0, UV=UV, seed=0.0)
    top = TOP + math.sqrt(big ** 2 - r0 ** 2)
    a["band"].turned([(0.0, top - 0.16), (0.10, top - 0.15), (0.16, top - 0.10), (0.30, top - 0.07), (0.40, top - 0.02), (0.40, top + 0.06)], (0, 0, 0), 18)


def ceilings(k):
    low = EDGE
    a = k.piece("cistern vault")
    groin(a, EDGE, EDGE, low, 14, 4)
    kc.lid(a.hull, EDGE, EDGE, LOW)
    a = k.piece("cistern vault plain")
    bowl(a, EDGE)
    kc.lid(a.hull, EDGE, EDGE, LOW)
    a = k.piece("cistern vault open")
    gone = (0.25, -0.15, 0.85)
    groin(a, EDGE, EDGE, low, 24, 8, gone)
    kc.lid(a.hull, EDGE, EDGE, LOW)
    kc.sky(a, gone, TOP + LOW, 0.75)
    wide = EDGE + HALF
    for name, deep, gone, n, m in (("wide vault", EDGE, None, 22, 6), ("wide vault open", EDGE, (0.4, 0.1, 1.15), 34, 12), ("great vault", wide, None, 24, 8), ("great vault open", wide, (0.45, -0.35, 1.75), 40, 15)):
        a = k.piece("cistern " + name)
        groin(a, wide, deep, wide, n, m, gone, 0.34)
        kc.lid(a.hull, wide, deep, HIGH)
        if gone:
            kc.sky(a, gone, TOP + HIGH - (0.15 if deep > 3 else 0.35), 0.9)


# -------------------------------------------------------------------------------------------------------------- arches

def arches(k):
    a = k.piece("cistern arch")
    g.across(a["band"], (-ROUND, 0), (ROUND, 0), TOP, ROUND, 0, 11, SOFFIT, True)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("cistern arch under")
    g.across(a["band"], (-ROUND, 0), (ROUND, 0), TOP, ROUND, 0, 11, SOFFIT, True)
    ch.both(a, "brick", lambda q: ch.plane(q, -HALF, HALF, TOP, LAYER, -BAND, [hole(0, 2 * ROUND + 0.4, TOP - 1, TOP)]))
    a.hull.box("walls", "STONE", (0, 0, TOP + LOW - 0.1), (SPAN, 2 * BAND, LAYER - TOP - LOW + 0.1), under=True)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("cistern wide arch")
    g.across(a["band"], (-FAR, 0), (FAR, 0), TOP, FAR, 0, 23, SOFFIT, True)
    ch.both(a, "brick", lambda q: ch.plane(q, -SPAN, SPAN, TOP, CEILING + 0.06, -BAND, [hole(0, 2 * FAR + 0.4, TOP - 1, TOP, 21)]))
    kc.arch_hull(a.hull, EDGE + HALF, FAR + 0.1)


# --------------------------------------------------------------------------------------------------------------- walls

ENDS = (WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
BEHIND = ((-2.6, 0.0, 0), (2.6, 0.3, 5))


def ragged(rng, x0, x1, low, high, n):
    """A hole that nobody made: its top goes up and down by whole bricks."""
    X = np.linspace(x0, x1, n + 1)
    mid, top = (x0 + x1) / 2, []
    for u, v in zip(X[:-1], X[1:]):
        f = 1 - abs((u + v) / 2 - mid) / (x1 - x0) * 1.7
        z = low + 0.0875 * max(2, round((high - low) * (f + rng.uniform(-0.12, 0.12)) / 0.0875))
        top += [(u + 0.001, z), (v - 0.001, z)]
    return {"low": low, "top": top}


def walls(k):
    a = k.piece("cistern wall")
    bricks(a)
    kc.solid(a)
    a.beside(*ENDS)

    a = k.piece("cistern wall 2")                                           # the bricks have fallen off in one place: the rough stones behind them
    h = ragged(a.rng, -1.55, 0.35, 1.66, 2.56, 9)
    bricks(a, [h], foot=1)
    ch.reveal(a["brick"], h, -BAND, -BAND + 0.11)
    kit.wall(a["rubble"], 2.2, 5 * 0.21, (-1.7, -BAND + 0.10, 1.60), None, 0.21, 0.12, bevel=0.03, rough=0.015)
    a["dark"].add([(-1.7, -BAND + 0.16, 1.55), (0.5, -BAND + 0.16, 1.55), (0.5, -BAND + 0.16, 2.70), (-1.7, -BAND + 0.16, 2.70)], [(0, 1, 2, 3)], 0, seed=0.0)
    kc.solid(a)
    a.beside(*ENDS)

    a = k.piece("cistern blind arches")                                     # a bench of stone, and three arches over it
    p = a["band"]
    bricks(a, foot=0, bands=BANDS[1:])
    cuts = np.linspace(-HALF, HALF, 5)
    for x0, x1 in zip(cuts[:-1], cuts[1:]):
        p.block((x1 - x0 - 0.008, 0.46, 0.13), ((x0 + x1) / 2, -BAND - 0.17, 0.385), 0.022)
        p.block((x1 - x0 - 0.010, 0.36, 0.32), ((x0 + x1) / 2, -BAND - 0.12, 0.16), 0.02)
    for x in (-1.24, 0.0, 1.24):
        kc.arcade(p, x, 0.45, 1.06, 1.42, 0.53, big=1.35)
    kc.solid(a)
    a.hull.box("walls", "STONE", (0, -BAND - 0.15, 0), (SPAN, 0.42, 0.45))
    a.beside(BEHIND)

    a = k.piece("cistern candle wall")                                      # somebody keeps lights before an old god of the spring
    h = recess(a, hole(0.0, 1.10, 1.12, 1.92), 0.26)
    bricks(a, [h])
    mask(a["temple"], (0, -BAND + 0.25, 1.83), 0.40, 1500)
    a["band"].block((1.62, 0.34, 0.11), (0, -BAND - 0.05, 1.065), 0.02)
    f = []
    for x, n in ((-0.46, 5), (0.10, 3), (0.50, 5)):
        ch.tapers(a, (x, -BAND - 0.10, 1.12), n, 0.10, f, (0.05, 0.17))
    for x, n in ((-0.72, 4), (0.78, 5)):
        ch.tapers(a, (x, -BAND - 0.24, 0.0), n, 0.13, f, (0.08, 0.26))
    a.flames += [(c, v, "candle") for c, v in f]
    for x in (-0.42, 0.42):
        a.lamps.append((np.array([x, -BAND - 0.52, 1.50]), (1.0, 0.59, 0.29), 19.0 * 0.89 * 1.3, "candle", {}))
    kc.solid(a)
    a.hull.box("walls", "STONE", (0, -BAND - 0.05, 0.9), (1.6, 0.34, 0.22), under=True)
    a.beside(BEHIND)

    a = k.piece("cistern broken wall")                                      # it has burst, and the earth has come in with the water
    h = ragged(a.rng, -1.45, 1.35, 0.02, 2.75, 13)
    bricks(a, [h], foot=0, bands=BANDS[2:])
    ch.reveal(a["brick"], h, -BAND, 0.50)
    band(a["band"], 1.40, gaps=[(-1.5, 1.4)])
    fallen(a)
    a.beside(((-2.6, 0.4, 0), (2.6, 0.9, 5)))

    a = k.piece("cistern high window")                                      # nothing stands behind such a wall
    h = hole(0.0, 1.20, 2.40, 3.40)
    bricks(a, [h], bands=BANDS[:2])
    ch.reveal(a["brick"], h, -BAND, 0.10)
    ring(a["band"], h, jambs=True)
    a["night"].add([(-0.7, 0.09, 2.3), (0.7, 0.09, 2.3), (0.7, 0.09, 4.1), (-0.7, 0.09, 4.1)], [(0, 1, 2, 3)], 0, seed=0.0)
    ir = a["iron"]
    for x in np.linspace(-0.42, 0.42, 4):
        ir.tube([(x, -BAND + 0.16, 2.38), (x, -BAND + 0.16, 3.40 + math.sqrt(0.36 - x * x))], 0.017, 6, 0, ends=False)
    for z in (2.85, 3.38):
        ir.block((1.22, 0.014, 0.045), (0, -BAND + 0.16, z), 0.004, chips=0)
    a["band"].block((1.5, 0.26, 0.10), (0, -BAND - 0.02, 2.35), 0.016, (0.16, 0, 0))
    a.moon((0.10, -BAND + 0.12, 3.30), (-0.10, -1, -0.98), 95.0, 0.42)
    kc.solid(a)
    a.beside()


def fallen(a):
    """What lies before a wall that has burst: a slope of earth, bricks, roots."""
    rng, n, m = a.rng, 14, 12
    V = []
    for j in range(m + 1):
        for i in range(n + 1):
            u, v = i / n, j / m
            x, z = -1.50 + 2.9 * u, 3.3 * v
            bulge = math.exp(-((x + 0.02) / 0.85) ** 2) * (1 - v) ** 0.8
            V.append((x, max(0.24 - 1.05 * bulge + 0.07 * math.sin(x * 5 + z * 3) + 0.05 * math.sin(x * 11 - z * 7) + rng.normal(0, 0.03), -BAND - 0.80), z))
    a["soil"].add(V, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)], 0, seed=0.0)
    for i in range(16):                                                     # stones that came with it
        x, z = rng.uniform(-1.0, 1.0), rng.uniform(0.15, 2.3)
        x *= 1 - z / 3.2
        w, F = kit.rock((rng.uniform(0.14, 0.34), rng.uniform(0.14, 0.30), rng.uniform(0.10, 0.24)), 40 + i, 1, 0.16, 4)
        a["rubble"].add(w, F, 0, (x, 0.24 - 1.05 * math.exp(-((x + 0.02) / 0.85) ** 2) * (1 - z / 3.3) ** 0.8 - 0.02, z), (rng.uniform(0, 3), rng.uniform(0, 3), 0), flat=True)
    p = a["brick"]
    for i in range(30):                                                     # bricks, a few of them still in one piece with others
        t, d = rng.uniform(-1.9, 1.9), abs(rng.normal(0, 0.5))
        many = 3 if i % 9 == 0 else 1
        size = (0.29, 0.14, 0.072) if many == 1 else (0.44, 0.30, 0.25)
        x, y = 0.75 * t, -BAND - 0.42 - d * 0.9
        z = max(0.0, 0.30 * (1 - abs(t) / 1.5) * math.exp(-d * 1.6)) + size[2] * 0.40
        p.block(size, (x, y, z), 0.008, (rng.normal(0, 0.22), rng.normal(0, 0.22), rng.uniform(0, 3.1)), 0, 0.5 if many > 1 else 0.2, seed=0.02 + 0.9 * rng.random())
    for x, z in ((-0.55, 2.2), (0.15, 2.3), (0.7, 1.9), (-0.1, 1.75)):
        g.root(a["bark"], (x, 0.10, z), (rng.normal(0, 0.3), -0.9, -0.6), rng.uniform(0.7, 1.4), rng.uniform(0.016, 0.035), 0, 0.9, 0.5, 2)
    kc.solid(a)
    a.hull.heap("rubble", "STONE", (0, -BAND - 0.40), 0.75, 0.40, seed=5)


def small_urn(p, x, y, z, s):
    p.turned([(0.105 * s, 0.0), (0.095 * s, 0.03 * s), (0.17 * s, 0.17 * s), (0.185 * s, 0.27 * s), (0.11 * s, 0.41 * s), (0.09 * s, 0.46 * s), (0.125 * s, 0.50 * s), (0.10 * s, 0.505 * s), (0.0, 0.47 * s)], (x, y, z), 10)


def lies(a, what, x, z, wide, y=0.07):
    """What is left of somebody, on a shelf of the wall."""
    if what == "tomb":
        g.sarcophagus(a["band"], (x, y + 0.06, z), math.pi / 2, (0.66, min(1.95, wide - 0.35), 0.62), (0.03, 0.02, 0.02))
    else:
        kc.lying(a, what, x, y, z)


def bed(a, x, wide, low, spring, what, deep=0.78):
    """An arch in the wall with one of the dead under it."""
    h = recess(a, hole(x, wide, low, spring), deep, jambs=False)
    p = a["band"]
    p.block((wide + 0.44, 0.24, 0.11), (x, -BAND - 0.02, low - 0.055), 0.018)
    p.block((wide - 0.02, deep, 0.06), (x, -BAND + deep / 2, low - 0.03), 0.01, chips=0)
    lies(a, what, x, low, wide)
    return h


def niches(k):
    """Where the dead lie, and where the water comes from. Earth is behind all of these."""
    a = k.piece("cistern niches 1")                                         # rows of small arches, an urn in each
    X, Z = np.linspace(-1.52, 1.52, 5), (0.98, 1.72, 2.46)
    holes = [hole(x, 0.46, z, z + 0.28, 6) for z in Z for x in X]
    bricks(a, holes, bands=())
    band(a["band"], 3.30)
    for i, h in enumerate(holes):
        x, z = X[i % 5], Z[i // 5]
        ch.reveal(a["brick"], h, -BAND, 0.06)
        luck = a.rng.random()
        if luck < 0.62:
            small_urn(a["clay"], x + a.rng.normal(0, 0.02), -BAND + 0.19, z, a.rng.uniform(0.70, 0.86))
        elif luck < 0.80:
            g.skull(a["bone"], (x, -BAND + 0.18, z + 0.10), (0, 0, a.rng.normal(0, 0.3)), 0.95, 0, 300, False, fine=0.6)
    ch.plane(a["brick"], -1.80, 1.80, 0.9, 3.05, 0.06)
    for z in Z:
        band(a["band"], z - 0.11, 3.72, 0.11, y=-BAND - 0.02)
    kc.solid(a)
    a.beside(BEHIND)

    a = k.piece("cistern niches 2")                                         # a face that spits water into a bowl
    h = recess(a, hole(0.0, 1.70, 0.84, 1.72), 0.32)
    bricks(a, [h], bands=BANDS[:1] + BANDS[2:])
    mask(a["temple"], (0, -BAND + 0.31, 1.68), 0.60, 2400)
    basin(a, 0.0, 0.84, 0.66)
    spout(a, 0.0, -BAND + 0.06, 1.445, 0.60, 0.42)
    f = []
    for s in (-1, 1):
        ch.tapers(a, (s * 0.60, -BAND - 0.20, 0.66), 2, 0.05, f, (0.05, 0.13))
        ch.tapers(a, (s * 1.18, -BAND - 0.24, 0.0), 4, 0.11, f, (0.08, 0.28))
    a.flames += [(c, v, "candle") for c, v in f]
    a.lamps.append((np.array([0.0, -BAND - 0.85, 1.05]), (1.0, 0.59, 0.29), 22.0 * 0.89 * 1.3, "candle", {}))
    kc.solid(a)
    a.beside(BEHIND)

    a = k.piece("cistern niches 3")
    bricks(a, [bed(a, 0.0, 2.60, 0.84, 1.16, "linen")], bands=BANDS[2:])
    kc.solid(a)
    a.beside(((-2.6, 0.5, 0), (2.6, 0.9, 5)))

    a = k.piece("cistern niches 4")                                         # where the water runs out, behind bars
    h = hole(0.0, 1.66, 0.0, 0.80)
    bricks(a, [h], gaps=[(-0.83, 0.83)])
    ch.reveal(a["band"], h, -BAND, 0.30, False)
    a["band"].add([(-0.85, -0.03, -0.004), (0.85, -0.03, -0.004), (0.85, 0.30, -0.004), (-0.85, 0.30, -0.004)], [(0, 1, 2, 3)], 0, seed=0.0)
    ring(a["band"], h, joints=9)
    a["dark"].add([(-0.9, 0.29, 0), (0.9, 0.29, 0), (0.9, 0.29, 1.7), (-0.9, 0.29, 1.7)], [(0, 1, 2, 3)], 0, seed=0.0)
    ir = a["iron"]
    for x in np.linspace(-0.62, 0.62, 6):
        ir.tube([(x, -BAND + 0.10, 0.0), (x, -BAND + 0.10, 0.80 + math.sqrt(0.83 ** 2 - x * x))], 0.021, 6, 0, ends=False)
    for z in (0.42, 1.02):
        ir.block((1.62, 0.018, 0.055), (0, -BAND + 0.10, z), 0.005, chips=0)
    n = 9                                                                   # a tongue of water over the floor
    edge = [(-0.80 + 1.60 * i / n + (0.0 if i in (0, n) else a.rng.normal(0, 0.03)), -BAND - 0.10 - 0.95 * math.sin(math.pi * i / n) ** 0.7 + a.rng.normal(0, 0.05)) for i in range(n + 1)]
    a["water"].add([(x, 0.28, 0.022) for x, _ in edge] + [(x, y, 0.010) for x, y in edge], [(n + 1 + i, n + 2 + i, i + 1, i) for i in range(n)], 0, N=np.tile([0.0, 0.0, 1.0], (2 * n + 2, 1)), seed=0.2)
    kc.solid(a)
    a.beside(((-2.6, 0.3, 0), (2.6, 0.6, 5)))

    a = k.piece("cistern wall tomb")                                        # one of the great, his lights still burning
    h = recess(a, hole(0.0, 2.70, 0.0, 1.62), 0.98, stones=17)
    bricks(a, [h], bands=BANDS[2:], gaps=[(-1.40, 1.40)])
    g.sarcophagus(a["band"], (0, 0.14, 0), math.pi / 2, (0.86, 2.15, 0.88), (0.05, 0.02, 0.03))
    ch.foil(a["band"], 0.0, 2.10, 0.34, -BAND + 0.93, 0.04)
    f = []
    for x, n in ((-1.00, 6), (1.04, 5)):
        ch.tapers(a, (x, -BAND - 0.02, 0), n, 0.13, f, (0.08, 0.30))
    a.flames += [(c, v, "candle") for c, v in f]
    for x in (-0.95, 0.95):
        a.lamps.append((np.array([x, -BAND - 0.10, 0.62]), (1.0, 0.59, 0.29), 14.0 * 0.89 * 1.3, "candle", {}))
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (1.35 + HALF) / 2, 0.26, 0), (HALF - 1.35, 1.12, LAYER))
    a.hull.box("walls", "STONE", (0, 0.26, 2.3), (2.7, 1.12, LAYER - 2.3), under=True)
    a.hull.box("tombs", "STONE", (0, 0.22, 0), (2.7, 0.94, 1.02))
    a.hull.box("walls", "STONE", (0, 0.72, 0), (2.7, 0.2, LAYER))
    a.beside(((-2.6, 0.8, 0), (2.6, 1.3, 5)))


# ------------------------------------------------------------------------------------------ walls two cells long, and over them

def wides(k):
    wide, back = 2 * SPAN, ((-4.7, 0.0, 0), (4.7, 0.3, 5))
    a = k.piece("cistern wide wall")                                        # three great arches in the bricks, that carry what is over them
    holes = [recess(a, hole(x, 2.12, 0.84, 2.30), 0.13, stones=13, jambs=False) for x in (-2.72, 0.0, 2.72)]
    bricks(a, holes, wide, bands=())
    band(a["band"], 3.86, wide)
    for x in (-1.36, 1.36, -4.0, 4.0):
        band(a["band"], 2.13, 2 * abs(x) + 0.5, 0.17, [(-abs(x) - 0.9 if x > 0 else x + 0.27, x - 0.27 if x > 0 else abs(x) + 0.9)])
    kc.torches(a, 1.36, 1.86)
    kc.solid(a, wide=wide)
    a.beside(back)

    a = k.piece("cistern wide niches")                                      # three of the dead under their arches
    bricks(a, [bed(a, x, 2.10, 0.84, 1.30, what) for x, what in ((-2.72, "tomb"), (0.0, "linen"), (2.72, "coffin"))], wide, bands=())
    for z in (3.0, 3.86):
        band(a["band"], z, wide)
    kc.solid(a, wide=wide)
    a.beside(((-4.7, 0.5, 0), (4.7, 0.9, 5)))

    a = k.piece("cistern wide shrine")                                      # the old god himself
    h = recess(a, hole(0.0, 3.50, 0.0, 2.35), 0.25, stones=19)
    bricks(a, [h], wide, bands=(), gaps=[(-1.80, 1.80)])
    for z in (1.40, 3.0, 3.86):
        band(a["band"], z, wide, gaps=[(-2.05, 2.05)] if z < 3.8 else [(-1.45, 1.45)])
    mask(a["temple"], (0, -BAND + 0.24, 2.10), 1.42, 6500)
    basin(a, 0.0, 1.72, 0.50)
    spout(a, 0.0, -BAND - 0.42, 1.56, 0.44, 0.72, 0.055)
    f = []
    for s in (-1, 1):
        for x, y, n in ((1.42, 0.38, 4), (0.92, 1.30, 3)):
            ch.tapers(a, (s * x, -BAND - y, 0.50), n, 0.09, f, (0.05, 0.18))
        ch.tapers(a, (s * 2.10, -BAND - 0.40, 0), 6, 0.20, f, (0.08, 0.34))
        a.lamps.append((np.array([s * 1.35, -BAND - 1.15, 1.02]), (1.0, 0.59, 0.29), 24.0 * 0.89 * 1.3, "candle", {}))
        kc.arcade(a["band"], s * 3.12, 0.84, 1.20, 1.15, 0.60, big=1.35)
    a.flames += [(c, v, "candle") for c, v in f]
    kc.solid(a, wide=wide)
    a.hull.box("walls", "STONE", (0, -BAND - 0.2, 0.9), (1.9, 0.5, 2.2), under=True)
    a.beside(back)

    a = k.piece("cistern wide gate")
    gw, spring, rise = kc.GATE
    bricks(a, [ch.arched(0.0, gw + 0.12, 0.0, spring, rise + 0.10)], wide, bands=(), gaps=[(-1.90, 1.90)])
    kc.gateway(Recut(a, OLD))
    for z in BANDS:
        band(a["band"], z, wide, gaps=[(-1.90, 1.90) if z < 3 else (-1.55, 1.55)])
    for s in (-1, 1):
        kc.arcade(a["band"], s * 3.12, 0.84, 1.20, 1.15, 0.60, big=1.35)
    kc.torches(a, 2.18, 1.86)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (gw / 2 + SPAN) / 2, -BAND / 2, 0), (SPAN - gw / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (gw, BAND, LAYER - 3.6), under=True)
    a.beside(((-4.7, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (4.7, 1.4, 5)))


def lunette(a, x, z, r, posts):
    """A half-round window, stone posts in it, bars behind those, and the night."""
    h = {"low": z, "top": [(x + r * math.cos(b), z + r * math.sin(b)) for b in np.linspace(np.pi, 0, 17)]}
    p, ir = a["band"], a["iron"]
    ch.reveal(a["brick"], h, -BAND, 0.10)
    ring(p, h, joints=max(9, round(r * 9)), jambs=False)
    p.block((2 * r + 0.62, 0.24, 0.10), (x, -BAND - 0.02, z - 0.05), 0.016)
    a["night"].add([(x - r, 0.09, z - 0.02), (x + r, 0.09, z - 0.02), (x + r, 0.09, z + r + 0.02), (x - r, 0.09, z + r + 0.02)], [(0, 1, 2, 3)], 0, seed=0.0)
    for i in range(posts):
        u = r * (2 * (i + 1) / (posts + 1) - 1)
        p.block((0.15, 0.20, math.sqrt(r * r - u * u) + 0.02), (x + u, -BAND + 0.13, z + math.sqrt(r * r - u * u) / 2), 0.014)
    n = max(4, round(r * 7))
    for i in range(n):
        u = r * (2 * (i + 0.5) / n - 1)
        ir.tube([(x + u, -BAND + 0.28, z), (x + u, -BAND + 0.28, z + math.sqrt(r * r - u * u))], 0.013, 5, 0, ends=False)
    return h


def uppers(k):
    """What is over the walls of the high places."""
    top, wide = CEILING, 2 * SPAN

    def begin(name, w):
        a = k.piece("cistern " + name)
        a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (w, BAND, MORE))
        a.beside(floor=False)
        band(a["band"], LAYER - 0.03, w, out=0.05)
        return a

    flat = lambda a, holes, w: ch.plane(a["brick"], -w / 2, w / 2, LAYER, top, holes=holes)
    a = begin("upper wall", SPAN)
    flat(a, (), SPAN)
    band(a["band"], LAYER + 1.2, SPAN)
    a = begin("upper window", SPAN)
    flat(a, [lunette(a, 0.0, LAYER + 0.38, 0.80, 1)], SPAN)
    a.moon((0.10, -BAND + 0.08, LAYER + 0.75), (-0.08, -1, -1.0), 90.0, 0.45)
    a = begin("wide upper", wide)
    flat(a, [lunette(a, x, LAYER + 0.38, 0.80, 1) for x in (-1.45, 1.45)], wide)
    a.moon((0.0, -BAND + 0.08, LAYER + 0.75), (0.0, -1, -1.0), 150.0, 0.62)
    a = begin("wide upper rose", wide)
    flat(a, [lunette(a, 0.0, LAYER + 0.22, 1.30, 2)], wide)
    a.moon((0.0, -BAND + 0.08, LAYER + 0.72), (0.0, -1, -0.95), 190.0, 0.6)
    for name, w, some in (("wide upper arches", wide, 5), ("upper arches", SPAN, 3)):
        a = begin(name, w)
        at = [(i - (some - 1) / 2) * 1.24 for i in range(some)]
        flat(a, [recess(a, hole(x, 0.80, LAYER + 0.30, LAYER + 0.92, 9), 0.22, stones=7, jambs=False, big=0.72) for x in at], w)
        for x in [at[0] - 0.62] + [v + 0.62 for v in at]:
            a["band"].block((0.24, 0.16, 0.62), (x, -BAND + 0.02, LAYER + 0.61), 0.016)
        band(a["band"], LAYER + 0.20, some * 1.24 + 0.3, 0.11, out=0.05)


# ---------------------------------------------------------------------------------------------------------------- ways

def ways(k):
    a = k.piece("cistern door")
    w = kc.DOOR[0]
    h = hole(0.0, w, 0.0, 2.05)

    def face(q):
        ch.plane(q, -HALF, HALF, 0.0, LAYER, -BAND, [h])

    ch.both(a, "brick", face)

    def stones(q):
        ring(q, h, joints=11, big=1.05)
        for s in (-1, 1):
            kit.wall(q, HALF - w / 2 - 0.02, 2 * COURSE, (-HALF if s < 0 else w / 2 + 0.02, -BAND - 0.045, 0), None, COURSE, 0.30, bevel=0.022)
        for z in BANDS:
            band(q, z, gaps=[(-w / 2 - 0.30, w / 2 + 0.30)] if z < 3.2 else ())

    ch.both(a, "band", stones)
    ch.reveal(a["brick"], h, -BAND, BAND, False)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (w / 2 + HALF) / 2, 0, 0), (HALF - w / 2, 2 * BAND, LAYER))
    a.hull.box("walls", "STONE", (0, 0, 2.75), (w, 2 * BAND, LAYER - 2.75), under=True)

    a = k.piece("cistern gate")
    wide, spring, rise = kc.GATE
    bricks(a, [ch.arched(0.0, wide + 0.12, 0.0, spring, rise + 0.10)], bands=(), gaps=[(-1.90, 1.90)])
    for z in BANDS:
        band(a["band"], z, gaps=[(-1.90, 1.90) if z < 3 else (-1.55, 1.55)])
    kc.gateway(Recut(a, OLD))
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, -BAND / 2, 0), (HALF - wide / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (wide, BAND, LAYER - 3.6), under=True)
    a.beside(((-2.6, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (2.6, 1.4, 5)))

    a = k.piece("cistern parapet")                                          # slabs with a cross cut through each
    p, n = a["band"], 4
    for i in range(n):
        x, w = -1.66 + 3.32 * (i + 0.5) / n, 3.32 / n
        p.block((w - 0.008, 0.24, 0.14), (x, 0, 0.07), 0.02)
        p.block((w - 0.008, 0.28, 0.13), (x, 0, 0.885), 0.028)
        for s in (-1, 1):
            p.block((0.92, 0.10, 0.10), (x, 0.004 * s, 0.48), 0.012, (0, s * math.atan2(0.64, w - 0.17), 0), chips=0)
        p.turned([(0.11, -0.075), (0.11, 0.075), (0.0, 0.075)], (x, 0, 0.48), 10, turn=(math.pi / 2, 0, 0))
        p.turned([(0.11, -0.075), (0.11, 0.075), (0.0, 0.075)], (x, 0, 0.48), 10, turn=(-math.pi / 2, 0, 0))
    for i in range(n + 1):
        p.block((0.17, 0.20, 0.72), (min(1.575, max(-1.575, -1.66 + 3.32 * i / n)), 0, 0.48), 0.018)
    a.hull.box("parapets", "STONE", (0, 0, 0), (3.36, 0.30, 0.95))
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))

    a = k.piece("cistern grille")                                           # it was let down when the water rose
    ir, n = a["iron"], 12
    for i in range(n):
        x = -1.54 + 3.08 * i / (n - 1)
        high = TOP + math.sqrt(max(0.0, ROUND ** 2 - x * x)) - 0.02
        ir.block((0.042, 0.042, high - 0.16), (x, 0, 0.16 + (high - 0.16) / 2), 0.006, chips=0)
        ir.turned([(0.0, 0.02), (0.034, 0.16)][::1], (x, 0, 0), 5)
    for z in (0.55, 1.35, 2.15, 2.95, 3.75):
        half = 1.60 if z < TOP else math.sqrt(ROUND ** 2 - (z - TOP) ** 2)
        ir.block((2 * half, 0.030, 0.062), (0, -0.034, z), 0.006, chips=0)
    for i in range(8):
        a.hull.box("iron", "METAL", (-1.55 + 3.1 * i / 7, 0, 0), (0.06, 0.06, 4.2))
    for z in (0.53, 1.33, 2.13, 2.93):
        a.hull.box("iron", "METAL", (0, 0, z), (3.2, 0.06, 0.07), under=True)
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))


# --------------------------------------------------------------------------------------------------------------- water

def waters(k):
    """What a cell under water has for a floor, and what stands along its edges and in it."""
    for name, kind, floor in (("floor pool", "MUD", DEEP), ("floor shallow", "STONE", SHALLOW)):
        a = k.piece("cistern " + name)
        n = 4
        V = [(-HALF + SPAN * i / n, -HALF + SPAN * j / n, WATER) for j in range(n + 1) for i in range(n + 1)]
        a["water"].add(V, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)], 0, N=np.tile([0.0, 0.0, 1.0], ((n + 1) ** 2, 1)), seed=0.2)
        kc.flat(a, kind, "pool", floor)
        a.beside(floor=False)

    a = k.piece("cistern quay")                                             # along a line that ends the water: its back is that line
    p, cuts = a["band"], np.linspace(-1.55, 1.55, 5) + [0, 0.10, -0.06, 0.07, 0]
    for x0, x1 in zip(cuts[:-1], cuts[1:]):                                  # (it lies on the edge of the floor, and there is mortar behind its joints)
        p.block((x1 - x0 - 0.008, KERB + 0.05, 0.20), ((x0 + x1) / 2, -KERB / 2 + 0.025, -0.088), 0.028)
        p.block((x1 - x0 - 0.010, KERB - 0.05, 0.42), ((x0 + x1) / 2, -KERB / 2 + 0.025, -0.40), 0.02)
    p.block((3.1, 0.07, 0.50), (0, -0.005, -0.248), 0.0, chips=0)
    a.hull.box("floor", "STONE", (0, -KERB / 2, -0.6), (3.1, KERB, 0.6))
    a.beside(floor=False)

    a = k.piece("cistern plinth")                                           # under a column in the water, and where two quays meet
    p = a["band"]
    for x in (-1, 1):
        for y in (-1, 1):
            p.block((PLINTH / 2 - 0.006, PLINTH / 2 - 0.006, 0.22), (x * PLINTH / 4, y * PLINTH / 4, -0.094), 0.026)
    p.block((PLINTH - 0.06, PLINTH - 0.06, 0.44), (0, 0, -0.42), 0.03)
    a.hull.box("floor", "STONE", (0, 0, -0.6), (PLINTH, PLINTH, 0.6))
    a.beside(floor=False)

    a = k.piece("cistern island")                                           # in the midst of the water, for somebody who is to lie dry
    p, r = a["band"], 2.05
    kc.tile(a["wetfloor"], -r + 0.42, r - 0.42, -r + 0.42, r - 0.42)
    for turn in range(4):
        q = kit.Piece(a.seed * 7 + turn)
        cuts = np.linspace(-r, r - 0.42, 6)
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            q.block((x1 - x0 - 0.008, 0.42, 0.20), ((x0 + x1) / 2, -r + 0.21, -0.085), 0.026)
            q.block((x1 - x0 + 0.02, 0.36, 0.42), ((x0 + x1) / 2 - 0.02, -r + 0.02, -0.41), 0.03)                       # (a step, just under the water)
        kc.merge(p, q, turn * math.pi / 2)
    for x in (-1, 1):
        for y in (-1, 1):                                                   # a low post at each corner
            p.block((0.34, 0.34, 0.50), (x * (r - 0.17), y * (r - 0.17), 0.25), 0.03)
            p.turned([(0.10, 0.0), (0.15, 0.05), (0.17, 0.14), (0.12, 0.25), (0.0, 0.31)], (x * (r - 0.17), y * (r - 0.17), 0.49), 12)
            a.hull.box("parapets", "STONE", (x * (r - 0.17), y * (r - 0.17), 0), (0.34, 0.34, 0.75))
    a.hull.box("floor", "STONE", (0, 0, -0.6), (2 * r, 2 * r, 0.6))
    a.beside(floor=False)
