"""The pieces of chapels: the same that a crypt has (kit_crypt.py), so that every plan can be built of these as well (masonry.py says how they fit).

Pale stone and painted plaster, slender pillars of many shafts, black and white marble underfoot, dark oak along the walls. The high places have
ceilings of beams that stand on great arches; their windows are full of leaded glass, and the moon comes through it.
"""
import math

import numpy as np

import graves as g
import kit
import kit_crypt as kc
from masonry import BAND, CLEAR, COURSE, EDGE, HALF, HIGH, LAYER, LOW, MORE, Recut, SPAN, TOP, WALL

# what an arch looks like cut through: hollows and rolls; it is as wide as a band
ROLLS = [(-0.31, 0.16), (-0.31, -0.02), (-0.27, -0.07), (-0.21, -0.05), (-0.18, -0.13), (-0.12, -0.17), (-0.07, -0.14), (-0.045, -0.21), (0.0, -0.24),
         (0.045, -0.21), (0.07, -0.14), (0.12, -0.17), (0.18, -0.13), (0.21, -0.05), (0.27, -0.07), (0.31, -0.02), (0.31, 0.16)]
FRAME = [(-0.10, 0.12), (-0.10, 0.0), (-0.05, -0.045), (0.02, -0.03), (0.05, 0.02), (0.05, 0.12)]                                    # round a window
BAR = [(-0.042, 0.06), (-0.042, -0.02), (-0.014, -0.055), (0.014, -0.055), (0.042, -0.02), (0.042, 0.06)]                         # its tracery
CEILING = TOP + HIGH
PALE = {"stone": "chalk", "carved": "chalk", "rubble": "chalk"}                                                                    # what a crypt's stones are here
FLOOR = {"floor": "marble", "flag": "chalk"}
WAINSCOT = 1.28
SIDES = kc.SIDES


def pieces(k):
    pillars(k)
    ceilings(k)
    arches(k)
    walls(k)
    monuments(k)
    wides(k)
    uppers(k)
    ways(k)
    kc.floors(k, "chapel", FLOOR)


# --------------------------------------------------------------------------------------------------------- flat walls

def fill(at, step):
    """Those places, and more between them so that none is farther from the next than ``step``."""
    at = sorted({round(float(v), 4) for v in at})
    out = [at[0]]
    for a, b in zip(at[:-1], at[1:]):
        n = max(1, math.ceil((b - a) / step - 0.25))
        out += [a + (b - a) * (i + 1) / n for i in range(n)]
    return out


def plane(p, x0, x1, z0, z1, y=-BAND, holes=(), step=0.45, mat=0):
    """A flat wall that looks toward -y. holes: each {"low": where it begins, "top": the line of its top, points (x, z) from left to right}."""
    V, F = [], []
    X = fill([x0, x1, *[x for h in holes for x, _ in h["top"] if x0 < x < x1]], step)
    for a, b in zip(X[:-1], X[1:]):
        runs = [(z0, z0, z1, z1)]
        for h in holes:
            t = np.asarray(h["top"], float)
            if a < t[0, 0] - 1e-5 or b > t[-1, 0] + 1e-5:
                continue
            ta, tb, low, left = np.interp(a, t[:, 0], t[:, 1]), np.interp(b, t[:, 0], t[:, 1]), h["low"], []
            for q in runs:
                if low >= max(q[2:]) or max(ta, tb) <= min(q[:2]):
                    left.append(q)
                    continue
                if low > max(q[:2]) + 1e-5:
                    left.append((q[0], q[1], low, low))
                if min(q[2:]) > min(ta, tb) + 1e-5:
                    left.append((min(ta, q[2]), min(tb, q[3]), q[2], q[3]))
            runs = left
        for la, lb, ha, hb in runs:
            n = max(1, round((ha - la + hb - lb) / 2 / step))
            for i in range(n):
                u, v = i / n, (i + 1) / n
                F.append(tuple(range(len(V), len(V) + 4)))
                V += [(a, y, la + (ha - la) * u), (b, y, lb + (hb - lb) * u), (b, y, lb + (hb - lb) * v), (a, y, la + (ha - la) * v)]
    return p.add(V, F, mat, N=np.tile([0.0, -1.0, 0.0], (len(V), 1)), seed=0.0)


def reveal(p, hole, y0, y1, sill=True, mat=0):
    """How thick a wall is, seen in such a hole."""
    t, low = np.asarray(hole["top"], float), hole["low"]
    side = lambda x, a, b: [(x, z) for z in np.linspace(a, b, max(2, round(abs(b - a) / 0.5) + 1))]
    line = np.array(side(t[0, 0], low, t[0, 1])[:-1] + [tuple(q) for q in t] + side(t[-1, 0], t[-1, 1], low)[1:])
    V = [(x, y, z) for y in (y0, y1) for x, z in line]
    n = len(line)
    p.add(V, [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)], mat, seed=0.0)
    if sill:
        p.add([(t[0, 0], y0, low), (t[-1, 0], y0, low), (t[-1, 0], y1, low), (t[0, 0], y1, low)], [(0, 1, 2, 3)], mat, seed=0.0)


def arched(x, wide, low, spring, rise, n=11):
    """A pointed hole: its middle, how wide, where it begins, where its arch begins, how much higher that goes."""
    return {"low": low, "top": [(x - wide / 2 + s, spring + h) for s, h in kit.pointed(wide, rise, n)]}


def outline(hole):
    """All round it, from its foot on the left to its foot on the right."""
    t = hole["top"]
    return [(t[0][0], hole["low"]), *t, (t[-1][0], hole["low"])]


def moulding(p, line, y, section, joints=0):
    p.rib(section, [(x, y, z) for x, z in line], 0, joints, up=(0, 1, 0))


def course(p, z, wide=SPAN, gaps=(), y=-BAND):
    """A moulding along the wall at that height, but not across these: (from, to)."""
    runs, x = [], -wide / 2
    for a, b in sorted(gaps):
        runs.append((x, a))
        x = b
    for a, b in runs + [(x, wide / 2)]:
        if b - a > 0.2:
            p.rib([(0.05, 0.05), (-0.05, 0.05), (-0.085, 0.02), (-0.085, -0.01), (-0.04, -0.05), (0.05, -0.07)], [(a, y, z), (b, y, z)], 0, 4)


def wainscot(a, x0, x1, high=WAINSCOT, y=-BAND):
    """Dark oak panels along the foot of a wall."""
    p, mid, wide = a["oak"], (x0 + x1) / 2, x1 - x0
    n = max(1, round(wide / 0.60))
    p.block((wide, 0.03, high - 0.04), (mid, y - 0.015, high / 2), 0.004, chips=0)
    p.block((wide, 0.075, 0.15), (mid, y - 0.037, 0.075), 0.012)
    p.block((wide, 0.055, 0.12), (mid, y - 0.027, high - 0.10), 0.010)
    p.block((wide, 0.105, 0.045), (mid, y - 0.050, high - 0.012), 0.012)
    for i in range(n + 1):
        x = x0 + wide * i / n
        p.block((0.095, 0.052, high - 0.28), (min(x1 - 0.048, max(x0 + 0.048, x)), y - 0.026, high / 2 - 0.01), 0.010)
    for i in range(n):                                                      # each panel is carved like folded linen
        x = x0 + wide * (i + 0.5) / n
        w = wide / n - 0.13
        for j in range(3):
            p.block((w / 3 - 0.012, 0.030, high - 0.36), (x + (j - 1) * w / 3, y - 0.036, high / 2 - 0.01), 0.012, chips=0)


def dado(a, wide=SPAN, courses=3, gaps=()):
    """The foot of a wall in squared stone, with a moulding on it."""
    kit.wall(a["chalk"], wide, courses * COURSE, (-wide / 2, -BAND - 0.015, 0), None, COURSE, 0.35, [(x + wide / 2, y + wide / 2, -0.01, courses * COURSE + 0.01) for x, y in gaps], bevel=0.014)
    course(a["chalk"], courses * COURSE + 0.03, wide, gaps, -BAND)


def plain(a, holes=(), wide=SPAN, low=0.0, high=LAYER, foot="oak", gaps=()):
    """A plastered wall with its mouldings. foot: "oak", "stone", or none; gaps: where neither that nor a moulding goes."""
    plane(a["plaster"], -wide / 2, wide / 2, low, high, holes=holes)
    if foot == "oak":
        x = -wide / 2
        for u, v in [*sorted(gaps), (wide / 2, 0)]:
            if u - x > 0.25:
                wainscot(a, x, u)
            x = v
    elif foot == "stone":
        dado(a, wide, 3, gaps)
    if low < TOP < high:
        course(a["chalk"], TOP - 0.06, wide, [(min(x for x, _ in h["top"]) - 0.06, max(x for x, _ in h["top"]) + 0.06) for h in holes if h["low"] < TOP < max(z for _, z in h["top"])] + [q for q in gaps if len(q) > 2])


# ------------------------------------------------------------------------------------------------------------ windows

def foil(p, x, z, r, y, thick=0.034, leaves=4):
    """A round of tracery: a ring, and so many small ones in it."""
    big = r > 0.24
    ring = lambda u, v, q, t, n, k: p.tube([(u + q * math.cos(b), y, v + q * math.sin(b)) for b in np.linspace(0, 2 * np.pi, n + 1)], t, k, 0, seed=0.3, ends=False)
    ring(x, z, r, thick, 20 if big else 14, 6 if big else 5)
    for i in range(leaves):
        b = i * 2 * math.pi / leaves
        ring(x + 0.46 * r * math.cos(b), z + 0.46 * r * math.sin(b), 0.40 * r, thick * 0.55, 11 if big else 8, 5 if big else 4)


def window(a, x, z, wide, high, lights=2, rise=None, deep=0.24, moon=0.0, glass=True, y=-BAND):
    """A pointed window full of tracery, the moon behind its glass (or none at all: glass False). Gives back the hole that the wall is to have for it."""
    p = a["chalk"]
    rise = rise or wide * 0.95
    spring = z + high - rise
    hole = arched(x, wide, z, spring, rise)
    reveal(p, hole, y, y + deep + 0.03)
    moulding(p, outline(hole), y - 0.01, [(u * (1 if wide > 0.8 else 0.7), v) for u, v in FRAME], 0)
    p.block((wide + 0.34, 0.20, 0.09), (x, y - 0.035, z - 0.045), 0.014, (0.14, 0, 0))
    w, back = wide / lights, y + deep - 0.06
    small = w * 0.92
    for i in range(1, lights):
        moulding(p, [(x - wide / 2 + i * w, z), (x - wide / 2 + i * w, spring + 0.02)], back, BAR)
    for i in range(lights):                                                 # each light has a head of its own
        q = kit.pointed(w, small, 6)
        moulding(p, [(x - wide / 2 + i * w + s, spring + h) for s, h in q], back, BAR)
    if lights == 2:
        foil(p, x, spring + rise * 0.585, wide * 0.165, back - 0.005)
    elif lights == 3:
        foil(p, x, spring + rise * 0.70, wide * 0.130, back - 0.005)
        for s in (-1, 1):
            foil(p, x + s * wide * 0.170, spring + rise * 0.42, wide * 0.112, back - 0.005)
    if glass:
        for i in range(lights):
            u0, u1 = x - wide / 2 + i * w, x - wide / 2 + (i + 1) * w
            v = [(u0, y + deep, z), (u1, y + deep, z), (u1, y + deep, z + high), (u0, y + deep, z + high)]
            t = [(0, 0), (1, 0), (1, 1), (0, 1)] if i % 2 == 0 else [(1, 0), (0, 0), (0, 1), (1, 1)]
            a["glazing"].add(v, [(0, 1, 2, 3)], 0, UV=[t], N=np.tile([0.0, -1.0, 0.0], (4, 1)), seed=0.0)
        ir = a["iron"]
        for v in np.arange(z + 0.42, spring + 0.1, 0.42):
            ir.block((wide, 0.012, 0.026), (x, back + 0.035, v), 0.003, chips=0)
        if moon:
            a.moon((x, y + deep - 0.13, z + high * 0.55), (-0.10, -1, -0.92), moon, 0.45)
    else:
        plane(a["plaster"], x - wide / 2 - 0.02, x + wide / 2 + 0.02, z - 0.02, z + high + 0.02, y + deep)
    return hole


def quarries(path, seed=0, w=512, h=1536):
    """The glass of such a window by moonlight: small panes, a border, three rounds with a flower of glass in each. Cold, and most of its colour gone."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    y = h - 1 - y
    edge = np.minimum(np.minimum(x, w - 1 - x), np.minimum(y, h - 1 - y))
    # the panes, each a lozenge
    a, b = 86.0, 122.0
    u, v = x / a + y / b, x / a - y / b
    i, k = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - k
    lead = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv)) * a * 0.82
    who = rng.random((64, 64, 3))[i % 64, k % 64]
    pal = np.array([[0.50, 0.68, 0.80], [0.40, 0.60, 0.78], [0.60, 0.74, 0.78], [0.34, 0.52, 0.74], [0.52, 0.66, 0.62]])
    col = pal[(who[..., 0] * 5).astype(int)] * (0.45 + 0.75 * who[..., 1:2])
    col[who[..., 2] > 0.955] = [0.035, 0.05, 0.085]                          # (that one is gone)
    # a border of blue and red
    rim = edge < 46
    n = np.floor(np.where(np.minimum(x, w - 1 - x) < np.minimum(y, h - 1 - y), y, x) / 64).astype(int)
    c = np.array([[0.10, 0.20, 0.52], [0.42, 0.09, 0.09], [0.16, 0.30, 0.58], [0.40, 0.44, 0.36]])[(n * 7 + 3) % 4] * (0.6 + 0.6 * rng.random(64)[n % 64])[..., None]
    col = np.where(rim[..., None], c, col)
    along = np.where(np.minimum(x, w - 1 - x) < np.minimum(y, h - 1 - y), y, x)
    lead = np.where(rim, np.minimum(np.minimum(np.abs(edge - 46), edge + 3), np.minimum(along % 64, 64 - along % 64)), np.minimum(lead, np.abs(edge - 46)))
    # the rounds
    for j, at in enumerate((0.20, 0.50, 0.80)):
        dx, dy = x - w / 2, y - at * h
        r, t = np.hypot(dx, dy), np.arctan2(dy, dx)
        inside = r < 158
        petals = 74 + 50 * np.abs(np.cos((3 if j == 1 else 2) * t))
        ring_, flower, heart = r > 134, r < petals, r < 30
        c = np.where(ring_[..., None], [0.42, 0.10, 0.09], np.where(heart[..., None], [0.85, 0.72, 0.42], np.where(flower[..., None], [0.62, 0.74, 0.80], [0.07, 0.15, 0.46])))
        s = np.floor((t + np.pi) / (2 * np.pi) * 12).astype(int) % 12
        c = c * (0.6 + 0.55 * rng.random((3, 12)))[np.where(ring_, 0, np.where(flower, 1, 2)), s][..., None]
        spoke = np.abs(((t + np.pi) / (2 * np.pi) * 12) % 1 - 0.5)
        near = np.minimum.reduce([np.abs(r - 158), np.abs(r - 134), np.abs(r - petals), np.abs(r - 30), np.where((ring_ | flower) & ~heart, (0.5 - spoke) * 2 * np.pi * r / 12, 99.0)])
        col = np.where(inside[..., None], c, col)
        lead = np.where(inside, near, np.minimum(lead, np.abs(r - 158)))
    col = col * np.clip((lead - 3.2) / 3.0, 0, 1)[..., None]
    # the moon stands behind its upper half; old glass is not even
    ground = kit.noise(np.stack([x.ravel()[::16], y.ravel()[::16], 0 * x.ravel()[::16]], 1) / 90.0, 1.0, 3, seed)
    ground = np.repeat(ground, 16)[:w * h].reshape(h, w)
    col = col * ((0.45 + 0.75 * np.exp(-((y / h - 0.66) / 0.36) ** 2)) * (1 + 0.16 * ground))[..., None]
    return kit.save_picture(path, np.clip(col, 0, 1))


# ------------------------------------------------------------------------------------------------------------ pillars

def cluster(p, axis, slant, height=TOP, top=1.02):
    """A pillar of eight shafts in one: four toward the arches (how far out, how thick), four between them; a ring half way up, a capital in leaf, a square top."""
    t = np.sort(np.concatenate([i * np.pi / 4 + np.array([-0.392, -0.27, -0.12, 0.12, 0.27]) for i in range(8)]))

    def out(b):
        r = 0.0
        for i in range(8):
            d, q = axis if i % 2 == 0 else slant
            f = b - i * np.pi / 4
            c = math.cos(f)
            e = q * q - (d * math.sin(f)) ** 2
            if c > 0 and e > 0:
                r = max(r, d * c + math.sqrt(e))
        return r

    R = np.array([out(b) for b in t])
    big, even = R.max(), R.mean() * 1.02
    p.turned([(big * 1.42, 0.0), (big * 1.42, 0.16), (big * 1.30, 0.20), (0.0, 0.20)], n=8, spin=np.pi / 8, flat=True)
    h = height
    prof = [(0.18, 1.30, 0.5), (0.25, 1.30, 0.5), (0.30, 1.12, 0.25), (0.35, 1.20, 0.2), (0.40, 1.0, 0.0), (h * 0.5 - 0.07, 1.0, 0.0), (h * 0.5 - 0.04, 1.13, 0.1), (h * 0.5 + 0.01, 1.13, 0.1), (h * 0.5 + 0.04, 1.0, 0.0),
            (h - 0.60, 1.0, 0.0), (h - 0.57, 1.12, 0.1), (h - 0.53, 1.0, 0.05), (h - 0.36, 1.05, 0.3), (h - 0.20, 1.28, 0.7), (h - 0.13, 1.34, 0.8)]
    p.loft([[((R[i] * (1 - m) + even * m) * s * math.cos(b), (R[i] * (1 - m) + even * m) * s * math.sin(b), z) for i, b in enumerate(t)] for z, s, m in prof], 0)
    p.block((top, top, 0.13), (0, 0, h - 0.065), 0.030)
    for i in range(8):                                                      # leaves that curl over
        b = (i + 0.5) * np.pi / 4
        d = np.array([math.cos(b), math.sin(b), 0])
        p.tube([d * even * 1.02 + [0, 0, h - 0.48], d * even * 1.16 + [0, 0, h - 0.32], d * even * 1.42 + [0, 0, h - 0.19], d * even * 1.50 + [0, 0, h - 0.24]], [0.030, 0.042, 0.046, 0.030], 5, 0)


def pillars(k):
    a = k.piece("chapel column")
    cluster(a["chalk"], (0.150, 0.105), (0.120, 0.105), top=0.98)
    a.hull.post("columns", "STONE", (0, 0, 0), 0.32, TOP - 0.2)
    a.hull.box("columns", "STONE", (0, 0, TOP - 0.2), (1.0, 1.0, 0.3), under=True)
    for name, sides in (("", ""), (" 1", "s"), (" 2", "se"), (" 2 across", "ew"), (" 3", "ews")):
        a = k.piece("chapel pier" + name)
        cluster(a["chalk"], (0.355, 0.135), (0.330, 0.125), top=1.06)
        a.hull.box("columns", "STONE", (0, 0, 0), (0.70, 0.70, TOP))
        for s in sides:
            x, y = SIDES[s]
            a.hull.box("columns", "STONE", (0.42 * x, 0.42 * y, 0), (0.34, 0.34, TOP - 0.1))
        a.beside(*[((min(0.3 * x, 2.1 * x) - 0.3 * abs(y), min(0.3 * y, 2.1 * y) - 0.3 * abs(x), 0), (max(0.3 * x, 2.1 * x) + 0.3 * abs(y), max(0.3 * y, 2.1 * y) + 0.3 * abs(x), 5)) for n, (x, y) in SIDES.items() if n not in sides])
    a = k.piece("chapel lesene")                                            # three slim shafts on a wide wall, up to its ceiling
    p = a["chalk"]
    p.block((0.66, 0.30, 0.22), (0, -BAND - 0.06, 0.11), 0.03)
    for x, r, y in ((-0.17, 0.075, -0.03), (0.17, 0.075, -0.03), (0.0, 0.11, -0.09)):
        p.turned([(r * 1.5, 0.2), (r * 1.5, 0.27), (r * 1.1, 0.33), (r, 0.37), (r, TOP - 0.12), (r * 1.35, TOP - 0.08), (r * 1.35, TOP - 0.03), (r, TOP), (r, LAYER - 0.35), (r * 1.2, LAYER - 0.31), (r, LAYER - 0.27), (r * 1.6, LAYER - 0.07)], (x, -BAND + y, 0), 10)
    p.block((0.72, 0.36, 0.10), (0, -BAND - 0.07, LAYER - 0.02), 0.03)
    a.hull.box("columns", "STONE", (0, -BAND - 0.02, 0), (0.62, 0.26, LAYER))
    a.beside(WALL(z=8))


# ----------------------------------------------------------------------------------------------------------- ceilings

def timber(a, wide, deep, gone=()):
    """The ceiling over a high place: beams both ways, boards on them, a brace in each corner. It looks the same from all four sides. gone: these of its squares, for the roof has come in."""
    p, z = a["oak"], CEILING - 0.02
    nx, ny = 3, 3 if deep > 3 else 1
    X, Y = np.linspace(-wide, wide, nx + 1), np.linspace(-deep, deep, ny + 1)
    lost = lambda i, j: (i, j) in gone
    for j, y in enumerate(Y):                                               # the great beams
        at = y - np.sign(y) * 0.13 * (j in (0, ny))
        p.block((2 * wide + 0.1, 0.27, 0.34), (0, at, z - 0.06), 0.035)
    for i, x in enumerate(X):
        at = x - np.sign(x) * 0.13 * (i in (0, nx))
        for j in range(ny):
            p.block((0.27, Y[j + 1] - Y[j] + 0.02, 0.32), (at, (Y[j] + Y[j + 1]) / 2, z - 0.055), 0.035)
    for i in range(nx):
        for j in range(ny):
            cx, cy, w, d = (X[i] + X[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2, X[i + 1] - X[i], Y[j + 1] - Y[j]
            if lost(i, j):
                continue
            p.block((w, 0.12, 0.14), (cx, cy, z + 0.02), 0.02, chips=0)
            p.block((0.12, d, 0.13), (cx, cy, z + 0.018), 0.02, chips=0)
            p.turned([(0.12, 0.05), (0.13, 0.0), (0.09, -0.05), (0.04, -0.075), (0.0, -0.08)][::-1], (cx, cy, z - 0.05), 8)
            n = 7
            for b in range(n):                                              # boards, and one that has slipped
                x = cx + w * ((b + 0.5) / n - 0.5)
                off = p.cut()
                v = [(x - w / n / 2, cy - d / 2, z + 0.10), (x + w / n / 2, cy - d / 2, z + 0.10), (x + w / n / 2, cy + d / 2, z + 0.10), (x - w / n / 2, cy + d / 2, z + 0.10)]
                p.add(v, [(3, 2, 1, 0)], 0, UV=[[(v[c][0] + off[0], v[c][1] + off[1]) for c in (3, 2, 1, 0)]], N=np.tile([0.0, 0.0, -1.0], (4, 1)))
    ch = a["chalk"]
    for s in (-1, 1):                                                       # a shaft in every corner, and a curved brace from that to where the beams meet
        for t in (-1, 1):
            c = np.array([s * (wide - 0.10), t * (deep - 0.10), 0.0])
            ch.turned([(0.075, 0.0), (0.075, 1.30), (0.10, 1.34), (0.08, 1.38), (0.17, 1.60), (0.19, 1.66), (0.0, 1.66)], c + [0, 0, TOP], 10)
            goal = np.array([s * (wide - (1.9 if deep > 3 else 1.15)), t * (deep - (1.9 if deep > 3 else 0.9)), z - 0.20])
            foot = c + [0, 0, TOP + 1.68]
            q = [foot + (goal - foot) * [1 - math.cos(u), 1 - math.cos(u), math.sin(u)] for u in np.linspace(0, np.pi / 2, 8)]
            p.rib([(-0.09, 0.11), (-0.09, -0.11), (0.09, -0.11), (0.09, 0.11)], q, 0, 0, up=(-t * 0.7, s * 0.7, 0.02))
    a.hull.box("vault", "STONE", (0, 0, CEILING - 0.26), (2 * wide + 0.1, 2 * deep + 0.1, 0.56), under=True)


def ruin(a, X, Y):
    """Over a square whose boards are gone: rafters, slates that still hold, and the night."""
    p, z = a["oak"], CEILING
    x0, x1, y0, y1 = *X, *Y
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i in range(5):
        x = x0 + (x1 - x0) * (i + 0.5) / 5
        if i != 2:
            p.block((0.10, y1 - y0 + 0.4, 0.14), (x, cy, z + 0.78 + 0.05 * math.sin(i * 2.1)), 0.012, (0, 0, a.rng.normal(0, 0.03)))
    p.block((0.12, 1.5, 0.15), (cx + 0.1, y0 + 0.62, z + 0.28), 0.012, (0.62, 0.0, 0.2))                       # (that one has broken)
    p.block((0.09, 1.7, 0.11), (x0 + 0.55, cy + 0.2, z - 0.42), 0.012, (-1.02, 0.1, 0.3))
    d = a["dark"]
    for u, v in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        q = [(*u, z + 0.05), (*v, z + 0.05), (*v, z + 1.5), (*u, z + 1.5)]
        d.add(q, [(0, 1, 2, 3)], 0, seed=0.0)
        d.add(q, [(3, 2, 1, 0)], 0, seed=0.0)
    a["night"].add([(x0, y0, z + 1.45), (x1, y0, z + 1.45), (x1, y1, z + 1.45), (x0, y1, z + 1.45)], [(3, 2, 1, 0)], 0, seed=0.0)
    r = min(x1 - x0, y1 - y0) / 2 * 0.86
    a.moon((cx + 0.2, cy - 0.1, z + 1.25), (-0.18, 0.10, -1), 62.0 * r, 0.5)
    a.spot("moon", cx, cy, z, (0, -1), r)


def ceilings(k):
    for name, hole, cross in (("chapel vault", None, True), ("chapel vault plain", None, False), ("chapel vault open", (0.25, -0.15, 0.85), True)):
        a = k.piece(name)
        g.bay(a["plaster chalk"], -EDGE, EDGE, -EDGE, EDGE, TOP, LOW, 0, 1, 10 if hole else 6, hole, cross, kc.LAP)
        kc.lid(a.hull, EDGE, EDGE, LOW)
        if hole:
            kc.sky(a, hole, TOP + LOW, 0.75)
        elif cross:                                                         # a flower of stone where the ribs meet
            p = a["chalk"]
            p.turned([(0.0, -0.15), (0.05, -0.145), (0.075, -0.10), (0.17, -0.09), (0.20, -0.04), (0.19, 0.03)], (0, 0, TOP + LOW - 0.02), 14)
            for i in range(8):
                b = i * np.pi / 4
                p.turned([(0.0, -0.045), (0.036, -0.03), (0.045, 0.0)], (0.125 * math.cos(b), 0.125 * math.sin(b), TOP + LOW - 0.12), 6)
    wide = EDGE + HALF
    for name, deep, gone in (("wide vault", EDGE, ()), ("wide vault open", EDGE, ((1, 0),)), ("great vault", wide, ()), ("great vault open", wide, ((1, 1), (2, 1)))):
        a = k.piece("chapel " + name)
        timber(a, wide, deep, gone)
        if gone:
            X, Y = np.linspace(-wide, wide, 4), np.linspace(-deep, deep, (3 if deep > 3 else 1) + 1)
            i0, i1 = min(i for i, _ in gone), max(i for i, _ in gone) + 1
            ruin(a, (X[i0] + 0.02, X[i1] - 0.02), (Y[gone[0][1]] + 0.02, Y[gone[0][1] + 1] - 0.02))


# ------------------------------------------------------------------------------------------------------------- arches

def both(a, key, f):
    """The same on both sides of a line: f(model) makes what looks toward -y."""
    for turn in (0, 1):
        q = kit.Piece(a.seed * 31 + turn)
        f(q)
        kc.merge(a[key], q, math.pi * turn)


def arches(k):
    a = k.piece("chapel arch")
    g.across(a["chalk"], (-EDGE, 0), (EDGE, 0), TOP, LOW, 0, 7, ROLLS, True)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("chapel arch under")
    g.across(a["chalk"], (-EDGE, 0), (EDGE, 0), TOP, LOW, 0, 7, ROLLS, True)
    both(a, "plaster", lambda q: plane(q, -HALF, HALF, TOP, LAYER, -BAND, [arched(0, CLEAR, TOP - 1, TOP, LOW, 14)]))
    a.hull.box("walls", "STONE", (0, 0, TOP + LOW - 0.1), (SPAN, 2 * BAND, LAYER - TOP - LOW + 0.1), under=True)
    kc.arch_hull(a.hull, EDGE, LOW)
    a = k.piece("chapel wide arch")                                         # it carries the ceiling: a wall stands on it up to that
    half, rise = EDGE + HALF, HIGH - 0.45
    g.across(a["chalk"], (-half, 0), (half, 0), TOP, rise, 0, 15, ROLLS, True)
    both(a, "plaster", lambda q: plane(q, -SPAN, SPAN, TOP, CEILING + 0.06, -BAND, [arched(0, 2 * half, TOP - 1, TOP, rise, 14)]))

    def rounds(q):
        for s in (-1, 1):
            foil(q, s * 2.95, TOP + 3.30, 0.46, -BAND - 0.015, 0.038)

    both(a, "chalk", rounds)
    kc.arch_hull(a.hull, half, rise)


# -------------------------------------------------------------------------------------------------------------- walls

def walls(k):
    a = k.piece("chapel wall")
    plain(a)
    kc.solid(a)
    a.beside(WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
    a = k.piece("chapel wall 2")
    plain(a, foot="stone")
    kc.solid(a)
    a.beside(WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
    a = k.piece("chapel blind arches")                                      # a bench of stone, and three arches over it
    p = a["chalk"]
    plain(a, foot="")
    for x0, x1 in zip(np.linspace(-HALF, HALF, 5)[:-1], np.linspace(-HALF, HALF, 5)[1:]):
        p.block((x1 - x0 - 0.008, 0.46, 0.11), ((x0 + x1) / 2, -BAND - 0.17, 0.395), 0.022)
        p.block((x1 - x0 - 0.010, 0.36, 0.33), ((x0 + x1) / 2, -BAND - 0.12, 0.165), 0.02)
    for x in (-1.22, 0.0, 1.22):
        kc.arcade(p, x, 0.45, 1.06, 1.20, 0.92, big=1.1)
        foil(p, x, 1.98, 0.20, -BAND - 0.02, 0.026)
    kc.solid(a)
    a.hull.box("walls", "STONE", (0, -BAND - 0.15, 0), (SPAN, 0.42, 0.45))
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))
    a = k.piece("chapel broken wall")
    kc.broken(Recut(a, PALE))
    a = k.piece("chapel high window")                                       # nothing stands behind such a wall
    plain(a, [window(a, 0.0, 1.86, 1.72, 2.78, 2, moon=150.0)], foot="oak")
    kc.solid(a)
    a.beside()


def tablet(a, x, z, wide, high, dark=True):
    """A stone in a wall for somebody: his name, a border, a skull with wings over it, an urn on top."""
    p = a["chalk"]
    y = -BAND
    a["slate" if dark else "marble"].block((wide, 0.05, high), (x, y - 0.02, z + high / 2), 0.008)
    for s in (-1, 1):
        p.block((0.09, 0.10, high + 0.10), (x + s * (wide / 2 + 0.045), y - 0.04, z + high / 2), 0.016)
        p.block((0.14, 0.14, 0.16), (x + s * (wide / 2 + 0.045), y - 0.05, z - 0.08), 0.03)
    p.block((wide + 0.32, 0.17, 0.07), (x, y - 0.07, z + high + 0.08), 0.02)
    p.block((wide + 0.24, 0.13, 0.06), (x, y - 0.055, z - 0.02), 0.02)
    p.slab([(-wide / 2 - 0.12, 0), (wide / 2 + 0.12, 0), (wide * 0.22, 0.20), (0, 0.27), (-wide * 0.22, 0.20)], 0.10, 0.012, (x, y - 0.045, z + high + 0.11))
    n = max(3, int(high / 0.13))
    for i in range(n):                                                      # what is written on it
        w = wide * (0.66 if i % 3 else 0.48) * a.rng.uniform(0.85, 1.0)
        a["dark"].block((w, 0.006, 0.022), (x, y - 0.046, z + high - 0.22 - i * (high - 0.30) / n), 0.001, chips=0)


def monuments(k):
    """Walls where the great of the place are remembered."""
    a = k.piece("chapel niches 1")
    plain(a, foot="stone")
    tablet(a, 0.0, 1.62, 0.92, 1.15)
    g.urn(a["chalk"], (0.0, -BAND - 0.09, 3.10), 0.72)
    for s in (-1, 1):
        tablet(a, s * 1.34, 1.72, 0.52, 0.70, s > 0)
        g.skull(a["bone"], (s * 1.34, -BAND - 0.11, 2.60), (0.05, 0.0, s * 0.2), 0.8, 0, 260, False, fine=0.6)
    kc.solid(a)
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))

    a = k.piece("chapel niches 2")                                          # a saint of stone, and candles that somebody still lights
    p = a["chalk"]
    hole = arched(0.0, 1.10, 0.90, 2.35, 1.00)
    plain(a, [hole], foot="stone", gaps=[(-0.72, 0.72)])
    kit.wall(p, 1.44, 2 * COURSE, (-0.72, -BAND - 0.015, 0), None, COURSE, 0.35, bevel=0.014)
    reveal(p, hole, -BAND, 0.02)
    plane(a["plaster"], -0.6, 0.6, 0.85, 3.4, 0.02)
    moulding(p, outline(hole), -BAND - 0.02, [(u * 1.2, v) for u, v in FRAME], 7)
    p.block((1.50, 0.52, 0.12), (0, -BAND + 0.02, 0.88), 0.025)
    p.block((1.20, 0.30, 0.10), (0, -BAND - 0.06, 0.78), 0.025)
    g.mourner(p, (0.0, -BAND + 0.10, 0.76), 0.0, 0.86, 0, 2200, bowl=False)
    f = []
    for x, n in ((-0.52, 4), (0.54, 5)):
        tapers(a, (x, -BAND - 0.12, 0.94), n, 0.09, f)
    a.candles(f, 15.0, 0.16)
    kc.solid(a)
    a.beside(((-2.6, 0.3, 0), (2.6, 0.6, 5)))

    a = k.piece("chapel niches 3")                                          # behind bars: small houses of gold with the bones of holy men in them
    p = a["chalk"]
    hole = {"low": 1.0, "top": [(-0.95, 2.05), (0.95, 2.05)]}
    plain(a, [hole], foot="stone", gaps=[(-1.10, 1.10)])
    kit.wall(p, 2.20, 2 * COURSE, (-1.10, -BAND - 0.015, 0), None, COURSE, 0.35, bevel=0.014)
    reveal(p, hole, -BAND, 0.0)
    plane(a["oak"], -1.0, 1.0, 0.95, 2.1, 0.0)
    moulding(p, outline(hole), -BAND - 0.02, FRAME, 0)
    p.block((2.24, 0.24, 0.13), (0, -BAND - 0.03, 0.93), 0.025)
    q = a["gilt"]
    for i, x in enumerate((-0.56, 0.02, 0.58)):
        w, h, d = (0.40, 0.24, 0.18) if i != 1 else (0.46, 0.34, 0.20)
        y = -BAND + 0.17
        q.block((w, d, h), (x, y, 1.0 + 0.05 + h / 2), 0.008, chips=0)
        q.block((w + 0.05, d + 0.05, 0.04), (x, y, 1.03), 0.008, chips=0)
        q.slab([(-d / 2 - 0.02, 0), (d / 2 + 0.02, 0), (0, d * 0.75)], w + 0.03, 0.004, (x, y, 1.05 + h), (0, 0, math.pi / 2))
        for u in (-1, 0, 1):
            q.turned([(0.0, 0.05), (0.018, 0.03), (0.010, 0.0), (0.012, -0.02)][::-1], (x + u * w * 0.44, y, 1.05 + h + d * 0.75), 6)
            a["dark"].block((w * 0.16, 0.004, h * 0.56), (x + u * w * 0.30, y - d / 2 - 0.001, 1.05 + h * 0.46), 0.001, chips=0)
    g.skull(a["bone"], (-0.27, -BAND + 0.12, 1.09), (0.05, 0, 0.3), 0.95, 0, 300, False, fine=0.6)
    ir = a["iron"]
    for i in range(8):
        x = -0.95 + 1.9 * (i + 0.5) / 8
        ir.tube([(x, -BAND + 0.03, 0.98), (x, -BAND + 0.03, 2.07)], 0.011, 5, 0)
    for z in (1.32, 1.74):
        ir.block((1.92, 0.014, 0.032), (0, -BAND + 0.03, z), 0.003, chips=0)
    f = []
    for x in (-0.80, -0.64, 0.70, 0.86):
        tapers(a, (x, -BAND - 0.09, 1.0), 1, 0.02, f)
    a.candles(f, 13.0, 0.10)
    kc.solid(a)
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))

    a = k.piece("chapel niches 4")                                          # where one confessed
    plain(a, foot="stone", gaps=[(-1.18, 1.18)])
    booth(a)
    kc.solid(a)
    a.hull.box("walls", "WOOD", (0, -BAND - 0.24, 0), (2.30, 0.50, 2.75))
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))

    a = k.piece("chapel wall tomb")                                         # one of the great lies on his own tomb, in stone
    tomb(a)
    a = k.piece("chapel candle wall")
    votive(a)


def tapers(a, at, n, spread=0.12, flames=None, tall=(0.06, 0.24)):
    """Candles that stand together, simple ones (graves.candles has finer ones). Adds each flame's place to ``flames``."""
    at, p, rng = np.asarray(at, float), a["wax"], a.rng
    for i in range(n):
        t, d = rng.uniform(0, 6.3), spread * math.sqrt((i + 0.3) / n)
        r, h = rng.uniform(0.015, 0.026), rng.uniform(*tall)
        c = at + [math.cos(t) * d, math.sin(t) * d * 0.7, 0]
        p.turned([(r * 1.7, 0), (r * 1.15, 0.012), (r, h * 0.8), (r * 1.08, h - 0.004), (r * 0.7, h), (0, h - 0.008)], c, 8, 0)
        if flames is not None:
            flames.append((c + [0, 0, h + 0.012], rng.uniform(0.035, 0.055)))


def booth(a):
    """A confessional of oak: a door in its middle, a curtain on either side."""
    p, y, d = a["oak"], -BAND, 0.46
    for x in (-1.10, -0.40, 0.40, 1.10):
        p.block((0.12, d, 2.40), (x, y - d / 2, 1.20), 0.016)
        p.block((0.16, 0.08, 0.20), (x, y - d - 0.01, 0.10), 0.016)
        p.block((0.16, 0.08, 0.12), (x, y - d - 0.01, 2.26), 0.016)
    p.block((2.40, d + 0.10, 0.10), (0, y - d / 2 - 0.02, 2.42), 0.02)
    p.block((2.52, d + 0.20, 0.07), (0, y - d / 2 - 0.05, 2.50), 0.025)
    p.block((2.20, d, 0.06), (0, y - d / 2, 0.06), 0.01)
    p.slab([(-0.62, 0), (0.62, 0), (0.16, 0.30), (0, 0.36), (-0.16, 0.30)], 0.09, 0.012, (0, y - d + 0.02, 2.53))
    p.block((0.05, 0.05, 0.34), (0, y - d + 0.02, 3.02), 0.008)
    p.block((0.20, 0.05, 0.05), (0, y - d + 0.02, 3.07), 0.008)
    p.block((0.70, 0.04, 2.12), (0, y - d + 0.05, 1.16), 0.006)              # the door, a grating in it
    for z in (0.22, 1.10, 2.10):
        p.block((0.70, 0.03, 0.10), (0, y - d + 0.02, z), 0.008)
    for i in range(4):
        for t in (0.75, -0.75):
            p.block((0.022, 0.018, 0.80), (-0.21 + 0.14 * i, y - d + 0.02, 1.60), 0.003, (0, t, 0), chips=0)
    q = a["cloth"]
    for s in (-1, 1):                                                        # the curtains, drawn to a gap
        n, m = 14, 4
        V = []
        for j in range(m + 1):
            for i in range(n + 1):
                u, v = i / n, j / m
                V.append((s * (0.47 + 0.50 * u), y - d + 0.09 + 0.028 * math.sin(u * 27) * (1 - 0.3 * v), 0.16 + 2.10 * v))
        F = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(m) for i in range(n)]
        q.add(V, F if s > 0 else [f[::-1] for f in F], 0, seed=0.4)
        a["dark"].add([(s * 0.42, y - 0.02, 0.1), (s * 1.06, y - 0.02, 0.1), (s * 1.06, y - 0.02, 2.4), (s * 0.42, y - 0.02, 2.4)], [(0, 1, 2, 3) if s > 0 else (3, 2, 1, 0)], 0, seed=0.0)


def tomb(a):
    p, wide, spring, rise, deep = a["chalk"], 2.60, 1.45, 1.55, 0.95
    hole = arched(0.0, wide, 0.0, spring, rise)
    plain(a, [hole], foot="stone", gaps=[(-1.62, 1.62)])
    g.doorway(p, -BAND, wide, spring, 0.0, 2)
    reveal(a["plaster"], hole, -BAND, -BAND + deep, False)
    plane(a["plaster"], -wide / 2, wide / 2, 0.0, spring + rise, -BAND + deep)
    p.add([(-wide / 2, -0.03, -0.004), (wide / 2, -0.03, -0.004), (wide / 2, -BAND + deep, -0.004), (-wide / 2, -BAND + deep, -0.004)], [(0, 1, 2, 3)], 0, seed=0.0)
    kc.rose(p, (0, -BAND + deep - 0.03, 2.10), 0.42, 0.040, 6)
    for s in (-1, 1):                                                       # the wall on either side of it stands on stones too
        kit.wall(p, 0.0 + 1.62 - 1.42, 3 * COURSE, (s * 1.52 - 0.10, -BAND - 0.015, 0), None, COURSE, 0.35, bevel=0.014)
    g.sarcophagus(p, (0, 0.14, 0), math.pi / 2, (0.90, 2.20, 0.80), (0.0, 0.0, 0.0))
    p.block((0.42, 0.52, 0.13), (0.72, 0.14, 0.96), 0.05)                      # his head on a cushion
    g.shrouded(p, (-0.04, 0.14, 0.90), (0, 0, 0), 0.94, 0, 1, 1300)
    for x, n in ((-1.10, 4), (1.12, 5)):
        f = []
        tapers(a, (x, -BAND + 0.02, 0), n, 0.11, f, (0.10, 0.34))
        a.candles(f, 13.0)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, 0.26, 0), (HALF - wide / 2, 1.12, LAYER))
    a.hull.box("walls", "STONE", (0, 0.26, 2.3), (wide, 1.12, LAYER - 2.3), under=True)
    a.hull.box("tombs", "STONE", (0, 0.22, 0), (wide, 0.94, 1.02))
    a.hull.box("walls", "STONE", (0, 0.72, 0), (wide, 0.2, LAYER))
    a.beside(((-2.6, 1.1, 0), (2.6, 1.6, 5)))


def icon(a, z, y=-BAND):
    """A saint on a panel: gold ground, dark mantle, the folds drawn on it in gold. So old that there is no face any more."""
    a["oak"].block((0.92, 0.05, 1.22), (0, y - 0.025, z), 0.01)
    gi, robe = a["gilt"], a["leather"]
    gi.block((0.78, 0.01, 1.08), (0, y - 0.053, z), 0.002, chips=0)
    for s in (-1, 1):
        a["oak"].block((0.09, 0.045, 1.24), (s * 0.43, y - 0.065, z), 0.014)
        a["oak"].block((0.95, 0.045, 0.09), (0, y - 0.065, z + s * 0.58), 0.014)
    flat = lambda p, line, out, deep=0.008: p.slab([(u, v) for u, v in line], deep, 0.002, (0, y - out, z))
    half = [(0.355, -0.53), (0.345, -0.30), (0.300, -0.08), (0.215, 0.045), (0.120, 0.090), (0.112, 0.200), (0.078, 0.300)]
    flat(robe, [(-u, v) for u, v in half[::-1]] [::-1] + [(0.0, 0.335)] + half[::-1], 0.062)
    gi.tube([(0.205 * math.cos(b), y - 0.062, z + 0.205 + 0.205 * math.sin(b)) for b in np.linspace(-0.42, math.pi + 0.42, 22)], 0.007, 5, 0, seed=0.3)
    flat(a["linen"], [(0.060 * math.cos(b), 0.198 + 0.082 * math.sin(b)) for b in np.linspace(0, 2 * math.pi, 14, endpoint=False)], 0.069)
    flat(a["cloth"], [(-0.105, -0.53), (0.105, -0.53), (0.060, 0.06), (-0.060, 0.06)], 0.069)
    for s in (-1, 1):                                                        # hands, laid together
        flat(a["linen"], [(s * 0.012, -0.10), (s * 0.075, -0.16), (s * 0.060, -0.19), (s * 0.004, -0.14), (s * 0.002, 0.0), (s * 0.016, -0.01)][::s], 0.076)
    for u0, v0, u1, v1 in ((0.10, 0.04, 0.17, -0.53), (0.15, 0.02, 0.24, -0.53), (0.20, 0.01, 0.31, -0.45), (0.105, 0.11, 0.075, 0.27)):
        for s in (-1, 1):
            gi.tube([(s * u0, y - 0.067, z + v0), (s * u1, y - 0.067, z + v1)], 0.0032, 4, 0, seed=0.3)


def votive(a):
    """A stand of iron full of small candles, and over it what they burn for."""
    plain(a, foot="stone")
    p, ir = a["chalk"], a["iron"]
    icon(a, 2.28)
    w, f = 1.30, []
    for i in range(3):                                                       # three steps of iron with a row of lights on each
        y, z = -BAND - 0.16 - 0.13 * (2 - i), 0.86 + 0.14 * i
        ir.block((w, 0.10, 0.012), (0, y, z), 0.003, chips=0)
        ir.block((w, 0.010, 0.05), (0, y - 0.05, z + 0.012), 0.002, chips=0)
        for j in range(9):
            if a.rng.random() < 0.80:
                tapers(a, (-w / 2 + w * (j + 0.5) / 9, y, z + 0.008), 1, 0.012, f, (0.035, 0.12))
    for s in (-1, 1):
        ir.tube([(s * 0.60, -BAND - 0.46, 0.0), (s * 0.60, -BAND - 0.43, 0.86)], 0.016, 6, 0)
        ir.tube([(s * 0.60, -BAND - 0.08, 0.0), (s * 0.60, -BAND - 0.12, 1.14)], 0.016, 6, 0)
        ir.tube([(s * 0.60, -BAND - 0.44, 0.30), (s * 0.60, -BAND - 0.09, 0.30)], 0.012, 5, 0)
    a.flames += [(c, h, "candle") for c, h in f]
    for x in (-0.40, 0.40):
        a.lamps.append((np.array([x, -BAND - 0.62, 1.42]), (1.0, 0.59, 0.29), 19.0 * 0.89 * 1.3, "candle", {}))
    kc.solid(a)
    a.hull.box("walls", "METAL", (0, -BAND - 0.26, 0), (1.34, 0.44, 1.10))
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))


# --------------------------------------------------------------------------------------------- walls two cells long, and over them

def wides(k):
    wide = 2 * SPAN
    a = k.piece("chapel wide wall")                                         # windows that were never opened: three, over the oak
    holes = [window(a, x, WAINSCOT + 0.13, w, h, n, glass=False, deep=0.15) for x, w, h, n in ((0.0, 1.70, 3.10, 2), (-2.55, 1.40, 2.70, 2), (2.55, 1.40, 2.70, 2))]
    plain(a, holes, wide)
    kc.torches(a, 1.36, 2.06)
    kc.solid(a, wide=wide)
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))

    a = k.piece("chapel wide niches")
    stalls(a)
    a = k.piece("chapel wide shrine")
    altar(a)

    a = k.piece("chapel wide gate")
    gw, spring, rise = kc.GATE
    hole = arched(0.0, gw + 0.12, 0.0, spring, rise + 0.10)
    plain(a, [hole], wide, foot="oak", gaps=[(-1.86, 1.86)])
    portal(a)
    for s in (-1, 1):
        kc.arcade(a["chalk"], s * 3.05, WAINSCOT, 1.10, 1.10, 0.95, big=1.3)
        kit.wall(a["chalk"], 0.32, 3 * COURSE, (s * 1.70 - 0.16, -BAND - 0.015, 0), None, COURSE, 0.35, bevel=0.014)
    kc.torches(a, 2.24, 2.06)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (gw / 2 + SPAN) / 2, -BAND / 2, 0), (SPAN - gw / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (gw, BAND, LAYER - 3.6), under=True)
    a.beside(((-4.7, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (4.7, 1.4, 5)))


def stalls(a):
    """Where the choir sat: a row of high seats of oak, a canopy with small gables over them."""
    wide, n, y, p = 2 * SPAN, 9, -BAND, a["oak"]
    plain(a, (), wide, foot="oak", gaps=[(-3.62, 3.62)])
    w = 7.2 / n
    p.block((7.30, 0.62, 0.14), (0, y - 0.31, 0.07), 0.012)
    p.block((7.20, 0.04, 2.36), (0, y - 0.02, 1.30), 0.006)
    side = [(-0.02, 0.0), (-0.54, 0.0), (-0.54, 0.34), (-0.42, 0.42), (-0.40, 0.72), (-0.50, 0.84), (-0.56, 0.98), (-0.46, 1.06), (-0.22, 1.08), (-0.13, 1.30), (-0.10, 2.40), (-0.02, 2.40)]
    for i in range(n + 1):
        x = -3.6 + w * i
        p.slab(side, 0.055, 0.010, (x, y, 0.14), (0, 0, math.pi / 2))
        p.turned([(0.034, 0.0), (0.045, 0.03), (0.045, 0.06), (0.0, 0.09)], (x, y - 0.54, 1.18), 8)
        p.turned([(0.045, 0.0), (0.050, 0.05), (0.030, 0.09), (0.034, 0.20), (0.0, 0.52)], (x, y - 0.40, 2.70), 6)
    for i in range(n):
        x, up = -3.6 + w * (i + 0.5), a.rng.random() < 0.4
        if up:                                                              # (that seat is folded up)
            p.block((w - 0.08, 0.045, 0.40), (x, y - 0.12, 0.76), 0.010, (-0.10, 0, 0))
        else:
            p.block((w - 0.08, 0.40, 0.045), (x, y - 0.25, 0.60), 0.010)
        q = kit.pointed(w - 0.14, 0.42, 6)
        p.rib([(-0.022, 0.02), (-0.022, -0.02), (0.022, -0.02), (0.022, 0.02)], [(x - w / 2 + 0.07, y - 0.05, 1.25)] + [(x - w / 2 + 0.07 + s, y - 0.05, 1.92 + h) for s, h in q] + [(x + w / 2 - 0.07, y - 0.05, 1.25)], 0, 0, up=(0, 1, 0))
        p.slab([(-w * 0.42, 0), (w * 0.42, 0), (0.03, 0.44), (-0.03, 0.44)], 0.035, 0.006, (x, y - 0.41, 2.70))
    p.block((7.40, 0.46, 0.07), (0, y - 0.23, 2.60), 0.012)
    p.block((7.46, 0.08, 0.14), (0, y - 0.42, 2.64), 0.016)
    kc.solid(a, wide=wide)
    a.hull.box("benches", "WOOD", (0, y - 0.24, 0), (7.3, 0.62, 1.10))
    a.hull.box("walls", "WOOD", (0, y - 0.18, 2.3), (7.3, 0.48, 0.55), under=True)
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))


def altar(a):
    """The high altar under a great window."""
    wide, p, y = 2 * SPAN, a["chalk"], -BAND
    holes = [window(a, 0.0, 1.98, 2.70, 2.92, 3, moon=0.0)]
    plain(a, holes, wide, foot="oak", gaps=[(-1.9, 1.9)])
    a.lamps.append((np.array([0.0, y - 0.60, 3.3]), (0.46, 0.66, 1.0), 26.0, "glow", {"size": 0.6, "to": [0.0, -0.75, 0.66]}))
    kit.wall(p, 3.8, 3 * COURSE, (-1.9, y - 0.015, 0), None, COURSE, 0.35, bevel=0.014)
    p.block((3.7, 1.25, 0.16), (0, y - 0.62, 0.08), 0.03)                     # one step up
    p.block((2.50, 0.66, 0.78), (0, y - 0.45, 0.55), 0.02)
    p.block((2.76, 0.80, 0.11), (0, y - 0.45, 0.995), 0.025)
    for x in (-0.84, 0.0, 0.84):
        kc.arcade(p, x, 0.18, 0.62, 0.34, 0.32, y - 0.78, 0.05, 0.6)
    q = a["cloth"]
    n, m = 22, 3
    V = [(-0.62 + 1.24 * i / n, y - 0.858 - 0.010 * math.sin(i * 1.9) * j / m, 1.056 - 0.50 * j / m - 0.02 * math.sin(i * 0.7) * (j == m)) for j in range(m + 1) for i in range(n + 1)]
    q.add(V, [((j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1, j * (n + 1) + i) for j in range(m) for i in range(n)], 0, seed=0.4)
    q.add([(-0.62, y - 0.858, 1.056), (0.62, y - 0.858, 1.056), (0.62, y - 0.10, 1.056), (-0.62, y - 0.10, 1.056)], [(0, 1, 2, 3)], 0, seed=0.4)
    gi = a["gilt"]
    gi.block((0.22, 0.16, 0.10), (0, y - 0.22, 1.10), 0.015, chips=0)
    gi.block((0.045, 0.035, 0.86), (0, y - 0.22, 1.56), 0.006, chips=0)
    gi.block((0.46, 0.035, 0.045), (0, y - 0.22, 1.74), 0.006, chips=0)
    for x, z in ((0.0, 1.99), (-0.23, 1.74), (0.23, 1.74)):
        gi.turned([(0.0, 0.04), (0.034, 0.02), (0.034, -0.02), (0.0, -0.04)][::-1], (x, y - 0.22, z), 8)
    f = []
    for i, x in enumerate((-1.12, -0.86, -0.58, 0.58, 0.86, 1.12)):
        h = 0.30 + 0.09 * (i % 3 if i < 3 else 2 - i % 3)
        gi.turned([(0.075, 0.0), (0.075, 0.015), (0.022, 0.04), (0.030, h * 0.5), (0.016, h * 0.6), (0.020, h - 0.02), (0.055, h), (0.0, h)], (x, y - 0.24, 1.05), 9)
        a["wax"].turned([(0.018, 0.0), (0.017, 0.20), (0.0, 0.20)], (x, y - 0.24, 1.05 + h), 7)
        f.append((np.array([x, y - 0.24, 1.265 + h]), 0.05))
    a.candles(f[:3], 15.0, 0.12)
    a.candles(f[3:], 15.0, 0.12)
    for s in (-1, 1):
        kc.arcade(p, s * 2.86, WAINSCOT, 1.30, 1.20, 1.05, big=1.4)
        kc.arcade(p, s * 2.86, WAINSCOT, 0.62, 1.05, 0.60, big=0.8)
    kc.solid(a, wide=wide)
    a.hull.box("walls", "STONE", (0, y - 0.45, 0), (2.76, 0.80, 1.05))
    a.hull.box("floor", "STONE", (0, y - 0.62, 0), (3.7, 1.25, 0.16))
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))


def portal(a):
    """The arch of a way out, with a gable over it."""
    q = Recut(a, {**PALE, **FLOOR})
    kc.gateway(q)
    p, y = a["chalk"], -BAND - 0.05
    wide = 2 * (kc.GATE[0] / 2 + 0.52)
    for s in (-1, 1):
        line = [(s * wide / 2, y, 2.55), (s * 0.02, y, 5.0)]
        p.rib([(-0.075, 0.05), (-0.075, -0.06), (-0.02, -0.10), (0.04, -0.06), (0.075, 0.0), (0.075, 0.05)], line, 0, 5, up=(0, 1, 0))
        for i in range(1, 6):                                               # leaves that climb it
            u = i / 6.2
            c = np.array(line[0]) * (1 - u) + np.array(line[1]) * u + np.array([s * 0.10, -0.04, 0.05])
            p.turned([(0.0, -0.05), (0.045, -0.03), (0.055, 0.02), (0.03, 0.05), (0.0, 0.055)], c, 6)
        p.block((0.24, 0.20, 0.30), (s * (wide / 2 + 0.03), y, 2.52), 0.03)
        p.turned([(0.05, 0.0), (0.06, 0.04), (0.035, 0.08), (0.04, 0.16), (0.0, 0.42)], (s * (wide / 2 + 0.03), y - 0.02, 2.67), 6)


def uppers(k):
    """What is over the walls of the high places."""
    top, wide = LAYER + MORE, 2 * SPAN

    def begin(name, w):
        a = k.piece("chapel " + name)
        a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (w, BAND, MORE))
        a.beside(floor=False)
        course(a["chalk"], LAYER + 0.06, w)
        return a

    a = begin("upper wall", SPAN)
    plain(a, (), SPAN, LAYER, top, "")
    a = begin("upper window", SPAN)
    plain(a, [window(a, 0.0, LAYER + 0.24, 1.30, 1.50, 2, 0.85, moon=90.0)], SPAN, LAYER, top, "")
    a = begin("wide upper", wide)
    plain(a, [window(a, x, LAYER + 0.24, 1.36, 1.50, 2, 0.88) for x in (-1.45, 1.45)], wide, LAYER, top, "")
    a.moon((0.0, -BAND + 0.12, LAYER + 1.2), (0.0, -1, -1.0), 150.0, 0.62)
    a = begin("wide upper rose", wide)
    r, z = 0.80, LAYER + 0.98
    p = a["chalk"]
    t = np.linspace(np.pi, 0, 17)
    hole = {"low": z, "top": [(r * math.cos(b), z + r * math.sin(b)) for b in t]}
    under = {"low": z - r - 0.01, "top": [(r * math.cos(b), z) for b in t]}
    # (a round hole is one with a round top, and one with a round foot: that is a flat wall with its corners put back)
    plain(a, [hole, under], wide, LAYER, top, "")
    q = a["plaster"]
    ring = [(r * math.cos(b), z - r * math.sin(b)) for b in t]
    for (x0, z0), (x1, z1) in zip(ring[:-1], ring[1:]):
        if min(z0, z1) > z - r - 0.005:
            q.add([(x0, -BAND, z - r - 0.01), (x1, -BAND, z - r - 0.01), (x1, -BAND, z1), (x0, -BAND, z0)], [(0, 1, 2, 3)], 0, N=np.tile([0.0, -1.0, 0.0], (4, 1)), seed=0.0)
        else:
            q.add([(x0, -BAND, z - r - 0.01), (x1, -BAND, z - r - 0.01), (x1, -BAND, max(z1, z - r)), (x0, -BAND, max(z0, z - r))], [(0, 1, 2, 3)], 0, N=np.tile([0.0, -1.0, 0.0], (4, 1)), seed=0.0)
    n = 32
    c = [(r * math.cos(b), r * math.sin(b)) for b in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    p.add([(x, d, z + v) for d in (-BAND, -BAND + 0.26) for x, v in c], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], 0, seed=0.2)
    kc.rose(p, (0, -BAND + 0.15, z), r, 0.055, 8)
    p.tube([((r + 0.05) * math.cos(b), -BAND - 0.01, z + (r + 0.05) * math.sin(b)) for b in np.linspace(0, 2 * np.pi, 33)], 0.075, 7, 0, seed=0.3, ends=False)
    a["glazing"].add([(-r, -BAND + 0.23, z - r), (r, -BAND + 0.23, z - r), (r, -BAND + 0.23, z + r), (-r, -BAND + 0.23, z + r)], [(0, 1, 2, 3)], 0, UV=[[(0.02, 0.335), (0.98, 0.335), (0.98, 0.665), (0.02, 0.665)]], N=np.tile([0.0, -1.0, 0.0], (4, 1)), seed=0.0)
    a.moon((0.0, -BAND + 0.12, z + 0.1), (0.0, -1, -0.95), 190.0, 0.6)
    for name, w, some in (("wide upper arches", wide, 6), ("upper arches", SPAN, 3)):       # a passage in the wall, up there
        a = begin(name, w)
        p, step = a["chalk"], 1.04
        at = [(i - (some - 1) / 2) * step for i in range(some)]
        holes = [arched(x, step - 0.24, LAYER + 0.30, LAYER + 1.02, 0.62, 7) for x in at]
        plain(a, holes, w, LAYER, top, "")
        for h, x in zip(holes, at):
            reveal(a["plaster"], h, -BAND, -0.02)
            moulding(p, h["top"], -BAND - 0.01, [(u * 0.62, v * 0.8) for u, v in FRAME], 0)
            foil(p, x, LAYER + 1.84, 0.13, -BAND - 0.015, 0.020)
        plane(a["plaster"], at[0] - 0.5, at[-1] + 0.5, LAYER + 0.28, LAYER + 1.70, -0.02)
        for x in [at[0] - step / 2] + [v + step / 2 for v in at]:
            p.turned([(0.075, 0.0), (0.075, 0.05), (0.048, 0.09), (0.045, 0.62), (0.062, 0.65), (0.050, 0.67), (0.085, 0.72), (0.085, 0.74)], (x, -BAND - 0.03, LAYER + 0.30), 9)
        p.block((some * step + 0.30, 0.16, 0.09), (0, -BAND - 0.03, LAYER + 0.27), 0.02)


# -------------------------------------------------------------------------------------------------------------- ways

def ways(k):
    a = k.piece("chapel door")
    wide, spring, rise = kc.DOOR
    hole = arched(0.0, wide + 0.10, 0.0, spring, rise + 0.08)
    both(a, "plaster", lambda q: plane(q, -HALF, HALF, 0.0, LAYER, -BAND, [hole]))
    p = a["chalk"]
    both(a, "chalk", lambda q: (g.doorway(q, -BAND, wide, spring, 0, 2), course(q, TOP - 0.06, SPAN, [(-1.28, 1.28)])))
    g.tunnel(p, wide + 0.04, spring, rise + 0.02, 2 * BAND + 0.04, 0, (0, -BAND - 0.02, 0), 0.0, 1)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, 0, 0), (HALF - wide / 2, 2 * BAND, LAYER))
    a.hull.box("walls", "STONE", (0, 0, 2.95), (wide, 2 * BAND, LAYER - 2.95), under=True)

    a = k.piece("chapel gate")
    wide, spring, rise = kc.GATE
    plain(a, [arched(0.0, wide + 0.12, 0.0, spring, rise + 0.10)], foot="stone", gaps=[(-1.72, 1.72)])
    portal(a)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, -BAND / 2, 0), (HALF - wide / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (wide, BAND, LAYER - 3.6), under=True)
    a.beside(((-2.6, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (2.6, 1.4, 5)))

    a = k.piece("chapel parapet")                                           # low, and one sees through it
    p = a["chalk"]
    for x0, x1 in zip(np.linspace(-1.66, 1.66, 4)[:-1], np.linspace(-1.66, 1.66, 4)[1:]):
        p.block((x1 - x0 - 0.008, 0.26, 0.15), ((x0 + x1) / 2, 0, 0.075), 0.022)
        p.block((x1 - x0 - 0.008, 0.30, 0.12), ((x0 + x1) / 2, 0, 0.89), 0.03)
    for i in range(6):
        x = -1.66 + 3.32 * i / 5
        p.block((0.15, 0.20, 0.70), (min(1.58, max(-1.58, x)), 0, 0.49), 0.02)
    for i in range(5):
        foil(p, -1.66 + 3.32 * (i + 0.5) / 5, 0.49, 0.265, 0.0)
    a.hull.box("parapets", "STONE", (0, 0, 0), (3.36, 0.32, 0.95))
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))

    a = k.piece("chapel grille")                                            # the screen before a choir: posts of oak, small arches between them, a cross over it
    p, n = a["oak"], 9
    for i in range(n):
        x = -1.62 + 3.24 * i / (n - 1)
        p.turned([(0.040, 0.0), (0.040, 0.18), (0.026, 0.22), (0.024, 1.20), (0.036, 1.24), (0.024, 1.28), (0.024, 1.95), (0.036, 2.02), (0.036, 2.06)], (x, 0, 0), 8)
    for i in range(n - 1):
        x0 = -1.62 + 3.24 * i / (n - 1)
        w = 3.24 / (n - 1)
        p.rib([(-0.020, 0.03), (-0.020, -0.03), (0.020, -0.03), (0.020, 0.03)], [(x0 + s, 0, 2.05 + h) for s, h in kit.pointed(w, 0.36, 5)], 0, 0, up=(0, 1, 0))
        p.tube([(x0 + w / 2 + 0.08 * math.cos(t), 0, 2.56 + 0.08 * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 11)], 0.013, 5, 0, ends=False)
    p.block((3.34, 0.12, 0.10), (0, 0, 0.05), 0.012)
    p.block((3.44, 0.16, 0.14), (0, 0, 2.74), 0.016)
    p.block((3.34, 0.06, 0.05), (0, 0, 2.44), 0.006, chips=0)
    for i in range(13):
        p.turned([(0.030, 0.0), (0.036, 0.03), (0.018, 0.06), (0.0, 0.17)], (-1.56 + 3.12 * i / 12, 0, 2.81), 5)
    p.block((0.08, 0.07, 1.10), (0, 0, 3.36), 0.010)
    p.block((0.62, 0.07, 0.08), (0, 0, 3.56), 0.010)
    for i in range(8):
        a.hull.box("iron", "WOOD", (-1.6 + 3.2 * i / 7, 0, 0), (0.05, 0.05, 2.7))
    a.hull.box("iron", "WOOD", (0, 0, 2.52), (3.3, 0.14, 0.30), under=True)
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))
