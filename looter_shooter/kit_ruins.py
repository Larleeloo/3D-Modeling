"""What has fallen down: an abbey without a roof, the walls of a castle that one can still walk along, a temple older than both, and what is left
of a king of stone.

The abbey's and the temple's pieces stand on a grid of SPAN, as those indoors do, but their walls are seen from both sides: such a wall is
2 * T thick round its line. The castle's walls look toward -y, which is the yard, and have their battlements at the back.
"""
import math

import numpy as np

import graves as g
import kit
from kit import noise, rot
from kit_crypt import merge
from kit_yard import UNDER
from masonry import COURSE, HALF, SPAN

T = 0.42                                                                    # half of how thick the abbey's walls are
SILL, SPRING, TOP = 4 * COURSE, 10 * COURSE, 17 * COURSE                    # its windows begin, begin to close; as high as its walls once were
CAPITAL = 3.60                                                              # its columns, and the arches on them
WALK, THICK = 8 * COURSE, 1.30                                              # the castle's wall: where one walks on it, and half of how thick it is
ORDER = 11 * COURSE                                                         # the temple's columns


def pieces(k):
    abbey(k)
    nave(k)
    ends(k)
    castle(k)
    temple(k)
    giants(k)
    fallen(k)


# ------------------------------------------------------------------------------------------------------- walls seen from both sides

def cushion(p, x0, x1, z0, z1, y, side, bevel, seed, mat=0):
    """One face of a stone (toward ``side`` in y) with its edges cut off: what is seen of it if there are others all round it."""
    b = bevel
    V = np.array([(x0 + b, y, z0 + b), (x1 - b, y, z0 + b), (x1 - b, y, z1 - b), (x0 + b, y, z1 - b)] + [(x, y - side * b, z) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))])
    F = [(0, 1, 2, 3)] + [(i, 4 + i, 4 + (i + 1) % 4, (i + 1) % 4) for i in range(4)]
    if side > 0:
        F = [f[::-1] for f in F]
    N = np.array([(0, side, 0)] * 4 + [kit.unit((a, side * 0.8, c)) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)
    p.add(V, F, mat, N=N, edge=[0.0, 1.0, 1.0, 1.0, 1.0], seed=seed)


def endstone(p, x, y0, y1, z0, z1, side, bevel, seed, mat=0):
    """The face of a stone at a wall's end, toward ``side`` in x."""
    q = kit.Piece(0)
    cushion(q, -y1, y0, z0, z1, 0.0, -1, bevel, seed, mat)
    merge(p, q, side * math.pi / 2, (x, 0, 0))


def ashlar(p, high, holes=(), wide=SPAN, half=T, start=0, course=COURSE, stone=0.80, bevel=0.028, mat=0, loose=0.5, alone=False):
    """
    A wall round the line y = 0, seen from both sides, whose top has come down: so many courses are left of each of its equal parts (``high``), from
    course ``start`` on. ``holes``: (x0, x1, z0, z1), x from its left end. ``alone``: it has ends of its own, nothing stands next to it.
    """
    rng, L = p.rng, wide / len(high)

    def free(r):
        """Where there are stones in course r."""
        out, m = [], (r + 0.5) * course
        for j, n in enumerate(high):
            if start <= r < n:
                if out and abs(out[-1][1] - j * L) < 1e-6:
                    out[-1][1] = (j + 1) * L
                else:
                    out.append([j * L, (j + 1) * L])
        for a, b, c, d in sorted(holes):
            if c < m < d:
                out = [q for x0, x1 in out for q in ((x0, min(x1, a)), (max(x0, b), x1)) if q[1] - q[0] > 0.05]
        return out

    inside = lambda row, a, b: any(x0 - 0.01 <= a and b <= x1 + 0.01 for x0, x1 in row)
    rows = [free(r) for r in range(max(high) + 1)]
    for r, row in enumerate(rows):
        for a, b in row:
            n = max(1, int(round((b - a) / stone)))
            cuts = np.linspace(a, b, n + 1)
            if n > 1:
                cuts[1:-1] += rng.uniform(-0.14, 0.14, n - 1) + (0.18 if r % 2 else -0.10)
            z0, z1 = r * course + 0.003, (r + 1) * course - 0.003
            for i, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
                ends_ = (i == 0 and a > 1e-3) or (i == n - 1 and b < wide - 1e-3)
                bare = not inside(rows[r + 1], x0, x1) if r + 1 < len(rows) else True
                under = r > 0 and not inside(rows[r - 1], x0, x1)
                y0, y1 = half + rng.uniform(-0.022, 0.022), half + rng.uniform(-0.022, 0.022)
                s = rng.random()
                if ends_ or bare or under:
                    tilt = (rng.normal(0, 0.012), rng.normal(0, 0.012), rng.normal(0, 0.014)) if bare else (0, 0, 0)
                    p.block((x1 - x0 - 0.008, y0 + y1, z1 - z0), ((x0 + x1) / 2 - wide / 2, (y1 - y0) / 2, (z0 + z1) / 2), bevel * rng.uniform(0.8, 1.6), tilt, mat, 0.5, s)
                    if bare and rng.random() < loose * 0.4 and x1 - x0 > 0.5:                      # one more, no longer where it was laid
                        p.block(((x1 - x0) * 0.55, half * 1.2, course * 0.72), ((x0 + x1) / 2 - wide / 2 + rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), z1 + course * 0.34), 0.05, (rng.normal(0, 0.10), rng.normal(0, 0.10), rng.normal(0, 0.4)), mat, 0.8)
                else:
                    cushion(p, x0 - wide / 2 + 0.004, x1 - wide / 2 - 0.004, z0, z1, -y0, -1, bevel, s, mat)
                    cushion(p, x0 - wide / 2 + 0.004, x1 - wide / 2 - 0.004, z0, z1, y1, 1, bevel, s, mat)
                    if alone and i == 0:
                        endstone(p, x0 - wide / 2 + 0.004, y0, y1, z0, z1, -1, bevel, s, mat)
                    if alone and i == n - 1:
                        endstone(p, x1 - wide / 2 - 0.004, y0, y1, z0, z1, 1, bevel, s, mat)
            # (nobody looks through its joints)
            m = wide / 2
            p.add([(a - m, 0, z0 - 0.01), (b - m, 0, z0 - 0.01), (b - m, 0, z1 + 0.01), (a - m, 0, z1 + 0.01)], [(0, 1, 2, 3)], mat, seed=0.5)


def scree(p, at, spread, n, size, mat=0, heap=0.1):
    """What has fallen from a wall lies at its foot: squared stones, and small broken ones between them (g.rubble in fewer triangles)."""
    at = np.asarray(at, float)
    for i in range(n):
        a, r = p.rng.uniform(0, 6.283), spread * p.rng.random() ** 0.7
        s = size[0] + (size[1] - size[0]) * p.rng.random() ** 2.0 * (1.15 - 0.6 * r / spread)
        c = at + [math.cos(a) * r, math.sin(a) * r, heap * max(0, 1 - r / spread) * p.rng.uniform(0.2, 1) + s * 0.24]
        t = p.rng.uniform(-0.5, 0.5, 3) + [0, 0, a]
        if s > 0.15:
            p.block(np.array([1.35, 0.95, 0.72]) * s, c, s * 0.09, t, mat, 0.8)
        else:
            V, F = kit.rock(np.array([1.2, 0.95, 0.75]) * s, 100 + i % 14, 2)
            p.add(V, F, mat, c, t)


def foot(p, wide=SPAN, half=T, down=UNDER, x=0.0):
    """Its lowest course stands out a little, and goes on under the ground."""
    n = max(2, int(round(wide / (1.05 if half < 0.45 else 1.5))))
    for i in range(n):
        for s in (-1, 1):
            p.block((wide / n - 0.01, 0.34, down + 0.30), (x - wide / 2 + (i + 0.5) * wide / n, s * (half - 0.05), (0.30 - down) / 2), 0.035, None, 0, 0.4)


def weathering(p, x, y, side, out, wide, z, rise, high=0.10):
    """Where a buttress steps back: a stone whose top slopes, so that the rain runs off it. It begins at y and reaches ``out`` toward ``side``."""
    p.slab([(-0.03, z), (out + 0.05, z), (out + 0.05, z + high), (-0.03, z + high + rise)], wide, 0.03, (x, y, 0), (0, 0, side * math.pi / 2), steps=1)


def sill(holes, up):
    return [(a, b, c + up, d + up) for a, b, c, d in holes]


MOULD = [(-0.13, 0.22), (-0.13, 0.05), (-0.06, -0.03), (0.05, -0.03), (0.13, 0.06), (0.13, 0.22)]
BAR = [(-0.055, -0.05), (0.0, -0.11), (0.055, -0.05), (0.055, 0.05), (0.0, 0.11), (-0.055, 0.05)]


def outline(x, z, wide, spring, rise, n=10, part=(0.0, 1.0)):
    """Up one side of a pointed opening and down the other, from ``part`` to ``part`` of the way: (x, z)."""
    q = [(x - wide / 2, z)] + [(x - wide / 2 + s, z + spring + h) for s, h in kit.pointed(wide, rise, n)] + [(x + wide / 2, z)]
    q = np.array(q)
    if part == (0.0, 1.0):
        return q
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    a, b = part[0] * d[-1], part[1] * d[-1]
    t = np.concatenate([[a], d[(d > a + 1e-6) & (d < b - 1e-6)], [b]])
    return np.stack([np.interp(t, d, q[:, 0]), np.interp(t, d, q[:, 1])], 1)


def frame(p, x, z, wide, spring, rise, half=T, part=(0.0, 1.0), mat=0, faces=(-1, 1)):
    """The moulded edge of an opening, on both faces of the wall, and the stones between the two."""
    q = outline(x, z, wide, spring, rise, part=part)
    for s in faces:
        way = [(a, s * (half - 0.02), b) for a, b in (q if s < 0 else q[::-1])]
        p.rib(MOULD, way, mat, max(4, int(round(10 * (part[1] - part[0])))), up=(0, -s, 0) if s > 0 else (0, 1, 0))
    n = len(q)
    V = np.array([(a, y, b) for y in (-half + 0.05, half - 0.05) for a, b in q])
    F = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    p.add(V, F, mat, UV=[[(0, d[i]), (0, d[i + 1]), (2 * half, d[i + 1]), (2 * half, d[i])] for i in range(n - 1)], seed=0.35)


def tracery(p, x, z, wide, spring, rise, mat=0, gone=0.0):
    """Two lights under a ring."""
    s = spring * 0.80
    p.turned([(0.09, 0.0), (0.09, 0.10), (0.055, 0.16), (0.055, s - 0.14), (0.085, s - 0.05), (0.085, s)], (x, 0, z), 8, mat)
    w = wide / 2
    for i, c in enumerate((x - w / 2, x + w / 2)):
        q = kit.pointed(w, w * 0.95, 7)
        if gone and i:
            q = q[:5]
        p.rib(BAR, [(c - w / 2 + a, 0, z + s + b) for a, b in q], mat, up=(0, 1, 0))
    r = wide * 0.215
    t = np.linspace(0, 2 * np.pi * (1 - gone), 17)
    p.rib(BAR, [(x + math.cos(a + 2.2) * r, 0, z + spring + rise * 0.50 + math.sin(a + 2.2) * r) for a in t], mat, up=(0, 1, 0))


def solid(a, high, holes=(), wide=SPAN, half=T, start=0, course=COURSE, parts=4, name="walls"):
    """The plain shape of what ``ashlar`` lays: a block for each few of its parts, below each hole and above it."""
    n = len(high)
    each = n // parts
    for i in range(parts):
        x0, x1 = -wide / 2 + i * wide / parts, -wide / 2 + (i + 1) * wide / parts
        h = float(np.mean(high[i * each:(i + 1) * each])) * course
        if h <= start * course + 0.05:
            continue
        a.hull.box(name, "STONE", ((x0 + x1) / 2, 0, start * course if start else -UNDER), (x1 - x0, 2 * half + 0.04, h - (start * course if start else -UNDER)), under=start > 0)


def abbey(k):
    wide, rise = 1.90, 2.10
    hole = sill(g.arched(HALF, wide, SPRING - SILL, rise, room=0.02), SILL)
    a = k.piece("abbey window")
    p = a["ruin"]
    high = (17, 17, 18, 17, 17, 16, 17, 17)
    ashlar(p, high, hole)
    foot(p)
    frame(p, 0, SILL, wide, SPRING - SILL, rise)
    tracery(p, 0, SILL, wide, SPRING - SILL, rise)
    p.block((wide + 0.5, 2 * T + 0.22, 0.16), (0, 0, SILL - 0.05), 0.04)
    a.hull.box("walls", "STONE", (0, 0, -UNDER), (SPAN, 2 * T + 0.04, UNDER + SILL + 0.03))
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (HALF + wide / 2) / 2, 0, SILL), (HALF - wide / 2, 2 * T + 0.04, TOP - SILL))
    a.hull.box("walls", "STONE", (0, 0, SPRING + 1.2), (wide, 2 * T, TOP - SPRING - 1.2), under=True)
    a.hull.box("walls", "STONE", (0, 0, SILL), (0.12, 0.12, SPRING - SILL + 1.2))
    a.beside(((-HALF - 4.2, -T, -2), (-HALF, T, 7)), ((HALF, -T, -2), (HALF + 4.2, T, 7)))

    a = k.piece("abbey window open")                                                               # nothing over it but the sky
    p = a["ruin"]
    high = (16, 15, 4, 4, 4, 4, 13, 14)
    ashlar(p, high)
    foot(p)
    frame(p, 0, SILL, 2.1, SPRING - SILL, rise, part=(0.0, 0.42))
    frame(p, 0, SILL, 2.1, SPRING - SILL, rise, part=(0.74, 1.0))
    for z, n in ((SPRING + 0.35, 1), (SPRING + 0.76, 2)):
        p.block((0.42 + 0.24 * n, 2 * T - 0.04, 0.40), (-0.98 + 0.12 * n, 0, z), 0.04, (0, -0.05 * n, 0.02))
    tracery(p, 0, SILL, 2.1, (SPRING - SILL) * 0.62, rise, gone=0.7)
    p.block((2.5, 2 * T + 0.22, 0.16), (0, 0, SILL - 0.05), 0.04, (0, 0.006, 0))
    a.hull.box("walls", "STONE", (0, 0, -UNDER), (SPAN, 2 * T + 0.04, UNDER + SILL + 0.03))
    for s, h in ((-1, 15.5 * COURSE), (1, 13.5 * COURSE)):
        a.hull.box("walls", "STONE", (s * (HALF + 1.05) / 2, 0, SILL), (HALF - 1.05, 2 * T + 0.04, h - SILL))
    a.beside(((-HALF - 4.2, -T, -2), (-HALF, T, 6)), ((HALF, -T, -2), (HALF + 4.2, T, 6)))

    for name, high, stones in (("abbey wall", (14, 15, 15, 14, 13, 13, 14, 14), 0), ("abbey wall broken", (14, 13, 12, 10, 8, 7, 5, 4), 16), ("abbey wall low", (3, 3, 2, 3, 2, 1, 1, 2), 12), ("abbey wall end", (6, 5, 5, 3, 2, 1, 0, 0), 20)):
        a = k.piece(name)
        p = a["ruin"]
        ashlar(p, high, alone=stones > 0)
        foot(p, SPAN if name != "abbey wall end" else 3.15, x=0 if name != "abbey wall end" else -0.525)
        if high[0] > 6:                                                                            # a course that stands out, as high as the windows begin
            for i in range(4):
                if min(high[i * 2:i * 2 + 2]) > 5:
                    for s in (-1, 1):
                        p.block((SPAN / 4 - 0.01, 0.20, 0.16), (-HALF + (i + 0.5) * SPAN / 4, s * (T + 0.04), SILL - 0.05), 0.035)
        if stones:
            scree(p, (0.9, -0.95, -0.04), 1.05, stones, (0.10, 0.46), 0, 0.16)
            scree(p, (0.9, 0.95, -0.04), 0.95, stones // 2, (0.10, 0.42), 0, 0.12)
        solid(a, high)
        a.beside(((-HALF - 4.2, -T, -2), (-HALF, T, high[0] * COURSE)), ((HALF, -T, -2), (HALF + 4.2, T, max(0.1, high[-1] * COURSE))))

    for name, high in (("abbey pier", 18), ("abbey pier broken", 9), ("abbey pier low", 3)):       # where two walls meet: what held up the vault
        a = k.piece(name)
        p, rng = a["ruin"], a.rng
        w = 0.62
        for r in range(high):
            z, last = (r + 0.5) * COURSE, r == high - 1
            for s in (-1, 1):
                if last and s > 0 and name != "abbey pier":
                    continue
                t = (rng.normal(0, 0.03), rng.normal(0, 0.03), rng.normal(0, 0.05)) if last else None
                size, at = ((w - 0.008, 2 * w, COURSE - 0.008), (s * w / 2, 0, z)) if r % 2 else ((2 * w, w - 0.008, COURSE - 0.008), (0, s * w / 2, z))
                p.block(np.array(size) + [rng.uniform(-0.01, 0.02), rng.uniform(-0.01, 0.02), 0], at, 0.032, t, 0, 0.5)
        for s in (-1, 1):                                                                          # a buttress to each side
            for z0, z1, out, up in ((-UNDER, 3, 1.02, 0.24), (3 * COURSE, 8, 0.78, 0.26), (8 * COURSE, 13, 0.52, 0.50)):
                z1 = min(z1, high - 1) * COURSE
                if z1 <= z0 + 0.1:
                    continue
                n = max(1, int(round((z1 - max(z0, 0)) / 0.63)))
                cuts = np.linspace(z0, z1, n + 1)
                for u, v in zip(cuts[:-1], cuts[1:]):
                    p.block((0.80 + rng.uniform(-0.01, 0.02), out, v - u - 0.008), (0, s * (w + out / 2 - 0.02), (u + v) / 2), 0.035, None, 0, 0.4)
                weathering(p, 0, s * (w - 0.02), s, out, 0.88, z1, up if z1 < (high - 1) * COURSE - 0.01 else out * 0.75)
            a.hull.box("walls", "STONE", (0, s * (w + 0.40), -UNDER), (0.80, 0.80, UNDER + min(8, high - 1) * COURSE))
        p.block((2 * w + 0.16, 2 * w + 0.16, UNDER + 0.30), (0, 0, (0.30 - UNDER) / 2), 0.04)
        if name == "abbey pier":
            z = high * COURSE
            p.block((1.05, 1.05, 0.16), (0, 0, z + 0.08), 0.03, (0, 0.03, 0))
            p.block((0.72, 0.72, 0.62), (0.03, 0, z + 0.46), 0.04, (0.02, 0.03, 0.05))
            V, F = kit.lathe([(0.44, 0), (0.40, 0.06), (0.20, 0.70), (0.13, 0.82)], 4, math.pi / 4)
            p.add(V, F, 0, (0.03, 0, z + 0.77), (0.02, 0.03, 0.05), flat=True)
        else:
            scree(p, (0.6, -1.5, -0.04), 0.9, 10, (0.10, 0.42), 0, 0.10)
        a.hull.box("walls", "STONE", (0, 0, -UNDER), (1.28, 1.28, UNDER + (high - 0.4) * COURSE))
        a.beside()


def nave(k):
    """The two rows of columns down the middle, and the arches on them."""
    a = k.piece("abbey column")
    g.column(a["ruin"], (0, 0, 0), CAPITAL, 0.40)
    a["ruin"].block((1.36, 1.36, UNDER), (0, 0, 0.02 - UNDER / 2), 0.04)
    a.hull.post("columns", "STONE", (0, 0, -UNDER), 0.46, UNDER + CAPITAL)
    a.hull.box("columns", "STONE", (0, 0, -UNDER), (1.24, 1.24, UNDER + 0.24))
    a.beside()
    for name, high in (("abbey column broken", 2.05), ("abbey column low", 0.95)):
        a = k.piece(name)
        p, rng, w = a["ruin"], a.rng, 0.40
        p.block((1.36, 1.36, UNDER), (0, 0, 0.02 - UNDER / 2), 0.04)
        p.block((w * 3.1, w * 3.1, 0.22), (0, 0, 0.11), 0.03)
        p.turned([(w * 1.5, 0.22), (w * 1.5, 0.30), (w * 1.38, 0.36), (w * 1.22, 0.39), (w * 1.22, 0.42), (w * 1.32, 0.47), (w * 1.2, 0.53), (w, 0.56)], (0, 0, 0), 20, 0, spin=0.1)
        cuts = np.arange(0.56, high + 0.01, 0.62)
        for u, v in zip(cuts[:-1], cuts[1:]):
            p.turned([(w * 0.985, u), (w, u + 0.008), (w, v - 0.008), (w * 0.985, v)], (0, 0, 0), 20, 0, spin=rng.uniform(0, 1))
            for i in range(4):
                t = math.pi / 4 + i * math.pi / 2
                p.turned([(w * 0.36, u), (w * 0.38, u + 0.008), (w * 0.38, v - 0.008), (w * 0.36, v)], (math.cos(t) * w * 0.93, math.sin(t) * w * 0.93, 0), 10, 0)
        V, F = kit.rock((0.86, 0.84, 0.70), 71 + len(cuts), 3, 0.20, 3)
        p.add(V, F, 0, (0.02, 0, cuts[-1] + 0.10), (0.25, 0.1, 0.4))
        scree(p, (0.8, -0.3, -0.03), 0.9, 12, (0.10, 0.44), 0, 0.10)
        a.hull.post("columns", "STONE", (0, 0, -UNDER), 0.46, UNDER + cuts[-1] + 0.25)
        a.hull.box("columns", "STONE", (0, 0, -UNDER), (1.24, 1.24, UNDER + 0.24))
        a.beside()
    wide, rise = SPAN - 0.62, 2.05
    q = kit.pointed(wide, rise, 24)
    start = 9                                                                                      # (the first course over the capitals)
    holes = []
    for r in range(start, 15):
        m = (r + 0.5) * COURSE - CAPITAL
        half = wide / 2 - float(np.interp(m, *kit.half_arch(wide, rise, 24).T[::-1])) + 0.10 if m < rise else 0
        if half > 0.15:
            holes.append((HALF - half, HALF + half, r * COURSE - 0.01, (r + 1) * COURSE + 0.01))
    LINING = [(-0.44, 0.10), (-0.44, -0.06), (-0.34, -0.12), (-0.22, -0.12), (-0.16, -0.24), (0.16, -0.24), (0.22, -0.12), (0.34, -0.12), (0.44, -0.06), (0.44, 0.10)]
    for name, high, part in (("abbey arch", (17, 16, 16, 16, 17, 17, 16, 17), 1.0), ("abbey arch broken", (16, 15, 13, 12, 0, 0, 0, 0), 0.44)):
        a = k.piece(name)                                                                          # on two columns SPAN apart
        p = a["ruin"]
        ashlar(p, high, holes, start=start)
        line = [(s - wide / 2, 0, CAPITAL + h) for s, h in q]
        p.rib(LINING, line[:max(2, int(round(len(line) * part)))], 0, int(round(13 * part)))
        for s in (-1, 1) if part == 1 else (-1,):
            p.block((0.66, 2 * T, 0.20), (s * (HALF - 0.30), 0, CAPITAL + 0.10), 0.03)
        if part == 1:
            a.hull.box("walls", "STONE", (0, 0, CAPITAL + 1.75), (SPAN, 2 * T, 16.4 * COURSE - CAPITAL - 1.75), under=True)
            for s in (-1, 1):
                a.hull.box("walls", "STONE", (s * (HALF - 0.45), 0, CAPITAL), (0.90, 2 * T, 1.76), under=True)
        else:
            a.hull.box("walls", "STONE", (-HALF + 0.50, 0, CAPITAL), (1.00, 2 * T, 2.7), under=True)
            a.hull.box("walls", "STONE", (-0.65, 0, CAPITAL + 1.2), (0.90, 2 * T, 0.6), under=True)
        a.beside(((-HALF - 0.4, -0.4, -2), (-HALF + 0.4, 0.4, CAPITAL)), ((HALF - 0.4, -0.4, -2), (HALF + 0.4, 0.4, CAPITAL)))
    for i in range(2):                                                                             # ivy, for the face of any wall: it hangs or climbs there, its back at y = 0
        a = k.piece(f"ivy {i + 1}")
        p, rng = a["ivy bark"], a.rng
        stems = 7 if i == 0 else 9
        for s in range(stems):
            x, z, way = rng.uniform(-0.9, 0.9), (0.0 if i == 0 else 4.4 + rng.uniform(-0.3, 0.2)), (1 if i == 0 else -1)
            line, d = [np.array([x, -0.02, z])], rng.uniform(-0.25, 0.25)
            for _ in range(int(rng.integers(7, 12))):
                d = 0.75 * d + rng.normal(0, 0.16)
                line.append(line[-1] + np.array([d, 0, way]) * 0.32)
                line[-1][1] = -0.03 - 0.05 * rng.random()
            p.tube(line, np.linspace(0.022, 0.006, len(line)), 4, 1)
            for u, v in zip(line[:-1], line[1:]):
                for _ in range(14):
                    c = u + (v - u) * rng.random() + [rng.normal(0, 0.13), -abs(rng.normal(0, 0.05)) - 0.02, rng.normal(0, 0.05)]
                    r = rng.uniform(0.032, 0.070)
                    R = rot(rng.normal(0.35, 0.45), rng.uniform(-0.6, 0.6), rng.normal(0, 0.55))
                    P = np.array([(0, 0, -r), (r * 0.95, 0.012, r * 0.1), (0, -0.01, r), (-r * 0.95, 0.012, r * 0.1)]) @ R.T + c
                    n = R @ np.array([0, -1.0, 0])
                    p.add(P, [(0, 1, 2), (0, 2, 3)], 0, N=np.tile(kit.unit(n + [0, -0.4, 0.2]), (4, 1)))
        a.beside(((-HALF, 0, 0), (HALF, 0.8, 6)))


def ends(k):
    """The two ends of the nave: two bays wide, and as high as its roof was."""
    course, wide = 0.525, 2 * SPAN
    a = k.piece("abbey front")                                                                     # a way in between two buttresses, and the hole where the great round window was
    p, rng = a["ruin"], a.rng
    high = (14, 15, 16, 17, 18, 19, 20, 21, 21, 20, 18, 17, 14, 13, 11, 10)
    door, spring, rise = 2.40, 2.36, 2.28
    R, zc = 1.55, 7.45
    holes = g.arched(SPAN, door, spring, rise, course, room=0.02)
    for r in range(8, 20):
        m = (r + 0.5) * course - zc
        if abs(m) < R:
            h = math.sqrt(R * R - m * m) + 0.06
            holes.append((SPAN - h, SPAN + h, r * course - 0.01, (r + 1) * course + 0.01))
    ashlar(p, high, holes, wide, 0.50, course=course, stone=1.30, alone=True)
    for s in (-1, 1):
        foot(p, SPAN - door / 2, 0.50, x=s * (SPAN + door / 2) / 2)
    frame(p, 0, 0, door, spring, rise, 0.50, faces=(1,))
    q = kit.Piece(5)
    g.doorway(q, -0.50, door, spring, 0, 2)
    merge(p, q)
    t = np.linspace(0, 2 * np.pi, 25)
    for y in (-0.48, 0.48):
        s = -1 if y < 0 else 1
        ring = [(math.cos(b) * (R + 0.05), y, zc + math.sin(b) * (R + 0.05)) for b in (t if y < 0 else t[::-1])]
        p.rib([(b * 1.2, d) for b, d in MOULD], ring, 0, 12, up=(0, 1, 0) if y < 0 else (0, -1, 0))
    ring = np.array([(math.cos(b) * R, zc + math.sin(b) * R) for b in t])
    p.add(np.array([(x, y, z) for y in (-0.45, 0.45) for x, z in ring]), [(i, i + 1, 25 + i + 1, 25 + i) for i in range(24)], 0, seed=0.3)
    c = np.array([0, 0, zc])
    p.rib(BAR, [c + [math.cos(b) * 0.42, 0, math.sin(b) * 0.42] for b in np.linspace(0, 2 * np.pi, 15)], up=(0, 1, 0))
    for i in range(8):                                                                             # the spokes that are left of it
        if i in (1, 2, 6):
            continue
        b = i * math.pi / 4 + 0.2
        u = np.array([math.cos(b), 0, math.sin(b)])
        p.rib(BAR, [c + u * 0.46, c + u * (1.0 if i == 3 else R)], up=(0, 1, 0))
        if i in (4, 7, 0):
            m, w = b + math.pi / 8, np.linspace(0, math.pi, 7)
            e0, e1 = c + np.array([math.cos(b), 0, math.sin(b)]) * 1.22, c + np.array([math.cos(b + math.pi / 4), 0, math.sin(b + math.pi / 4)]) * 1.22
            o = np.array([math.cos(m), 0, math.sin(m)])
            p.rib(BAR, [(e0 + e1) / 2 + (e0 - e1) / 2 * math.cos(j) + o * 0.30 * math.sin(j) for j in w], up=(0, 1, 0))
    for s, hs in ((-1, (5.2, 9.2)), (1, (5.2, 6.6))):
        x = s * (wide / 2 - 0.55)
        for z0, z1, out, up in ((-UNDER, hs[0], 1.05, 0.40), (hs[0], hs[1], 0.66, 0.60)):
            n = max(1, int(round((z1 - max(z0, 0)) / 0.80)))
            cuts = np.linspace(max(z0, 0), z1, n + 1)
            cuts[0] = z0
            for u, v in zip(cuts[:-1], cuts[1:]):
                p.block((1.0 + rng.uniform(-0.01, 0.03), out, v - u - 0.01), (x, -0.50 - out / 2 + 0.02, (u + v) / 2), 0.04, None, 0, 0.4)
            weathering(p, x, -0.48, -1, out, 1.10, z1, up, 0.12)
        a.hull.box("walls", "STONE", (x, -0.98, -UNDER), (1.0, 1.0, UNDER + hs[0]))
        a.hull.box("walls", "STONE", (s * (SPAN + door / 2) / 2, 0, -UNDER), (SPAN - door / 2, 1.04, UNDER + (8.6 if s < 0 else 7.0)))
    for i in range(4):
        p.block((1.66, 0.24, 0.20), (-2.52 + i * 1.68, -0.56, 5.0), 0.05)
    a.hull.box("walls", "STONE", (0, 0, spring + 0.75), (door, 1.04, 5.9 - spring - 0.75), under=True)
    a.hull.box("steps", "STONE", (0, -0.2, -0.6), (door + 0.3, 1.7, 0.66))
    p.block((door + 0.3, 1.7, 0.6), (0, -0.2, -0.24), 0.04)
    a.beside()

    a = k.piece("abbey choir")                                                                     # three tall windows, side by side
    p = a["ruin"]
    high = (13, 14, 16, 17, 17, 18, 19, 19, 18, 18, 17, 16, 16, 15, 13, 11)
    sl, holes, all_ = 3 * course, [], ((-2.45, 1.50, 3.15, 1.70), (0.0, 1.66, 4.20, 1.90), (2.45, 1.50, 3.15, 1.70))
    for x, w, spring, rise in all_:
        holes += sill(g.arched(SPAN + x, w, spring, rise, course, room=0.02), sl)
    ashlar(p, high, holes, wide, 0.50, course=course, stone=1.30, alone=True)
    foot(p, wide, 0.50)
    for i, (x, w, spring, rise) in enumerate(all_):
        frame(p, x, sl, w, spring, rise, 0.50)
        if i != 2:
            tracery(p, x, sl, w, spring, rise, gone=0.0 if i else 0.55)
    p.block((wide - 0.9, 1.24, 0.18), (0, 0, sl - 0.06), 0.05)
    a.hull.box("walls", "STONE", (0, 0, -UNDER), (wide, 1.04, UNDER + sl + 0.03))
    for x0, x1 in ((-SPAN, -3.20), (-1.70, -0.83), (0.83, 1.70), (3.20, SPAN)):
        a.hull.box("walls", "STONE", ((x0 + x1) / 2, 0, sl), (x1 - x0, 1.04, 7.2 - sl))
    a.hull.box("walls", "STONE", (0, 0, 6.2), (wide - 1.6, 1.04, 2.2), under=True)
    a.beside()


# ----------------------------------------------------------------------------------------------------------- the castle

def rampart(a, wide, x=0.0, open_=(), low=0.0, parapet=True, inner=True):
    """A length of the castle's wall: two faces, flagstones on top, and battlements at the back."""
    p, rng = a["ruin"], a.rng
    n = int(round(WALK / COURSE))
    for y, s in ((-THICK, -1), (THICK, 1)):
        if s < 0 and not inner:
            continue
        for r in range(n):
            holes = [(u, v) for u, v, c, d in open_ if c < (r + 0.5) * COURSE < d]
            free, at = [], 0.0
            for u, v in holes:
                free.append((at, u))
                at = v
            free.append((at, wide))
            for u, v in free:
                if v - u < 0.06:
                    continue
                m = max(1, int(round((v - u) / 0.85)))
                cuts = np.linspace(u, v, m + 1)
                if m > 1:
                    cuts[1:-1] += rng.uniform(-0.15, 0.15, m - 1) + (0.2 if r % 2 else -0.12)
                for i, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
                    if holes and (i == 0 and u > 0 or i == m - 1 and v < wide):
                        p.block((x1 - x0 - 0.008, 0.5, COURSE - 0.008), (x + (x0 + x1) / 2 - wide / 2, y - s * 0.25, (r + 0.5) * COURSE), 0.03)
                    else:
                        cushion(p, x + x0 - wide / 2 + 0.004, x + x1 - wide / 2 - 0.004, r * COURSE + 0.003, (r + 1) * COURSE - 0.003, y + rng.uniform(-0.02, 0.02), s, 0.030, rng.random())
        m = max(2, int(round(wide / 1.05)))
        for i in range(m):
            p.block((wide / m - 0.01, 0.30, UNDER + 0.34), (x - wide / 2 + (i + 0.5) * wide / m, y - s * 0.09, (0.34 - UNDER) / 2), 0.04, None, 0, 0.4)
    # (dark between them, so that nobody looks through the joints)
    for y in (-THICK + 0.25, THICK - 0.25):
        if not open_:
            p.add([(x - wide / 2, y, -0.5), (x + wide / 2, y, -0.5), (x + wide / 2, y, WALK), (x - wide / 2, y, WALK)], [(0, 1, 2, 3)], 0, seed=0.5)
    m = max(3, int(round(wide / 0.84)))
    for i in range(m):
        cuts = np.linspace(-THICK - 0.06, THICK - 0.5, 4) + np.concatenate([[0], rng.uniform(-0.12, 0.12, 2), [0]])
        for y0, y1 in zip(cuts[:-1], cuts[1:]):
            p.block((wide / m - 0.014, y1 - y0 - 0.014, 0.16), (x - wide / 2 + (i + 0.5) * wide / m, (y0 + y1) / 2, WALK - 0.075 + rng.normal(0, 0.006)), 0.03, (rng.normal(0, 0.008), rng.normal(0, 0.008), 0), 0, 0.5)
    if parapet:
        battlements(p, rng, np.array([(x - wide / 2, THICK - 0.25), (x + wide / 2, THICK - 0.25)]), max(2, int(round(wide / 2.1))))


def battlements(p, rng, line, n, gone=0.12):
    """A breastwork 0.5 thick from one end of ``line`` to the other, with a merlon in each of its n parts."""
    a, b = np.append(line[0], 0.0), np.append(line[-1], 0.0)
    d, L = kit.unit(b - a), np.linalg.norm(b - a)
    turn = (0, 0, math.atan2(d[1], d[0]))
    w = L / n
    for i in range(n):
        m = a + d * (i + 0.5) * w
        for r in range(2):
            for s in (-1, 1):
                p.block((w / 2 - 0.01, 0.50, 0.46), m + d * s * w / 4 + [0, 0, WALK + 0.23 + r * 0.465], 0.035, turn, 0, 0.4)
        if rng.random() < gone:
            continue
        for r in range(2):
            p.block((w * 0.56, 0.48, 0.44), m + [0, 0, WALK + 0.93 + 0.23 + r * 0.45], 0.04, turn, 0, 0.5)
        p.block((w * 0.62, 0.60, 0.12), m + [0, 0, WALK + 0.93 + 0.97], 0.04, turn, 0, 0.4)


def castle(k):
    a = k.piece("rampart")
    rampart(a, SPAN)
    a.hull.box("ramparts", "STONE", (0, 0, -UNDER), (SPAN, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", (0, THICK - 0.25, WALK), (SPAN, 0.50, 1.60))
    a.beside(((-HALF - 4.2, -THICK, -2), (-HALF, THICK, WALK)), ((HALF, -THICK, -2), (HALF + 4.2, THICK, WALK)))

    a = k.piece("rampart gate")                                                                    # a way through under it
    wide, spring, rise = 2.70, 1.66, 1.18
    q = kit.half_arch(wide, rise, 24)
    hole = [(HALF - h, HALF + h, r * COURSE - 0.01, (r + 1) * COURSE + 0.01) for r in range(7)
            for h in [wide / 2 + 0.02 - (float(np.interp((r + 0.5) * COURSE - spring, q[:, 1], q[:, 0])) if (r + 0.5) * COURSE > spring else 0)] if h > 0.1]
    rampart(a, SPAN, open_=hole)
    p = a["ruin"]
    for s in (-1, 1):
        line = [(x, s * THICK, z) for x, z in outline(0, 0, wide, spring, rise)]
        p.rib(MOULD, line if s < 0 else line[::-1], 0, 14, up=(0, 1, 0) if s < 0 else (0, -1, 0))
    g.tunnel(p, wide, spring, rise, 2 * THICK - 0.1, 0, (0, -THICK + 0.05, 0), 0.0, 4)
    p.block((wide + 0.6, 2 * THICK + 0.4, 0.5), (0, 0, -0.20), 0.03)
    for s in (-1, 1):
        a.hull.box("ramparts", "STONE", (s * (HALF + wide / 2) / 2, 0, -UNDER), (HALF - wide / 2, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", (0, 0, spring + rise - 0.10), (wide, 2 * THICK, WALK - spring - rise + 0.10), under=True)
    a.hull.box("ramparts", "STONE", (0, 0, -0.6), (wide, 2 * THICK + 0.4, 0.65))
    a.hull.box("ramparts", "STONE", (0, THICK - 0.25, WALK), (SPAN, 0.50, 1.60))
    a.beside()

    a = k.piece("rampart stair")                                                                   # two lengths of it, with steps up the inner side
    rampart(a, 2 * SPAN)
    p, rng, n, tread, w = a["ruin"], a.rng, 20, 0.37, 1.50
    x0, rise = -SPAN + 0.35, WALK / n
    for i in range(n):
        x = x0 + (i + 0.5) * tread
        p.block((tread + 0.08, w, 0.22), (x, -THICK - w / 2 + 0.02, (i + 1) * rise - 0.11), 0.028, (rng.normal(0, 0.006), rng.normal(0, 0.006), 0), 0, 0.5)
    for r in range(8):
        u = x0 + max(0, (r + 0.4) * COURSE / rise) * tread
        end = x0 + n * tread + 0.55
        if end - u > 0.3:
            m = max(1, int(round((end - u) / 0.9)))
            cuts = np.linspace(u, end, m + 1)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                p.block((c1 - c0 - 0.01, 0.40, COURSE - 0.008), ((c0 + c1) / 2, -THICK - w + 0.20, (r + 0.5) * COURSE - 0.14), 0.03, None, 0, 0.4)
    p.block((0.60, w, 0.20), (x0 + n * tread + 0.26, -THICK - w / 2 + 0.02, WALK - 0.10), 0.03)
    p.block((n * tread + 0.6, w - 0.05, 1.5), (x0 + n * tread / 2 + 0.2, -THICK - w / 2, -0.76), 0.03)
    a.hull.box("ramparts", "STONE", (0, 0, -UNDER), (2 * SPAN, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", (0, THICK - 0.25, WALK), (2 * SPAN, 0.50, 1.60))
    y0, y1, x1 = -THICK - w, -THICK + 0.02, x0 + n * tread
    a.hull.prism("steps", "STONE", [(x0 - tread * 0.5, y0), (x1, y0), (x1, y1), (x0 - tread * 0.5, y1)], -UNDER, np.array([0.0, WALK, WALK, 0.0]))
    a.hull.box("steps", "STONE", (x1 + 0.27, (y0 + y1) / 2, -UNDER), (0.56, y1 - y0, UNDER + WALK))
    a.beside()

    a = k.piece("rampart breach")                                                                  # where it has fallen: one climbs over what lies there
    p, rng = a["ruin"], a.rng
    for s in (-1, 1):
        for r in range(8):                                                                         # its broken ends
            L = 0.95 - 0.09 * r + rng.uniform(-0.10, 0.12)
            if L < 0.2:
                continue
            for y, w in ((-THICK + 0.33, 0.66), (0.0, 1.28), (THICK - 0.33, 0.66)):
                q = L + rng.uniform(-0.18, 0.18)
                if q > 0.15:
                    p.block((q, w - 0.02, COURSE - 0.01), (s * (HALF - q / 2), y, (r + 0.5) * COURSE), 0.04, (0, 0, rng.normal(0, 0.03)), 0, 0.7)
        a.hull.box("ramparts", "STONE", (s * (HALF - 0.30), 0, -UNDER), (0.60, 2 * THICK, UNDER + WALK - 0.2))
    slope = lambda y: WALK * 0.86 * np.clip(1 - (np.abs(y) - 0.7) / 3.7, 0, 1)
    for _ in range(84):
        x, y = rng.uniform(-HALF + 0.15, HALF - 0.15), rng.uniform(-4.2, 4.2)
        s = rng.uniform(0.28, 0.85) * (1.0 if rng.random() < 0.6 else 0.6)
        z = float(slope(y))
        p.block(np.array([1.3, 0.9, 0.62]) * s, (x * (1 - 0.10 * abs(y) / 4), y, z - 0.16 * s + rng.uniform(-0.04, 0.06)), 0.05, tuple(rng.normal(0, 0.24, 2)) + (rng.uniform(0, 6.3),), 0, 0.8)
    V = [(x, y, float(slope(y)) - 0.10) for y in (-4.6, -2.6, -0.7, 0.7, 2.6, 4.6) for x in (-HALF + 0.1, 0, HALF - 0.1)]
    a["earth"].add(V, [(i * 3 + j, i * 3 + j + 1, i * 3 + j + 4, i * 3 + j + 3) for i in range(5) for j in range(2)], 0)
    scree(a["ruin"], (0, -3.5, -0.05), 1.9, 17, (0.10, 0.46), 0, 0.10)
    scree(a["ruin"], (0, 3.5, -0.05), 1.9, 13, (0.10, 0.46), 0, 0.10)
    top = float(slope(0))
    a.hull.mesh("rubble", "STONE", [(-HALF, -4.45, -0.05), (HALF, -4.45, -0.05), (HALF, -0.7, top), (-HALF, -0.7, top), (HALF, 0.7, top), (-HALF, 0.7, top), (HALF, 4.45, -0.05), (-HALF, 4.45, -0.05)],
                [(0, 1, 2, 3), (3, 2, 4, 5), (5, 4, 6, 7)])
    for s in (-1, 1):                                                                              # (closed at its sides)
        P = [(s * HALF, -4.45, -0.05), (s * HALF, -0.7, top), (s * HALF, 0.7, top), (s * HALF, 4.45, -0.05), (s * HALF, 4.45, -UNDER), (s * HALF, -4.45, -UNDER)]
        a.hull.mesh("rubble", "STONE", P, [tuple(range(6)) if s < 0 else tuple(range(6))[::-1]])
    a.beside()

    a = k.piece("rampart tower")                                                                   # at a corner: the walls leave it toward +x and toward -y
    p, rng, R = a["ruin"], a.rng, 2.95
    n = 26
    for r in range(int(round(WALK / COURSE)) + 1):
        z0 = r * COURSE
        for i in range(n):
            t0, t1 = (i + 0.5 * (r % 2)) * 2 * math.pi / n, (i + 1 + 0.5 * (r % 2)) * 2 * math.pi / n
            m = (t0 + t1) / 2
            h = COURSE if r < 8 else 0.20
            q = kit.Piece(int(rng.integers(1 << 30)))
            L = 2 * (R + (0.0 if r < 8 else 0.10)) * math.sin(math.pi / n)
            cushion(q, -L / 2 + 0.004, L / 2 - 0.004, z0 + 0.003, z0 + h - 0.003, 0.0, -1, 0.032, rng.random())
            merge(p, q, m + math.pi / 2, (math.cos(m) * (R - 0.02 + (0.10 if r == 8 else 0)), math.sin(m) * (R - 0.02 + (0.10 if r == 8 else 0)), 0))
    V, F = kit.lathe([(R + 0.18, -UNDER), (R + 0.18, 0.20), (R - 0.02, 0.36)], n)
    p.add(V, F[:-2], 0, flat=True)
    p.turned([(R - 0.14, 0.0), (R - 0.14, WALK - 0.02)], (0, 0, 0), n, 0, seed=0.5)                # (dark between the joints)
    for ring, m in ((0.0, 1), (0.95, 8), (1.85, 15), (2.72, 22)):                                  # its floor, ring after ring
        if ring == 0:
            p.turned([(0.50, WALK - 0.14), (0.50, WALK + 0.004), (0.46, WALK + 0.03)], (0, 0, 0), 12, 0)
            continue
        for i in range(m):
            t = (i + 0.5) * 2 * math.pi / m
            p.block((0.86, 2 * math.pi * ring / m - 0.03, 0.16), (math.cos(t) * ring, math.sin(t) * ring, WALK - 0.06 + rng.normal(0, 0.006)), 0.03, (0, 0, t), 0, 0.5)
    a0, a1, m = math.radians(28), math.radians(242), 9
    for i in range(m):                                                                             # the breastwork, all round but for the two ways out
        t0, t1 = a0 + (a1 - a0) * i / m, a0 + (a1 - a0) * (i + 1) / m
        q = np.array([(math.cos(t) * (R - 0.22), math.sin(t) * (R - 0.22)) for t in (t1, t0)])
        battlements(p, rng, q, 1, 0.15)
        c, w = q.mean(0), np.linalg.norm(q[1] - q[0])
        a.hull.box("ramparts", "STONE", (c[0], c[1], WALK), (w + 0.12, 0.50, 1.60), math.atan2(q[1][1] - q[0][1], q[1][0] - q[0][0]))
    a.hull.post("ramparts", "STONE", (0, 0, -UNDER), R - 0.04, UNDER + WALK, 14)
    a.beside()

    a = k.piece("rampart end")                                                                     # where it stops
    p, rng = a["ruin"], a.rng
    high = (8, 8, 7, 6, 5, 3, 2, 1)
    for r in range(8):
        L = sum(1 for h in high if h > r) * SPAN / 8 + rng.uniform(-0.1, 0.1)
        m = max(1, int(round(L / 0.9)))
        cuts = np.linspace(0, L, m + 1)
        for i, (x0, x1) in enumerate(zip(cuts[:-1], cuts[1:])):
            last = i == m - 1
            for y, w in ((-THICK + 0.33, 0.66), (THICK - 0.33, 0.66)) + (((0.0, 1.28),) if last else ()):
                p.block((x1 - x0 - 0.01, w - 0.01, COURSE - 0.008), (-HALF + (x0 + x1) / 2, y, (r + 0.5) * COURSE), 0.036, (0, 0, rng.normal(0, 0.02)) if last else None, 0, 0.5)
    for i, h in enumerate(high):
        x = -HALF + (i + 0.5) * SPAN / 8
        p.block((SPAN / 8 + 0.02, 1.4, 0.3), (x, 0, h * COURSE - 0.16), 0.04, (0, rng.normal(0, 0.02), 0))
        a.hull.box("ramparts", "STONE", (x, 0, -UNDER), (SPAN / 8, 2 * THICK, UNDER + h * COURSE))
    p.block((SPAN, 2 * THICK + 0.1, UNDER), (0, 0, -UNDER / 2), 0.03)
    scree(p, (1.5, -1.2, -0.05), 1.5, 26, (0.12, 0.55), 0, 0.25)
    scree(p, (1.5, 1.3, -0.05), 1.4, 20, (0.12, 0.50), 0, 0.2)
    a.beside()


# ----------------------------------------------------------------------------------------------------------- the temple

def drum(p, r0, r1, z0, z1, at=(0, 0, 0), turn=None, flutes=18, spin=0.0, cap=False, seed=None):
    """A piece of a fluted shaft."""
    t = np.arange(2 * flutes) * math.pi / flutes + spin
    k = np.where(np.arange(2 * flutes) % 2 == 0, 1.0, 0.93)
    ring = lambda r, z: np.stack([np.cos(t) * r * k, np.sin(t) * r * k, 0 * t + z], 1)
    n = 2 * flutes
    V = np.concatenate([ring(r0 * 0.985, z0), ring(r0, z0 + 0.012), ring(r1, z1 - 0.012), ring(r1 * 0.985, z1)])
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(3) for j in range(n)]
    if cap:
        F += [tuple(range(n))[::-1], tuple(3 * n + j for j in range(n))]
    p.add(V, F, 0, at, turn, seed=seed)


def temple(k):
    r = lambda z: 0.46 - 0.075 * (z / ORDER) ** 1.4                                                # (it narrows as it goes up, a little faster toward its top)
    cuts = np.linspace(0.30, ORDER - 0.62, 6)

    def base(p):
        p.block((1.24, 1.24, UNDER + 0.14), (0, 0, (0.14 - UNDER) / 2), 0.04)
        p.turned([(0.58, 0.14), (0.60, 0.18), (0.56, 0.23), (0.49, 0.25), (0.48, 0.30)], (0, 0, 0), 20)

    a = k.piece("temple column")
    p, rng = a["temple"], a.rng
    base(p)
    for u, v in zip(cuts[:-1], cuts[1:]):
        drum(p, r(u), r(v), u, v, spin=0)
    z = cuts[-1]
    p.turned([(0.40, z), (0.42, z + 0.05), (0.40, z + 0.09), (0.46, z + 0.18), (0.60, z + 0.30), (0.63, z + 0.36), (0.60, z + 0.38)], (0, 0, 0), 20)
    p.block((1.30, 1.30, 0.24), (0, 0, ORDER - 0.12), 0.03)
    a.hull.post("columns", "STONE", (0, 0, -UNDER), 0.44, UNDER + ORDER)
    a.beside()
    for name, high in (("temple column broken", 3), ("temple column low", 1)):
        a = k.piece(name)
        p, rng = a["temple"], a.rng
        base(p)
        for i, (u, v) in enumerate(zip(cuts[:high], cuts[1:high + 1])):
            drum(p, r(u), r(v), u, v, spin=0 if i < 2 else 0.14, at=(0.03, -0.02, 0) if i == 2 else (0, 0, 0))
        V, F = kit.rock((0.86, 0.84, 0.62), 90 + high, 3, 0.16, 3)
        p.add(V, F, 0, (0, 0, cuts[high] + 0.02), (0.22, -0.12, 0.4))
        scree(p, (0.7, -0.5, -0.03), 0.9, 10, (0.08, 0.36), 0, 0.08)
        a.hull.post("columns", "STONE", (0, 0, -UNDER), 0.46, UNDER + cuts[high] + 0.18)
        a.beside()
    a = k.piece("temple column fallen")                                                            # in pieces, as they rolled apart
    p, rng = a["temple"], a.rng
    x = -2.35
    for i, (u, v) in enumerate(zip(cuts[:-1], cuts[1:])):
        L, m = v - u, (r(u) + r(v)) / 2
        y, t = rng.uniform(-0.16, 0.16), rng.normal(0, 0.10)
        drum(p, r(u), r(v), -L / 2, L / 2, (x + L / 2, y, m - 0.10), rot(0, math.pi / 2, t) @ rot(0, 0, rng.uniform(0, 6)), cap=True)
        a.hull.box("fallen stones", "STONE", (x + L / 2, y, -0.4), (L, 1.62 * m, 0.40 + 1.80 * m - 0.06), t)
        x += L + rng.uniform(0.03, 0.22)
    p.block((1.28, 0.26, 1.24), (x + 0.32, 0.1, 0.42), 0.04, (0.32, 0.1, 1.45))
    scree(p, (0, -0.7, -0.03), 1.6, 14, (0.06, 0.30), 0, 0.05)
    a.beside()

    def beam(p, L, rng, at=(0, 0, 0), turn=None):
        """What lies on two of its columns: a plain course, a frieze with grooves in it, a ledge."""
        R, at = np.eye(3) if turn is None else rot(*turn), np.asarray(at, float)
        put = lambda s, c, b=0.03, t=(0, 0, 0): p.block(s, np.asarray(c, float) @ R.T + at, b, R @ rot(*t), 0, 0.4)
        put((L - 0.012, 1.02, 0.46), (0, 0, 0.23), 0.035)
        put((L - 0.012, 0.96, 0.44), (0, 0, 0.68), 0.02)
        n = 5
        for i in range(n):
            for s in (-1, 1):
                x = -L / 2 + (i + 0.5) * L / n
                for j in (-1, 0, 1):
                    put((0.085, 0.07, 0.38), (x + j * 0.115, s * 0.49, 0.68), 0.012)
        put((L - 0.012, 1.34, 0.16), (0, 0, 0.98), 0.03)

    a = k.piece("temple beam")                                                                     # on two columns SPAN apart
    p = a["temple"]
    beam(p, SPAN, a.rng, (0, 0, ORDER))
    a.hull.box("walls", "STONE", (0, 0, ORDER), (SPAN, 1.02, 1.06), under=True)
    a.beside(((-HALF - 0.4, -0.4, -2), (-HALF + 0.4, 0.4, ORDER)), ((HALF - 0.4, -0.4, -2), (HALF + 0.4, 0.4, ORDER)))
    a = k.piece("temple beam fallen")
    p = a["temple"]
    beam(p, 3.3, a.rng, (0.1, 0.0, -0.10), (0.16, -0.20, 0.0))
    scree(p, (0.6, -0.8, -0.03), 1.4, 18, (0.08, 0.40), 0, 0.08)
    q = [(-1.55, -0.60), (1.75, -0.60), (1.75, 0.60), (-1.55, 0.60)]
    a.hull.prism("fallen stones", "STONE", q, -0.4, np.array([0.55, 1.20, 1.38, 0.72]))
    a.beside()
    a = k.piece("temple gable")                                                                    # over its front: four columns wide
    p, rng, W, H = a["temple"], a.rng, 1.5 * SPAN + 0.66, 2.15
    z = ORDER + 1.06
    p.slab([(-W + 0.4, 0), (W - 0.4, 0), (0.0, H - 0.18)], 0.42, 0.03, (0, 0.10, z))
    for s in (-1, 1):
        t, L = math.atan2(H, W), math.hypot(H, W)
        n = 6
        for i in range(n):
            if s > 0 and i == 4:
                continue
            c = np.array([s * W * (1 - (i + 0.5) / n), 0, z + H * (i + 0.5) / n + 0.05])
            p.block((L / n - 0.014, 1.30, 0.22), c, 0.035, (0, s * t, 0), 0, 0.5)
    p.block((0.62, 1.34, 0.46), (0, 0, z + H + 0.12), 0.05)
    for x, h, w in ((0.0, 1.32, 0.50), (-1.35, 1.02, 0.44), (1.35, 0.98, 0.44), (-2.75, 0.66, 0.40), (2.75, 0.62, 0.40)):          # those who were carved there have lost their faces
        def f(P, h=h, w=w):
            d = kit.d_limb(P, (0, 0, 0.0), (0, 0, h * 0.62), w * 0.42, w * 0.34)
            d = kit.join(d, kit.d_ball(P, (0, -0.04, h * 0.84), w * 0.30), 0.06)
            for s in (-1, 1):
                d = kit.join(d, kit.d_limb(P, (s * w * 0.32, 0, h * 0.60), (s * w * 0.55, -0.06, h * 0.28), w * 0.15, w * 0.11), 0.06)
            return d + 0.012 * noise(P, 6.0, 2, 4)
        V, F = kit.carve(f, (-w, -w * 0.7, -0.02), (w, w * 0.7, h + 0.1), 0.05, 420)
        p.add(V, F, 0, (x, -0.22, z + 0.02))
    a.hull.prism("walls", "STONE", [(-W, -0.6), (W, -0.6), (W, 0.6), (-W, 0.6)], z, z + 0.3, under=True)
    a.hull.mesh("walls", "STONE", [(-W, y, z) for y in (-0.6, 0.6)] + [(W, y, z) for y in (-0.6, 0.6)] + [(0, y, z + H) for y in (-0.6, 0.6)], [(0, 2, 4), (3, 1, 5), (2, 3, 5, 4), (1, 0, 4, 5)])
    a.beside()


# ------------------------------------------------------------------------------------------------------ a king of stone

def giants(k):
    a = k.piece("giant head")                                                                      # half in the ground, with its crown on

    def head(P):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        Q = np.stack([x, y, z], 1)                                                                 # (both halves of a face are one)
        d = kit.d_ball(P, (0, 0.10, 1.35), (0.92, 1.05, 1.20))
        d = kit.join(d, kit.d_ball(P, (0, -0.34, 0.62), (0.66, 0.66, 0.62)), 0.25)
        d = kit.join(d, kit.d_limb(Q, (0.0, -0.93, 1.52), (0.52, -0.72, 1.60), 0.13, 0.10), 0.12)  # brows
        d = kit.cut(d, kit.d_ball(Q, (0.36, -1.02, 1.32), (0.25, 0.22, 0.16)), 0.08)
        d = kit.join(d, kit.d_ball(Q, (0.35, -0.80, 1.31), (0.20, 0.16, 0.14)), 0.03)              # lids that are closed
        d = kit.cut(d, kit.d_limb(Q, (0.20, -1.00, 1.27), (0.50, -0.92, 1.28), 0.018), 0.02)
        d = kit.join(d, kit.d_limb(P, (0, -0.96, 1.50), (0, -1.22, 1.02), 0.09, 0.15), 0.08)       # the nose
        d = kit.join(d, kit.d_ball(Q, (0.12, -1.10, 0.98), 0.09), 0.05)
        d = kit.join(d, kit.d_ball(Q, (0.42, -0.72, 1.00), (0.26, 0.24, 0.22)), 0.12)              # cheeks
        d = kit.join(d, kit.d_limb(Q, (0.0, -1.04, 0.80), (0.42, -0.86, 0.66), 0.10, 0.05), 0.05)  # what hangs over the mouth
        beard = kit.join(kit.d_limb(P, (0, -0.62, 0.42), (0, -0.66, -0.75), 0.52, 0.26), kit.d_limb(Q, (0.55, -0.42, 0.95), (0.42, -0.50, 0.10), 0.18, 0.26), 0.15)
        beard = beard + 0.030 * np.sin(P[:, 0] * 21 + 1.6 * np.sin(z * 4.0))
        d = kit.join(d, beard, 0.05)
        d = kit.join(d, kit.d_limb(Q, (0.86, 0.05, 1.45), (0.88, 0.0, 1.05), 0.12, 0.08), 0.06)    # ears
        hair = kit.d_ball(P, (0, 0.34, 1.30), (1.02, 0.98, 1.28)) + 0.028 * np.sin(np.arctan2(P[:, 0], P[:, 1] - 0.3) * 26 + 1.5 * np.sin(z * 3))
        d = kit.join(d, np.maximum(hair, -(y + 0.25)), 0.05)
        q = np.hypot(P[:, 0], (y - 0.10) * 0.92)                                                   # the crown
        band = np.maximum(np.abs(q - 0.93) - 0.11, np.abs(z - 2.02) - 0.20)
        t = np.arctan2(P[:, 0], P[:, 1] - 0.1)
        points = np.maximum(np.abs(q - 0.95) - 0.09, np.maximum(1.9 - z, z - 2.20 - 0.42 * np.maximum(0, np.cos(t * 4)) ** 2))
        d = kit.join(d, kit.join(band, points, 0.02), 0.03)
        d = kit.cut(d, kit.d_box(P, (0.75, -0.55, 2.62), (0.5, 0.6, 0.52), 0.05, (0.2, 0.5, 0.3)), 0.02)             # a piece of it is gone
        crack = np.abs(P @ kit.unit((0.80, 0.35, 0.48)) - 0.62 + 0.10 * noise(P, 2.0, 2, 8)) - 0.012
        d = kit.cut(d, np.maximum(crack, -(y + 0.05)), 0.01)
        return d + 0.014 * noise(P, 3.4, 3, 6)
    V, F = kit.carve(head, (-1.3, -1.5, -0.95), (1.3, 1.45, 2.80), 0.042, 6200)
    a["temple"].add(V, F, 0, (0, 0.1, 0.30), (0.16, 0.24, 0.0))
    scree(a["temple"], (0.7, -1.4, -0.04), 1.3, 18, (0.08, 0.42), 0, 0.08)
    a.hull.post("statues", "STONE", (0.12, 0.12, -0.5), 0.98, 2.35, 10)
    a.hull.post("statues", "STONE", (0.42, 0.10, 1.85), 0.88, 0.85, 8)
    a.hull.box("statues", "STONE", (0.05, -0.80, -0.5), (0.95, 0.9, 1.45))
    a.beside()

    a = k.piece("giant hand")                                                                      # it comes up out of the ground, and closes on nothing

    def hand(P):
        d = kit.d_limb(P, (0, 0.10, -0.6), (0, 0, 0.85), 0.40, 0.31)
        d = kit.join(d, kit.d_box(P, (0, 0, 1.42), (0.46, 0.17, 0.46), 0.15, (0.05, 0, 0)), 0.16)
        cuff = np.maximum(kit.d_limb(P, (0, 0.12, -0.8), (0, 0.06, 0.34), 0.56, 0.50), P[:, 2] - 0.34) + 0.02 * np.sin(np.arctan2(P[:, 0], P[:, 1]) * 14)
        d = np.minimum(d, cuff)
        for i, (x, l) in enumerate(((-0.36, 0.86), (-0.12, 1.0), (0.12, 0.95), (0.35, 0.76))):
            p0 = np.array([x, 0.0, 1.80])
            p1 = p0 + np.array([x * 0.22, -0.06, 0.44 * l])
            p2 = p1 + np.array([x * 0.10, -0.30, 0.26 * l])
            p3 = p2 + np.array([0.0, -0.30, -0.02])
            for u, v, r0, r1 in ((p0, p1, 0.125, 0.115), (p1, p2, 0.118, 0.100), (p2, p3, 0.102, 0.078)):
                d = kit.join(d, kit.d_limb(P, u, v, r0, r1), 0.05)
        p0, p1, p2 = np.array([0.42, -0.06, 1.16]), np.array([0.74, -0.24, 1.56]), np.array([0.66, -0.50, 1.88])
        d = kit.join(d, kit.d_limb(P, p0, p1, 0.17, 0.125), 0.08)
        d = kit.join(d, kit.d_limb(P, p1, p2, 0.125, 0.09), 0.05)
        ring = np.maximum(np.abs(np.hypot(P[:, 0] - 0.13, P[:, 1] + 0.03) - 0.135) - 0.035, np.abs(P[:, 2] - 1.99) - 0.05)
        return np.minimum(d, ring) + 0.010 * noise(P, 4.0, 3, 9)
    V, F = kit.carve(hand, (-0.95, -0.95, -0.7), (1.05, 0.80, 2.75), 0.036, 4200)
    a["temple"].add(V, F, 0, (0, 0, 0.0), (0.10, 0.12, 0.0))
    scree(a["temple"], (0, 0, -0.05), 1.3, 22, (0.08, 0.40), 0, 0.10)
    a.hull.post("statues", "STONE", (0.05, 0.02, -0.5), 0.42, 1.55, 8)
    a.hull.box("statues", "STONE", (0.18, -0.08, 1.05), (1.05, 0.62, 1.55))
    a.beside()

    a = k.piece("giant sword")                                                                     # twice as tall as a house door, its point deep in the earth
    p, R = a["iron leather"], rot(0.07, 0.10, 0)
    rings = [np.array([(-w, 0, z), (0, -t, z), (w, 0, z), (0, t, z)]) for z, w, t in ((-1.2, 0.17, 0.05), (0.0, 0.22, 0.062), (2.6, 0.26, 0.070), (4.35, 0.29, 0.078))]
    V, F, UV = kit.loft(rings)
    V, F = np.asarray(V), F
    p.add(V, F, 0, (0, 0, 0), R, flat=True)
    for s in (-1, 1):                                                                              # a groove down each face
        p.add(np.array([(-0.05, s * 0.066, 0.9), (0.05, s * 0.066, 0.9), (0.055, s * 0.074, 4.3), (-0.055, s * 0.074, 4.3)]) @ R.T, [(0, 1, 2, 3)], 0, seed=0.05)
        p.rib([(-0.10, -0.09), (0.10, -0.09), (0.10, 0.09), (-0.10, 0.09)], np.array([(0, 0, 4.42), (s * 0.55, 0, 4.42), (s * 0.98, 0, 4.34), (s * 1.14, 0, 4.18)]) @ R.T, 0, up=(0, 1, 0))
        p.turned([(0.0, -0.16), (0.12, -0.10), (0.15, 0.0), (0.12, 0.10), (0.0, 0.16)], np.array([s * 1.18, 0, 4.13]) @ R.T, 10, 0)
    p.tube(np.array([(0, 0, 4.45), (0, 0, 5.0), (0, 0, 5.62)]) @ R.T, [0.10, 0.115, 0.095], 10, 1)
    for z in np.linspace(4.6, 5.5, 7):
        p.turned([(0.118, -0.02), (0.13, 0), (0.118, 0.02)], np.array([0, 0, z]) @ R.T, 10, 0, R)
    p.turned([(0.0, -0.20), (0.15, -0.14), (0.20, 0.0), (0.15, 0.14), (0.0, 0.20)], np.array([0, 0, 5.80]) @ R.T, 12, 0, R)
    scree(a["pebble"], (0, 0, -0.05), 0.9, 16, (0.08, 0.36), 0, 0.10)
    a.hull.box("statues", "METAL", (0.12, -0.10, -0.6), (0.50, 0.20, 5.0))
    a.hull.box("statues", "METAL", (0.44, -0.30, 4.25), (2.3, 0.22, 0.34), under=True)
    a.beside()

    a = k.piece("giant feet")                                                                      # on their stone, and nothing above the knee
    p, rng = a["temple"], a.rng
    p.block((3.30, 2.70, 0.34), (0, 0, 0.12), 0.05)
    for z, s, b in ((0.60, (2.90, 2.30, 0.66), 0.05), (1.02, (3.10, 2.50, 0.20), 0.05)):
        p.block(s, (0, 0, z), b)
    p.block((3.3, 2.7, UNDER), (0, 0, -UNDER / 2), 0.04)
    for i in range(3):
        p.block((0.70, 0.05, 0.30), (-0.84 + i * 0.84, -1.16, 0.60), 0.02, None, 0, 0.6)

    def legs(P):
        d = np.full(len(P), 1e3)
        for s, h, fwd in ((-1, 1.65, -0.28), (1, 1.05, 0.10)):
            x = s * 0.62
            f = kit.d_limb(P, (x, fwd + 0.42, 0.22), (x * 1.08, fwd - 0.38, 0.13), 0.25, 0.19)
            f = kit.join(f, kit.d_limb(P, (x, fwd + 0.34, 0.25), (x, fwd + 0.30, 2.2), 0.23, 0.40), 0.12)
            f = np.maximum(f, P[:, 2] - h - 0.16 * noise(P, 1.6, 2, 5 + s))
            for j in range(4):
                f = kit.join(f, kit.d_ball(P, (x * 1.08 - 0.15 + 0.10 * j, fwd - 0.56 + 0.03 * abs(j - 1), 0.09), 0.075), 0.02)
            sole = kit.d_box(P, (x * 1.03, fwd - 0.02, 0.035), (0.28, 0.66, 0.035), 0.03)
            straps = np.maximum(f - 0.022, np.abs(np.sin((P[:, 2] * 1.0 + 0.6 * np.abs(P[:, 0] - x)) * 9.0)) - 0.30)
            d = np.minimum(d, np.minimum(np.minimum(f, sole), np.where(P[:, 2] < 1.1, straps, 1e3)))
        return d + 0.006 * noise(P, 5.0, 2, 3)
    V, F = kit.carve(legs, (-1.25, -1.15, -0.03), (1.25, 0.95, 1.95), 0.036, 3600)
    p.add(V, F, 0, (0, 0, 1.12))
    scree(p, (0.8, -1.9, -0.04), 1.3, 16, (0.10, 0.42), 0, 0.08)
    a.hull.box("statues", "STONE", (0, 0, -UNDER), (3.3, 2.7, UNDER + 0.29))
    a.hull.box("statues", "STONE", (0, 0, 0.2), (3.0, 2.4, 0.92))
    a.hull.box("statues", "STONE", (-0.62, 0.02, 1.1), (0.62, 0.72, 1.55))
    a.hull.box("statues", "STONE", (0.62, 0.40, 1.1), (0.60, 0.70, 0.95))
    a.beside()


# ------------------------------------------------------------------------------------------------------ what lies about

def chunk(p, rng, size, at, turn):
    """A piece of a wall that fell in one: three or four courses that still hold together."""
    R = rot(*turn)
    w, d, h = size
    rows = max(2, int(round(h / 0.40)))
    for r in range(rows):
        n = max(2, int(round(w / 0.62)))
        cuts = np.linspace(-w / 2, w / 2, n + 1)
        cuts[1:-1] += rng.uniform(-0.10, 0.10, n - 1) + (0.12 if r % 2 else -0.08)
        cuts[0] += rng.uniform(-0.05, 0.30)
        cuts[-1] -= rng.uniform(-0.05, 0.30)
        for u, v in zip(cuts[:-1], cuts[1:]):
            c = np.array([(u + v) / 2, 0, (r + 0.5) * h / rows - h / 2])
            p.block((v - u - 0.008, d, h / rows - 0.008), c @ R.T + at, 0.035, R, 0, 0.6)


def fallen(k):
    for i, (size, z, turn) in enumerate((((2.5, 0.84, 1.70), 0.36, (1.42, 0.07, 0.2)), ((1.75, 0.84, 1.75), 0.62, (0.42, 0.22, -0.1)))):
        a = k.piece(f"fallen wall {i + 1}")
        p, rng = a["ruin"], a.rng
        chunk(p, rng, size, np.array([0, 0, z]), turn)
        scree(p, (0.5, -0.8, -0.04), 1.2, 16, (0.08, 0.42), 0, 0.08)
        if i == 0:
            a.hull.box("fallen stones", "STONE", (0, 0.02, -0.4), (2.25, 1.62, 1.14), 0.2)
        else:
            a.hull.box("fallen stones", "STONE", (0, 0, -0.4), (1.60, 1.15, 1.75), -0.1)
        a.beside()
    for i, (w, h, n) in enumerate(((1.9, 0.95, 46), (1.25, 0.62, 28))):                            # heaps one can climb
        a = k.piece(f"stone heap {i + 1}")
        p, rng = a["ruin"], a.rng
        for j in range(n):
            t, r = rng.uniform(0, 6.283), w * rng.random() ** 0.6
            s = rng.uniform(0.30, 0.78) * (0.7 + 0.5 * (1 - r / w))
            z = h * (1 - r / w) ** 0.8
            p.block(np.array([1.3, 0.9, 0.66]) * s, (math.cos(t) * r, math.sin(t) * r, z - 0.20 * s), 0.05, tuple(rng.normal(0, 0.28, 2)) + (rng.uniform(0, 6.3),), 0, 0.8)
        scree(a["pebble"], (0, 0, -0.05), w * 1.35, 26, (0.05, 0.28), 0, 0.10)
        a.hull.heap("rubble", "STONE", (0, 0), w * 1.02, h, 9, 5 + i, -0.05)
        a.beside()
    a = k.piece("stone stair")                                                                     # it led to something once
    p, rng, wide, n, tread, rise = a["ruin"], a.rng, 2.10, 14, 0.32, 0.18
    high = n * rise
    for i in range(n):
        cuts = np.linspace(-wide / 2, wide / 2, 3 + i % 2) + np.concatenate([[0], rng.uniform(-0.15, 0.15, 1 + i % 2), [0]])
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            p.block((x1 - x0 - 0.01, tread + 0.10, 0.24), ((x0 + x1) / 2, -HALF + (i + 0.5) * tread - 0.2, (i + 1) * rise - 0.12 + rng.normal(0, 0.005)), 0.03, None, 0, 0.6)
    y1 = -HALF - 0.2 + n * tread
    for r in range(6):                                                                             # what carries it
        y0 = -HALF - 0.2 + max(0.0, ((r + 0.6) * COURSE / rise)) * tread
        for s in (-1, 1):
            L = y1 + 1.9 - y0 - (0.25 * r if r > 2 else 0) * 0.6
            if L < 0.3:
                continue
            m = max(1, int(round(L / 0.85)))
            cuts = np.linspace(y0, y0 + L, m + 1)
            cuts[-1] += rng.uniform(-0.22, 0.12)
            for u, v in zip(cuts[:-1], cuts[1:]):
                p.block((0.42, v - u - 0.01, COURSE - 0.008), (s * (wide / 2 + 0.05), (u + v) / 2, (r + 0.5) * COURSE - 0.10), 0.032, None, 0, 0.5)
    for i in range(2):
        for s in (-1, 1):
            p.block((wide / 2 - 0.02, 0.92, 0.22), (s * wide / 4, y1 + 0.46 + 0.94 * i, high - 0.11 + rng.normal(0, 0.008)), 0.035, (rng.normal(0, 0.01), rng.normal(0, 0.01), 0), 0, 0.7)
    for i in range(5):
        c = np.array([rng.uniform(-0.9, 0.9), y1 + 1.6 + rng.uniform(-0.1, 0.35), 0.42 * i + 0.2])
        p.block((0.9, 0.7, 0.42), c, 0.05, tuple(rng.normal(0, 0.05, 3)), 0, 0.8)
    p.block((wide + 0.4, HALF + 0.2 + y1 + 1.6, UNDER), (0, (-HALF - 0.2 + y1 + 1.6) / 2, -UNDER / 2 + 0.05), 0.03)
    scree(p, (0.2, y1 + 2.4, -0.05), 1.2, 22, (0.10, 0.50), 0, 0.22)
    x = wide / 2 + 0.26
    a.hull.prism("steps", "STONE", [(-x, -HALF - 0.35), (x, -HALF - 0.35), (x, y1), (-x, y1)], -UNDER, np.array([0.0, 0.0, high, high]))
    a.hull.box("steps", "STONE", (0, y1 + 0.92, -UNDER), (2 * x, 1.86, UNDER + high))
    a.beside()
    for i, (s, t) in enumerate((((1.30, 0.95, 0.90), 0.0), ((0.95, 0.95, 1.35), 0.04))):           # squared stones that were never laid
        a = k.piece(f"stone block {i + 1}")
        p = a["ruin"]
        p.block(np.array(s) + [0, 0, 0.3], (0, 0, s[2] / 2 - 0.15), 0.055, (t, t, 0.0), 0, 0.8)
        scree(p, (0.3, -0.5, -0.03), 0.7, 7, (0.06, 0.24), 0, 0.04)
        a.hull.box("fallen stones", "STONE", (0, 0, -0.3), (s[0], s[1], s[2] + 0.28))
        a.beside()
