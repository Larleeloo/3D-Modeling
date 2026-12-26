"""The walls, columns, vaults and floors of a crypt, as pieces that fit together in any plan (masonry.py says how).

``pieces(k)`` makes them all into the family ``k``: their names are what the game's planner calls for.
"""
import math

import numpy as np

import graves as g
import kit
from masonry import BAND, CLEAR, COURSE, EDGE, HALF, HIGH, LAYER, LOW, MOON, MORE, Recut, SPAN, TOP, WALL

# a moulding as wide as a band; the web of the vault ends inside of it on either side
BROAD = [(-0.31, 0.12), (-0.31, -0.10), (-0.25, -0.15), (-0.21, -0.15), (-0.19, -0.22), (-0.12, -0.27), (0.12, -0.27), (0.19, -0.22), (0.21, -0.15), (0.25, -0.15), (0.31, -0.10), (0.31, 0.12)]
LAP = 0.07                                                                # so far a vault goes on into the arches and walls round it: nobody sees between them
GATE = (2.4, 2.1, 2.28)                                                   # a way out: how wide, where its arch begins, how much higher that goes (graves.leaf closes it)
DOOR = (1.9, 1.62, 1.80)                                                  # a way from one part of a room to the next
SIDES = {"n": (0, 1), "e": (1, 0), "s": (0, -1), "w": (-1, 0)}


def pieces(k):
    columns(k)
    vaults(k)
    walls(k)
    wides(k)
    ways(k)
    floors(k)


# ------------------------------------------------------------------------------------------------------------- columns

def columns(k):
    a = k.piece("crypt column")
    g.column(a["stone"], (0, 0, 0), TOP, 0.30)
    a.hull.post("columns", "STONE", (0, 0, 0), 0.40, TOP - 0.2)
    a.hull.box("columns", "STONE", (0, 0, TOP - 0.2), (1.05, 1.05, 0.3), under=True)
    for name, sides in (("", ""), (" 1", "s"), (" 2", "se"), (" 2 across", "ew"), (" 3", "ews"), (" 4", "nesw")):
        a = k.piece("crypt pier" + name)
        pier(a["stone"], [SIDES[s] for s in sides])
        a.hull.box("columns", "STONE", (0, 0, 0), (0.70, 0.70, TOP))
        for s in sides:
            x, y = SIDES[s]
            a.hull.box("columns", "STONE", (0.42 * x, 0.42 * y, 0), (0.34, 0.34, TOP - 0.1))
        a.beside(*[((min(0.3 * x, 2.1 * x) - 0.3 * abs(y), min(0.3 * y, 2.1 * y) - 0.3 * abs(x), 0), (max(0.3 * x, 2.1 * x) + 0.3 * abs(y), max(0.3 * y, 2.1 * y) + 0.3 * abs(x), 5)) for n, (x, y) in SIDES.items() if n not in sides])
    a = k.piece("crypt lesene")                                                                 # what covers the seam in the middle of a wide wall
    p = a["stone"]
    for i in range(12):
        p.block((0.62 if i % 2 else 0.46, 0.20, COURSE - 0.008), (0, -BAND - 0.02 + p.rng.uniform(-0.01, 0.01), (i + 0.5) * COURSE), 0.022)
    p.block((0.80, 0.30, 0.24), (0, -BAND - 0.03, 0.12), 0.03)
    p.block((0.74, 0.32, 0.12), (0, -BAND - 0.03, LAYER + 0.02), 0.03)
    a.hull.box("columns", "STONE", (0, -BAND, 0), (0.62, 0.26, LAYER))
    a.beside(WALL(z=8))


def pier(p, sides, height=TOP, r=0.34):
    """A square pier of single stones, a slim round shaft before each of its sides that carries an arch."""
    p.block((r * 2 + 0.20, r * 2 + 0.20, 0.20), (0, 0, 0.10), 0.03)
    p.block((r * 2 + 0.10, r * 2 + 0.10, 0.10), (0, 0, 0.25), 0.035)
    n = 5
    h = (height - 0.30 - 0.34) / n
    for i in range(n):
        p.block((r * 2, r * 2, h - 0.007), (0, 0, 0.30 + (i + 0.5) * h), 0.03, (0, 0, p.rng.normal(0, 0.006)))
    p.block((r * 2 + 0.06, r * 2 + 0.06, 0.07), (0, 0, height - 0.305), 0.02)
    p.block((r * 2 + 0.02, r * 2 + 0.02, 0.15), (0, 0, height - 0.195), 0.02)
    p.block((r * 2 + 0.22, r * 2 + 0.22, 0.12), (0, 0, height - 0.06), 0.028)
    for x, y in sides:
        g.shaft(p, (x * (r + 0.07), y * (r + 0.07), 0), height, 0.15)


# -------------------------------------------------------------------------------------------------------------- vaults

def vaults(k):
    for name, hole, cross in (("crypt vault", None, True), ("crypt vault plain", None, False), ("crypt vault open", (0.25, -0.15, 0.85), True)):
        a = k.piece(name)
        g.bay(a["vault stone"], -EDGE, EDGE, -EDGE, EDGE, TOP, LOW, 0, 1, 10 if hole else 6, hole, cross, LAP)
        lid(a.hull, EDGE, EDGE, LOW)
        if hole:
            sky(a, hole, TOP + LOW, 0.75)
    for name, deep, hole in (("crypt wide vault", EDGE, None), ("crypt wide vault open", EDGE, (0.4, 0.1, 1.15)), ("crypt great vault", EDGE + HALF, None), ("crypt great vault open", EDGE + HALF, (0.45, -0.35, 1.75))):
        a = k.piece(name)
        wide = EDGE + HALF
        g.bay(a["vault stone"], -wide, wide, -deep, deep, TOP, HIGH, 0, 1, 18 if hole else 10, hole, lap=LAP)
        lid(a.hull, wide, deep, HIGH)
        if hole:
            sky(a, hole, TOP + HIGH, 1.0 if hole[2] < 1.5 else 1.4)
    a = k.piece("crypt arch")                                                                   # between two cells of one height
    g.across(a["stone"], (-EDGE, 0), (EDGE, 0), TOP, LOW, 0, 9, BROAD, True)
    arch_hull(a.hull, EDGE, LOW)
    a = k.piece("crypt arch under")                                                             # ... of which one is higher: the wall over it, seen from both sides
    g.across(a["stone"], (-EDGE, 0), (EDGE, 0), TOP, LOW, 0, 9, [(x, 0.24 if z > 0.1 else z) for x, z in BROAD], True)
    over(a, [(-0.1, SPAN + 0.1, -0.01, 6 * COURSE + 0.01)] + under(CLEAR, LOW))
    a.hull.box("walls", "STONE", (0, 0, TOP + LOW - 0.1), (SPAN, 2 * BAND, LAYER - TOP - LOW + 0.1), under=True)
    arch_hull(a.hull, EDGE, LOW)
    a = k.piece("crypt wide arch")
    g.across(a["stone"], (-EDGE - HALF, 0), (EDGE + HALF, 0), TOP, HIGH, 0, 17, BROAD, True)
    arch_hull(a.hull, EDGE + HALF, HIGH)


def under(wide, rise):
    """What kit.wall is to leave open over an arch between two columns: the stones end behind its moulding."""
    curve, out = kit.half_arch(wide, rise, 24), []
    for i in range(6, 12):
        z = i * COURSE + 0.20 - TOP
        half = wide / 2 - (np.interp(z, curve[:, 1], curve[:, 0]) if z > 0 else -BAND - 0.1)
        if half > 0.02:
            out.append((HALF - half, HALF + half, i * COURSE - 0.01, (i + 1) * COURSE))
    return out


def lid(hull, x, y, rise):
    """What stops a head or a shot under a vault: a flat piece in its middle, and four that lean down from it to its edges."""
    a, b, low, high = x * 0.56, y * 0.56, TOP + rise * 0.42, TOP + rise - 0.10
    e, f = x + 0.05, y + 0.05
    V = [(-e, -f, low), (e, -f, low), (e, f, low), (-e, f, low), (-a, -b, high), (a, -b, high), (a, b, high), (-a, b, high)]
    hull.mesh("vault", "STONE", V, [(7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)])
    # (from there up to where the walls end: nothing gets out between the vault and a high arch)
    top = TOP + rise + 0.3
    hull.mesh("vault", "STONE", [(-e, -f, low), (e, -f, low), (e, f, low), (-e, f, low), (-e, -f, top), (e, -f, top), (e, f, top), (-e, f, top)],
              [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)])


def arch_hull(hull, half, rise):
    """The haunches of an arch: a slope at either end of it."""
    for s in (-1, 1):
        P = [(s * (half + BAND), TOP - 0.05), (s * (half - 0.25), TOP - 0.05), (s * half * 0.62, TOP + rise * 0.72), (s * half * 0.25, TOP + rise - 0.18), (s * half * 0.25, TOP + rise + 0.1), (s * (half + BAND), TOP + rise + 0.1)]
        P = P if s < 0 else P[::-1]
        n = len(P)
        V = [(x, -BAND, z) for x, z in P] + [(x, BAND, z) for x, z in P]
        hull.mesh("arches", "STONE", V, [tuple(range(n)), tuple(range(n, 2 * n))[::-1]] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)])


def sky(a, hole, z, deep):
    """Where a vault has fallen in: the earth above it, roots that hang out of that, the moon through it."""
    x, y, r = hole
    so, n, m = a["soil"], 22, 5
    rng = a.rng
    t = 2 * np.pi * np.arange(n) / n
    edge = r * (1.10 + 0.22 * np.sin(5 * t + 1))
    V, F = [], []
    for i in range(m):
        u = i / (m - 1)
        q = edge * (1.0 - 0.18 * math.sin(u * math.pi)) * (1 + 0.10 * u) + rng.normal(0, 0.035, n)
        h = z - 0.55 * np.clip(edge / 3, 0.2, 1) * (1 - u) ** 2 + u * deep + rng.normal(0, 0.03, n) * (0 < i < m - 1)
        V += [(x + math.cos(b) * c, y + math.sin(b) * c, d) for b, c, d in zip(t, q, h)]
    for i in range(m - 1):
        for j in range(n):
            F.append((i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n))
    so.add(V, F, 0, seed=0.0)
    ro = a["bark"]
    for b in np.linspace(0, 2 * np.pi, 7 if r < 1.5 else 11)[:-1]:
        c = np.array([x + math.cos(b) * r, y + math.sin(b) * r, z + 0.10 - 0.2 * abs(math.cos(b))])
        g.root(ro, c, (-math.cos(b) * 0.4, -math.sin(b) * 0.4, -1.0), rng.uniform(0.5, 1.2 + 0.7 * r), rng.uniform(0.012, 0.018 + 0.016 * r), 0, 1.0, 0.55, 1)
    a.moon((x + 0.25, y - 0.1, z + deep * 0.7), (-0.22, 0.10, -1), 60.0 * r, 0.5)
    a.spot("moon", x, y, z, (0, -1), r)


# --------------------------------------------------------------------------------------------------------------- walls

def face(p, holes=(), low=0.0, high=LAYER, foot=True, string=True, wide=SPAN):
    """One face of a wall, looking toward -y: courses of stone, a foot that stands out a little, a moulding at the height of the capitals."""
    n, half = int(round((high - low) / COURSE)), wide / 2
    kit.wall(p, wide, n * COURSE, (-half, -BAND, low), None, COURSE, 0.35, [(a, b, c - low, d - low) for a, b, c, d in holes], bevel=0.022)
    gone = lambda x, z: any(a < x + half < b and c < z < d for a, b, c, d in holes)
    if foot and low == 0:
        m = round(wide / 0.84)
        cuts = np.linspace(-half, half, m + 1) + np.concatenate([[0], p.rng.uniform(-0.12, 0.12, m - 1), [0]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            if not gone((a + b) / 2, 0.1):
                p.block((b - a - 0.008, 0.16, 0.30), ((a + b) / 2, -BAND - 0.02, 0.15), 0.03)
    if string and low < TOP < high:
        runs, x = [], -half
        for a, b in sorted((a - half, b - half) for a, b, c, d in holes if c < TOP - 0.04 < d):
            runs.append((x, a))
            x = b
        for a, b in runs + [(x, half)]:
            if b - a > 0.3:
                p.rib([(0.05, 0.05), (-0.05, 0.05), (-0.09, 0.02), (-0.09, -0.01), (-0.04, -0.05), (0.05, -0.07)], [(a, -BAND, TOP - 0.06), (b, -BAND, TOP - 0.06)], 0, 4)


def back(a, y=0.0, low=0.0, high=LAYER, holes=(), wide=SPAN):
    """Behind the stones, for they have gaps between them: something dark; but for the holes that go through it."""
    d, half = a["dark"], wide / 2
    xs = sorted({-half, half, *[min(half, max(-half, x - half)) for h in holes for x in h[:2]]})
    zs = sorted({low, high, *[min(high, max(low, z)) for h in holes for z in h[2:]]})
    for x0, x1 in zip(xs[:-1], xs[1:]):
        for z0, z1 in zip(zs[:-1], zs[1:]):
            if not any(q[0] - half - 1e-6 <= x0 and x1 <= q[1] - half + 1e-6 and q[2] - 1e-6 <= z0 and z1 <= q[3] + 1e-6 for q in holes):
                d.add([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [(0, 1, 2, 3)], 0, seed=0.0)


def gap(at, more=0.05):
    """Holes for a gate in what is dark behind the stones: a step for each half metre of its arch, all of them outside it."""
    wide, spring, rise = GATE
    half = wide / 2
    bow, out = (half ** 2 + rise ** 2) / wide, [(at - half - more, at + half + more, 0.0, spring + 0.35)]
    for z in np.arange(0.35, rise, 0.35):
        w = half - bow + math.sqrt(max(0.0, bow ** 2 - z ** 2)) + more
        out.append((at - w, at + w, spring + z, spring + min(z + 0.35, rise + 0.05)))
    return out


def close(a, y, line, x0, x1, top):
    """What is dark behind the stones, from a hole with straight sides (x0 to x1, and up to there) in to the pointed opening in it, whose outline this is."""
    q = [(x0, line[0][1]), *line, (x1, line[-1][1])]
    for (xa, za), (xb, zb) in zip(q[:-1], q[1:]):
        if xb - xa > 1e-4:
            a["dark"].add([(xa, y, za), (xb, y, zb), (xb, y, top), (xa, y, top)], [(0, 1, 2, 3)], 0, seed=0.0)


def solid(a, high=LAYER, deep=BAND, wide=SPAN):
    a.hull.box("walls", "STONE", (0, -BAND / 2 + (deep - BAND) / 2, 0), (wide, deep, high))


def walls(k):
    for i, name in enumerate(("crypt wall", "crypt wall 2")):
        a = k.piece(name)
        face(a["stone"], string=i == 0)
        back(a)
        solid(a)
        a.beside(WALL(0, BAND, x0=-HALF - 0.3, x1=-HALF + 0.3), WALL(0, BAND, x0=HALF - 0.3, x1=HALF + 0.3))
    for name, low, high in (("crypt upper wall", LAYER, LAYER + MORE), ("crypt top wall", LAYER + MORE, LAYER + 2 * MORE)):
        a = k.piece(name)
        face(a["stone"], low=low, high=high)
        back(a, low=low, high=high)
        a.hull.box("walls", "STONE", (0, -BAND / 2, low), (SPAN, BAND, high - low))
        a.beside(floor=False)
    for i, lies in enumerate((("linen", "skulls"), ("coffin", "linen"), ("bones", "urns"), ("skulls", "coffin"))):
        a = k.piece(f"crypt niches {i + 1}")
        niches(a, lies)
    a = k.piece("crypt blind arches")
    blind(a)
    a = k.piece("crypt wall tomb")
    tomb(a)
    a = k.piece("crypt broken wall")
    broken(a)
    a = k.piece("crypt candle wall")
    shrine(a)
    a = k.piece("crypt high window")
    window(a)
    a = k.piece("crypt upper arches")
    p = a["stone"]
    face(p, low=LAYER, high=LAYER + MORE)
    back(a, low=LAYER, high=LAYER + MORE)
    for x in (-1.05, -0.35, 0.35, 1.05):                                                        # a row of small blind arches, as in a triforium
        arcade(p, x, LAYER + 0.30, 0.56, 0.85, 0.42)
    a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (SPAN, BAND, MORE))
    a.beside(floor=False)


def wides(k):
    """Walls two cells long, for the sides of the great bays, and what is over them. A gate in such a wall stands in its middle."""
    wide = 2 * SPAN
    a = k.piece("crypt wide wall")                                                                # five tall blind arches, two torches
    p = a["stone"]
    face(p, wide=wide, string=False)
    back(a, wide=wide)
    for x, w, up, more in ((0.0, 1.5, 2.35, 1.25), (-1.55, 1.2, 1.95, 1.0), (1.55, 1.2, 1.95, 1.0), (-2.85, 1.0, 1.60, 0.85), (2.85, 1.0, 1.60, 0.85)):
        arcade(p, x, 0.30, w, up, more, big=1.5)
    torches(a, 2.22, 2.15)
    solid(a, wide=wide)
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))

    a = k.piece("crypt wide niches")                                                              # six graves in the wall; earth behind it
    p, w, deep, rows = a["stone"], 2.05, 0.80, ((0.42, 1.26), (1.68, 2.52))
    at = (-2.62, 0.0, 2.62)
    holes = [(SPAN + x - w / 2, SPAN + x + w / 2, lo, hi) for x in at for lo, hi in rows]
    face(p, holes, wide=wide)
    back(a, y=0.05, wide=wide, holes=[(SPAN + x - w / 2 - 0.02, SPAN + x + w / 2 + 0.02, lo - 0.02, hi + 0.02) for x in at for lo, hi in rows])
    what = ["skulls", "linen", "coffin", "urns", "linen", "bones"]
    for i, x in enumerate(at):
        shelves(a, x, w, deep, rows)
        for j, (lo, hi) in enumerate(rows):
            lying(a, what[(i * 2 + j) % 6], x, -BAND + 0.62, lo + 0.01, low=lo < 1)
    solid(a, deep=0.34, wide=wide)
    a.beside(((-4.7, 0.95, 0), (4.7, 1.4, 5)))

    a = k.piece("crypt wide shrine")                                                              # a chapel's end: a great blind window over a ledge full of candles
    p = a["stone"]
    face(p, wide=wide, foot=True, string=False)
    back(a, wide=wide)
    c = a["carved"]
    arcade(p, 0.0, 0.95, 2.7, 1.55, 1.75, big=2.0)
    for x in (-0.9, 0.0, 0.9):                                                                     # three lights and a rose of stone in its head
        arcade(p, x, 0.95, 0.84, 1.10, 0.62, big=1.0)
    rose(c, (0, -BAND + 0.01, 3.42), 0.52, 0.045)
    p.block((3.3, 0.44, 0.16), (0, -BAND - 0.12, 0.87), 0.03)
    p.block((3.1, 0.34, 0.80), (0, -BAND - 0.09, 0.40), 0.03)
    f = []
    for x, n in ((-1.15, 7), (-0.35, 4), (0.42, 5), (1.2, 8)):
        g.candles(a["wax"], (x, -BAND - 0.13, 0.95), n, 0.13, 0, f, (0.06, 0.30))
    a.candles(f, 26.0, 0.20)
    for x in (-2.75, 2.75):
        arcade(p, x, 0.30, 1.35, 2.05, 1.05, big=1.5)
    torches(a, 1.86, 2.10)
    solid(a, wide=wide)
    a.hull.box("walls", "STONE", (0, -BAND - 0.1, 0), (3.2, 0.40, 0.95))
    a.beside(((-4.7, 0.0, 0), (4.7, 0.3, 5)))

    a = k.piece("crypt wide gate")
    gw, spring, rise = GATE
    p, holes = a["stone"], g.arched(SPAN, gw, spring, rise, height=5.0)
    face(p, holes, wide=wide)
    back(a, y=0.05, wide=wide, holes=gap(SPAN))
    gateway(a)
    for x in (-3.0, 3.0):
        arcade(p, x, 0.30, 1.25, 1.45, 0.72, big=1.4)
    torches(a, 2.12, 2.05)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (gw / 2 + SPAN) / 2, -BAND / 2, 0), (SPAN - gw / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (gw, BAND, LAYER - 3.6), under=True)
    a.beside(((-4.7, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (4.7, 1.4, 5)))

    lights = ((0.0, 0.52, 0.16, 1.45), (-1.05, 0.44, 0.16, 0.95), (1.05, 0.44, 0.16, 0.95))
    for name, w, some in (("crypt wide upper", wide, lights), ("crypt upper window", SPAN, ((0.0, 0.46, 0.16, 1.25),))):
        a = k.piece(name)                                                                          # lancets under the vault, moonlight in them
        half = w / 2
        holes = [(half + x - b / 2 - 0.04, half + x + b / 2 + 0.04, LAYER, LAYER + math.ceil((z + h) / COURSE) * COURSE) for x, b, z, h in some]
        face(a["stone"], holes, LAYER, LAYER + MORE, wide=w)
        back(a, y=0.05, low=LAYER, high=LAYER + MORE, wide=w, holes=holes)
        for x, b, z, h in some:
            lancet(a, x, LAYER + z, b, h)
        a.moon((0.0, 0.35, LAYER + 1.1), (0.0, -1, -1.05), 70.0 + 45.0 * (len(some) - 1), 0.45)
        a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (w, BAND, MORE))
        a.beside(floor=False)
    a = k.piece("crypt wide upper rose")
    r, z = 0.74, LAYER + 0.93
    holes = [(SPAN - q, SPAN + q, LAYER + i * COURSE, LAYER + (i + 1) * COURSE) for i, q in enumerate((0.74, 0.90, 0.88, 0.70)) for q in [q]]
    face(a["stone"], holes, LAYER, LAYER + MORE, wide=wide)
    back(a, y=0.05, low=LAYER, high=LAYER + MORE, wide=wide, holes=holes)
    rose(a["carved"], (0, -BAND + 0.02, z), r, 0.055, 8)
    t = np.linspace(0, 2 * np.pi, 33)[:-1]                                                         # the wall round it, as thick as one sees of it, and what is behind
    ring = [[(q * math.cos(b), y, z + q * math.sin(b)) for b in t] for q, y in ((r + 0.02, -BAND - 0.05), (r + 0.02, 0.10))]
    n = len(t)
    a["stone"].add(ring[0] + ring[1], [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], 0, seed=0.2)
    out = [((r + 0.32) * math.cos(b), -BAND + 0.012, z + (r + 0.32) * math.sin(b)) for b in t]
    a["stone"].add(ring[0] + [(x, -BAND - 0.05, h) for x, _, h in out] + out, [(n + i, n + (i + 1) % n, (i + 1) % n, i) for i in range(n)] + [(2 * n + i, 2 * n + (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], 0, seed=0.35)
    a["night"].add([(-1, 0.09, z - 1), (1, 0.09, z - 1), (1, 0.09, z + 1), (-1, 0.09, z + 1)], [(0, 1, 2, 3)], 0, seed=0.0)
    a.moon((0.0, 0.30, z + 0.25), (0.0, -1, -0.95), 190.0, 0.6)
    a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (wide, BAND, MORE))
    a.beside(floor=False)
    a = k.piece("crypt wide upper arches")                                                         # a row of small blind arches, nothing behind them
    face(a["stone"], low=LAYER, high=LAYER + MORE, wide=wide)
    back(a, low=LAYER, high=LAYER + MORE, wide=wide)
    for i in range(7):
        arcade(a["stone"], (i - 3) * 0.66, LAYER + 0.16, 0.52, 0.72 + 0.16 * (3 - abs(i - 3)) / 3, 0.40)
    a.hull.box("walls", "STONE", (0, -BAND / 2, LAYER), (wide, BAND, MORE))
    a.beside(floor=False)


def torches(a, x, z=1.86):
    """A torch on either side."""
    f = []
    for s in (-1, 1):
        g.torch(a["iron wood"], (s * x, -BAND, z), (0, -1), 0, 1, f)
    a.fire(f, 22.0, (0, -0.10, 0.22))


def rose(p, at, r, thick, petals=6):
    """A round window's tracery: a ring, and as many small rings in it, about one more."""
    x, y, z = at
    ring = lambda cx, cz, q, w, n: p.tube([(cx + q * math.cos(t), y, cz + q * math.sin(t)) for t in np.linspace(0, 2 * np.pi, n + 1)], w, 8 if w > 0.03 else 6, 0, seed=0.3, ends=False)
    ring(x, z, r, thick, 32)
    s = math.sin(math.pi / petals)
    q = (r - thick) * s / (1 + s)                                                                 # so large that each touches its neighbours and the ring
    for i in range(petals):
        t = math.pi / petals + 2 * math.pi * i / petals
        ring(x + (r - thick - q) * math.cos(t), z + (r - thick - q) * math.sin(t), q, thick * 0.5, 16)
    ring(x, z, r - thick - 2 * q, thick * 0.6, 14)


def lancet(a, x, z, wide, high):
    """A slender window: its frame, a bar across, the night behind it."""
    q = kit.pointed(wide, wide * 1.1, 7)
    up = high - wide * 1.1
    path = [(x - wide / 2, 0.0)] + [(x - wide / 2 + b, up + c) for b, c in q] + [(x + wide / 2, 0.0)]
    a["stone"].rib([(-0.07, 0.40), (-0.07, 0.02), (-0.03, -0.04), (0.05, -0.04), (0.08, 0.02), (0.08, 0.40)], [(b, -BAND + 0.02, z + c) for b, c in path], 0, 15, up=(0, 1, 0), core=True)
    close(a, 0.05, [(b, z + c) for b, c in path], x - wide / 2 - 0.04, x + wide / 2 + 0.04, LAYER + math.ceil((z - LAYER + high) / COURSE) * COURSE)
    a["stone"].block((wide + 0.24, 0.40, 0.09), (x, -BAND + 0.12, z - 0.045), 0.015, (0.18, 0, 0))
    a["night"].add([(x - wide / 2 - 0.1, 0.12, z - 0.1), (x + wide / 2 + 0.1, 0.12, z - 0.1), (x + wide / 2 + 0.1, 0.12, z + high + 0.1), (x - wide / 2 - 0.1, 0.12, z + high + 0.1)], [(0, 1, 2, 3)], 0, seed=0.0)
    ir = a["iron"]
    ir.tube([(x, -BAND + 0.18, z), (x, -BAND + 0.18, z + high - 0.03)], 0.011, 5, 0)
    for b in np.arange(0.25, up + 0.1, 0.32):
        ir.block((wide, 0.010, 0.028), (x, -BAND + 0.18, z + b), 0.003)


def arcade(p, x, z, wide, spring, rise, y=-BAND, deep=0.10, big=1.0):
    """A blind arch on a wall: two slim columns and a pointed moulding, so many times as heavy as a small one's; the wall in it is darker for the shadow they throw."""
    b = big
    for s in (-1, 1):
        c = (x + s * wide / 2, y - deep * 0.55, z)
        p.block((0.15 * b, 0.15 * b, 0.09 * b), (c[0], c[1], z + 0.045 * b), 0.012 * b)
        p.turned([(0.058 * b, 0.09 * b), (0.058 * b, 0.12 * b), (0.040 * b, 0.16 * b), (0.040 * b, spring - 0.13 * b), (0.055 * b, spring - 0.10 * b), (0.045 * b, spring - 0.08 * b), (0.072 * b, spring - 0.01)], c, 10, 0)
        p.block((0.17 * b, 0.17 * b, 0.05 * b), (c[0], c[1], z + spring + 0.015 * b), 0.01 * b)
    q = kit.pointed(wide, rise, 9 if b < 1.8 else 13)
    p.rib([(e * b, f * (b if f < 0 else 1)) for e, f in ((-0.055, 0.07), (-0.055, -0.02), (-0.025, -0.05), (0.025, -0.05), (0.055, -0.02), (0.055, 0.07))], [(x - wide / 2 + a, y - deep * 0.35, z + spring + 0.04 * b + c) for a, c in q], 0, 7, up=(0, 1, 0))


def niches(a, lies):
    """Two graves in the wall, one over the other, and who or what lies there. There must be earth behind such a wall."""
    p, wide, deep, rows = a["stone"], 2.05, 0.80, ((0.42, 1.26), (1.68, 2.52))
    holes = [(HALF - wide / 2, HALF + wide / 2, lo, hi) for lo, hi in rows]
    face(p, holes, string=True)
    back(a, y=0.05, holes=[(HALF - wide / 2 - 0.02, HALF + wide / 2 + 0.02, lo - 0.02, hi + 0.02) for lo, hi in rows])
    shelves(a, 0.0, wide, deep, rows)
    for (lo, hi), what in zip(rows, lies):
        lying(a, what, 0.0, -BAND + 0.62, lo + 0.01, low=lo < 1)
    solid(a, deep=0.34)
    a.beside(((-2.6, 0.95, 0), (2.6, 1.4, 5)))


def shelves(a, x, wide, deep, rows):
    """The stones round those: under, over, behind and beside each."""
    p, y0, t = a["stone"], -BAND, deep + 0.35
    for lo, hi in rows:
        mid = y0 + t / 2
        p.block((wide + 0.3, t, 0.12), (x, mid, lo - 0.055), 0.02)
        p.block((wide + 0.3, t, 0.12), (x, mid + 0.33, hi + 0.055), 0.02)
        p.block((wide + 0.3, 0.12, hi - lo + 0.2), (x, y0 + t, (lo + hi) / 2), 0.02)
        for s in (-1, 1):
            p.block((0.12, t, hi - lo + 0.2), (x + s * (wide / 2 + 0.055), mid + 0.33, (lo + hi) / 2), 0.02)
        p.block((wide + 0.22, 0.10, 0.10), (x, y0 - 0.03, lo - 0.03), 0.02)


def lying(a, what, x, y, z, low=True):
    """One of the dead, along x, or what is left of some."""
    rng = a.rng
    if what == "linen":
        g.shrouded(a["linen"], (x, y, z), (rng.normal(0, 0.04), 0, (math.pi if rng.random() < 0.5 else 0) + rng.normal(0, 0.04)), rng.uniform(0.94, 1.02), seed=a.seed % 3, faces=1500)
    elif what == "skulls":
        for row in range(3 if low else 2):
            n = 9 - row
            for j in range(n):
                if rng.random() > 0.08 + 0.12 * row:
                    g.skull(a["bone"], (x + (j - (n - 1) / 2) * 0.185 + rng.normal(0, 0.012), y - 0.20 + 0.03 * row + rng.normal(0, 0.015), z + 0.085 + 0.155 * row), (rng.normal(0, 0.12), rng.normal(0, 0.12), rng.normal(0, 0.28)), rng.uniform(0.92, 1.05), 0, 300, False, fine=0.6)
    elif what == "coffin":
        g.coffin(a["wood iron"], (x, y + 0.03, z), (0, 0, math.pi / 2 + rng.normal(0, 0.05)), 0.93, broken=rng.random() < 0.4)
    elif what == "urns":
        for j in range(4):
            g.urn(a["clay"], (x - 0.66 + j * 0.44 + rng.normal(0, 0.04), y - rng.uniform(0, 0.25), z), rng.uniform(0.8, 1.10))
    else:
        g.bones(a["bone"], (x, y - 0.1, z), 0.7, 12)
        g.skull(a["bone"], (x + rng.uniform(-0.5, 0.5), y - 0.15, z + 0.09), (0.15, 0.2, rng.normal(0, 0.5)), 1.0, 0, 700, True, fine=0.55)


def blind(a):
    """Three blind arches side by side, a stone bench at their foot."""
    p = a["stone"]
    face(p, string=False, foot=False)
    back(a)
    cuts = np.linspace(-HALF, HALF, 5)
    for x0, x1 in zip(cuts[:-1], cuts[1:]):
        p.block((x1 - x0 - 0.008, 0.46, 0.13), ((x0 + x1) / 2, -BAND - 0.17, 0.385), 0.022)
        p.block((x1 - x0 - 0.010, 0.36, 0.32), ((x0 + x1) / 2, -BAND - 0.12, 0.16), 0.02)
    for x in (-1.12, 0.0, 1.12):
        arcade(p, x, 0.45, 0.94, 1.30, 0.86)
    solid(a)
    a.hull.box("walls", "STONE", (0, -BAND - 0.15, 0), (SPAN, 0.42, 0.45))
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))


def tomb(a):
    """A great man's tomb: his sarcophagus stands in the wall under an arch of its own, candles about it. Needs earth behind it."""
    p, wide, spring, rise, deep = a["stone"], 2.60, 1.35, 1.55, 0.95
    holes = g.arched(HALF, wide, spring, rise, room=0.02)
    face(p, holes, string=True)
    back(a, y=0.05, holes=[(HALF - wide / 2 - 0.2, HALF + wide / 2 + 0.2, 0.0, 3.4)])
    g.doorway(p, -BAND, wide, spring, 0.0, 2)
    g.tunnel(p, wide + 0.04, spring, rise + 0.02, deep + 0.35, 0, (0, -BAND - 0.02, 0), 0.0, 3)
    sides = wide / 2 + 0.02
    close(a, 0.05, [(-sides, 0.0), *[(s - sides, spring + h) for s, h in kit.pointed(2 * sides, rise + 0.02, 9)], (sides, 0.0)], -wide / 2 - 0.2, wide / 2 + 0.2, 3.4)
    kit.wall(p, wide + 0.6, 3.36, (-wide / 2 - 0.3, -BAND + 0.30 + deep, 0), None, COURSE, 0.2, bevel=0.022)
    a["dark"].add([(-wide / 2 - 0.3, deep + 0.08, 0), (wide / 2 + 0.3, deep + 0.08, 0), (wide / 2 + 0.3, deep + 0.08, 3.36), (-wide / 2 - 0.3, deep + 0.08, 3.36)], [(0, 1, 2, 3)], 0, seed=0.0)
    p.add([(-wide / 2 - 0.1, -0.03, -0.004), (wide / 2 + 0.1, -0.03, -0.004), (wide / 2 + 0.1, deep + 0.2, -0.004), (-wide / 2 - 0.1, deep + 0.2, -0.004)], [(0, 1, 2, 3)], 0, seed=0.0)
    g.sarcophagus(a["carved"], (0, 0.16, 0), math.pi / 2, (0.86, 2.15, 0.88), (0.05, 0.02, 0.03))
    q = a["carved"]                                                                             # a round window that was never opened, over him
    q.tube([(0.36 * math.cos(t), -BAND + 0.27 + deep, 2.12 + 0.36 * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 29)], 0.045, 8, 0, seed=0.3)
    for i in range(4):
        t = math.pi / 4 + i * math.pi / 2
        q.tube([(0.15 * math.cos(t) + 0.15 * math.cos(b), -BAND + 0.28 + deep, 2.12 + 0.15 * math.sin(t) + 0.15 * math.sin(b)) for b in np.linspace(0, 2 * np.pi, 15)], 0.022, 6, 0, seed=0.3)
    for x, n in ((-1.02, 6), (1.05, 5)):
        f = []
        g.candles(a["wax"], (x, -BAND + 0.02, 0), n, 0.13, 0, f)
        a.candles(f, 13.0)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, 0.26, 0), (HALF - wide / 2, 1.12, LAYER))
    a.hull.box("walls", "STONE", (0, 0.26, 2.3), (wide, 1.12, LAYER - 2.3), under=True)
    a.hull.box("tombs", "STONE", (0, 0.22, 0), (wide, 0.94, 1.02))
    a.hull.box("walls", "STONE", (0, 0.72, 0), (wide, 0.2, LAYER))
    a.beside(((-2.6, 1.1, 0), (2.6, 1.6, 5)))


def broken(a):
    """Part of the wall has come down, and the earth behind it with roots in it has slid in."""
    p, rng = a["stone"], a.rng
    holes = [(1.15, 3.05, 1.68, 2.10), (0.85, 3.30, 1.26, 1.68), (0.95, 3.15, 0.84, 1.26), (1.25, 2.95, 0.42, 0.84), (1.50, 2.60, 2.10, 2.52)]
    face(p, holes, foot=False, string=False)
    back(a, y=0.05, holes=[(0.6, 3.6, 0.3, 2.7)])
    so = a["soil"]                                                                              # the slope of earth in it
    n, m = 14, 12
    V, F = [], []
    for j in range(m + 1):
        for i in range(n + 1):
            u, v = i / n, j / m
            x, z = -1.58 + 3.16 * u, 2.86 * v
            bulge = math.exp(-((x + 0.02) / 0.85) ** 2) * (1 - v) ** 0.8
            y = 0.30 - 0.95 * bulge + 0.10 * math.sin(x * 5 + z * 3) * 0.5 + rng.normal(0, 0.018)
            V.append((x, max(y, -BAND - 0.75), z))
    for j in range(m):
        for i in range(n):
            F.append((j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i))
    so.add(V, F, 0, seed=0.0)
    for q in (((-1.5, 0), (-1.5, 2.7)), ((-1.5, 2.7), (1.5, 2.7)), ((1.5, 2.7), (1.5, 0)), ((1.5, 0), (-1.5, 0))):       # (from what is dark behind the stones to where the earth is)
        so.add([(x, y, z - 0.004) for y in (0.0, 0.62) for x, z in (q if y == 0 else q[::-1])], [(0, 1, 2, 3)], 0, seed=0.0)
    g.rubble(a["rubble"], (0.0, -BAND - 0.45, 0), 0.85, 26, (0.05, 0.42), 0, 0.30)
    for x, z in ((-0.55, 2.2), (0.15, 2.35), (0.7, 1.9), (-0.1, 1.75)):
        g.root(a["bark"], (x, 0.12, z), (rng.normal(0, 0.3), -0.9, -0.6), rng.uniform(0.7, 1.4), rng.uniform(0.016, 0.035), 0, 0.9, 0.5, 2)
    solid(a)
    a.hull.heap("rubble", "STONE", (0, -BAND - 0.38), 0.75, 0.42, seed=5)
    a.beside(((-2.6, 0.4, 0), (2.6, 0.9, 5)))


def shrine(a):
    """A small niche with candles and skulls in it, that somebody still looks after."""
    p = a["stone"]
    holes = [(HALF - 0.75, HALF + 0.75, 0.84, 1.68)]
    face(p, holes)
    back(a, holes=[(HALF - 0.8, HALF + 0.8, 0.8, 1.75)])
    a["dark"].add([(-0.8, 0.02, 0.8), (0.8, 0.02, 0.8), (0.8, 0.02, 1.75), (-0.8, 0.02, 1.75)], [(0, 1, 2, 3)], 0, seed=0.0)
    p.block((1.62, 0.36, 0.10), (0, -BAND + 0.12, 0.80), 0.02)
    p.block((1.62, 0.32, 0.10), (0, -BAND + 0.17, 1.735), 0.02)
    p.block((1.62, 0.06, 1.0), (0, -0.01, 1.26), 0.01)
    for s in (-1, 1):
        p.block((0.10, 0.32, 0.92), (s * 0.80, -BAND + 0.17, 1.26), 0.02)
    f = []
    g.candles(a["wax"], (-0.38, -BAND + 0.12, 0.855), 6, 0.11, 0, f, (0.05, 0.22))
    g.candles(a["wax"], (0.46, -BAND + 0.12, 0.855), 5, 0.10, 0, f, (0.04, 0.18))
    a.candles(f, 15.0, 0.12)
    for x, t in ((0.02, 0.1), (0.20, -0.3)):
        g.skull(a["bone"], (x, -BAND + 0.14, 0.94), (0.05, 0.0, t), 1.0, 0, 500, False, fine=0.6)
    solid(a)
    a.beside(((-2.6, 0.0, 0), (2.6, 0.3, 5)))


def window(a):
    """A barred window high up, the moon through it. There must be nothing behind such a wall."""
    p, wide, low, high = a["stone"], 0.95, 2.94, 4.20
    holes = [(HALF - wide / 2, HALF + wide / 2, low, high)]
    face(p, holes)
    back(a, y=0.05, holes=[(HALF - wide / 2, HALF + wide / 2, low, high)])
    t = 0.75
    p.block((wide + 0.3, t, 0.12), (0, -BAND + t / 2, low - 0.05), 0.02, (0.25, 0, 0))
    p.block((wide + 0.3, t, 0.12), (0, -BAND + t / 2 + 0.05, high + 0.05), 0.02)
    for s in (-1, 1):
        p.block((0.12, t, high - low + 0.2), (s * (wide / 2 + 0.05), -BAND + t / 2, (low + high) / 2), 0.02)
    ir = a["iron"]
    for i in range(5):
        x = (i - 2) * wide / 5
        ir.tube([(x, -BAND + 0.22, low - 0.1), (x, -BAND + 0.22, high + 0.1)], 0.013, 6, 0)
    for z in (low + 0.35, high - 0.35):
        ir.block((wide + 0.05, 0.012, 0.035), (0, -BAND + 0.22, z), 0.003)
    a["night"].add([(-0.6, 0.44, low - 0.2), (0.6, 0.44, low - 0.2), (0.6, 0.44, high + 0.2), (-0.6, 0.44, high + 0.2)], [(0, 1, 2, 3)], 0, seed=0.0)
    a.moon((0.12, 0.30, 3.75), (-0.15, -1, -0.95), 80.0, 0.42)
    solid(a)
    a.beside()


# ------------------------------------------------------------------------------------------------- the ways through walls

def merge(p, q, turn=0.0, at=(0, 0, 0)):
    """All of model ``q`` into ``p``, turned about the z axis and moved."""
    R = kit.rot(0, 0, turn)
    for V, N in zip(q.V, q.N):
        p.V.append(V @ R.T + np.asarray(at, float))
        p.N.append(N @ R.T)
    p.F += [tuple(i + p.count for i in f) for f in q.F]
    p.count += q.count
    for into, of in ((p.rim, q.rim), (p.seed, q.seed), (p.edge, q.edge), (p.mat, q.mat), (p.UV, q.UV)):
        into += of


def over(a, holes, high=LAYER):
    """Two faces of wall, back to back, with the same holes in both."""
    for turn in (0, 1):
        q = kit.Piece(a.seed * 31 + turn)
        face(q, holes if turn == 0 else [(SPAN - y, SPAN - x, c, d) for x, y, c, d in holes], foot=False, string=False, high=high)
        merge(a["stone"], q, math.pi * turn)


def gateway(a):
    """The arch of a way out of the room, and what is seen of what lies behind it: a short passage, and then the dark."""
    wide, spring, rise = GATE
    g.doorway(a["stone"], -BAND, wide, spring)
    g.tunnel(a["stone"], wide + 0.04, spring, rise + 0.02, 1.10, 0, (0, -BAND - 0.02, 0), 0.0, 3)
    tile(a["floor"], -1.25, 1.25, -BAND, 0.80, 0.42)
    a["dark"].add([(-1.4, 0.80, 0), (1.4, 0.80, 0), (1.4, 0.80, 4.6), (-1.4, 0.80, 4.6)], [(0, 1, 2, 3)], 0, seed=0.0)
    a.hull.box("walls", "STONE", (0, 0.10, 0), (wide + 0.6, 0.3, LAYER))


def ways(k):
    a = k.piece("crypt door")                                                                    # from one part of a room into the next, seen from both sides
    wide, spring, rise = DOOR
    holes = g.arched(HALF, wide, spring, rise)
    over(a, holes)
    p = a["stone"]
    for turn in (0, 1):
        q = kit.Piece(77 + turn)
        g.doorway(q, -BAND, wide, spring, 0, 2)
        merge(p, q, math.pi * turn)
    g.tunnel(p, wide + 0.04, spring, rise + 0.02, 2 * BAND + 0.04, 0, (0, -BAND - 0.02, 0), 0.0, 1)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, 0, 0), (HALF - wide / 2, 2 * BAND, LAYER))
    a.hull.box("walls", "STONE", (0, 0, 2.95), (wide, 2 * BAND, LAYER - 2.95), under=True)

    a = k.piece("crypt gate")                                                                    # the way out of the room: a slab of its own closes it
    wide, spring, rise = GATE
    p, holes = a["stone"], g.arched(HALF, wide, spring, rise, height=5.0)
    face(p, holes)
    back(a, y=0.05, holes=gap(HALF))
    gateway(a)
    for s in (-1, 1):
        a.hull.box("walls", "STONE", (s * (wide / 2 + HALF) / 2, -BAND / 2, 0), (HALF - wide / 2, BAND, LAYER))
    a.hull.box("walls", "STONE", (0, -BAND / 2, 3.6), (wide, BAND, LAYER - 3.6), under=True)
    a.beside(((-2.6, 0.3, 0), (-1.3, 1.4, 5)), ((1.3, 0.3, 0), (2.6, 1.4, 5)))

    a = k.piece("crypt parapet")                                                                 # as high as one's belt, between two columns
    p = a["stone"]
    for x0, x1 in zip(np.linspace(-1.66, 1.66, 4)[:-1], np.linspace(-1.66, 1.66, 4)[1:]):
        p.block((x1 - x0 - 0.008, 0.30, 0.16), ((x0 + x1) / 2, 0, 0.08), 0.022)
        p.block((x1 - x0 - 0.008, 0.34, 0.13), ((x0 + x1) / 2, 0, 0.885), 0.03)
    for i in range(10):
        x = -1.66 + 3.32 * (i + 0.5) / 10
        if i in (2, 7):
            p.block((0.24, 0.24, 0.68), (x, 0, 0.49), 0.02)
        else:
            p.turned([(0.085, 0.15), (0.085, 0.19), (0.05, 0.23), (0.075, 0.40), (0.085, 0.50), (0.06, 0.66), (0.05, 0.74), (0.085, 0.79), (0.085, 0.83)], (x, 0, 0), 10, 0)
    a.hull.box("parapets", "STONE", (0, 0, 0), (3.36, 0.32, 0.95))
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))

    a = k.piece("crypt grille")                                                                  # iron bars from the floor up into the arch: one sees and shoots through, and does not get through
    ir, n = a["iron"], 21
    arch = kit.pointed(CLEAR, LOW, 20)
    top = lambda x: TOP + float(np.interp(x + EDGE, arch[:, 0], arch[:, 1])) - 0.22 if abs(x) < 1.5 else 2.55
    for i in range(n):
        x = -1.6 + 3.2 * i / (n - 1)
        if i in (6, 13):                                                                         # (one is gone, one bent)
            continue
        bend = 0.10 if i == 14 else 0.0
        ir.tube([(x, 0, 0.0), (x + bend, 0.03 * (bend > 0), 1.1), (x, 0, 1.75), (x, 0, top(x))], 0.014, 6, 0)
    for z in (0.18, 1.80, 2.55):
        ir.block((3.30, 0.022, 0.05), (0, 0, z), 0.005, seed=0.4)
    for i in range(n - 1):
        x = -1.6 + 3.2 * (i + 0.5) / (n - 1)
        if i % 2:
            ir.tube([(x + 0.068 * math.cos(t), 0, 2.175 + 0.068 * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 11)], 0.007, 4, 0, ends=False)
    for i in range(8):
        a.hull.box("iron", "METAL", (-1.6 + 3.2 * i / 7, 0, 0), (0.05, 0.05, 4.2))
    for z in (1.76, 2.52):
        a.hull.box("iron", "METAL", (0, 0, z), (3.3, 0.04, 0.08), under=True)
    a.beside(((-2.5, -0.3, 0), (-1.7, 0.3, 3)), ((1.7, -0.3, 0), (2.5, 0.3, 3)))


# --------------------------------------------------------------------------------------------------------------- floors

def tile(p, x0, x1, y0, y1, step=0.35, gone=None):
    """Flat floor, cut small enough to grow dark toward a wall. gone(x, y): left out there."""
    nx, ny = max(1, round((x1 - x0) / step)), max(1, round((y1 - y0) / step))
    X, Y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    V = np.array([(x, y, 0.0) for y in Y for x in X])
    F = [(j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i) for j in range(ny) for i in range(nx)
         if gone is None or not gone((X[i] + X[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2)]
    return p.add(V, F, 0, seed=0.0)


def flat(a, kind="STONE", part="floor", z=0.0):
    a.hull.mesh(part, kind, [(-HALF, -HALF, z), (HALF, -HALF, z), (HALF, HALF, z), (-HALF, HALF, z)], [(0, 1, 2, 3)])


def round_(a, sides):
    """What stands round a cell's floor: a column at each corner, walls on these sides."""
    boxes = [((x * HALF - 0.38, y * HALF - 0.38, 0), (x * HALF + 0.38, y * HALF + 0.38, TOP)) for x in (-1, 1) for y in (-1, 1)]
    for s in sides:
        x, y = SIDES[s]
        boxes.append(((x * HALF - (0.3 if x else HALF), y * HALF - (0.3 if y else HALF), 0), (x * HALF + (0.3 if x else HALF), y * HALF + (0.3 if y else HALF), LAYER)))
    a.beside(*boxes, floor=False)


def floors(k, style="crypt", names={}):
    """names: what another style lays there instead of flagstones ({\"floor\": \"marble\"}: masonry.Recut)."""
    begin = lambda name: Recut(k.piece(style + " " + name), names)
    for name, sides in (("", ""), (" 1", "n"), (" 2", "ne"), (" 2 across", "ns"), (" 3", "wne"), (" 4", "nesw")):
        a = begin("floor" + name)
        tile(a["floor"], -HALF, HALF, -HALF, HALF)
        flat(a)
        round_(a, sides)
    a = begin("floor grave")                                                              # one of the dead lies here: the game puts a slab over the hole
    w, d = 0.46, 0.98
    tile(a["floor"], -HALF, HALF, -HALF, HALF, 0.28, lambda x, y: abs(x) < w + 0.05 and abs(y) < d + 0.05)
    p = a["flag soil"]
    for s in (-1, 1):
        p.block((0.18, 2 * d + 0.40, 0.20), (s * (w + 0.11), 0, -0.092), 0.015, None, 0, 0.3)
        p.block((2 * w + 0.40, 0.18, 0.20), (0, s * (d + 0.11), -0.093), 0.015, None, 0, 0.3)
        p.block((0.10, 2 * d + 0.1, 1.3), (s * (w + 0.05), 0, -0.80), 0.01, None, 1, 0)
        p.block((2 * w + 0.1, 0.10, 1.3), (0, s * (d + 0.05), -0.80), 0.01, None, 1, 0)
    p.block((2 * w, 2 * d, 0.1), (0, 0, -1.42), 0.01, None, 1, 0)
    flat(a)
    round_(a, "")
    a.spot("grave", 0, 0, 0, (0, -1))
    a = begin("floor drain")
    tile(a["floor"], -HALF, HALF, -HALF, HALF, 0.30, lambda x, y: abs(x) < 0.35 and abs(y) < 0.35)
    p, ir = a["flag dark"], a["iron"]
    for i in range(4):
        x, y = list(SIDES.values())[i]
        p.block((0.96 if y else 0.17, 0.17 if y else 0.60, 0.12), (x * 0.395, y * 0.395, -0.052), 0.014)
        p.add([(x * 0.35 - y * 0.35, y * 0.35 + x * 0.35, 0), (x * 0.35 + y * 0.35, y * 0.35 - x * 0.35, 0), (x * 0.35 + y * 0.35, y * 0.35 - x * 0.35, -0.8), (x * 0.35 - y * 0.35, y * 0.35 + x * 0.35, -0.8)], [(0, 1, 2, 3)], 1, seed=0.0)
    p.add([(-0.4, -0.4, -0.5), (0.4, -0.4, -0.5), (0.4, 0.4, -0.5), (-0.4, 0.4, -0.5)], [(0, 1, 2, 3)], 1, seed=0.0)
    for i in range(7):
        ir.block((0.028, 0.66, 0.03), (-0.27 + 0.09 * i, 0, -0.012), 0.005, seed=0.3)
    ir.block((0.66, 0.03, 0.026), (0, 0, -0.03), 0.005, seed=0.3)
    flat(a)
    round_(a, "")
    a = begin("floor broken")                                                             # some of the flagstones are gone, others tilted
    rng = a.rng
    gone = lambda x, y: math.hypot(x / 1.35 + 0.1 * math.sin(3 * y), y / 1.05) < 1
    tile(a["floor"], -HALF, HALF, -HALF, HALF, 0.21, gone)
    so = a["soil"]
    n = 12
    V = [((i / n - 0.5) * 3.6, (j / n - 0.5) * 3.0, -0.07 + rng.normal(0, 0.018)) for j in range(n + 1) for i in range(n + 1)]
    so.add(V, [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)], 0, seed=0.0)
    p = a["flag"]
    for i in range(26):
        t = 2 * math.pi * i / 26 + rng.normal(0, 0.05)
        q = rng.uniform(0.94, 1.10)
        s = (rng.uniform(0.28, 0.50), rng.uniform(0.24, 0.42), 0.09)
        p.block(s, (1.35 * math.cos(t) * q, 1.05 * math.sin(t) * q, -0.032 + rng.normal(0, 0.008)), 0.014, (rng.normal(0, 0.05), rng.normal(0, 0.05), t + math.pi / 2 + rng.normal(0, 0.2)), 0, 0.5)
    for i in range(9):
        p.block((rng.uniform(0.25, 0.5), rng.uniform(0.25, 0.45), 0.08), (rng.uniform(-0.95, 0.95), rng.uniform(-0.65, 0.65), -0.045 + rng.uniform(0, 0.03)), 0.014, (rng.normal(0, 0.12), rng.normal(0, 0.12), rng.uniform(0, 3)), 0, 0.6)
    g.rubble(a["rubble"], (0.2, 0.1, -0.05), 0.9, 16, (0.02, 0.10), 0, 0.0)
    flat(a)
    round_(a, "")
