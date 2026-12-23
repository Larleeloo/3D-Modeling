"""The graveyard one plays in: a walled churchyard 92 metres across, out of the pieces of graveyard.py's picture.

A chapel with lit windows stands on a terrace north of the middle. An avenue of stone mourners, each with candles in its bowl,
leads to it from the south gate; a path crosses before a tall cross of stone. Round about lie a ruined cloister (north-west), a
barrow with standing stones (north-east), a flooded hollow with a way of planks through it (south-west) and the rows of the dead,
among them open graves, houses of stone, railings and dead trees. A wall runs all the way round, with a gate in each side, and
beyond it the hills go on, with the next rooms on them.

``build(m)`` makes it and gives back its lamps, its flames and the plain shapes the game's rules know of it. North is +y. What is
at a side of the yard is built as if it were the north side and then turned.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

import graves as g
import graveyard as gy
import kit
from hull import Hull, spin
from kit import Piece, noise, rot, unit
from tomb_hall import CANDLE, FIRE, Lights, Place

MOON = (0.46, 0.64, 1.0)
TOWARD_MOON = unit([0.52, 0.86, 0.56])                          # it stands over the chapel's right shoulder, seen from the south gate
HALF, FINE, HULL = 44.0, 0.25, 0.75                             # half the yard inside its wall; how fine its ground is drawn, and how fine the rules know it
TERRACE, HIGH = (-13.5, 9.0, 2.25, 27.75), 0.9                  # x from, to, y from, to; and how high
CHAPEL, CROSS = (0.0, 5.4), (0.0, -8.0)
BARROW, MARSH, WATER = (28.5, 29.0, 9.5, 2.9), (-26.5, -30.0, 11.5, 1.10), -0.50
CLOISTER = (-36.0, -19.5, 9.0, 25.5)
GATES = {"north": (10.0, HALF), "east": (HALF, -4.0), "south": (0.0, -HALF), "west": (-HALF, -8.0)}
TURNS = {"north": 0, "east": -90, "south": 180, "west": 90}
PITS = ((5.25, -27.75, 1), (-7.5, -38.25, -1), (13.5, -13.5, 1), (-17.25, -4.5, -1), (19.5, 11.25, 1), (-9.75, 34.5, -1))      # the open graves: their corner with the least x and y, and the side their heap is on
PIT, DEEP = (1.5, 2.25), 0.85
PATHS = (                                                       # half as wide as it is, and where it goes
    (1.55, [(0, -112), (0.6, -80), (0, -58), (0, -44), (0.0, -30), (0.0, -14), (0, -12.5)]),
    (1.35, [(0, -12.5), (-3.2, -11.2), (-4.4, -8), (-3.2, -4.8), (0, -3.6), (3.2, -4.8), (4.4, -8), (3.2, -11.2), (0, -12.5)]),
    (1.50, [(0, -3.6), (0, 0.6)]),
    (1.25, [(-4.4, -8), (-14, -8.8), (-26, -10.6), (-36, -8.4), (-44, -8), (-58, -8), (-112, -14)]),
    (1.25, [(4.4, -8), (14, -8.9), (25, -6.4), (35, -4.2), (44, -4), (58, -4), (112, 4)]),
    (1.10, [(14, -8.9), (15.2, -2), (13.8, 8), (13.6, 15), (14.4, 26), (12.6, 35), (10, 44), (10, 58), (4, 112)]),
    (0.95, [(-14, -8.8), (-16.4, -2), (-16.4, 8), (-16.6, 20), (-14.6, 31), (-4, 33.4), (6, 33.8), (12.6, 35)]),
    (0.85, [(14.4, 26), (18, 25), (21.4, 22.4)]),
    (0.85, [(-26, -10.6), (-26.4, -15), (-26.5, -18.5)]),
)
HOUSES = ((-37.0, -20.0, 90), (24.5, -21.5, -90), (24.5, -29.5, -90), (37.0, -14.5, -90), (34.0, 8.5, -90), (-38.5, 2.5, 90))   # the houses of the dead, and the way each is turned (0: its door looks south)
TREES = ((-10.5, -20.5, 9.2, 0.34, 4, (0.12, 0)), (11.2, -20.0, 8.6, 0.32, 9, (-0.14, 0)), (18.5, -37.5, 10.2, 0.38, 6, (0, 0.1)), (-16.5, -24.0, 9.6, 0.35, 12, (-0.1, 0)), (-39.5, -37.5, 9.4, 0.36, 15, (0.1, 0.1)),
         (38.8, -34.0, 9.0, 0.33, 21, (-0.1, 0.1)), (20.5, 3.0, 9.8, 0.36, 27, (-0.12, 0)), (38.5, 20.0, 9.0, 0.34, 33, (-0.1, 0)), (-18.5, 37.5, 10.4, 0.38, 39, (0.05, -0.1)), (-39.5, 33.5, 9.2, 0.33, 45, (0.1, -0.05)),
         (20.0, 39.0, 8.8, 0.32, 51, (0.0, -0.1)))
PLOT = (9.5, 19.5, -41.0, -33.0)                                # a family's own ground, railed in


def curve(stops, step=0.2):
    """An even curve through places on the ground, as points ``step`` apart."""
    P = np.asarray(stops, float)
    Q = np.concatenate([P[:1] * 2 - P[1:2], P, P[-1:] * 2 - P[-2:-1]])
    out = []
    for a, b, c, d in zip(Q[:-3], Q[1:-2], Q[2:-1], Q[3:]):
        t = np.linspace(0, 1, max(2, int(np.linalg.norm(c - b) / step)), endpoint=False)[:, None]
        out.append(b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))))
    return np.concatenate(out + [P[-1:]])


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Land:
    """How high the ground is, and how much of it is bare earth. ``mounds``: graves dug not long ago, (x, y, turn)."""

    def __init__(self):
        ways = [(w, curve(s)) for w, s in PATHS]
        self.way, self.wide = cKDTree(np.concatenate([q for _, q in ways])), np.concatenate([np.full(len(q), w) for w, q in ways])
        self.mounds, self.flats = [], []

    def off(self, x, y):
        """How far beyond the edge of the nearest path (less than 0: on it)."""
        d, i = self.way.query(np.stack([np.ravel(x), np.ravel(y)], 1))
        return (d - self.wide[i]).reshape(np.shape(x))

    def flat(self, x, y, wide, long, level, soft=1.4, turn=0.0):
        """Level ground where something stands."""
        self.flats.append((x, y, wide / 2, long / 2, level, soft, math.radians(turn)))

    def __call__(self, x, y, fine=True):
        x, y = np.asarray(x, float), np.asarray(y, float)
        P = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], 1)
        n = lambda f, o, s: noise(P, f, o, s).reshape(x.shape)
        off, far = self.off(x, y), np.maximum(np.abs(x), np.abs(y))
        path = smooth(1 - (off - 0.18 * n(0.9, 2, 5) + 0.35) / 0.9)
        h = 0.36 * n(0.07, 2, 1) + 0.10 * n(0.45, 3, 2) + np.clip(off, 0, 6) * 0.022
        if fine:
            h = h + 0.024 * n(2.2, 3, 3)
        h = h * (1 - 0.65 * path) - 0.17 * path
        if fine:                                                                                # wheels and feet have gone along here
            h = h - path * (0.045 * np.exp(-((off + 0.95) / 0.16) ** 2) - 0.026 * n(4.4, 3, 4))
        bx, by, wide, high = BARROW
        h = h + high * smooth((1 - np.hypot(x - bx, y - by) / (wide * (1 + 0.05 * n(0.2, 2, 9)))) / 0.64)
        mx, my, wide, deep = MARSH
        low = smooth((1 - np.hypot(x - mx, y - my) / (wide * (1 + 0.13 * n(0.11, 2, 7)))) / 0.55)
        h = h * (1 - 0.6 * low) - deep * low
        bare = np.maximum(path, smooth(low * 2.2 - 0.5) * 0.9)
        h = h * (1 - smooth((far - HALF + 5) / 4)) + smooth((far - HALF - 1.5) / 14) * (0.8 * n(0.045, 3, 11) + 0.35)
        for fx, fy, w, d, level, soft, turn in self.flats:
            c, s = math.cos(turn), math.sin(turn)
            u, v = (x - fx) * c + (y - fy) * s, (y - fy) * c - (x - fx) * s
            k = smooth(1 - np.maximum(np.maximum(np.abs(u) - w, np.abs(v) - d), 0) / soft)
            h, bare = h * (1 - k) + level * k, np.maximum(bare, 0.55 * k * (1 - 0.7 * path))
        if fine and self.mounds:
            M = np.array(self.mounds)
            d, i = cKDTree(M[:, :2]).query(P[:, :2])
            c, s = np.cos(M[i, 2]), np.sin(M[i, 2])
            u, v = (P[:, 0] - M[i, 0]) * c + (P[:, 1] - M[i, 1]) * s, (P[:, 1] - M[i, 1]) * c - (P[:, 0] - M[i, 0]) * s
            k = (smooth((1 - np.abs(u) / 0.62) * 1.7) * smooth((1 - np.abs(v) / 1.22) * 3.0)).reshape(x.shape)
            h, bare = h + k * (0.17 + 0.05 * n(2.6, 3, 13)), np.maximum(bare, smooth(k * 2.4))
        for px, py, side in PITS:
            hx = px + (PIT[0] + 1.0 if side > 0 else -1.0)
            heap = np.exp(-(((x - hx) / 0.70) ** 2 + ((y - py - PIT[1] / 2) / 1.12) ** 2) ** 1.4)
            h, bare = h + heap * (0.58 + 0.10 * n(3.0, 3, 9)), np.maximum(bare, heap)
            if fine:
                into = (x > px + 0.01) & (x < px + PIT[0] - 0.01) & (y > py + 0.01) & (y < py + PIT[1] - 0.01)
                h, bare = np.where(into, self.pit(px, py, y) + 0.05 * n(3.0, 2, 17), h), np.where(into, 1.0, bare)
        return h, bare

    def pit(self, px, py, y):
        """The bottom of an open grave: down a slope from its foot, then level."""
        return self.edge(px, py) - DEEP * np.clip((np.asarray(y, float) - py) / (PIT[1] * 0.62), 0, 1)

    def edge(self, px, py):
        return self.height(px + PIT[0] / 2, py - 0.4)

    def height(self, x, y):
        key = (round(float(x), 3), round(float(y), 3))
        if not hasattr(self, "known"):
            self.known = {}
        if key not in self.known:
            self.known[key] = float(self(np.array([x], float), np.array([y], float), False)[0][0])
        return self.known[key]


class Taken:
    """Where something stands already."""

    def __init__(self, land):
        self.land, self.round, self.square = land, [], []

    def circle(self, x, y, r):
        self.round.append((x, y, r))

    def rect(self, x0, x1, y0, y1):
        self.square.append((x0, x1, y0, y1))

    def free(self, x, y, r, path=0.35):
        if max(abs(x), abs(y)) > HALF - 1.4 - r or self.land.off(np.array([x]), np.array([y]))[0] < r + path:
            return False
        return all(math.hypot(x - a, y - b) > r + c for a, b, c in self.round) and not any(a - r < x < b + r and c - r < y < d + r for a, b, c, d in self.square)


def build(m, seed=33):
    land, light, hull = Land(), Lights(), Hull()
    taken = Taken(land)
    x0, x1, y0, y1 = TERRACE
    land.flat((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0 + 1, y1 - y0 + 1, 0.0, 3.0)
    land.flat(*CROSS, 5, 5, 0.0, 3.0)
    a, b, c, d = CLOISTER
    land.flat((a + b) / 2, (c + d) / 2, b - a, d - c, 0.0, 2.5)
    for x, y, turn in HOUSES:
        land.flat(x, y, 4.6, 5.6, 0.0, 1.8, turn)
        taken.circle(x, y, 3.5)
    taken.rect(x0 - 1.6, x1 + 1.6, y0 - 2.6, y1 + 1.8)
    taken.rect(a - 0.8, b + 0.8, c - 0.8, d + 0.8)
    taken.rect(PLOT[0] - 0.4, PLOT[1] + 0.4, PLOT[2] - 0.4, PLOT[3] + 0.4)
    taken.circle(*CROSS, 4.2)
    taken.circle(BARROW[0], BARROW[1], BARROW[2] - 1.0)
    for px, py, side in PITS:
        taken.rect(px - (2.2 if side < 0 else 0.6), px + PIT[0] + (2.2 if side > 0 else 0.6), py - 0.8, py + PIT[1] + 0.6)
    for x, y, *_ in TREES:
        taken.circle(x, y, 0.9)
    for name, u in GATES.items():
        taken.circle(*u, 5.2)
    at = Place(m, "yard", 0, seed)
    avenue(at, hull, light, land, taken)
    chapel(at, hull, light, land)
    cloister(at, hull, light, land)
    barrow(at, hull, light, land)
    marsh(at, hull, light, land, taken)
    for i, (x, y, turn) in enumerate(HOUSES):
        house(at, hull, light, x, y, turn, i)
    plot(at, hull, light, land)
    for x, y, high, thick, s, lean in TREES:
        g.tree(at["bark"], (x, y, land.height(x, y)), high, thick, s, 0, lean)
        hull.post("trees", "WOOD", (x, y, land.height(x, y) - 0.3), thick * 1.15, 3.2)
    stones = rows(at, hull, light, land, taken)
    pits(at, hull, light, land)
    lanterns(at, hull, light, land)
    ground(m, hull, land)
    small(at, land, taken, stones)
    at.make()
    for k, (name, turn) in enumerate(TURNS.items()):
        hull.turn = turn
        side = Place(m, name + " wall", turn, seed + 10 + k)
        wall(side, hull, light, float(spin(GATES[name], -turn)[0]))
        side.make()
    hull.turn = 0
    beyond(m)
    return light, land, hull


# ---------------------------------------------------------------------------------------------------------------- the ground

def great(size, seed, narrow=0.2):
    """A great stone that people have set up: a worn block, narrower at its top, a few flat faces struck off it. Its foot is at 0."""
    V, F = kit.rock((2, 2, 2), seed, 3, 0.0, 0)
    V = V / (np.abs(V) ** 4.6).sum(1, keepdims=True) ** (1 / 4.6)                                # a ball pushed out towards a cube
    rng = np.random.default_rng(seed)
    for _ in range(8):
        d = kit.unit(rng.normal(size=3) * [1, 1, 0.8])
        V = V - np.maximum(V @ d - rng.uniform(1.02, 1.22), 0)[:, None] * d * 0.9
    V = V * (1 + 0.075 * noise(V, 0.8, 2, seed) + 0.030 * noise(V, 2.6, 2, seed + 1))[:, None]
    up = np.clip((V[:, 2:] + 1) / 2, 0, None)
    V[:, :2] *= 1 - narrow * up ** 1.4
    V[:, 0] += 0.10 * narrow * up[:, 0]
    return (V + [0, 0, 1]) * np.asarray(size, float) / 2, F


def ground(m, hull, land):
    """The ground, fine inside the wall and coarser out to the hills; and the same for the rules."""
    inner = np.arange(-HALF - 2, HALF + 2 + FINE / 2, FINE)
    out, step = [], 0.4
    x = inner[-1]
    while x < 112:
        x += step
        step = min(step * 1.22, 7)
        out.append(x)
    line = np.concatenate([-np.array(out[::-1]), inner, out])
    X, Y = np.meshgrid(line, line)
    H, bare = land(X, Y)
    V = np.stack([X, Y, H], -1).reshape(-1, 3)
    n = len(line)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    under = lambda q: (q[:, 0] > TERRACE[0] + 0.6) & (q[:, 0] < TERRACE[1] - 0.6) & (q[:, 1] > TERRACE[2] + 0.6) & (q[:, 1] < TERRACE[3] - 0.6)
    F = np.stack([a, a + 1, a + n + 1, a + n], 1)
    F = F[~under(V[F].mean(1))]
    me = kit.bpy.data.meshes.new("land")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.attributes.new("path", "FLOAT", "POINT").data.foreach_set("value", bare.ravel().astype(np.float32))
    me.materials.append(m["ground"])
    kit.bpy.context.scene.collection.objects.link(kit.bpy.data.objects.new("land", me))
    # for the rules: squares of three quarters of a metre, but where the open graves are
    k = int(round((HALF + 1.75) / HULL))
    line = np.arange(-k, k + 1) * HULL
    X, Y = np.meshgrid(line, line)
    V = np.stack([X, Y, land(X, Y, False)[0]], -1).reshape(-1, 3)
    n = len(line)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    F = np.stack([a, a + 1, a + n + 1, a + n], 1)
    c = V[F].mean(1)
    cut = under(c)
    for px, py, _ in PITS:
        cut |= (c[:, 0] > px) & (c[:, 0] < px + PIT[0]) & (c[:, 1] > py) & (c[:, 1] < py + PIT[1])
    F, c = F[~cut], c[~cut]
    wet = c[:, 2] < WATER - 0.10
    hull.mesh("ground", "EARTH", V, F[~wet].tolist())
    hull.mesh("mud", "MUD", V, F[wet].tolist())


def pits(at, hull, light, land):
    """The open graves: earth walls with roots in them, a coffin at the bottom, a spade and a lamp beside some."""
    rng, soil, wood = at.rng, at["earth"], at["wood iron"]
    for i, (px, py, side) in enumerate(PITS):
        (w, d), top = PIT, land.edge(px, py)
        x1, y1, half = px + w, py + d, py + d * 0.62
        low = top - DEEP
        # the rules: a slope down from the foot, a level bottom, three walls
        hull.mesh("ground", "EARTH", [(px, py, top), (x1, py, top), (x1, half, low), (px, half, low), (x1, y1, low), (px, y1, low)], [(0, 1, 2, 3), (3, 2, 4, 5)])
        E = lambda x, y: land.height(x, y)
        for x, turn in ((px, False), (x1, True)):
            for ya, yb, za, zb in ((py, half, top, low), (half, y1, low, low)):
                q = [(x, ya, za), (x, yb, zb), (x, yb, E(x, yb)), (x, ya, E(x, ya))]
                hull.mesh("ground", "EARTH", q, [(0, 1, 2, 3)] if turn else [(3, 2, 1, 0)])
        hull.mesh("ground", "EARTH", [(px, y1, low), (x1, y1, low), (x1, y1, E(x1, y1)), (px, y1, E(px, y1))], [(3, 2, 1, 0)])
        # the look: blocks of earth along its sides
        for s, x in ((-1, px), (1, x1)):
            for k in range(8):
                y = py + (k + 0.5) * d / 8
                e = E(x, y)
                deep = e - float(land.pit(px, py, y)) + 0.25
                soil.block((0.26, d / 8 + 0.05, deep), (x + s * 0.045, y, e - deep / 2 + 0.03 + rng.normal(0, 0.012)), 0.05, (rng.normal(0, 0.03), 0, rng.normal(0, 0.06)), 0, 0.6)
        for k in range(5):
            x = px + (k + 0.5) * w / 5
            e = E(x, y1)
            deep = e - low + 0.25
            soil.block((w / 5 + 0.05, 0.26, deep), (x, y1 + 0.045, e - deep / 2 + 0.03 + rng.normal(0, 0.012)), 0.05, (0, rng.normal(0, 0.03), rng.normal(0, 0.06)), 0, 0.6)
        for k in range(7):
            q = np.array([px + rng.uniform(0.1, 0.9) * w, y1 - 0.09, E(px + w / 2, y1) - rng.uniform(0.08, 0.4)])
            soil.tube([q, q + [rng.normal(0, 0.03), -0.06, 0.01], q + [rng.normal(0, 0.05), -0.13, -0.08], q + [rng.normal(0, 0.06), -0.14, -0.20]], [0.012, 0.009, 0.006, 0.002], 6)
        if i % 2 == 0:
            g.coffin(wood, (px + w / 2 + 0.05, py + d * 0.62, low + 0.06), (0.10, 0.06, rng.normal(0, 0.08)), 0.92, True, 0, 1, broken=True)
            g.bones(at["bone"], (px + w / 2, py + d * 0.55, low + 0.35), 0.12, 4)
        hx = px + (w + 1.0 if side > 0 else -1.0)
        for k in range(18):
            q = rng.uniform(-1, 1, 2)
            x, y = hx + q[0] * 0.8, py + d / 2 + q[1] * 1.3
            V, F = kit.rock(rng.uniform(0.05, 0.16) * np.array([1.2, 1, 0.8]), 60 + k % 9, 2)
            at["pebble"].add(V, F, 0, (x, y, high(land, x, y) + 0.02), (0, 0, rng.uniform(0, 6)))
        g.skull(at["bone"], (hx + 0.35, py + 0.55, high(land, hx + 0.35, py + 0.55) + 0.07), (0.25, 0.15, rng.uniform(-1, 1)))
        # what the digger has left
        q = np.array([hx, py + d / 2 + 0.2, high(land, hx, py + d / 2 + 0.2)])
        wood.tube([q + [0.0, 0, -0.1], q + [0.07, -0.05, 0.55], q + [0.14, -0.10, 1.1]], 0.017, 8, 0)
        wood.tube([q + [0.07, -0.16, 1.1], q + [0.21, -0.04, 1.1]], 0.015, 7, 0)
        wood.slab([(-0.11, 0.0), (0.11, 0.0), (0.10, -0.22), (0.0, -0.30), (-0.10, -0.22)], 0.010, 0.003, q + [-0.01, 0, 0.12], (0.05, 0.12, 0.7), 1)
        if i % 2 == 0 or i == 3:
            x, y = px + w / 2 - side * 1.15, py + 0.5
            f = []
            c = gy.lamp_house(at["iron glass wax"], (x, y, E(x, y) + 0.03), f, 0, 1)
            light.candles(at, f, 24.0, 0.05)


def high(land, x, y):
    """The height of the ground as it is drawn."""
    return float(land(np.array([x], float), np.array([y], float))[0][0])


def small(at, land, taken, stones):
    """Grass, pebbles, puddles, crows."""
    rng = at.rng
    x, y = rng.uniform(-HALF, HALF, (2, 46000))
    for (sx, sy), k in zip(rng.permutation(stones)[:230], range(230)):                           # more of it at the foot of stones
        x, y = np.append(x, sx + rng.normal(0, 0.34, 9)), np.append(y, sy + rng.normal(0, 0.24, 9))
    x, y = np.clip(x, -HALF + 0.1, HALF - 0.1), np.clip(y, -HALF + 0.1, HALF - 0.1)
    h, bare = land(x, y)
    P = np.stack([x, y, 0 * x], 1)
    thick = noise(P, 0.16, 3, 31) * 0.5 + 0.5
    a, b, c, d = TERRACE
    e = CLOISTER
    ok = (bare < 0.45) & (rng.random(len(x)) < 0.16 + 1.05 * smooth((thick - 0.34) / 0.34)) & ~((x > a - 0.4) & (x < b + 0.4) & (y > c - 0.4) & (y < d + 0.4)) & (h > WATER + 0.02)
    ok &= ~((x > e[0]) & (x < e[1]) & (y > e[2]) & (y < e[3]) & ~((np.abs(x - (e[0] + e[1]) / 2) < 4.0) & (np.abs(y - (e[2] + e[3]) / 2) < 4.0)))
    for hx, hy, turn in HOUSES:
        ok &= np.hypot(x - hx, y - hy) > 2.7
    g.grass(at["grass"], np.stack([x, y, h], 1)[ok][:24000], (0.08, 0.32), 0, 5)
    way = np.concatenate([curve(s, 0.5)[:, :2] for _, s in PATHS])
    way = way[np.abs(way).max(1) < HALF - 1]
    for k in range(900):                                                                         # stones in the mud
        q = way[rng.integers(len(way))] + rng.normal(0, 0.85, 2)
        if TERRACE[0] - 0.3 < q[0] < TERRACE[1] + 0.3 and TERRACE[2] - 2.2 < q[1] < TERRACE[3] + 0.3:
            continue
        V, F = kit.rock(rng.uniform(0.02, 0.09) * np.array([1.3, 1, 0.7]), 200 + k % 12, 1)
        at["pebble"].add(V, F, 0, (*q, high(land, *q) + 0.004), (0, 0, rng.uniform(0, 6)))
    for k in range(26):                                                                          # puddles: flat water, the ground dips under it
        q = way[rng.integers(len(way))]
        a = np.linspace(0, 2 * np.pi, 21)[:-1]
        G = land(*np.meshgrid(np.linspace(q[0] - 0.8, q[0] + 0.8, 9), np.linspace(q[1] - 1.0, q[1] + 1.0, 11)))[0]
        at["water"].add(np.stack([q[0] + np.cos(a) * 1.3, q[1] + np.sin(a) * 1.5, 0 * a + np.percentile(G, 24)], 1), [tuple(range(20))], 0, seed=0)
    for k, (x, y, z, t) in enumerate(at.perches):
        gy.crow(at["crow"], (x, y, z), t, 0, 1.2)


# ---------------------------------------------------------------------------------------------------------------- the middle

def stair(p, hull, x, y, turn, wide, high, n=6, tread=0.34, mat=0, cheek=0.42):
    """Steps up to (x, y) at the top, climbing toward +y before the turn (degrees); a low wall to each side."""
    R, at, rng = rot(0, 0, math.radians(turn)), np.array([x, y, 0.0]), p.rng
    put = lambda s, c, b=0.025, k=0.35: p.block(s, np.array(c, float) @ R.T + at, b, R @ rot(0, 0, rng.normal(0, 0.003)), mat, k)
    L = n * tread
    for i in range(n):
        cuts = np.linspace(-wide / 2, wide / 2, 4 + i % 2) + np.concatenate([[0], rng.uniform(-0.15, 0.15, 2 + i % 2), [0]])
        z = (i + 1) * high / n
        for a, b in zip(cuts[:-1], cuts[1:]):
            put((b - a - 0.01, tread + 0.10, 0.24), ((a + b) / 2, -L + (i + 0.5) * tread + 0.03, z - 0.12 + rng.normal(0, 0.004)))
    for s in (-1, 1) if cheek else ():
        c = s * (wide / 2 + cheek / 2 + 0.01)
        put((cheek, L * 0.52, high * 0.62 + 0.3), (c, -L * 0.76, (high * 0.62 + 0.3) / 2 - 0.1))
        put((cheek, L * 0.52, high + 0.5), (c, -L * 0.25, (high + 0.5) / 2 - 0.1))
        put((cheek + 0.10, L * 0.52 + 0.06, 0.09), (c, -L * 0.76, high * 0.62 + 0.24), 0.02)
        put((cheek + 0.10, L * 0.52 + 0.06, 0.09), (c, -L * 0.25, high + 0.44), 0.02)
    turned = lambda q: np.array([(np.array([a, b, 0.0]) @ R.T + at)[:2] for a, b in q])
    hull.prism("steps", "STONE", turned([(-wide / 2, -L - tread * 0.4), (wide / 2, -L - tread * 0.4), (wide / 2, 0.02), (-wide / 2, 0.02)]), -0.3, np.array([0.0, 0.0, high, high]))
    for s in (-1, 1) if cheek else ():
        a, b = sorted((s * wide / 2, s * (wide / 2 + cheek)))
        hull.prism("steps", "STONE", turned([(a, -L * 1.02), (b, -L * 1.02), (b, -L * 0.5), (a, -L * 0.5)]), -0.3, high * 0.62 + 0.28)
        hull.prism("steps", "STONE", turned([(a, -L * 0.5), (b, -L * 0.5), (b, 0.02), (a, 0.02)]), -0.3, high + 0.48)
    return [np.array([s * (wide / 2 + cheek / 2), -L * 0.76, high * 0.62 + 0.285]) @ R.T + at for s in (-1, 1)]


def avenue(at, hull, light, land, taken):
    """Mourners of stone to both sides of the way in, each with candles in its bowl; and the cross where the ways meet."""
    st = at["stone"]
    for y in (-38.0, -30.5, -23.0, -15.5):
        for s in (-1, 1):
            x, z, f = s * 3.3, land.height(s * 3.3, y), []
            g.mourner(st, (x, y, z - 0.02), -s * math.pi / 2, 1.06, 0, 5200, True, f, at["wax"])
            light.candles(at, f, 15.0, 0.22)
            hull.box("statues", "STONE", (x, y, z - 0.2), (0.86, 0.86, 2.3))
            taken.circle(x, y, 0.8)
    x, y = CROSS
    z = g.steps(st, (x, y, -0.06), (1.7, 1.7), 4, 0.42, 0.21)
    for i in range(4):
        w = 1.7 + 0.84 * (3 - i)
        hull.box("cross", "STONE", (x, y, -0.3), (w, w, 0.24 + 0.21 * (i + 1)))
    for s_, h in ((1.02, 0.16), (0.84, 0.62), (0.98, 0.12)):
        st.block((s_, s_, h), (x, y, z + h / 2), 0.03)
        z += h
    g.cross(st, (x, y, z - 0.02), 3.7, (0, 0, 0), 0, ring=True)
    hull.box("cross", "STONE", (x, y, 0.5), (0.95, 0.95, z - 0.5))
    hull.box("cross", "STONE", (x, y, z), (0.34, 0.24, 3.6))
    hull.box("cross", "STONE", (x, y, z + 2.2), (1.9, 0.22, 0.34), under=True)
    at.perches = [(x + 0.62, y, z + 2.77, 2.4)]
    for a, b, n in ((-1.15, -1.05, 7), (1.05, -1.2, 6), (0.1, -1.32, 5), (1.2, 1.1, 5), (-1.1, 1.15, 4)):
        f = []
        g.candles(at["wax"], (x + a, y + b, 0.57), n, 0.17, 0, f)
        light.candles(at, f, 11.0)


def chapel(at, hull, light, land):
    """The chapel on its terrace: four stairs up, lit windows, a way round behind it."""
    (x0, x1, y0, y1), (cx, cy) = TERRACE, CHAPEL
    st, rng = at["yard"], at.rng
    stairs = ((cx, y0, 0, 5.2), (x1, 15.5, 90, 2.6), (x0, 17.0, -90, 2.6), (2.0, y1, 180, 2.6))
    ways = {0: [], 90: [], -90: [], 180: []}
    for x, y, turn, wide in stairs:
        ends = stair(st, hull, x, y, turn, wide, HIGH)
        ways[turn] = [(x if turn in (0, 180) else y, wide / 2 + 0.46)]
        if turn == 0:
            for q in ends:
                g.urn(st, q, 1.25)
    # its walls, a coping on them, flagstones
    for turn, a, b, at_, way in ((0, x0, x1, y0, 0), (180, -x1, -x0, -y1, 180), (90, y0, y1, -x1, 90), (-90, -y1, -y0, x0, -90)):
        R = rot(0, 0, math.radians(turn))
        gap = [(c if turn in (0, 90) else -c, w) for c, w in ways[way]]
        spans, last = [], a
        for c, w in gap:
            spans += [(last, c - w)]
            last = c + w
        for p, q in spans + [(last, b)]:
            kit.wall(st, q - p, HIGH - 0.10, np.array([p, at_, 0.0]) @ R.T, (0, 0, math.radians(turn)), 0.27, 0.42, bevel=0.028, rough=0.02)
            n = max(1, int((q - p) / 0.95))
            for i in range(n):
                st.block(((q - p) / n - 0.01, 0.62, 0.15), np.array([p + (i + 0.5) * (q - p) / n, at_ + 0.24, HIGH - 0.045]) @ R.T, 0.03, R @ rot(0, 0, rng.normal(0, 0.006)), 0, 0.5)
        for c, w in gap:                                                                        # (and a row of flat ones at the head of each stair)
            n = max(2, int(2 * w / 0.95))
            for i in range(n):
                st.block((2 * w / n - 0.01, 0.44, 0.15), np.array([c - w + (i + 0.5) * 2 * w / n, at_ + 0.295, HIGH - 0.062]) @ R.T, 0.02, R @ rot(0, 0, rng.normal(0, 0.004)), 0, 0.5)
    nx, ny = int((x1 - x0 - 1.0) / 0.5), int((y1 - y0 - 1.0) / 0.5)
    X, Y = np.meshgrid(np.linspace(x0 + 0.45, x1 - 0.45, nx + 1), np.linspace(y0 + 0.45, y1 - 0.45, ny + 1))
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    V = P + np.stack([0 * P[:, 0], 0 * P[:, 0], HIGH - 0.005 + 0.016 * noise(P, 0.7, 3, 6)], 1)
    a = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    F = [(i, i + 1, i + nx + 2, i + nx + 1) for i in a if not (cx - 4.4 < V[i, 0] < cx + 3.9 and cy + 0.8 < V[i, 1] < cy + 18.2)]
    at["flags"].add(V, F, 0, seed=0.0)
    hull.box("terrace", "STONE", ((x0 + x1) / 2, (y0 + y1) / 2, -0.4), (x1 - x0, y1 - y0, HIGH + 0.4))
    d, i, top = Piece(12), 0.44, HIGH - 0.05                                                    # it is hollow: dark sheets behind its walls, for they have gaps
    for p, q in (((x0 + i, y0 + i), (x1 - i, y0 + i)), ((x1 - i, y0 + i), (x1 - i, y1 - i)), ((x1 - i, y1 - i), (x0 + i, y1 - i)), ((x0 + i, y1 - i), (x0 + i, y0 + i))):
        d.add([(*p, -0.5), (*q, -0.5), (*q, top), (*p, top)], [(0, 1, 2, 3)], 0, seed=0.0)
    d.make("terrace dark", [at.m["dark"]])
    c = Piece(11)
    gy.chapel(c, CHAPEL, HIGH + 0.03)
    c.make("chapel", [at.m[k] for k in ("blocks", "slate", "window", "wood", "iron", "dark")])
    W, E, top, L, z = 4.7, 6.8, 13.4, 19.0, HIGH
    hull.box("chapel", "STONE", (cx, cy + L / 2 + 0.2, z), (2 * W, L + 0.5, E))
    hull.mesh("roofs", "STONE", [(cx + a, cy + b, z + c) for b in (0, L + 0.4) for a, c in ((-W - 0.3, E - 0.2), (W + 0.3, E - 0.2), (0, top))], [(0, 1, 2), (5, 4, 3), (1, 4, 5, 2), (3, 0, 2, 5)])
    for s in (-1, 1):
        for y in (0.1, L + 0.4):
            hull.box("chapel", "STONE", (cx + s * W, cy + y, z), (0.95, 1.15, 7.8))
        for k in range(6):
            hull.box("chapel", "STONE", (cx + s * (W + 0.45), cy + 1.2 + k * 3.3, z), (1.1, 0.75, 4.6))
    tx, ty, tw = cx - W - 2.35, cy + 2.2, 2.45
    hull.box("chapel", "STONE", (tx, ty, z), (2 * tw + 0.5, 2 * tw + 0.5, 16.5))
    hull.box("chapel", "STONE", (tx, ty, z + 16.5), (3.4, 3.4, 6))
    hull.prism("steps", "STONE", [(cx - 2.1, cy - 1.25), (cx + 2.1, cy - 1.25), (cx + 1.7, cy - 0.2), (cx - 1.7, cy - 0.2)], z - 0.1, np.array([z, z, z + 0.36, z + 0.36]))
    hull.box("steps", "STONE", (cx, cy - 0.05, z - 0.1), (3.2, 0.35, 0.46))
    glow = lambda q, w, s=0.6: light.cold.append((np.array(q, float), None, w, s))
    glow((cx, cy - 1.6, z + 7.2), 130)
    glow((cx + 3, cy - 1.4, z + 2.6), 60)
    glow((cx - 3, cy - 1.4, z + 2.6), 60)
    glow((cx, cy + L + 2.2, z + 4.6), 120)
    for s in (-1, 1):
        for y in (4.5, 11.1, 16.0):
            if not (s < 0 and y < 5):
                glow((cx + s * (W + 1.5), cy + y, z + 3.0), 46)
    # two lanterns by the door, urns and boxes on the terrace, a bench of stone
    ir = at["iron glass wax"]
    for s in (-1, 1):
        f = []
        a = np.array([cx + s * 1.95, cy - 0.10, z + 2.55])
        ir.tube([a, a + [0, -0.20, 0.10], a + [0, -0.38, 0.02]], [0.016, 0.014, 0.010], 7, 0)
        gy.lamp_house(ir, a + [0, -0.38, -0.32], f, 0, 1)
        light.candles(at, f, 30.0, 0.05)
    for x, y in ((x0 + 0.8, y0 + 0.8), (x1 - 0.8, y0 + 0.8), (x1 - 0.8, y1 - 0.8), (x0 + 0.8, y1 - 0.8)):
        st.block((0.66, 0.66, 0.62), (x, y, HIGH + 0.31), 0.03)
        st.block((0.78, 0.78, 0.10), (x, y, HIGH + 0.67), 0.02)
        g.urn(st, (x, y, HIGH + 0.72), 1.5)
        hull.box("terrace", "STONE", (x, y, HIGH), (0.78, 0.78, 1.45))


# ---------------------------------------------------------------------------------------------------------------- round about

def cloister(at, hull, light, land):
    """What is left of a cloister: walls that end in the air, two rows of arches still up, a well in the middle."""
    x0, x1, y0, y1 = CLOISTER
    w, st, rng = at["yard"], at["stone"], at.rng
    # the outer walls, in lengths of a metre and a half, each as high as it still is (in courses of 0.42)
    lines = ((0, (x0, y1), [8, 9, 9, 8, 7, 3, 2, 0, 0, 4, 6]), (90, (x0, y0), [5, 6, 3, 0, 0, 4, 7, 7, 8, 9, 9]), (0, (x0, y0), [2, 3, 1, 0, 0, 0, 2, 1, 0, 1, 2]))
    for turn, corner, tall in lines:
        a = math.radians(turn)
        R, c = rot(0, 0, a), np.array([*corner, 0.0])
        L = 16.5 / len(tall)
        for i, n in enumerate(tall):
            if not n:
                g.rubble(at["pebble"], np.array([(i + 0.5) * L, 0.3, 0.0]) @ R.T + c, 0.55, 9, (0.06, 0.22), heap=0.10)
                continue
            kit.wall(w, L, n * 0.42, np.array([i * L, 0, 0.0]) @ R.T + c, (0, 0, a), 0.42, 0.62, bevel=0.03, rough=0.03)
            k = rng.integers(1, 4)                                                                # a few stones of the next course
            for j in range(k):
                w.block((L / 3 - 0.02, 0.56, 0.36), np.array([(j + 0.5) * L / 3, 0.31, n * 0.42 + 0.18]) @ R.T + np.array([i * L, 0, 0.0]) @ R.T + c, 0.04, R @ rot(0, 0, rng.normal(0, 0.05)), 0, 0.6)
            q = np.array([(i + 0.5) * L, 0.31, 0.0]) @ R.T + c
            size = (L, 0.62, n * 0.42 + 0.2) if turn in (0, 180) else (0.62, L, n * 0.42 + 0.2)
            hull.box("ruins", "STONE", (q[0], q[1], -0.2), (size[0], size[1], size[2] + 0.2))
    # the arches round the garth
    mx, my, half = (x0 + x1) / 2, (y0 + y1) / 2, 4.2
    for turn, state in ((0, "111"), (90, "011"), (180, "100"), (-90, "000")):
        ring = [spin((-half + i * half * 2 / 3, half), turn) + [mx, my] for i in range(4)]
        for i, (p, q) in enumerate(zip(ring[:-1], ring[1:])):
            whole = state[i] == "1"
            z = 2.05
            if whole or i and state[i - 1] == "1":
                g.column(st, (*p, 0.05), z, 0.20)
                hull.post("ruins", "STONE", (*p, 0), 0.30, z)
            else:                                                                               # a stump, and its drums beside it
                k = rng.uniform(0.35, 1.0)
                st.block((0.62, 0.62, 0.22), (*p, 0.12), 0.03)
                st.turned([(0.28, 0.2), (0.28, 0.28), (0.21, 0.34), (0.21, 0.34 + k * 0.7), (0.17, 0.36 + k * 0.75), (0.0, 0.38 + k * 0.7)], (*p, 0.02), 14, 0)
                hull.post("ruins", "STONE", (*p, 0), 0.28, 0.4 + k * 0.7)
                b = p + rng.uniform(0.5, 0.9, 2) * rng.choice([-1, 1], 2)
                st.turned([(0.0, 0), (0.20, 0.0), (0.21, 0.02), (0.21, 0.52), (0.19, 0.55), (0.0, 0.55)], (*b, 0.21), 14, 0, (math.pi / 2, 0, rng.uniform(0, 3)))
            if whole:
                g.across(st, p, q, z, 1.35, 0, 9, [(a * 0.8, b * 0.8) for a, b in g.ARCH])
                d = (q - p) / np.linalg.norm(q - p)
                a = math.atan2(d[1], d[0])
                n = 3
                for k in range(n):                                                               # what is still on the arch
                    if rng.random() < 0.8:
                        c = p + (q - p) * (k + 0.5) / n
                        w.block((2.8 / n - 0.02, 0.44, 0.36), (*c, z + 1.35 + 0.22), 0.04, (0, 0, a + rng.normal(0, 0.03)), 0, 0.6)
                hull.box("ruins", "STONE", (*((p + q) / 2), z + 1.05), (2.8, 0.40, 0.65), a, under=True)
    # flagstones under the walk, the well
    n = 33
    X, Y = np.meshgrid(np.linspace(x0 + 0.3, x1 - 0.3, n), np.linspace(y0 + 0.3, y1 - 0.3, n))
    P = np.stack([X.ravel(), Y.ravel(), 0 * X.ravel()], 1)
    V = P + np.stack([0 * P[:, 0], 0 * P[:, 0], 0.045 + 0.035 * noise(P, 0.4, 3, 16)], 1)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    F = [(i, i + 1, i + n + 1, i + n) for i in a if max(abs(P[[i, i + n + 1], 0].mean() - mx), abs(P[[i, i + n + 1], 1].mean() - my)) > half - 0.35]
    at["flags"].add(V, F, 0, seed=0.0)
    for k in range(2):
        for i in range(10):
            t = (i + 0.5 * k) * 2 * math.pi / 10
            st.block((0.60, 0.30, 0.38), (mx + math.cos(t) * 0.92, my + math.sin(t) * 0.92, 0.17 + 0.38 * k), 0.035, (0, 0, t + math.pi / 2), 0, 0.5)
    a = np.linspace(0, 2 * np.pi, 21)[:-1]
    at["water"].add(np.stack([mx + np.cos(a) * 0.80, my + np.sin(a) * 0.80, 0 * a + 0.30], 1), [tuple(range(20))], 0, seed=0)
    hull.post("ruins", "STONE", (mx, my, 0), 1.05, 0.75, 10)
    ir, wd = at["iron glass wax"], at["wood iron"]
    for s in (-1, 1):
        wd.block((0.12, 0.12, 2.1), (mx + s * 1.0, my, 1.05), 0.015)
    wd.block((2.4, 0.14, 0.14), (mx, my, 2.12), 0.015)
    f = []
    g.chain(ir, (mx, my, 2.05), (mx, my, 1.72), 0.03, 0.004, 0)
    gy.lamp_house(ir, (mx, my, 1.42), f, 0, 1)
    light.candles(at, f, 34.0, 0.05)
    for x, y, n in ((x0 + 0.95, y1 - 0.95, 9), (x1 - 1.3, y1 - 1.0, 6)):
        f = []
        g.candles(at["wax"], (x, y, 0.05), n, 0.24, 0, f)
        light.candles(at, f, 16.0)
    g.sarcophagus(st, (x0 + 1.7, y1 - 3.2, 0.03), 0.05)
    hull.box("tombs", "STONE", (x0 + 1.7, y1 - 3.2, -0.1), (0.98, 2.25, 1.05), 0.05)


def barrow(at, hull, light, land):
    """An old grave under a hill of earth: a door of great stones in its side, a ring of them on its top."""
    bx, by, wide, tall = BARROW
    rng, st = at.rng, at["pebble"]

    def menhir(x, y, z, size, turn, lean=(0, 0), k=0, thin=0.22):
        """One that stands: its foot 0.45 m in the earth."""
        st.add(*great((size[0], size[1], size[2] + 0.45), 300 + k, thin), 0, (x, y, z - 0.45), (lean[0], lean[1], turn))
        hull.box("standing stones", "STONE", (x, y, z - 0.3), (size[0] * 0.92, size[1] * 0.92, size[2] + 0.25), turn)

    def lying(at_, size, turn, k, lean=0.0):
        """One laid across others, or fallen: ``at_`` is the middle of its underside."""
        st.add(*great(size, 300 + k, 0.06), 0, at_, (lean, 0, turn))
    for i in range(7):                                                                           # the ring on the top, one of them fallen
        a = i * 2 * math.pi / 7 + 0.35
        x, y = bx + math.cos(a) * 3.3, by + math.sin(a) * 3.3
        if i == 2:
            lying((x, y, land.height(x, y) - 0.22), (2.0, 0.92, 0.66), a, 20)
            hull.box("standing stones", "STONE", (x, y, land.height(x, y) - 0.25), (1.8, 0.85, 0.65), a)
        else:
            menhir(x, y, land.height(x, y), (rng.uniform(0.75, 1.0), rng.uniform(0.42, 0.58), rng.uniform(1.7, 2.5)), a + math.pi / 2, (rng.normal(0, 0.05), rng.normal(0, 0.05)), i)
    z = land.height(bx, by)
    lying((bx, by, z + 0.52), (2.2, 1.18, 0.34), 0.6, 31)
    for s in (-1, 1):
        lying((bx + s * 0.62 * math.cos(0.6), by + s * 0.62 * math.sin(0.6), z - 0.25), (0.46, 0.80, 0.80), 0.6, 35 + s)
    hull.box("standing stones", "STONE", (bx, by, z - 0.2), (2.1, 1.1, 1.05), 0.6)
    f = []
    g.candles(at["wax"], (bx + 0.1, by - 0.1, z + 0.84), 8, 0.20, 0, f)
    light.candles(at, f, 26.0)
    # the door, in the side that looks to the chapel
    a = math.radians(225)
    d, s_ = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([bx, by]) + d * 7.4
    z, t = land.height(*c) - 0.12, math.atan2(s_[1], s_[0])
    for k, (u, v, size) in enumerate(((-0.95, 0.0, (0.72, 0.62, 2.35)), (0.95, 0.0, (0.72, 0.62, 2.35)), (-1.95, 0.25, (1.05, 0.55, 2.0)), (1.95, 0.25, (1.05, 0.55, 1.9)), (-3.0, 0.75, (0.95, 0.5, 1.5)), (3.0, 0.75, (0.95, 0.5, 1.4)))):
        q = c + s_ * u + d * (v * 0.8)
        menhir(*q, z - 0.02, size, t, (rng.normal(0, 0.03), rng.normal(0, 0.03)), 20 + k)
    lying((*(c + d * 0.02), z + 2.20), (3.3, 1.05, 0.62), t, 40)                                  # what lies across them, the slab that shuts the way in
    st.add(*great((1.30, 0.44, 2.5), 341, 0.05), 0, (*(c - d * 0.22), z - 0.3), (0.05, 0, t))
    for u in (-1, 1):                                                                            # the way in under the earth: its sides, its roof
        st.add(*great((0.8, 2.0, 2.4), 343 + u, 0.05), 0, (*(c - d * 1.0 + s_ * u * 1.0), z - 0.2), (0, 0, t))
    lying((*(c - d * 1.05), z + 2.12), (3.0, 2.3, 0.52), t, 46, 0.05)
    hull.box("standing stones", "STONE", (*(c - d * 0.9), z - 0.2), (2.9, 1.9, 2.7), t)
    for u in (-1.05, 1.05):
        f = []
        q = c + s_ * u + d * 0.75
        g.candles(at["wax"], (*q, land.height(*q)), 6, 0.16, 0, f)
        light.candles(at, f, 14.0)


def marsh(at, hull, light, land, taken):
    """The ground has sunk in the south-west and water stands in it: old stones lean there, and planks lead through."""
    mx, my, wide, deep = MARSH
    a = np.linspace(0, 2 * np.pi, 41)[:-1]
    at["water"].add(np.stack([mx + np.cos(a) * (wide - 0.3), my + np.sin(a) * (wide - 0.3), 0 * a + WATER], 1), [tuple(range(40))], 0, seed=0)
    wd, rng, y = at["wood iron"], at.rng, my + wide + 1.2
    top, low = 0.02, my - wide - 0.9
    y = my + 9.2
    n = 0
    while y > my - 9.2:                                                                          # the planks
        w = rng.uniform(0.20, 0.27)
        x = mx + 0.35 * math.sin((y - my) * 0.35)
        if n not in (11, 38, 39, 57):
            wd.block((1.35 + rng.normal(0, 0.05), w - 0.018, 0.045), (x + rng.normal(0, 0.03), y, top - 0.03 + rng.normal(0, 0.008)), 0.008, (rng.normal(0, 0.02), rng.normal(0, 0.02), rng.normal(0, 0.03)), 0)
        if n % 9 == 0:
            for s in (-1, 1):
                wd.block((0.12, 0.12, 1.5 + (0.75 if n % 18 == 0 else 0)), (x + s * 0.62, y, top - 0.75 + (0.37 if n % 18 == 0 else 0)), 0.015, (rng.normal(0, 0.03), rng.normal(0, 0.03), 0), 0)
        n += 1
        y -= w
    for i in range(8):
        ya, yb = my - 9.2 + i * 2.3, my - 9.2 + (i + 1) * 2.3
        x = mx + 0.35 * math.sin(((ya + yb) / 2 - my) * 0.35)
        hull.box("planks", "WOOD", (x, (ya + yb) / 2, top - 0.10), (1.35, 2.3, 0.10), under=True)
    taken.rect(mx - 1.5, mx + 1.5, my - 12, my + 12)
    for k, (dx, dy, kind, tilt) in enumerate(((-5.2, 3.0, 0, 0.22), (-3.6, -2.4, 1, -0.30), (4.4, 1.8, 2, 0.26), (5.6, -3.8, 0, 0.20), (3.4, -6.2, 3, -0.2), (-6.4, -4.8, 2, 0.32), (-4.2, 6.6, 0, -0.18), (6.8, 4.6, 1, 0.24), (-7.6, 0.4, 3, 0.25))):
        x, y = mx + dx, my + dy
        z = land.height(x, y)
        if kind == 1:
            g.cross(at["stone"], (x, y, z - 0.15), 1.9, (tilt, tilt * 0.5, rng.normal(0, 0.3)), 0)
            hull.box("stones", "STONE", (x, y, z - 0.2), (0.42, 0.3, 1.9))
        else:
            g.headstone(at["stone"], (x, y, z - 0.12), ("round", "", "shoulder", "broken")[kind], (0.66, 0.16, 1.25), (tilt, tilt * 0.4, rng.normal(0, 0.3)))
            hull.box("stones", "STONE", (x, y, z - 0.2), (0.66, 0.36, 1.25))
        taken.circle(x, y, 0.7)
    g.coffin(wd, (mx + 3.0, my - 1.2, WATER - 0.10), (0.16, -0.12, 0.8), 1.0, True, 0, 1, broken=True)
    x, y, z = mx + 7.6, my + 0.4, land.height(mx + 7.6, my + 0.4)                                # a tree that has fallen in
    wd.tube([(x + 1.6, y + 1.2, z + 0.55), (x, y, z + 0.35), (x - 2.0, y - 1.3, WATER + 0.12), (x - 3.9, y - 2.4, WATER - 0.10)], [0.30, 0.26, 0.20, 0.08], 12, 0)
    f = []
    c = gy.lantern(at["iron glass wax"], (mx - 1.15, my + 0.6, WATER - 0.4), f, 2.35, (0.40, 0.05), 0, 1)
    light.candles(at, f, 44.0, 0.05)


def house(at, hull, light, x, y, turn, k):
    """One of the houses of the dead: gable, two columns, a barred door with light behind it."""
    p = Piece(100 + k)
    gy.mausoleum(p, (x, y, -0.05), math.radians(turn))
    p.make(f"house {k}", [at.m[q] for q in ("stone", "slate", "cold window", "wood", "iron", "dark")])
    a = math.radians(turn)
    put = lambda part, c, s, under=False: hull.box(part, "STONE", (*(spin((c[0], c[1]), turn) + [x, y]), c[2]), s, a, under)
    for i in range(3):
        put("houses", (0, 0, -0.3), (4.3 - 0.5 * i, 5.0 - 0.5 * i, 0.25 + 0.2 * (i + 1)))
    put("houses", (0, 0.45, 0.3), (3.0, 3.0, 2.9))
    for s in (-1, 1):
        put("houses", (s * 1.18, -1.55, 0.4), (0.42, 0.42, 2.7))
    put("houses", (0, -0.05, 3.05), (3.6, 4.2, 0.45), True)
    R = lambda q: (*(spin(q[:2], turn) + [x, y]), q[2])
    hull.mesh("roofs", "STONE", [R(q) for q in ((-1.85, -2.2, 3.5), (1.85, -2.2, 3.5), (0, -2.2, 4.7), (-1.85, 2.1, 3.5), (1.85, 2.1, 3.5), (0, 2.1, 4.7))], [(0, 1, 2), (5, 4, 3), (1, 4, 5, 2), (3, 0, 2, 5)])
    f = []
    q = spin((0.72 * (1 if k % 2 else -1), -1.45, 0), turn)
    g.candles(at["wax"], (x + q[0], y + q[1], 0.55), 7, 0.17, 0, f)
    light.candles(at, f, 15.0)


def plot(at, hull, light, land):
    """A family's own ground: iron railings with a way in, four great tombs, one mourner."""
    x0, x1, y0, y1 = PLOT
    ir, st, h = at["iron glass wax"], at["stone"], land.height
    for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0 + 5.9, y1)), ((x0 + 4.1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        a, b = np.array(a, float), np.array(b, float)
        g.railing(ir, (*a, h(*a)), (*b, h(*b)), 1.35, 0, 0.16, 0.03, 0.06)
        m = (a + b) / 2
        w = np.abs(b - a) + 0.10
        hull.box("railings", "METAL", (*m, min(h(*a), h(*b)) - 0.1), (*w, 1.5))
    for x, y in ((x0 + 5.9, y1), (x0 + 4.1, y1)):
        for z, s, k in ((0.15, 0.66, 0.4), (0.95, 0.52, 1.4), (1.70, 0.68, 0.14)):
            st.block((s, s, k), (x, y, h(x, y) + z), 0.03)
        g.urn(st, (x, y, h(x, y) + 1.77), 1.1)
        hull.box("railings", "STONE", (x, y, h(x, y) - 0.2), (0.62, 0.62, 2.1))
    for x, y, t in ((x0 + 1.9, y0 + 2.6, 0.03), (x0 + 1.9, y1 - 2.2, -0.04), (x1 - 1.9, y0 + 2.6, 0.02)):
        g.sarcophagus(st, (x, y, h(x, y) - 0.05), t, (1.02, 2.2, 0.80), (0.06 if t > 0 else 0.22, 0.05, t * 3))
        hull.box("tombs", "STONE", (x, y, h(x, y) - 0.2), (1.05, 2.25, 1.12), t)
    f, x, y = [], x1 - 2.2, y1 - 2.3
    g.mourner(st, (x, y, h(x, y) - 0.02), -2.4, 1.15, 0, 5200, True, f, at["wax"])
    light.candles(at, f, 18.0, 0.22)
    hull.box("statues", "STONE", (x, y, h(x, y) - 0.2), (0.9, 0.9, 2.4))


def rows(at, hull, light, land, taken):
    """Row upon row of stones. Some of the graves before them are new, and those are the ones the dead come out of."""
    rng, st, h = at.rng, at["stone"], land.height
    out, new, ends = [], [], []
    for j in range(-15, 16):
        for i in range(-19, 20):
            x, y = i * 2.32 + (0.9 if j % 2 else 0) + rng.normal(0, 0.16), j * 2.95 + rng.normal(0, 0.18)
            keep = 0.52 + 0.20 * float(noise(np.array([[x, y, 0.0]]), 0.09, 2, 41)[0])
            if y < -10 and x > 3:
                keep += 0.16
            if rng.random() > keep or not taken.free(x, y, 0.42):
                continue
            wet = math.hypot(x - MARSH[0], y - MARSH[1]) < MARSH[2] - 1
            if wet and rng.random() < 0.6:
                continue
            z, q = h(x, y), rng.random()
            t = (rng.normal(0, 0.075), rng.normal(0, 0.06), rng.normal(0, 0.10))
            size = (rng.uniform(0.54, 0.74), rng.uniform(0.12, 0.17), rng.uniform(0.76, 1.22))
            if q < 0.15:
                k = rng.uniform(1.15, 1.8)
                g.cross(st, (x, y, z), k, t, 0, ring=rng.random() < 0.6)
                hull.box("stones", "STONE", (x, y, z - 0.2), (0.34, 0.26, k + 0.15), t[2])
                if rng.random() < 0.12:
                    at.perches.append((x, y, z + k + 0.02, rng.uniform(0, 6)))
            elif q < 0.20:
                V, F = kit.lathe([(0.34, 0), (0.34, 0.25), (0.26, 0.27), (0.24, 0.5), (0.13, 1.9), (0.0, 2.15)], 4, math.pi / 4)
                st.add(V, F, 0, (x, y, z - 0.05), t, flat=True)
                hull.box("stones", "STONE", (x, y, z - 0.2), (0.46, 0.46, 2.1), t[2])
            elif q < 0.245 and taken.free(x, y, 1.1, 0.2):
                g.sarcophagus(st, (x, y, z - 0.05), t[2] + 0.1, (0.85, 1.9, 0.62), (0.05, 0.0, rng.normal(0, 0.05)))
                hull.box("tombs", "STONE", (x, y, z - 0.2), (0.90, 1.95, 0.92), t[2] + 0.1)
                taken.circle(x, y, 1.0)
                continue
            else:
                kind = rng.choice(["round", "pointed", "shoulder", "broken"], p=[0.38, 0.24, 0.28, 0.10])
                g.headstone(st, (x, y, z), kind, size, t)
                hull.box("stones", "STONE", (x, y, z - 0.2), (size[0], size[1] + 0.06, 0.2 + size[2] * (0.6 if kind == "broken" else 0.97)), t[2])
            out.append((x, y))
            gx, gy_ = x, y - 1.32
            if not wet and taken.free(gx, gy_, 0.55, 0.25) and taken.free(gx, gy_ - 0.7, 0.55, 0.25):
                if rng.random() < 0.42 and all(math.hypot(gx - a, gy_ - b) > 5.6 for a, b in new):
                    new.append((gx, gy_))
                    land.mounds.append((gx, gy_, t[2]))
                    hull.spot("graves", gx, gy_, h(gx, gy_), (math.sin(t[2]), -math.cos(t[2])), 0)
                elif rng.random() < 0.30:                                                          # a kerb of stone round it
                    for sx, sy, w, d in ((-0.46, 0, 0.12, 2.0), (0.46, 0, 0.12, 2.0), (0, -1.0, 1.04, 0.12)):
                        st.block((w, d, 0.24), (gx + sx, gy_ + sy, h(gx + sx, gy_ + sy) + 0.0), 0.02, (rng.normal(0, 0.02), rng.normal(0, 0.02), rng.normal(0, 0.02)), 0, 0.5)
            taken.circle(x, y, 0.45)
            if rng.random() < 0.10 and len(ends) < 26 and all(math.hypot(x - a, y - b) > 5 for a, b in ends):      # a red grave light
                ends.append((x, y))
                c = np.array([x + rng.uniform(-0.2, 0.2), y - 0.30, h(x, y - 0.3)])
                at["red"].turned([(0.038, 0), (0.048, 0.02), (0.048, 0.10), (0.040, 0.125), (0.034, 0.125), (0.0, 0.10)], c, 10, 0)
                light.lamps.append((c + [0, -0.05, 0.17], (1.0, 0.16, 0.05), 2.0))
    kit.log("stones:", len(out), "new graves:", len(new), "grave lights:", len(ends))
    return np.array(out)


def lanterns(at, hull, light, land):
    """Lanterns on their crooks along the ways."""
    for x, y, d, watts in ((2.35, -34.2, -1, 52), (-2.35, -26.6, 1, 46), (2.35, -19.2, -1, 46), (-9.6, -6.7, 1, 40), (-20.5, -11.6, 1, 44), (-33.0, -10.8, 1, 44), (10.0, -10.9, -1, 40), (21.0, -9.2, 1, 44), (32.0, -2.6, 1, 44),
                           (12.2, 3.5, 1, 40), (16.0, 20.5, -1, 44), (15.2, 32.0, -1, 40), (-15.0, 26.5, -1, 40), (-6.0, 35.2, 1, 40), (30.5, -36.5, 1, 40), (29.5, 14.5, -1, 40), (-36.0, 30.0, 1, 36)):
        f = []
        gy.lantern(at["iron glass wax"], (x, y, land.height(x, y)), f, 2.2, (0.42 * d, -0.05), 0, 1)
        light.candles(at, f, float(watts), 0.05)
        hull.post("lanterns", "METAL", (x, y, land.height(x, y) - 0.2), 0.05, 2.4, 4)


# ---------------------------------------------------------------------------------------------------------------- the wall and what is beyond

def wall(at, hull, light, u):
    """One side of the yard, seen as its north side: the wall, its pillars, and the gate at x = u."""
    w, rng = at["yard"], at.rng
    for a, b in ((-HALF - 0.4, u - 3.15), (u + 3.15, HALF + 0.4)):
        n = max(1, int(round((b - a) / 5.6)))
        L = (b - a) / n
        for i in range(n):
            x = a + i * L
            kit.wall(w, L, 2.52, (x, HALF, -0.12), None, 0.42, 0.36, bevel=0.032, rough=0.030)
            w.block((L + 0.02, 0.30, 2.5), (x + L / 2, HALF + 0.50, 1.10), 0.01, seed=0.4)
            k = int(L / 0.92)
            for j in range(k):
                w.block((L / k - 0.012, 0.80, 0.14), (x + (j + 0.5) * L / k, HALF + 0.32, 2.45), 0.035, (0, 0, rng.normal(0, 0.008)), 0, 0.5)
            w.block((L, 0.42, 0.10), (x + L / 2, HALF + 0.32, 2.55), 0.03)
        for i in range(n + 1):
            x = a + i * L
            if abs(x) > HALF:
                continue
            for z, s, h in ((0.12, 1.02, 0.5), (1.35, 0.84, 2.6), (2.70, 1.00, 0.16), (2.84, 0.80, 0.12)):
                w.block((s, s, h), (x, HALF + 0.22, z), 0.035)
            if (i + at.seed) % 3 == 0:
                g.urn(w, (x, HALF + 0.22, 2.90), 1.4)
            else:
                gy.spire(w, (x, HALF + 0.22, 2.90), 0.50, 0.62, 4, 0, math.pi / 4)
            hull.box("walls", "STONE", (x, HALF + 0.22, -0.3), (0.90, 0.90, 3.2))
        # (nobody gets over it, though it does not look so high)
        hull.box("walls", "STONE", ((a + b) / 2, HALF + 0.55, -0.4), (b - a, 1.1, 9.0))
    # the gate: a house front of stone with a pointed way through, and a cross on it
    face = HALF - 0.10
    kit.wall(w, 5.4, 4.62, (u - 2.7, face, 0), None, 0.42, 1.10, g.arched(2.7, 2.4, 2.1, 2.28), bevel=0.028, rough=0.015)
    g.doorway(w, face, 2.4, 2.1, u, 2)
    g.tunnel(w, 2.44, 2.1, 2.30, 1.06, 0, (u, face + 0.02, 0), 0.0, 2)
    w.slab([(-2.82, 0), (2.82, 0), (2.82, 0.16), (0.0, 2.10), (-2.82, 0.16)], 1.06, 0.03, (u, face + 0.55, 4.60))
    for s in (-1, 1):
        a = math.atan2(2.10 - 0.16, 2.82)
        for k in range(5):
            q = np.array([s * (2.82 * (1 - (k + 0.5) / 5)), 0, 4.60 + 0.16 + (2.10 - 0.16) * (k + 0.5) / 5])
            w.block((math.hypot(2.82, 1.94) / 5 - 0.012, 1.30, 0.15), q + [u, face + 0.55, 0.05], 0.03, (0, s * a, 0), 0, 0.5)
        for z, wide, h in ((0.25, 0.95, 0.7), (1.75, 0.78, 3.2), (3.42, 0.90, 0.16)):               # a buttress to each side
            w.block((wide, wide * 1.5, h), (u + s * 3.02, face + 0.42, z), 0.035)
        gy.spire(w, (u + s * 3.02, face + 0.42, 3.50), 0.52, 1.5, 4, 0, math.pi / 4)
        hull.box("walls", "STONE", (u + s * 3.02, face + 0.42, -0.3), (0.86, 1.25, 4.0))
        hull.box("walls", "STONE", (u + s * 2.05, face + 0.55, -0.3), (1.60, 1.1, 9.0))
    g.cross(w, (u, face + 0.55, 6.62), 1.25, (0, 0, 0), 0, ring=True)
    hull.box("walls", "STONE", (u, face + 0.70, -0.3), (2.6, 0.8, 9.0))
    hull.box("walls", "STONE", (u, face + 0.2, 3.7), (2.6, 0.4, 5.0), under=True)
    hull.gate(u, face, 0.0, (0, -1))
    hull.box("steps", "STONE", (u, face + 0.05, -0.3), (2.6, 0.9, 0.32))
    w.block((2.44, 0.5, 0.2), (u, face + 0.15, -0.075), 0.02)
    ir, fires = at["iron coal wax wood"], []
    for s in (-1, 1):
        g.brazier(ir, (u + s * 2.75, face - 1.30, -0.02), 0, 1, fires)
        hull.post("iron", "METAL", (u + s * 2.75, face - 1.30, -0.1), 0.34, 1.12)
    light.fire(at, fires, 66.0, [0, 0, 0.42])


def beyond(m):
    """The hills all round, and on them what the next rooms are."""
    at = gy.hills(m["hill"], (0, 2 * math.pi), (420, 44))
    lone = np.random.default_rng(5)
    for i, (bearing, r, k, kinds) in enumerate(((28, 190, 1.0, (("arches", -9, 8, 13, 0), ("spire", 3.5, 2.6, 34, 1), ("gable", 10.5, 4.6, 15, 0), ("ruin", 18.5, 2.8, 17, 1))),
                                                (58, 300, 1.8, (("keep", -9, 3.2, 21, 0), ("hall", 2, 8.5, 13, 1), ("spire", 13.5, 2.4, 33, 0))),
                                                (-16, 235, 1.4, (("ruin", -11, 3.0, 19, 1), ("gable", -3.5, 4.8, 17, 0), ("spire", 4.5, 2.7, 37, 1), ("arches", 13, 7.5, 13, 0))),
                                                (-52, 330, 2.2, (("keep", -12, 3.4, 20, 0), ("keep", 0, 4.6, 13, 1), ("spire", 9, 2.5, 34, 0), ("arches", 19, 7, 12, 1))),
                                                (6, 430, 2.8, (("gable", -9, 4.5, 14, 0), ("spire", -1.5, 2.5, 36, 1), ("hall", 9.5, 8.0, 12, 0), ("ruin", 20, 2.6, 18, 1))),
                                                (96, 210, 1.2, (("ruin", -10, 3.2, 18, 0), ("spire", 0, 2.5, 33, 1), ("arches", 11, 7.5, 12, 0))),
                                                (138, 260, 1.6, (("keep", -6, 4.4, 17, 1), ("gable", 5, 4.6, 15, 0), ("spire", 13, 2.4, 32, 0))),
                                                (182, 230, 1.5, (("arches", -12, 7, 12, 0), ("hall", 2, 8, 13, 1), ("spire", 14, 2.6, 36, 0), ("ruin", 22, 3, 17, 1))),
                                                (226, 280, 1.8, (("spire", -8, 2.5, 34, 0), ("gable", 0, 4.6, 16, 1), ("keep", 11, 3.6, 21, 0))),
                                                (270, 215, 1.2, (("ruin", -9, 3, 18, 1), ("arches", 2, 7.5, 13, 0), ("spire", 13, 2.5, 35, 1))),
                                                (310, 300, 1.9, (("hall", -8, 8, 13, 0), ("spire", 5, 2.5, 35, 1), ("keep", 13, 3.4, 20, 0))))):
        p, b = Piece(60 + i), math.radians(bearing)
        gy.distant(p, 0, r, at(r * math.sin(b), r * math.cos(b)), k, kinds, lone)
        p.make(f"far {i}", [m["hill"], m["far window"]], turn=(0, 0, -b))
