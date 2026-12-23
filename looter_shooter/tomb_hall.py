"""The tomb one plays in: a crypt in the shape of a cross, 41 metres long, out of the pieces of tomb.py's picture.

Four arms of vaulted bays meet where the vault has fallen in and the moon shines on a sarcophagus. Between each two of them
lies a chamber with a door to either: the bone house, the chapel, the coffin maker's and the flooded crypt. So there is always
another way round. Each arm ends in a doorway, where a door of the game's can open, and the dead lie under slabs in the floor.

``build(m)`` makes it and gives back its lamps, its flames, the slabs and the plain shapes the game's rules know of it. Each arm
is built as if it led north (+y) and then turned; so is each chamber, as if it lay to the north-east.
"""
import math

import numpy as np

import graves as g
import kit
from hull import Hull, spin
from kit import Piece
from tomb import MOON

FIRE, CANDLE = (1.0, 0.51, 0.21), (1.0, 0.59, 0.29)             # paler than the picture's: here they light all there is to see, which was one brown
NAVE, AISLE, BAY, TOP = 3.0, 5.9, 4.2, 2.8                      # half the middle aisle, half an arm, a bay, the capitals
HIGH, LOW, ARCADE = 3.15, 1.55, 1.95                            # how much higher the vaults go, and the arches between the aisles
CHAMBERS = {0: "bone house", -90: "chapel", 180: "coffin maker's", 90: "flooded crypt"}          # by the arm on their left, as one stands in the middle
ARMS = (("north", 0, 3), ("east", -90, 3), ("south", 180, 4), ("west", 90, 3))      # which way it is turned, how many bays
HOLE = (0.45, -0.35, 1.75)
THICK, CELL, TOP2, HIGH2 = 1.5, 10.0 / 3, 2.25, 1.55            # the chambers: the walls before them, how wide their nine bays are, and how high
IN, OUT, DOOR = AISLE + THICK, AISLE + THICK + 3 * CELL, AISLE + 1.5 * BAY      # ... from where to where they are, and how far out along an arm their doors are
POOL = 0.42                                                     # how deep the water of the flooded crypt is
FALLEN = {"coffin maker's": (12.55, 12.15, 0.72), "flooded crypt": (15.55, 12.30, 0.85)}         # the two chambers whose vaults have a hole as well


class Place:
    """Where the pieces of one part go: made as if it led north, then turned."""

    def __init__(self, m, name, turn, seed):
        self.m, self.name, self.turn, self.seed, self.pieces = m, name, turn, seed, {}
        self.rng = np.random.default_rng(seed)

    def __getitem__(self, key):
        """The piece everything of these materials goes into; key: "stone", or several: "iron coal wax wood"."""
        if key not in self.pieces:
            self.pieces[key] = Piece(self.seed * 100 + len(self.pieces))
        return self.pieces[key]

    def spot(self, p):
        return spin(p, self.turn)

    def make(self):
        for key, p in self.pieces.items():
            if p.count:
                p.make(f"{self.name} {key}", [self.m[k] for k in key.split()], turn=(0, 0, math.radians(self.turn)))


class Lights:
    """The lamps and flames of all of it, each turned to where it is."""

    def __init__(self):
        self.lamps, self.flames, self.cold = [], [], []

    def candles(self, at, some, watts, up=0.16):
        """The flames of one bunch of candles, and one lamp for them."""
        if some:
            self.flames += [(at.spot(c), h, "candle") for c, h in some]
            q = np.mean([c for c, _ in some], 0)
            self.lamps.append((at.spot(q + [0, 0, up]), CANDLE, watts * 0.89))

    def moon(self, at, place, toward, watts, size):
        """Moonlight that comes in there: no flame, and only what is ahead of it is lit."""
        self.cold.append((at.spot(place), at.spot(kit.unit(np.asarray(toward, float))), float(watts), size))

    def fire(self, at, some, watts, off):
        for c, h in some:
            self.flames.append((at.spot(c), h, "fire"))
            self.lamps.append((at.spot(np.asarray(c) + off), FIRE, watts * 0.88))


def build(m, seed=21):
    hull, light, slabs = Hull(), Lights(), []
    shell(m, hull, seed)
    middle(m, hull, light, seed + 1)
    for k, (name, turn, bays) in enumerate(ARMS):
        hull.turn = turn
        at = Place(m, name, turn, seed + 10 + k)
        arm(at, hull, light, slabs, name, bays)
        at.make()
    for k, (turn, name) in enumerate(CHAMBERS.items()):
        hull.turn = turn
        at = Place(m, name, turn, seed + 20 + k)
        chamber(at, hull, light, name)
        {"bone house": bone_house, "chapel": chapel, "coffin maker's": coffin_maker, "flooded crypt": flooded}[name](at, hull, light, slabs)
        at.make()
    hull.turn = 0
    floor(m, hull, slabs)
    behind()
    return light, slabs, hull


# ---------------------------------------------------------------------------------------------------------------- the crypt

def rows(bays):
    """The lines across an arm, from the crossing outward."""
    return [AISLE + i * BAY for i in range(bays + 1)]


def shell(m, hull, seed):
    """Columns, arches and vaults of the crossing and the four arms."""
    st, v = Piece(seed + 1), Piece(seed + 2)
    square = [-AISLE, -NAVE, NAVE, AISLE]
    for i in range(3):                                                                          # the crossing: three bays by three
        for j in range(3):
            x0, x1, y0, y1 = square[i], square[i + 1], square[j], square[j + 1]
            side = i != 1 and j != 1
            g.bay(v, x0, x1, y0, y1, TOP, LOW if side else HIGH, 0, 1, 22 if i == j == 1 else 6, HOLE if i == j == 1 else None)
            lid(hull, x0, x1, y0, y1, TOP + (LOW if side else HIGH))
    for a in (-NAVE, NAVE):
        for p, q in (((-NAVE, a), (NAVE, a)), ((a, -NAVE), (a, NAVE))):
            g.across(st, p, q, TOP, HIGH, 0, 13)
        for b in (-1, 1):
            for p, q in (((b * NAVE, a), (b * AISLE, a)), ((a, b * NAVE), (a, b * AISLE))):
                g.across(st, p, q, TOP, 1.62, 0, 7)
                g.spandrel(v, p, q, TOP, 1.62, HIGH)
            g.column(st, (a, b * NAVE, 0), TOP, 0.36)
            hull.post("columns", "STONE", (a, b * NAVE, 0), 0.50, TOP - 0.2)
            hull.box("columns", "STONE", (a, b * NAVE, TOP - 0.2), (1.3, 1.3, 0.3), under=True)
    for _, turn, bays in ARMS:
        hull.turn = turn
        ys = rows(bays)
        flip = lambda x, y: spin((x, y), turn)
        for y in ys[:-1]:
            for p, q, rise, stones in (((-NAVE, y), (NAVE, y), HIGH, 13), ((NAVE, y), (AISLE, y), LOW - 0.1, 7), ((-AISLE, y), (-NAVE, y), LOW - 0.1, 7)):
                g.across(st, flip(*p), flip(*q), TOP, rise, 0, stones)
            for s in (-1, 1):
                g.column(st, (*flip(s * NAVE, y), 0), TOP, 0.27)
                hull.post("columns", "STONE", (s * NAVE, y, 0), 0.38, TOP - 0.2)
                hull.box("columns", "STONE", (s * NAVE, y, TOP - 0.2), (1.0, 1.0, 0.26), under=True)
                g.shaft(st, (*flip(s * (AISLE - 0.06), y), 0), TOP, 0.14)
        for s in (-1, 1):
            g.shaft(st, (*flip(s * NAVE, ys[-1] - 0.06), 0), TOP, 0.18)
            g.shaft(st, (*flip(s * (AISLE - 0.08), ys[-1] - 0.08), 0), TOP, 0.14)
        for a, b in zip(ys[:-1], ys[1:]):
            for x0, x1, rise, n in ((-NAVE, NAVE, HIGH, 9), (NAVE, AISLE, LOW, 6), (-AISLE, -NAVE, LOW, 6)):
                p, q = flip(x0, a), flip(x1, b)
                g.bay(v, min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1]), TOP, rise, 0, 1, n)
                lid(hull, x0, x1, a, b, TOP + rise)
            for s in (-1, 1):
                g.across(st, flip(s * NAVE, a), flip(s * NAVE, b), TOP, ARCADE, 0, 9)
                g.spandrel(v, flip(s * NAVE, a), flip(s * NAVE, b), TOP, ARCADE, HIGH)
    hull.turn = 0
    v.make("vault", [m["vault"], m["stone"]])
    st.make("columns", [m["stone"]])


def lid(hull, x0, x1, y0, y1, z):
    """What stops a head or a shot under a vault: a flat piece in its middle, and four that lean down from it."""
    a, b = (x1 - x0) * 0.22, (y1 - y0) * 0.22
    V = [(x0, y0, TOP + 0.35), (x1, y0, TOP + 0.35), (x1, y1, TOP + 0.35), (x0, y1, TOP + 0.35), (x0 + a, y0 + b, z - 0.12), (x1 - a, y0 + b, z - 0.12), (x1 - a, y1 - b, z - 0.12), (x0 + a, y1 - b, z - 0.12)]
    hull.mesh("vault", "STONE", V, [(7, 6, 5, 4), (4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3)])


def middle(m, hull, light, seed):
    """Under the hole: the sarcophagus on its steps, the fallen vault about it, roots that hang in."""
    at = Place(m, "crossing", 0, seed)
    sa = at["carved"]
    top = g.steps(sa, (0, 0, 0), (3.5, 2.3), 3, 0.36, 0.15)
    for i in range(3):
        k = 2 * 0.36 * (2 - i)
        hull.box("steps", "STONE", (0, 0, 0.15 * i), (3.5 + k, 2.3 + k, 0.15))
    g.sarcophagus(sa, (0.05, 0.0, top), math.pi / 2, lid=(0.30, 0.16, 0.20))
    hull.box("sarcophagus", "STONE", (0.05, 0, top), (2.42, 1.16, 1.02))
    hull.box("sarcophagus", "STONE", (-0.10, -0.30, top + 1.02), (2.35, 1.05, 0.14), 0.20)
    g.shrouded(at["linen"], (0.05, 0.0, top + 0.42), (0, 0, 0), 1.0, seed=1)
    r = at["rubble"]
    for x, y, wide, n, big, high in ((2.45, 1.85, 1.15, 56, 0.52, 0.34), (-2.35, -1.75, 0.95, 34, 0.40, 0.24), (1.3, -2.25, 0.7, 18, 0.30, 0.15)):
        g.rubble(r, (x, y, 0), wide, n, (0.05, big), heap=high)
        hull.heap("rubble", "STONE", (x, y), wide * 0.72, high + 0.10, seed=n)
    g.rubble(r, (0.4, -0.5, top - 0.02), 0.9, 12, (0.04, 0.12), heap=0.0)
    for i in range(46):
        a = at.rng.uniform(0, 6.283)
        q = at.rng.uniform(2.6, 5.4)
        g.rubble(r, (math.cos(a) * q, math.sin(a) * q, 0), 0.25, 2, (0.02, 0.09), heap=0)
    ro = at["bark"]
    for a in np.linspace(0, 2 * np.pi, 14)[:-1]:
        c = np.array([HOLE[0] + math.cos(a) * HOLE[2], HOLE[1] + math.sin(a) * HOLE[2], TOP + HIGH - 0.10 - 0.35 * abs(math.cos(a))])
        g.root(ro, c, (-math.cos(a) * 0.5, -math.sin(a) * 0.5, -1.0), at.rng.uniform(0.7, 2.4), at.rng.uniform(0.018, 0.045), 0, 1.0, 0.55, 2)
    for x, y, n, spread, watts in ((-1.45, -1.32, 9, 0.20, 24), (1.55, -1.30, 7, 0.16, 20), (-1.50, 1.32, 7, 0.17, 20), (1.05, 1.36, 5, 0.12, 14)):
        f = []
        g.candles(at["wax"], (x, y, top - 0.15), n, spread, 0, f)
        light.candles(at, f, watts)
    g.skull(at["bone"], (0.75, -1.40, top - 0.06), (0.0, 0.1, 0.4))
    at.make()


def arm(at, hull, light, slabs, name, bays):
    """One arm: its side walls with the dead in them and the doors of the chambers, the end wall, and what stands about."""
    ys, end = rows(bays), AISLE + bays * BAY
    w, rng, high = at["stone"], at.rng, TOP + 1.72
    places = []
    for s in (-1, 1):
        for i in range(bays):
            y0, y1 = ys[i], ys[i + 1]
            if i == 1:                                                                          # the way into a chamber
                turn = (0, 0, -s * math.pi / 2)
                kit.wall(w, BAY, high, (s * AISLE, y1 if s > 0 else y0, 0), turn, 0.42, 0.35, g.arched(BAY / 2, 1.9, 1.62, 1.80), bevel=0.022)
                door(at, s * AISLE, DOOR, -s * 90, 1.9, 1.62)
                g.tunnel(w, 1.94, 1.62, 1.82, THICK + 0.04, 0, (s * (AISLE - 0.02), DOOR, 0), turn[2])
                for k in (-1, 1):
                    hull.box("walls", "STONE", (s * (AISLE + THICK / 2), DOOR + k * (0.95 + 0.6), 0), (THICK, 1.2, high))
                hull.box("walls", "STONE", (s * (AISLE + THICK / 2), DOOR, 2.95), (THICK, 1.9, high - 2.95), under=True)
            else:
                places += g.niches(w, s * AISLE, y0, y1, -s, high)
        # (in the rules the wall is flat: nobody gets into a niche)
        hull.box("walls", "STONE", (s * (AISLE + 0.4), (ys[0] + ys[1]) / 2 - 0.4, 0), (0.8, BAY + 0.8, high))
        hull.box("walls", "STONE", (s * (AISLE + 0.4), (ys[2] + end) / 2, 0), (0.8, end - ys[2], high))
        for y in ys[1:-1]:
            hull.box("columns", "STONE", (s * (AISLE - 0.05), y, 0), (0.42, 0.42, TOP))
    dead(at, light, places, end)
    # the end wall with the doorway in it, and a floor and walls for the short passage behind
    kit.wall(w, AISLE * 2, 6.3, (-AISLE, end, 0), None, 0.42, 0.4, g.arched(AISLE, 2.4, 2.1, 2.28))
    g.doorway(w, end, 2.4, 2.1)
    g.tunnel(w, 2.44, 2.1, 2.30, 0.62, 0, (0, end - 0.02, 0), 0.0, 2)
    for s in (-1, 1):
        hull.box("walls", "STONE", (s * (AISLE + 1.2) / 2 + s * 0.6, end + 0.25, 0), (AISLE - 0.0, 0.5, 6.0))
    hull.box("walls", "STONE", (0, end + 0.45, 0), (3.0, 0.3, 6.0))
    hull.box("walls", "STONE", (0, end + 0.25, 3.6), (3.0, 0.5, 2.4), under=True)
    hull.gate(0, end - 0.10, 0, (0, -1))
    # fires by the door, torches down the aisles
    ir, fires = at["iron coal wax wood"], []
    for s in (-1, 1):
        g.brazier(ir, (s * 1.95, end - 1.15, 0), 0, 1, fires)
        hull.post("iron", "METAL", (s * 1.95, end - 1.15, 0), 0.34, 1.05)
    light.fire(at, fires, 62.0, [0, 0, 0.42])
    for i in range(1, bays):
        for s in (-1, 1):
            if (i + (s > 0)) % 2 == 0 or bays - i == 1:
                f = []
                g.torch(ir, (s * (AISLE - 0.22), ys[i], 1.86), (-s, 0), 0, 3, f)
                light.fire(at, f, 22.0, [-s * 0.05, 0, 0.16])
    # candles at the foot of columns
    for i in range(bays):
        s = 1 if (i + at.seed) % 2 else -1
        f = []
        g.candles(at["wax"], (s * (NAVE - 0.56), ys[i] + rng.uniform(-0.1, 0.1), 0), int(rng.integers(6, 10)), 0.19, 0, f)
        light.candles(at, f, 10.0)
    {"north": mourners, "east": rooted, "south": entrance, "west": tombs}[name](at, hull, light, bays)
    # those who come up through the floor
    for i in range(bays):
        for s in (-1, 1):
            if i != 1:
                slab(at, hull, slabs, s * (NAVE + AISLE) / 2 + s * 0.05, (ys[i] + ys[i + 1]) / 2, rng.normal(0, 0.03))
        if i < bays - 1:
            slab(at, hull, slabs, 1.25 if i % 2 else -1.25, (ys[i] + ys[i + 1]) / 2 + rng.uniform(-0.3, 0.3), rng.normal(0, 0.03))


def door(at, x, y, face, wide, spring):
    """A small pointed doorway in a side wall at (x, y), looking ``face`` degrees round from -y."""
    p = Piece(at.seed * 7 + int(face) % 11)
    g.doorway(p, 0, wide, spring, 0, 2)
    p.make(f"{at.name} door", [at.m["stone"]], tuple(at.spot((x, y, 0))), (0, 0, math.radians(face + at.turn)))


def slab(at, hull, slabs, x, y, turn, size=1.0):
    """One of the dead lies here: a slab, the hole under it, and the place itself for the game."""
    slabs.append((at.spot((x, y, 0)), math.radians(at.turn) + turn, size))
    hull.spot("graves", x, y, 0, (math.sin(-turn), -math.cos(turn)), 0)


def dead(at, light, places, end):
    """Who and what lies in the niches of the side walls, and here and there a candle for them."""
    rng = at.rng
    for k, (x, y, z, top) in enumerate(places):
        s = 1 if x > 0 else -1
        x -= 0.12 * s
        kind = rng.choice(["linen", "skulls", "coffin", "urns", "bones"], p=[0.36, 0.20, 0.18, 0.14, 0.12])
        if kind == "linen":
            g.shrouded(at["linen"], (x, y, z), (rng.normal(0, 0.04), 0, math.pi / 2 * (1 if rng.random() < 0.5 else -1) + rng.normal(0, 0.04)), rng.uniform(0.94, 1.02), seed=int(k % 3), faces=1500)
        elif kind == "skulls":
            for row in range(3 if z < 1 else 2):
                n = 8 - row
                for j in range(n):
                    if rng.random() > 0.10 + 0.12 * row:
                        g.skull(at["bone"], (x - s * (0.22 - 0.03 * row) + rng.normal(0, 0.015), y + (j - (n - 1) / 2) * 0.185 + rng.normal(0, 0.012), z + 0.085 + 0.155 * row),
                                (rng.normal(0, 0.12), rng.normal(0, 0.12), -s * math.pi / 2 + rng.normal(0, 0.28)), rng.uniform(0.92, 1.05), 0, 420, False, fine=0.6)
        elif kind == "coffin":
            g.coffin(at["wood iron"], (x + 0.05 * s, y, z), (0, 0, rng.normal(0, 0.05) + (math.pi if rng.random() < 0.5 else 0)), 0.93, broken=rng.random() < 0.4)
        elif kind == "urns":
            for j in range(4):
                g.urn(at["clay"], (x - s * rng.uniform(0, 0.25), y - 0.66 + j * 0.44 + rng.normal(0, 0.04), z), rng.uniform(0.8, 1.15))
        else:
            g.bones(at["bone"], (x - s * 0.1, y, z), 0.7, 14)
            g.skull(at["bone"], (x - s * 0.15, y + rng.uniform(-0.5, 0.5), z + 0.09), (0.15, 0.2, -s * math.pi / 2 + rng.normal(0, 0.5)), 1.0, 0, 700, True, fine=0.55)
        if rng.random() < 0.38:
            f = []
            g.candles(at["wax"], (x - s * 0.42, y + rng.choice([-0.75, 0.75]), z + 0.02), 3, 0.06, 0, f, (0.04, 0.12))
            light.candles(at, f, 5.0, 0.12)


# ---------------------------------------------------------------------------------------------------- what makes each arm its own

def entrance(at, hull, light, bays):
    """The south arm, the longest: hoops of candles down its middle, urns, a coffin nobody has carried on."""
    hoops(at, light, (AISLE + 0.9 * BAY, AISLE + 2.9 * BAY))
    for x, y, s in ((-3.9, 20.9, 1.25), (-4.35, 21.25, 1.0), (3.6, 12.9 - 5.6, 1.1), (4.9, 21.4, 1.3), (4.45, 21.0, 0.9)):
        g.urn(at["clay"], (x, y, 0), s)
        hull.post("urns", "STONE", (x, y, 0), 0.17 * s, 0.5 * s, 6)
    g.urn(at["clay"], (-3.7, 20.2, 0.17), 1.1, turn=(1.5, 0.2, 0.7))
    lying(at, hull, -1.35, 14.6, 0.35)
    litter(at, 18)


def mourners(at, hull, light, bays):
    """The north arm: stone figures under hoods, a bowl of candles in their hands, one before each second column."""
    for x, y, t in ((-NAVE - 0.95, AISLE + BAY, 0.95), (NAVE + 0.95, AISLE + BAY, -0.95), (-NAVE - 0.95, AISLE + 2 * BAY, 0.95), (NAVE + 0.95, AISLE + 2 * BAY, -0.95)):
        f = []
        g.mourner(at["carved"], (x, y, 0), -t, 1.0, 0, flames=f, wax=at["wax"])
        light.candles(at, f, 6.0, 0.16)
        hull.box("statues", "STONE", (x, y, 0), (0.92, 0.92, 0.40), -t)
        hull.post("statues", "STONE", (x, y, 0.40), 0.36, 1.75)
    hoops(at, light, (AISLE + 1.95 * BAY,))
    litter(at, 10)


def rooted(at, hull, light, bays):
    """The east arm: a tree above has sent its roots through, stones have come down, a coffin stands broken against a column."""
    ro, rng = at["bark"], at.rng
    for y0, s, long in ((7.2, 1, 4.4), (8.4, 1, 3.8), (15.6, 1, 4.6), (16.9, 1, 3.6), (7.6, -1, 3.6), (15.2, -1, 4.0)):
        g.root(ro, (s * (AISLE - 0.03), y0, TOP + 1.4), (0, 0.25, -1), long, 0.055, 0, 0.9, 0.75, 3, lambda q, s=s: np.array([s * (AISLE - 0.02), q[1], max(q[2], 0.02)]))
    for x, y in ((0.6, 9.4), (-0.8, 13.0), (1.2, 16.2), (3.9, 8.9), (4.6, 15.8)):
        rise = HIGH if abs(x) < NAVE else LOW
        g.root(ro, (x, y, TOP + rise - 0.05), (rng.normal(0, 0.2), rng.normal(0, 0.2), -1), rng.uniform(1.1, 2.2), rng.uniform(0.02, 0.04), 0, 0.9, 0.5, 2)
    for x, y, wide, n, big, high in ((4.35, 9.1, 1.1, 34, 0.42, 0.24), (-1.9, 15.4, 0.8, 22, 0.34, 0.16), (-4.7, 7.4, 0.8, 18, 0.3, 0.12)):
        g.rubble(at["rubble"], (x, y, 0), wide, n, (0.05, big), heap=high)
        hull.heap("rubble", "STONE", (x, y), wide * 0.7, high + 0.08, seed=n)
    g.coffin(at["wood iron"], (NAVE + 0.62, AISLE + 2 * BAY + 0.62, 0.86), (1.26, 0, math.pi * 0.75), 1.0, lid=False)
    hull.box("coffins", "WOOD", (NAVE + 0.75, AISLE + 2 * BAY + 0.75, 0), (0.75, 0.75, 1.75), math.pi / 4)
    hoops(at, light, (AISLE + 1.05 * BAY,))
    litter(at, 22)


def tombs(at, hull, light, bays):
    """The west arm: the tombs of a family between its columns, high enough to hide behind, low enough to climb."""
    for s, i in ((-1, 0), (1, 0), (-1, 2), (1, 2)):
        x, y = s * NAVE, AISLE + (i + 0.5) * BAY
        lean = (0.0, 0.0, 0.0) if (s + i) % 3 else (0.16 * s, 0.05, 0.10)
        g.sarcophagus(at["carved"], (x, y, 0), 0.0 if s > 0 else math.pi, (0.98, 2.25, 0.92), lean)
        hull.box("tombs", "STONE", (x, y, 0), (1.16, 2.42, 0.93))
        hull.box("tombs", "STONE", (x + lean[0], y + lean[1], 0.93), (1.02, 2.30, 0.17), lean[2])
        f = []
        g.candles(at["wax"], (x - s * 0.20, y + 0.72, 1.05), 5, 0.10, 0, f, (0.05, 0.18))
        light.candles(at, f, 12.0)
    hoops(at, light, (AISLE + 1.95 * BAY,))
    litter(at, 10)


def hoops(at, light, ys):
    for y in ys:
        f = []
        g.ring_of_candles(at["iron coal wax wood"], (0.05, y, 3.55), TOP + HIGH - 0.06, 0.72, 10, 0, 2, f)
        light.candles(at, f, 30.0, -0.50)                                                       # (under the hoop: its shadow goes up, not down the columns)


def lying(at, hull, x, y, turn):
    """A closed coffin on the floor: something to climb and to crouch behind."""
    g.coffin(at["wood iron"], (x, y, 0), (0, 0, turn), 1.0)
    hull.box("coffins", "WOOD", (x, y, 0), (0.62, 1.88, 0.42), turn)


def litter(at, n):
    """Small stones, and a few bones, on the floor of an arm."""
    rng = at.rng
    for _ in range(n):
        g.rubble(at["rubble"], (rng.uniform(-5.4, 5.4), rng.uniform(6.2, 17.5), 0), 0.28, 2, (0.02, 0.09), heap=0)
    for _ in range(2):
        x, y = rng.uniform(-4.8, 4.8), rng.uniform(7, 17)
        g.bones(at["bone"], (x, y, 0), 0.7, 10)
        g.skull(at["bone"], (x + 0.25, y - 0.2, 0.088), (0.08, 0.12, rng.uniform(0, 6.28)))


# ------------------------------------------------------------------------------------------------------------- the chambers

def chamber(at, hull, light, name):
    """A square hall with four columns, to the north-east: a door from the north arm in its west wall, one from the east arm in its south wall."""
    st, v, w, high = at["stone"], Piece(at.seed + 50), at["stone"], TOP2 + HIGH2 + 0.25
    c = [IN + i * CELL for i in range(4)]
    hole = FALLEN.get(name)
    for i in range(3):
        for j in range(3):
            here = hole is not None and c[i] < hole[0] < c[i + 1] and c[j] < hole[1] < c[j + 1]
            g.bay(v, c[i], c[i + 1], c[j], c[j + 1], TOP2, HIGH2, 0, 1, 14 if here else 6, hole if here else None)
    if hole is not None:                                                                        # the moon through it, and what hangs in it
        x, y, wide = hole
        light.moon(at, (x + 0.25, y - 0.1, TOP2 + HIGH2 + 0.55), (-0.22, 0.10, -1), 95.0, 0.5)
        for a in np.linspace(0, 2 * np.pi, 9)[:-1]:
            g.root(at["bark"], (x + math.cos(a) * wide, y + math.sin(a) * wide, TOP2 + HIGH2 - 0.16), (-math.cos(a) * 0.4, -math.sin(a) * 0.4, -1), at.rng.uniform(0.4, 1.3), at.rng.uniform(0.012, 0.03), 0, 1.0, 0.55, 2)
    hull.mesh("vault", "STONE", [(IN, IN, TOP2 + 1.30), (IN, OUT, TOP2 + 1.30), (OUT, OUT, TOP2 + 1.30), (OUT, IN, TOP2 + 1.30)], [(0, 1, 2, 3)])
    for a in c[1:3]:
        for b in c[1:3]:
            g.column(st, (a, b, 0), TOP2, 0.215)
            hull.post("columns", "STONE", (a, b, 0), 0.31, TOP2 - 0.15)
            hull.box("columns", "STONE", (a, b, TOP2 - 0.15), (0.8, 0.8, 0.25), under=True)
        for p, q in zip(c[:-1], c[1:]):
            g.across(st, (a, p), (a, q), TOP2, 1.42, 0, 9, SMALL)
            g.across(st, (p, a), (q, a), TOP2, 1.42, 0, 9, SMALL)
        for x, y in ((IN + 0.05, a), (OUT - 0.05, a), (a, IN + 0.05), (a, OUT - 0.05)):
            g.shaft(st, (x, y, 0), TOP2, 0.115)
            hull.box("columns", "STONE", (x, y, 0), (0.34, 0.34, TOP2))
    span, gap = OUT - IN, DOOR - IN
    kit.wall(w, span, high, (IN, IN, 0), (0, 0, math.pi / 2), 0.42, 0.35, g.arched(gap, 1.9, 1.62, 1.80), bevel=0.022)
    kit.wall(w, span, high, (OUT, IN, 0), (0, 0, math.pi), 0.42, 0.35, g.arched(span - gap, 1.9, 1.62, 1.80), bevel=0.022)
    kit.wall(w, span, high, (OUT, OUT, 0), (0, 0, -math.pi / 2), 0.42, 0.35, bevel=0.022)
    kit.wall(w, span, high, (IN, OUT, 0), None, 0.42, 0.35, bevel=0.022)
    door(at, IN, DOOR, 90, 1.9, 1.62)
    door(at, DOOR, IN, 180, 1.9, 1.62)
    v.make(f"{name} vault", [at.m["vault"], at.m["stone"]], turn=(0, 0, math.radians(at.turn)))
    # the walls, for the rules: each side of the two doors (the passages are the arms' own), and the two outer ones whole
    for a, b in ((IN, DOOR - 0.95), (DOOR + 0.95, OUT)):
        hull.box("walls", "STONE", (IN - 0.25, (a + b) / 2, 0), (0.5, b - a, high))
        hull.box("walls", "STONE", ((a + b) / 2, IN - 0.25, 0), (b - a, 0.5, high))
    hull.box("walls", "STONE", (OUT + 0.25, (IN + OUT) / 2, 0), (0.5, span + 1.0, high))
    hull.box("walls", "STONE", ((IN + OUT) / 2, OUT + 0.25, 0), (span + 1.0, 0.5, high))


SMALL = [(x * 0.62, y * 0.62) for x, y in g.ARCH]
_C = (IN + OUT) / 2


def bone_house(at, hull, light, slabs):
    """Its two outer walls are built of bones; skulls lie heaped round a cross in the middle."""
    bn, rng = at["bone"], at.rng
    posts = [CELL, 2 * CELL]
    gaps = [(p - 0.24, p + 0.24) for p in posts]
    for start, turn in (((IN, OUT - 0.02, 0), 0.0), ((OUT - 0.02, OUT, 0), -math.pi / 2)):
        ledge = g.bone_wall(bn, OUT - IN, np.array(start) - (np.array([0, 0.26, 0]) @ kit.rot(0, 0, turn).T), turn, 2.12, 0, gaps=gaps)
    hull.box("bones", "STONE", (_C, OUT - 0.16, 0), (OUT - IN, 0.32, 2.15))
    hull.box("bones", "STONE", (OUT - 0.16, _C, 0), (0.32, OUT - IN, 2.15))
    for x, y in ((IN + 0.55 * CELL, OUT - 0.18), (IN + 1.5 * CELL, OUT - 0.18), (OUT - 0.18, IN + 0.5 * CELL), (OUT - 0.18, IN + 1.45 * CELL), (OUT - 0.30, OUT - 0.30)):
        f = []
        g.candles(at["wax"], (x, y, ledge - 0.02), 6, 0.10, 0, f, (0.06, 0.20))
        light.candles(at, f, 12.0)
    # the heap in the middle: a cross that stands in skulls
    g.cross(at["carved"], (_C, _C, 0.35), 1.75, (0, 0, 0.12), 0)
    for ring, z in ((0.78, 0.0), (0.62, 0.13), (0.46, 0.26), (0.32, 0.38)):
        n = int(2 * math.pi * ring / 0.175)
        for k in range(n):
            a = 2 * math.pi * k / n + z * 9
            g.skull(bn, (_C + math.cos(a) * ring, _C + math.sin(a) * ring, z + 0.085), (rng.normal(0, 0.15), rng.normal(0, 0.15), a + math.pi / 2 + rng.normal(0, 0.3)), rng.uniform(0.94, 1.06), 0, 420, False, fine=0.6)
    hull.post("bones", "STONE", (_C, _C, 0), 0.80, 0.42)
    hull.box("bones", "STONE", (_C, _C, 0.42), (0.6, 0.45, 1.5), 0.12)
    f = []
    g.ring_of_candles(at["iron coal wax wood"], (IN + 0.5 * CELL, IN + 2.45 * CELL, 2.55), TOP2 + HIGH2 - 0.05, 0.55, 8, 0, 2, f)
    light.candles(at, f, 34.0, -0.45)
    for t, n in ((0.7, 5), (2.9, 4), (4.8, 5)):                                                  # somebody still lights candles to them
        f = []
        g.candles(at["wax"], (_C + math.cos(t) * 1.02, _C + math.sin(t) * 1.02, 0), n, 0.13, 0, f, (0.08, 0.26))
        light.candles(at, f, 9.0)
    for x, y in ((IN + 1.0, IN + 1.0), (OUT - 1.5, IN + 1.3)):
        g.bones(bn, (x, y, 0), 0.8, 14)
        g.skull(bn, (x + 0.3, y + 0.2, 0.088), (0.1, 0.1, 2.0))
    slab(at, hull, slabs, IN + 0.55 * CELL, IN + 0.55 * CELL, 0.6)
    slab(at, hull, slabs, IN + 2.42 * CELL, IN + 1.5 * CELL, 0.05)


def chapel(at, hull, light, slabs):
    """An altar under a hundred candles, with two of the hooded figures beside it."""
    ca = at["carved"]
    y = OUT - 1.15
    top = g.steps(ca, (_C, y, 0), (3.0, 1.5), 2, 0.34, 0.16)
    for i in range(2):
        k = 2 * 0.34 * (1 - i)
        hull.box("steps", "STONE", (_C, y, 0.16 * i), (3.0 + k, 1.5 + k, 0.16))
    ca.block((2.0, 0.78, 0.86), (_C, y + 0.12, top + 0.43), 0.03, mat=0)
    ca.block((2.24, 0.96, 0.13), (_C, y + 0.12, top + 0.92), 0.03, mat=0)
    ca.block((2.16, 0.90, 0.12), (_C, y + 0.12, top + 0.06), 0.03, mat=0)
    for k in range(5):                                                                          # blind arches on its front
        x = _C - 0.80 + k * 0.40
        q = kit.pointed(0.32, 0.27, 7)
        path = [(x - 0.16, top + 0.14)] + [(x - 0.16 + a, top + 0.50 + b) for a, b in q] + [(x + 0.16, top + 0.14)]
        ca.rib([(-0.022, 0.02), (-0.022, -0.02), (0.022, -0.02), (0.022, 0.02)], [(a, y - 0.275, b) for a, b in path], 0, up=(0, 1, 0))
    hull.box("altar", "STONE", (_C, y + 0.12, top), (2.24, 0.96, 0.99))
    g.cross(ca, (_C, y + 0.28, top + 0.92), 1.35, (0, 0, 0), 0)
    for k, (x, wide, n) in enumerate(((-0.78, 0.17, 12), (0.80, 0.17, 12), (-0.36, 0.10, 6), (0.40, 0.10, 6))):
        f = []
        g.candles(at["wax"], (_C + x, y + 0.02, top + 0.985), n, wide, 0, f, (0.06, 0.30))
        light.candles(at, f, 24.0 if k < 2 else 12.0)
    for s in (-1, 1):
        f = []
        g.candles(at["wax"], (_C + s * 1.32, y - 0.55, top), 9, 0.20, 0, f)
        light.candles(at, f, 16.0)
        f = []
        x = _C + s * 2.95
        g.mourner(ca, (x, OUT - 0.95, 0), 0.25 * s, 1.0, 0, flames=f, wax=at["wax"])
        light.candles(at, f, 6.0, 0.16)
        hull.box("statues", "STONE", (x, OUT - 0.95, 0), (0.92, 0.92, 0.40), 0.25 * s)
        hull.post("statues", "STONE", (x, OUT - 0.95, 0.40), 0.36, 1.75)
    for k, (x, yy, t) in enumerate(((-1.35, IN + 2.2, 0.03), (1.35, IN + 2.35, -0.05), (-1.4, IN + 4.7, -0.02), (1.38, IN + 4.6, 0.10))):          # what is left of its benches
        bench(at, hull, _C + x, yy, t)
    f = []
    g.ring_of_candles(at["iron coal wax wood"], (_C, _C, 2.70), TOP2 + HIGH2 - 0.05, 0.62, 10, 0, 2, f)
    light.candles(at, f, 26.0, -0.45)
    slab(at, hull, slabs, IN + 0.55 * CELL, OUT - 1.6, 0.0)
    slab(at, hull, slabs, OUT - 0.5 * CELL, IN + 0.55 * CELL, 0.08)


def bench(at, hull, x, y, turn):
    """A plain bench of planks, facing +y."""
    p, R = at["wood iron"], kit.rot(0, 0, turn)
    put = lambda s, c: p.block(s, np.array(c, float) @ R.T + [x, y, 0], 0.008, R, 0)
    put((1.75, 0.30, 0.045), (0, 0, 0.43))
    put((1.75, 0.035, 0.16), (0, -0.17, 0.78))
    for s in (-1, 1):
        put((0.05, 0.30, 0.42), (s * 0.78, 0, 0.21))
        put((0.05, 0.05, 0.50), (s * 0.78, -0.165, 0.62))
    hull.box("benches", "WOOD", (x, y, 0), (1.75, 0.34, 0.46), turn)


def coffin_maker(at, hull, light, slabs):
    """Coffins stacked and standing, one on trestles half done, planks, a lantern on the lid."""
    wd, rng = at["wood iron"], at.rng
    y = OUT - 0.75
    for k, (x, z, t) in enumerate(((IN + 1.15, 0.0, 0.02), (IN + 1.12, 0.47, -0.04), (IN + 1.95, 0.0, -0.03), (IN + 1.52, 0.94, 0.05), (IN + 1.93, 0.47, 0.03))):     # a stack of five
        g.coffin(wd, (x, OUT - 1.25, z), (0, 0, t + (math.pi if k % 2 else 0)), 1.0)
    hull.box("coffins", "WOOD", (IN + 1.53, OUT - 1.25, 0), (1.50, 1.95, 0.90))
    hull.box("coffins", "WOOD", (IN + 1.52, OUT - 1.25, 0.90), (0.68, 1.9, 0.46))
    for k, x in enumerate((OUT - 0.55, OUT - 0.55, OUT - 0.55)):                                   # three that stand against the wall
        yy = OUT - 1.2 - k * 0.92
        g.coffin(wd, (x + 0.12, yy, 0.93), (1.42, 0, -math.pi / 2 + rng.normal(0, 0.05)), 0.97, lid=k != 1)
        hull.box("coffins", "WOOD", (x + 0.15, yy, 0), (0.62, 0.72, 1.86))
    x, yy = _C + 0.05, _C + 0.1                                                                     # the one he was at
    for s in (-1, 1):
        for a in (-1, 1):
            wd.block((0.07, 0.07, 0.78), (x + a * 0.33, yy + s * 0.62, 0.37), 0.008, (s * 0.10, a * 0.22, 0), 0)
        wd.block((0.95, 0.10, 0.08), (x, yy + s * 0.62, 0.76), 0.008, None, 0)
    g.coffin(wd, (x, yy, 0.80), (0, 0, 0.04), 1.0, lid=False)
    hull.box("coffins", "WOOD", (x, yy, 0), (0.75, 1.95, 1.18))
    for k in range(9):                                                                          # planks along the wall, and more of them on the floor
        wd.block((0.20, 2.3 + rng.uniform(-0.3, 0.3), 0.035), (OUT - 0.62 - (k % 3) * 0.22, IN + 1.75 + rng.normal(0, 0.06), 0.03 + 0.045 * (k // 3) + (0.5 if k > 8 else 0)), 0.005, (0, 0, rng.normal(0, 0.02)), 0)
    hull.box("planks", "WOOD", (OUT - 0.84, IN + 1.75, 0), (0.72, 2.4, 0.15))
    for k in range(5):
        wd.block((0.18, 0.035, 2.5), (IN + 0.75 + k * 0.23, IN + 0.24 + rng.uniform(0, 0.05), 1.24), 0.005, (0.13, rng.normal(0, 0.03), 0), 0)
    hull.box("planks", "WOOD", (IN + 1.2, IN + 0.2, 0), (1.15, 0.34, 2.4))
    from graveyard import lamp_house
    ir = at["iron glass wax"]
    for c, watts in (((x + 0.62, yy - 0.10, 0.82), 58.0), ((IN + 1.52, OUT - 1.0, 1.42), 50.0), ((OUT - 0.85, IN + 3.3, 0.045), 44.0)):
        f = []
        if c[2] == 0.82:
            wd.block((0.34, 0.30, 0.80), (c[0] + 0.05, c[1], 0.40), 0.012, None, 0)
            hull.box("planks", "WOOD", (c[0] + 0.05, c[1], 0), (0.34, 0.30, 0.8))
        q = lamp_house(ir, (c[0], c[1], c[2] + 0.02), f)
        ir.tube([np.array(c) + [math.cos(t) * 0.085, 0, 0.19 + math.sin(t) * 0.11] for t in np.linspace(0, math.pi, 9)], 0.004, 5, 0)
        light.flames += [(at.spot(p), h, "candle") for p, h in f]
        light.lamps.append((at.spot(q), FIRE, watts * 0.88))
    for x, yy in ((IN + 0.7, _C + 0.9), (OUT - 1.4, OUT - 4.4)):
        g.urn(at["clay"], (x, yy, 0), 1.1)
        hull.post("urns", "STONE", (x, yy, 0), 0.18, 0.5, 6)
    slab(at, hull, slabs, IN + 0.55 * CELL, IN + 1.45 * CELL, 0.0)
    slab(at, hull, slabs, OUT - 1.5 * CELL, IN + 0.6 * CELL, 1.5)


def flooded(at, hull, light, slabs):
    """The floor has sunk and water stands on it, black, with the fires in it."""
    st, rng = at["rubble"], at.rng
    a, b = IN + 0.85, OUT - 0.85
    for s, (x0, x1, y0, y1) in enumerate(((a, b, b, b + 0.5), (a, b, a - 0.5, a), (a - 0.5, a, a - 0.5, b + 0.5), (b, b + 0.5, a - 0.5, b + 0.5))):      # the rim, a step lower than the floor
        long = max(x1 - x0, y1 - y0)
        n = int(long / 0.9)
        for k in range(n):
            t0, t1 = k / n, (k + 1) / n
            out = 0.12 * (1 if s in (0, 3) else -1)                                                # (they go on under the floor's edge)
            c = ((x0 + (x1 - x0) * (t0 + t1) / 2, (y0 + y1) / 2 + out) if s < 2 else ((x0 + x1) / 2 + out, y0 + (y1 - y0) * (t0 + t1) / 2))
            size = (long / n - 0.012, 0.74, 0.30) if s < 2 else (0.74, long / n - 0.012, 0.30)
            st.block(size, (*c, -0.17 + rng.normal(0, 0.006)), 0.025, (rng.normal(0, 0.008), rng.normal(0, 0.008), 0), 0, 0.5)
    w = Piece(at.seed + 60)
    w.add([(a - 0.52, a - 0.52, -POOL + 0.20), (b + 0.52, a - 0.52, -POOL + 0.20), (b + 0.52, b + 0.52, -POOL + 0.20), (a - 0.52, b + 0.52, -POOL + 0.20)], [(0, 1, 2, 3)], 0, seed=0)
    w.make("flooded crypt water", [at.m["water"]], turn=(0, 0, math.radians(at.turn)))
    # in the rules: a rim one step down and the bed another, which one wades through
    outer, inner = [(a - 0.5, a - 0.5), (b + 0.5, a - 0.5), (b + 0.5, b + 0.5), (a - 0.5, b + 0.5)], [(a, a), (b, a), (b, b), (a, b)]
    V = [(x, y, -0.02) for x, y in outer] + [(x, y, -0.02) for x, y in inner] + [(x, y, -POOL) for x, y in inner]
    hull.mesh("rim", "STONE", V, [(i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i) for i in range(4)] + [(4 + i, 4 + (i + 1) % 4, 8 + (i + 1) % 4, 8 + i) for i in range(4)])
    hull.mesh("water", "MUD", [(x, y, -POOL) for x, y in inner], [(0, 1, 2, 3)])
    for x, y, s in ((IN + 0.55, OUT - 0.55, 1), (OUT - 0.55, IN + 0.55, 1)):
        f = []
        g.brazier(at["iron coal wax wood"], (x, y, 0), 0, 1, f, 0.92)
        light.fire(at, f, 74.0, [0, 0, 0.40])
        hull.post("iron", "METAL", (x, y, 0), 0.32, 1.0)
    for x, y in ((IN + 0.42, IN + 0.45), (OUT - 0.42, OUT - 0.45)):
        f = []
        g.candles(at["wax"], (x, y, 0), 8, 0.18, 0, f)
        light.candles(at, f, 14.0)
    for x, y, wide, n, big, high in ((FALLEN["flooded crypt"][0] - 0.2, FALLEN["flooded crypt"][1], 1.1, 30, 0.46, 0.52), (_C - 0.2, _C + 2.8, 0.7, 14, 0.34, 0.24)):
        g.rubble(at["rubble"], (x, y, -POOL), wide, n, (0.06, big), heap=high)
        hull.heap("rubble", "STONE", (x, y), wide * 0.7, high + 0.08, seed=n, z=-POOL)
    g.coffin(at["wood iron"], (_C - 0.35, _C - 0.25, -POOL + 0.02), (0.05, 0.16, 0.7), 1.0, broken=True)
    hull.box("coffins", "WOOD", (_C - 0.35, _C - 0.25, -POOL), (0.60, 1.85, 0.42), 0.7)
    for x, y in ((IN + 0.4 * CELL, _C + 0.4), (_C + 0.6, OUT - 0.3 * CELL), (OUT - 0.3 * CELL, _C + 1.1)):
        g.root(at["bark"], (x, y, TOP2 + HIGH2 - 0.35), (rng.normal(0, 0.2), rng.normal(0, 0.2), -1), rng.uniform(1.2, 2.0), 0.035, 0, 0.9, 0.5, 2)


# --------------------------------------------------------------------------------------------------------------- the floor

def floor(m, hull, slabs):
    """All of the floor but the holes under the slabs and the sunken crypt; the holes, and what covers them in the rules."""
    regions = [(-AISLE, AISLE, -AISLE, AISLE)]
    for _, turn, bays in ARMS:
        far = AISLE + bays * BAY + 0.62
        p, q = spin((-AISLE, AISLE), turn), spin((AISLE, far), turn)
        regions.append((min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1])))
        p, q = spin((AISLE, DOOR - 0.97), turn), spin((IN, DOOR + 0.97), turn)                      # the passages into the chambers
        regions.append((min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1])))
        p, q = spin((-AISLE, DOOR - 0.97), turn), spin((-IN, DOOR + 0.97), turn)
        regions.append((min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1])))
        p, q = spin((IN, IN), turn), spin((OUT, OUT), turn)
        regions.append((min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1])))
    a, b = IN + 0.35, OUT - 0.35
    p, q = spin((a, a), ARMS[3][1]), spin((b, b), ARMS[3][1])
    sunken = (min(p[0], q[0]), max(p[0], q[0]), min(p[1], q[1]), max(p[1], q[1]))
    f, pit, step = Piece(1), Piece(2), 0.25
    holes = [(c, t, 0.46 * s, 0.98 * s) for c, t, s in slabs]
    for x0, x1, y0, y1 in regions:
        nx, ny = max(1, round((x1 - x0) / step)), max(1, round((y1 - y0) / step))
        X, Y = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
        corner = lambda i, j: j * (nx + 1) + i
        V = np.array([(x, y, 0.0) for y in Y for x in X])
        F = []
        for j in range(ny):
            for i in range(nx):
                cx, cy = (X[i] + X[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2
                if sunken[0] < cx < sunken[1] and sunken[2] < cy < sunken[3]:
                    continue
                gone = False
                for c, t, w, d in holes:
                    u, v = cx - c[0], cy - c[1]
                    u, v = u * math.cos(t) + v * math.sin(t), -u * math.sin(t) + v * math.cos(t)
                    gone |= abs(u) < w - 0.10 and abs(v) < d - 0.10
                if not gone:
                    F.append((corner(i, j), corner(i + 1, j), corner(i + 1, j + 1), corner(i, j + 1)))
        f.add(V, F, 0, seed=0.0)
    f.make("floor", [m["floor"]])
    for c, t, w, d in holes:                                                                    # a frame of stone round each, and the grave
        R = kit.rot(0, 0, t)
        for s in (-1, 1):
            pit.block((0.16, 2 * d + 0.36, 0.20), np.array([s * (w + 0.10), 0, -0.085]) @ R.T + c, 0.015, R, 0, 0.3)
            pit.block((2 * w + 0.36, 0.16, 0.20), np.array([0, s * (d + 0.10), -0.086]) @ R.T + c, 0.015, R, 0, 0.3)
            pit.block((0.10, 2 * d + 0.1, 1.3), np.array([s * (w + 0.05), 0, -0.80]) @ R.T + c, 0.01, R, 1, 0)
            pit.block((2 * w + 0.1, 0.10, 1.3), np.array([0, s * (d + 0.05), -0.80]) @ R.T + c, 0.01, R, 1, 0)
        pit.block((2 * w, 2 * d, 0.1), np.array([0, 0, -1.42]) + c, 0.01, R, 1, 0)
    pit.make("graves in the floor", [m["stone"], m["soil"]])
    # in the rules one flat sheet, with the sunken crypt left out of it
    X0, X1, Y0, Y1 = -OUT - 2.2, OUT + 2.2, -(AISLE + 4 * BAY + 0.6), OUT + 2.2
    s = sunken
    for x0, x1, y0, y1 in ((X0, X1, Y0, s[2]), (X0, X1, s[3], Y1), (X0, s[0], s[2], s[3]), (s[1], X1, s[2], s[3])):
        hull.mesh("floor", "STONE", [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], [(0, 1, 2, 3)])


def behind():
    """What is behind the stones, for they have gaps between them, and under the walls' feet: dark sheets round every part, open where one goes through and well round the hole."""
    d, far, up = Piece(3), 1.13, TOP + HIGH + 0.45
    d_ = kit.plain("dark", (0.012, 0.010, 0.008), 1.0)

    def sheet(turn, *P):
        d.add(spin(P, turn), [(0, 1, 2, 3)], 0, seed=0.0)

    def upright(turn, x0, y0, x1, y1, top, z0=-0.2, inward=None):
        sheet(turn, (x0, y0, z0), (x1, y1, z0), (x1, y1, top), (x0, y0, top))
        if inward:                                                                              # and from its foot to under the edge of the floor
            sheet(turn, (x0, y0, z0), (x1, y1, z0), (x1 + inward[0], y1 + inward[1], z0), (x0 + inward[0], y0 + inward[1], z0))

    for _, turn, bays in ARMS:
        end = AISLE + bays * BAY
        for s in (-1, 1):                                                                       # the arm's side walls, its end, its roof
            x = s * (AISLE + far)
            for a, b, z in ((AISLE + far, DOOR - 1.05, -0.2), (DOOR + 1.05, end + 0.7, -0.2), (DOOR - 1.05, DOOR + 1.05, 3.55)):
                upright(turn, x, a, x, b, up, z, (-s * (far + 0.08), 0) if z < 0 else None)
            upright(turn, s * (AISLE + far), end + 0.44, s * 1.32, end + 0.44, up, -0.2, (0, -0.52))
            q = lambda x0, x1, y0, y1: sheet(turn, (s * x0, y0, -0.2), (s * x1, y0, -0.2), (s * x1, y1, -0.2), (s * x0, y1, -0.2))
            q(AISLE - 0.08, AISLE + far, AISLE - 0.08, AISLE + far)                              # under the corner to the next arm, and the sides of the way into a chamber
            q(AISLE - 0.08, IN + 0.08, DOOR - 1.30, DOOR - 0.88)
            q(AISLE - 0.08, IN + 0.08, DOOR + 0.88, DOOR + 1.30)
        upright(turn, -1.32, end + 0.44, 1.32, end + 0.44, up, 4.5)
        upright(turn, -1.4, end + 0.66, 1.4, end + 0.66, 4.6)
        sheet(turn, (-AISLE - far, AISLE, up), (AISLE + far, AISLE, up), (AISLE + far, end + 0.7, up), (-AISLE - far, end + 0.7, up))
        a, b, top = IN - 0.40, OUT + 0.40, TOP2 + HIGH2 + 0.45                                    # a chamber
        for x0, x1, z in ((a, DOOR - 1.05, -0.2), (DOOR + 1.05, b, -0.2), (DOOR - 1.05, DOOR + 1.05, 3.55)):
            upright(turn, a, x0, a, x1, top, z, (0.48, 0) if z < 0 else None)
            upright(turn, x0, a, x1, a, top, z, (0, 0.48) if z < 0 else None)
        upright(turn, b, a, b, b, top, -0.2, (-0.48, 0))
        upright(turn, a, b, b, b, top, -0.2, (0, -0.48))
        if CHAMBERS[turn] == "flooded crypt":                                                     # and under the stones round its water
            i, o = IN + 0.86, OUT - 0.86
            for x0, x1, y0, y1 in ((i - 0.75, o + 0.75, i - 0.75, i), (i - 0.75, o + 0.75, o, o + 0.75), (i - 0.75, i, i, o), (o, o + 0.75, i, o)):
                sheet(turn, (x0, y0, -0.07), (x1, y0, -0.07), (x1, y1, -0.07), (x0, y1, -0.07))
        hx, hy, r = FALLEN.get(CHAMBERS[turn], (0, 0, 0))
        r *= 2.2
        for x0, x1, y0, y1 in ((a, b, a, hy - r), (a, b, hy + r, b), (a, hx - r, hy - r, hy + r), (hx + r, b, hy - r, hy + r)) if r else ((a, b, a, b),):
            sheet(turn, (x0, y0, top), (x1, y0, top), (x1, y1, top), (x0, y1, top))
    for k, z in ((3.7, up), (2.5, TOP + HIGH + 0.10)):                                          # over the crossing: all but a square round the hole, once wide and once close on the vaults
        for x0, x1, y0, y1 in ((-AISLE, AISLE, -AISLE, HOLE[1] - k), (-AISLE, AISLE, HOLE[1] + k, AISLE), (-AISLE, HOLE[0] - k, HOLE[1] - k, HOLE[1] + k), (HOLE[0] + k, AISLE, HOLE[1] - k, HOLE[1] + k)):
            sheet(0, (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))
    x, y0, y1, low = AISLE + 3 * BAY + 0.9, -(AISLE + 4 * BAY + 0.9), AISLE + 3 * BAY + 0.9, -1.6       # and one large box round and under it all
    sheet(0, (-x, y0, low), (x, y0, low), (x, y1, low), (-x, y1, low))
    for x0, y_0, x1, y_1 in ((-x, y0, x, y0), (x, y0, x, y1), (x, y1, -x, y1), (-x, y1, -x, y0)):
        upright(0, x0, y_0, x1, y_1, up, low)
    d.make("dark", [d_])
