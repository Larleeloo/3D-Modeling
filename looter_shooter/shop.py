"""The shop of the looter-shooter's gatehouse: a cabinet a tomb-maker might have built that sells guns for coins.

Walnut and black iron, bound in brass. Six arched niches, in which hang the guns it has just now, each lit in its own colour; under
the counter four glasses of ammo, one for each kind, a slot for coins by each; a lever at its side, and over it all the coin it wants.
The game hangs the guns in (``niches``, their middles) and dyes the lamp of each niche; everything else is as it is here.

  shop.py [out.jpg]     a picture of it

x is to the right, z up, its front toward -y; metres; it stands at 0, 0, 0, its back against a wall at y = BACK.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves
import kit
from gunsmith import linear
from items import COLOURS, rgb
from kit import Piece

WALNUT, IRON, BRASS, DARK, CLOTH, GLASS, LAMP, GOLD, FIRE, ICE, ELECTRIC, KINETIC = range(12)
WIDE, BACK, FRONT = 2.90, 0.45, -0.33                           # what the players' feet and shots meet is as wide and as deep (Gatehouse.java in the game)
COUNTER, TOP = 0.84, 2.18
COLUMNS = (-1.395, -0.465, 0.465, 1.395)                        # the middles of the four posts
ROWS = ((0.905, 1.455), (1.530, 2.080))                         # from where to where the niches of each row are open
DEEP = 0.36                                                     # how far in the back of a niche is
KINDS = (KINETIC, FIRE, ICE, ELECTRIC)                          # as the game has them, from the left


def niches():
    """The middle of each niche, the upper row first, from the left."""
    return [((a + b) / 2, FRONT + 0.17, (z0 + z1) / 2 - 0.015) for z0, z1 in ROWS[::-1] for a, b in zip(COLUMNS[:-1], COLUMNS[1:])]


def hoppers():
    return [(x, FRONT - 0.035, 0.485) for x in (-1.0500, -0.3500, 0.3500, 1.0500)]


def made_of():
    s = kit.surface
    return [s("shop walnut", "walnut", vary=0.12, wear=0.45, grime=0.6, scale=1.2, rough=0.80, tint=(0.95, 0.80, 0.70)),
            s("shop iron", "iron", vary=0.08, wear=0.7, grime=0.5, scale=1.4, tint=(0.72, 0.72, 0.78)),
            s("shop brass", "brass", vary=0.05, wear=0.8, grime=0.6, scale=2.0, bump=0.7, tint=(0.95, 0.88, 0.76)),
            kit.plain("shop dark", (0.010, 0.009, 0.009), 0.95), s("shop cloth", "leather", vary=0.05, wear=0.2, grime=0.6, scale=1.5, tint=(0.80, 0.17, 0.17)), kit.glass("shop glass"),
            kit.glow("shop lamp", (1, 1, 1), 7.0), kit.glow("shop gold", (1.0, 0.52, 0.10), 5.0)] + \
           [kit.spark("shop " + n, linear(rgb(COLOURS[n])), 8.0, 40.0) for n in ("fire", "ice", "electric", "kinetic")]


def board(p, lo, hi, mat):
    """A box from one corner to the other with sharp edges, for what nobody sees the edges of."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
    p.add(V, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat, flat=True)


def stud(p, x, y, z, r, out):
    """A nail of brass with a square head, its point toward -y."""
    p.add([(x - r, y, z), (x, y, z - r), (x + r, y, z), (x, y, z + r), (x, y - out, z)], [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], BRASS, flat=True)


def column(p, x, z0, z1, r=1.0):
    """A thin column of brass, a ring in the middle of it."""
    m = (z1 - z0) / 2
    p.turned([(0.036 * r, 0), (0.036 * r, 0.014), (0.021 * r, 0.044), (0.018 * r, m - 0.018), (0.028 * r, m), (0.018 * r, m + 0.018), (0.017 * r, 2 * m - 0.046), (0.036 * r, 2 * m - 0.012), (0.036 * r, 2 * m)], (x, FRONT + 0.010, z0), 7, BRASS)


def carcass(p):
    """What it is built of: plinth, posts, boards, the counter, the cornice."""
    d, m = BACK - FRONT, (BACK + FRONT) / 2
    p.block((WIDE, d, 0.10), (0, m, 0.05), 0.012, None, IRON, 0.1)
    board(p, (-WIDE / 2 + 0.025, FRONT + 0.015, 0.098), (WIDE / 2 - 0.025, BACK, 0.132), BRASS)
    board(p, (-WIDE / 2 + 0.04, FRONT + DEEP, 0.13), (WIDE / 2 - 0.04, BACK, TOP), WALNUT)
    for z0, z1 in ROWS:                                                                     # the backs of the niches, quilted: studs in the cloth
        for a, b in zip(COLUMNS[:-1], COLUMNS[1:]):
            y = FRONT + DEEP - 0.004
            p.add([(a, y, z0 - 0.02), (b, y, z0 - 0.02), (b, y, z1 + 0.02), (a, y, z1 + 0.02)], [(0, 1, 2, 3)], CLOTH)
            for i, k in ((1, 1), (3, 1), (5, 1), (2, 2), (4, 2), (1, 3), (3, 3), (5, 3)):
                stud(p, a + (b - a) * i / 6, y, z0 + (z1 - z0) * k / 4, 0.0095, 0.0070)
    for x in COLUMNS:
        w = 0.055 if abs(x) < 1 else 0.045
        board(p, (x - w, FRONT + 0.020, COUNTER), (x + w, FRONT + DEEP + 0.01, TOP), WALNUT)
        column(p, x, COUNTER + 0.030, TOP - 0.004)
    for x in (*COLUMNS[::3], -0.700, 0.0, 0.700):
        column(p, x, 0.130, COUNTER - 0.020)
    for z0, z1 in ((COUNTER, ROWS[0][0]), (ROWS[0][1], ROWS[1][0]), (ROWS[1][1], TOP)):
        board(p, (-WIDE / 2 + 0.05, FRONT + 0.035, z0), (WIDE / 2 - 0.05, FRONT + DEEP + 0.01, z1), WALNUT)
        board(p, (-WIDE / 2 + 0.06, FRONT + 0.024, (z0 + z1) / 2 - 0.018), (WIDE / 2 - 0.06, FRONT + 0.040, (z0 + z1) / 2 + 0.018), BRASS)
    p.block((WIDE + 0.02, d + 0.03, 0.045), (0, m - 0.015, COUNTER), 0.010, None, WALNUT, 0.1)
    board(p, (-WIDE / 2 - 0.015, FRONT - 0.040, COUNTER - 0.011), (WIDE / 2 + 0.015, FRONT - 0.028, COUNTER + 0.011), BRASS)
    for z, h, out, mat in ((TOP + 0.010, 0.040, 0.00, WALNUT), (TOP + 0.045, 0.030, 0.030, BRASS), (TOP + 0.080, 0.045, 0.055, IRON)):
        p.block((WIDE - 0.05 + 2 * out, d - 0.03 + out, h), (0, m + 0.015 - out / 2, z), 0.008, None, mat, 0)


def arches(p):
    """A pointed arch in the head of each niche, brass along it."""
    for z0, z1 in ROWS:
        for a, b in zip(COLUMNS[:-1], COLUMNS[1:]):
            a, b = a + 0.050, b - 0.050
            w, rise = b - a, 0.190
            q = kit.pointed(w, rise, 6)
            low = z1 - rise - 0.012
            for part, x in ((range(0, 6), a), (range(5, 11), b)):                           # the two corners the arch leaves
                bow, tip = [(a + q[i][0], low + q[i][1]) for i in part], [(a + w / 2, z1 + 0.004), (x, z1 + 0.004)]
                p.slab([*bow, *(tip if x == a else tip[::-1])], 0.022, 0.002, (0, FRONT + 0.050, 0), None, WALNUT, 1)
            p.tube([(a + x, FRONT + 0.034, low + z) for x, z in q], 0.0070, 4, BRASS, ends=False)
            for s, x in ((1, a), (-1, b)):                                                  # (it springs from a little capital at each side)
                board(p, (x + s * 0.006 - 0.013, FRONT + 0.027, low - 0.013), (x + s * 0.006 + 0.013, FRONT + 0.063, low + 0.005), BRASS)


def lamps():
    """What lights each niche, a piece each: a bar of light behind the head of its arch, and one along its foot."""
    out = []
    for z0, z1 in ROWS[::-1]:
        for a, b in zip(COLUMNS[:-1], COLUMNS[1:]):
            p = Piece(1)
            board(p, (a + 0.08, FRONT + 0.077, z1 - 0.018), (b - 0.08, FRONT + 0.093, z1 - 0.004), LAMP)
            board(p, (a + 0.08, FRONT + DEEP - 0.036, z0 + 0.001), (b - 0.08, FRONT + DEEP - 0.024, z0 + 0.010), LAMP)
            out.append(p)
    return out


def ammo(p):
    """The four glasses under the counter: light of its kind in each; a slot for coins, and a tray it falls into."""
    board(p, (-WIDE / 2 + 0.05, FRONT + 0.040, 0.13), (WIDE / 2 - 0.05, FRONT + DEEP, COUNTER - 0.02), WALNUT)
    for (x, y, z), light in zip(hoppers(), KINDS):
        r, h = 0.092, 0.330
        p.slab([(x + 0.172 * math.cos(b), z + 0.300 * math.sin(b)) for b in np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8], 0.020, 0.004, (0, FRONT + 0.034, 0), None, IRON, 1)
        p.turned([(r, 0), (r, h)], (x, y, z - h / 2), 12, GLASS)
        t = np.linspace(0, 1, 12)
        for k in range(2):
            a = t * 9 + k * math.pi
            p.tube(np.stack([x + np.cos(a) * r * 0.45, y + np.sin(a) * r * 0.45, z - h / 2 + 0.012 + (h - 0.024) * t], 1), r * 0.32, 4, light, ends=False)
        p.turned([(0.0, -0.030), (r * 0.70, -0.030), (r * 1.16, -0.012), (r * 1.16, 0.006), (r * 1.02, 0.012)], (x, y, z - h / 2), 12, BRASS)
        p.turned([(r * 1.02, -0.012), (r * 1.16, -0.006), (r * 1.16, 0.012), (r * 0.60, 0.034), (r * 0.28, 0.040), (r * 0.34, 0.058), (0.0, 0.066)], (x, y, z + h / 2), 12, BRASS)
        for a in (-0.9, 0.7, 2.3, 3.9):
            p.tube([(x + math.cos(a) * r * 1.09, y + math.sin(a) * r * 1.09, z - h / 2), (x + math.cos(a) * r * 1.09, y + math.sin(a) * r * 1.09, z + h / 2)], 0.0052, 4, BRASS)
        board(p, (x - 0.080, FRONT - 0.055, 0.200), (x + 0.080, FRONT + 0.030, 0.216), BRASS)
        board(p, (x - 0.080, FRONT - 0.055, 0.216), (x + 0.080, FRONT - 0.043, 0.240), BRASS)
        board(p, (x - 0.066, FRONT + 0.018, 0.216), (x + 0.066, FRONT + 0.0225, 0.272), DARK)
        q, up = x + 0.232, z - 0.02
        p.slab([(q - 0.030, up - 0.085), (q + 0.030, up - 0.085), (q + 0.030, up + 0.045), (q, up + 0.085), (q - 0.030, up + 0.045)], 0.012, 0.003, (0, FRONT + 0.035, 0), None, BRASS, 1)
        board(p, (q - 0.004, FRONT + 0.0270, up - 0.030), (q + 0.004, FRONT + 0.0300, up + 0.030), DARK)


def crest(p):
    """A gable with the coin on it that everything here costs, a spire at each corner."""
    z = TOP + 0.100
    wide = 1.10
    q = kit.pointed(wide, 0.600, 8)
    p.slab([(-0.66, z), (0.66, z), (0.66, z + 0.050), *[(wide / 2 - x, z + 0.050 + h * 0.84) for x, h in q], (-0.66, z + 0.050)], 0.075, 0.012, (0, FRONT + 0.115, 0), None, WALNUT, 1)
    p.tube([(wide / 2 - x, FRONT + 0.072, z + 0.050 + h * 0.84) for x, h in q], 0.015, 6, BRASS)
    board(p, (-0.68, FRONT + 0.062, z + 0.014), (0.68, FRONT + 0.082, z + 0.050), BRASS)
    c, r = z + 0.250, 0.150
    turn = (math.pi / 2, 0, 0)
    p.turned([(r * 1.17, 0), (r * 1.17, 0.006)], (0, FRONT + 0.076, c), 20, GOLD, turn)
    p.turned([(r * 1.02, 0), (r * 1.02, 0.022), (r * 0.93, 0.030), (r * 0.80, 0.020), (0.0, 0.020)], (0, FRONT + 0.076, c), 20, BRASS, turn)
    graves.skull(p, (0, FRONT + 0.050, c + 0.002), (0.02, 0, 0), 1.28, BRASS, 560, False, fine=0.6)
    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        stud(p, math.cos(a) * r * 0.90, FRONT + 0.050, c + math.sin(a) * r * 0.90, 0.0085, 0.0070)
    for s in (-1, 1):
        for x, k in ((1.385, 1.0), (0.86, 0.62)):
            p.turned([(0.058 * k, 0), (0.058 * k, 0.020), (0.034 * k, 0.034), (0.040 * k, 0.080), (0.028 * k, 0.100), (0.0, 0.330 * k + 0.05)], (s * x, FRONT + 0.105, z - 0.004), 7, IRON)
            p.turned([(0.0, 0), (0.018 * k, 0.020), (0.0, 0.050)], (s * x, FRONT + 0.105, z + 0.325 * k + 0.030), 7, GOLD)
        a = np.linspace(0, 1, 9)                                                            # an iron scroll from the spire down to the gable's foot
        p.tube(np.stack([s * (1.33 - 0.42 * a), np.full(9, FRONT + 0.105), z + 0.030 + 0.115 * np.sin(a * math.pi * 1.10)], 1), 0.013 - 0.005 * a, 6, IRON)


def lever(p):
    """The arm one pulls, at its right side."""
    x, y, z = WIDE / 2 - 0.044, FRONT + 0.26, 1.20
    side = (0, math.pi / 2, 0)
    p.turned([(0.105, 0), (0.105, 0.014), (0.080, 0.026), (0.052, 0.030), (0.052, 0.046), (0.0, 0.053)], (x, y, z), 14, BRASS, side)
    for a in np.linspace(0, 2 * math.pi, 6, endpoint=False):
        p.turned([(0.010, 0), (0.0, 0.007)], (x + 0.014, y + math.cos(a) * 0.092, z + math.sin(a) * 0.092), 5, IRON, side)
    p.tube([(x + 0.040, y, z), (x + 0.066, y - 0.030, z + 0.090), (x + 0.074, y - 0.105, z + 0.330)], [0.019, 0.015, 0.011], 7, IRON)
    V, F = kit.rock((0.036, 0.036, 0.036), 1, 2, rough=0, flats=0)
    p.add(V, F, BRASS, (x + 0.075, y - 0.118, z + 0.368))


def cabinet():
    p = Piece(4)
    carcass(p)
    arches(p)
    ammo(p)
    crest(p)
    lever(p)
    return p


def sheet(out):
    kit.fresh()
    mats = made_of()
    p = cabinet()
    lit = lamps()
    kit.log("shop", p.triangles(), "triangles, and", lit[0].triangles(), "a lamp")
    p.make("shop", mats)
    colours = ((1.0, 0.25, 0.20), (0.25, 0.9, 0.35), (0.30, 0.55, 1.0), (0.9, 0.8, 0.3), (0.75, 0.35, 1.0), (0.95, 0.95, 0.95))
    for i, q in enumerate(lit):
        own = list(mats)
        own[LAMP] = kit.glow("shop lamp %d" % i, colours[i], 7.0)
        q.make("lamp %d" % i, own)
        x, y, z = niches()[i]
        kit.lamp((x, y, z + 0.16), colours[i], 3.0, 0.05)
    import guns
    for i, (x, y, z) in enumerate(niches()):
        kind = ("shotgun", "SMG", "sniper rifle", "LMG", "machine gun", "pistol")[i]
        g = guns.build(kind, "01110")
        c = [v * 255 for v in colours[i]]
        P = np.concatenate(g.V)
        long = min(0.70 / np.ptp(P[:, 0]), 1.6)
        ob = g.make("gun %d" % i, guns.materials(c, "gun %d" % i), (x - (P[:, 0].min() + P[:, 0].max()) / 2 * long, y, z - (P[:, 2].min() + P[:, 2].max()) / 2 * long), (0, 0, 0))
        ob.scale = (long,) * 3
    room = Piece(2)
    room.add([(-4, -5, 0), (4, -5, 0), (4, 5, 0), (-4, 5, 0)], [(0, 1, 2, 3)])
    room.add([(-4, BACK, 0), (4, BACK, 0), (4, BACK, 4), (-4, BACK, 4)], [(0, 1, 2, 3)])
    room.make("room", [kit.plain("room", (0.10, 0.10, 0.105), 0.8)])
    kit.sky((0.10, 0.12, 0.17), 1.0)
    kit.lamp((1.8, -2.6, 2.9), (1.0, 0.72, 0.42), 130, 0.3)
    kit.lamp((-2.4, -2.0, 1.8), (0.45, 0.60, 1.0), 45, 0.4)
    kit.camera((1.35, -3.7, 1.62), (0.05, 0, 1.30), 52)
    light, _ = kit.render(out, 900, 820, 24)
    kit.finish(light, out, 1.0, 0.06)


if __name__ == "__main__":
    sheet(next((v for v in sys.argv[1:] if v.endswith((".jpg", ".png"))), "shop.jpg"))
