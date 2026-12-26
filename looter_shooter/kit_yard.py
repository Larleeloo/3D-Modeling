"""What stands under the open sky: graves and their stones, walls and gates round a yard, trees, lanterns, houses for the dead, terraces with
stairs between them, and what is older than all of that.

What stands free looks toward -y and has its foot in the middle. Out of doors no ground is level, so everything here goes on for a while under
the ground. Walls, railings and terraces are SPAN long (or half of that) round the middle of their line, their face at y = 0, and looking toward
-y: that is also the side where the lower ground is, if one is lower.
"""
import math

import numpy as np

import graves as g
import graveyard as gy
import kit
from churchyard import great
from kit import noise, rot
from kit_crypt import GATE, merge
from masonry import COURSE, FIRES, HALF, SPAN

UNDER = 1.6                                                                 # so far down the foot of a wall goes


def pieces(k):
    stones(k)
    tombs(k)
    earth(k)
    edge(k)
    inner(k)
    lights(k)
    houses(k)
    trees(k)
    terraces(k)
    old(k)
    works(k)
    land(k)
    far(k)


# ------------------------------------------------------------------------------------------------------------- stones

def stones(k):
    for i, (kind, size, lean) in enumerate((("round", (0.62, 0.15, 0.98), (0, 0)), ("pointed", (0.58, 0.14, 1.12), (0.09, 0.03)), ("shoulder", (0.70, 0.16, 1.06), (0, 0)),
                                            ("broken", (0.64, 0.15, 1.00), (-0.05, 0.04)), ("round", (0.54, 0.13, 0.78), (-0.13, -0.05)), ("shoulder", (0.60, 0.15, 1.24), (0.04, 0.09)),
                                            ("pointed", (0.72, 0.17, 0.92), (0, 0)), ("round", (0.86, 0.18, 1.10), (0.05, 0.0)), ("shoulder", (0.56, 0.14, 0.84), (0.17, -0.10)))):
        a = k.piece(f"headstone {i + 1}")
        p, t = a["grave"], (lean[0], lean[1], 0)
        g.headstone(p, (0, 0, 0), kind, size, t)
        p.block((size[0] - 0.012, size[1] - 0.012, 0.45), np.array([0, 0, -0.40]) @ rot(*t).T, 0.01, t, seed=p.seed[0])
        a.hull.box("stones", "STONE", (0, 0, -0.4), (size[0], size[1] + 0.08, 0.4 + size[2] * (0.60 if kind == "broken" else 0.96)))
        a.beside()
    for i, (high, ring, lean) in enumerate(((1.25, True, (0.06, -0.05)), (1.65, True, (0, 0)), (1.45, False, (-0.08, 0.05)), (2.10, True, (0.02, 0.02)))):
        a = k.piece(f"grave cross {i + 1}")
        p, t = a["grave"], (lean[0], lean[1], 0)
        g.cross(p, (0, 0, 0), high, t, 0, ring)
        p.block((0.60, 0.40, 0.45), np.array([0, 0, -0.25]) @ rot(*t).T, 0.015, t, seed=p.seed[0])
        a.hull.box("stones", "STONE", (0, 0, -0.4), (0.60, 0.42, 0.55))
        a.hull.box("stones", "STONE", (0, 0, 0.15), (0.22, 0.20, high - 0.17))
        a.beside()
    a = k.piece("obelisk")
    p = a["grave"]
    for s, z, h in ((1.30, -0.30, 0.42 + 0.30), (1.04, 0.29, 0.32), (0.80, 0.72, 0.56), (0.92, 1.05, 0.12)):
        p.block((s, s, h), (0, 0, z), 0.03, seed=0.5)
    V, F = kit.lathe([(0.46, 1.10), (0.44, 1.14), (0.32, 3.75), (0.0, 4.10)], 4, math.pi / 4)
    p.add(V, F, 0, flat=True, seed=0.5)
    a.hull.box("stones", "STONE", (0, 0, -0.5), (1.30, 1.30, 0.62))
    a.hull.box("stones", "STONE", (0, 0, 0.12), (0.92, 0.92, 1.0))
    a.hull.box("stones", "STONE", (0, 0, 1.1), (0.58, 0.58, 2.8))
    a.beside()
    a = k.piece("broken pillar")                                                                  # for one who died young
    p = a["grave"]
    for s, z, h in ((0.95, -0.24, 0.80), (0.76, 0.42, 0.56), (0.86, 0.75, 0.10)):
        p.block((s, s, h), (0, 0, z), 0.025, seed=0.5)
    p.turned([(0.34, 0.80), (0.36, 0.85), (0.32, 0.90), (0.27, 0.93), (0.255, 0.98)], (0, 0, 0), 16, 0, seed=0.5)
    n, V, F = 16, [], []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = 0.245 * (1 + 0.035 * (i % 2))
        V += [(r * math.cos(t), r * math.sin(t), 0.97), (r * 0.93 * math.cos(t), r * 0.93 * math.sin(t), 2.02 + 0.22 * math.cos(t + 0.8) + a.rng.uniform(-0.04, 0.04))]
    V.append((0, 0, 2.0))
    for i in range(n):
        j = (i + 1) % n
        F += [(2 * i, 2 * j, 2 * j + 1, 2 * i + 1), (2 * i + 1, 2 * j + 1, 2 * n)]
    p.add(*g._flat(np.array(V), F), 0, N=g._flat_n(np.array(V), F), seed=0.5)
    a.hull.box("stones", "STONE", (0, 0, -0.4), (0.92, 0.92, 1.2))
    a.hull.post("stones", "STONE", (0, 0, 0.8), 0.26, 1.2, 6)
    a.beside()
    a, f = k.piece("grave light"), []                                                             # red glass, a small flame behind it
    a["red"].turned([(0.040, -0.02), (0.050, 0.02), (0.050, 0.11), (0.042, 0.135), (0.036, 0.135), (0.0, 0.10)], (0, 0, 0), 10, 0)
    a.lamps.append((np.array([0, -0.02, 0.20]), (1.0, 0.16, 0.05), 6.0, "candle", {}))
    a.beside()


def tombs(k):
    a = k.piece("ledger stone")                                                                   # it lies flat, and one corner has sunk
    p = a["grave"]
    g.ledger(p, (0, 0, 0.13), (1.05, 2.10, 0.16))
    p.block((1.14, 2.18, 0.5), (0, 0, -0.27), 0.03, (0.02, -0.03, 0), seed=0.35)
    a.hull.box("tombs", "STONE", (0, 0, -0.4), (1.10, 2.14, 0.53))
    a.beside()
    a = k.piece("table tomb")                                                                     # a slab on six feet: one could lie under it
    p = a["grave"]
    p.block((1.10, 2.16, 0.6), (0, 0, -0.22), 0.03)
    for x in (-0.38, 0.38):
        for y in (-0.82, 0.0, 0.82):
            p.turned([(0.105, 0.06), (0.105, 0.12), (0.06, 0.17), (0.085, 0.32), (0.095, 0.42), (0.065, 0.56), (0.060, 0.62), (0.105, 0.67), (0.105, 0.72)], (x, y, 0), 10, 0)
    g.ledger(p, (0, 0, 0.86), (1.06, 2.12, 0.15), 0.0, 0, 0.55)
    a.hull.box("tombs", "STONE", (0, 0, -0.4), (1.08, 2.14, 0.48))
    a.hull.box("tombs", "STONE", (0, 0, 0.70), (1.06, 2.12, 0.17), under=True)
    for x in (-0.38, 0.38):
        for y in (-0.82, 0.0, 0.82):
            a.hull.box("tombs", "STONE", (x, y, 0.08), (0.17, 0.17, 0.62))
    a.beside()
    a = k.piece("chest tomb")                                                                     # on a step, its lid still where it was
    p = a["grave"]
    p.block((1.50, 2.75, 0.62), (0, 0, -0.17), 0.03)
    g.sarcophagus(p, (0, 0, 0.13), 0.0, (0.98, 2.20, 0.82), (0.02, 0.0, 0.015))
    a.hull.box("tombs", "STONE", (0, 0, -0.4), (1.48, 2.72, 0.53))
    a.hull.box("tombs", "STONE", (0, 0, 0.13), (1.16, 2.38, 1.00))
    a.beside()
    a = k.piece("kerb")                                                                           # a border of stone round one grave, small stones within
    p, rng = a["grave"], a.rng
    for x, y, w, d in ((-0.50, 0, 0.13, 2.12), (0.50, 0, 0.13, 2.12), (0, -1.06, 1.14, 0.13), (0, 1.06, 1.14, 0.13)):
        p.block((w, d, 0.62), (x, y, -0.16), 0.025, (rng.normal(0, 0.02), rng.normal(0, 0.02), rng.normal(0, 0.01)), 0, 0.5)
    q = np.array([(x, y, 0.075 + 0.05 * math.cos(x * 2.4) * math.cos(y * 1.2) + rng.normal(0, 0.008)) for y in np.linspace(-1.0, 1.0, 7) for x in np.linspace(-0.45, 0.45, 5)])
    a["earth"].add(q, [(j * 5 + i, j * 5 + i + 1, j * 5 + i + 6, j * 5 + i + 5) for j in range(6) for i in range(4)], 0, seed=0.5)
    for i in range(44):
        V, F = kit.rock(rng.uniform(0.04, 0.10) * np.array([1.2, 1, 0.8]), 200 + i % 9, 1)
        a["pebble"].add(V, F, 0, (rng.uniform(-0.40, 0.40), rng.uniform(-0.94, 0.94), 0.125), (0, 0, rng.uniform(0, 6)))
    a.hull.box("tombs", "STONE", (0, 0, -0.4), (1.12, 2.24, 0.53))
    a.beside()


# ------------------------------------------------------------------------------------------------------- dug-up earth

PIT, DEEP = (2.1, 2.7), 0.95                                                 # the hole an open grave leaves in the ground: how wide and how long, and how deep it is


def dome(p, wide, long, high, seed, low=-0.25, n=(12, 18), mat=0, rough=0.05):
    """A heap of earth: highest in the middle, its edge under the ground."""
    x, y = np.meshgrid(np.linspace(-1, 1, n[0] + 1), np.linspace(-1, 1, n[1] + 1))
    r = np.clip(1 - (np.abs(x) ** 2.6 + np.abs(y) ** 2.6) ** (1 / 2.6), 0, 1)
    h = 1 - (1 - np.clip(r * 1.9, 0, 1)) ** 2
    P = np.stack([x.ravel() * wide / 2, y.ravel() * long / 2, (low + (high - low) * h).ravel()], 1)
    P[:, 2] += rough * noise(P, 2.6, 3, seed) * np.minimum(1, h.ravel() * 3)
    m = n[0] + 1
    p.add(P, [(j * m + i, j * m + i + 1, (j + 1) * m + i + 1, (j + 1) * m + i) for j in range(n[1]) for i in range(n[0])], mat, seed=0.5)
    return lambda u, v: float(P[np.argmin((P[:, 0] - u) ** 2 + (P[:, 1] - v) ** 2), 2])


def rocks(a, n, spread, up, size=(0.05, 0.16), at=(0, 0), seed=60, key="pebble"):
    rng = a.rng
    for i in range(n):
        x, y = rng.uniform(-1, 1, 2) * spread
        V, F = kit.rock(rng.uniform(*size) * np.array([1.2, 1, 0.8]), seed + i % 9, 2 if size[1] > 0.1 else 1)
        a[key].add(V, F, 0, (at[0] + x, at[1] + y, up(x, y) + 0.015), (0, 0, rng.uniform(0, 6)))


def spade(p, q, wood=0, iron=1):
    """Stuck in the ground at q."""
    q = np.asarray(q, float)
    p.tube([q + [0.0, 0, -0.1], q + [0.07, -0.05, 0.55], q + [0.14, -0.10, 1.1]], 0.017, 8, wood)
    p.tube([q + [0.07, -0.16, 1.1], q + [0.21, -0.04, 1.1]], 0.015, 7, wood)
    p.slab([(-0.11, 0.0), (0.11, 0.0), (0.10, -0.22), (0.0, -0.30), (-0.10, -0.22)], 0.010, 0.003, q + [-0.01, 0, 0.12], (0.05, 0.12, 0.7), iron)


def earth(k):
    for i, (high, wide) in enumerate(((0.32, 1.45), (0.24, 1.30), (0.42, 1.60))):                  # somebody has been buried not long ago
        a = k.piece(f"mound {i + 1}")
        up = dome(a["earth"], wide, 2.65, high, 3 + i)
        rocks(a, 10, (wide * 0.38, 1.05), up, (0.03, 0.12))
        rocks(a, 46, (wide * 0.46, 1.22), up, (0.04, 0.10), key="earth")                           # clods, most of them round its foot
        x, y = np.array([1, 1, -1, -1]) * wide * 0.34, np.array([-1, 1, 1, -1]) * 1.02
        a.hull.mesh("ground", "EARTH", [(u * 1.45, v * 1.28, -0.22) for u, v in zip(x, y)] + [(u * 0.62, v * 0.80, high * 0.86) for u, v in zip(x, y)],
                    [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
        if i == 1:
            spade(a["wood iron"], (0.30, -0.85, high * 0.6))
        a.beside()
    for i in range(2):                                                                             # dug, and not filled in again
        a = k.piece(f"open grave {i + 1}")
        (w, d), rng = PIT, a.rng
        x0, x1, y0, y1, half = -w / 2, w / 2, -d / 2, d / 2, -d / 2 + d * 0.60
        # the rules: a slope down from its foot, a level bottom, three walls
        a.hull.mesh("ground", "EARTH", [(x0, y0, 0), (x1, y0, 0), (x1, half, -DEEP), (x0, half, -DEEP), (x1, y1, -DEEP), (x0, y1, -DEEP)], [(0, 1, 2, 3), (3, 2, 4, 5)])
        for x, s in ((x0, -1), (x1, 1)):
            q = [(x, y0, 0), (x, half, -DEEP), (x, y1, -DEEP), (x, y1, 0)]
            a.hull.mesh("ground", "EARTH", q, [(3, 2, 1, 0)] if s > 0 else [(0, 1, 2, 3)])
        a.hull.mesh("ground", "EARTH", [(x0, y1, -DEEP), (x1, y1, -DEEP), (x1, y1, 0), (x0, y1, 0)], [(0, 1, 2, 3)])
        # the look: its bottom, blocks of earth along its sides, roots
        so = a["earth"]
        X, Y = np.meshgrid(np.linspace(x0 - 0.05, x1 + 0.05, 10), np.linspace(y0 - 0.02, y1 + 0.05, 13))
        low = -DEEP * np.clip((Y - y0) / (half - y0), 0, 1)
        P = np.stack([X.ravel(), Y.ravel(), low.ravel()], 1)
        P[:, 2] += 0.045 * noise(P, 3.0, 2, 17 + i) * np.clip((P[:, 1] - y0) / 0.4, 0, 1)
        so.add(P, [(j * 10 + c, j * 10 + c + 1, j * 10 + c + 11, j * 10 + c + 10) for j in range(12) for c in range(9)], 0, seed=0.4)
        for s, x in ((-1, x0), (1, x1)):
            for c in range(9):
                y = y0 + (c + 0.5) * d / 9
                deep = DEEP * min(1.0, (y - y0) / (half - y0)) + 0.30
                so.block((0.26, d / 9 + 0.05, deep), (x + s * 0.085, y, 0.02 - deep / 2 + rng.normal(0, 0.010)), 0.05, (rng.normal(0, 0.03), 0, rng.normal(0, 0.06)), 0, 0.6)
        for c in range(7):
            so.block((w / 7 + 0.05, 0.26, DEEP + 0.3), (x0 + (c + 0.5) * w / 7, y1 + 0.085, 0.02 - DEEP / 2 - 0.15 + rng.normal(0, 0.010)), 0.05, (0, rng.normal(0, 0.03), rng.normal(0, 0.06)), 0, 0.6)
        for c in range(8):
            q = np.array([x0 + rng.uniform(0.1, 0.9) * w, y1 - 0.05, -rng.uniform(0.08, 0.45)])
            a["bark"].tube([q, q + [rng.normal(0, 0.03), -0.06, 0.01], q + [rng.normal(0, 0.05), -0.13, -0.08], q + [rng.normal(0, 0.06), -0.14, -0.22]], [0.013, 0.010, 0.006, 0.002], 6)
        wo = a["wood iron"]
        if i == 0:
            g.coffin(wo, (0.10, d * 0.17, -DEEP + 0.07), (0.10, 0.06, rng.normal(0, 0.08)), 0.96, True, 0, 1, broken=True)
            g.bones(a["bone"], (0.0, d * 0.10, -DEEP + 0.36), 0.12, 4)
        else:                                                                                      # two ropes and a ladder, for whoever has to get out again
            for x in (-0.55, -0.20):
                wo.block((0.045, 0.035, 2.0), (x, y1 - 0.30, -DEEP + 0.92), 0.006, (-0.22, 0, 0), 0)
            for c in range(6):
                wo.tube([(-0.55, y1 - 0.30 + 0.22 * (0.30 * c - 0.72), -DEEP + 0.20 + 0.30 * c), (-0.20, y1 - 0.30 + 0.22 * (0.30 * c - 0.72), -DEEP + 0.20 + 0.30 * c)], 0.014, 6, 0)
        a.spot("hole", 0, 0, 0, (0, -1), w, d)
        a.beside(((-12, -12, -0.5), (x0, 12, 0)), ((x1, -12, -0.5), (12, 12, 0)), ((x0, y1, -0.5), (x1, 12, 0)), ((x0, -12, -0.5), (x1, y0, 0)), floor=False)
    a = k.piece("dug earth")                                                                       # what came out of it
    up = dome(a["earth"], 1.9, 3.0, 0.72, 21, n=(14, 20), rough=0.09)
    rocks(a, 30, (0.75, 1.2), up, (0.05, 0.17))
    g.skull(a["bone"], (0.42, 0.62, up(0.42, 0.62) + 0.05), (0.25, 0.15, -0.7))
    spade(a["wood iron"], (0.05, -0.35, up(0.05, -0.35)))
    a.hull.mesh("ground", "EARTH", [(u * 0.92, v * 1.42, -0.2) for u, v in ((1, -1), (1, 1), (-1, 1), (-1, -1))] + [(u * 0.42, v * 0.80, 0.66) for u, v in ((1, -1), (1, 1), (-1, 1), (-1, -1))],
                [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)])
    a.beside()


# ---------------------------------------------------------------------------------------------------- round the whole yard

def footing(p, wide, at=(0, 0, 0), deep=0.36, down=UNDER, turn=None):
    """The foot of a wall, under the ground: larger stones, of which something shows only where the ground falls away."""
    n = max(1, int(round(down / 0.56)))
    R = np.eye(3) if turn is None else rot(*turn)
    kit.wall(p, wide, down, np.array([-wide / 2, 0.015, -down]) @ R.T + np.asarray(at, float), turn, down / n, deep, bevel=0.034, rough=0.025)


def coping(p, wide, y, z, deep=0.80, high=0.14, x0=None, turn=0.0, at=(0, 0, 0)):
    """The stones along the top of a wall."""
    n, R = max(1, int(round(wide / 0.88))), rot(0, 0, turn)
    x0 = -wide / 2 if x0 is None else x0
    for i in range(n):
        p.block((wide / n - 0.012, deep, high), np.array([x0 + (i + 0.5) * wide / n, y, z + high / 2 + p.rng.normal(0, 0.004)]) @ R.T + np.asarray(at, float), 0.035, R @ rot(0, 0, p.rng.normal(0, 0.008)), 0, 0.5)


def courses(p, high, course, y, deep, wide=SPAN, rough=0.030):
    """A wall that has come down in part: as many courses high as ``high`` says for each of its equal parts, every course laid from end to end."""
    L = wide / len(high)
    for r in range(max(high)):
        j = 0
        while j < len(high):
            m = j
            while m < len(high) and high[m] > r:
                m += 1
            if m > j:
                # (its last stone is not cut off where the course above ends)
                long = (m - j) * L + (p.rng.uniform(-0.12, 0.10) if m < len(high) else 0.0)
                kit.wall(p, long, course, (-wide / 2 + j * L, y, r * course), None, course, deep, bevel=0.034, rough=rough)
            j = m + 1


def edge(k):
    top = 6 * COURSE
    for i in range(3):
        a = k.piece(f"yard wall {i + 1}")
        w, rng = a["yard"], a.rng
        if i < 2:
            kit.wall(w, SPAN, top, (-HALF, 0, 0), None, COURSE, 0.36, bevel=0.032, rough=0.030)
            coping(w, SPAN, 0.32, top - 0.06)
            w.block((SPAN, 0.42, 0.10), (0, 0.32, top + 0.11), 0.03)
            if i == 1:                                                                             # a buttress in the middle of it
                for z, s, h in ((-0.25, 0.86, 2.0), (1.35, 0.66, 1.4)):
                    w.block((0.80, s, h), (0, -s / 2 + 0.12, z), 0.035)
                w.block((0.86, 0.60, 0.13), (0, -0.16, 2.08), 0.03, (0.45, 0, 0))
                a.hull.box("walls", "STONE", (0, -0.24, -UNDER), (0.80, 0.50, UNDER + 2.0))
        else:                                                                                      # its top has come down, and lies before it
            courses(w, (6, 6, 5, 4, 4, 4, 5, 5), COURSE, 0.0, 0.36)
            for j, n in ((1, 6), (2, 5), (4, 4), (7, 5)):
                w.block((SPAN / 8 - 0.02, 0.60, 0.34), (-HALF + (j + 0.5) * SPAN / 8, 0.32, n * COURSE + 0.17), 0.045, (0, 0, rng.normal(0, 0.05)), 0, 0.6)
            g.rubble(a["pebble"], (0.4, -0.42, -0.02), 0.95, 15, (0.06, 0.34), 0, 0.10)
        footing(w, SPAN)
        w.block((SPAN, 0.28, top + UNDER - (0.05 if i < 2 else 0.9)), (0, 0.50, (top - UNDER - (0.05 if i < 2 else 0.9)) / 2), 0.012, seed=0.4)
        a.hull.box("walls", "STONE", (0, 0.32, -UNDER), (SPAN, 0.66, UNDER + top + (0.12 if i < 2 else -0.55)))
        a.beside(((-HALF - 4.2, 0, -2), (-HALF, 0.7, 2.6)), ((HALF, 0, -2), (HALF + 4.2, 0.7, 2.6)))
    a = k.piece("yard fence")                                                                      # iron on a low wall: one sees the land beyond
    w, ir = a["yard"], a["iron"]
    kit.wall(w, SPAN, 0.84, (-HALF, 0, 0), None, COURSE, 0.50, bevel=0.032, rough=0.020)
    coping(w, SPAN, 0.25, 0.80, 0.62, 0.13)
    footing(w, SPAN, deep=0.50)
    g.railing(ir, (-HALF + 0.02, 0.25, 0.92), (HALF - 0.02, 0.25, 0.92), 1.62, 0, 0.165, 0.02, 0.03)
    a.hull.box("walls", "STONE", (0, 0.25, -UNDER), (SPAN, 0.50, UNDER + 0.93))
    for x in (-2.05, -0.7, 0.7, 2.05):
        a.hull.box("railings", "METAL", (x, 0.25, 0.9), (0.06, 0.06, 1.8))
    a.hull.box("railings", "METAL", (0, 0.25, 2.30), (SPAN, 0.04, 0.07), under=True)
    a.beside(((-HALF - 4.2, 0, -2), (-HALF, 0.5, 0.9)), ((HALF, 0, -2), (HALF + 4.2, 0.5, 0.9)))
    for i in range(2):
        a = k.piece(f"yard pillar {i + 1}")
        w = a["yard"]
        for z, s, h in ((-1.35, 1.02, 3.3), (1.35, 0.84, 2.7), (2.74, 1.00, 0.16), (2.88, 0.80, 0.12)):
            w.block((s, s, h), (0, 0.32, z), 0.035)
        if i:
            g.urn(w, (0, 0.32, 2.94), 1.4)
        else:
            gy.spire(w, (0, 0.32, 2.94), 0.50, 0.62, 4, 0, math.pi / 4)
        a.hull.box("walls", "STONE", (0, 0.32, -3.0), (0.92, 0.92, 5.95))
        a.beside(((-4.2, 0, -2), (-0.45, 0.7, 2.6)), ((0.45, 0, -2), (4.2, 0.7, 2.6)))
    gates(k)


def gateway(a, w, face):
    """The way through, and the dark behind it, as in kit_crypt.py: a slab of its own closes it."""
    wide, spring, rise = GATE
    g.doorway(w, face, wide, spring, 0, 2)
    g.tunnel(w, wide + 0.04, spring, rise + 0.02, 1.10, 0, (0, face + 0.02, 0), 0.0, 3)
    a["dark"].add([(-1.4, face + 1.10, 0), (1.4, face + 1.10, 0), (1.4, face + 1.10, 4.6), (-1.4, face + 1.10, 4.6)], [(0, 1, 2, 3)], 0, seed=0.0)
    w.block((2.60, 1.6, 0.6), (0, face + 0.42, -0.30), 0.02)
    a.hull.box("walls", "STONE", (0, face + 0.70, -0.3), (wide + 0.4, 0.8, 6.6))
    a.hull.box("walls", "STONE", (0, face + 0.2, 3.7), (wide + 0.4, 0.4, 2.6), under=True)
    a.hull.box("steps", "STONE", (0, face + 0.05, -0.5), (2.6, 0.9, 0.51))
    a.spot("gate", 0, face - 0.10, 0, (0, -1))


def flanks(a, w, x, high=6 * COURSE):
    """The wall to both sides, as far as a gate's piece goes (two SPAN in all)."""
    L = SPAN - x
    for s in (-1, 1):
        m = s * (x + L / 2)
        kit.wall(w, L, high, (m - L / 2, 0, 0), None, COURSE, 0.36, bevel=0.032, rough=0.030)
        footing(w, L, (m, 0, 0))
        coping(w, L, 0.32, high - 0.06, x0=m - L / 2)
        w.block((L, 0.42, 0.10), (m, 0.32, high + 0.11), 0.03)
        w.block((L, 0.28, high + UNDER - 0.05), (m, 0.50, (high - UNDER - 0.05) / 2), 0.012, seed=0.4)
        a.hull.box("walls", "STONE", (m, 0.32, -UNDER), (L, 0.66, UNDER + high + 0.12))


def gates(k):
    a = k.piece("yard gate")                                                                       # a house front of stone with a cross on it
    w, face = a["yard"], -0.10
    flanks(a, w, 3.10)
    wide, spring, rise = GATE
    kit.wall(w, 5.4, 4.62, (-2.7, face, 0), None, COURSE, 1.10, g.arched(2.7, wide, spring, rise), bevel=0.028, rough=0.015)
    gateway(a, w, face)
    w.slab([(-2.82, 0), (2.82, 0), (2.82, 0.16), (0.0, 2.10), (-2.82, 0.16)], 1.06, 0.03, (0, face + 0.55, 4.60))
    for s in (-1, 1):
        t = math.atan2(2.10 - 0.16, 2.82)
        for i in range(5):
            q = np.array([s * (2.82 * (1 - (i + 0.5) / 5)), 0, 4.60 + 0.16 + (2.10 - 0.16) * (i + 0.5) / 5])
            w.block((math.hypot(2.82, 1.94) / 5 - 0.012, 1.30, 0.15), q + [0, face + 0.55, 0.05], 0.03, (0, s * t, 0), 0, 0.5)
        for z, b, h in ((-0.45, 0.95, 2.1), (1.75, 0.78, 3.2), (3.42, 0.90, 0.16)):                 # a buttress to each side
            w.block((b, b * 1.5, h), (s * 3.02, face + 0.42, z), 0.035)
        gy.spire(w, (s * 3.02, face + 0.42, 3.50), 0.52, 1.5, 4, 0, math.pi / 4)
        a.hull.box("walls", "STONE", (s * 3.02, face + 0.42, -1.4), (0.90, 1.30, 5.1))
        a.hull.box("walls", "STONE", (s * 2.05, face + 0.55, -1.4), (1.30, 1.1, 6.6))
        w.block((1.60, 0.9, 1.4), (s * 2.0, face + 0.52, -0.72), 0.03)
    a.hull.box("walls", "STONE", (0, face + 0.55, 5.0), (3.6, 1.0, 1.1), under=True)
    g.cross(w, (0, face + 0.55, 6.62), 1.25, (0, 0, 0), 0, ring=True)
    a.beside(((-4.2, 0.1, -2), (-1.3, 1.4, 5)), ((1.3, 0.1, -2), (4.2, 1.4, 5)))

    a = k.piece("yard gate tower")                                                                 # a square tower that is seen from afar, fires burning on it
    w, face, high, half = a["yard"], -0.10, 23 * COURSE, 2.55
    flanks(a, w, 2.75)
    kit.wall(w, 2 * half, high, (-half, face, 0), None, COURSE, 0.80, [(p - 2.7 + half, q - 2.7 + half, c, d) for p, q, c, d in g.arched(2.7, wide, spring, rise)] + [(half - 0.17, half + 0.17, 5.45, 7.10)], bevel=0.028, rough=0.015)
    for s in (-1, 1):                                                                              # its sides, as far as they are seen over the wall
        kit.wall(w, 3.0, high - 5 * COURSE, np.array([s * half, face + (3.05 if s < 0 else 0.05), 5 * COURSE]), (0, 0, s * math.pi / 2), 2 * COURSE, 0.5, bevel=0.034, rough=0.015)
        w.block((0.5, 3.0, 5 * COURSE + UNDER), (s * (half - 0.25), face + 1.55, (5 * COURSE - UNDER) / 2), 0.02)
        for z, b, h in ((-0.30, 0.92, 3.0), (2.55, 0.76, 2.8), (3.98, 0.86, 0.14)):
            w.block((b, b, h), (s * (half - 0.10), face - 0.05, z), 0.035)
        a.hull.box("walls", "STONE", (s * (half - 0.10), face - 0.05, -1.6), (0.80, 0.80, 5.6))
        a.hull.box("walls", "STONE", (s * (wide / 2 + half) / 2, face + 1.5, -1.6), (half - wide / 2 + 0.02, 3.0, high + 1.6))
    gateway(a, w, face)
    a["dark"].block((2 * half - 1.3, 2.2, high - 5.0), (0, face + 1.75, 4.9 + (high - 5.0) / 2), 0.01)
    a["dark"].add([(-0.4, face + 0.62, 5.2), (0.4, face + 0.62, 5.2), (0.4, face + 0.62, 7.4), (-0.4, face + 0.62, 7.4)], [(0, 1, 2, 3)], 0, seed=0.0)
    a["window"].add([(-0.17, face + 0.60, 5.46), (0.17, face + 0.60, 5.46), (0.17, face + 0.60, 7.14), (-0.17, face + 0.60, 7.14)], [(0, 1, 2, 3)], 0, UV=[[(0.3, 0.2), (0.5, 0.2), (0.5, 0.6), (0.3, 0.6)]], N=np.tile([0, -1.0, 0], (4, 1)), seed=0.0)
    a.hull.box("walls", "STONE", (0, face + 1.5, 3.7), (wide, 3.0, high - 3.7), under=True)
    for z, out, h in ((4.72, 0.12, 0.20), (high - 0.06, 0.24, 0.26)):                               # two bands round it, and battlements
        for y in (face, face + 3.1):
            w.block((2 * half + 2 * out, 0.5, h), (0, y + (0.25 - out if y == face else -0.25 + out), z), 0.04)
        for s in (-1, 1):
            w.block((0.5, 2.6 + 2 * out, h), (s * (half - 0.25 + out), face + 1.55, z), 0.04)
    for i in range(4):
        x = -half - 0.12 + 0.42 + i * (2 * half + 0.24 - 0.84) / 3
        for y in (face - 0.02, face + 3.02):
            w.block((0.84, 0.46, 0.86), (x, y + (0.06 if y < 1 else -0.06), high + 0.48), 0.04)
    for y in (1.0, 2.05):
        for s in (-1, 1):
            w.block((0.46, 0.66, 0.86), (s * (half - 0.06), face + y, high + 0.48), 0.04)
    f = []
    g.brazier(a["iron coal wax wood"], (0, face + 0.95, high + 0.15), 0, 1, f, 1.25)
    a.fire(f, 150.0, (0, -0.75, 0.75))
    a.beside(((-4.2, 0.1, -2), (-1.3, 1.4, 5)), ((1.3, 0.1, -2), (4.2, 1.4, 5)))


# ----------------------------------------------------------------------------------------------------- within the yard

def inner(k):
    for i, hs in enumerate(((3, 3, 3, 3), (3, 3, 2, 1), (2, 1, 0, 0))):                             # a wall as high as one's belt, whole and fallen
        a = k.piece(f"low wall {i + 1}")
        w, rng, L = a["yard"], a.rng, SPAN / 4
        courses(w, [n for n in hs for _ in range(2)], 0.34, -0.26, 0.52, rough=0.018)
        for j, n in enumerate(hs):
            x = -HALF + j * L
            if n:
                a.hull.box("low walls", "STONE", (x + L / 2, 0, -0.9), (L, 0.54, 0.9 + n * 0.34 + (0.12 if n == 3 else 0.0)))
            if n == 3:
                coping(w, L, 0.0, n * 0.34 - 0.02, 0.62, 0.13, x)
            elif n:
                for c in range(2):
                    if rng.random() < 0.55:
                        w.block((L / 2 - 0.04, 0.46, 0.28), (x + (0.25 + 0.5 * c) * L, 0, n * 0.34 + 0.14), 0.045, (0, 0, rng.normal(0, 0.06)), 0, 0.6)
        kit.wall(w, SPAN, 0.9, (-HALF, -0.28, -0.9), None, 0.45, 0.56, bevel=0.034, rough=0.018)
        if i:
            g.rubble(a["pebble"], (0.9, -0.45, -0.03), 0.95, 13, (0.05, 0.30), 0, 0.06)
            g.rubble(a["pebble"], (1.1, 0.50, -0.03), 0.80, 8, (0.05, 0.26), 0, 0.05)
        a.beside()
    for i, (lean, gone) in enumerate(((0.02, 0.04), (0.10, 0.20))):
        a = k.piece(f"railing {i + 1}")
        q = HALF / 2
        g.railing(a["iron"], (-q + 0.02, 0, 0), (q - 0.02, 0, 0), 1.38, 0, 0.155, lean, gone)
        for x in (-1.0, -0.34, 0.34, 1.0):
            a.hull.box("railings", "METAL", (x, 0, -0.3), (0.06, 0.06, 1.75))
        for z in (0.16, 1.20):
            a.hull.box("railings", "METAL", (0, 0, z), (HALF, 0.04, 0.07), under=True)
        a.beside()
    a = k.piece("railing post")
    p = a["grave"]
    for z, s, h in ((-0.30, 0.66, 1.2), (0.95, 0.52, 1.4), (1.70, 0.68, 0.14)):
        p.block((s, s, h), (0, 0, z), 0.03)
    g.urn(p, (0, 0, 1.77), 1.1)
    a.hull.box("railings", "STONE", (0, 0, -0.8), (0.60, 0.60, 2.75))
    a.beside()
    a = k.piece("railing gate")                                                                    # its two wings stand open
    ir = a["iron"]
    for s in (-1, 1):
        d = np.array([-s * 0.24, 0.97, 0.0])
        p0 = np.array([s * 1.02, 0.0, 0.03])
        g.railing(ir, p0, p0 + d * 0.98, 1.62, 0, 0.13, 0.0, 0.0)
        q = p0 + d * 0.49
        a.hull.box("railings", "METAL", (q[0], q[1], 0), (0.05, 0.98, 1.75), math.atan2(d[1], d[0]) - math.pi / 2)
    a.beside()
    a = k.piece("fallen slab")                                                                     # off some tomb, leaning on what is left of it
    p = a["grave"]
    p.block((1.25, 0.85, 0.75), (0, 0.55, 0.10), 0.05, (0.05, 0.08, 0.1))
    p.block((1.10, 2.05, 0.17), (0.05, -0.35, 0.42), 0.03, (0.36, 0.03, 0.06))
    g.rubble(a["pebble"], (0.2, 0.4, -0.03), 1.0, 16, (0.05, 0.28), 0, 0.10)
    a.hull.box("tombs", "STONE", (0, 0.55, -0.4), (1.25, 0.85, 0.85))
    a.hull.prism("tombs", "STONE", [(-0.50, -1.30), (0.60, -1.30), (0.60, 0.60), (-0.50, 0.60)], -0.3, np.array([0.12, 0.12, 0.88, 0.88]))
    a.beside()


# -------------------------------------------------------------------------------------------------------------- lights

def lights(k):
    a, f = k.piece("crook lantern"), []
    gy.lantern(a["iron glass wax"], (0, 0, 0), f, 2.25, (0.42, -0.05), 0, 1)
    a["iron glass wax"].tube([(0, 0, -0.6), (0, 0, 0.1)], 0.022, 8, 0)
    a.candles(f, 46.0, 0.05, "lantern")
    a.hull.post("lanterns", "METAL", (0, 0, -0.5), 0.05, 2.75, 4)
    a.beside()
    a, f = k.piece("lantern stone"), []                                                            # one set down on a stone
    a["pebble"].add(*great((0.85, 0.62, 0.62), 377, 0.08), 0, (0, 0, -0.2), (0.04, 0.02, 0.3))
    gy.lamp_house(a["iron glass wax"], (0.05, -0.02, 0.425), f, 0, 1)
    a.candles(f, 26.0, 0.05, "lantern")
    a.hull.box("stones", "STONE", (0, 0, -0.3), (0.74, 0.54, 0.72), 0.3)
    a.beside()
    a, f = k.piece("lantern of the dead"), []                                                      # a slim tower with a fire at its top, to be seen from afar
    p = a["yard"]
    for s, z, h in ((2.10, -0.50, 1.24), (1.62, 0.28, 0.34), (1.26, 0.80, 0.70)):
        p.block((s, s, h), (0, 0, z), 0.035)
    p.block((1.40, 1.40, 0.14), (0, 0, 1.20), 0.03)
    for i in range(8):                                                                             # its shaft: eight-sided, course by course
        p.turned([(0.50, 0.0), (0.50, 0.398)], (0, 0, 1.27 + 0.40 * i), 8, 0, spin=math.pi / 8, flat=True)
    p.turned([(0.50, 0.0), (0.66, 0.10), (0.70, 0.24), (0.62, 0.26)], (0, 0, 4.47), 8, 0, spin=math.pi / 8, flat=True)
    for i in range(8):
        t = i * math.pi / 4 + math.pi / 8
        p.block((0.15, 0.17, 0.98), (0.52 * math.cos(t), 0.52 * math.sin(t), 5.20), 0.015, (0, 0, t))
    p.turned([(0.62, 0.0), (0.72, 0.06), (0.72, 0.18), (0.60, 0.22), (0.30, 1.05), (0.05, 1.62)], (0, 0, 5.68), 8, 0, spin=math.pi / 8, flat=True)
    g.cross(p, (0, 0, 7.18), 0.75, (0, 0, 0), 0, ring=False)
    g.brazier(a["iron coal wax wood"], (0, 0, 4.20), 0, 1, f, 0.62)
    a.fire(f, 120.0, (0, 0, 0.35))
    a.hull.box("lanterns", "STONE", (0, 0, -1.0), (2.10, 2.10, 1.12))
    a.hull.box("lanterns", "STONE", (0, 0, 0.12), (1.62, 1.62, 0.33))
    a.hull.box("lanterns", "STONE", (0, 0, 0.45), (1.30, 1.30, 0.82))
    a.hull.post("lanterns", "STONE", (0, 0, 1.27), 0.50, 3.45)
    a.hull.post("lanterns", "STONE", (0, 0, 5.70), 0.62, 1.1)
    a.beside()
    a = k.piece("signpost")                                                                        # where ways part
    wo = a["wood iron"]
    wo.block((0.13, 0.13, 2.95), (0, 0, 0.88), 0.012, (0.03, -0.04, 0.2), 0)
    for z, t, L in ((2.10, 0.35, 0.98), (1.82, 2.25, 0.86), (1.55, -1.30, 0.92)):
        R = rot(0, a.rng.normal(0, 0.05), t)
        wo.slab([(0.0, -0.10), (L * 0.84, -0.10), (L, 0.0), (L * 0.84, 0.10), (0.0, 0.10)], 0.035, 0.006, np.array([-0.18, 0, 0]) @ R.T + [0, 0, z], R, 0)
    a.hull.post("wood", "WOOD", (0, 0, -0.4), 0.08, 2.75, 4)
    a.beside()


# -------------------------------------------------------------------------------------------------- houses for the dead

def houses(k):
    a, f = k.piece("mausoleum"), []                                                                # a gable, two columns, a barred door with light behind it
    p = a["grave slate cold wood iron dark"]
    gy.mausoleum(p, (0, 0, -0.05), 0.0)
    p.block((4.4, 5.1, 1.5), (0, 0, -0.80), 0.05, mat=0)
    for i in range(3):
        a.hull.box("houses", "STONE", (0, 0, -1.2 if i == 0 else 0.0), (4.3 - 0.5 * i, 5.0 - 0.5 * i, (1.2 if i == 0 else 0.0) + 0.2 * (i + 1) - 0.05))
    a.hull.box("houses", "STONE", (0, 0.45, 0.3), (3.0, 3.0, 2.9))
    for s in (-1, 1):
        a.hull.box("houses", "STONE", (s * 1.18, -1.55, 0.4), (0.42, 0.42, 2.7))
    a.hull.box("houses", "STONE", (0, -0.05, 3.05), (3.6, 4.2, 0.45), under=True)
    a.hull.mesh("roofs", "STONE", [(-1.85, -2.2, 3.5), (1.85, -2.2, 3.5), (0, -2.2, 4.7), (-1.85, 2.1, 3.5), (1.85, 2.1, 3.5), (0, 2.1, 4.7)], [(0, 1, 2), (5, 4, 3), (1, 4, 5, 2), (3, 0, 2, 5)])
    g.candles(a["wax"], (0.72, -1.45, 0.55), 7, 0.17, 0, f)
    a.candles(f, 15.0)
    a.beside()

    a, f = k.piece("rotunda"), []                                                                  # eight columns round one who mourns, a dome over them
    p = a["grave slate"]
    R = 1.85
    for i in range(3):
        r, z = 2.95 - 0.36 * i, 0.19 * i
        n = 14 - 2 * i
        for j in range(n):
            t0, t1 = 2 * math.pi * j / n + 0.1 * i, 2 * math.pi * (j + 1) / n + 0.1 * i
            q = [(r * math.cos(t0), r * math.sin(t0)), (r * math.cos(t1), r * math.sin(t1)), ((r - 0.75) * math.cos(t1), (r - 0.75) * math.sin(t1)), ((r - 0.75) * math.cos(t0), (r - 0.75) * math.sin(t0))]
            c = np.mean(q, 0)
            V = np.array([(c[0] + (x - c[0]) * 0.994, c[1] + (y - c[1]) * 0.994, h) for h in (z - (0.9 if i == 0 else 0.0), z + 0.185) for x, y in q])
            p.add(*g._flat(V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]), 0, N=g._flat_n(V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]))
        a.hull.post("houses", "STONE", (0, 0, z - (0.9 if i == 0 else 0.0)), r - 0.03, (0.9 if i == 0 else 0.0) + 0.185, 12)
    p.turned([(0.0, 0.0), (1.55, 0.0), (1.55, 0.02), (0.0, 0.02)], (0, 0, 0.555), 24, 0, flat=True, seed=0.6)
    top = 0.57
    for i in range(8):
        t = i * math.pi / 4 + math.pi / 8
        g.shaft(p, (R * math.cos(t), R * math.sin(t), top), 2.60, 0.155)
        a.hull.box("houses", "STONE", (R * math.cos(t), R * math.sin(t), top), (0.34, 0.34, 2.7), t)
    z = top + 2.72
    p.turned([(1.62, 0.0), (2.12, 0.0), (2.12, 0.16), (2.18, 0.20), (2.18, 0.34), (2.30, 0.42), (2.30, 0.52), (2.05, 0.56), (1.62, 0.56)], (0, 0, z), 32, 0, flat=False, seed=0.45)
    q = np.linspace(0, math.pi / 2, 9)
    p.turned([(1.98 * math.cos(t), 0.54 + 1.55 * math.sin(t)) for t in q[:-1]] + [(0.16, 2.09), (0.16, 2.22), (0.10, 2.30), (0.17, 2.45), (0.0, 2.62)], (0, 0, z), 32, 1, seed=0.5)
    p.turned([(0.0, 1.95), *[(1.72 * math.cos(t), 0.30 + 1.62 * math.sin(t)) for t in q[::-1][1:]], (1.72, 0.0)], (0, 0, z), 24, 0, seed=0.5)
    a.hull.post("houses", "STONE", (0, 0, z), 2.2, 0.56, 12)
    a.hull.mesh("roofs", "STONE", [(2.0 * math.cos(t), 2.0 * math.sin(t), z + 0.56) for t in np.linspace(0, 2 * math.pi, 9)[:-1]] + [(0, 0, z + 2.3)], [(i, (i + 1) % 8, 8) for i in range(8)])
    a.hull.mesh("roofs", "STONE", [(2.0 * math.cos(t), 2.0 * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 9)[:-1]], [tuple(range(8))[::-1]])
    g.mourner(a["grave"], (0, 0, top), 0.0, 1.05, 0, faces=4200, flames=f, wax=a["wax"])
    a.candles(f, 22.0)
    a.hull.box("statues", "STONE", (0, 0, top), (0.95, 0.95, 0.42))
    a.hull.post("statues", "STONE", (0, 0, top + 0.42), 0.38, 1.8)
    a.beside()

    a, f = k.piece("pyramid"), []                                                                  # steep, of great blocks, a door in it nobody has opened for long
    p, rng = a["yard"], a.rng
    n, W, H = 13, 2.75, 0.46
    for i in range(n):
        half = W * (1 - i / (n + 0.6))
        z = i * H
        m = max(1, int(round(2 * half / 1.05)))
        for s in range(4):
            t = s * math.pi / 2
            for j in range(m):
                u = -half + (j + 0.5) * 2 * half / m
                if s == 0 and i < 5 and abs(u) < 0.95:
                    continue
                p.block((2 * half / m - 0.01, 0.62, H - 0.008), np.array([u, -half + 0.31 + rng.normal(0, 0.008), z + H / 2]) @ rot(0, 0, t).T, 0.035, (0, 0, t), 0, 0.5)
    p.block((5.8, 5.8, 1.3), (0, 0, -0.62), 0.05)
    p.block((0.34, 0.34, 0.62), (0, 0, n * H + 0.2), 0.05)
    q = -W - 0.10
    for s in (-1, 1):
        p.block((0.46, 0.95, 2.05), (s * 0.90, q + 0.42, 1.02), 0.03)
    p.block((2.55, 1.05, 0.40), (0, q + 0.42, 2.24), 0.035)
    p.slab([(-1.35, 0), (1.35, 0), (0, 0.72)], 0.95, 0.03, (0, q + 0.42, 2.44))
    a["dark"].add([(-0.70, q + 0.40, 0), (0.70, q + 0.40, 0), (0.70, q + 0.40, 2.05), (-0.70, q + 0.40, 2.05)], [(0, 1, 2, 3)], 0, seed=0.0)
    a["carved"].block((1.30, 0.16, 1.98), (0, q + 0.34, 0.99), 0.03, None, 0, 0.4)
    g.skull(a["carved"], (0, q + 0.22, 1.45), (0, 0, 0), 1.25, 0, 800, False)
    for s in (-1, 1):
        for z in (0.45, 1.05, 1.65):
            a["iron"].block((0.12, 0.05, 0.05), (s * 0.60, q + 0.23, z), 0.008)
    p.block((2.6, 0.75, 0.24), (0, q - 0.20, 0.05), 0.03)
    for i in range(0, n, 2):
        half = W * (1 - i / (n + 0.6))
        a.hull.box("houses", "STONE", (0, 0, i * H - (1.3 if i == 0 else 0)), (2 * half, 2 * half, 2 * H + (1.3 if i == 0 else 0)))
    a.hull.box("houses", "STONE", (0, q + 0.42, -0.4), (2.4, 0.95, 2.85))
    a.hull.box("houses", "STONE", (0, q - 0.20, -0.4), (2.6, 0.75, 0.57))
    for s in (-1, 1):
        g.candles(a["wax"], (s * 1.02, q - 0.30, 0.17), 5, 0.13, 0, f)
    a.candles(f, 20.0, 0.25)
    a.beside()

    a = k.piece("chapel")                                                                          # shut, with light in its windows; its door is at 0, 0
    c = a["chapel slate window wood iron dark"]
    gy.chapel(c, (0.0, 0.0), 0.03)
    a["yard"].block((10.4, 20.4, 1.2), (0, 10.0, -0.62), 0.04)
    a["yard"].block((5.6, 5.6, 1.2), (-7.05, 2.2, -0.62), 0.04)
    W, E, top, L = 4.7, 6.8, 13.4, 19.0
    a.hull.box("chapel", "STONE", (0, L / 2 + 0.2, -1.2), (2 * W, L + 0.5, E + 1.2))
    a.hull.mesh("roofs", "STONE", [(u, b, w) for b in (0, L + 0.4) for u, w in ((-W - 0.3, E - 0.2), (W + 0.3, E - 0.2), (0, top))], [(0, 1, 2), (5, 4, 3), (1, 4, 5, 2), (3, 0, 2, 5)])
    for s in (-1, 1):
        for y in (0.1, L + 0.4):
            a.hull.box("chapel", "STONE", (s * W, y, -1.2), (0.95, 1.15, 9.0))
        for i in range(6):
            a.hull.box("chapel", "STONE", (s * (W + 0.45), 1.2 + i * 3.3, -1.2), (1.1, 0.75, 5.8))
    tx, ty, tw = -W - 2.35, 2.2, 2.45
    a.hull.box("chapel", "STONE", (tx, ty, -1.2), (2 * tw + 0.5, 2 * tw + 0.5, 17.7))
    a.hull.box("chapel", "STONE", (tx, ty, 16.5), (3.4, 3.4, 6))
    a.hull.prism("steps", "STONE", [(-2.1, -1.25), (2.1, -1.25), (1.7, -0.2), (-1.7, -0.2)], -0.3, np.array([0.0, 0.0, 0.36, 0.36]))
    a.hull.box("steps", "STONE", (0, -0.05, -0.1), (3.2, 0.35, 0.46))
    warm = lambda x, y, z, w, s=0.6: a.lamps.append((np.array([x, y, z], float), (1.0, 0.55, 0.22), w * FIRES, "glow", {"size": s}))
    warm(0, -1.6, 7.2, 130)
    warm(3, -1.4, 2.6, 60)
    warm(-3, -1.4, 2.6, 60)
    warm(0, L + 2.2, 4.6, 120)
    for s in (-1, 1):
        for y in (4.5, 11.1, 16.0):
            if not (s < 0 and y < 5):
                warm(s * (W + 1.5), y, 3.0, 46)
    ir = a["iron glass wax"]
    for s in (-1, 1):
        f = []
        q = np.array([s * 1.95, -0.10, 2.55])
        ir.tube([q, q + [0, -0.20, 0.10], q + [0, -0.38, 0.02]], [0.016, 0.014, 0.010], 7, 0)
        gy.lamp_house(ir, q + [0, -0.38, -0.32], f, 0, 1)
        a.candles(f, 30.0, 0.05, "lantern")
    a.beside()


# --------------------------------------------------------------------------------------------------------------- trees

def yew(a, height, wide, seed):
    """An evergreen as graveyards have them: a dark column of sprays that hang down, round a trunk one hardly sees."""
    p, rng = a["needles tree"], np.random.default_rng(seed)
    p.tube([(0, 0, -0.5), (0.03, 0, 0.6), (0.0, 0.05, height * 0.5), (0.02, 0, height * 0.9)], [0.24, 0.19, 0.12, 0.03], 9, 1)
    for i in range(6):
        t = i * 1.047 + rng.uniform(-0.3, 0.3)
        d = np.array([math.cos(t), math.sin(t), 0])
        p.tube([d * 0.05 + [0, 0, 0.5], d * 0.25 + [0, 0, 0.10], d * 0.62 + [0, 0, -0.12]], [0.13, 0.10, 0.03], 6, 1)
    # what is behind the sprays: something dark
    q = np.linspace(0, 1, 9)
    out = lambda u: wide * 0.5 * (np.minimum(1, u * 6 + 0.45)) * (1 - u) ** 0.62
    V, F = kit.lathe([(max(0.0, 0.70 * out(u)), 0.75 + u * (height - 0.9)) for u in q[:-1]] + [(0.0, height - 0.3)], 12)
    V = V * (1 + 0.10 * noise(V, 1.6, 2, seed)[:, None] * [1, 1, 0])
    p.add(V, F, 0, seed=0.02)
    # each spray: three leaves of a few corners, the middle one longest, bent down at the tip
    lie, faces = [], []
    for w, turn, long in ((0.115, 0.0, 1.0), (0.085, 0.62, 0.78), (0.085, -0.62, 0.78)):
        c, s, o = math.cos(turn), math.sin(turn), len(lie)
        for u, v, z in ((0.0, 0.0, 0.0), (0.40, w, 0.03), (0.40, -w, 0.03), (1.0, 0.0, -0.20)):
            lie.append((u * long * c - v * s, u * long * s + v * c, z * long))
        faces += [(o, o + 2, o + 1), (o + 1, o + 2, o + 3)]
    lie = np.array(lie)
    n = int(1250 * height / 6)
    u = 1 - (1 - (np.arange(n) + 0.5) / n) ** 0.62
    for i in range(n):
        t, z = i * 2.39996 + rng.normal(0, 0.25), 0.62 + u[i] * (height - 0.62)
        r = out(u[i]) * rng.uniform(0.66, 1.0)
        size = rng.uniform(0.34, 0.60) * (0.62 + 0.38 * (1 - u[i]))
        R = rot(0, 0, t) @ rot(rng.normal(0, 0.35), rng.uniform(-0.75, 0.55) - 0.5 * u[i], rng.normal(0, 0.35))
        V = lie * size @ R.T + np.array([math.cos(t) * r * 0.80, math.sin(t) * r * 0.80, z])
        N = unit_rows(V - np.array([0, 0, z - 0.45]))
        p.add(V, faces, 0, N=N, seed=float(rng.random()))
    a.hull.post("trees", "WOOD", (0, 0, -0.4), 0.30, height * 0.6, 6)


def unit_rows(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def trees(k):
    for i, (high, thick, seed, lean) in enumerate(((9.4, 0.36, 4, (0.12, 0)), (8.6, 0.32, 9, (-0.14, 0)), (10.2, 0.39, 6, (0, 0.1)), (7.2, 0.27, 27, (-0.05, 0.08)))):
        a = k.piece(f"dead tree {i + 1}")
        g.tree(a["tree"], (0, 0, 0), high, thick, seed, 0, lean)
        a["tree"].tube([(0, 0, -0.7), (0, 0, 0.0)], thick * 0.95, 10, 0)
        a.hull.post("trees", "WOOD", (0, 0, -0.4), thick * 1.15, 3.6)
        a.beside()
    for i, (high, wide, seed) in enumerate(((6.4, 1.9, 1), (4.6, 1.6, 2))):
        a = k.piece(f"yew {i + 1}")
        yew(a, high, wide, seed)
        a.beside()
    for i in range(2):                                                                             # thorns: nobody goes through there, though everybody sees through
        a = k.piece(f"thorns {i + 1}")
        p, rng = a["tree"], np.random.default_rng(31 + i)
        for j in range(17 if i == 0 else 11):                                                      # each goes up and out, and hangs over at its end
            t = rng.uniform(0, 6.283)
            q = np.array([math.cos(t) * rng.uniform(0.02, 0.35), math.sin(t) * rng.uniform(0.02, 0.35), -0.10])
            g.root(p, q, (math.cos(t) * 0.9, math.sin(t) * 0.9, 1.7), rng.uniform(1.5, 2.6) * (1.0 if i == 0 else 0.70), rng.uniform(0.018, 0.034), 0, 0.42, 0.70, 2)
        a.beside()
    a = k.piece("tree stump")
    p, rng = a["tree"], a.rng
    p.tube([(0, 0, -0.6), (0, 0, 0.1), (0.02, 0, 0.42), (0.03, 0.01, 0.66)], [0.42, 0.40, 0.34, 0.33], 14, 0)
    n = 14
    V = [(0.03 + 0.335 * math.cos(2 * math.pi * j / n), 0.01 + 0.335 * math.sin(2 * math.pi * j / n), 0.655) for j in range(n)]
    a["wood"].add(V, [tuple(range(n))], 0, UV=[[(x, y) for x, y, _ in V]], N=np.tile([0, 0, 1.0], (n, 1)))
    for j in range(8):
        t = j * 0.785 + rng.uniform(-0.25, 0.25)
        d = np.array([math.cos(t), math.sin(t), 0])
        p.tube([d * 0.15 + [0, 0, 0.42], d * 0.42 + [0, 0, 0.14], d * 0.85 + [0, 0, 0.0], d * 1.35 + [0, 0, -0.14]], [0.18, 0.14, 0.08, 0.02], 7, 0)
    a.hull.post("trees", "WOOD", (0, 0, -0.4), 0.38, 1.05, 8)
    a.beside()
    a = k.piece("fallen tree")
    p, rng = a["tree"], np.random.default_rng(8)
    p.tube([(-2.9, 0.05, 0.36), (-1.4, 0.0, 0.40), (0.4, -0.06, 0.38), (2.0, 0.10, 0.30), (3.3, 0.30, 0.26)], [0.40, 0.36, 0.30, 0.20, 0.07], 13, 0)
    for j in range(11):                                                                            # its roots in the air
        t = j * 0.571
        d = np.array([-0.35, math.cos(t), math.sin(t)])
        q = np.array([-2.85, 0.05, 0.40])
        p.tube([q + d * 0.18, q + d * 0.50 + [-0.10, 0, 0], q + d * rng.uniform(0.85, 1.35) + [-0.25, 0, rng.uniform(-0.1, 0.1)]], [0.15, 0.09, 0.012], 6, 0)
    for x, t, L in ((0.9, 0.7, 1.7), (1.6, 2.2, 1.5), (2.3, -0.4, 1.2), (0.2, 1.7, 1.3)):
        g.root(p, (x, 0.02, 0.36), (0.55, math.cos(t), abs(math.sin(t)) + 0.1), L, 0.075, 0, -0.15, 0.40, 3)
    a.hull.prism("trees", "WOOD", [(-3.1, -0.36), (0.6, -0.36), (3.0, 0.05), (3.0, 0.38), (0.6, 0.26), (-3.1, 0.42)], -0.3, np.array([0.72, 0.66, 0.38, 0.38, 0.66, 0.72]))
    a.beside()


# ------------------------------------------------------------------------------------------------ terraces and stairs

STEP = 0.35                                                                  # three of a terrace's courses are one height of it: 1.05 m


def terraces(k):
    for name, wide, high in (("terrace wall", SPAN, 1.05), ("terrace wall short", HALF, 1.05), ("terrace high wall", SPAN, 2.10), ("terrace high wall short", HALF, 2.10)):
        a = k.piece(name)
        w = a["yard"]
        kit.wall(w, wide, high - 0.12, (-wide / 2, 0, 0), None, STEP, 0.42, bevel=0.030, rough=0.022)
        coping(w, wide, 0.26, high - 0.13, 0.66, 0.16)
        footing(w, wide, deep=0.42, down=0.9)
        w.block((wide, 0.10, high + 0.6), (0, 0.46, (high - 0.6) / 2 - 0.10), 0.005, seed=0.3)
        a.hull.box("terraces", "STONE", (0, 0.28, -0.9), (wide, 0.62, 0.9 + high + 0.02))
        a.beside(((-wide / 2 - 3, 0, -1), (-wide / 2, 0.6, high)), ((wide / 2, 0, -1), (wide / 2 + 3, 0.6, high)))
    for name, high in (("terrace post", 1.05), ("terrace high post", 2.10)):                        # at its corners, where two of them meet
        a = k.piece(name)
        w = a["yard"]
        for z, s, h in ((-0.35, 0.94, 1.1), (high / 2 + 0.05, 0.78, high + 0.3), (high + 0.28, 0.92, 0.13), (high + 0.40, 0.72, 0.11)):
            w.block((s, s, h), (0, 0, z), 0.033)
        g.urn(w, (0, 0, high + 0.455), 1.25)
        a.hull.box("terraces", "STONE", (0, 0, -0.9), (0.84, 0.84, high + 1.35))
        a.beside()
    for name, high in (("terrace stair", 1.05), ("terrace high stair", 2.10)):
        a = k.piece(name)
        n, tread, wide, cheek = int(round(high / 0.175)), 0.34, SPAN - 2 * 0.46, 0.44
        stairway(a, wide, high, n, tread, cheek)
        a.beside()
    a = k.piece("paving")                                                                          # old flagstones, some of them gone
    p, rng = a["paving"], a.rng
    x = -HALF
    while x < HALF - 0.05:
        d = min(HALF - x, rng.uniform(0.62, 0.95))
        if HALF - x - d < 0.3:
            d = HALF - x
        y = -HALF
        while y < HALF - 0.05:
            h = min(HALF - y, rng.uniform(0.55, 1.05))
            if HALF - y - h < 0.3:
                h = HALF - y
            if rng.random() < 0.93:
                p.block((d - 0.028, h - 0.028, 0.10), (x + d / 2, y + h / 2, -0.012 + rng.normal(0, 0.007)), 0.022, (rng.normal(0, 0.010), rng.normal(0, 0.010), rng.normal(0, 0.006)), 0, 0.7)
            y += h
        x += d
    a.beside()
    a = k.piece("great cross")                                                                     # on four steps
    p = a["grave"]
    z = g.steps(p, (0, 0, -0.06), (1.7, 1.7), 4, 0.42, 0.21)
    p.block((4.3, 4.3, 1.1), (0, 0, -0.56), 0.04)
    for i in range(4):
        w = 1.7 + 0.84 * (3 - i)
        a.hull.box("cross", "STONE", (0, 0, -1.0 if i == 0 else 0.0), (w, w, (1.0 if i == 0 else 0.0) - 0.06 + 0.21 * (i + 1)))
    for s, h in ((1.02, 0.16), (0.84, 0.62), (0.98, 0.12)):
        p.block((s, s, h), (0, 0, z + h / 2), 0.03)
        z += h
    g.cross(p, (0, 0, z - 0.02), 3.7, (0, 0, 0), 0, ring=True)
    a.hull.box("cross", "STONE", (0, 0, 0.5), (0.95, 0.95, z - 0.5))
    a.hull.box("cross", "STONE", (0, 0, z), (0.34, 0.24, 3.6))
    a.hull.box("cross", "STONE", (0, 0, z + 2.2), (1.9, 0.22, 0.34), under=True)
    for x, y, n in ((-1.15, -1.05, 7), (1.05, -1.2, 6), (0.1, -1.32, 5)):
        f = []
        g.candles(a["wax"], (x, y, 0.57), n, 0.17, 0, f)
        a.candles(f, 11.0)
    a.beside()
    for i in range(3):                                                                             # water that stands after the rain
        a = k.piece(f"puddle {i + 1}")
        t = np.linspace(0, 2 * np.pi, 27)[:-1]
        r = (0.95 + 0.45 * i) * (1 + 0.16 * np.sin(2 * t + i) + 0.10 * np.sin(3 * t + 2.1 * i) + 0.06 * np.sin(5 * t + 1))
        P = np.stack([np.cos(t) * r * 1.25, np.sin(t) * r * 0.8, 0 * t + 0.012], 1)
        a["water"].add(P, [tuple(range(26))], 0, N=np.tile([0, 0, 1.0], (26, 1)), seed=0)
        a.beside()


def stairway(a, wide, high, n, tread, cheek):
    """Up to y = 0, where the high ground begins, from the low side: a low wall to each side, an urn on the foot of each."""
    p, rng, L = a["yard"], a.rng, n * tread
    for i in range(n):
        cuts = np.linspace(-wide / 2, wide / 2, 4 + i % 2) + np.concatenate([[0], rng.uniform(-0.18, 0.18, 2 + i % 2), [0]])
        z = (i + 1) * high / n
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            p.block((x1 - x0 - 0.01, tread + 0.10, 0.24), ((x0 + x1) / 2, -L + (i + 0.5) * tread + 0.03, z - 0.12 + rng.normal(0, 0.004)), 0.025, None, 0, 0.4)
    p.block((wide, 0.62, 0.16), (0, 0.30, high - 0.075), 0.03)
    p.block((wide, L, 0.8), (0, -L / 2, -0.44), 0.02)
    parts = max(2, int(round(L / 1.1)))
    for s in (-1, 1):
        c = s * (wide / 2 + cheek / 2 + 0.01)
        for j in range(parts):
            y0, y1 = -L + j * (L + 0.30) / parts, -L + (j + 1) * (L + 0.30) / parts
            h = high * (j + 1) / parts + 0.42
            p.block((cheek, y1 - y0 - 0.01, h + 0.9), (c, (y0 + y1) / 2, (h - 0.9) / 2), 0.03, None, 0, 0.4)
            p.block((cheek + 0.10, y1 - y0 + 0.05, 0.10), (c, (y0 + y1) / 2, h + 0.04), 0.025, None, 0, 0.4)
            a.hull.box("steps", "STONE", (c, (y0 + y1) / 2, -0.9), (cheek, y1 - y0, h + 0.98))
        g.urn(p, (c, -L + 0.30, high / parts + 0.42 + 0.09), 1.15)
    a.hull.prism("steps", "STONE", [(-wide / 2, -L - tread * 0.4), (wide / 2, -L - tread * 0.4), (wide / 2, 0.02), (-wide / 2, 0.02)], -0.9, np.array([0.0, 0.0, high, high]))
    a.hull.box("steps", "STONE", (0, 0.31, -0.9), (wide, 0.62, 0.9 + high))


# ---------------------------------------------------------------------------------------------- older than all of that

def old(k):
    for i, size in enumerate(((0.90, 0.50, 2.30), (0.78, 0.55, 1.75), (1.05, 0.46, 2.75))):
        a = k.piece(f"menhir {i + 1}")
        a["pebble"].add(*great((size[0], size[1], size[2] + 0.75), 300 + i, 0.22), 0, (0, 0, -0.75), ((0.05, -0.04, 0), (-0.06, 0.03, 0), (0.02, 0.05, 0))[i])
        a.hull.box("standing stones", "STONE", (0, 0, -0.5), (size[0] * 0.90, size[1] * 0.90, size[2] + 0.45))
        a.beside()
    a = k.piece("menhir fallen")
    a["pebble"].add(*great((2.35, 0.95, 0.80), 320, 0.06), 0, (0, 0, -0.24), (0.04, 0.05, 0))
    a.hull.box("standing stones", "STONE", (0, 0, -0.4), (2.10, 0.86, 0.92))
    a.beside()
    a, f = k.piece("dolmen"), []                                                                   # three that stand and one across them, high enough to stoop under
    p = a["pebble"]
    p.add(*great((2.90, 1.90, 0.62), 331, 0.05), 0, (0, 0, 1.52), (0.05, -0.04, 0.1))
    for x, y, s, t, j in ((-1.02, 0.10, (0.52, 1.25, 2.35), 0.1, 34), (1.02, -0.05, (0.50, 1.30, 2.30), -0.1, 35), (0.05, 0.72, (1.35, 0.42, 2.25), 0.0, 36)):
        p.add(*great(s, 300 + j, 0.06), 0, (x, y, -0.72), (0, 0, t))
        a.hull.box("standing stones", "STONE", (x, y, -0.5), (s[0] * 0.92, s[1] * 0.92, 2.08), t)
    a.hull.box("standing stones", "STONE", (0, 0, 1.56), (2.65, 1.70, 0.55), 0.1, under=True)
    g.candles(a["wax"], (0.05, 0.10, 0.0), 8, 0.22, 0, f)
    a.candles(f, 20.0)
    a.beside()
    a, f = k.piece("barrow door"), []                                                              # great stones round a way into a hill; the hill comes from the land
    p = a["pebble"]

    def menhir(x, y, size, j, lean=(0, 0)):
        p.add(*great((size[0], size[1], size[2] + 0.45), 300 + j, 0.20), 0, (x, y, -0.45), (lean[0], lean[1], 0))
        a.hull.box("standing stones", "STONE", (x, y, -0.4), (size[0] * 0.92, size[1] * 0.92, size[2] + 0.32))
    for j, (x, y, s) in enumerate(((-0.95, 0.0, (0.72, 0.62, 2.35)), (0.95, 0.0, (0.72, 0.62, 2.35)), (-1.95, -0.20, (1.05, 0.55, 2.0)), (1.95, -0.20, (1.05, 0.55, 1.9)), (-3.0, -0.60, (0.95, 0.5, 1.5)), (3.0, -0.60, (0.95, 0.5, 1.4)))):
        menhir(x, y, s, 20 + j, (a.rng.normal(0, 0.03), a.rng.normal(0, 0.03)))
    p.add(*great((3.3, 1.05, 0.62), 340, 0.06), 0, (0, -0.02, 2.20))
    p.add(*great((1.30, 0.44, 2.5), 341, 0.05), 0, (0, 0.22, -0.3), (-0.05, 0, 0))
    for s in (-1, 1):
        p.add(*great((0.8, 2.0, 2.4), 343 + s, 0.05), 0, (s * 1.0, 1.0, -0.2))
    p.add(*great((3.0, 2.3, 0.52), 346, 0.06), 0, (0, 1.05, 2.12), (-0.05, 0, 0))
    a.hull.box("standing stones", "STONE", (0, 0.9, -0.4), (2.9, 1.9, 2.9))
    for s in (-1, 1):
        g.candles(a["wax"], (s * 1.05, -0.78, 0.0), 6, 0.16, 0, f)
    a.candles(f, 26.0, 0.25)
    a.beside()


# -------------------------------------------------------------------------------------------------- those who work here

def works(k):
    a, f = k.piece("shed"), []                                                                     # where the diggers keep their things: open in front
    wo, rng = a["wood iron"], a.rng
    W, D = 1.75, 1.15
    for x in (-W, W):
        for y, h in ((-D, 2.45), (D, 2.05)):
            wo.block((0.13, 0.13, h + 0.6), (x, y, (h - 0.6) / 2), 0.012, (0, 0, rng.normal(0, 0.05)), 0)
            a.hull.box("wood", "WOOD", (x, y, -0.4), (0.15, 0.15, h + 0.4))
    for y, h in ((-D, 2.42), (D, 2.02)):
        wo.block((2 * W + 0.4, 0.11, 0.13), (0, y, h), 0.012, None, 0)
    n = 17
    for i in range(n):                                                                             # boards of the roof, of the back, of one side
        x = -W - 0.25 + (i + 0.5) * (2 * W + 0.5) / n
        if i not in (4, 11):
            wo.block(((2 * W + 0.5) / n - 0.014, 2 * D + 0.75, 0.028), (x, 0, 2.325 + rng.normal(0, 0.008)), 0.005, (-0.172, rng.normal(0, 0.012), rng.normal(0, 0.012)), 0)
    for i in range(15):
        x = -W + 0.05 + (i + 0.5) * (2 * W - 0.1) / 15
        if i not in (3, 9):
            wo.block((2 * W / 15 - 0.014, 0.026, rng.uniform(1.8, 2.0)), (x, D + 0.05, 0.98), 0.005, (0, rng.normal(0, 0.012), 0), 0)
    for i in range(9):
        y = -D + 0.1 + (i + 0.5) * (2 * D - 0.1) / 9
        if i != 6:
            wo.block((0.026, 2 * D / 9 - 0.014, 1.95), (-W - 0.05, y, 0.99), 0.005, (rng.normal(0, 0.012), 0, 0), 0)
    a.hull.box("wood", "WOOD", (0, D + 0.05, -0.4), (2 * W, 0.08, 2.4))
    a.hull.box("wood", "WOOD", (-W - 0.05, 0, -0.4), (0.08, 2 * D, 2.4))
    a.hull.prism("wood", "WOOD", [(-W - 0.25, -D - 0.35), (W + 0.25, -D - 0.35), (W + 0.25, D + 0.35), (-W - 0.25, D + 0.35)], 2.10, np.array([2.56, 2.56, 2.14, 2.14]), under=True)
    g.coffin(wo, (0.55, 0.55, 0.03), (0, 0, math.pi / 2), 0.98, True, 0, 1)
    g.coffin(wo, (0.60, 0.52, 0.50), (0, 0, math.pi / 2 + 0.06), 0.94, True, 0, 1)
    a.hull.box("coffins", "WOOD", (0.55, 0.54, 0), (2.0, 0.72, 1.0))
    for i, (x, t) in enumerate(((-1.30, 0.03), (-1.02, -0.05), (-0.72, 0.02))):
        q = np.array([x, D - 0.28, 0.0])
        top = q + [t * 1.4, 0.22, 1.42]
        wo.tube([q + [0, 0, 0.25], top], 0.017, 7, 0)
        wo.slab([(-0.11, 0.0), (0.11, 0.0), (0.10, 0.24), (0.0, 0.30), (-0.10, 0.24)] if i != 1 else [(-0.22, 0.12), (0.22, 0.12), (0.22, 0.17), (-0.22, 0.17)], 0.012, 0.003, q + [0, 0, 0.0], (-0.15, 0, t), 1)
    lamp = np.array([0.9, -D - 0.02, 1.98])
    gy.lamp_house(a["iron glass wax"], lamp, f, 0, 1)
    a["iron glass wax"].tube([lamp + [0, 0, 0.27], lamp + [0, 0, 0.42]], 0.006, 5, 0)
    a.candles(f, 34.0, 0.05, "lantern")
    a.beside()
    a = k.piece("plank way")                                                                       # over wet ground: its boards at the height of the land at its ends
    wo, rng = a["wood iron"], a.rng
    n = 9
    for i in range(n):
        y = -HALF / 2 + (i + 0.5) * HALF / n
        if i != 5:
            wo.block((1.42 + rng.normal(0, 0.05), HALF / n - 0.022, 0.048), (rng.normal(0, 0.03), y, 0.02 + rng.normal(0, 0.008)), 0.008, (rng.normal(0, 0.02), rng.normal(0, 0.02), rng.normal(0, 0.03)), 0)
    for s in (-1, 1):
        wo.block((0.11, HALF + 0.02, 0.13), (s * 0.52, 0, -0.07), 0.01, None, 0)
        wo.block((0.13, 0.13, 1.9), (s * 0.66, -0.4, -0.80), 0.015, (rng.normal(0, 0.03), rng.normal(0, 0.03), 0), 0)
    a.hull.box("planks", "WOOD", (0, 0, -0.10), (1.42, HALF, 0.145), under=True)
    a.beside(((-12, -12, -2.0), (12, 12, -0.7)), floor=False)
    a, f = k.piece("plank lantern"), []                                                            # a post beside it, a lantern on that
    wo = a["wood iron"]
    wo.block((0.13, 0.13, 3.2), (0, 0, 0.55), 0.015, (0.02, 0.03, 0.2), 0)
    wo.block((0.62, 0.08, 0.08), (0.26, 0, 1.98), 0.010, None, 0)
    q = np.array([0.50, 0, 1.52])
    gy.lamp_house(a["iron glass wax"], q, f, 0, 1)
    a["iron glass wax"].tube([q + [0, 0, 0.27], q + [0, 0, 0.44]], 0.006, 5, 0)
    a.candles(f, 42.0, 0.05, "lantern")
    a.hull.post("wood", "WOOD", (0, 0, -1.0), 0.08, 3.1, 4)
    a.beside()


# --------------------------------------------------------------------------------------------- the land, and what lies beyond

def land(k):
    """The ground itself is made by the game, room by room; from here it takes what that ground is made of."""
    a = k.piece("ground")
    a["ground"].add([(-HALF, -HALF, 0), (HALF, -HALF, 0), (HALF, HALF, 0), (-HALF, HALF, 0)], [(0, 1, 2, 3)], 0, seed=0.0)


def far(k):
    """The next places, on hills beyond the wall: outlines, and a few windows with light in them."""
    for i, kinds in enumerate(((("arches", -9, 8, 13, 0), ("spire", 3.5, 2.6, 34, 1), ("gable", 10.5, 4.6, 15, 0), ("ruin", 18.5, 2.8, 17, 1)),
                               (("keep", -9, 3.2, 21, 0), ("hall", 2, 8.5, 13, 1), ("spire", 13.5, 2.4, 33, 0)),
                               (("ruin", -11, 3.0, 19, 1), ("gable", -3.5, 4.8, 17, 0), ("spire", 4.5, 2.7, 37, 1), ("arches", 13, 7.5, 13, 0)),
                               (("keep", -12, 3.4, 20, 0), ("keep", 0, 4.6, 13, 1), ("spire", 9, 2.5, 34, 0), ("arches", 19, 7, 12, 1)),
                               (("gable", -9, 4.5, 14, 0), ("spire", -1.5, 2.5, 36, 1), ("hall", 9.5, 8.0, 12, 0), ("ruin", 20, 2.6, 18, 1)),
                               (("ruin", -10, 3.2, 18, 0), ("arches", 1, 7.5, 12, 0), ("ruin", 11, 2.4, 11, 1)))):
        a = k.piece(f"far {i + 1}")
        gy.distant(a["hill lit"], 0, 0, 0, 1.0, kinds, a.rng)
