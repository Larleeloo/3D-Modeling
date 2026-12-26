"""What stands only in the gatehouse, the castle yard where a party sets out from: towers with slate roofs where its walls meet, the roof that its shop
and its chest are under, a great fire, tents, and what one tries one's legs and one's guns on: walls with gaps in them, beams to slide under, targets.

What stands free looks toward -y and has its foot in the middle. The walls are those of kit_ruins.py's castle: they look toward -y, which is the yard, and one walks
on them WALK high.

Two more things that stand here are none of the room's, for they move, or open: the straw men one shoots at, and the chest with what was sent home (``straw_man``, ``chest``).
"""
import math

import numpy as np

import graves as g
import graveyard as gy
import kit
from kit import Piece, d_ball, d_box, d_limb, join, noise, rot
from kit_crypt import merge
from kit_ruins import THICK, WALK, battlements, cushion, rampart
from kit_things import lantern
from kit_yard import UNDER
from masonry import COURSE, HALF, SPAN


def pieces(k):
    walls(k)
    corner(k)
    market(k)
    fire(k)
    tents(k)
    course(k)
    shooting(k)
    stores(k)


# --------------------------------------------------------------------------------------------------------- what several of them need

def slate(p, at, across, up, wide, long, mat=0, thick=0.014, lift=0.030, chip=None):
    """
    One slate of a roof: ``at`` is the middle of its upper edge, ``across`` and ``up`` the ways of the roof (up its slope). Its lower edge lies ``lift`` higher
    than its upper one, on those below it. Only what is seen of it.
    """
    n = np.cross(across, up)
    rng, w = p.rng, wide / 2
    a, b = (rng.uniform(-0.012, 0.012), rng.uniform(-0.012, 0.012))
    low = [(-w, long + a), (w, long + b)]
    if chip is not None and rng.random() < chip:                                                   # (a corner is gone)
        c = rng.uniform(0.25, 0.6) * wide
        low = [(-w, long + a - c * 0.6), (-w + c, long + a), (w, long + b)] if rng.random() < 0.5 else [(-w, long + a), (w - c, long + b), (w, long + b - c * 0.6)]
    rim = [(w, 0.0), (-w, 0.0)] + low
    z = lambda t: lift * t / long
    top = [np.asarray(at, float) + across * x - up * t + n * (z(t) + thick) for x, t in rim]
    base = [q - n * thick for q in top]
    m = len(rim)
    F = [tuple(range(m))] + [(i, m + i, m + (i + 1) % m, (i + 1) % m) for i in range(1, m)]
    p.add(np.array(top + base), F, mat, flat=True, edge=[0.0] + [0.6] * (m - 1))


def slope(p, left, across, up, wide, long, mat=0, row=0.30, size=0.31, gone=0.015):
    """A side of a roof laid with slates, row over row: ``left`` is its lower left corner, seen from outside, ``across`` and ``up`` its ways."""
    rng, left = p.rng, np.asarray(left, float)
    n, m = int(round(long / row)), int(round(wide / size))
    for r in range(n):
        for i in range(-1 if r % 2 else 0, m):
            x = (i + (1.0 if r % 2 else 0.5)) * wide / m
            w = wide / m
            if x - w / 2 < -1e-6 or x + w / 2 > wide + 1e-6:                                       # (half a one at both ends of every other row)
                x, w = (w / 4, w / 2) if x < w else (wide - w / 4, w / 2)
            if rng.random() < gone and 0 < r < n - 1:
                continue
            slate(p, left + across * x + up * (r * long / n + long / n * 1.42), across, up, w - 0.010, long / n * 1.42 + rng.uniform(-0.01, 0.01), mat, 0.012 + rng.uniform(0, 0.006), chip=0.05)


def sheet(p, grid, mat=0, wide=0):
    """Cloth, seen from both sides: points in rows, (n, m, 3). ``wide``: sewn together out of lengths so many points wide."""
    G = np.asarray(grid, float)
    n, m = G.shape[:2]
    N = kit._spread(n * m, F := [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(n - 1) for j in range(m - 1)], kit._across(V := G.reshape(-1, 3), F))
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    for a in range(0, m - 1, wide or m):
        F = [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(n - 1) for j in range(a, min(a + (wide or m), m - 1))]
        s = p.rng.random()
        p.add(V, F, mat, seed=s, N=N)
        p.add(V, [f[::-1] for f in F], mat, seed=s, N=-N)
        if a:                                                                                      # (a seam)
            p.tube([V[i * m + a] + N[i * m + a] * 0.002 for i in range(n)], 0.0055, 4, mat, ends=False, seed=s * 0.6)


def litter(p, at, wide, deep, mat=0):
    """Straw that lies about round something: thin at its rim, and no two reach equally far."""
    rng, at, n = p.rng, np.asarray(at, float), 18
    V = [at + [0, 0, 0.045]]
    for r, z in ((0.55, 0.040), (1.0, -0.015)):
        for i in range(n):
            t = 2 * math.pi * i / n
            f = r * (1 + (0.22 * math.sin(3 * t + at[0] * 5) + rng.uniform(-0.14, 0.14)) * r)
            V.append(at + [math.cos(t) * wide * f, math.sin(t) * deep * f, z + rng.uniform(0, 0.012)])
    V = np.array(V)
    F = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [(1 + i, 1 + n + i, 1 + n + (i + 1) % n, 1 + (i + 1) % n) for i in range(n)]
    p.add(V, F, mat, UV=[[(V[c][0] * 0.9 + V[c][1] * 0.3, V[c][1] * 0.9 - V[c][0] * 0.3) for c in f] for f in F])
    for _ in range(14):
        t, r = rng.uniform(0, 6.283), rng.uniform(0.7, 1.15)
        tuft(p, at + [math.cos(t) * wide * r, math.sin(t) * deep * r, 0.005], (rng.normal(), rng.normal(), 0.12), 2, 0.16, 0.5, mat)


def tuft(p, at, way, n, long, spread=0.35, mat=0, thick=0.004):
    """Straw that sticks out of something at ``at``, ``way`` it goes; loose stalks, bent a little."""
    rng, at, way = p.rng, np.asarray(at, float), kit.unit(way)
    side = kit.unit(np.cross(way, (0.31, 0.17, 0.93)))
    over = np.cross(way, side)
    for _ in range(n):
        d = kit.unit(way + side * rng.normal(0, spread) + over * rng.normal(0, spread))
        L = long * rng.uniform(0.5, 1.15)
        q = at + side * rng.normal(0, 0.02) + over * rng.normal(0, 0.02)
        s = kit.unit(np.cross(d, rng.normal(0, 1, 3))) * thick * rng.uniform(0.8, 1.5)
        b = q + d * L * 0.55
        e = q + d * L + np.array([0, 0, -0.16 * L])
        V = np.array([q - s, q + s, b + s, b - s, e])
        F = [(0, 1, 2, 3), (3, 2, 4)]
        p.add(V, F + [f[::-1] for f in F], mat, seed=rng.random())


# ------------------------------------------------------------------------------------------------------------------ its walls

def walls(k):
    a = k.piece("rampart short")
    rampart(a, HALF)
    a.hull.box("ramparts", "STONE", (0, 0, -UNDER), (HALF, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", (0, THICK - 0.25, WALK), (HALF, 0.50, 1.60))
    a.beside(((-HALF / 2 - 4.2, -THICK, -2), (-HALF / 2, THICK, WALK)), ((HALF / 2, -THICK, -2), (HALF / 2 + 4.2, THICK, WALK)))

    a = k.piece("rampart face")                                                                    # what closes the end of a length of wall: it looks along it, its back at y = 0
    p, rng, D = a["ruin"], a.rng, 0.35
    for r in range(8):
        n = 3 if r % 2 else 4
        cuts = np.linspace(-THICK, THICK, n + 1)
        cuts[1:-1] += rng.uniform(-0.10, 0.10, n - 1)
        for x0, x1 in zip(cuts[:-1], cuts[1:]):
            out = D + rng.uniform(-0.015, 0.025)
            p.block((x1 - x0 - 0.008, out, COURSE - 0.008), ((x0 + x1) / 2, -out / 2, (r + 0.5) * COURSE), 0.034, None, 0, 0.5)
    p.block((2 * THICK + 0.10, D + 0.16, UNDER + 0.30), (0, -D / 2 - 0.02, (0.30 - UNDER) / 2), 0.04, None, 0, 0.4)
    p.block((2 * THICK + 0.10, D + 0.10, 0.15), (0, -D / 2 - 0.01, WALK - 0.075), 0.035, None, 0, 0.6)
    p.block((0.52, D + 0.02, 0.46), (THICK - 0.25, -D / 2, WALK + 0.23), 0.035, None, 0, 0.4)
    a.hull.box("ramparts", "STONE", (0, -D / 2, -UNDER), (2 * THICK, D, UNDER + WALK))
    a.beside(((-THICK, 0, -2), (THICK, 6, WALK)))


def corner(k):
    """Where two of the walls meet, leaving toward +x and toward -y: a round tower stands at the outer side of it, and one walks past its door."""
    a = k.piece("rampart corner")
    p, rng = a["ruin"], a.rng
    # the wall under one's feet, as far as it is seen from the yard: two short faces that meet
    for r in range(8):
        for turn, at in ((0.0, (THICK + 0.40, -THICK, 0)), (math.pi / 2, (THICK, -THICK - 0.40, 0))):
            q = Piece(int(rng.integers(1 << 30)))
            cushion(q, -0.396, 0.396, r * COURSE + 0.003, (r + 1) * COURSE - 0.003, 0.0, -1, 0.030, rng.random())
            merge(p, q, turn, at)
    for x, y, w, d in ((THICK + 0.40, -THICK + 0.10, 0.82, 0.32), (THICK - 0.10, -THICK - 0.40, 0.32, 0.82)):
        p.block((w, d, UNDER + 0.34), (x, y, (0.34 - UNDER) / 2), 0.04, None, 0, 0.4)
    for i in range(4):                                                                             # its floor
        for j in range(4):
            x, y = -THICK + (i + 0.5) * 0.85, THICK - (j + 0.5) * 0.85
            if (i > 2 and j > 2) or (i == 0 and j == 0):
                continue
            p.block((0.836, 0.836, 0.16), (x, y, WALK - 0.075 + rng.normal(0, 0.006)), 0.03, (rng.normal(0, 0.008), rng.normal(0, 0.008), 0), 0, 0.5)
    R, C = 2.75, np.array([-2.35, 2.35])
    battlements(p, rng, np.array([(0.02, THICK - 0.25), (HALF, THICK - 0.25)]), 1, 0.0)
    battlements(p, rng, np.array([(-THICK + 0.25, -HALF), (-THICK + 0.25, -0.02)]), 1, 0.0)
    # the tower: three quarters of it, for from the yard one never sees the rest
    a0, a1, high, n = math.radians(-190), math.radians(100), 23, 17
    lights = [(math.radians(-45), 14), (math.radians(-100), 17), (math.radians(10), 17)]
    for r in range(3, high):
        for i in range(n):
            t0, t1 = (a0 + (a1 - a0) * (i + 0.5 * (r % 2)) / n), (a0 + (a1 - a0) * (i + 1 + 0.5 * (r % 2)) / n)
            m = (t0 + t1) / 2
            if any(abs(m - t) < 0.19 and s <= r < s + 4 for t, s in lights):
                continue
            L = 2 * R * math.sin((t1 - t0) / 2)
            q = Piece(int(rng.integers(1 << 30)))
            cushion(q, -L / 2 + 0.004, L / 2 - 0.004, r * COURSE + 0.003, (r + 1) * COURSE - 0.003, 0.0, -1, 0.034, rng.random())
            merge(p, q, m + math.pi / 2, (C[0] + math.cos(m) * (R - 0.02), C[1] + math.sin(m) * (R - 0.02), 0))
    arc = np.linspace(a0, a1, 18)
    inner = [(C[0] + math.cos(t) * (R - 0.10), C[1] + math.sin(t) * (R - 0.10)) for t in arc]        # (dark between the joints)
    V = np.array([(x, y, z) for z in (2 * COURSE, high * COURSE) for x, y in inner])
    p.add(V, [(i, i + 1, 18 + i + 1, 18 + i) for i in range(17)], 0, seed=0.45)
    for t, s in lights:                                                                            # slits, a light behind each
        c, d = np.array([math.cos(t), math.sin(t), 0.0]), np.array([-math.sin(t), math.cos(t), 0.0])
        q = np.array([C[0], C[1], 0.0]) + c * (R - 0.16)
        z0, z1 = s * COURSE + 0.12, (s + 4) * COURSE - 0.14
        for e in (-1, 1):
            p.block((0.34, 0.26, COURSE * 4 - 0.01), q + d * e * 0.31 + c * 0.04 + [0, 0, (s + 2) * COURSE], 0.02, (0, 0, t), 0, 0.3)
        p.block((0.36, 0.44, 0.16), q + c * 0.06 + [0, 0, s * COURSE + 0.05], 0.03, (0, 0, t), 0, 0.3)
        p.block((0.36, 0.44, 0.18), q + c * 0.05 + [0, 0, (s + 4) * COURSE - 0.08], 0.03, (0, 0, t), 0, 0.3)
        a["window"].add([q - c * 0.04 + d * u + [0, 0, z] for u, z in ((-0.20, z0), (0.20, z0), (0.20, z1), (-0.20, z1))], [(0, 1, 2, 3)], 0, UV=[[(0.3, 0.2), (0.5, 0.2), (0.5, 0.6), (0.3, 0.6)]], N=np.tile(c, (4, 1)), seed=0.0)
    zt = high * COURSE
    for i in range(21):                                                                            # it widens at its top, on corbels, and has a breastwork there
        t = a0 + (a1 - a0) * (i + 0.5) / 21
        c = np.array([math.cos(t), math.sin(t), 0.0])
        for out, h, z in ((0.20, 0.20, -0.52), (0.40, 0.22, -0.31)):
            p.block((0.5, 0.24, h), np.array([C[0], C[1], zt + z]) + c * (R - 0.25 + out), 0.03, (0, 0, t), 0, 0.3)
    m = 15
    for i in range(m):
        t = a0 + (a1 - a0) * (i + 0.5) / m
        c, L = np.array([math.cos(t), math.sin(t), 0.0]), 2 * (R + 0.42) * math.sin((a1 - a0) / m / 2)
        base = np.array([C[0], C[1], zt])
        p.block((0.42, L - 0.01, 0.22), base + c * (R + 0.23) + [0, 0, -0.09], 0.04, (0, 0, t), 0, 0.4)
        p.block((0.36, L - 0.01, 0.52), base + c * (R + 0.20) + [0, 0, 0.29], 0.04, (0, 0, t), 0, 0.4)
        if i % 2 == 0:
            p.block((0.34, L * 0.94, 0.62), base + c * (R + 0.20) + [0, 0, 0.87], 0.04, (0, 0, t), 0, 0.5)
    # its roof: a cone of slates, and what turns in the wind on its top
    R0, z0, z1 = R + 0.74, zt + 1.02, zt + 6.9
    s = a["slate"]
    long = math.hypot(R0, z1 - z0)
    rows = 17
    for r in range(rows):
        f = 1 - r / rows
        rr = R0 * f
        cnt = max(5, int(round(rr * (a1 - a0) / 0.40)))
        for i in range(-(r % 2), cnt):
            t = a0 + (a1 - a0) * (i + 0.5 + 0.5 * (r % 2)) / cnt
            if t > a1 or t < a0:
                continue
            c, d = np.array([math.cos(t), math.sin(t), 0.0]), np.array([-math.sin(t), math.cos(t), 0.0])
            up = kit.unit(np.array([-c[0] * R0, -c[1] * R0, z1 - z0]))
            at = np.array([C[0], C[1], z0]) + c * rr + [0, 0, (z1 - z0) * (r / rows)] + up * long / rows * 1.4
            slate(s, at, d, up, rr * (a1 - a0) / cnt * 1.06, long / rows * 1.45 + rng.uniform(-0.01, 0.012), 0, 0.022, 0.045, 0.06)
    V = np.array([(C[0] + math.cos(t) * (R0 - 0.06), C[1] + math.sin(t) * (R0 - 0.06), z0 + 0.03) for t in arc] + [(C[0], C[1], z1 - 0.05)])
    s.add(V, [(i, i + 1, 18) for i in range(17)], 0, seed=0.3)
    V = np.array([(C[0] + math.cos(t) * (R0 - 0.03), C[1] + math.sin(t) * (R0 - 0.03), z0 + 0.03) for t in arc] + [(C[0], C[1], z0 + 0.03)])
    a["wood"].add(V, [(i + 1, i, 18) for i in range(17)], 0, seed=0.1)
    ir = a["iron gilt"]
    top = np.array([C[0], C[1], z1])
    ir.turned([(0.16, -0.32), (0.10, -0.06), (0.05, 0.05), (0.03, 0.30), (0.03, 1.55), (0.0, 1.62)], top, 8, 0)
    ir.turned([(0.0, 0.42), (0.085, 0.47), (0.12, 0.56), (0.085, 0.65), (0.0, 0.70)], top, 10, 1)
    ir.slab([(0.05, 0.98), (0.62, 1.05), (0.86, 0.98), (0.70, 1.14), (0.86, 1.32), (0.05, 1.30)], 0.012, 0.002, top, (0, 0, -0.9), 0, 1)
    # the door on the wall's walk
    d = math.radians(-45)
    c, e = np.array([math.cos(d), math.sin(d), 0.0]), np.array([-math.sin(d), math.cos(d), 0.0])
    q = np.array([C[0], C[1], WALK]) + c * (R - 0.02)
    o = kit.pointed(0.92, 0.56, 7)
    leaf = [(-0.46, 0.0)] + [(x - 0.46, 1.36 + z) for x, z in o] + [(0.46, 0.0)]
    a["oak iron"].slab(leaf, 0.10, 0.006, q + c * 0.02, (0, 0, d + math.pi / 2), 0)
    for i in range(1, 5):
        a["oak iron"].block((0.012, 0.03, 1.3), q + c * 0.066 + e * (i * 0.184 - 0.46) + [0, 0, 0.66], 0.002, (0, 0, d), 1)
    for z in (0.38, 1.22):
        a["oak iron"].block((0.02, 0.80, 0.07), q + c * 0.075 + [0, 0, z], 0.004, (0, 0, d), 1)
    line = [q + c * 0.05 + e * x + [0, 0, z] for x, z in [(-0.56, 0.0)] + [(x * 1.12 / 0.92 - 0.56, 1.36 + z * 1.12 / 0.92) for x, z in o] + [(0.56, 0.0)]]
    p.rib([(-0.12, 0.08), (-0.12, -0.10), (-0.05, -0.14), (0.05, -0.14), (0.12, -0.10), (0.12, 0.08)], line, 0, 9, up=tuple(-c))
    p.block((0.62, 1.30, 0.14), q + c * 0.22 + [0, 0, 0.03], 0.03, (0, 0, d), 0, 0.5)
    f = []
    ir = a["iron glass wax"]
    h = q + c * 0.12 + e * 0.98 + [0, 0, 1.80]
    ir.tube([h - c * 0.10, h + c * 0.10 + [0, 0, 0.12], h + c * 0.30 + [0, 0, 0.06]], [0.018, 0.015, 0.011], 6, 0)
    gy.lamp_house(ir, h + c * 0.30 + [0, 0, -0.26], f, 0, 1)
    a.candles(f, 34.0, 0.05, "lantern")
    # what one runs into
    a.hull.box("ramparts", "STONE", (0, 0, -UNDER), (2 * THICK, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", ((THICK + HALF) / 2, 0, -UNDER), (HALF - THICK, 2 * THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", (0, -(THICK + HALF) / 2, -UNDER), (2 * THICK, HALF - THICK, UNDER + WALK))
    a.hull.box("ramparts", "STONE", ((0.02 + HALF) / 2, THICK - 0.25, WALK), (HALF - 0.02, 0.50, 1.60))
    a.hull.box("ramparts", "STONE", (-THICK + 0.25, -(0.02 + HALF) / 2, WALK), (0.50, HALF - 0.02, 1.60))
    a.hull.post("towers", "STONE", (C[0], C[1], -UNDER), R, UNDER + zt + 1.0, 16)
    a.hull.mesh("towers", "STONE", [(C[0] + math.cos(t) * R0, C[1] + math.sin(t) * R0, z0) for t in np.linspace(0, 2 * math.pi, 13)[:-1]] + [(C[0], C[1], z1)], [(i, (i + 1) % 12, 12) for i in range(12)])
    a.beside(((HALF, -THICK, -2), (HALF + 4, THICK, WALK)), ((-THICK, -HALF - 4, -2), (THICK, -HALF, WALK)))


# ------------------------------------------------------------------------------------------------------------------ the market

def market(k):
    """A long roof of slates on posts of oak, open in front, a wall of boards behind: the shop stands under it, and the chest."""
    a, f = k.piece("market"), []
    st, wo, rng = a["yard"], a["wood iron oak"], a.rng
    W, F, B, LOW, HIGH = 4.05, -1.85, 1.85, 2.78, 4.36                                              # half as wide; its front and its back; how high the plates lie
    posts = (-W, -1.35, 1.35, W)
    for x in posts:                                                                                # posts on stones, braces, beams from the front to the back
        for y, h in ((F, LOW), (B, HIGH)):
            st.block((0.42, 0.42, 0.62), (x, y, -0.11), 0.05, (0, 0, rng.normal(0, 0.06)), 0, 0.6)
            wo.block((0.21, 0.21, h - 0.20), (x, y, (h + 0.20) / 2), 0.022, (0, 0, rng.normal(0, 0.03)), 0)
            a.hull.box("wood", "WOOD", (x, y, -0.4), (0.24 if y < 0 else 0.22, 0.24, h + 0.4))
        wo.block((0.17, B - F + 0.30, 0.20), (x, 0, LOW - 0.12), 0.018, None, 0)
        t = math.atan2(HIGH - LOW, B - F)
        wo.block((0.15, math.hypot(HIGH - LOW, B - F) + 0.95, 0.17), (x, -0.22, (LOW + HIGH) / 2 + 0.20 - 0.22 * math.tan(t)), 0.016, (t, 0, 0), 0)
        for s in (-1, 1):
            if (x == posts[0] and s < 0) or (x == posts[-1] and s > 0):
                continue
            wo.block((0.13, 0.12, 0.92), (x + s * 0.34, F, LOW - 0.44), 0.014, (0, s * 0.80, 0), 0)
        wo.block((0.12, 0.13, 0.92), (x, F + 0.36, LOW - 0.50), 0.014, (-0.80, 0, 0), 0)
    for y, h in ((F, LOW), (B, HIGH)):
        wo.block((2 * W + 0.56, 0.20, 0.20), (0, y, h + 0.02), 0.020, None, 0)
    # the wall behind and the one on the weather side: stones below, boards over them
    for turn, at, L in ((0.0, (0, B + 0.02, 0), 2 * W), (math.pi / 2, (W + 0.02, 0.32, 0), 2 * (B - 0.42))):
        q = Piece(int(rng.integers(1 << 30)))
        n = int(round(L / 0.62))
        for r in range(2):
            cuts = np.linspace(-L / 2, L / 2, n + 1)
            cuts[1:-1] += rng.uniform(-0.09, 0.09, n - 1) + (0.10 if r else -0.10)
            for x0, x1 in zip(cuts[:-1], cuts[1:]):
                q.block((x1 - x0 - 0.01, 0.34, 0.36), ((x0 + x1) / 2, rng.uniform(-0.012, 0.012), 0.17 + 0.36 * r), 0.035, None, 0, 0.6)
        q.block((L, 0.30, 0.9), (0, 0, -0.42), 0.03)
        merge(st, q, turn, at)
        n = int(round(L / 0.27))
        for i in range(n):
            x = -L / 2 + (i + 0.5) * L / n
            c = np.array(at) + np.array([math.cos(turn), math.sin(turn), 0]) * x
            top = HIGH - 0.02 if turn == 0 else LOW + (HIGH - LOW) * (c[1] - F) / (B - F) - 0.02
            z0 = 0.70 + rng.uniform(-0.02, 0.05)
            wo.block((L / n - 0.012, 0.030, top - z0), (*c[:2], (top + z0) / 2), 0.005, (rng.normal(0, 0.004), rng.normal(0, 0.006), turn), 0)
    for z in (1.35, 2.55):
        wo.block((2 * W, 0.09, 0.12), (0, B - 0.09, z), 0.012, None, 0)
    a.hull.box("walls", "STONE", (0, B + 0.02, -0.4), (2 * W + 0.3, 0.36, 1.14))
    a.hull.box("wood", "WOOD", (0, B + 0.02, 0.72), (2 * W + 0.1, 0.10, HIGH - 0.72))
    a.hull.box("walls", "STONE", (W + 0.02, 0.2, -0.4), (0.36, 2 * B - 0.5, 1.14))
    a.hull.prism("wood", "WOOD", [(W - 0.03, F + 0.8), (W + 0.07, F + 0.8), (W + 0.07, B), (W - 0.03, B)], 0.72, np.array([LOW + 0.3, LOW + 0.3, HIGH, HIGH]))
    # the roof: rafters, boards over them, slates on those
    up = kit.unit(np.array([0.0, B - F, HIGH - LOW]))
    n_ = np.cross((1.0, 0, 0), up)
    foot = np.array([0.0, F, LOW + 0.20]) - up * 0.62
    long, X = (B - F) / up[1] + 1.05, W + 0.42
    for i in range(15):
        x = -X + 0.14 + i * (2 * X - 0.28) / 14
        wo.block((0.085, long, 0.12), foot + up * long / 2 + [x, 0, 0] + n_ * 0.02, 0.010, (math.atan2(up[2], up[1]), 0, 0), 0)
    for i in range(16):
        wo.block((2 * X, long / 16 - 0.008, 0.028), foot + up * (i + 0.5) * long / 16 + n_ * 0.095, 0.005, (math.atan2(up[2], up[1]), 0, 0), 2)
    slope(a["slate"], foot + n_ * 0.112 - [X + 0.02, 0, 0] - up * 0.05, np.array([1.0, 0, 0]), up, 2 * X + 0.04, long + 0.05, row=0.31, size=0.33)
    wo.block((2 * X + 0.06, 0.24, 0.045), foot + up * (long + 0.03) + n_ * 0.150, 0.008, (math.atan2(up[2], up[1]) - 0.1, 0, 0), 0)
    for s in (-1, 1):                                                                              # a board along each side of it
        wo.block((0.04, long + 0.04, 0.20), foot + up * long / 2 + [s * (X + 0.02), 0, 0] + n_ * 0.04, 0.006, (math.atan2(up[2], up[1]), 0, 0), 0)
    c = foot + up * long
    a.hull.mesh("roofs", "WOOD", [(-X, foot[1], foot[2] - 0.05), (X, foot[1], foot[2] - 0.05), (X, c[1], c[2] - 0.05), (-X, c[1], c[2] - 0.05),
                                  (-X, foot[1], foot[2] + 0.17), (X, foot[1], foot[2] + 0.17), (X, c[1], c[2] + 0.17), (-X, c[1], c[2] + 0.17)],
                [(4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
    # its floor: planks, a hand's breadth over the yard
    for i in range(13):
        y = F - 0.25 + (i + 0.5) * (B - F + 0.10) / 13
        wo.block((2 * W + 0.1, (B - F + 0.10) / 13 - 0.012, 0.07), (0, y, 0.045 + rng.normal(0, 0.003)), 0.008, (rng.normal(0, 0.006), 0, 0), 0)
    a.hull.box("floors", "WOOD", (0, -0.20, -0.3), (2 * W + 0.1, B - F + 0.10, 0.38))
    # light: three lanterns under the beam in front, and a sign over the shop
    for x in (-2.70, 0.0, 2.70):
        at = np.array([x, F + 0.02, LOW - 0.62])
        g.chain(a["iron glass wax"], at + [0, 0, 0.35], at + [0, 0, 0.55], 0.035, 0.005, 0)
        lantern(a, at, f, 40.0)
    ir = a["iron gilt"]
    q = np.array([-W - 0.12, F, LOW - 0.10])
    ir.tube([q + [0.10, 0, 0], q + [-0.30, 0, 0.10], q + [-0.72, 0, 0.02]], [0.020, 0.017, 0.012], 6, 0)
    for u in (-0.26, -0.62):
        ir.tube([q + [u, 0, 0.08], q + [u, 0, -0.10]], 0.006, 5, 0)
    ir.turned([(0.27, -0.022), (0.29, -0.012), (0.29, 0.012), (0.27, 0.022)], q + [-0.44, 0, -0.37], 22, 0, (math.pi / 2, 0, 0))
    for s in (-1, 1):                                                                              # (a coin, struck on both sides)
        ir.turned([(0.24, 0.0), (0.24, 0.012), (0.205, 0.012), (0.195, 0.004), (0.0, 0.004)], q + [-0.44, s * 0.020, -0.37], 22, 1, (-s * math.pi / 2, 0, 0))
        for i in range(8):
            t = i * math.pi / 4
            ir.block((0.05 if i % 2 else 0.075, 0.012, 0.022), q + [-0.44 + 0.10 * math.cos(t), s * 0.028, -0.37 + 0.10 * math.sin(t)], 0.004, (0, -t, 0), 1)
    a.beside(((-W, B, 0), (W, B + 0.3, HIGH)), ((-X, F - 0.4, LOW + 0.2), (X, B + 0.3, HIGH + 0.6)))


# ------------------------------------------------------------------------------------------------------------------- the fire

def fire(k):
    a = k.piece("bonfire")                                                                         # a great fire in a ring of stones
    st, rng = a["pebble"], a.rng
    n = 15
    for i in range(n):
        t = 2 * math.pi * (i + 0.2 * rng.random()) / n
        s = rng.uniform(0.85, 1.25)
        V, F = kit.rock(np.array([0.25, 0.19, 0.17]) * s, 380 + i, 2)
        st.add(V, F, 0, (1.18 * math.cos(t), 1.18 * math.sin(t), 0.06), (rng.normal(0, 0.2), rng.normal(0, 0.2), t + math.pi / 2))
    c = a["dark coal bark"]
    c.turned([(1.06, 0.0), (0.9, 0.07), (0.45, 0.15), (0.0, 0.20)], (0, 0, -0.01), 18, 0)
    for i in range(90):
        t, r = rng.uniform(0, 6.283), 0.80 * math.sqrt(rng.random())
        V, F = kit.rock(np.array([0.085, 0.07, 0.055]) * rng.uniform(0.6, 1.3), 50 + i % 6, 1)
        c.add(V, F, 1 if rng.random() < 0.72 - 0.4 * r else 0, (math.cos(t) * r, math.sin(t) * r, 0.17 - 0.10 * r), (0, 0, t), flat=True)
    for i in range(10):                                                                            # logs that lean on one another
        t = 2 * math.pi * i / 10 + rng.normal(0, 0.12)
        d = np.array([math.cos(t), math.sin(t), 0])
        s = np.array([-d[1], d[0], 0])
        o, e = d * rng.uniform(0.72, 0.92) + [0, 0, 0.05], d * -0.06 + s * rng.uniform(0.04, 0.14) + [0, 0, rng.uniform(0.80, 1.12)]
        m = (o + e) / 2 + s * rng.normal(0, 0.04)
        w = rng.uniform(0.060, 0.090)
        c.tube([o - (e - o) * 0.10, o, m, e], [w * 1.05, w, w * 0.92, w * 0.62], 8, 2)
        c.tube([m + (e - m) * 0.55, e + (e - m) * 0.03], [w * 0.80, w * 0.60], 7, 0)
    for t, r in ((0.5, 0.52), (2.7, 0.48), (4.4, 0.55)):                                           # and three across
        d = np.array([math.cos(t), math.sin(t), 0])
        s = np.array([-d[1], d[0], 0])
        c.tube([d * r - s * 0.62 + [0, 0, 0.14], d * r + [0, 0, 0.20], d * r + s * 0.60 + [0, 0, 0.13]], [0.085, 0.09, 0.075], 8, 2)
    for x, y, z, h in ((0, 0, 0.34, 1.62), (0.34, 0.12, 0.20, 1.02), (-0.30, 0.20, 0.20, 1.10), (-0.06, -0.36, 0.18, 0.96), (0.14, 0.40, 0.20, 0.86)):
        a.flames.append((np.array([x, y, z]), h, "fire"))
    a.lamps.append((np.array([0, 0, 1.05]), (1.0, 0.50, 0.20), 190.0 * 0.88 * 2.4, "fire", {}))
    a.hull.post("stones", "STONE", (0, 0, -0.3), 1.30, 0.54, 12)
    a.hull.prism("wood", "WOOD", [(0.62 * math.cos(t), 0.62 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 9)[:-1]], 0.2, 0.95)
    a.beside()

    a = k.piece("log seat")                                                                        # half a trunk on two short ones: one sits on it
    p, w = a["bark"], a["wood"]
    n, L, r = 9, 0.98, 0.20
    for s in (-1, 1):
        p.turned([(0.17, -0.1), (0.165, 0.27)], (s * 0.62, 0.02, 0), 9, 0, (0, 0, s))
    arc = np.linspace(math.pi, 2 * math.pi, n)
    V = np.array([(x, r * math.cos(t), 0.46 + r * math.sin(t)) for x in (-L, L) for t in arc])
    p.add(V, [(i + 1, i, n + i, n + i + 1) for i in range(n - 1)], 0, UV=[[(u * r, x) for u, x in ((arc[i + 1], 0.0), (arc[i], 0.0), (arc[i], 2 * L), (arc[i + 1], 2 * L))] for i in range(n - 1)])
    w.block((2 * L - 0.01, 2 * r - 0.012, 0.03), (0, 0, 0.462), 0.008, None, 0)
    for s in (-1, 1):
        V = np.array([(s * (L - 0.004), r * math.cos(t) * 0.99, 0.46 + r * math.sin(t) * 0.99) for t in arc])
        w.add(V, [tuple(range(n))[::-1] if s < 0 else tuple(range(n))], 0, N=np.tile([s, 0, 0], (n, 1)), UV=[[(v[1], v[2]) for v in V]] if s > 0 else [[(v[1], v[2]) for v in V[::-1]]])
    a.hull.box("benches", "WOOD", (0, 0, 0), (2 * L, 2 * r, 0.48))
    a.beside()


# ------------------------------------------------------------------------------------------------------------------------ tents

def tents(k):
    for v, (W, L, H, open_) in enumerate(((1.30, 1.55, 1.98, 0.95), (1.16, 1.35, 1.80, 0.35))):
        a, f = k.piece(f"tent {v + 1}"), []
        p, wo, rng = a["canvas"], a["wood iron"], a.rng
        n, m = 9, 13
        ridge = lambda y: H - 0.055 * (1 - (y / L) ** 2)
        for s in (-1, 1):
            G = np.zeros((n, m, 3))
            for i in range(n):
                for j in range(m):
                    u, y = i / (n - 1), -L + 2 * L * j / (m - 1)
                    pull = 0.5 - 0.5 * math.cos(3 * 2 * math.pi * j / (m - 1))                      # (between its pegs the lower edge hangs in)
                    x = W * u * (1 - 0.055 * pull * u) - 0.10 * math.sin(math.pi * u)
                    z = ridge(y) * (1 - u) + (0.05 + 0.10 * pull) * u - 0.05 * math.sin(math.pi * u) + 0.010 * math.sin(9 * y + 7 * u + v) * u
                    G[i, j] = (s * x, y, z)
            sheet(p, G if s > 0 else G[:, ::-1], wide=3)
        G = np.zeros((7, 9, 3))                                                                    # its back
        for i in range(7):
            for j in range(9):
                u, t = i / 6, j / 8 * 2 - 1
                G[i, j] = (t * (W * u - 0.10 * math.sin(math.pi * u)), L - 0.02 - 0.07 * math.sin(math.pi * u) * (1 - t * t), (H - 0.03) * (1 - u) + 0.05 * u - 0.05 * math.sin(math.pi * u))
        sheet(p, G, wide=4)
        for s in (-1, 1):                                                                          # its two flaps, thrown back; or one of them, nearly shut
            swing = open_ if s < 0 else min(open_, 0.75)
            G = np.zeros((7, 6, 3))
            for i in range(7):
                for j in range(6):
                    u, t = i / 6, j / 5
                    edge = np.array([s * (W * u - 0.10 * math.sin(math.pi * u)), -L, (H - 0.03) * (1 - u) + 0.05 * u - 0.05 * math.sin(math.pi * u)])
                    way = np.array([-s * math.cos(swing * 1.9), -math.sin(swing * 1.9), 0.0])
                    G[i, j] = edge + way * (W * u) * t * 0.92 + np.array([0, -0.035 * math.sin(9 * t + u * 3) * u, 0.03 * t * u])
            sheet(p, G if s < 0 else G[:, ::-1])
        for y, e in ((-L - 0.02, -1), (L + 0.01, 1)):                                               # poles that cross over its ridge
            for s in (-1, 1):
                foot = np.array([s * (W + 0.10), y + e * 0.06, -0.12])
                top = np.array([-s * 0.09, y + e * 0.02, H + 0.17])
                wo.tube([foot, (foot + top) / 2 + [s * 0.012, 0, 0], top], [0.032, 0.030, 0.026], 7, 0)
            wo.tube([(math.cos(t) * 0.045, y + e * 0.045 * math.sin(t), H + 0.045 + 0.02 * math.sin(2 * t)) for t in np.linspace(0, 2 * math.pi, 9)], 0.011, 5, 0, ends=False)
        wo.tube([(0, -L - 0.28, H + 0.02), (0.01, 0, H - 0.045), (0, L + 0.24, H + 0.03)], 0.030, 7, 0)
        ro = a["linen"]
        for s in (-1, 1):                                                                          # ropes, and pegs
            for y in (-L * 0.995, -L / 3, L / 3, L * 0.995):
                foot = np.array([s * (W + 0.34), y * 1.05, 0.0])
                ro.tube([(s * (W - 0.02), y, 0.06), foot + [0, 0, 0.03]], 0.007, 4, 0, ends=False)
                wo.block((0.032, 0.032, 0.30), foot + [s * 0.02, 0, 0.0], 0.006, (0, s * 0.35, 0.3), 0)
        for e in (-1, 1):
            foot = np.array([0.0, e * (L + 1.12), 0.0])
            ro.tube([(0, e * (L + 0.24), H + 0.02), foot + [0, 0, 0.05]], 0.008, 4, 0, ends=False)
            wo.block((0.036, 0.036, 0.34), foot, 0.006, (-e * 0.35, 0, 0.2), 0)
        # what one sees in it: straw, a blanket, a light
        q = a["straw"]
        q.block((1.75 * W, 2 * L - 0.25, 0.07), (0, 0.06, 0.030), 0.03)
        q = a["leather"]
        V = [(0.15 * (1 - 2 * v) + x, y, 0.070 + 0.115 * math.sqrt(max(0.0, 1 - (x / 0.44) ** 2)) * (0.82 + 0.18 * math.sin(5 * y + 1)) + 0.010 * math.sin(17 * x + 9 * y)) for y in np.linspace(-L * 0.55, L * 0.62, 9) for x in np.linspace(-0.44, 0.44, 9)]
        q.add(V, [(i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j + 1, (i + 1) * 9 + j) for i in range(8) for j in range(8)], 0)
        at = np.array([0.0, -L * 0.52, H - 0.70])
        a["iron glass wax"].tube([at + [0, 0, 0.36], (0, at[1], ridge(at[1]) - 0.02)], 0.004, 4, 0)
        lantern(a, at, f, 24.0)
        P = [(-W, -L + 0.45, -0.3), (W, -L + 0.45, -0.3), (W, L, -0.3), (-W, L, -0.3)]
        a.hull.mesh("tents", "WOOD", P + [(-W, -L + 0.45, 0.05), (W, -L + 0.45, 0.05), (W, L, 0.05), (-W, L, 0.05), (0, -L + 0.45, H), (0, L, H)],
                    [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 8), (6, 7, 9), (5, 6, 9, 8), (7, 4, 8, 9)])
        a.beside()


# ------------------------------------------------------------------------------------------------- what one tries one's legs on

def course(k):
    """Beams across the walk on a wall: one gets under them only on one's back. It fills the walk between its breastwork (toward +y) and its edge."""
    for v in range(2):
        a = k.piece(f"hurdle {v + 1}")
        wo, rng = a["wood iron"], a.rng
        Y0, Y1, mid = -THICK + 0.03, THICK - 0.52, -0.245                                          # from the edge to the breastwork, and between them
        for y in (Y0 + 0.11, Y1 - 0.09):
            wo.block((0.17, 0.17, 2.86), (0, y, WALK + 1.42), 0.016, (0, 0, rng.normal(0, 0.05)), 0)
            for s in (-1, 1):
                wo.block((0.10, 0.11, 1.05), (s * 0.36, y, WALK + 0.42), 0.012, (0, -s * 0.72, 0), 0)
            wo.block((1.45, 0.16, 0.12), (0, y, WALK + 0.05), 0.014, None, 0)
            a.hull.box("wood", "WOOD", (0, y, WALK - 0.05), (0.20, 0.20, 2.90))
        wo.block((0.24, Y1 - Y0 + 0.06, 0.26), (0, mid, WALK + 1.32 + 0.13), 0.022, (0, 0.0, 0), 0)     # the beam one goes under
        z = WALK + 1.32 + 0.30
        i = 0
        while z < WALK + 2.66:
            h = rng.uniform(0.17, 0.26)
            if not (v == 1 and i == 2):
                wo.block((0.045, Y1 - Y0 + 0.02 + rng.uniform(-0.10, 0.04), h), (0.105 * (1 if (i + v) % 2 else -1), mid + rng.normal(0, 0.02), z + h / 2), 0.008, (rng.normal(0, 0.035), 0, 0), 0)
            z += h + rng.uniform(0.02, 0.07)
            i += 1
        for y in (Y0 + 0.11, Y1 - 0.09):                                                           # iron holds it
            wo.block((0.26, 0.19, 0.05), (0, y, WALK + 1.32 + 0.13), 0.004, None, 1)
            wo.block((0.20, 0.19, 0.05), (0, y, WALK + 2.62), 0.004, None, 1)
        q = a["linen"]
        n, m = 7, 5
        G = np.array([[(0.135 + 0.012 * math.sin(j * 1.7 + i), mid - 0.16 + 0.32 * j / (m - 1) * (1 - 0.05 * i), WALK + 1.60 - 0.52 * i / (n - 1) - (0.05 * abs(math.sin(2.2 * j + v)) if i == n - 1 else 0)) for j in range(m)] for i in range(n)])
        sheet(q, G)                                                                                # (a rag, so that one sees it in time)
        G[..., 0] *= -1
        sheet(q, G)
        a.hull.box("wood", "WOOD", (0, mid, WALK + 1.32), (0.26, Y1 - Y0 + 0.04, 1.36), under=True)
        a.beside(((-3, -THICK, WALK - 1), (3, THICK, WALK)), floor=False)


# ------------------------------------------------------------------------------------------------- what one tries one's guns on

def rings(q, at, turn, radius, depth, coil, painted):
    """A round target of straw, coil round coil; ``painted``: what is on the coils from the middle outward (0 straw, else a material of q)."""
    R = np.eye(3) if turn is None else rot(*turn)
    n = len(painted)
    for i, mat in enumerate(painted):
        r = (i + 0.5) * radius / n
        cnt = max(8, int(9 + 26 * r))
        t = np.linspace(0, 2 * math.pi, cnt + 1)
        c = [np.asarray(at, float) + R @ np.array([math.cos(b) * r, -depth / 2, math.sin(b) * r]) for b in t]
        q.tube(c, coil * (1.0 + 0.05 * math.sin(i * 2.1)), 6, mat, ends=False, seed=q.rng.random())
    q.turned([(radius * 0.99, -depth / 2 + 0.01), (radius * 1.02, 0.0), (radius * 0.99, depth / 2), (0.0, depth / 2 + 0.01)], at, 20, 0, R @ rot(math.pi / 2, 0, 0))
    q.turned([(radius * 0.97, 0.0), (0.0, 0.0)], np.asarray(at, float) + R @ np.array([0, -depth / 2 + 0.02, 0]), 20, 0, R @ rot(math.pi / 2, 0, 0))


def shooting(k):
    a = k.piece("target")                                                                          # a round one of coiled straw, on three legs; whitewash and red earth on it
    q, wo, rng = a["straw chalk clay"], a["wood iron"], a.rng
    c, tilt = np.array([0, 0.02, 1.16]), (-0.14, 0, 0)
    rings(q, c, tilt, 0.60, 0.16, 0.040, (2, 2, 0, 1, 0, 1, 0, 0))
    for s in (-1, 1):
        wo.tube([(s * 0.52, -0.10, -0.12), (s * 0.26, 0.10, 1.0), (s * 0.06, 0.26, 1.98)], [0.032, 0.030, 0.024], 7, 0)
    wo.tube([(0, 1.00, -0.12), (0, 0.62, 0.95), (0, 0.27, 1.95)], [0.034, 0.030, 0.024], 7, 0)
    wo.block((0.86, 0.07, 0.07), (0, -0.06, 0.52), 0.010, None, 0)
    for _ in range(9):
        t = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(t), 0, math.sin(t)])
        tuft(a["straw chalk clay"], c + d * 0.60, d + [0, -0.3, 0], 3, 0.12)
    a.hull.box("targets", "WOOD", (0, 0.03, 0.48), (1.10, 0.20, 1.28))
    a.hull.box("targets", "WOOD", (0, 0.42, -0.2), (0.30, 1.0, 0.9))
    a.beside()

    a = k.piece("spear rack")                                                                            # old spears and two shields
    wo, rng = a["wood iron oak"], a.rng
    for s in (-1, 1):
        wo.block((0.09, 0.09, 1.55), (s * 0.95, 0.10, 0.72), 0.012, (0.03, 0, 0), 0)
        wo.block((0.09, 0.62, 0.09), (s * 0.95, 0.0, 0.04), 0.012, None, 0)
    for z in (0.42, 1.36):
        wo.block((2.02, 0.07, 0.10), (0, 0.10, z), 0.010, None, 0)
    for i in range(6):
        x = -0.75 + 0.30 * i + rng.normal(0, 0.02)
        low, top = np.array([x + rng.normal(0, 0.02), -0.16, 0.03]), np.array([x + rng.normal(0, 0.03), 0.11, rng.uniform(1.95, 2.25)])
        d = kit.unit(top - low)
        wo.tube([low, (low + top) / 2, top], [0.017, 0.018, 0.015], 7, 0)
        wo.turned([(0.020, -0.10), (0.022, 0.0), (0.016, 0.04)], top, 7, 1)
        wo.slab([(-0.012, 0.0), (0.012, 0.0), (0.040, 0.09), (0.0, 0.30), (-0.040, 0.09)] if i % 3 else [(-0.012, 0.0), (0.012, 0.0), (0.03, 0.10), (0.15, 0.06), (0.17, 0.22), (0.03, 0.17), (0.0, 0.34), (-0.03, 0.17), (-0.09, 0.13), (-0.03, 0.10)], 0.012, 0.003, top + d * 0.02, (0, 0, rng.normal(0, 0.3)), 1, 1)
    for s in (-1, 1):
        at, t = np.array([s * 0.60, -0.36, 0.40]), (-0.34, 0, s * 0.12)
        R = rot(*t) @ rot(math.pi / 2, 0, 0)
        wo.turned([(0.39, -0.012), (0.405, 0.0), (0.39, 0.014), (0.28, 0.045), (0.14, 0.066), (0.0, 0.072)], at, 18, 2, R)
        wo.turned([(0.415, -0.010), (0.42, 0.0), (0.415, 0.022), (0.375, 0.026), (0.372, 0.010)], at, 18, 1, R)
        wo.turned([(0.105, 0.055), (0.085, 0.095), (0.045, 0.118), (0.0, 0.124)], at, 12, 1, R)
    a.hull.box("racks", "WOOD", (0, -0.02, 0), (2.10, 0.56, 1.5))
    a.beside()


# ------------------------------------------------------------------------------------------------------------------- stores

def bale(p, ro, at, turn, size=(1.02, 0.50, 0.44)):
    """A bale of straw with two ropes round it."""
    p.block(size, at, 0.045, turn, 0, 0.5)
    R, at = rot(*turn), np.asarray(at, float)
    w, d, h = np.asarray(size) / 2
    for x in (-0.26, 0.26):
        q = [(x, y * (d + 0.006), z * (h + 0.006)) for y, z in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
        ro.tube([at + R @ np.array(c) for c in q], 0.009, 4, 0, ends=False)
    for _ in range(16):
        s = p.rng.integers(0, 3)
        c = np.array([p.rng.uniform(-w, w), p.rng.uniform(-d, d), p.rng.uniform(-h, h)])
        c[s] = np.sign(c[s] + 1e-9) * (w, d, h)[s]
        o = np.zeros(3)
        o[s] = np.sign(c[s])
        tuft(p, at + R @ (c * 0.97), R @ (o + p.rng.normal(0, 0.5, 3)), 3, 0.13)


def sack_shape(P, seed):
    d = d_ball(P, (0, 0, 0.24), (0.27, 0.22, 0.27))
    d = join(d, d_box(P, (0, 0, 0.16), (0.20, 0.15, 0.13), 0.06), 0.06)
    d = join(d, d_limb(P, (0.0, 0, 0.46), (0.025, 0.012, 0.60), 0.034, 0.078), 0.045)
    t = np.arctan2(P[:, 1], P[:, 0])
    up = np.clip((P[:, 2] - 0.30) / 0.22, 0, 1)
    return d + 0.012 * up * np.sin(9 * t + seed) - 0.010 * noise(P, 5, 2, seed)


def stores(k):
    a = k.piece("bales 1")
    p, ro = a["straw"], a["linen"]
    bale(p, ro, (-0.52, 0.02, 0.21), (0, 0, 0.03))
    bale(p, ro, (0.55, -0.02, 0.21), (0, 0, -0.05))
    bale(p, ro, (0.06, 0.03, 0.655), (0, 0.0, 0.08))
    litter(p, (0, -0.1, 0), 1.45, 0.85)
    a.hull.box("bales", "WOOD", (0, 0, -0.2), (2.10, 0.54, 0.64))
    a.hull.box("bales", "WOOD", (0.06, 0.03, 0.44), (1.04, 0.52, 0.44))
    a.beside()
    a = k.piece("bales 2")
    p, ro = a["straw"], a["linen"]
    bale(p, ro, (0, 0, 0.21), (0, 0, 0.0))
    bale(p, ro, (-0.10, -0.98, 0.21), (0, 0, 1.35))
    litter(p, (0, -0.5, 0), 1.0, 1.2)
    a.hull.box("bales", "WOOD", (0, 0, -0.2), (1.04, 0.52, 0.64))
    a.hull.box("bales", "WOOD", (-0.10, -0.98, -0.2), (1.04, 0.52, 0.64), 1.35)
    a.beside()
    a = k.piece("sacks")
    p, ro, rng = a["sacking"], a["wood"], a.rng
    for i, (x, y, z, t, s) in enumerate(((-0.52, 0.05, 0.0, (0, 0, 0.3), 1.0), (0.02, 0.12, 0.0, (0, 0, 2.0), 1.05), (0.56, 0.02, 0.0, (0, 0, 4.1), 0.96), (0.24, -0.42, 0.10, (1.35, 0.1, 0.5), 1.0), (-0.22, 0.10, 0.44, (0.15, -0.1, 1.0), 0.92))):
        V, F = g.kept(("sack", i % 3), lambda: kit.carve(lambda P: sack_shape(P, i % 3), (-0.36, -0.32, -0.04), (0.36, 0.32, 0.68), 0.026, 420))
        V = V.copy()
        V[:, 2] = np.maximum(V[:, 2], 0)
        p.add(V, F, 0, (x, y, z), t, s)
        R = rot(*t)
        ro.tube([np.array([x, y, z]) + R @ (np.array([0.012 + 0.050 * math.cos(b), 0.050 * math.sin(b), 0.488]) * s) for b in np.linspace(0, 2 * math.pi, 9)], 0.010, 5, 0, ends=False)
    a.hull.box("sacks", "WOOD", (0, 0.05, -0.2), (1.5, 0.46, 0.68))
    a.hull.box("sacks", "WOOD", (0.24, -0.45, -0.2), (0.5, 0.6, 0.55))
    a.beside()


# ---------------------------------------------------------------------------------------------- what moves, and is none of the room's

def made_of():
    s = kit.surface
    return [s("burlap", "linen", vary=0.10, grime=0.8, wear=0, tint=(0.80, 0.70, 0.52), scale=2.0), s("straw in it", "straw", uv=True, vary=0.15, wear=0, grime=0.6, tint=(0.86, 0.84, 0.78)),
            s("post", "wood", uv=True, vary=0.25, grime=0.7, wear=0.5, dust=0.2), s("old iron", "iron", vary=0.1, wear=0.45, grime=0.4), s("whitewash", "wood", uv=True, vary=0.05, grime=0.5, wear=0.7, tint=(2.6, 2.7, 2.9)),
            s("red paint", "wood", uv=True, vary=0.05, grime=0.5, wear=0.7, tint=(1.5, 0.42, 0.34)), kit.plain("stitches", (0.02, 0.016, 0.012), 0.9)]


SACK, STRAW, POST, IRON, WHITE, RED, THREAD = range(7)


def straw_man(seed=5):
    """A suit of sacking full of straw on a post, 1.75 m high, its arms out, an old kettle hat on its head and a round board to aim at on its chest. It looks toward -y."""
    p = Piece(seed)
    rng = p.rng

    def shape(P):
        X = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
        d = d_ball(P, (0, 0.0, 1.20), (0.235, 0.175, 0.26))
        d = join(d, d_ball(P, (0, -0.01, 0.92), (0.215, 0.180, 0.24)), 0.05)
        d = join(d, d_limb(X, (0.0, 0, 1.34), (0.30, 0, 1.345), 0.090, 0.080), 0.06)
        d = join(d, d_limb(X, (0.28, 0, 1.345), (0.575, 0.0, 1.335), 0.074, 0.060), 0.04)
        t = np.arctan2(P[:, 1], P[:, 0])
        for z, deep in ((0.735, 0.055), (1.045, 0.030), (1.425, 0.045)):                            # drawn in by ropes
            d = d + deep * np.exp(-((P[:, 2] - z) / 0.035) ** 2) * (np.abs(P[:, 0]) < 0.30)
        d = d + 0.030 * np.exp(-((X[:, 0] - 0.545) / 0.022) ** 2) * (P[:, 2] > 1.2)
        d = d + 0.007 * np.sin(11 * t + 9 * P[:, 2]) - 0.014 * noise(P, 4, 2, seed) - 0.006 * noise(P, 13, 2, seed + 1)
        return np.maximum(d, 0.690 - P[:, 2])

    V, F = g.kept(("straw man", seed), lambda: kit.carve(shape, (-0.68, -0.24, 0.66), (0.68, 0.24, 1.50), 0.016, 2300))
    p.add(V, F, SACK, seed=0.5)

    def head(P):
        d = d_ball(P, (0, -0.004, 1.585), (0.128, 0.136, 0.158))
        d = d + 0.018 * np.exp(-((P[:, 2] - 1.455) / 0.02) ** 2)
        return d - 0.010 * noise(P, 7, 2, seed + 3)

    V, F = g.kept(("straw head", seed), lambda: kit.carve(head, (-0.18, -0.19, 1.40), (0.18, 0.18, 1.78), 0.013, 700))
    p.add(V, F, SACK, seed=0.62)
    for s in (-1, 1):                                                                              # eyes: two crosses in black thread; and a mouth of it
        c = np.array([s * 0.050, -0.132, 1.610])
        for t in (-1, 1):
            p.tube([c + [-0.022, 0.004, -0.022 * t], c + [0, -0.004, 0], c + [0.022, 0.006, 0.022 * t]], 0.0042, 4, THREAD)
    q = [(-0.062 + 0.0155 * i, -0.128 - 0.006 * math.sin(i / 8 * math.pi), 1.528 - 0.008 * math.sin(i / 8 * math.pi)) for i in range(9)]
    p.tube(q, 0.0036, 4, THREAD)
    for x, y, z in q[1:-1:1]:
        p.tube([(x, y - 0.002, z - 0.013), (x, y - 0.004, z + 0.013)], 0.0028, 4, THREAD)
    # its hat: an old one of iron, dented, a little too large for it
    R, at = rot(-0.10, 0.07, 0.2), np.array([0.004, 0.0, 1.655])
    p.turned([(0.128, 0.022), (0.222, -0.026), (0.232, -0.014), (0.180, 0.022), (0.146, 0.036), (0.140, 0.078), (0.112, 0.128), (0.058, 0.156), (0.0, 0.163)], at, 20, IRON, R)
    p.turned([(0.150, 0.030), (0.150, 0.046), (0.142, 0.050)], at, 20, IRON, R)
    # the post, and the one across it
    p.block((0.085, 0.085, 1.62), (0, 0.055, 0.64), 0.010, (0, 0, 0.1), POST)
    p.tube([(-0.68, 0.01, 1.345), (0, 0.02, 1.352), (0.68, 0.0, 1.338)], [0.026, 0.028, 0.025], 7, POST)
    for s in (-1, 1):
        p.block((0.075, 0.075, 0.62), (s * 0.17, 0.05, 0.16), 0.010, (0, -s * 0.72, 0), POST)
    p.block((0.88, 0.11, 0.07), (0, 0.05, 0.030), 0.012, None, POST)
    p.block((0.11, 0.88, 0.07), (0, 0.05, 0.032), 0.012, None, POST)
    # ropes, and straw at every end of it
    for z, r in ((0.735, 0.170), (1.045, 0.205)):
        t = np.linspace(0, 2 * math.pi, 21)
        p.tube([(math.cos(b) * r * 1.02, math.sin(b) * r * 0.80, z + 0.006 * math.sin(3 * b)) for b in t], 0.013, 5, POST, ends=False)
    p.tube([(math.cos(b) * 0.098, math.sin(b) * 0.098, 1.432) for b in np.linspace(0, 2 * math.pi, 15)], 0.012, 5, POST, ends=False)
    for s in (-1, 1):
        p.tube([(s * 0.548, math.cos(b) * 0.050, 1.336 + math.sin(b) * 0.050) for b in np.linspace(0, 2 * math.pi, 11)], 0.009, 5, POST, ends=False)
        for _ in range(9):
            b = rng.uniform(0, 2 * math.pi)
            tuft(p, (s * 0.590, 0.035 * math.cos(b), 1.336 + 0.035 * math.sin(b)), (s, 0.5 * math.cos(b), 0.5 * math.sin(b) - 0.25), 3, 0.17, 0.22, STRAW, 0.0036)
    for i in range(22):
        b = i * 2 * math.pi / 22
        tuft(p, (math.cos(b) * 0.115, math.sin(b) * 0.090, 0.720), (0.55 * math.cos(b), 0.45 * math.sin(b), -1), 3, 0.21, 0.20, STRAW, 0.0036)
    for i in range(12):
        b = i * 2 * math.pi / 12
        tuft(p, (math.cos(b) * 0.085, math.sin(b) * 0.085, 1.440), (math.cos(b), math.sin(b), -0.15 + 0.5 * rng.random()), 2, 0.10, 0.30, STRAW, 0.0034)
    # the board on its chest, hung round its neck
    c, R = np.array([0.0, -0.205, 1.165]), rot(-0.09, 0.04, 0)
    turn = R @ rot(math.pi / 2, 0, 0)
    p.turned([(0.150, -0.010), (0.158, -0.004), (0.158, 0.010), (0.150, 0.016), (0.0, 0.016)], c, 24, WHITE, turn)
    p.turned([(0.106, 0.0185), (0.0, 0.0185)], c, 24, RED, turn)
    p.turned([(0.066, 0.0205), (0.0, 0.0205)], c, 20, WHITE, turn)
    p.turned([(0.030, 0.0225), (0.0, 0.0225)], c, 14, RED, turn)
    for s in (-1, 1):
        p.tube([(s * 0.070, -0.200, 1.300), (s * 0.092, -0.150, 1.400), (s * 0.080, -0.02, 1.452)], 0.006, 5, POST)
    return p


def chest_of():
    s = kit.surface
    return [s("chest wood", "walnut", uv=True, vary=0.14, wear=0.6, grime=0.65, tint=(1.05, 0.92, 0.80)), s("chest iron", "iron", vary=0.08, wear=0.65, grime=0.5, scale=1.4, tint=(0.82, 0.82, 0.88)),
            s("chest brass", "brass", vary=0.05, wear=0.8, grime=0.7, scale=2.0, bump=0.7, tint=(0.95, 0.88, 0.76)), kit.glow("chest light", (1.0, 0.62, 0.20), 5.0)]


def chest(seed=7):
    """The chest with what was sent home: oak bound in iron, 1.24 m wide, its lid a barrel; light comes out between the two. It looks toward -y."""
    p = Piece(seed)
    rng = p.rng
    WOOD, BAND, BRASS, LIGHT = range(4)
    W, D, H, R = 1.20, 0.68, 0.575, 0.345
    n = 4
    for r in range(n):                                                                             # planks: front, back, ends
        h = (H - 0.05) / n
        z = 0.05 + (r + 0.5) * h
        for y in (-1, 1):
            p.block((W, 0.045, h - 0.006), (0, y * (D / 2 - 0.022), z), 0.007, (0, 0, 0), WOOD, 0.3)
        for x in (-1, 1):
            p.block((0.045, D - 0.09, h - 0.006), (x * (W / 2 - 0.022), 0, z), 0.007, None, WOOD, 0.3)
    p.block((W - 0.02, D - 0.02, 0.05), (0, 0, 0.045), 0.006, None, WOOD, 0)
    for x in (-1, 1):
        for y in (-1, 1):
            p.block((0.13, 0.13, 0.055), (x * (W / 2 - 0.08), y * (D / 2 - 0.08), 0.020), 0.012, None, BAND, 0.2)
    p.block((W + 0.012, D + 0.012, 0.018), (0, 0, H + 0.011), 0.003, None, LIGHT, 0)                 # light between it and its lid
    zl = H + 0.024
    m = 9
    for i in range(m):                                                                             # the lid: staves, and a half round board at each end
        t = math.pi * (i + 0.5) / m
        L = 2 * R * math.sin(math.pi / m / 2)
        p.block((W, L - 0.004, 0.034), (0, math.cos(t) * (R - 0.017), zl + 0.010 + math.sin(t) * (R - 0.017)), 0.006, (t - math.pi / 2, 0, 0), WOOD, 0.2)
    half = [(R - 0.03) * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, math.pi, 15)]
    for x in (-1, 1):
        p.slab([(a, b + 0.008) for a, b in half], 0.04, 0.004, (x * (W / 2 - 0.045), 0, zl), (0, 0, math.pi / 2), WOOD)
    arc = np.linspace(0, math.pi, 17)
    for x, w in ((-0.555, 0.075), (-0.215, 0.062), (0.215, 0.062), (0.555, 0.075)):                 # iron round it
        band = [(x - w / 2, 0.0), (x + w / 2, 0.0), (x + w / 2, 0.011), (x - w / 2, 0.011)]
        rr = [[(u, math.cos(t) * (R + v), zl + 0.010 + math.sin(t) * (R + v)) for u, v in band] for t in arc]
        V = np.array(rr).reshape(-1, 3)
        F = [(i * 4 + j, i * 4 + (j + 1) % 4, (i + 1) * 4 + (j + 1) % 4, (i + 1) * 4 + j) for i in range(16) for j in range(4)]
        if kit.signed_volume(V, F) < 0:
            F = [f[::-1] for f in F]
        p.add(V, F, BAND, flat=True)
        for y in (-1, 1):
            p.block((w, 0.014, H - 0.02), (x, y * (D / 2 + 0.004), H / 2 + 0.012), 0.003, None, BAND, 0.1)
            for z in (0.10, 0.30, 0.50):
                p.turned([(0.0135, 0), (0.0128, 0.004), (0.0085, 0.0085), (0, 0.010)], (x, y * (D / 2 + 0.010), z), 7, BAND, (-y * math.pi / 2, 0, 0))
        for t in (0.35, 0.95, 1.57, 2.2, 2.8):
            d = np.array([0, math.cos(t), math.sin(t)])
            p.turned([(0.0135, 0), (0.0128, 0.004), (0.0085, 0.0085), (0, 0.010)], np.array([x, 0, zl + 0.010]) + d * (R + 0.010), 7, BAND, (t - math.pi / 2, 0, 0))
    for z in (0.075, H - 0.035):                                                                   # and along its edges
        for y in (-1, 1):
            p.block((W + 0.016, 0.012, 0.050), (0, y * (D / 2 + 0.002), z), 0.003, None, BAND, 0.1)
        for x in (-1, 1):
            p.block((0.012, D + 0.016, 0.050), (x * (W / 2 + 0.002), 0, z), 0.003, None, BAND, 0.1)
    for x in (-1, 1):                                                                              # a ring to carry it by, at each end
        c = np.array([x * (W / 2 + 0.030), 0, 0.330])
        p.tube([c + [x * 0.012, 0.085 * math.cos(t), -0.085 * math.sin(t)] for t in np.linspace(-0.25, math.pi + 0.25, 13)], 0.0105, 7, BAND)
        p.block((0.022, 0.24, 0.055), c + [-x * 0.022, 0, 0.012], 0.005, None, BAND, 0)
        for y in (-1, 1):
            p.turned([(0.020, -0.006), (0.020, 0.030), (0.012, 0.036), (0, 0.036)], c + [-x * 0.014, y * 0.085, 0.012], 8, BRASS, (0, x * math.pi / 2, 0))
    # its lock: a plate of brass, a skull on it, a keyhole with light behind; and a hasp down from the lid
    y = -D / 2 - 0.016
    p.slab([(-0.085, -0.100), (0.085, -0.100), (0.098, -0.02), (0.085, 0.082), (0.0, 0.105), (-0.085, 0.082), (-0.098, -0.02)], 0.012, 0.003, (0, y, 0.430), None, BRASS)
    g.skull(p, (0, y - 0.016, 0.470), (0.06, 0, 0), 0.42, BRASS, 700, False, fine=0.6)
    p.turned([(0.0115, 0.0), (0.0, 0.0)], (0, y - 0.0075, 0.378), 10, LIGHT, (math.pi / 2, 0, 0))
    p.add([(-0.005, y - 0.0075, 0.374), (0.005, y - 0.0075, 0.374), (0.008, y - 0.0075, 0.350), (-0.008, y - 0.0075, 0.350)], [(3, 2, 1, 0)], LIGHT)
    p.slab([(-0.036, 0.0), (0.036, 0.0), (0.036, 0.13), (0.026, 0.15), (-0.026, 0.15), (-0.036, 0.13)], 0.014, 0.003, (0, -R - 0.012, zl - 0.055), (0.10, 0, 0), BAND)
    return p
