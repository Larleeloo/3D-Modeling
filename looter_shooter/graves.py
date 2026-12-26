"""The pieces the haunted tombs and graveyards are built from: each a function that puts one into a Piece (or a scene).

Tomb: columns, vault bays with ribs, walls of burial niches, doorways, sarcophagus, coffins, shrouded dead, skulls and bones,
urns, candles, braziers, a hanging ring of candles, roots, rubble. Graveyard: headstones, crosses, railings, dead trees.

Every piece prints its triangles against kit.LIMITS when this file is run by itself.
"""
import math

import numpy as np

import kit
from kit import Piece, carve, cut, d_ball, d_box, d_limb, half_arch, join, noise, pointed, rock, rot, unit

_KEPT = {}


def kept(key, make):
    if key not in _KEPT:
        _KEPT[key] = make()
    return _KEPT[key]


# ------------------------------------------------------------------------------------------------- bones

def skull_shape(P, jaw=True, teeth=True, open_=0.0):
    """A skull as a distance function, in centimetres: looks toward -y, middle of the head at the origin."""
    X = np.abs(P[:, 0])
    Q = np.stack([X, P[:, 1], P[:, 2]], 1)
    d = d_ball(Q, (0, 2.0, 3.6), (7.3, 8.9, 7.0))
    d = join(d, d_ball(Q, (0, -3.6, 3.4), (6.0, 4.8, 5.6)), 1.6)
    d = join(d, d_ball(Q, (0, 5.0, -0.5), (5.6, 5.4, 4.2)), 2.0)
    d = cut(d, d_ball(Q, (8.6, -3.4, 1.2), (2.4, 4.6, 4.2)), 1.2)                      # temples
    d = join(d, d_limb(Q, (0.4, -7.7, 1.5), (4.5, -6.6, 1.6), 1.05, 0.95), 0.9)          # brow
    d = join(d, d_limb(Q, (5.1, -5.6, 1.0), (5.5, -4.9, -1.7), 0.75, 0.9), 0.7)
    d = join(d, d_limb(Q, (3.2, -6.9, -2.6), (5.7, -4.6, -2.0), 1.0, 0.95), 0.8)         # cheekbone
    d = join(d, d_limb(Q, (5.7, -4.6, -2.0), (6.9, 1.0, -1.7), 0.75, 0.55), 0.5)
    d = join(d, d_box(Q, (0, -4.9, -3.5), (2.6, 2.5, 2.4), 1.2), 1.2)                    # upper jaw
    d = join(d, d_limb(Q, (0.35, -8.6, -0.1), (0.5, -7.4, 1.4), 0.55, 0.7), 0.5)         # bridge of the nose
    d = cut(d, d_ball(Q, (3.1, -8.3, -0.35), (2.05, 3.4, 1.75)), 0.45)                   # eyes
    d = cut(d, d_ball(Q, (2.7, -4.6, -0.2), (1.4, 2.6, 1.2)), 0.6)
    d = cut(d, d_limb(Q, (0.0, -8.2, -1.0), (0.75, -8.6, -2.7), 0.45, 0.75), 0.25)       # nose
    d = cut(d, d_box(Q, (0, -1.0, -6.6), (3.0, 4.2, 2.0), 1.2), 0.8)                     # hollow underneath
    if jaw:
        a = open_
        c, s = math.cos(a), math.sin(a)
        piv = np.array([0, 1.4, -2.2])
        R = Q - piv
        R = np.stack([R[:, 0], R[:, 1] * c + R[:, 2] * s, R[:, 2] * c - R[:, 1] * s], 1) + piv
        j = d_limb(R, (5.6, 1.4, -2.2), (5.3, 0.4, -6.4), 0.75, 1.0)
        j = join(j, d_limb(R, (5.3, 0.4, -6.4), (2.6, -5.9, -8.6), 1.05, 1.1), 0.6)
        j = join(j, d_limb(R, (2.6, -5.9, -8.6), (0, -6.9, -8.9), 1.15, 1.35), 0.6)
        d = join(d, j, 0.12)
    return join(d, teeth_shape(P, jaw, open_), 0.07) if teeth else d


def teeth_shape(P, jaw=True, open_=0.0):
    """The two rows of teeth of skull_shape."""
    Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
    c, s = math.cos(open_), math.sin(open_)
    piv = np.array([0, 1.4, -2.2])
    R = Q - piv
    R = np.stack([R[:, 0], R[:, 1] * c + R[:, 2] * s, R[:, 2] * c - R[:, 1] * s], 1) + piv
    d = np.full(len(P), 99.0)
    for i in range(7):
        t = math.radians(6 + i * 12.5)
        x, y = 2.75 * math.sin(t), -4.55 - 3.15 * math.cos(t)
        d = np.minimum(d, d_box(Q, (x, y, -6.35), (0.23, 0.26, 0.62), 0.16, (0, 0, t)))
        if jaw:
            d = np.minimum(d, d_box(R, (x * 0.93, y + 0.25, -7.55), (0.21, 0.24, 0.62), 0.15, (0, 0, t)))
    return d


def skull(p, at, turn=(0, 0, 0), size=1.0, mat=0, faces=1400, jaw=True, open_=0.0, fine=0.42):
    V, F = kept(("skull", faces, jaw, open_), lambda: carve(lambda P: skull_shape(P, jaw, True, open_) + 0.10 * noise(P, 0.35, 3, 3),
                                                            (-8.5, -11, -11.5), (8.5, 12, 11.5), fine, faces))
    return p.add(V, F, mat, at, turn, 0.01 * size)


def bone(p, a, b, thick=0.014, mat=0, seed=0):
    """A long bone with knuckled ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.array([0, 0.03, 0.08, 0.16, 0.5, 0.84, 0.92, 0.97, 1.0])
    r = thick * np.array([0.7, 1.75, 1.6, 1.0, 0.82, 1.0, 1.6, 1.8, 0.7])
    bow = np.array([0, 0, 1]) * np.linalg.norm(b - a) * 0.03
    return p.tube([a + (b - a) * s + bow * math.sin(math.pi * s) for s in t], r, 7, mat)


def bones(p, at, spread=0.4, n=9, mat=0):
    """A few bones and a rib or two, lying about."""
    at = np.asarray(at, float)
    for i in range(n):
        c = at + np.append(p.rng.normal(0, spread / 2, 2), 0.02 + 0.02 * p.rng.random())
        a = p.rng.uniform(0, 6.28)
        d = np.array([math.cos(a), math.sin(a), p.rng.uniform(-0.05, 0.05)])
        if i % 3 == 2:                                                        # a rib
            t = np.linspace(0, 2.4, 8)
            r = p.rng.uniform(0.09, 0.13)
            up = np.array([-d[1], d[0], 0])
            p.tube([c + r * (math.cos(s) * d + math.sin(s) * up) + [0, 0, 0.012 * math.sin(s)] for s in t], np.linspace(0.008, 0.004, 8), 5, mat)
        else:
            L = p.rng.uniform(0.2, 0.42)
            bone(p, c - d * L / 2, c + d * L / 2, p.rng.uniform(0.009, 0.014), mat)
    return p


def shrouded(p, at, turn=(0, 0, 0), size=1.0, mat=0, seed=0, faces=2600):
    """One of the dead wound in linen, 1.75 m, lying along x with the head at +x."""
    def shape(P):
        w = P.copy()
        d = d_ball(w, (0.76, 0, 0.115), (0.125, 0.095, 0.115))
        d = join(d, d_limb(w, (0.62, 0, 0.09), (0.5, 0, 0.10), 0.07, 0.1), 0.05)
        d = join(d, d_ball(w, (0.36, 0, 0.12), (0.28, 0.215, 0.125)), 0.09)
        d = join(d, d_ball(w, (0.05, 0, 0.11), (0.26, 0.19, 0.105)), 0.08)
        for s in (-1, 1):
            d = join(d, d_limb(w, (0.42, 0.17 * s, 0.13), (0.12, 0.13 * s, 0.19), 0.055, 0.045), 0.05)
            d = join(d, d_limb(w, (0.0, 0.08 * s, 0.10), (-0.42, 0.065 * s, 0.10), 0.088, 0.066), 0.06)
            d = join(d, d_limb(w, (-0.42, 0.065 * s, 0.10), (-0.84, 0.05 * s, 0.08), 0.066, 0.045), 0.05)
            d = join(d, d_limb(w, (-0.84, 0.05 * s, 0.08), (-0.88, 0.05 * s, 0.20), 0.05, 0.035), 0.04)
        wind = np.abs(((w[:, 0] * 9.5 + 0.9 * np.sin(w[:, 1] * 9 + seed) + 0.5 * noise(w, 3, 2, seed)) % 1) - 0.5)
        return d - 0.012 * np.clip(wind * 2.4, 0, 1) + 0.004 * noise(w, 9, 2, seed + 1)
    V, F = kept(("shroud", seed, faces), lambda: carve(shape, (-1.0, -0.32, -0.03), (1.0, 0.32, 0.32), 0.016, faces))
    V = V.copy()
    V[:, 2] = np.maximum(V[:, 2], 0)
    return p.add(V, F, mat, at, turn, size)


# ------------------------------------------------------------------------------------------------- stonework

RIB = [(-0.10, 0.02), (-0.10, -0.06), (-0.055, -0.11), (-0.045, -0.17), (0, -0.20), (0.045, -0.17), (0.055, -0.11), (0.10, -0.06), (0.10, 0.02)]
ARCH = [(-0.24, 0.04), (-0.24, -0.10), (-0.17, -0.14), (-0.15, -0.22), (-0.08, -0.26), (0.08, -0.26), (0.15, -0.22), (0.17, -0.14), (0.24, -0.10), (0.24, 0.04)]


def column(p, at, height=2.6, wide=0.30, mat=0):
    """A clustered column: plinth, base, a round shaft with four thinner ones, a leafy capital, a square top."""
    x, y, z = at
    p.block((wide * 3.1, wide * 3.1, 0.22), (x, y, z + 0.11), 0.03, mat=mat)
    p.turned([(wide * 1.5, 0.22), (wide * 1.5, 0.30), (wide * 1.38, 0.36), (wide * 1.22, 0.39), (wide * 1.22, 0.42), (wide * 1.32, 0.47), (wide * 1.2, 0.53), (wide, 0.56)],
             (x, y, z), 20, mat, spin=0.1)
    top, n = height - 0.56, 4
    cuts = np.linspace(0.56, top, n + 1)
    for a, b in zip(cuts[:-1], cuts[1:]):                                        # drums
        g = 0.008
        p.turned([(wide * 0.985, a + 0.0), (wide, a + g), (wide, b - g), (wide * 0.985, b)], (x, y, z), 20, mat, spin=p.rng.uniform(0, 1))
        for k in range(4):
            t = math.pi / 4 + k * math.pi / 2
            p.turned([(wide * 0.36, a), (wide * 0.38, a + g), (wide * 0.38, b - g), (wide * 0.36, b)],
                     (x + math.cos(t) * wide * 0.93, y + math.sin(t) * wide * 0.93, z), 10, mat)
    p.turned([(wide * 1.2, top), (wide * 1.36, top + 0.03), (wide * 1.2, top + 0.07), (wide * 1.12, top + 0.10), (wide * 1.2, top + 0.22), (wide * 1.5, top + 0.36),
              (wide * 1.72, top + 0.42), (wide * 1.72, top + 0.44)], (x, y, z), 20, mat)
    for k in range(8):                                                           # leaves
        t = k * math.pi / 4
        d = np.array([math.cos(t), math.sin(t), 0])
        path = [np.array([x, y, z + top + 0.10]) + d * wide * 1.12, np.array([x, y, z + top + 0.22]) + d * wide * 1.34, np.array([x, y, z + top + 0.33]) + d * wide * 1.66,
                np.array([x, y, z + top + 0.37]) + d * wide * 1.92, np.array([x, y, z + top + 0.33]) + d * wide * 2.0]
        p.tube(path, [0.05, 0.075, 0.06, 0.05, 0.032], 6, mat)
    p.block((wide * 3.7, wide * 3.7, 0.12), (x, y, z + top + 0.50), 0.025, mat=mat)
    return p


def shaft(p, at, height=2.6, wide=0.15, mat=0):
    """A half column on a wall, for the arches of a side aisle to land on."""
    x, y, z = at
    p.block((wide * 3.0, wide * 3.0, 0.2), (x, y, z + 0.1), 0.02, mat=mat)
    p.turned([(wide * 1.4, 0.2), (wide * 1.4, 0.27), (wide * 1.15, 0.33), (wide * 1.25, 0.39), (wide, 0.44)], at, 14, mat)
    cuts = np.linspace(0.44, height - 0.34, 4)
    for a, b in zip(cuts[:-1], cuts[1:]):
        p.turned([(wide * 0.97, a), (wide, a + 0.008), (wide, b - 0.008), (wide * 0.97, b)], at, 14, mat)
    t = height - 0.34
    p.turned([(wide, t), (wide * 1.3, t + 0.03), (wide * 1.1, t + 0.06), (wide * 1.25, t + 0.15), (wide * 1.75, t + 0.25)], at, 14, mat)
    p.block((wide * 3.9, wide * 3.9, 0.09), (x, y, z + height - 0.05), 0.018, mat=mat)
    return p


def bay(p, x0, x1, y0, y1, z, rise, web=0, rib=1, n=9, hole=None, cross=True, lap=0.0):
    """One bay of a ribbed vault between four columns whose tops are at z. hole: (x, y, radius) fallen in; lap: so far it goes on into what is round it."""
    w, d = x1 - x0, y1 - y0
    f = half_arch(2.0, 1.0 * 2 * rise / w if rise > w / 2 else 1.0, 24)           # shape of the arch over -1..1, height 0..1
    f = (f[:, 0] - 1, f[:, 1] / f[-1, 1])
    up = lambda t: np.interp(-np.abs(t), f[0], f[1])
    g = np.linspace(-1, 1, 2 * n + 1)
    along = lambda t: np.interp(np.abs(t), 1 + f[0], np.concatenate([[0], np.cumsum(np.hypot(np.diff(f[0]) * w / 2, np.diff(f[1]) * rise))]))
    for side in range(4):                                                        # four webs, each a curved triangle
        V, F, UV, at = [], [], [], {}
        for i, s in enumerate(g):
            for j, t in enumerate(g):
                if abs(s) <= abs(t) + 1e-9 and (t > 0) == (side % 2 == 0) or abs(s) < 1e-9 and abs(t) < 1e-9:
                    u, v = (s, t) if side < 2 else (t, s)
                    at[i, j] = len(V)
                    V.append((x0 + (u + 1) / 2 * w, y0 + (v + 1) / 2 * d, z + rise * up(s)))
        for i in range(2 * n):
            for j in range(2 * n):
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                have = [k for k in q if k in at]
                if len(have) < 3:
                    continue
                c = np.mean([V[at[k]] for k in have], 0)
                if hole is not None and np.hypot(c[0] - hole[0], c[1] - hole[1]) < hole[2] * (1 + 0.22 * math.sin(5 * math.atan2(c[1] - hole[1], c[0] - hole[0]) + 1)):
                    continue
                F.append(tuple(at[k] for k in have))
                UV.append([(g[k[1]] * (d if side < 2 else w) / 2, along(-abs(g[k[0]])) * (1 if g[k[0]] >= 0 else -1) + (0.37 if side % 2 else 0)) for k in have])
        j, out = (2 * n, lap) if side % 2 == 0 else (0, -lap)
        for i in range(2 * n if lap else 0):
            q = [V[at[i, j]], V[at[i + 1, j]]]
            q += [(x + (0 if side < 2 else out), y + (out if side < 2 else 0), h) for x, y, h in q[::-1]]
            F.append(tuple(range(len(V), len(V) + 4)))
            V += q
            UV.append([((g[j] * (d if side < 2 else w) / 2 + o), along(-abs(g[k])) * (1 if g[k] >= 0 else -1) + (0.37 if side % 2 else 0)) for k, o in ((i, 0), (i + 1, 0), (i + 1, out), (i, out))])
        F2 = []
        V = np.array(V)
        UV2 = []
        for fc, uv in zip(F, UV):                                                # looking down into the room
            a, b, c = V[fc[0]], V[fc[1]], V[fc[2]]
            down = np.cross(b - a, c - a)[2] < 0
            F2.append(fc if down else fc[::-1])
            UV2.append(uv if down else uv[::-1])
        p.add(V, F2, web, UV=UV2, seed=0.0)
    t = np.linspace(-1, 1, 25)
    if cross:
        for s in (1, -1):
            path = np.stack([x0 + (t + 1) / 2 * w, y0 + (s * t + 1) / 2 * d, z + rise * up(t)], 1)
            if hole is not None:
                far = np.hypot(path[:, 0] - hole[0], path[:, 1] - hole[1]) > hole[2] * 0.92
                k = len(t) // 2
                for part in (path[:k + 1][far[:k + 1]], path[k:][far[k:]]):
                    if len(part) > 2:
                        p.rib(RIB, part, rib, max(2, len(part) // 3))
            else:
                p.rib(RIB, path, rib, 9)
        if hole is None:                                                         # the boss where the ribs meet
            p.turned([(0.05, -0.34), (0.16, -0.30), (0.22, -0.22), (0.20, -0.14), (0.24, -0.08), (0.24, 0.0)], (x0 + w / 2, y0 + d / 2, z + rise), 12, rib)
    return p


def spandrel(p, a, b, z, low, high, mat=0, thick=0.0):
    """The wall between an arch of rise ``low`` from a to b (x, y) and the vault's curve of rise ``high`` above it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    u = np.linspace(0, L, 41)
    c = lambda r: np.interp(u, *pointed(L, r, 24).T)
    lo, hi = z + c(low), z + np.maximum(c(high), c(low)) + 0.02
    V, F, UV = [], [], []
    for i in range(41):
        q = a + (b - a) * u[i] / L
        V += [(q[0], q[1], lo[i]), (q[0], q[1], hi[i])]
    for i in range(40):
        F.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
        UV.append([(u[i], lo[i]), (u[i + 1], lo[i + 1]), (u[i + 1], hi[i + 1]), (u[i], hi[i])])
    return p.add(V, F, mat, UV=UV, seed=0.0)


def torch(p, at, face, iron=0, wood=1, flames=None, turn=0.0):
    """A torch in an iron bracket on a wall; face: which way the wall looks (x, y)."""
    at = np.asarray(at, float)
    d = np.array([face[0], face[1], 0.0])
    p.block((0.10, 0.10, 0.26), at + d * 0.02, 0.012, (0, 0, math.atan2(d[1], d[0])), iron)
    p.tube([at + d * 0.03 + [0, 0, -0.06], at + d * 0.13 + [0, 0, -0.10], at + d * 0.20 + [0, 0, -0.02], at + d * 0.20 + [0, 0, 0.05]], 0.012, 6, iron)
    foot, top = at + d * 0.17 + [0, 0, -0.22], at + d * 0.25 + [0, 0, 0.30]
    p.tube([foot, (foot + top) / 2, top], [0.016, 0.02, 0.024], 8, wood)
    for t in (0.55, 0.86):
        q = foot + (top - foot) * t
        p.tube([q + d * 0.036 * math.cos(a) + np.array([-d[1], d[0], 0]) * 0.036 * math.sin(a) for a in np.linspace(0, 2 * np.pi, 13)], 0.007, 5, iron)
    p.tube([top - (top - foot) * 0.16, top - (top - foot) * 0.05, top + [0, 0, 0.015]], [0.032, 0.04, 0.026], 9, wood, seed=0.02)
    if flames is not None:
        flames.append((top + [0, 0, -0.02], 0.36))
    return p


def across(p, a, b, z, rise, mat=1, joints=11, section=ARCH, core=False):
    """A pointed arch from a to b (x, y), standing at height z. core: nobody sees through its joints."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    q = pointed(L, rise, 14)
    return p.rib(section, [np.append(a + (b - a) * s / L, z + h) for s, h in q], mat, joints, core=core)


def niches(p, x, y0, y1, face, height=3.9, rows=((0.42, 1.26), (1.68, 2.52)), deep=0.75, mat=0, dark=0, course=0.42, wide=2.05, gap=None):
    """A side wall along y at x, looking toward ``face`` (+1 or -1 in x), with burial niches in it: returns their places."""
    L = y1 - y0
    n = max(1, int(L // (wide + 0.45)))
    pitch = L / n
    holes = [((i + 0.5) * pitch - wide / 2, (i + 0.5) * pitch + wide / 2, a, b) for i in range(n) for a, b in rows]
    turn, at = ((0, 0, -math.pi / 2), (x, y1, 0)) if face < 0 else ((0, 0, math.pi / 2), (x, y0, 0))
    kit.wall(p, L, height, at, turn, course, 0.35, holes, mat=mat, bevel=0.022)
    out = []
    for a, b, c, d in holes:
        m = (a + b) / 2
        y = y1 - m if face < 0 else y0 + m
        back = x + (-face) * (0.35 + deep)
        mid = x + (-face) * (0.35 + deep) / 2
        t = deep + 0.35
        p.block((t, wide + 0.3, 0.12), (mid, y, c - 0.055), 0.02, mat=mat)
        p.block((t, wide + 0.3, 0.12), (mid + (-face) * 0.33, y, d + 0.055), 0.02, mat=mat)
        p.block((0.12, wide + 0.3, d - c + 0.2), (back, y, (c + d) / 2), 0.02, mat=mat)
        for s in (-1, 1):
            p.block((t, 0.12, d - c + 0.2), (mid + (-face) * 0.33, y + s * (wide / 2 + 0.055), (c + d) / 2), 0.02, mat=mat)
        p.block((0.10, wide + 0.22, 0.10), (x + face * 0.03, y, c - 0.03), 0.02, mat=mat)       # a sill
        out.append((mid, y, c + 0.01, d))
    return out


def doorway(p, y, wide=2.4, spring=2.1, x=0.0, orders=3, mat=0, face=-1, deep=0.9):
    """A pointed doorway in a wall at y: moulded orders stepping in, looking toward ``face`` in y. Returns its top."""
    rise = wide * 0.95
    q = pointed(wide, rise, 12)
    for k in range(orders):
        o = 0.17 * k
        r = np.array([(x - wide / 2 - o, 0.0)] + [(x - wide / 2 + (s - wide / 2) * (1 + 2 * o / wide) + wide / 2, spring + h * (1 + 2 * o / wide)) for s, h in q] + [(x + wide / 2 + o, 0.0)])
        path = [(a, y + face * (0.13 * k + 0.05), b) for a, b in r]
        sec = [(-0.11, 0.17), (-0.11, 0.04), (-0.05, -0.02), (0.05, -0.02), (0.11, 0.04), (0.11, 0.17)]
        p.rib(sec, path[:2], mat, 4, up=(0, 1, 0))
        p.rib(sec, path[1:-1], mat, 11, up=(0, 1, 0))
        p.rib(sec, path[-2:], mat, 4, up=(0, 1, 0))
        for s in (0, -1):
            p.block((0.26, 0.26, 0.14), (path[s][0], y + face * (0.13 * k + 0.05), spring - 0.03), 0.02, mat=mat)
            p.block((0.27, 0.27, 0.26), (path[s][0], y + face * (0.13 * k + 0.05), 0.13), 0.025, mat=mat)
    return spring + rise


def steps(p, at, size, n=3, tread=0.32, height=0.16, mat=0):
    """A stepped platform of separate stones; at: middle of its foot. Returns its top."""
    x, y, z = at
    w, d = size
    for i in range(n):
        ww, dd = w + 2 * tread * (n - 1 - i), d + 2 * tread * (n - 1 - i)
        zz = z + height * (i + 0.5)
        if i < n - 1:                                                             # only the edge shows
            for s in (-1, 1):
                k = max(2, int(ww / 0.9))
                cut_ = np.linspace(-ww / 2, ww / 2, k + 1) + np.concatenate([[0], p.rng.uniform(-0.12, 0.12, k - 1), [0]])
                for a, b in zip(cut_[:-1], cut_[1:]):
                    p.block((b - a - 0.008, tread + 0.1, height), (x + (a + b) / 2, y + s * (dd / 2 - tread / 2 - 0.05), zz + p.rng.normal(0, 0.003)), 0.022, (p.rng.normal(0, 0.006), 0, 0), mat, 0.4)
                k = max(2, int((dd - 2 * tread) / 0.9))
                cut_ = np.linspace(-dd / 2 + tread + 0.1, dd / 2 - tread - 0.1, k + 1)
                for a, b in zip(cut_[:-1], cut_[1:]):
                    p.block((tread + 0.1, b - a - 0.008, height), (x + s * (ww / 2 - tread / 2 - 0.05), y + (a + b) / 2, zz + p.rng.normal(0, 0.003)), 0.022, (0, p.rng.normal(0, 0.006), 0), mat, 0.4)
        else:
            nx, ny = max(2, int(ww / 0.8)), max(1, int(dd / 0.8))
            for i_ in range(nx):
                for j_ in range(ny):
                    p.block((ww / nx - 0.008, dd / ny - 0.008, height), (x - ww / 2 + (i_ + 0.5) * ww / nx, y - dd / 2 + (j_ + 0.5) * dd / ny, zz), 0.02, mat=mat)
    return z + n * height


def sarcophagus(p, at, turn=0.0, size=(0.98, 2.25, 0.92), lid=(0.34, 0.10, 0.13), mat=0):
    """A stone coffin along y with blind arches carved round it and its lid pushed aside. lid: how far across, along, and turned."""
    R = rot(0, 0, turn)
    at = np.asarray(at, float)
    w, d, h = size
    put = lambda s, c, b=0.018, t=(0, 0, 0), ch=0.2: p.block(s, np.asarray(c, float) @ R.T + at, b, R @ rot(*t), mat, ch, seed=0.31)
    put((w + 0.22, d + 0.22, 0.12), (0, 0, 0.06), 0.025)
    put((w + 0.12, d + 0.12, 0.08), (0, 0, 0.155), 0.03)
    t = 0.13
    z0, z1 = 0.19, h - 0.09
    for s in (-1, 1):
        put((t, d, z1 - z0), (s * (w - t) / 2, 0, (z0 + z1) / 2))
        put((w - 2 * t, t, z1 - z0), (0, s * (d - t) / 2, (z0 + z1) / 2))
        put((t + 0.07, d + 0.09, 0.09), (s * (w - t) / 2 + s * 0.01, 0, h - 0.045), 0.022)
        put((w - 2 * t - 0.02, t + 0.07, 0.09), (0, s * (d - t) / 2 + s * 0.01, h - 0.045), 0.022)
    put((w - 0.2, d - 0.2, 0.05), (0, 0, z0 + 0.03))
    sec = [(-0.028, 0.02), (-0.028, -0.025), (-0.012, -0.04), (0.012, -0.04), (0.028, -0.025), (0.028, 0.02)]

    def arcade(L, n, place):
        for i in range(n):
            a = -L / 2 + (i + 0.5) * L / n
            ww = L / n - 0.05
            q = pointed(ww, ww * 0.85, 7)
            foot, spring = z0 + 0.06, z1 - 0.10 - ww * 0.85
            path = [(a - ww / 2, foot)] + [(a - ww / 2 + s, spring + e) for s, e in q] + [(a + ww / 2, foot)]
            P3 = np.array([place(u, v) for u, v in path])
            out = np.asarray(place(0, 0, 1.0)) - np.asarray(place(0, 0, 0.0))
            V, F = kit.sweep(sec, P3, up=-out)
            p.add(V, F, mat, at, R, N=kit._facet(V, F), seed=0.31)
            V, F = kept(("quatre",), lambda: carve(lambda P: join(join(d_ball(P, (0.03, 0, 0), 0.036), d_ball(P, (-0.03, 0, 0), 0.036), 0.01), join(d_ball(P, (0, 0.03, 0), 0.036), d_ball(P, (0, -0.03, 0), 0.036), 0.01), 0.01),
                                                  (-0.08,) * 3, (0.08,) * 3, 0.008, 160))
            M = np.stack([np.asarray(place(1, 0)) - place(0, 0), np.asarray(place(0, 1)) - place(0, 0), out], 1)
            p.add(V * [1, 1, 0.4], F, mat, np.asarray(place(a, spring + ww * 0.32)) @ R.T + at, R @ M, seed=0.31)
    for s in (-1, 1):
        arcade(d - 0.06, 6, lambda u, v, o=0.0, s=s: (s * (w / 2 + o), -s * -u, v))
        arcade(w - 0.04, 3, lambda u, v, o=0.0, s=s: (-s * u, s * (d / 2 + o), v))
    # the lid: a flat slab, a sloping top, a raised cross
    dx, dy, a = lid
    L = R @ rot(0, math.radians(1.5), a)
    o = at + np.array([dx, dy, h + 0.0]) @ R.T
    W, D = w + 0.10, d + 0.10
    p.block((W, D, 0.08), o + np.array([0, 0, 0.045]) @ L.T, 0.02, L, mat, 0.5, seed=0.62)
    sec = [(-W / 2 + 0.03, 0.08), (W / 2 - 0.03, 0.08), (W / 2 - 0.03, 0.10), (0.17, 0.215), (-0.17, 0.215), (-W / 2 + 0.03, 0.10)]
    V, F = kit.sweep(sec, [(0, -D / 2 + 0.03, 0), (0, 0, 0), (0, D / 2 - 0.03, 0)])
    p.add(V, F, mat, o, L, N=kit._facet(V, F), seed=0.62)
    p.block((0.10, D * 0.84, 0.05), o + np.array([0, 0, 0.225]) @ L.T, 0.018, L, mat, 0.3, seed=0.62)
    p.block((0.50, 0.10, 0.052), o + np.array([0, D * 0.2, 0.225]) @ L.T, 0.018, L, mat, 0.3, seed=0.62)
    p.turned([(0.17, 0.0), (0.17, 0.03), (0.15, 0.045), (0.125, 0.03), (0.0, 0.028)], o + np.array([0, D * 0.2, 0.21]) @ L.T, 20, mat, turn=L, seed=0.62)
    return p


def coffin(p, at, turn=(0, 0, 0), size=1.0, lid=True, wood=0, iron=1, broken=False):
    """A wooden coffin, shoulders and all, lying along y with its foot at -y; at: middle of its bottom."""
    R = rot(*turn)
    at = np.asarray(at, float)
    out = np.array([(-0.20, -0.95), (0.20, -0.95), (0.33, 0.52), (0.24, 0.95), (-0.24, 0.95), (-0.33, 0.52)]) * size
    h = 0.36 * size

    def slab(poly, z0, z1, mat, seed):
        n = len(poly)
        V = np.array([(x, y, z) for z in (z0, z1) for x, y in poly])
        F = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        UV = [[(V[i][0], V[i][1]) for i in f] for f in F[:2]] + [[(V[i][2], V[i][0] + V[i][1]) for i in f] for f in F[2:]]
        p.add(*_flat(V, F), mat, at, R, N=_flat_n(V, F), UV=UV, seed=seed)
    slab(out, 0, 0.025 * size, wood, p.rng.random())
    for i in range(6):
        a, b = np.append(out[i], 0), np.append(out[(i + 1) % 6], 0)
        d = b - a
        L = np.linalg.norm(d)
        ang = math.atan2(d[1], d[0])
        for k in range(2):
            V, F, e, N = kit.box((L + 0.015, 0.024 * size, h / 2 - 0.004), 0.005)
            UV = [[(V[v][2], V[v][0]) for v in f] for f in F]
            Q = R @ rot(0, 0, ang)
            p.add(V, F, wood, ((a + b) / 2 + [0, 0, 0.02 * size + h * (0.25 + 0.5 * k)]) @ R.T + at, Q, N=N, UV=UV, edge=e)
        if i in (1, 5):
            for t in (0.25, 0.75):
                c = a + d * t
                p.block((0.05, 0.035 * size, h + 0.02), (c + [0, 0, h / 2 + 0.02 * size]) @ R.T + at, 0.006, R @ rot(0, 0, ang), iron)
    if lid:
        xs = np.array([-0.36, -0.13, 0.11, 0.36]) * size
        for i in range(3):                                                        # three planks along it
            if broken and i == 1:
                continue
            a, b = xs[i] + 0.003, xs[i + 1] - 0.003
            poly = _clip(out * 1.05, a, b)
            slab(poly, h + 0.022 * size, h + 0.05 * size, wood, p.rng.random())
        for y in (-0.6, 0.0, 0.62):
            wdt = np.interp(y * size, [-0.95 * size, 0.52 * size, 0.95 * size], [0.42, 0.68, 0.5]) * size
            p.block((wdt + 0.03, 0.055, 0.018), np.array([0, y * size, h + 0.058 * size]) @ R.T + at, 0.005, R, iron)
    return p


def _flat(V, F):
    VV, FF = [], []
    for f in F:
        FF.append(tuple(range(len(VV), len(VV) + len(f))))
        VV += [V[i] for i in f]
    return np.array(VV), FF


def _flat_n(V, F):
    N = []
    for f in F:
        n = sum(np.cross(V[f[i]] - V[f[0]], V[f[i + 1]] - V[f[0]]) for i in range(1, len(f) - 1))
        N += [unit(n)] * len(f)
    return np.array(N)


def _clip(poly, a, b):
    """The part of a polygon with x between a and b."""
    for lim, keep in ((a, 1), (b, -1)):
        out = []
        for i in range(len(poly)):
            p, q = poly[i], poly[(i + 1) % len(poly)]
            pin, qin = keep * (p[0] - lim) >= 0, keep * (q[0] - lim) >= 0
            if pin:
                out.append(p)
            if pin != qin:
                t = (lim - p[0]) / (q[0] - p[0])
                out.append(p + (q - p) * t)
        poly = np.array(out)
    return poly


def urn(p, at, size=1.0, mat=0, turn=None):
    r = np.array([(0.10, 0), (0.115, 0.012), (0.10, 0.035), (0.075, 0.05), (0.115, 0.10), (0.165, 0.18), (0.185, 0.27), (0.165, 0.35), (0.11, 0.41), (0.085, 0.44), (0.09, 0.48),
                  (0.125, 0.50), (0.125, 0.515), (0.095, 0.51), (0.07, 0.46), (0.0, 0.45)]) * size
    return p.turned(r, at, 18, mat, turn)


# ------------------------------------------------------------------------------------------------- light, iron, roots

def candles(p, at, n=6, spread=0.22, wax=0, flames=None, tall=(0.06, 0.26), thick=(0.018, 0.034), pool=True):
    """Candles standing together in their own wax. Adds each flame's place to ``flames``."""
    at = np.asarray(at, float)
    for i in range(n):
        a, r = p.rng.uniform(0, 6.283), spread * math.sqrt(p.rng.random()) if i else 0.0
        c = at + [math.cos(a) * r, math.sin(a) * r, 0]
        h, t = p.rng.uniform(*tall), p.rng.uniform(*thick)
        m = 10
        rings = [(t * 1.9, 0.0), (t * 1.5, 0.006), (t * 1.12, 0.018), (t * 1.02, h * 0.4), (t, h * 0.8), (t * 1.05, h - 0.004), (t * 0.92, h), (t * 0.7, h - 0.010), (0.0, h - 0.012)]
        V, F = kit.lathe(rings, m)
        V[:, :2] *= (1 + 0.14 * noise(V * 18 + i * 7, 1, 2, 5))[:, None]
        for ring in (3, 4, 5, 6):                                                  # one side has run
            V[ring * m:(ring + 1) * m, 2] -= np.clip(np.cos(2 * np.pi * np.arange(m) / m - a), 0, 1) * h * 0.10 * (ring > 4)
        p.add(V, F, wax, c)
        for k in range(p.rng.integers(1, 4)):                                       # drips
            b = p.rng.uniform(0, 6.283)
            d = np.array([math.cos(b), math.sin(b), 0]) * t
            L = p.rng.uniform(0.3, 0.8) * h
            p.tube([c + d + [0, 0, h - 0.01], c + d * 1.1 + [0, 0, h - L / 2], c + d * 1.14 + [0, 0, h - L]], [0.003, 0.0045, 0.007], 5, wax)
        p.tube([c + [0, 0, h - 0.012], c + [0.001, 0, h + 0.012]], 0.0016, 4, wax, seed=0.999)
        if flames is not None:
            flames.append((c + [0, 0, h + 0.004], p.rng.uniform(0.045, 0.07)))
    if pool:
        a = 2 * np.pi * np.arange(22) / 22
        r = spread * (0.95 + 0.35 * np.sin(3 * a + p.rng.uniform(0, 6)) * p.rng.uniform(0.4, 1))
        V = np.concatenate([np.stack([np.cos(a) * r * s, np.sin(a) * r * s, np.full(22, z)], 1) for s, z in ((1.12, 0.0), (1.04, 0.006), (0.8, 0.009))] + [[(0, 0, 0.01)]])
        F = [(k * 22 + i, k * 22 + (i + 1) % 22, (k + 1) * 22 + (i + 1) % 22, (k + 1) * 22 + i) for k in range(2) for i in range(22)] + [(44 + i, 44 + (i + 1) % 22, 66) for i in range(22)]
        p.add(V, F, wax, at)
    return p


def brazier(p, at, iron=0, coal=1, flames=None, size=1.0):
    """An iron bowl of fire on three legs."""
    at = np.asarray(at, float)
    s = size
    p.turned([(0.05 * s, 0.78 * s), (0.17 * s, 0.80 * s), (0.26 * s, 0.88 * s), (0.305 * s, 0.99 * s), (0.315 * s, 1.03 * s), (0.335 * s, 1.035 * s), (0.335 * s, 1.055 * s), (0.30 * s, 1.055 * s), (0.27 * s, 0.98 * s), (0.0, 0.93 * s)], at, 20, iron)
    for k in range(3):
        t = k * 2.0944 + 0.4
        d = np.array([math.cos(t), math.sin(t), 0])
        p.tube([at + d * 0.36 * s + [0, 0, 0.0], at + d * 0.30 * s + [0, 0, 0.10 * s], at + d * 0.17 * s + [0, 0, 0.42 * s], at + d * 0.20 * s + [0, 0, 0.70 * s], at + d * 0.325 * s + [0, 0, 1.02 * s], at + d * 0.40 * s + [0, 0, 1.12 * s]],
               np.array([0.026, 0.02, 0.018, 0.018, 0.018, 0.010]) * s, 7, iron)
    p.tube([at + [math.cos(a) * 0.205 * s, math.sin(a) * 0.205 * s, 0.40 * s] for a in np.linspace(0, 2 * np.pi, 21)], 0.012 * s, 6, iron)
    for i in range(26):
        a, r = p.rng.uniform(0, 6.283), 0.25 * s * math.sqrt(p.rng.random())
        V, F = rock((0.10 * s, 0.09 * s, 0.07 * s), 50 + i % 6, 2)
        p.add(V, F, coal, at + [math.cos(a) * r, math.sin(a) * r, 0.985 * s + 0.05 * s * (1 - r / 0.25)], (0, 0, a), flat=True)
    if flames is not None:
        flames.append((at + [0, 0, 0.99 * s], 0.72 * s))
    return p


def chain(p, a, b, link=0.055, thick=0.008, mat=0, sag=0.0):
    """Links from a to b, each a quarter turn from the last."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    n = max(2, int(L / (link * 0.72)))
    t = np.linspace(0, 1, n)
    pts = a + (b - a) * t[:, None] - np.array([0, 0, 1]) * (sag * 4 * t * (1 - t))[:, None]
    T, S, U = kit.frames(pts)
    for i in range(n):
        s, d = (S[i], T[i]) if i % 2 else (U[i], T[i])
        ang = np.linspace(0, 2 * np.pi, 11)
        ring = [pts[i] + d * math.cos(q) * link / 2 + s * math.sin(q) * link * 0.30 for q in ang]
        p.tube(ring, thick, 5, mat, ends=False)
    return p


def ring_of_candles(p, at, top, radius=0.75, n=10, iron=0, wax=1, flames=None, tilt=0.06):
    """An iron hoop on three chains with candles round it."""
    at = np.asarray(at, float)
    R = rot(tilt, tilt * 0.6, 0.3)
    c, s = np.cos, np.sin
    hoop = [at + np.array([c(a) * radius, s(a) * radius, 0]) @ R.T for a in np.linspace(0, 2 * np.pi, 33)]
    V, F = kit.sweep([(-0.006, -0.035), (0.006, -0.035), (0.006, 0.035), (-0.006, 0.035)], hoop, ends=False)
    p.add(V, F, iron, N=kit._facet(V, F))
    for k in range(2):
        a = k * np.pi / 2 + 0.3
        p.block((radius * 2, 0.03, 0.016), at, 0.004, R @ rot(0, 0, a), iron)
    for k in range(3):
        a = k * 2.0944
        chain(p, at + np.array([c(a) * radius, s(a) * radius, 0.03]) @ R.T, at + [0, 0, 0.95], mat=iron)
    chain(p, at + [0, 0, 0.93], (at[0], at[1], top), mat=iron)
    for k in range(n):
        a = 2 * np.pi * (k + 0.5) / n
        q = at + np.array([c(a) * radius, s(a) * radius, 0.035]) @ R.T
        p.turned([(0.015, 0), (0.045, 0.012), (0.052, 0.024), (0.045, 0.02), (0.0, 0.014)], q, 10, iron)
        if p.rng.random() < 0.85:
            candles(p, q + [0, 0, 0.012], 1, 0.0, wax, flames, (0.07, 0.15), (0.015, 0.019), pool=False)
    return p


def root(p, start, way, length=2.0, thick=0.05, mat=0, down=0.35, wander=0.5, fork=2, surface=None):
    """A root (or a bare branch) feeling its way from start, forking. surface(point) may push points onto a wall."""
    P, d, r = [np.asarray(start, float)], unit(way), [thick]
    n = max(5, int(length / 0.14))
    for i in range(n):
        d = unit(d + p.rng.normal(0, wander * 0.32, 3) + np.array([0, 0, -down * 0.22]))
        q = P[-1] + d * length / n
        P.append(surface(q) if surface else q)
        r.append(thick * (1 - 0.86 * (i + 1) / n))
        if fork and i > 1 and p.rng.random() < 0.26:
            root(p, P[-1], unit(d + p.rng.normal(0, 0.65, 3)), length * (1 - i / n) * p.rng.uniform(0.45, 0.8), r[-1] * 0.72, mat, down, wander, fork - 1, surface)
    p.tube(P, r, 8 if thick > 0.03 else 6 if thick > 0.012 else 4, mat)
    return p


def rubble(p, at, spread=1.0, n=40, size=(0.05, 0.4), mat=0, heap=0.35):
    """A heap of fallen stones, big ones in the middle."""
    at = np.asarray(at, float)
    for i in range(n):
        a, r = p.rng.uniform(0, 6.283), spread * p.rng.random() ** 0.7
        s = size[0] + (size[1] - size[0]) * p.rng.random() ** 2.2 * (1.15 - 0.6 * r / spread)
        z = heap * max(0, 1 - r / spread) * p.rng.uniform(0.2, 1)
        c = at + [math.cos(a) * r, math.sin(a) * r, z + s * 0.28]
        t = p.rng.uniform(-0.5, 0.5, 3) + [0, 0, a]
        if s > 0.18 and p.rng.random() < 0.6:
            p.block(np.array([1.35, 0.95, 0.7]) * s, c, s * 0.07, t, mat, 0.8)
        else:
            V, F = rock(np.array([1.2, 0.95, 0.75]) * s, 100 + i % 14, 3 if s > 0.16 else 2)
            p.add(V, F, mat, c, t, flat=s < 0.12)
    return p


# ------------------------------------------------------------------------------------------------- the graveyard

def headstone(p, at, kind="round", size=(0.62, 0.14, 0.95), turn=(0, 0, 0), mat=0):
    """A gravestone looking toward -y: round, pointed, shouldered or broken."""
    w, t, h = size
    R = rot(*turn)
    if kind == "pointed":
        q = pointed(w, w * 0.7, 7) + [-w / 2, h - w * 0.7]
    elif kind == "shoulder":
        r = w * 0.32
        a = np.linspace(np.pi, 0, 11)
        q = np.concatenate([[(-w / 2, h - r * 1.25), (-w / 2 + 0.03, h - r * 1.1), (-r, h - r * 1.1)], np.stack([np.cos(a) * r, h - r + np.sin(a) * r], 1), [(r, h - r * 1.1), (w / 2 - 0.03, h - r * 1.1), (w / 2, h - r * 1.25)]])
    elif kind == "broken":
        x = np.linspace(-w / 2, w / 2, 8)
        q = np.stack([x, h * 0.55 + x * 0.45 + p.rng.uniform(-0.05, 0.05, 8)], 1)
    else:
        a = np.linspace(np.pi, 0, 13)
        q = np.stack([np.cos(a) * w / 2, h - w * 0.42 + np.sin(a) * w * 0.42], 1)
    out = np.concatenate([[(-w / 2, -0.2)], q, [(w / 2, -0.2)]])
    mid = np.array([0, (h - 0.2) / 2])
    b = 0.016
    inner = out + unit2(mid - out) * b * 1.4
    V, F, E = [], [], []
    n = len(out)
    for y, ring in ((t / 2 - b, out), (t / 2, inner)):
        V += [(a_, -y, z) for a_, z in ring]
    for y, ring in ((t / 2, inner), (t / 2 - b, out)):
        V += [(a_, y, z) for a_, z in ring]
    F.append(tuple(range(n, 2 * n))[::-1])
    E.append(0.0)
    F.append(tuple(range(2 * n, 3 * n)))
    E.append(0.0)
    for i in range(n):
        j = (i + 1) % n
        for a_, b_, e in ((0, 1, 1.0), (2, 3, 1.0), (3, 0, 0.0)):
            F.append((a_ * n + i, a_ * n + j, b_ * n + j, b_ * n + i)[::-1])
            E.append(e)
    V = np.array(V)
    if kit.signed_volume(V, F) < 0:
        F = [f[::-1] for f in F]
    p.add(*_flat(V, F), mat, at, R, N=_flat_n(V, F), edge=E)
    at = np.asarray(at, float)
    if kind != "broken":                                                          # a carved line round the edge, a worn cross or skull
        frame = np.concatenate([[(-w / 2 + 0.06, 0.18)], (q - mid) * [0.80, 0.86] + mid, [(w / 2 - 0.06, 0.18)]])
        V, F = kit.sweep([(-0.010, 0.0), (-0.006, -0.010), (0.006, -0.010), (0.010, 0.0)], [(a_, -t / 2 + 0.001, z) for a_, z in frame], up=(0, 1, 0), ends=False)
        p.add(V, F, mat, at, R, N=kit._facet(V, F), seed=p.seed[-1])
        if p.rng.random() < 0.5:
            for s, c in (((0.045, 0.03, 0.30), (0, -t / 2, h * 0.62)), ((0.19, 0.03, 0.045), (0, -t / 2, h * 0.68))):
                p.block(s, np.array(c) @ R.T + at, 0.008, R, mat, 0, seed=p.seed[-1])
        for k in range(4):                                                        # lines of writing, too worn to read
            zz, L = h * 0.42 - k * 0.065, w * p.rng.uniform(0.28, 0.6)
            x = -L / 2
            while x < L / 2 and zz > 0.16:
                m = p.rng.uniform(0.012, 0.035)
                p.block((m, 0.010, 0.026), np.array((x + m / 2, -t / 2, zz)) @ R.T + at, 0.004, R, mat, 0, seed=0.03)
                x += m + 0.012
    return p


def unit2(v):
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


def cross(p, at, height=1.5, turn=(0, 0, 0), mat=0, ring=True):
    """A stone cross on a stepped foot, with a ring round its middle."""
    R, at = rot(*turn), np.asarray(at, float)
    h = height
    seed = p.rng.random()
    for size, c in (((0.62, 0.42, 0.22), (0, 0, 0.05)), ((0.46, 0.30, 0.16), (0, 0, 0.23)), ((0.17, 0.13, h - 0.3), (0, 0, 0.3 + (h - 0.3) / 2)), ((0.66 * h / 1.5, 0.125, 0.165), (0, 0, h * 0.76))):
        p.block(size, np.array(c) @ R.T + at, 0.022, R, mat, 0.4, seed=seed)
    if ring:
        r = 0.235 * h / 1.5
        path = [np.array((math.cos(a) * r, 0, h * 0.76 + math.sin(a) * r)) @ R.T + at for a in np.linspace(0, 2 * np.pi, 25)]
        V, F = kit.sweep([(-0.045, -0.026), (0.045, -0.026), (0.045, 0.026), (-0.045, 0.026)], path, up=np.array([0, 1, 0.0]) @ R.T, ends=False)
        p.add(V, F, mat, N=kit._facet(V, F), seed=seed)
    return p


def railing(p, a, b, height=1.35, mat=0, gap=0.16, lean=0.0, missing=0.08):
    """Iron railings from a to b: spear heads, two rails, a post every two metres and a half."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm((b - a)[:2])
    d = (b - a) / L
    side = np.array([-d[1], d[0], 0])
    ang = math.atan2(d[1], d[0])
    n = int(L / gap)
    for i in range(n + 1):
        if p.rng.random() < missing:
            continue
        q = a + d * i * L / n
        tilt = p.rng.normal(0, 0.012) + lean * math.sin(i * 0.23)
        top = q + side * tilt * height + [0, 0, height * p.rng.uniform(0.985, 1.01)]
        p.tube([q - [0, 0, 0.1], top], 0.0095, 5, mat, ends=False)
        p.turned([(0.0095, -0.005), (0.018, 0.0), (0.012, 0.012), (0.022, 0.035), (0.0, 0.12)], top, 6, mat)
    for z in (0.16, height - 0.16):
        p.block((L, 0.035, 0.012), (a + b) / 2 + side * lean * 0.2 + [0, 0, z], 0.003, (0, -math.asin((b - a)[2] / max(L, 1e-6)), ang), mat)
    for i in range(int(L / 2.5) + 1):
        q = a + d * min(L, i * 2.5)
        p.block((0.05, 0.05, height + 0.25), q + [0, 0, height / 2], 0.008, (0, 0, ang), mat)
        p.turned([(0.03, 0), (0.045, 0.02), (0.03, 0.04), (0.048, 0.08), (0.03, 0.115), (0.0, 0.16)], q + [0, 0, height + 0.12], 8, mat)
    return p


def tree(p, at, height=6.0, thick=0.32, seed=1, mat=0, lean=(0.1, 0.0)):
    """A dead tree: a twisted trunk that splits and splits again."""
    rng = np.random.default_rng(seed)
    at = np.asarray(at, float)

    def limb(start, d, L, r, level):
        n = max(4, int(L / (0.22 if level < 2 else 0.16)))
        P, R = [start], [r]
        for i in range(n):
            pull = np.array([0, 0, 0.10 if level < 2 else 0.03])
            d = unit(d + rng.normal(0, 0.15 + 0.07 * level, 3) + pull)
            P.append(P[-1] + d * L / n)
            R.append(r * (1 - 0.86 * ((i + 1) / n) ** (1.5 if level == 0 else 1.0)))
        p.tube(P, np.array(R) * (1 + 0.10 * rng.normal(size=len(R)) * (level < 2)), [12, 8, 6, 4, 3][level], mat)
        if level >= 4:
            return
        for k in range([7, 5, 4, 3][level]):
            i = rng.integers(max(1, int(n * (0.42 if level == 0 else 0.3))), n + 1)
            side = unit(np.cross(d, rng.normal(size=3)))
            limb(P[i], unit(d * 0.55 + side * rng.uniform(0.6, 1.1) + [0, 0, 0.15]), L * rng.uniform(0.42, 0.70), max(R[i] * rng.uniform(0.55, 0.8), r * 0.10), level + 1)
    limb(at - [0, 0, 0.2], unit(np.array([*lean, 1.0])), height * 0.48, thick, 0)
    for k in range(6):                                                            # roots spreading out
        a = k * 1.047 + rng.uniform(-0.3, 0.3)
        d = np.array([math.cos(a), math.sin(a), 0])
        p.tube([at + d * 0.02 + [0, 0, 0.55], at + d * thick * 0.95 + [0, 0, 0.18], at + d * thick * 2.0 + [0, 0, 0.02], at + d * thick * 3.6 + [0, 0, -0.10]], [thick * 0.55, thick * 0.42, thick * 0.26, 0.03], 7, mat)
    return p


def grass(p, spots, height=(0.10, 0.32), mat=0, blades=7):
    """Tufts of dead grass."""
    for x, y, z in spots:
        for k in range(blades):
            a = p.rng.uniform(0, 6.283)
            d = np.array([math.cos(a), math.sin(a), 0])
            h, w = p.rng.uniform(*height), p.rng.uniform(0.004, 0.008)
            o = np.array([x, y, z - 0.01]) + d * 0.02
            s = np.array([-d[1], d[0], 0]) * w
            b = p.rng.uniform(0.2, 0.75) * h
            q = [o, o + d * b * 0.25 + [0, 0, h * 0.55], o + d * b + [0, 0, h * 0.92]]
            V = np.array([q[0] - s, q[0] + s, q[1] + s * 0.8, q[1] - s * 0.8, q[2]])
            p.add(V, [(0, 1, 2, 3), (3, 2, 4)], mat, flat=False)
    return p


if __name__ == "__main__":
    kit.fresh()
    for name, limit, make in (
            ("column", "column", lambda p: column(p, (0, 0, 0))), ("vault bay", "wall", lambda p: bay(p, -2.8, 2.8, 0, 4, 2.6, 2.9)), ("niche wall, 4 m", "wall", lambda p: niches(p, 5, 0, 4, -1)),
            ("doorway", "wall", lambda p: doorway(p, 0)), ("sarcophagus", "showpiece", lambda p: sarcophagus(p, (0, 0, 0))), ("coffin", "prop", lambda p: coffin(p, (0, 0, 0))),
            ("skull", "prop", lambda p: skull(p, (0, 0, 0))), ("shrouded dead", "large prop", lambda p: shrouded(p, (0, 0, 0))), ("urn", "prop", lambda p: urn(p, (0, 0, 0))),
            ("brazier", "large prop", lambda p: brazier(p, (0, 0, 0))), ("headstone", "large prop", lambda p: headstone(p, (0, 0, 0))), ("cross", "prop", lambda p: cross(p, (0, 0, 0))),
            ("dead tree", "tree", lambda p: tree(p, (0, 0, 0)))):
        p = Piece(1)
        make(p)
        V, F = np.concatenate(p.V), p.F
        print(f"{name:18} {p.triangles():6} triangles, limit {kit.LIMITS[limit]}, volume {kit.signed_volume(V, F):7.3f}")


# ------------------------------------------------------------------------------------------------- what the rooms one plays in need besides

def mourner_shape(P):
    """A hooded figure of stone in a long robe, its head bowed, its hands before it: 1.8 m, looking toward -y."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    X = np.stack([np.abs(x), y, z], 1)
    th = np.arctan2(x, 0.04 - y)
    fall = np.clip((1.30 - z) / 1.2, 0, 1)
    d = d_limb(P, (0, 0.03, 1.33), (0, 0.05, 0.05), 0.175, 0.315)
    d = d + fall * (0.026 * np.abs(np.sin(5.5 * th + 0.5 * z)) ** 0.7 + 0.012 * np.sin(17 * th - 1.6 * z + 1)) - 0.014 * fall
    d = join(d, d_limb(X, (0.0, 0.04, 1.46), (0.19, 0.04, 1.43), 0.115, 0.095), 0.08)
    d = join(d, d_limb(X, (0.225, 0.03, 1.40), (0.275, -0.03, 1.13), 0.080, 0.085), 0.045)
    d = join(d, d_limb(X, (0.275, -0.03, 1.13), (0.080, -0.285, 1.16), 0.085, 0.070), 0.04)
    for u, drop in ((0.25, 0.30), (0.55, 0.42), (0.85, 0.34)):                                   # its sleeves
        q = np.array([0.275 - 0.195 * u, -0.03 - 0.255 * u, 1.13])
        d = join(d, d_limb(X, q, q + [0.015, 0.02, -drop], 0.062, 0.022), 0.055)
    d = join(d, d_ball(X, (0.046, -0.335, 1.165), (0.044, 0.055, 0.040)), 0.018)
    hood = d_ball(P, (0, -0.035, 1.655), (0.135, 0.165, 0.170))
    hood = join(hood, d_limb(P, (0, 0.03, 1.765), (0, 0.17, 1.66), 0.070, 0.035), 0.07)
    hood = join(hood, d_limb(X, (0.12, -0.02, 1.55), (0.10, -0.13, 1.42), 0.055, 0.030), 0.06)
    d = join(d, hood, 0.055)
    d = cut(d, d_ball(P, (0, -0.185, 1.625), (0.086, 0.135, 0.118)), 0.018)
    return d + 0.004 * noise(P, 6.0, 2, 5)


def mourner(p, at, turn=0.0, size=1.0, mat=0, faces=5200, bowl=True, flames=None, wax=None):
    """The figure on its foot of stone; bowl: it holds one, with candles in it (in ``wax``, another Piece's or this one's)."""
    V, F = kept(("mourner", faces), lambda: carve(mourner_shape, (-0.48, -0.50, -0.02), (0.48, 0.48, 1.90), 0.017, faces))
    R, at = rot(0, 0, turn), np.asarray(at, float)
    foot, seed = 0.40, p.rng.random()
    for s, z0, h in ((0.96, 0.0, 0.14), (0.84, 0.14, foot - 0.22), (0.92, foot - 0.08, 0.08)):
        p.block((s, s, h), at + [0, 0, z0 + h / 2], 0.022, R, mat, 0.35, seed=seed)
    V = V.copy()
    V[:, 2] = np.maximum(V[:, 2], 0)
    p.add(V, F, mat, at + [0, 0, foot], R, size, seed=seed)
    if bowl:
        c = np.array([0, -0.36, 1.185]) * size @ R.T + at + [0, 0, foot]
        p.turned([(0.035, 0.0), (0.045, 0.012), (0.10, 0.035), (0.15, 0.085), (0.162, 0.115), (0.150, 0.118), (0.10, 0.070), (0.0, 0.055)], c, 18, mat, seed=seed)
        if flames is not None:
            candles(wax or p, c + [0, 0, 0.065], 5, 0.085, 0, flames, (0.05, 0.13), (0.016, 0.024), pool=False)
        return c + [0, 0, 0.30]
    return at + [0, 0, foot + 1.8]


def ledger(p, at=(0, 0, 0), size=(1.0, 2.05, 0.14), turn=0.0, mat=0, seed=0.4):
    """The slab over a grave in a floor: a border, a cross, a skull over crossed bones, all worn by feet. Its top is at ``at``, along y."""
    R, at, (w, d, h) = rot(0, 0, turn), np.asarray(at, float), size
    put = lambda s, c, b, t=0.0, k=0.0: p.block(s, np.array(c, float) @ R.T + at, b, R @ rot(0, 0, t), mat, k, seed=seed)
    put((w, d, h), (0, 0, -h / 2), 0.022, k=0.5)
    e, z = 0.012, 0.004
    for s in (-1, 1):
        put((0.045, d - 0.16, e), (s * (w / 2 - 0.09), 0, z), 0.004)
        put((w - 0.22, 0.045, e), (0, s * (d / 2 - 0.09), z), 0.004)
    put((0.085, d * 0.50, e), (0, d * 0.10, z), 0.005)
    put((w * 0.46, 0.085, e), (0, d * 0.20, z), 0.005)
    V, F = kept(("skull", 420, False, 0.0), lambda: carve(lambda P: skull_shape(P, False, True, 0.0), (-8.5, -11, -11.5), (8.5, 12, 11.5), 0.6, 420))
    p.add(V * [1, 0.32, 1], F, mat, np.array([0, -d * 0.27, -0.004]) @ R.T + at, R @ rot(math.pi / 2, 0, 0) @ np.diag([1, 1, 1.0]), 0.0085, seed=seed)
    for s in (-1, 1):
        put((0.34, 0.036, e * 1.2), (0, -d * 0.345, z), 0.006, s * 0.55)
    return p


def bone_wall(p, length, at=(0, 0, 0), turn=0.0, top=2.2, mat=0, stone=None, gaps=()):
    """A wall built of the dead, looking toward -y: courses of long bones, their ends outward, and a row of skulls on each.
    gaps: (from, to) along it left free."""
    R, at = rot(0, 0, turn), np.asarray(at, float)
    rng = p.rng
    k = 8
    a = 2 * np.pi * np.arange(k) / k
    end = np.stack([np.cos(a) * (1 + 0.35 * np.cos(2 * a)), np.sin(a) * (1 - 0.10 * np.cos(2 * a))], 1) * 0.030      # two knuckles side by side
    ring = lambda s, y: np.column_stack([end[:, 0] * s, np.full(k, y), end[:, 1] * s])
    knob = np.concatenate([ring(1.0, 0.032), ring(0.78, 0.004), [[0, 0.010, 0]]])                      # (its shaft nobody sees)
    faces = [(j, (j + 1) % k, k + (j + 1) % k, k + j) for j in range(k)] + [(k + j, k + (j + 1) % k, 2 * k) for j in range(k)]
    free = lambda x: not any(g0 < x < g1 for g0, g1 in gaps)
    z, course = 0.02, 0
    while z < top - 0.16:
        for row in range(5):                                                                     # bones
            n = int(length / 0.082)
            for i in range(n):
                x = (i + 0.5 + 0.5 * (row % 2)) * length / n
                if x < length and free(x):
                    p.add(knob, faces, mat, np.array([x + rng.normal(0, 0.005), rng.normal(0, 0.012), z + 0.034 + row * 0.060]) @ R.T + at, R @ rot(0, rng.uniform(0, 3.1), 0) @ rot(rng.normal(0, 0.06), 0, rng.normal(0, 0.06)), rng.uniform(0.9, 1.12))
        z += 5 * 0.060 + 0.012
        if z > top - 0.10:
            break
        n = int(length / 0.178)
        for i in range(n):                                                                       # skulls on them
            x = (i + 0.5) * length / n
            if free(x) and rng.random() > 0.04:
                skull(p, np.array([x + rng.normal(0, 0.008), 0.085 + rng.normal(0, 0.010), z + 0.082]) @ R.T + at, (rng.normal(0, 0.10), rng.normal(0, 0.09), turn + rng.normal(0, 0.16)), rng.uniform(0.92, 1.04), mat, 300, False, fine=0.6)
        z += 0.165
        course += 1
    return z


def tunnel(p, wide, spring, rise, deep, mat=0, at=(0, 0, 0), turn=0.0, cuts=4):
    """The inside of a passage through a wall, along y from the middle of its foot: two jambs and a pointed roof, seen from within."""
    R, q = rot(0, 0, turn), pointed(wide, rise, 9)
    line = [(-wide / 2, z) for z in np.linspace(0, spring, 5)[:-1]] + [(s - wide / 2, spring + h) for s, h in q] + [(wide / 2, z) for z in np.linspace(spring, 0, 5)[1:]]
    line = np.array(line)
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    V = np.array([(x, y, z) for y in np.linspace(0, deep, cuts + 1) for x, z in line])
    n, F, UV = len(line), [], []
    for i in range(cuts):
        for j in range(n - 1):
            f = (i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j)
            F.append(f)
            UV.append([(V[k][1], along[k % n]) for k in f])
    mid, f = np.array([0, deep / 2, spring * 0.6]), F[0]
    if np.dot(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]), mid - V[f[0]]) < 0:
        F, UV = [f[::-1] for f in F], [u[::-1] for u in UV]
    return p.add(V, F, mat, at, R, UV=UV, seed=0.0)


def arched(middle, wide, spring, rise, course=0.42, height=4.3, room=0.10):
    """What kit.wall is to leave open for a pointed doorway: course by course, a little wider than the arch."""
    arch = half_arch(wide, rise, 20)
    out = []
    for z in np.arange(0, spring + rise, course):
        half = wide / 2 + room + 0.02 - (np.interp(z - spring, arch[:, 1], arch[:, 0]) if z > spring else 0)
        if half > 0.06:
            out.append((middle - half, middle + half, z - 0.01, z + course))
    return out


def leaf(p, wide=2.4, spring=2.1, thick=0.22, mat=0, seed=0.45):
    """The slab that closes a pointed doorway: a border, a cross-shaped tree with a skull at its foot, two rings nobody has pulled for long."""
    q = np.array([(-wide / 2 + s_, spring + h) for s_, h in pointed(wide, wide * 0.95, 14)])
    line = np.concatenate([[(-wide / 2, -0.02)], q, [(wide / 2, -0.02)]]) * [0.985, 1.0]
    n = len(line)
    V = np.array([(x, y, z) for y in (0.0, thick) for x, z in line])
    F = [tuple(range(n)), tuple(range(n, 2 * n))[::-1]] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    if kit.signed_volume(V, F) < 0:
        F = [f[::-1] for f in F]
    p.add(*_flat(V, F), mat, N=_flat_n(V, F), seed=seed)
    mid = np.array([0, 1.9])
    for k, (w, h) in enumerate(((0.92, 0.035), (0.80, 0.022))):                                  # two lines round its edge
        inner = (line - mid) * [w, 0.5 + w / 2] + mid
        inner[0, 1] = inner[-1, 1] = 0.10 + 0.08 * k
        ring = np.concatenate([inner, inner[:1]])
        p.rib([(-h, 0.02), (-h * 0.6, -0.030), (h * 0.6, -0.030), (h, 0.02)], [(x, 0.0, z) for x, z in ring], mat, up=(0, 1, 0))
        p.seed[-1] = seed
    put = lambda s, c, b=0.012, t=0.0: p.block(s, c, b, rot(0, t, 0), mat, 0, seed=seed)
    put((0.17, 0.07, 2.45), (0, -0.01, 1.62))                                                    # the tree: a post, and arms that end in leaves
    for z, w in ((1.45, 0.62), (2.05, 0.74), (2.62, 0.50)):
        for s in (-1, 1):
            V, F, _ = kit.tube([(0, -0.02, z - 0.10), (s * w * 0.45, -0.03, z), (s * w * 0.85, -0.02, z + 0.14), (s * w, -0.01, z + 0.30)], [0.055, 0.045, 0.035, 0.018], 7)
            p.add(V, F, mat, seed=seed)
            p.turned([(0.0, -0.02), (0.075, -0.01), (0.085, 0.012), (0.05, 0.035), (0.0, 0.04)], (s * w, 0.0, z + 0.33), 8, mat, turn=(math.pi / 2, 0, 0), seed=seed)
    skull(p, (0, -0.03, 0.62), (0, 0, 0), 1.9, mat, 1000, True)
    p.seed[-1000:] = [seed] * len(p.seed[-1000:])
    for s in (-1, 1):
        a = np.linspace(0, 2 * np.pi, 19)
        p.tube([(s * 0.62 + math.cos(t) * 0.115, -0.055, 0.98 + math.sin(t) * 0.115) for t in a], 0.017, 7, mat, seed=seed, ends=False)
        put((0.09, 0.09, 0.09), (s * 0.62, -0.03, 1.10), 0.02)
    return p
