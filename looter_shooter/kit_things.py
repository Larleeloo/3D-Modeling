"""What stands about in the rooms, whatever they are built of (masonry.py): coffins and tombs, fires and candles, statues, bones, what has
fallen down, and what those who worked here have left behind.

What stands free looks toward -y and has its foot in the middle. What stands or hangs against a wall has its back at y = 0, and the wall's face
is there. What hangs is where it hangs under a vault of masonry.py's: "low" under one cell's, and the others under a high one.
"""
import math

import numpy as np

import graves as g
import kit
from graveyard import lamp_house
from kit import d_ball, d_limb, join, cut, noise, rot
from masonry import HIGH, LOW, TOP


def pieces(k):
    tombs(k)
    coffins(k)
    fires(k)
    statues(k)
    worship(k)
    dead(k)
    fallen(k)
    work(k)
    iron(k)
    mire(k)


# ------------------------------------------------------------------------------------------------- where the dead lie in stone

def tombs(k):
    for i, lid in enumerate(((0.0, 0.0, 0.0), (0.16, 0.05, 0.10), (0.36, -0.12, 0.24))):
        a = k.piece(f"sarcophagus {i + 1}")
        g.sarcophagus(a["carved"], (0, 0, 0), 0.0, (0.98, 2.25, 0.92), lid)
        if i:
            g.shrouded(a["linen"], (0.0, 0.0, 0.42), (0, 0, math.pi / 2), 1.0, seed=i, faces=1200)
        a.hull.box("tombs", "STONE", (0, 0, 0), (1.18, 2.44, 0.93))
        a.hull.box("tombs", "STONE", (lid[0], lid[1], 0.93), (1.04, 2.32, 0.17), lid[2])
        if i == 1:
            f = []
            g.candles(a["wax"], (-0.14, 0.72, 1.06), 5, 0.10, 0, f, (0.05, 0.18))
            a.candles(f, 12.0)
        a.beside()
    a = k.piece("sarcophagus candles")
    g.sarcophagus(a["carved"], (0, 0, 0), 0.0, (0.98, 2.25, 0.92), (0.04, 0.02, -0.03))
    f = []
    g.candles(a["wax"], (0.05, 0.70, 1.13), 8, 0.17, 0, f, (0.05, 0.22))
    a.candles(f, 15.0)
    f = []
    g.candles(a["wax"], (-0.02, -0.80, 1.13), 5, 0.12, 0, f, (0.05, 0.16))
    a.candles(f, 9.0)
    a.hull.box("tombs", "STONE", (0, 0, 0), (1.18, 2.44, 1.10))
    a.beside()

    a = k.piece("king's tomb")                                                                    # on three steps, candles at its corners, the lid pushed aside
    sa = a["carved"]
    top = g.steps(sa, (0, 0, 0), (2.3, 3.5), 3, 0.36, 0.15)
    for i in range(3):
        w = 2 * 0.36 * (2 - i)
        a.hull.box("steps", "STONE", (0, 0, 0.15 * i), (2.3 + w, 3.5 + w, 0.15))
    g.sarcophagus(sa, (0, 0.05, top), 0.0, lid=(0.30, 0.16, 0.20))
    a.hull.box("sarcophagus", "STONE", (0, 0.05, top), (1.16, 2.42, 1.02))
    a.hull.box("sarcophagus", "STONE", (0.30, 0.20, top + 1.02), (1.05, 2.35, 0.14), 0.20)
    g.shrouded(a["linen"], (0.0, 0.05, top + 0.42), (0, 0, math.pi / 2), 1.0, seed=1)
    for x, y, n, spread, watts in ((-1.32, -1.45, 9, 0.20, 24), (-1.30, 1.55, 7, 0.16, 20), (1.32, -1.50, 7, 0.17, 20), (1.36, 1.05, 5, 0.12, 14)):
        f = []
        g.candles(a["wax"], (x, y, top - 0.15), n, spread, 0, f)
        a.candles(f, watts)
    g.skull(a["bone"], (-1.40, 0.35, top - 0.06), (0.0, 0.1, 0.4))
    a.beside()

    a = k.piece("canopy tomb")                                                                    # four slim columns carry a roof of stone over him
    sa = a["carved"]
    top = g.steps(sa, (0, 0, 0), (2.5, 3.3), 2, 0.36, 0.16)
    for i in range(2):
        w = 2 * 0.36 * (1 - i)
        a.hull.box("steps", "STONE", (0, 0, 0.16 * i), (2.5 + w, 3.3 + w, 0.16))
    g.sarcophagus(sa, (0, 0, top), 0.0, lid=(0.0, 0.0, 0.0))
    figure(sa, (0, 0, top + 1.10), 1.0)
    a.hull.box("tombs", "STONE", (0, 0, top), (1.18, 2.44, 1.32))
    st, w, d, h = a["stone"], 1.02, 1.42, 2.15
    for x in (-w, w):
        for y in (-d, d):
            g.shaft(st, (x, y, top), h, 0.12)
            a.hull.box("columns", "STONE", (x, y, top), (0.30, 0.30, h + 0.3))
    slim = [(e * 0.55, q * 0.55) for e, q in g.ARCH]
    for x in (-w, w):
        g.across(st, (x, -d), (x, d), top + h, 1.15, 0, 9, slim)
    for y in (-d, d):
        g.across(st, (-w, y), (w, y), top + h, 1.05, 0, 9, slim)
    z = top + h + 1.02
    for x in (-w, w):                                                                              # gables over the arches, and a roof between them
        st.block((0.20, 2 * d + 0.34, 0.24), (x, 0, z + 0.26), 0.03)
    for y in (-d, d):
        st.block((2 * w + 0.34, 0.20, 0.24), (0, y, z + 0.265), 0.03)
        tri = [(-w - 0.10, z + 0.36), (w + 0.10, z + 0.36), (0.0, z + 1.20)]
        st.rib([(-0.10, 0.06), (-0.10, -0.06), (0.10, -0.06), (0.10, 0.06)], [(p[0], y, p[1]) for p in (tri[0], tri[2], tri[1])], 0, 2, up=(0, 1, 0))
        st.add([(tri[0][0], y - 0.03 * np.sign(y), tri[0][1]), (tri[1][0], y - 0.03 * np.sign(y), tri[1][1]), (0, y - 0.03 * np.sign(y), tri[2][1])], [(0, 1, 2)] if y < 0 else [(0, 2, 1)], 0)
        g.cross(st, (0, y, z + 1.12), 0.62, (0, 0, 0), 0)
    for s in (-1, 1):
        n = 5
        for i in range(n):
            u = (i + 0.5) / n
            st.block((1.40 / n + 0.05, 2 * d + 0.10, 0.07), (s * (w + 0.08) * (1 - u), 0, z + 0.40 + 0.82 * u), 0.015, (0, s * 0.66, 0))
    st.add([(-w, -d, z + 0.14), (w, -d, z + 0.14), (w, d, z + 0.14), (-w, d, z + 0.14)], [(3, 2, 1, 0)], 0)
    a.hull.box("canopy", "STONE", (0, 0, z - 0.15), (2.3, 3.1, 0.6), under=True)
    a.hull.prism("canopy", "STONE", [(-w - 0.1, -d - 0.1), (w + 0.1, -d - 0.1), (w + 0.1, d + 0.1), (-w - 0.1, d + 0.1)], z + 0.44, z + 0.46)
    for x, y, n in ((-0.86, -1.52, 8), (0.88, -1.50, 6), (0.0, 1.50, 7)):
        f = []
        g.candles(a["wax"], (x * 0.75, y, top), n, 0.15, 0, f)
        a.candles(f, 18.0)
    a.beside()


def figure(p, at, size=1.0, mat=0):
    """Someone carved on their own tomb: lying on their back along y, their feet at -y, their hands folded."""
    def shape(P):
        X = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
        d = d_limb(P, (0, 0.42, 0.10), (0, -0.55, 0.09), 0.165, 0.150)                              # a long robe, its folds along it
        d = join(d, d_limb(X, (0.07, -0.45, 0.08), (0.09, -0.84, 0.10), 0.10, 0.085), 0.06)
        d = d + 0.012 * np.sin(P[:, 0] * 46) * np.clip((0.15 - P[:, 1]) / 0.6, 0, 1)
        d = join(d, d_limb(X, (0.06, 0.50, 0.10), (0.20, 0.44, 0.09), 0.10, 0.09), 0.05)
        d = join(d, d_limb(X, (0.225, 0.42, 0.10), (0.255, 0.12, 0.10), 0.066, 0.058), 0.03)
        d = join(d, d_limb(X, (0.255, 0.12, 0.10), (0.035, 0.24, 0.285), 0.056, 0.040), 0.03)
        d = join(d, d_limb(P, (0, 0.23, 0.29), (0, 0.36, 0.40), 0.044, 0.018), 0.02)                # hands laid together
        d = join(d, d_ball(P, (0, 0.72, 0.145), (0.088, 0.115, 0.115)), 0.03)
        d = join(d, d_ball(P, (0, 0.705, 0.245), (0.020, 0.030, 0.030)), 0.02)
        d = join(d, kit.d_box(P, (0, 0.74, 0.02), (0.24, 0.17, 0.045), 0.03), 0.02)
        return d + 0.003 * noise(P, 7.0, 2, 5)
    V, F = g.kept(("lying figure",), lambda: kit.carve(shape, (-0.42, -1.00, -0.02), (0.42, 0.98, 0.46), 0.015, 3200))
    V = V.copy()
    V[:, 2] = np.maximum(V[:, 2], 0)
    p.add(V, F, mat, at, None, size)


# ---------------------------------------------------------------------------------------------------------------- coffins

def coffins(k):
    for i, name in enumerate(("coffin", "coffin open", "coffin broken")):
        a = k.piece(name)
        g.coffin(a["wood iron"], (0, 0, 0), (0, 0, 0), 1.0, i != 1, broken=i == 2)
        if i == 1:
            g.shrouded(a["linen"], (0, 0, 0.05), (0, 0, math.pi / 2), 0.96, seed=2, faces=1400)
            g.coffin(a["wood iron"], (0.62, -0.05, -0.36), (0, 0.10, 0.16), 1.0, True)                # its lid lies beside it: the rest of that one is under the floor
        if i == 2:
            g.bones(a["bone"], (0.05, -0.1, 0.06), 0.35, 7)
            g.skull(a["bone"], (0.02, 0.60, 0.13), (0.3, 0.1, 0.4), 1.0, 0, 700)
        a.hull.box("coffins", "WOOD", (0, 0, 0), (0.62, 1.88, 0.42))
        a.beside()
    a = k.piece("coffins")                                                                         # a stack of five
    wd = a["wood iron"]
    for i, (x, z, t) in enumerate(((-0.40, 0.0, 0.02), (-0.42, 0.47, -0.04), (0.40, 0.0, -0.03), (0.02, 0.94, 0.05), (0.38, 0.47, 0.03))):
        g.coffin(wd, (x, 0, z), (0, 0, t + (math.pi if i % 2 else 0)), 1.0)
    a.hull.box("coffins", "WOOD", (0, 0, 0), (1.50, 1.95, 0.90))
    a.hull.box("coffins", "WOOD", (0.02, 0, 0.90), (0.68, 1.9, 0.46))
    a.beside()
    a = k.piece("coffins low")
    wd = a["wood iron"]
    for x, y, z, t in ((-0.45, 0, 0, 0.05), (0.42, 0.1, 0, -0.04), (0.02, 0.05, 0.47, 0.35)):
        g.coffin(wd, (x, y, z), (0, 0, t), 1.0)
    a.hull.box("coffins", "WOOD", (0, 0.05, 0), (1.52, 1.95, 0.43))
    a.hull.box("coffins", "WOOD", (0.02, 0.05, 0.43), (0.64, 1.85, 0.46), 0.35)
    a.beside()
    a = k.piece("coffins standing")                                                                # against a wall: three, one of them without a lid
    wd = a["wood iron"]
    for i, x in enumerate((-0.92, 0.0, 0.90)):
        g.coffin(wd, (x, -0.17, 0.935), (1.42, 0, a.rng.normal(0, 0.05)), 0.97, lid=i != 1)
    g.shrouded(a["linen"], (0.0, -0.20, 0.93), (0, -1.42, math.pi / 2), 0.95, seed=0, faces=1400)
    a.hull.box("coffins", "WOOD", (0, -0.24, 0), (2.55, 0.52, 1.90))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    a = k.piece("bier")                                                                            # one on trestles, candles at his head and feet
    wd = a["wood iron"]
    trestles(wd, 0.62, 0.62)
    g.coffin(wd, (0, 0, 0.66), (0, 0, 0), 1.0, lid=False)
    g.shrouded(a["linen"], (0, 0, 0.71), (0, 0, math.pi / 2), 0.96, seed=1, faces=1500)
    a.hull.box("coffins", "WOOD", (0, 0, 0), (0.72, 1.95, 1.04))
    for y in (-1.42, 1.42):
        f = []
        stand(a, (0.0, y, 0), 1.25, 1, f)
        a.candles(f, 10.0)
    a.beside()


def trestles(p, y, height, wide=0.85):
    """Two of them under something ``height`` up, each so far from the middle."""
    for s in (-1, 1):
        for x in (-1, 1):
            p.block((0.07, 0.07, height + 0.06), (x * 0.30, s * y, height / 2 - 0.02), 0.008, (s * 0.08, x * 0.20, 0), 0)
        p.block((wide, 0.10, 0.08), (0, s * y, height - 0.04), 0.008, None, 0)
        p.block((wide * 0.7, 0.03, 0.07), (0, s * y, height * 0.42), 0.006, None, 0)


# ------------------------------------------------------------------------------------------------------ fires, candles, lamps

def stand(a, at, height, n, flames):
    """An iron candlestick as high as that, with so many arms."""
    p, at = a["iron coal wax wood"], np.asarray(at, float)
    p.turned([(0.0, 0.0), (0.17, 0.0), (0.17, 0.018), (0.09, 0.045), (0.03, 0.08), (0.016, 0.14), (0.016, height * 0.45), (0.034, height * 0.47), (0.034, height * 0.50), (0.016, height * 0.52), (0.014, height - 0.05), (0.06, height - 0.02), (0.075, height), (0.0, height)], at, 10, 0)
    g.candles(p, at + [0, 0, height], 1, 0.0, 2, flames, (0.10, 0.20), (0.020, 0.024), pool=False)
    for i in range(n - 1):
        t = 2 * math.pi * i / (n - 1) + 0.3
        d = np.array([math.cos(t), math.sin(t), 0.0])
        p.tube([at + [0, 0, height * 0.70], at + d * 0.12 + [0, 0, height * 0.66], at + d * 0.24 + [0, 0, height * 0.72], at + d * 0.27 + [0, 0, height * 0.86]], 0.010, 6, 0)
        p.turned([(0.0, 0.0), (0.05, 0.008), (0.058, 0.022), (0.0, 0.016)], at + d * 0.27 + [0, 0, height * 0.86], 8, 0)
        g.candles(p, at + d * 0.27 + [0, 0, height * 0.86 + 0.014], 1, 0.0, 2, flames, (0.08, 0.17), (0.016, 0.020), pool=False)


def fires(k):
    for i, (n, spread, watts) in enumerate(((9, 0.20, 12.0), (6, 0.15, 9.0), (14, 0.30, 16.0))):
        a, f = k.piece(f"candles {i + 1}"), []
        g.candles(a["wax"], (0, 0, 0), n, spread, 0, f)
        a.candles(f, watts)
        a.beside()
    a, f = k.piece("candle stand"), []
    stand(a, (0, 0, 0), 1.45, 6, f)
    a.candles(f, 22.0, 0.12)
    a.hull.post("iron", "METAL", (0, 0, 0), 0.16, 1.45, 6)
    a.beside()
    a, f = k.piece("brazier"), []
    g.brazier(a["iron coal wax wood"], (0, 0, 0), 0, 1, f)
    a.fire(f, 62.0, (0, 0, 0.42))
    a.hull.post("iron", "METAL", (0, 0, 0), 0.34, 1.05)
    a.beside()
    a, f = k.piece("torch"), []                                                                    # on a wall
    g.torch(a["iron coal wax wood"], (0, 0, 1.86), (0, -1), 0, 3, f)
    a.fire(f, 22.0, (0, -0.10, 0.20))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    for name, z, top, r, n, watts in (("hoop", 3.55, TOP + HIGH - 0.06, 0.72, 10, 34.0), ("low hoop", 2.75, TOP + LOW - 0.05, 0.50, 7, 24.0)):
        a, f = k.piece(name), []
        hoop(a, z, top, r, n, f)
        a.candles(f, watts, -0.48)                                                                  # (under the hoop: its shadow goes up, not down the columns)
        a.beside(floor=False)
    a, f = k.piece("lantern"), []                                                                  # on the floor
    lantern(a, (0, 0, 0.02), f)
    a.beside()
    a, f = k.piece("low lantern"), []                                                              # on a chain
    lantern(a, (0, 0, 2.35), f, 30.0)
    chain(a["iron glass wax"], (0, 0, 2.70), (0, 0, TOP + LOW - 0.05), 0.08, 0.009)
    a.beside(floor=False)
    a, f = k.piece("wall lantern"), []
    ir = a["iron glass wax"]
    ir.block((0.09, 0.03, 0.30), (0, -0.015, 2.30), 0.006)
    ir.tube([(0, -0.02, 2.40), (0, -0.20, 2.46), (0, -0.36, 2.42)], 0.012, 6, 0)
    ir.tube([(0, -0.02, 2.20), (0, -0.16, 2.28), (0, -0.25, 2.43)], 0.009, 5, 0)
    lantern(a, (0, -0.36, 2.02), f, 30.0)
    a.beside(((-3, 0, 0), (3, 0.5, 5)))


def chain(p, a, b, link=0.10, thick=0.011, mat=0):
    """A long chain, of few and simple links: one sees it from below, against the dark."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(np.linalg.norm(b - a) / (link * 0.74)))
    for i in range(n):
        q = a + (b - a) * i / (n - 1)
        s = np.array([1.0, 0, 0]) if i % 2 else np.array([0, 1.0, 0])
        p.tube([q + [0, 0, math.cos(t) * link / 2] + s * math.sin(t) * link * 0.28 for t in np.linspace(0, 2 * np.pi, 9)], thick, 4, mat, ends=False)


def hoop(a, z, top, radius, n, flames):
    """An iron ring on three chains, candles round it."""
    p = a["iron coal wax wood"]
    R, at = rot(0.05, 0.03, 0.3), np.array([0, 0, z], float)
    c, s = np.cos, np.sin
    ring = [at + np.array([c(t) * radius, s(t) * radius, 0]) @ R.T for t in np.linspace(0, 2 * np.pi, 33)]
    V, F = kit.sweep([(-0.006, -0.035), (0.006, -0.035), (0.006, 0.035), (-0.006, 0.035)], ring, ends=False)
    p.add(V, F, 0, N=kit._facet(V, F))
    for i in range(2):
        p.block((radius * 2, 0.03, 0.016), at, 0.004, R @ rot(0, 0, i * np.pi / 2 + 0.3), 0)
    for i in range(3):
        t = i * 2.0944
        chain(p, at + np.array([c(t) * radius, s(t) * radius, 0.03]) @ R.T, at + [0, 0, 0.95], 0.075, 0.009)
    chain(p, at + [0, 0, 0.93], (0, 0, top))
    for i in range(n):
        t = 2 * np.pi * (i + 0.5) / n
        q = at + np.array([c(t) * radius, s(t) * radius, 0.035]) @ R.T
        p.turned([(0.015, 0), (0.045, 0.012), (0.052, 0.024), (0.045, 0.02), (0.0, 0.014)], q, 9, 0)
        if a.rng.random() < 0.88:
            g.candles(p, q + [0, 0, 0.012], 1, 0.0, 2, flames, (0.07, 0.15), (0.015, 0.019), pool=False)


def lantern(a, at, flames, watts=26.0):
    p, at = a["iron glass wax"], np.asarray(at, float)
    f = []
    q = lamp_house(p, at, f)
    p.tube([at + [math.cos(t) * 0.085, 0, 0.19 + math.sin(t) * 0.17] for t in np.linspace(0, math.pi, 9)], 0.004, 5, 0)
    flames += f
    a.flames += [(c, h, "candle") for c, h in f]
    a.lamps.append((q, (1.0, 0.51, 0.21), watts * 0.88 * 2.4, "candle", {}))


# ---------------------------------------------------------------------------------------------------------------- statues

def guardian_shape(P):
    """A hooded figure in a mantle, both hands on the pommel of a sword that stands before it: 2.05 m, looking toward -y."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    X = np.stack([np.abs(x), y, z], 1)
    th = np.arctan2(x, 0.04 - y)
    fall = np.clip((1.45 - z) / 1.35, 0, 1)
    d = d_limb(P, (0, 0.03, 1.48), (0, 0.05, 0.05), 0.200, 0.330)
    d = d + fall * (0.024 * np.abs(np.sin(6.5 * th + 0.4 * z)) ** 0.7 + 0.010 * np.sin(19 * th - 1.2 * z)) - 0.012 * fall
    d = cut(d, kit.d_box(P, (0, -0.36, 0.55), (0.055, 0.11, 0.62), 0.02), 0.03)                       # the mantle opens in front
    d = join(d, d_limb(X, (0.0, 0.04, 1.62), (0.225, 0.04, 1.59), 0.125, 0.115), 0.07)
    d = join(d, d_limb(X, (0.27, 0.03, 1.56), (0.315, -0.05, 1.24), 0.092, 0.080), 0.045)
    d = join(d, d_limb(X, (0.315, -0.05, 1.24), (0.045, -0.335, 1.155), 0.080, 0.056), 0.035)
    for u, drop in ((0.30, 0.34), (0.60, 0.44), (0.88, 0.30)):
        q = np.array([0.315 - 0.27 * u, -0.05 - 0.285 * u, 1.24 - 0.085 * u])
        d = join(d, d_limb(X, q, q + [0.02, 0.03, -drop], 0.060, 0.020), 0.05)
    d = join(d, d_ball(P, (0, -0.365, 1.150), (0.072, 0.052, 0.060)), 0.02)
    hood = d_ball(P, (0, -0.03, 1.835), (0.140, 0.170, 0.180))
    hood = join(hood, d_limb(P, (0, 0.03, 1.95), (0, 0.18, 1.84), 0.075, 0.035), 0.07)
    hood = join(hood, d_limb(X, (0.13, -0.01, 1.73), (0.12, -0.13, 1.58), 0.060, 0.034), 0.06)
    d = join(d, hood, 0.055)
    d = cut(d, d_ball(P, (0, -0.185, 1.800), (0.090, 0.140, 0.125)), 0.018)
    return d + 0.004 * noise(P, 6.0, 2, 7)


def statues(k):
    a, f = k.piece("mourner"), []
    g.mourner(a["carved"], (0, 0, 0), 0.0, 1.0, 0, faces=4600, flames=f, wax=a["wax"])
    a.candles(f, 8.0)
    a.hull.box("statues", "STONE", (0, 0, 0), (0.92, 0.92, 0.40))
    a.hull.post("statues", "STONE", (0, 0, 0.40), 0.36, 1.75)
    a.beside()
    a = k.piece("guardian")
    guardian(a, 0.55)
    a.hull.box("statues", "STONE", (0, 0, 0), (1.02, 1.02, 0.55))
    a.hull.post("statues", "STONE", (0, 0, 0.55), 0.40, 2.0)
    a.beside()
    a = k.piece("guardian fallen")                                                                 # only its foot is still there, and it lies before that
    sa, rng = a["carved"], a.rng
    plinth(sa, 0.55)
    edge = lambda P: P[:, 2] - 0.58 - 0.16 * P[:, 0] - 0.09 * noise(P, 5.0, 3, 2) - 0.05 * np.abs(noise(P, 14.0, 1, 3))      # where it broke
    V, F = shape("guardian's foot", lambda P: np.maximum(guardian_shape(P), edge(P)), 0.95, 2600)
    sa.add(V, F, 0, (0, 0, 0.55), None, 1.0, seed=0.4)
    V, F = shape("guardian's rest", lambda P: np.maximum(guardian_shape(P), -edge(P)), 2.12, 4600)
    sa.add(V - [0, 0.0, 1.3], F, 0, (0.10, -1.35, 0.27), rot(1.50, 0.0, 0.35), 1.0, seed=0.4)
    g.rubble(a["rubble"], (0.0, -0.75, 0), 0.8, 18, (0.04, 0.26), 0, 0.05)
    a.hull.box("statues", "STONE", (0, 0, 0), (1.02, 1.02, 0.60))
    a.hull.post("statues", "STONE", (0, 0, 0.60), 0.34, 0.50)
    a.hull.box("statues", "STONE", (0.10, -1.40, 0), (0.72, 1.55, 0.46), 0.35)
    a.beside()


def mire(k):
    """Mud that has come up through a floor, or been washed in: a few centimetres of it, higher in one place than in another, and water in its hollows."""
    for i, (name, r) in enumerate((("mud 1", 1.45), ("mud 2", 1.70), ("mud 3", 1.62), ("mud great", 3.30))):
        a = k.piece(name)
        rings, n = (6, 26) if r < 2 else (10, 44)
        t = np.arange(n) * 2 * np.pi / n
        edge = r * (0.86 + 0.09 * np.sin(2 * t + 1.7 * i) + 0.05 * np.sin(3 * t + 2.6 * i) + 0.035 * np.sin(7 * t + i))
        V = [(0.0, 0.0, 0.0)] + [(math.cos(b) * q * u, math.sin(b) * q * u, 0.0) for u in np.linspace(0, 1, rings + 1)[1:] for b, q in zip(t, edge)]
        V = np.array(V)
        out = np.concatenate([[0.0], np.repeat(np.linspace(0, 1, rings + 1)[1:], n)])
        lie = kit.noise(V + [3.1 * i, 0, 0], 0.62, 3, 5 + i)
        V[:, 2] = np.where(out > 0.99, -0.012, 0.030 + 0.045 * np.clip(lie, -1, 1) - 0.030 * out ** 4)
        F = [(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
        F += [(1 + q * n + j, 1 + (q + 1) * n + j, 1 + (q + 1) * n + (j + 1) % n, 1 + q * n + (j + 1) % n) for q in range(rings - 1) for j in range(n)]
        a["mud"].add(V, F, 0, seed=0.3 + 0.1 * i)
        w = [(math.cos(b) * q * 0.88, math.sin(b) * q * 0.88, 0.026) for b, q in zip(t, edge)]
        a["water"].add(np.array(w), [tuple(range(n))], 0, N=np.tile([0.0, 0.0, 1.0], (n, 1)), seed=0.2)
        o = [(math.cos(b) * q * s, math.sin(b) * q * s, z) for s, z in ((1.0, -0.01), (0.92, 0.03)) for b, q in zip(t[::2], edge[::2])]
        m = len(o) // 2
        a.hull.mesh("mud", "MUD", o, [(j, (j + 1) % m, m + (j + 1) % m, m + j) for j in range(m)] + [tuple(range(m, 2 * m))])
        a.beside(floor=False)


def shape(name, f, high, faces):
    V, F = g.kept((name, faces), lambda: kit.carve(f, (-0.52, -0.55, -0.02), (0.52, 0.48, high), 0.018, faces))
    V = V.copy()
    V[:, 2] = np.maximum(V[:, 2], 0)
    return V, F


def plinth(p, height, wide=1.02, seed=0.4):
    for s, z0, h in ((wide, 0.0, 0.16), (wide * 0.88, 0.16, height - 0.25), (wide * 0.97, height - 0.09, 0.09)):
        p.block((s, s, h), (0, 0, z0 + h / 2), 0.022, None, 0, 0.35, seed=seed)


def guardian(a, foot):
    p = a["carved"]
    plinth(p, foot)
    V, F = shape("guardian", guardian_shape, 2.12, 5200)
    p.add(V, F, 0, (0, 0, foot), None, 1.0, seed=0.4)
    y, z = -0.425, foot
    p.block((0.070, 0.024, 1.00), (0, y, z + 0.50), 0.008, None, 0, 0.2, seed=0.4)                     # the sword
    p.block((0.36, 0.034, 0.045), (0, y, z + 1.00), 0.010, None, 0, 0.2, seed=0.4)
    p.turned([(0.020, 1.0), (0.020, 1.17), (0.044, 1.19), (0.052, 1.225), (0.040, 1.26), (0.0, 1.27)], (0, y, z), 10, 0, seed=0.4)


# --------------------------------------------------------------------------------------------------- where they pray

def worship(k):
    a = k.piece("altar")
    ca = a["carved"]
    top = g.steps(ca, (0, 0, 0), (3.0, 1.5), 2, 0.34, 0.16)
    for i in range(2):
        w = 2 * 0.34 * (1 - i)
        a.hull.box("steps", "STONE", (0, 0, 0.16 * i), (3.0 + w, 1.5 + w, 0.16))
    table(ca, 0.12, top)
    a.hull.box("altar", "STONE", (0, 0.12, top), (2.24, 0.96, 0.99))
    g.cross(ca, (0, 0.28, top + 0.92), 1.35, (0, 0, 0), 0)
    for i, (x, wide, n) in enumerate(((-0.78, 0.17, 12), (0.80, 0.17, 12), (-0.36, 0.10, 6), (0.40, 0.10, 6))):
        f = []
        g.candles(a["wax"], (x, 0.02, top + 0.985), n, wide, 0, f, (0.06, 0.30))
        a.candles(f, 24.0 if i < 2 else 12.0)
    for s in (-1, 1):
        f = []
        g.candles(a["wax"], (s * 1.32, -0.55, top), 8, 0.20, 0, f)
        a.candles(f, 14.0)
    a.beside()
    a = k.piece("altar bare")                                                                      # nobody has prayed here for long: skulls in the place of candles
    ca = a["carved"]
    table(ca, 0.0, 0.0)
    a.hull.box("altar", "STONE", (0, 0, 0), (2.24, 0.96, 0.99))
    for i, x in enumerate((-0.7, -0.5, 0.15, 0.62)):
        g.skull(a["bone"], (x, -0.05 + 0.1 * (i % 2), 1.07), (0, 0, a.rng.normal(0, 0.5)), 1.0, 0, 600, i % 2 == 0)
    g.rubble(a["rubble"], (0.9, -0.7, 0), 0.5, 10, (0.03, 0.18), 0, 0.05)
    a.beside()
    for name, broken in (("bench", False), ("bench broken", True)):
        a = k.piece(name)
        p = a["wood iron"]
        lean = rot(0.0, 0.16, 0.05) if broken else np.eye(3)
        put = lambda s, c, t=(0, 0, 0): p.block(s, np.array(c, float) @ lean.T, 0.010, lean @ rot(*t), 0)
        put((1.9, 0.34, 0.05), (0, 0, 0.45))
        put((1.9, 0.045, 0.30), (0, 0.185, 0.80), (-0.12, 0, 0))
        put((1.9, 0.05, 0.07), (0, 0.215, 0.99), (-0.12, 0, 0))
        for s in (-1, 1):
            if broken and s > 0:
                continue
            put((0.06, 0.38, 0.46), (s * 0.88, 0, 0.23))
            put((0.06, 0.06, 0.62), (s * 0.88, 0.19, 0.72), (-0.10, 0, 0))
        if broken:
            p.block((0.06, 0.38, 0.46), (1.25, -0.25, 0.04), 0.01, (0.0, 1.5, 0.6), 0)
        a.hull.box("benches", "WOOD", (0, 0.02, 0), (1.9, 0.38, 0.47))
        a.hull.box("benches", "WOOD", (0, 0.20, 0.47), (1.9, 0.10, 0.55))
        a.beside()
    a, f = k.piece("lectern"), []                                                                  # a book lies open on it, a candle beside
    ca, wd = a["carved"], a["wood iron"]
    ca.turned([(0.30, 0.0), (0.30, 0.10), (0.22, 0.16), (0.10, 0.24), (0.085, 0.60), (0.12, 0.66), (0.085, 0.72), (0.085, 0.95), (0.16, 1.06), (0.16, 1.10), (0.0, 1.10)], (0, 0, 0), 12, 0)
    ca.block((0.62, 0.46, 0.06), (0, 0, 1.18), 0.012, (0.42, 0, 0))
    for s in (-1, 1):
        a["linen"].block((0.215, 0.30, 0.045), (s * 0.112, -0.01, 1.235), 0.012, (0.42, s * 0.10, 0), 0)
    a["wood iron"].block((0.47, 0.33, 0.018), (0, -0.005, 1.205), 0.004, (0.42, 0, 0), 0)
    g.candles(a["wax"], (0.25, 0.17, 1.27), 2, 0.03, 0, f, (0.08, 0.16), pool=False)
    a.candles(f, 9.0)
    a.hull.post("altar", "STONE", (0, 0, 0), 0.28, 1.30, 8)
    a.beside()
    a, f = k.piece("basin"), []                                                                    # holy water once; candles float in it
    ca = a["carved"]
    ca.turned([(0.44, 0.0), (0.44, 0.12), (0.36, 0.16), (0.20, 0.26), (0.18, 0.55), (0.26, 0.62), (0.50, 0.78), (0.56, 0.94), (0.56, 1.00), (0.49, 1.00), (0.44, 0.92), (0.0, 0.86)], (0, 0, 0), 16, 0)
    a["water"].add([(0.485 * math.cos(t), 0.485 * math.sin(t), 0.955) for t in np.linspace(0, 2 * np.pi, 21)[:-1]], [tuple(range(20))], 0, seed=0.0)
    g.candles(a["wax"], (0.52, 0.0, 1.0), 2, 0.02, 0, f, (0.05, 0.10), pool=False)
    g.candles(a["wax"], (-0.42, 0.31, 1.0), 2, 0.02, 0, f, (0.05, 0.12), pool=False)
    a.candles(f, 11.0)
    a.hull.post("altar", "STONE", (0, 0, 0), 0.50, 1.0, 10)
    a.beside()


def table(p, y, z):
    """An altar of one great stone, blind arches on its front."""
    p.block((2.0, 0.78, 0.86), (0, y, z + 0.43), 0.03, mat=0)
    p.block((2.24, 0.96, 0.13), (0, y, z + 0.92), 0.03, mat=0)
    p.block((2.16, 0.90, 0.12), (0, y, z + 0.06), 0.03, mat=0)
    for i in range(5):
        x = -0.80 + i * 0.40
        path = [(x - 0.16, z + 0.14)] + [(x - 0.16 + a, z + 0.50 + b) for a, b in kit.pointed(0.32, 0.27, 7)] + [(x + 0.16, z + 0.14)]
        p.rib([(-0.022, 0.02), (-0.022, -0.02), (0.022, -0.02), (0.022, 0.02)], [(a, y - 0.395, b) for a, b in path], 0, up=(0, 1, 0))


# --------------------------------------------------------------------------------------------------------- the dead themselves

def dead(k):
    for i in range(3):                                                                             # urns together
        a = k.piece(f"urns {i + 1}")
        for x, y, s in ((( -0.28, 0.05, 1.25), (0.20, -0.18, 1.0), (0.28, 0.32, 1.1)), ((0, 0, 1.45), (0.42, 0.12, 0.9)), ((-0.45, 0.1, 1.1), (0.0, 0.05, 1.3), (0.46, 0.0, 1.0), (0.22, -0.36, 0.8)))[i]:
            g.urn(a["clay"], (x, y, 0), s)
            a.hull.post("urns", "STONE", (x, y, 0), 0.17 * s, 0.5 * s, 6)
        if i == 1:
            g.urn(a["clay"], (-0.42, -0.15, 0.17), 1.1, turn=(1.5, 0.2, 0.7))
        a.beside()
    a = k.piece("great urn")                                                                       # of stone, on a foot, as high as a man
    p = a["carved"]
    plinth(p, 0.62, 0.72)
    p.turned([(0.16, 0.62), (0.20, 0.66), (0.13, 0.74), (0.12, 0.80), (0.26, 0.94), (0.33, 1.12), (0.34, 1.26), (0.27, 1.42), (0.18, 1.48), (0.21, 1.53), (0.21, 1.56), (0.13, 1.62), (0.05, 1.72), (0.07, 1.77), (0.05, 1.82), (0.0, 1.84)], (0, 0, 0), 18, 0)
    for s in (-1, 1):
        p.tube([(s * 0.18, 0, 1.46), (s * 0.36, 0, 1.44), (s * 0.40, 0, 1.30), (s * 0.33, 0, 1.18)], 0.026, 7, 0)
    a.hull.box("urns", "STONE", (0, 0, 0), (0.74, 0.74, 0.62))
    a.hull.post("urns", "STONE", (0, 0, 0.62), 0.32, 1.0, 8)
    a.beside()
    for i in range(3):                                                                             # what lies about, in nobody's way
        a = k.piece(f"bones {i + 1}")
        g.bones(a["bone"], (0, 0, 0), 0.55 + 0.1 * i, 9 + 3 * i)
        g.skull(a["bone"], (0.25, -0.2, 0.088), (0.08, 0.12, 2.1 * i), 1.0, 0, 700, i != 1)
        if i == 2:
            g.skull(a["bone"], (-0.4, 0.15, 0.088), (0.4, -0.2, 1.0), 0.97, 0, 600, False)
        a.beside()
    a = k.piece("skulls")                                                                          # a heap of them round a cross
    bn, rng = a["bone"], a.rng
    g.cross(a["carved"], (0, 0, 0.35), 1.75, (0, 0, 0.12), 0)
    for ring, z in ((0.80, 0.0), (0.63, 0.13), (0.46, 0.26), (0.32, 0.38)):
        n = int(2 * math.pi * ring / 0.185)
        for i in range(n):
            t = 2 * math.pi * i / n + z * 9
            g.skull(bn, (math.cos(t) * ring, math.sin(t) * ring, z + 0.085), (rng.normal(0, 0.15), rng.normal(0, 0.15), t + math.pi / 2 + rng.normal(0, 0.3)), rng.uniform(0.94, 1.06), 0, 220, False, fine=0.7)
    for t, n in ((0.7, 5), (2.9, 4), (4.8, 5)):
        f = []
        g.candles(a["wax"], (math.cos(t) * 1.06, math.sin(t) * 1.06, 0), n, 0.13, 0, f, (0.08, 0.26))
        a.candles(f, 9.0)
    a.hull.post("bones", "STONE", (0, 0, 0), 0.82, 0.42)
    a.hull.box("bones", "STONE", (0, 0, 0.42), (0.6, 0.45, 1.5), 0.12)
    a.beside()
    a = k.piece("bone wall")                                                                       # against a wall, as wide as one between two columns
    ledge = g.bone_wall(a["bone"], 3.3, (-1.65, -0.26, 0), 0.0, 2.05, 0)
    f = []
    g.candles(a["wax"], (-0.7, -0.13, ledge - 0.02), 5, 0.10, 0, f, (0.06, 0.20))
    a.candles(f, 12.0)
    a.hull.box("bones", "STONE", (0, -0.16, 0), (3.3, 0.32, 2.10))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    a = k.piece("bone post")                                                                       # skulls stacked up to the capitals
    bn, rng = a["bone"], a.rng
    for i in range(13):
        for j in range(6):
            t = 2 * math.pi * (j + 0.5 * (i % 2)) / 6
            g.skull(bn, (0.21 * math.cos(t), 0.21 * math.sin(t), 0.10 + 0.168 * i), (rng.normal(0, 0.06), rng.normal(0, 0.06), t + math.pi / 2 + rng.normal(0, 0.15)), 1.0, 0, 200, False, fine=0.7)
    a["dark"].turned([(0.20, 0.0), (0.20, 2.2), (0.0, 2.21)], (0, 0, 0), 8, 0)
    f = []
    g.candles(a["wax"], (0, 0, 2.20), 7, 0.13, 0, f, (0.06, 0.22))
    a.candles(f, 14.0)
    a.hull.post("bones", "STONE", (0, 0, 0), 0.30, 2.25, 8)
    a.beside()


# -------------------------------------------------------------------------------------------------------- what has come down

def fallen(k):
    for i, (wide, n, big, high) in enumerate(((0.6, 18, 0.26, 0.10), (1.10, 34, 0.42, 0.26), (1.65, 62, 0.58, 0.55))):
        a = k.piece(f"rubble {i + 1}")
        g.rubble(a["rubble"], (0, 0, 0), wide, n, (0.05, big), 0, high)
        if i:
            a.hull.heap("rubble", "STONE", (0, 0), wide * 0.72, high + 0.10, seed=n)
        a.beside()
    a = k.piece("ribs")                                                                            # a piece of the vault, ribs and all, as it came down
    st, rng = a["stone"], a.rng
    q = kit.pointed(4.4, 2.3, 12)[2:9]
    sec = [(-0.13, 0.10), (-0.13, -0.08), (-0.06, -0.17), (0.06, -0.17), (0.13, -0.08), (0.13, 0.10)]
    st.rib(sec, [(x - 1.3, 0.25, z - 0.62) for x, z in q], 0, 5, up=(0, 1, 0.3))
    for i in range(6):
        st.block((0.34, 0.26, 0.24), (-1.2 + 0.42 * i + rng.normal(0, 0.05), -0.6 + rng.normal(0, 0.12), 0.13 + rng.uniform(0, 0.1)), 0.03, tuple(rng.normal(0, 0.25, 3)), 0, 0.7)
    g.rubble(a["rubble"], (0.1, 0.0, 0), 1.35, 40, (0.05, 0.46), 0, 0.30)
    a.hull.heap("rubble", "STONE", (0.05, 0), 1.05, 0.44, seed=4)
    a.beside()
    a = k.piece("drums")                                                                           # a column that lies in pieces
    st, rng = a["stone"], a.rng
    x = -1.35
    for i, h in enumerate((0.72, 0.68, 0.62, 0.40)):
        R = rot(0, math.pi / 2, rng.normal(0, 0.16) + (0.5 if i == 3 else 0))
        st.turned([(0.0, 0.0), (0.27, 0.0), (0.295, 0.03), (0.295, h - 0.03), (0.27, h), (0.0, h)], (x, rng.normal(0, 0.07) - (0.25 if i == 3 else 0), 0.285), 14, 0, turn=R)
        a.hull.box("rubble", "STONE", (x + h / 2, 0, 0), (h, 0.50, 0.54))
        x += h + 0.09
    st.block((0.92, 0.92, 0.20), (1.52, 0.35, 0.16), 0.03, (0.25, 0.15, 0.6), 0, 0.6)
    g.rubble(a["rubble"], (0.1, -0.1, 0), 1.2, 22, (0.03, 0.20), 0, 0.0)
    a.beside()
    a = k.piece("stump")                                                                           # what still stands of one
    st = a["stone"]
    st.block((0.98, 0.98, 0.20), (0, 0, 0.10), 0.03)
    st.turned([(0.44, 0.20), (0.46, 0.25), (0.42, 0.31), (0.36, 0.33), (0.38, 0.39), (0.34, 0.45), (0.30, 0.47)], (0, 0, 0), 16, 0)
    n, V, F = 18, [], []
    for i in range(n):                                                                             # its top, broken off aslant
        t = 2 * math.pi * i / n
        V += [(0.30 * math.cos(t), 0.30 * math.sin(t), 0.47), (0.30 * math.cos(t), 0.30 * math.sin(t), 0.98 + 0.26 * math.cos(t + 0.6) + a.rng.uniform(-0.05, 0.05))]
    V.append((0, 0, 0.93))
    for i in range(n):
        j = (i + 1) % n
        F += [(2 * i, 2 * j, 2 * j + 1, 2 * i + 1), (2 * i + 1, 2 * j + 1, 2 * n)]
    VV, FF = g._flat(np.array(V), F)
    st.add(VV, FF, 0, N=g._flat_n(np.array(V), F))
    g.rubble(a["rubble"], (0.35, -0.3, 0), 0.75, 18, (0.03, 0.24), 0, 0.05)
    a.hull.post("columns", "STONE", (0, 0, 0), 0.38, 1.0, 8)
    a.beside()
    for name, z, r, n, long in (("roots", TOP + HIGH - 0.4, 0.9, 9, 2.6), ("low roots", TOP + LOW - 0.2, 0.6, 7, 1.7)):
        a = k.piece(name)                                                                          # that have come through a vault
        for i in range(n):
            t, q = a.rng.uniform(0, 2 * np.pi), r * math.sqrt(a.rng.random())
            g.root(a["bark"], (q * math.cos(t), q * math.sin(t), z + 0.3 - 0.35 * q), (a.rng.normal(0, 0.2), a.rng.normal(0, 0.2), -1), long * a.rng.uniform(0.45, 1.0), a.rng.uniform(0.015, 0.042), 0, 0.9, 0.5, 2)
        a.beside(floor=False)
    a = k.piece("wall roots")
    for x, long in ((-0.9, 3.6), (-0.2, 4.3), (0.75, 3.3)):
        g.root(a["bark"], (x, -0.03, 4.4), (0.1, 0, -1), long, 0.05, 0, 0.9, 0.75, 3, lambda q: np.array([q[0], -0.02, max(q[2], 0.02)]))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))


# ------------------------------------------------------------------------------------------- what those who work here have left

def work(k):
    a = k.piece("trestle")                                                                         # a coffin half made, the tools beside it
    wd, rng = a["wood iron"], a.rng
    trestles(wd, 0.62, 0.80)
    g.coffin(wd, (0, 0, 0.80), (0, 0, 0.04), 1.0, lid=False)
    for i in range(3):
        wd.block((0.20, 1.9, 0.03), (0.62 + 0.05 * i, 0.1 * i, 0.03 + 0.033 * i), 0.005, (0, 0, rng.normal(0, 0.08)), 0)
    wd.block((0.34, 0.30, 0.72), (-0.72, -0.10, 0.36), 0.012, None, 0)
    f = []
    lantern(a, (-0.72, -0.10, 0.74), f, 34.0)
    a.hull.box("coffins", "WOOD", (0, 0, 0), (0.75, 1.95, 1.18))
    a.hull.box("planks", "WOOD", (-0.72, -0.10, 0), (0.34, 0.30, 0.72))
    a.beside()
    a = k.piece("planks")                                                                          # a pile of them on the floor
    wd, rng = a["wood iron"], a.rng
    for i in range(12):
        wd.block((0.20, 2.3 + rng.uniform(-0.3, 0.3), 0.035), ((i % 4 - 1.5) * 0.22, rng.normal(0, 0.06), 0.03 + 0.045 * (i // 4)), 0.005, (0, 0, rng.normal(0, 0.025)), 0)
    a.hull.box("planks", "WOOD", (0, 0, 0), (0.92, 2.4, 0.16))
    a.beside()
    a = k.piece("planks leaning")                                                                  # against a wall
    wd, rng = a["wood iron"], a.rng
    for i in range(5):
        wd.block((0.18, 0.035, 2.5), ((i - 2) * 0.23, -0.20 - rng.uniform(0, 0.05), 1.24), 0.005, (-0.13, rng.normal(0, 0.03), 0), 0)
    a.hull.box("planks", "WOOD", (0, -0.18, 0), (1.15, 0.34, 2.4))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    for name, some in (("crate", ((0, 0, 0, 0.86, 0.1),)), ("crates", ((-0.42, 0.05, 0, 0.90, 0.08), (0.52, -0.08, 0, 0.78, -0.14), (-0.30, 0.0, 0.90, 0.66, 0.40)))):
        a = k.piece(name)
        for x, y, z, s, t in some:
            crate(a["wood iron"], (x, y, z), s, t)
            a.hull.box("crates", "WOOD", (x, y, z), (s, s, s), t)
        a.beside()
    for name, some in (("barrel", ((0, 0),)), ("barrels", ((-0.36, 0.1), (0.36, 0.06), (0.02, -0.5)))):
        a = k.piece(name)
        for i, (x, y) in enumerate(some):
            barrel(a["wood iron"], (x, y, 0), a.rng.uniform(0, 3))
            a.hull.post("barrels", "WOOD", (x, y, 0), 0.33, 0.92, 8)
        a.beside()
    a, f = k.piece("table"), []                                                                    # where they are made ready: one lies there, jars beside him
    wd = a["wood iron"]
    for i in range(4):
        wd.block((0.235, 2.3, 0.055), ((i - 1.5) * 0.24, 0, 0.86), 0.008, None, 0)
    for s in (-1, 1):
        for x in (-1, 1):
            wd.block((0.10, 0.10, 0.84), (x * 0.38, s * 0.95, 0.42), 0.012, None, 0)
        wd.block((0.80, 0.05, 0.10), (0, s * 0.95, 0.76), 0.006, None, 0)
        wd.block((0.05, 1.8, 0.09), (s * 0.38, 0, 0.22), 0.006, None, 0)
    g.shrouded(a["linen"], (-0.06, 0.05, 0.895), (0, 0, math.pi / 2), 1.0, seed=2, faces=1700)
    for x, y, s in ((0.36, -0.85, 0.42), (0.33, 0.62, 0.36), (0.38, 0.30, 0.30)):
        g.urn(a["clay"], (x, y, 0.89), s)
    g.candles(a["wax"], (0.34, -0.45, 0.89), 5, 0.07, 0, f, (0.06, 0.16))
    a.candles(f, 14.0)
    a.hull.box("tables", "WOOD", (0, 0, 0), (0.98, 2.3, 1.10))
    a.beside()
    a, f = k.piece("shelf"), []                                                                    # against a wall: jars, skulls, books, a candle
    wd, rng = a["wood iron"], a.rng
    for s in (-1, 1):
        wd.block((0.06, 0.38, 2.05), (s * 0.95, -0.20, 1.02), 0.008, None, 0)
    wd.block((1.86, 0.03, 2.0), (0, -0.02, 1.02), 0.004, None, 0)
    for i in range(5):
        z = 0.12 + 0.46 * i
        wd.block((1.85, 0.36, 0.04), (0, -0.20, z), 0.006, None, 0)
        x = -0.82
        while x < 0.80 and i < 4:
            what = rng.random()
            if what < 0.34:
                s = rng.uniform(0.40, 0.66)
                g.urn(a["clay"], (x + 0.08, -0.20 + rng.normal(0, 0.03), z + 0.02), s)
                x += 0.26
            elif what < 0.56:
                g.skull(a["bone"], (x + 0.08, -0.22, z + 0.105), (0, 0, rng.normal(0, 0.4)), 0.98, 0, 350, False, fine=0.7)
                x += 0.24
            elif what < 0.85:
                for _ in range(rng.integers(3, 6)):
                    w, h = rng.uniform(0.035, 0.06), rng.uniform(0.22, 0.31)
                    a["leather"].block((w - 0.004, 0.21, h), (x + w / 2, -0.22, z + 0.02 + h / 2), 0.006, (0, rng.normal(0, 0.03), 0), 0)
                    x += w
                x += 0.05
            else:
                x += 0.2
    g.candles(a["wax"], (0.70, -0.26, 1.98), 3, 0.05, 0, f, (0.06, 0.14))
    a.candles(f, 10.0)
    a.hull.box("shelves", "WOOD", (0, -0.20, 0), (1.95, 0.40, 2.05))
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    a = k.piece("spades")                                                                          # leaning on a wall
    wd = a["wood iron"]
    for x, t, pick in ((-0.28, 0.10, False), (0.08, -0.06, True), (0.42, 0.04, False)):
        R = rot(-0.16, t, 0)
        at = np.array([x, -0.30, 0.02])
        wd.tube([at + np.array([0, 0, 0.25]) @ R.T, at + np.array([0, 0, 1.45]) @ R.T], 0.017, 7, 0)
        if pick:
            wd.tube([at + np.array([-0.30, 0, 1.33]) @ R.T, at + np.array([-0.12, 0, 1.43]) @ R.T, at + np.array([0.12, 0, 1.43]) @ R.T, at + np.array([0.30, 0, 1.33]) @ R.T], [0.006, 0.020, 0.020, 0.006], 6, 1)
        else:
            wd.block((0.19, 0.018, 0.30), at + np.array([0, 0, 0.14]) @ R.T, 0.006, R, 1)
            wd.block((0.14, 0.03, 0.03), at + np.array([0, 0, 1.46]) @ R.T, 0.006, R, 0)
    a.beside(((-3, 0, 0), (3, 0.5, 5)))
    a = k.piece("cart")                                                                            # a barrow for the dead
    wd = a["wood iron"]
    for i in range(4):
        wd.block((0.225, 1.9, 0.04), ((i - 1.5) * 0.23, 0.05, 0.62), 0.006, (0.06, 0, 0), 0)
    for s in (-1, 1):
        wd.block((0.045, 1.95, 0.26), (s * 0.48, 0.05, 0.75), 0.008, (0.06, 0, 0), 0)
        wd.tube([(s * 0.42, 0.9, 0.62), (s * 0.42, 1.75, 0.70)], 0.024, 7, 0)
        wd.block((0.06, 0.06, 0.58), (s * 0.40, 0.75, 0.29), 0.008, None, 0)
        c = np.array([s * 0.60, -0.45, 0.44])
        ring = [c + [0, 0.42 * math.cos(t), 0.42 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 25)]
        V, F = kit.sweep([(-0.030, -0.035), (0.030, -0.035), (0.030, 0.030), (-0.030, 0.030)], ring, up=(1, 0, 0), ends=False)
        wd.add(V, F, 0, N=kit._facet(V, F))
        for i in range(4):
            t = math.pi * i / 4 + 0.2
            wd.block((0.035, 0.05, 0.80), c, 0.006, (t, 0, 0), 0)
        wd.turned([(0.0, -0.06), (0.07, -0.05), (0.07, 0.05), (0.0, 0.06)], c, 10, 0, turn=rot(0, math.pi / 2, 0))
    wd.tube([(-0.66, -0.45, 0.44), (0.66, -0.45, 0.44)], 0.025, 7, 1)
    g.shrouded(a["linen"], (0.0, 0.05, 0.65), (0.02, 0.0, math.pi / 2), 0.98, seed=0, faces=1500)
    a.hull.box("carts", "WOOD", (0, 0.05, 0), (1.25, 1.95, 0.90))
    a.beside()
    a = k.piece("ladder")                                                                          # leaning on a wall
    wd = a["wood iron"]
    foot, top = np.array([0, -1.0, 0.02]), np.array([0, -0.05, 3.4])
    for s in (-1, 1):
        wd.tube([foot + [s * 0.25, 0, 0], top + [s * 0.21, 0, 0]], 0.028, 7, 0)
    for i in range(11):
        q = foot + (top - foot) * (i + 0.7) / 11.6
        wd.tube([q + [-0.25, 0, 0], q + [0.25, 0, 0]], 0.016, 6, 0)
    a.beside(((-3, 0, 0), (3, 0.5, 5)))


def crate(p, at, s, turn):
    R, at = rot(0, 0, turn), np.asarray(at, float)
    put = lambda size, c: p.block(size, np.array(c, float) @ R.T + at, 0.008, R, 0)
    n = 4
    for i in range(n):
        q = (i + 0.5) / n * (s - 0.02) - (s - 0.02) / 2
        w = (s - 0.02) / n - 0.006
        for y in (-1, 1):
            put((s - 0.05, 0.022, w), (0, y * (s / 2 - 0.022), s / 2 + q))
            put((0.022, s - 0.05, w), (y * (s / 2 - 0.022), 0, s / 2 + q))
        put((w, s - 0.04, 0.022), (q, 0, s - 0.022))
    for x in (-1, 1):
        for y in (-1, 1):
            put((0.075, 0.075, s), (x * (s / 2 - 0.037), y * (s / 2 - 0.037), s / 2))
    for y in (-1, 1):
        for z in (0.045, s - 0.045):
            put((s, 0.028, 0.09), (0, y * (s / 2 - 0.004), z))


def barrel(p, at, turn):
    n = 14
    for i in range(n):
        t = 2 * math.pi * i / n + turn
        d, e = np.array([math.cos(t), math.sin(t), 0]), np.array([-math.sin(t), math.cos(t), 0])
        V, w = [], 2 * math.pi / n * 0.485
        for z, r in ((0.0, 0.275), (0.23, 0.322), (0.46, 0.340), (0.69, 0.322), (0.92, 0.275)):
            V += [d * r - e * r * w + [0, 0, z], d * r + e * r * w + [0, 0, z]]
        F = [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(4)]
        UV = [[(V[v][2], (v % 2) * 0.14) for v in f] for f in F]
        p.add(np.array(V) + at, F, 0, UV=UV)
    p.add([(0.265 * math.cos(t) + at[0], 0.265 * math.sin(t) + at[1], 0.885) for t in np.linspace(0, 2 * np.pi, n + 1)[:-1]], [tuple(range(n))], 0)
    for z, r in ((0.09, 0.303), (0.31, 0.338), (0.61, 0.338), (0.83, 0.303)):
        q = [(at[0] + r * math.cos(t), at[1] + r * math.sin(t), z) for t in np.linspace(0, 2 * np.pi, 21)]
        V, F = kit.sweep([(-0.004, -0.022), (0.004, -0.022), (0.004, 0.022), (-0.004, 0.022)], q, ends=False)
        p.add(V, F, 1, N=kit._facet(V, F))


# ------------------------------------------------------------------------------------------------------------------- iron, cloth

def iron(k):
    a = k.piece("cage")                                                                            # hung from a high vault, somebody still in it
    ir = a["iron"]
    z0, z1, n = 2.75, 4.35, 9
    prof = [(0.05, z0 - 0.12), (0.30, z0), (0.36, z0 + 0.30), (0.34, z0 + 1.10), (0.22, z1 - 0.10), (0.03, z1 + 0.08)]
    for i in range(n):
        t = 2 * math.pi * i / n
        ir.tube([(r * math.cos(t), r * math.sin(t), z) for r, z in prof], 0.011, 5, 0, ends=False)
    for r, z in ((0.30, z0), (0.365, z0 + 0.36), (0.345, z0 + 1.08)):
        q = [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(0, 2 * np.pi, 21)]
        V, F = kit.sweep([(-0.004, -0.020), (0.004, -0.020), (0.004, 0.020), (-0.004, 0.020)], q, ends=False)
        ir.add(V, F, 0, N=kit._facet(V, F))
    ir.turned([(0.0, z0 - 0.02), (0.30, z0 - 0.02), (0.30, z0 + 0.005), (0.0, z0 + 0.005)], (0, 0, 0), 12, 0)
    chain(ir, (0, 0, z1 + 0.10), (0, 0, TOP + HIGH - 0.06), 0.12, 0.013)
    g.bones(a["bone"], (0.0, 0.0, z0 + 0.01), 0.24, 9)
    g.skull(a["bone"], (0.12, -0.12, z0 + 0.10), (0.5, 0.1, 0.4), 1.0, 0, 800, True)
    a.beside(floor=False)
    for name, top in (("chains", TOP + HIGH - 0.06), ("low chains", TOP + LOW - 0.05)):
        a = k.piece(name)
        for x, y, z in ((0.0, 0.0, top - 2.6), (0.35, 0.2, top - 1.7), (-0.3, 0.25, top - 2.1)):
            chain(a["iron"], (x, y, z), (x * 0.9, y * 0.9, top))
            a["iron"].tube([(x + 0.06 * math.cos(t), y, z - 0.09 + 0.09 * math.sin(t)) for t in np.linspace(-0.6, 4.2, 9)], 0.012, 5, 0)
        a.beside(floor=False)
    a = k.piece("well")                                                                            # a ring of stones, an iron bow over it
    st, rng = a["stone"], a.rng
    for row in range(3):
        for i in range(11):
            t = 2 * math.pi * (i + 0.5 * (row % 2)) / 11
            st.block((0.46, 0.27, 0.30 if row < 2 else 0.16), (0.78 * math.cos(t), 0.78 * math.sin(t), 0.15 + 0.305 * row - (0.07 if row == 2 else 0)), 0.03, (0, 0, t + math.pi / 2 + rng.normal(0, 0.02)), 0)
    a["dark"].add([(0.70 * math.cos(t), 0.70 * math.sin(t), 0.45) for t in np.linspace(0, 2 * np.pi, 17)[:-1]], [tuple(range(16))], 0, seed=0.0)
    ir = a["iron"]
    ir.tube([(-0.80, 0, 0.72), (-0.78, 0, 1.7), (-0.45, 0, 2.15), (0, 0, 2.30), (0.45, 0, 2.15), (0.78, 0, 1.7), (0.80, 0, 0.72)], 0.022, 7, 0)
    chain(ir, (0, 0, 1.45), (0, 0, 2.28), 0.07, 0.008)
    wd = a["wood iron"]
    wd.turned([(0.0, 0.0), (0.13, 0.0), (0.16, 0.28), (0.145, 0.28), (0.12, 0.03), (0.0, 0.03)], (0, 0, 1.02), 12, 0)
    wd.tube([(0.155 * math.cos(t), 0, 1.30 + 0.12 * math.sin(t)) for t in np.linspace(0, math.pi, 9)], 0.006, 5, 1)
    a.hull.post("wells", "STONE", (0, 0, 0), 0.92, 0.72, 10)
    a.beside()
    for i in range(2):                                                                             # torn cloth on a wall, high up
        a = k.piece(f"banner {i + 1}")
        cloth(a, 0.95 + 0.15 * i, 4.55, 2.6 - 0.5 * i)
        a["wood iron"].tube([(-0.68, -0.09, 4.58), (0.68, -0.09, 4.58)], 0.020, 7, 0)
        for s in (-1, 1):
            a["wood iron"].tube([(s * 0.60, 0.0, 4.66), (s * 0.60, -0.10, 4.64), (s * 0.60, -0.10, 4.55)], 0.010, 5, 1)
        a.beside(((-3, 0, 0), (3, 0.5, 6)))


def cloth(a, wide, top, long):
    """A torn length of linen that hangs from ``top``."""
    rng, n, m = a.rng, 14, 22
    V = []
    cut_ = long * (0.90 + 0.10 * np.abs(np.sin(np.arange(n + 1) * 0.9 + a.seed)) + rng.uniform(-0.04, 0.04, n + 1))
    for j in range(m + 1):
        for i in range(n + 1):
            u, v = i / n - 0.5, j / m
            fold = 0.022 * math.sin(u * 15 + a.seed) * (0.5 + 0.5 * v) + 0.02 * math.sin(u * 7 - v * 3)
            V.append((u * wide * (1 - 0.06 * math.sin(v * 3)), -0.10 + fold - 0.03 * v, top - v * cut_[i]))
    F = []
    for j in range(m):
        for i in range(n):
            u, v = i / n, j / m
            if v > 0.55 and math.sin(u * 19 + a.seed * 2) * math.sin(v * 13 + u * 5) > 0.90:
                continue
            F.append((j * (n + 1) + i, (j + 1) * (n + 1) + i, (j + 1) * (n + 1) + i + 1, j * (n + 1) + i + 1))
    a["linen"].add(V, F, 0, seed=0.12)
    a["linen"].add(V, [q[::-1] for q in F], 0, seed=0.12)
