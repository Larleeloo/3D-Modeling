"""What stands and lies about in the looter-shooter's rooms for the players: a box of ammo, the shrine, the signs over the doors.

Each is one or more Pieces round its own middle, x to the right, z up, its front toward -y, metres; what of it moves is a piece of
its own, round what it turns about (LID says where the box's lid hangs). What shines is dyed by the game: a box has the colour of
the door behind which there is more ammo, a sign that of its door.

  relics.py [out.jpg] [box|shrine|signs]     a picture of one of them
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves
import kit
from kit import Piece

# what each piece's materials are, in this order
WOOD, IRON, BRASS, DARK, LIGHT, GLASS = range(6)
STONE, RIB, BONE, FLOWS, GEM, CORE, RING = range(7)

WIDE, DEEP, HIGH = 0.62, 0.36, 0.235                            # the box, its lid open or not
LID = (0, DEEP / 2 - 0.004, HIGH + 0.012)                       # what its lid hangs on


def of_box():
    s = kit.surface
    return [s("box wood", "walnut", vary=0.16, wear=0.55, grime=0.6, scale=1.5, rough=0.92, tint=(1.10, 0.95, 0.82)),
            s("box iron", "iron", vary=0.08, wear=0.7, grime=0.5, scale=1.6, tint=(0.80, 0.80, 0.86)),
            s("box brass", "brass", vary=0.05, wear=0.8, grime=0.7, scale=2.5, bump=0.7, tint=(0.95, 0.88, 0.76)),
            kit.plain("box dark", (0.010, 0.009, 0.009), 0.95), kit.spark("box light", (1, 1, 1), 7.0, 70.0), kit.glass("box glass")]


def rivet(p, at, turn=None, r=0.0075, mat=IRON):
    p.turned([(r, 0), (r * 0.94, r * 0.30), (r * 0.62, r * 0.62), (0, r * 0.74)], at, 7, mat, turn)


FRONT, BACK = (math.pi / 2, 0, 0), (-math.pi / 2, 0, 0)         # turns what stands up to lie out of the box's front, or its back


def box(seed=3):
    """A case of cartridges: walnut bound in iron, brass at its corners. What stands in it is a piece of its own, and so is its lid."""
    body, lid, load = Piece(seed), Piece(seed + 1), Piece(seed + 2)
    rng = body.rng
    w, d, t = WIDE - 0.02, DEEP - 0.02, 0.020
    for y in (-1, 1):                                                                       # planks: front and back, the ends, the bottom
        for k in range(2):
            body.block((w, t, HIGH / 2 - 0.0025), (0, y * (d / 2 - t / 2), 0.012 + HIGH / 4 + k * HIGH / 2 - 0.006), 0.0035, (0, 0, 0), WOOD, 0.2)
    for x in (-1, 1):
        for k in range(2):
            body.block((t, d - 2 * t - 0.001, HIGH / 2 - 0.0025), (x * (w / 2 - t / 2), 0, 0.012 + HIGH / 4 + k * HIGH / 2 - 0.006), 0.0035, None, WOOD, 0.2)
    body.block((w - 0.004, d - 0.004, 0.018), (0, 0, 0.014), 0.003, None, WOOD, 0)
    for x in (-0.185, 0.185):                                                               # iron round it, and what holds that
        for y in (-1, 1):
            body.block((0.040, 0.005, HIGH + 0.004), (x, y * (d / 2 + 0.0015), 0.010 + HIGH / 2), 0.0018, None, IRON, 0.1)
            for z in (0.035, 0.125, 0.205):
                rivet(body, (x, y * (d / 2 + 0.004), z), FRONT if y < 0 else BACK)
    for x in (-1, 1):                                                                       # corners
        for y in (-1, 1):
            for z, h in ((0.028, 0.052), (HIGH - 0.018, 0.050)):
                body.block((0.052, 0.0045, h), (x * (w / 2 - 0.022), y * (d / 2 + 0.0012), z), 0.0016, None, BRASS, 0.1)
                body.block((0.0045, 0.052, h), (x * (w / 2 + 0.0012), y * (d / 2 - 0.022), z), 0.0016, None, BRASS, 0.1)
            for z in (0.028, HIGH - 0.018):
                rivet(body, (x * (w / 2 - 0.028), y * (d / 2 + 0.0034), z), FRONT if y < 0 else BACK, 0.0048, BRASS)
        for z in (0.0,):                                                                    # feet
            for y in (-1, 1):
                body.block((0.046, 0.046, 0.014), (x * (w / 2 - 0.030), y * (d / 2 - 0.030), 0.005), 0.004, None, BRASS, 0)
        q = [(x * (w / 2 + 0.004), 0.062 * math.cos(a), 0.150 - 0.052 * math.sin(a)) for a in np.linspace(0, math.pi, 11)]    # a handle at each end
        body.tube([(a + x * 0.014 * math.sin(k / 10 * math.pi), b, c) for k, (a, b, c) in enumerate(q)], 0.0062, 6, IRON)
        for y in (-1, 1):
            body.block((0.010, 0.026, 0.026), (x * (w / 2 + 0.003), y * 0.062, 0.153), 0.003, None, IRON, 0)
    body.slab([(-0.036, -0.044), (0.036, -0.044), (0.036, 0.014), (0.020, 0.036), (-0.020, 0.036), (-0.036, 0.014)], 0.006, 0.002, (0, -d / 2 - 0.003, HIGH - 0.052), None, BRASS)
    graves.skull(body, (0, -d / 2 - 0.012, HIGH - 0.052), (0.06, 0, 0), 0.24, BRASS, 420, False, fine=0.6)

    # what it is full of: a board with holes, a cartridge standing in each
    load.block((w - 2 * t - 0.004, d - 2 * t - 0.004, 0.012), (0, 0, HIGH - 0.078), 0.002, None, DARK, 0)
    for i in range(5):
        for k in range(2):
            x, y, r = (i - 2) * 0.104 + (0.5 - k) * 0.016, (k - 0.5) * 0.138, 0.0300
            lean = rng.normal(0, 0.035, 2)
            turn = (lean[0], lean[1], rng.uniform(0, 1))
            z = HIGH - 0.070 + rng.uniform(-0.006, 0.006)
            load.turned([(r * 1.14, 0.004), (r, 0.010), (r, 0.030), (r * 1.10, 0.034), (r * 0.9, 0.039)], (x, y, z), 9, BRASS, turn)
            load.turned([(r * 0.94, 0.038), (r * 0.94, 0.094)], (x, y, z), 10, GLASS, turn)
            load.turned([(0.0, 0.037), (r * 0.62, 0.040), (r * 0.70, 0.070), (r * 0.60, 0.096)], (x, y, z), 7, LIGHT, turn)
            # (from above one looks into it, through the ring at its top)
            load.turned([(r * 0.92, 0.092), (r * 1.10, 0.093), (r * 1.10, 0.102), (r * 0.84, 0.110), (r * 0.60, 0.110), (r * 0.58, 0.098)], (x, y, z), 10, BRASS, turn)
            load.turned([(r * 0.60, 0.103), (r * 0.52, 0.116), (r * 0.30, 0.125), (0.0, 0.128)], (x, y, z), 8, LIGHT, turn)

    # the lid, round what it hangs on: it lies forward from there, toward -y, when it is shut
    y0, up = -LID[1], 0.0
    for k in range(3):
        lid.block((w + 0.012, (d + 0.008) / 3 - 0.002, 0.018), (0, y0 + (k - 1) * (d + 0.008) / 3, up + 0.012), 0.0035, None, WOOD, 0.2)
    for x in (-1, 1):
        lid.block((0.018, d - 0.030, 0.016), (x * (w / 2 - 0.036), y0, up - 0.006), 0.002, None, WOOD, 0)
    for x in (-0.185, 0.185):
        lid.block((0.040, d + 0.016, 0.005), (x, y0, up + 0.0235), 0.0018, None, IRON, 0.1)
        lid.block((0.040, 0.005, 0.030), (x, y0 - d / 2 - 0.0055, up + 0.010), 0.0018, None, IRON, 0.1)
        lid.turned([(0.0085, -0.026), (0.0085, 0.026)], (x, 0.004, up), 8, IRON, (0, math.pi / 2, 0))
        for y in (-0.115, 0.0, 0.115):
            rivet(lid, (x, y0 + y, up + 0.026))
    for x in (-1, 1):
        for y in (-1, 1):
            lid.block((0.050, 0.050, 0.0045), (x * (w / 2 - 0.018), y0 + y * (d / 2 - 0.018), up + 0.0222), 0.0016, None, BRASS, 0.1)
            lid.block((0.0045, 0.050, 0.022), (x * (w / 2 + 0.0065), y0 + y * (d / 2 - 0.018), up + 0.012), 0.0016, None, BRASS, 0.1)
    lid.slab([(-0.022, -0.052), (0.022, -0.052), (0.026, 0.0), (0.026, 0.020), (-0.026, 0.020), (-0.026, 0.0)], 0.005, 0.0018, (0, y0 - d / 2 - 0.0065, up + 0.004), None, BRASS)
    return {"": body, "lid": lid, "load": load}


# ------------------------------------------------------------------------------------------------------------- the shrine

def of_shrine():
    s = kit.surface
    return [s("shrine stone", "granite", vary=0.10, wear=0.5, grime=0.6, dust=0.15, scale=1.3, tint=(1.05, 1.08, 1.10)),
            s("shrine iron", "iron", vary=0.08, wear=0.7, grime=0.5, scale=1.4, tint=(0.72, 0.74, 0.80)),
            s("shrine bone", "bone", vary=0.10, wear=0.4, grime=0.8, scale=1.5, tint=(0.95, 0.92, 0.84)),
            kit.spark("shrine flows", (1, 1, 1), 5.0, 22.0), kit.glass("shrine gem", (0.75, 1.0, 0.92), 0.05, 0.5), kit.spark("shrine core", (1, 1, 1), 9.0, 16.0),
            s("shrine ring", "brass", vary=0.05, wear=0.8, grime=0.6, scale=2.0, bump=0.7, tint=(0.95, 0.88, 0.76))]


SIDES, OUT, IN, RISE = 5, 1.06, 0.74, 0.150                     # the shrine: how many ribs it has, how wide its two steps are, how high it stands
MIDDLE = 1.36                                                   # how high over the floor what turns in the air hangs


def rib(p, a):
    """A thorn of iron that comes up out of the rim and bends in over the middle, a skull at its foot."""
    t = np.linspace(0, 1, 15)
    r = 0.86 - 0.10 * t + 0.30 * np.sin(math.pi * np.clip(t * 1.15, 0, 1)) * (1 - t) - 0.40 * t ** 2.6
    z = 0.06 + 2.02 * t ** 0.92
    P = np.stack([np.cos(a) * r, np.sin(a) * r, z], 1)
    thick = 0.042 * (1 - t) ** 0.75 + 0.004
    side = np.array([-math.sin(a), math.cos(a), 0])
    # (deeper than it is wide, an edge along its back)
    rings = []
    for i, q in enumerate(P):
        way = kit.unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])
        back = np.cross(side, way)
        k = thick[i]
        rings.append(np.stack([q + side * x * k + back * y * k for x, y in ((0, 1.55), (-0.62, 0.55), (-0.70, -0.55), (0, -1.0), (0.70, -0.55), (0.62, 0.55))]))
    V, F, UV = kit.loft(rings)
    p.add(V, F, RIB, N=kit._facet(V, F))
    for i in (4, 7, 10):                                                                    # thorns on its back
        way = kit.unit(P[i + 1] - P[i - 1])
        back = np.cross(side, way)
        back = back if back @ np.array([math.cos(a), math.sin(a), 0]) > 0 else -back
        q = P[i] + back * thick[i] * 0.9
        p.tube([q, q + back * thick[i] * 2.0 + way * thick[i] * 1.4, q + back * thick[i] * 2.7 + way * thick[i] * 3.6], [thick[i] * 0.55, thick[i] * 0.34, 0.001], 5, RIB)
    p.turned([(0.105, 0.0), (0.110, 0.02), (0.095, 0.045), (0.075, 0.055), (0.066, 0.10), (0.074, 0.112), (0.056, 0.125), (0.0, 0.125)], (math.cos(a) * 0.865, math.sin(a) * 0.865, 0.045), 10, RIB)
    q = np.array([math.cos(a) * 0.985, math.sin(a) * 0.985, 0.142])
    graves.skull(p, tuple(q), (0.12, 0, a + math.pi / 2), 0.88, BONE, 460, False, fine=0.6)


def dais(p):
    """Two low steps of stone with a channel between them that light runs in, marks cut into the upper one."""
    n = SIDES * 2
    for i in range(n):                                                                      # the lower step: stones side by side
        a0, a1 = 2 * math.pi * i / n + 0.006, 2 * math.pi * (i + 1) / n - 0.006
        k = p.rng.uniform(-0.004, 0.004)
        a = np.linspace(a0, a1, 4)
        outer, inner = np.stack([np.cos(a), np.sin(a)], 1) * (OUT + k), np.stack([np.cos(a), np.sin(a)], 1) * 0.795
        P = np.concatenate([outer, inner[::-1]])
        V, F, N, E = kit.slab(P, 0.34, 0.012)
        lie = lambda Q: np.stack([Q[:, 0], Q[:, 2], -Q[:, 1]], 1)
        p.add(lie(V), F, STONE, (0, 0, -0.085 + k), None, N=lie(N), edge=E)
    p.turned([(0.80, 0.058), (0.735, 0.058)][::-1], (0, 0, 0), 40, FLOWS)                    # what runs in it
    p.turned([(0.0, -0.30), (0.742, -0.30), (0.742, RISE - 0.020), (0.728, RISE - 0.006), (0.712, RISE), (0.560, RISE), (0.552, RISE - 0.012), (0.532, RISE - 0.012), (0.524, RISE), (0.0, RISE)], (0, 0, 0), 40, STONE)
    p.turned([(0.5535, RISE - 0.0105), (0.5305, RISE - 0.0105)][::-1], (0, 0, 0), 40, FLOWS)
    for i in range(SIDES * 2):                                                              # a mark in each part of the upper step, a line between two
        a = 2 * math.pi * (i + 0.5) / (SIDES * 2)
        way, side = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
        lines = [[(0.595, 0), (0.690, 0)], [(0.640, -0.028), (0.660, 0), (0.640, 0.028)]] if i % 2 == 0 else [[(0.600, -0.022), (0.645, 0.024), (0.690, -0.022)], [(0.622, 0.030), (0.668, 0.030)]]
        for L in lines:
            p.tube([way * r + side * s + [0, 0, RISE + 0.0005] for r, s in L], 0.0052, 4, FLOWS)
    for i in range(SIDES):                                                                  # and from the inner ring to the middle
        a = 2 * math.pi * i / SIDES
        way = np.array([math.cos(a), math.sin(a), 0])
        p.tube([way * 0.525 + [0, 0, RISE + 0.0005], way * 0.20 + [0, 0, RISE + 0.0005]], 0.0048, 4, FLOWS)
    t = np.linspace(0, 2 * math.pi, 25)
    p.tube(np.stack([0.20 * np.cos(t), 0.20 * np.sin(t), 0 * t + RISE + 0.0005], 1), 0.0056, 4, FLOWS, ends=False)


def gem(p, size, at=(0, 0, 0), turn=(0, 0, 0), seed=0, mat=GEM, core=None):
    """A crystal: six flat sides that are not quite alike, a point at each end."""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * math.pi, 7)[:-1] + rng.normal(0, 0.10, 6)
    r = rng.uniform(0.86, 1.10, 6)
    ring = lambda k, z, lean: np.stack([np.cos(a) * r * k, np.sin(a) * r * k, z + lean * np.cos(a - 0.8)], 1)
    V = np.concatenate([[[0.03, 0.02, 1.0]], ring(0.23, 0.52, 0.055), ring(0.255, -0.18, 0.09), [[-0.02, 0.03, -1.0]]])
    F = [(0, 1 + i, 1 + (i + 1) % 6) for i in range(6)] + [(1 + i, 7 + i, 7 + (i + 1) % 6, 1 + (i + 1) % 6) for i in range(6)] + [(13, 7 + (i + 1) % 6, 7 + i) for i in range(6)]
    if kit.signed_volume(V, F) < 0:
        F = [f[::-1] for f in F]
    p.add(V, F, mat, at, turn, size, flat=True)
    if core is not None:
        p.add(V * [0.52, 0.52, 0.72], F, core, at, turn, size, flat=True)


def shrine(seed=5):
    """The shrine: a dais with five thorns bent in over it; what hangs in the air between them; and the rings that turn round that."""
    stand, crystal, rings = Piece(seed), Piece(seed + 1), Piece(seed + 2)
    dais(stand)
    for i in range(SIDES):
        rib(stand, 2 * math.pi * (i + 0.25) / SIDES)
    gem(crystal, 0.34, seed=4, core=CORE)
    for i in range(7):                                                                      # splinters of it, all round
        a, z = 2 * math.pi * i / 7 + 0.3 * crystal.rng.normal(), crystal.rng.uniform(-0.20, 0.22)
        gem(crystal, crystal.rng.uniform(0.045, 0.080), (0.235 * math.cos(a), 0.235 * math.sin(a), z), tuple(crystal.rng.normal(0, 0.35, 3)), 10 + i, CORE)
    t = np.linspace(0, 2 * math.pi, 31)
    for r, turn, wide in ((0.355, (0.42, 0.0, 0.0), 0.017), (0.415, (-0.30, 0.55, 0.0), 0.014)):
        R = kit.rot(*turn)
        P = np.stack([r * np.cos(t), r * np.sin(t), 0 * t], 1) @ R.T
        V, F = kit.sweep([(-wide, -0.004), (wide, -0.004), (wide, 0.004), (-wide, 0.004)], P, up=tuple(R[:, 2] + 1e-3), ends=False)
        rings.add(V, F, RING, N=kit._facet(V, F))
        for k in range(8):                                                                  # studs, and a bead of light between each two
            a = 2 * math.pi * k / 8
            q = R @ np.array([math.cos(a) * r, math.sin(a) * r, 0])
            rings.turned([(0.0, -0.013), (0.0105, -0.005), (0.0105, 0.005), (0.0, 0.013)], tuple(q), 6, RING if k % 2 else CORE)
    return {"": stand, "crystal": crystal, "rings": rings}


# --------------------------------------------------------------------------------------------------- signs over the doors

def of_signs():
    return [kit.glow("sign light", (1, 1, 1), 9.0)]


def ring_of(p, r0, r1, x, z, thick=0.018, n=30):
    """A flat ring that faces the door's two sides."""
    p.turned([(r0, -thick / 2), (r1, -thick / 2), (r1, thick / 2), (r0, thick / 2), (r0, -thick / 2)], (x, 0, z), n, 0, (math.pi / 2, 0, 0))


def signs():
    """What there is more of behind a door: a gun, three cartridges, three coins, a flask between a cross and a shield; about 0.45 m wide, round the origin."""
    gun, ammo, coins, items = Piece(1), Piece(2), Piece(3), Piece(4)
    s = lambda p, P, dx=0.0, dz=0.0: p.slab([(x + dx, z + dz) for x, z in P], 0.018, 0.003)
    s(gun, [(-0.240, 0.052), (-0.232, 0.040), (0.128, 0.040), (0.150, 0.062), (0.176, 0.070), (0.178, 0.092), (0.150, 0.098), (0.122, 0.090), (-0.210, 0.090), (-0.214, 0.104), (-0.230, 0.104), (-0.240, 0.086)])                  # barrel and hammer
    s(gun, [(-0.118, 0.032), (-0.108, 0.010), (0.004, 0.010), (0.028, -0.004), (0.052, -0.120), (0.066, -0.132), (0.140, -0.128), (0.148, -0.112), (0.124, -0.010), (0.128, 0.032)])                                             # frame and grip
    t = np.linspace(0.15, math.pi - 0.05, 12)
    gun.tube([(-0.034 - 0.047 * math.cos(a), 0, 0.010 - 0.062 * math.sin(a)) for a in t], 0.0075, 6)                          # round its trigger
    gun.tube([(-0.030, 0, 0.008), (-0.026, 0, -0.018), (-0.036, 0, -0.034)], 0.006, 5)
    for i in (-1, 0, 1):
        x, up = i * 0.132, 0.022 if i == 0 else -0.006
        s(ammo, [(x - 0.046, -0.128), (x + 0.046, -0.128), (x + 0.046, -0.108), (x - 0.046, -0.108)], 0, up)
        s(ammo, [(x - 0.040, -0.094), (x + 0.040, -0.094), (x + 0.040, 0.034), (x - 0.040, 0.034)], 0, up)
        a = np.linspace(0, math.pi / 2, 7)
        ogive = [(0.036 * math.cos(b) ** 0.8, 0.048 + 0.074 * math.sin(b)) for b in a]
        s(ammo, [(x + u, v) for u, v in ogive] + [(x - u, v) for u, v in ogive[-2::-1]], 0, up)
        cx, cz = i * 0.150, 0.058 if i == 0 else -0.044
        ring_of(coins, 0.068, 0.085, cx, cz)
        coins.turned([(0.0, -0.009), (0.044, -0.009), (0.044, 0.009), (0.0, 0.009)], (cx, 0, cz), 6, 0, (math.pi / 2, 0, 0))
    ring_of(items, 0.070, 0.087, 0, -0.040)
    s(items, [(-0.019, 0.044), (0.019, 0.044), (0.019, 0.092), (-0.019, 0.092)])
    s(items, [(-0.034, 0.100), (0.034, 0.100), (0.030, 0.124), (-0.030, 0.124)])
    a = np.linspace(math.pi * 1.04, math.pi * 1.96, 13)                                       # (half full)
    s(items, [(0.058 * math.cos(b), -0.040 + 0.058 * math.sin(b)) for b in a])
    t, u = 0.015, 0.050
    s(items, [(t, t), (t, u), (-t, u), (-t, t), (-u, t), (-u, -t), (-t, -t), (-t, -u), (t, -u), (t, -t), (u, -t), (u, t)], -0.172, -0.012)
    s(items, [(-0.046, 0.046), (0.0, 0.058), (0.046, 0.046), (0.044, -0.004), (0.026, -0.040), (0.0, -0.062), (-0.026, -0.040), (-0.044, -0.004)], 0.172, -0.012)
    return {"guns": gun, "ammo": ammo, "coins": coins, "items": items}


# ------------------------------------------------------------------------------------------------------------- a picture

def sheet(out, what="box"):
    kit.fresh()
    made = {"box": box, "shrine": shrine, "signs": signs}[what]()
    mats = {"box": of_box, "shrine": of_shrine, "signs": of_signs}[what]()
    kit.log(what, {k: p.triangles() for k, p in made.items()}, "triangles")
    for i, (k, p) in enumerate(made.items()):
        at, turn = {"lid": (LID, (-1.85, 0, 0)), "crystal": ((0, 0, MIDDLE), None), "rings": ((0, 0, MIDDLE), None)}.get(k, ((0, 0, 0), None))
        p.make(what + k, mats, (at[0] + (i - 1.5) * 0.6 * (what == "signs"), at[1], at[2]), turn)
    f = Piece(1)
    f.add([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], [(0, 1, 2, 3)])
    f.make("floor", [kit.plain("floor", (0.12, 0.12, 0.13), 0.7)], (0, 0, -0.5 if what == "signs" else 0))
    kit.sky((0.10, 0.13, 0.20), 1.0)
    big = {"box": 0.42, "shrine": 2.1, "signs": 1.0}[what]
    kit.lamp((big * 2, -big * 2, big * 3), (1.0, 0.75, 0.5), 60 * big * big, 0.3 * big)
    kit.lamp((-big * 3, big, big * 2), (0.5, 0.65, 1.0), 40 * big * big, 0.3 * big)
    kit.camera(*{"box": ((0.55, -0.85, 0.72), (0, 0.02, 0.18), 46), "shrine": ((1.6, -3.4, 1.75), (0, 0, 0.98), 46), "signs": ((0, -2.2, 0.1), (0, 0, 0), 60)}[what])
    light, _ = kit.render(out, 1000, 800, 40)
    kit.finish(light, out, 1.0)


if __name__ == "__main__":
    sheet(*(sys.argv[1:] or ["/tmp/box.jpg"]))
