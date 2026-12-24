"""What the players of the looter-shooter find beside guns and carry in their bags: eight powerups and five grenades.

They are of the guns' make: black iron, brass and walnut, and glass with light in it, which the game dyes in each one's own colour.
Each has an outline of its own, for one sees it first from far off and in a small picture: a cross, a shield, a winged vial, a
spring, a dagger, two arrows that chase each other, four drops, an eye in a ring. The grenades have the same head - a brass neck,
a lever, a ring - on five bodies: the plain one a ball of iron, fire in a cage, ice in splinters, discs with sparks between, a weight.

  items.py [out.jpg] [name ...]     a picture of these, or of all of them

x is to the right, z up, their front toward -y; metres; the middle of each at the origin. A hand's breadth high.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit
from gunsmith import BRASS, DARK, GLASS, IRON, LIGHT, STRIP, WALNUT, linear, materials
from kit import Piece

# (beside the gunsmith's nine: the light of each of the four elements, which has a colour of its own wherever it is)
FIRE, ICE, ELECTRIC, KINETIC = range(9, 13)
COLOURS = {"reload": 0xFFC04A, "speed": 0x9BE85A, "damage": 0xFF4E6A, "element": 0xE27CFF, "jump": 0x54E0C6, "auto_aim": 0xA58CFF, "health": 0xFF5548, "shield": 0x6CC0FF,
           "blast": 0xE8703A, "fire": 0xFF8A2A, "ice": 0x7FD4FF, "electric": 0xFFE04A, "kinetic": 0xE8E4DA}
FLAT, UP = (math.pi / 2, 0, 0), None                                                          # turns a lathe's axis from z to -y


def rgb(i):
    return (i >> 16 & 255, i >> 8 & 255, i & 255)


def made_of(colour=0xFFFFFF):
    return materials(rgb(colour), "item") + [kit.spark("item " + n, linear(rgb(COLOURS[n])), 11.0, 130.0) for n in ("fire", "ice", "electric", "kinetic")]


def rim(p, outline, y, r, mat=BRASS, n=5):
    """A wire along a closed outline (x, z), before it and behind it."""
    for s in (-1, 1):
        q = [*outline, outline[0]]
        p.tube([(a, s * y, b) for a, b in q], r, n, mat, ends=False)


def knob(p, at, way, r, mat=BRASS, n=10):
    """A turned end of brass that comes out of something at ``at`` the way ``way``."""
    d = kit.unit(way)
    side = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    a = kit.unit(np.cross(side, d))
    p.turned([(r, -r * 0.5), (r * 1.15, 0), (r * 0.62, r * 0.55), (r * 0.80, r * 1.10), (r * 0.62, r * 1.65), (0.0, r * 1.95)], at, n, mat, np.stack([a, np.cross(d, a), d], 1))


# ------------------------------------------------------------------------------------------------------------- powerups

def health(p):
    """A cross of glass, red light in it."""
    a, b = 0.0165, 0.0560                                                                   # half as wide as an arm is, and how far it reaches
    f = 0.0215
    cross = [(a, a), (f, b), (-f, b), (-a, a), (-b, f), (-b, -f), (-a, -a), (-f, -b), (f, -b), (a, -a), (b, -f), (b, f)]
    p.slab(cross, 0.0300, 0.0050, mat=GLASS)
    p.slab([(x * 0.80, z * 0.80) for x, z in cross], 0.0150, 0.0020, mat=LIGHT, steps=1)
    rim(p, cross, 0.0135, 0.0022)
    for x, z in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        p.block((0.0470 if x == 0 else 0.0070, 0.0350, 0.0470 if z == 0 else 0.0070), (x * (b + 0.0015), 0, z * (b + 0.0015)), 0.0020, None, BRASS, 0)
        knob(p, (x * (b + 0.005), 0, z * (b + 0.005)), (x, 0, z), 0.0060)


def shield(p):
    """A knight's shield, blue windows in it."""
    t = np.linspace(0, 1, 7)
    side = [(0.0480 * (1 - u ** 2.3), 0.0200 - 0.0830 * u) for u in t]
    outline = [(-0.0480, 0.0470), *[(-x, z) for x, z in side], *side[-2::-1], (0.0480, 0.0470), (0.0, 0.0540)]
    p.slab(outline, 0.0110, 0.0020, mat=IRON)
    for sx in (-1, 1):                                                                      # four panes, light between the glasses
        up = [(sx * 0.0060, 0.0125), (sx * 0.0405, 0.0125), (sx * 0.0405, 0.0410), (sx * 0.0060, 0.0455)]
        low = [(sx * 0.0060, 0.0005), (sx * 0.0420, 0.0005), (sx * 0.0355, -0.0220), (sx * 0.0230, -0.0385), (sx * 0.0060, -0.0530)]
        for pane in (up, low):
            p.slab(pane, 0.0122, 0.0003, mat=LIGHT, steps=1)
            p.slab(pane, 0.0150, 0.0016, mat=GLASS, steps=1)
    rim(p, outline, 0.0045, 0.0034, n=6)
    for y in (-1, 1):
        p.block((0.0064, 0.0050, 0.1000), (0, y * 0.0070, -0.0050), 0.0014, None, BRASS, 0)
        p.block((0.0880, 0.0050, 0.0064), (0, y * 0.0070, 0.0065), 0.0014, None, BRASS, 0)
        turn = (y * -math.pi / 2, 0, 0)
        p.turned([(0.0150, 0), (0.0150, 0.0022), (0.0110, 0.0040), (0.0096, 0.0075), (0.0055, 0.0100), (0.0, 0.0108)], (0, y * 0.0080, 0.0065), 14, BRASS, turn)


def speed(p):
    """A vial with wings."""
    glass = [(0.0, -0.0400), (0.0100, -0.0385), (0.0165, -0.0300), (0.0175, -0.0050), (0.0165, 0.0180), (0.0090, 0.0290), (0.0085, 0.0360)]
    p.turned(glass, n=12, mat=GLASS)
    p.turned([(0.0, -0.0350), (0.0095, -0.0310), (0.0120, -0.0050), (0.0105, 0.0140), (0.0, 0.0240)], n=9, mat=LIGHT)
    p.turned([(0.0095, 0.0340), (0.0125, 0.0350), (0.0125, 0.0395), (0.0090, 0.0410), (0.0090, 0.0470), (0.0110, 0.0490), (0.0070, 0.0545), (0.0, 0.0560)], n=10, mat=BRASS)
    p.turned([(0.0, -0.0465), (0.0060, -0.0460), (0.0120, -0.0410), (0.0168, -0.0330), (0.0180, -0.0300), (0.0165, -0.0290)], n=12, mat=BRASS)
    p.turned([(0.0176, -0.0030), (0.0194, -0.0022), (0.0194, 0.0022), (0.0176, 0.0030)], (0, 0, 0.0030), 12, BRASS)
    for s in (-1, 1):                                                                       # feathers, the longest at the top, each bent up toward its tip
        for k in range(5):
            u = np.linspace(0, 1, 5)
            long, low = 0.0640 - 0.0085 * k, 0.0120 - 0.0092 * k
            rise = (0.0430 - 0.0100 * k) * u ** 1.7
            wide = 0.0072 * np.sqrt(np.clip(np.sin(math.pi * (0.10 + 0.90 * u)), 0, 1)) + 0.0005
            top = [(s * (0.0160 + long * a), low + b + w) for a, b, w in zip(u, rise, wide)]
            foot = [(s * (0.0160 + long * a), low + b - w) for a, b, w in zip(u, rise, wide)]
            p.slab(foot + top[::-1], 0.0034, 0.0009, (0, 0.0030 * (k % 2) - 0.0015, 0), mat=BRASS, steps=1)
        p.block((0.0120, 0.0110, 0.0440), (s * 0.0205, 0, -0.0060), 0.0030, (0, s * 0.10, 0), BRASS, 0)


def jump(p):
    """A spring, and a ball of light that sits on it."""
    n = 60
    t = np.linspace(0, 1, n)
    a = t * 4.25 * 2 * math.pi
    r = 0.0265 - 0.0030 * t
    p.tube(np.stack([np.cos(a) * r, np.sin(a) * r, -0.0470 + 0.0600 * t], 1), 0.0040, 6, BRASS)
    p.turned([(0.0, -0.0590), (0.0330, -0.0590), (0.0355, -0.0570), (0.0355, -0.0520), (0.0300, -0.0495), (0.0, -0.0480)], n=16, mat=IRON)
    p.turned([(0.0, 0.0125), (0.0250, 0.0125), (0.0290, 0.0150), (0.0290, 0.0190), (0.0190, 0.0215), (0.0165, 0.0250), (0.0165, 0.0265)], n=16, mat=BRASS)
    q = np.linspace(-0.95, math.pi / 2, 7)
    p.turned([(math.cos(b) * 0.0215, 0.0430 + math.sin(b) * 0.0215) for b in q], n=16, mat=GLASS)
    q = np.linspace(-math.pi / 2, math.pi / 2, 6)
    p.turned([(max(0.0, math.cos(b)) * 0.0145, 0.0430 + math.sin(b) * 0.0145) for b in q], n=10, mat=LIGHT)
    p.turned([(0.0, -0.0500), (0.0085, -0.0490), (0.0060, -0.0300), (0.0060, -0.0050), (0.0, 0.0140)], n=8, mat=IRON)


def damage(p):
    """A dagger whose blade is light."""
    def blade(k, z0, z1, mat):
        rings = []
        for z, w in ((z0, 0.0130), (z0 + (z1 - z0) * 0.10, 0.0145), (z0 + (z1 - z0) * 0.62, 0.0120), (z0 + (z1 - z0) * 0.86, 0.0075), (z1, 0.0004)):
            rings.append(np.array([(w * k, 0, z), (0, 0.42 * w * k, z), (-w * k, 0, z), (0, -0.42 * w * k, z)]))
        V, F, UV = kit.loft(rings)
        p.add(V, F, mat, UV=UV, flat=False, N=kit._facet(V, F))
    blade(1.0, -0.0080, 0.0830, GLASS)
    blade(0.60, -0.0060, 0.0700, LIGHT)
    p.slab([(-0.0330, -0.0150), (0.0330, -0.0150), (0.0350, -0.0110), (0.0300, -0.0070), (-0.0300, -0.0070), (-0.0350, -0.0110)], 0.0140, 0.0024, mat=BRASS)
    for s in (-1, 1):
        t = np.linspace(0, 1, 9)
        p.tube(np.stack([s * (0.0320 + 0.0100 * np.sin(t * 2.4)), 0 * t, -0.0110 + 0.0170 * t], 1), 0.0044 * (1 - 0.60 * t), 7, BRASS)
        p.turned([(0.0056, 0), (0.0046, 0.0018), (0.0, 0.0024)], (0, s * 0.0068, -0.0110), 8, STRIP, (-s * math.pi / 2, 0, 0))
    p.turned([(0.0070, -0.0500), (0.0085, -0.0400), (0.0078, -0.0280), (0.0088, -0.0150)], n=10, mat=WALNUT, squash=(1.0, 0.8))
    for z in (-0.0210, -0.0330, -0.0440):
        p.turned([(0.0084, -0.0012), (0.0096, 0), (0.0084, 0.0012)], (0, 0, z), 10, BRASS, squash=(1.0, 0.82))
    p.turned([(0.0070, 0.0040), (0.0105, 0.0020), (0.0125, -0.0040), (0.0100, -0.0100), (0.0040, -0.0130), (0.0040, -0.0160), (0.0, -0.0180)][::-1], (0, 0, -0.0530), 12, BRASS)


def reload(p):
    """Two arrows that chase each other round a cartridge."""
    r, high, deep = 0.0470, 0.0075, 0.0090
    for k in range(2):
        a = np.linspace(0.18, 2.30, 13) + k * math.pi
        ring = [np.array([((r + dr) * math.cos(b), dy, (r + dr) * math.sin(b)) for dr, dy in ((high, -deep / 2), (high, deep / 2), (-high, deep / 2), (-high, -deep / 2))]) for b in a]
        V, F, UV = kit.loft(ring)
        p.add(V, F, BRASS, UV=UV, N=kit._facet(V, F))
        # its light, let into both of its faces, and its head
        for s in (-1, 1):
            q = [((r + d) * math.cos(b), (r + d) * math.sin(b)) for d in (-0.0022, 0.0022) for b in a[1:-1]]
            m = len(q) // 2
            p.add([(x, s * (deep / 2 + 0.0004), z) for x, z in q], [(i, i + 1, i + 1 + m, i + m)[::s] for i in range(m - 1)], STRIP, N=np.tile([0.0, s, 0.0], (2 * m, 1)))
        e = a[-1]
        c, d, tang = np.array([math.cos(e), math.sin(e)]) * r, np.array([math.cos(e), math.sin(e)]), np.array([-math.sin(e), math.cos(e)])
        tip = [c + d * 0.0205 - tang * 0.0015, c + d * 0.004 + tang * 0.0300 - d * 0.010, c - d * 0.0205 - tang * 0.0015]
        p.slab([tuple(v) for v in tip], deep * 1.15, 0.0016, mat=BRASS, steps=1)
    # the cartridge
    p.turned([(0.0, -0.0300), (0.0150, -0.0300), (0.0150, -0.0262), (0.0118, -0.0252), (0.0118, -0.0232), (0.0140, -0.0220), (0.0140, 0.0010), (0.0128, 0.0022)], n=14, mat=BRASS)
    p.turned([(0.0124, 0.0010), (0.0124, 0.0110), (0.0105, 0.0205), (0.0060, 0.0285), (0.0, 0.0320)], n=14, mat=GLASS)
    p.turned([(0.0085, 0.0010), (0.0085, 0.0100), (0.0060, 0.0190), (0.0, 0.0250)], n=9, mat=LIGHT)


def element(p):
    """A drop of each of the four, held in an iron cross."""
    for k, m in enumerate((FIRE, ICE, KINETIC, ELECTRIC)):
        b = k * math.pi / 2 + math.pi / 4
        c, s = math.cos(b), math.sin(b)
        turn = np.array([[-s, 0, c], [0, 1, 0], [c, 0, s]], float)                          # (its long axis outward)
        turn[:, 0] = np.cross(turn[:, 1], turn[:, 2])
        at = np.array([c, 0, s]) * 0.0130
        p.turned([(0.0, -0.0010), (0.0065, 0.0050), (0.0150, 0.0200), (0.0165, 0.0290), (0.0130, 0.0390), (0.0060, 0.0480), (0.0, 0.0540)], at, 10, GLASS, turn, squash=(1.0, 0.80))
        p.turned([(0.0, 0.0050), (0.0090, 0.0190), (0.0105, 0.0280), (0.0070, 0.0380), (0.0, 0.0460)], at, 7, m, turn, squash=(1.0, 0.80))
        p.turned([(0.0070, 0.0440), (0.0082, 0.0470), (0.0050, 0.0530), (0.0056, 0.0565), (0.0, 0.0610)], at, 7, BRASS, turn)
        b = k * math.pi / 2                                                                 # the arms of the cross between them
        c, s = math.cos(b), math.sin(b)
        turn = np.array([[-s, 0, c], [0, 1, 0], [c, 0, s]], float)
        turn[:, 0] = np.cross(turn[:, 1], turn[:, 2])
        p.turned([(0.0060, 0.0080), (0.0052, 0.0300), (0.0036, 0.0420), (0.0066, 0.0445), (0.0, 0.0540)], (0, 0, 0), 6, IRON, turn)
    for y in (-1, 1):
        p.turned([(0.0160, 0), (0.0165, 0.0060), (0.0120, 0.0095), (0.0100, 0.0095)], (0, y * 0.0050, 0), 14, BRASS, (-y * math.pi / 2, 0, 0))
        p.turned([(0.0100, 0.0), (0.0075, 0.0045), (0.0, 0.0065)], (0, y * 0.0130, 0), 10, STRIP, (-y * math.pi / 2, 0, 0))


def auto_aim(p):
    """An eye in a ring, four pins that point at it."""
    t = np.linspace(0, 2 * math.pi, 29)
    p.tube(np.stack([np.cos(t) * 0.0500, 0 * t, np.sin(t) * 0.0500], 1), 0.0045, 7, BRASS, ends=False)
    q = np.linspace(-math.pi / 2, math.pi / 2, 8)
    p.turned([(max(0.0, math.cos(b)) * 0.0235, math.sin(b) * 0.0235) for b in q], n=16, mat=GLASS, turn=FLAT)
    for y in (-1, 1):                                                                       # the iris, and the dark in it
        turn = (-y * math.pi / 2, 0, 0)
        p.turned([(0.0150, 0.0), (0.0150, 0.0012), (0.0060, 0.0050), (0.0050, 0.0052)], (0, y * 0.0150, 0), 14, LIGHT, turn)
        p.turned([(0.0062, 0.0), (0.0040, 0.0020), (0.0, 0.0026)], (0, y * 0.0198, 0), 10, DARK, turn)
    for s in (-1, 1):                                                                       # its lids: two bows that meet beside it
        u = np.linspace(-1, 1, 11)
        for y in (-1, 1):
            p.tube(np.stack([u * 0.0400, y * (0.0090 + 0.0110 * (1 - u ** 2)), s * 0.0245 * (1 - u ** 2) ** 0.8], 1), 0.0026, 5, BRASS, ends=False)
    for x, z in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        long = 0.0170 if x == 0 else 0.0110
        p.tube([(x * 0.0590, 0, z * 0.0590), (x * 0.0500, 0, z * 0.0500), (x * (0.0500 - long), 0, z * (0.0500 - long))], [0.0056, 0.0048, 0.0009], 7, IRON)


# ------------------------------------------------------------------------------------------------------------- grenades

def head(p, z, wide=1.0):
    """The neck of a grenade from ``z`` up, its lever and its ring."""
    w = wide
    p.turned([(0.0150 * w, 0), (0.0165 * w, 0.0020), (0.0165 * w, 0.0065), (0.0120, 0.0085), (0.0120, 0.0135), (0.0140, 0.0150), (0.0140, 0.0190), (0.0085, 0.0215), (0.0, 0.0222)], (0, 0, z), 12, BRASS)
    top = z + 0.0185
    path = [(-0.0060, 0, top + 0.0020), (0.0140, 0, top + 0.0030), (0.0250, 0, top - 0.0030), (0.0335, 0, top - 0.0180), (0.0385, 0, top - 0.0390), (0.0390, 0, top - 0.0560)]
    V, F = kit.sweep([(-0.0052, -0.0012), (0.0052, -0.0012), (0.0052, 0.0012), (-0.0052, 0.0012)], path, up=(0.02, 0, 1))
    p.add(V, F, IRON, N=kit._facet(V, F))
    t = np.linspace(0, 2 * math.pi, 13)
    p.tube(np.stack([-0.0215 + np.cos(t) * 0.0095, -0.0010 * np.sin(t), top - 0.0070 + np.sin(t) * 0.0095], 1), 0.0014, 5, BRASS, ends=False)


def ball_of(p, r, mat, n=14, k=8, z=0.0, tall=1.0, low=-math.pi / 2, high=math.pi / 2):
    q = np.linspace(low, high, k)
    p.turned([(max(0.0, math.cos(b)) * r, z + math.sin(b) * r * tall) for b in q], n=n, mat=mat)


def blast(p):
    """A ball of iron, brass round it, light in the cracks between."""
    ball_of(p, 0.0370, LIGHT, 12, 7, -0.0120)
    for k in range(6):                                                                      # six shells of iron over the light
        a = (k + 0.5) * math.pi / 3
        rings = []
        for b in np.linspace(-1.30, 1.18, 7):
            half = 0.445 if abs(b) < 1.0 else 0.40
            rings.append(np.array([(math.cos(b) * q * math.cos(a + d), math.cos(b) * q * math.sin(a + d), -0.0120 + math.sin(b) * q) for q, d in ((0.0405, -half), (0.0425, 0.0), (0.0405, half), (0.0350, half), (0.0350, -half))]))
        V, F, UV = kit.loft(rings)
        p.add(V, F, IRON, UV=UV, N=kit._facet(V, F))
    p.turned([(0.0395, -0.0040), (0.0440, -0.0035), (0.0440, 0.0035), (0.0395, 0.0040)], (0, 0, -0.0120), 18, BRASS)
    p.turned([(0.0, -0.0540), (0.0120, -0.0530), (0.0150, -0.0480), (0.0120, -0.0460)], n=12, mat=BRASS)
    head(p, 0.0230)


def fire(p):
    """A flame of light behind bars."""
    p.turned([(0.0, -0.0440), (0.0150, -0.0400), (0.0230, -0.0240), (0.0215, -0.0080), (0.0120, 0.0080), (0.0070, 0.0180), (0.0, 0.0260)], n=9, mat=LIGHT)
    p.turned([(0.0, -0.0500), (0.0190, -0.0460), (0.0325, -0.0280), (0.0330, -0.0100), (0.0230, 0.0110), (0.0150, 0.0230)], n=12, mat=GLASS)
    for k in range(6):
        a = k * math.pi / 3
        q = [(0.0120, -0.0530), (0.0260, -0.0440), (0.0365, -0.0240), (0.0355, -0.0060), (0.0250, 0.0130), (0.0150, 0.0250)]
        p.tube([(math.cos(a) * r, math.sin(a) * r, z) for r, z in q], 0.0026, 5, BRASS)
    p.turned([(0.0, -0.0560), (0.0130, -0.0550), (0.0170, -0.0500), (0.0110, -0.0480)], n=12, mat=IRON)
    p.turned([(0.0360, -0.0022), (0.0392, 0), (0.0360, 0.0022)], (0, 0, -0.0170), 18, BRASS)
    head(p, 0.0230)


def ice(p):
    """Splinters of ice out of a brass cup."""
    rng = np.random.default_rng(5)
    for k in range(7):
        a, lean = k * 2 * math.pi / 6 + 0.2, 0.62 if k < 6 else 0.0
        d = kit.unit((math.cos(a) * math.sin(lean), math.sin(a) * math.sin(lean), -math.cos(lean)))
        if k >= 6:
            d = np.array([0.0, 0.0, -1.0])
        side = kit.unit(np.cross(d, (0.3, 0.9, 0.1)))
        turn = np.stack([side, np.cross(d, side), d], 1)
        long, r = 0.0640 + rng.uniform(-0.006, 0.006), 0.0115
        at = np.array([0, 0, 0.0170])
        p.turned([(r * 0.55, 0), (r * 1.0, long * 0.42), (r * 0.92, long * 0.72), (0.0, long)], at, 5, GLASS, turn, flat=True)
        p.turned([(r * 0.30, 0.004), (r * 0.60, long * 0.44), (r * 0.45, long * 0.68), (0.0, long * 0.86)], at, 5, LIGHT, turn, flat=True)
    p.turned([(0.0130, -0.0080), (0.0215, -0.0060), (0.0260, 0.0020), (0.0225, 0.0110), (0.0150, 0.0135)], (0, 0, 0.0130), 14, BRASS)
    t = np.linspace(0, 2 * math.pi, 19)
    p.tube(np.stack([np.cos(t) * 0.0335, np.sin(t) * 0.0335, 0 * t - 0.0210], 1), 0.0026, 5, BRASS, ends=False)
    head(p, 0.0230)


def electric(p):
    """Discs of brass on a stem of light, sparks between them."""
    p.turned([(0.0, -0.0480), (0.0130, -0.0470), (0.0130, 0.0200), (0.0, 0.0210)], n=10, mat=LIGHT)
    for z, r in ((-0.0400, 0.0290), (-0.0235, 0.0370), (-0.0070, 0.0370), (0.0095, 0.0290)):
        p.turned([(0.0110, -0.0042), (r * 0.86, -0.0036), (r, -0.0012), (r, 0.0012), (r * 0.86, 0.0036), (0.0110, 0.0042)], (0, 0, z), 16, BRASS)
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        p.tube([(math.cos(a) * 0.0285, math.sin(a) * 0.0285, -0.0460), (math.cos(a) * 0.0285, math.sin(a) * 0.0285, 0.0160)], 0.0030, 6, IRON)
    p.turned([(0.0, -0.0580), (0.0080, -0.0570), (0.0190, -0.0490), (0.0190, -0.0460), (0.0110, -0.0440)], n=12, mat=IRON)
    p.turned([(0.0200, 0.0150), (0.0200, 0.0190), (0.0140, 0.0230)], n=12, mat=IRON)
    head(p, 0.0220)


def kinetic(p):
    """A weight of iron, a ring of light round each end of it."""
    eight = [(math.cos(a) * 0.0385, math.sin(a) * 0.0385) for a in np.arange(8) * math.pi / 4 + math.pi / 8]
    p.slab(eight, 0.0420, 0.0040, (0, 0, -0.0140), (math.pi / 2, 0, 0), IRON)
    for z in (-0.0385, 0.0105):
        p.turned([(0.0330, -0.0036), (0.0330, 0.0036)], (0, 0, z), 16, LIGHT)
    p.turned([(0.0, -0.0560), (0.0230, -0.0560), (0.0340, -0.0520), (0.0375, -0.0460), (0.0375, -0.0420), (0.0320, -0.0415)], n=16, mat=BRASS)
    p.turned([(0.0320, 0.0135), (0.0375, 0.0140), (0.0375, 0.0170), (0.0300, 0.0220), (0.0140, 0.0245)], n=16, mat=BRASS)
    for k in range(8):                                                                      # a stud on each side of it
        a = k * math.pi / 4
        d = np.array([math.cos(a), math.sin(a), 0])
        side = np.array([0, 0, 1.0])
        p.turned([(0.0085, 0), (0.0085, 0.0018), (0.0050, 0.0050), (0.0, 0.0058)], d * 0.0353 + (0, 0, -0.0140), 8, BRASS, np.stack([side, np.cross(d, side), d], 1))
    head(p, 0.0230)


ALL = {"reload": reload, "speed": speed, "damage": damage, "element": element, "jump": jump, "auto_aim": auto_aim, "health": health, "shield": shield,
       "blast": blast, "fire": fire, "ice": ice, "electric": electric, "kinetic": kinetic}


def part(name, seed=1):
    p = Piece(seed)
    ALL[name](p)
    return p


# ------------------------------------------------------------------------------------------------------------- a picture

def sheet(out, names=()):
    names = list(names) or list(ALL)
    kit.fresh()
    across = min(len(names), 5)
    rows = (len(names) + across - 1) // across
    for i, n in enumerate(names):
        p = part(n)
        kit.log(n, p.triangles(), "triangles")
        x, z = (i % across - (min(across, len(names) - i // across * across) - 1) / 2) * 0.165, ((rows - 1) / 2 - i // across) * 0.165
        p.make(n, made_of(COLOURS[n]), (x, 0, z), (0, 0, 0.42))
    back = Piece(1)
    back.add([(-3, 0.5, -3), (3, 0.5, -3), (3, 0.5, 3), (-3, 0.5, 3)], [(0, 1, 2, 3)])
    back.make("back", [kit.plain("back", (0.055, 0.055, 0.065), 0.8)])
    kit.sky((0.30, 0.33, 0.40), 1.0)
    kit.lamp((0.5, -0.9, 0.9), (1.0, 0.82, 0.62), 14, 0.25)
    kit.lamp((-0.9, -0.4, 0.3), (0.55, 0.70, 1.0), 7, 0.25)
    wide = across * 0.165 + 0.02
    kit.camera((0, -1.6, 0.10), (0, 0, 0), 2 * math.degrees(math.atan(wide / 2 / 1.6)))
    light, _ = kit.render(out, across * 300, int(across * 300 * (rows * 0.165 + 0.02) / wide), 48)
    kit.finish(light, out, 1.0, 0.06)


if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if not v.endswith((".jpg", ".png"))]
    sheet(next((v for v in sys.argv[1:] if v.endswith((".jpg", ".png"))), "items.jpg"), a)
