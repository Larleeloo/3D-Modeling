"""The looter-shooter's heavy guns in parts: the light machine gun and the rocket launcher, and the rocket. See guns_small.py."""
import math

import numpy as np

import kit
from gunsmith import *
from gunsmith import ALONG, BRASS, DARK, GLASS, IRON, LEATHER, LIGHT, STEEL, STRIP, WALNUT

# --------------------------------------------------------------------------------------------------- the light machine gun
# Broad and low, fed from a coffin: a belt of glass cartridges climbs out of the box under it, up its left side and in under the lid.
# Its hammer is an ox, whose horns reach out to both sides.

LZ = 0.058
LX = 0.1240                                                                                   # the middle of its box, of its belt too

# How the belt runs, from in the box up into the gun: (y, z), and how far apart its cartridges are along it.
BELT = [(0.0200, -0.0470), (0.0330, -0.0330), (0.0420, -0.0130), (0.0450, 0.0130), (0.0445, 0.0400), (0.0405, 0.0640), (0.0300, 0.0820), (0.0140, 0.0890)]
PITCH = 0.0128


def belt_at(s):
    """A place on the belt, ``s`` metres along it: y, z, and which way it runs there."""
    from scipy.interpolate import CubicSpline
    P = np.array(BELT)
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    c = CubicSpline(u, P)
    d = c(np.clip(s, 0, u[-1]), 1)
    return (*c(np.clip(s, 0, u[-1])), math.atan2(d[1], d[0])), u[-1]


def cartridge(seed=12):
    """One of its belt: glass with the light in it, in brass, and the clip that holds it to the next. Along x, its middle at the origin."""
    p = Piece(seed)
    p.turned([(0.0, -0.0290), (0.0050, -0.0290), (0.0054, -0.0282), (0.0044, -0.0262), (0.0052, -0.0248), (0.0052, -0.0060)], (0, 0, 0), 8, BRASS, ALONG)
    p.turned([(0.0044, -0.0062), (0.0042, 0.0090), (0.0026, 0.0220), (0.0, 0.0290)], (0, 0, 0), 7, LIGHT, ALONG)
    p.turned([(0.0056, 0.0012), (0.0056, 0.0052)], (0, 0, 0), 8, BRASS, ALONG)
    p.tube([(-0.0150, -0.0066, 0.0), (-0.0150, 0.0066, 0.0)], 0.0036, 6, STEEL)
    return p


def belt(p):
    """... all of it, where it runs."""
    c = cartridge()
    n = int(belt_at(0)[1] / PITCH)
    for i in range(n + 1):
        (y, z, a), _ = belt_at(i * PITCH)
        b = sum(len(v) for v in c.V)
        R = kit.rot(a, 0, 0)
        p.V.append(np.concatenate(c.V) @ R.T + [LX, y, z])
        p.N.append(np.concatenate(c.N) @ R.T)
        p.rim.append(np.zeros(b))
        p.F += [tuple(j + p.count for j in f) for f in c.F]
        p.count += b
        p.seed += c.seed; p.edge += c.edge; p.mat += c.mat; p.UV += c.UV


def light_works(p, m):
    ring, hammer = m["slides"], m["hammer"]
    # the lid the belt goes in under, hinged in front, a catch behind
    p.slab([(-0.0140, 0.0900), (0.1500, 0.0900), (0.1560, 0.0960), (0.1480, 0.1040), (0.0060, 0.1060), (-0.0100, 0.1010)], 0.0400, 0.0050, mat=IRON, steps=3)
    p.slab([(LX - 0.0340, 0.0800), (LX + 0.0340, 0.0800), (LX + 0.0340, 0.0970), (LX - 0.0340, 0.0970)], 0.0140, 0.0030, (0, 0.0220, 0), mat=IRON)
    p.slab([(LX - 0.0310, 0.0830), (LX + 0.0310, 0.0830), (LX + 0.0310, 0.0940), (LX - 0.0310, 0.0940)], 0.0010, 0.0003, (0, 0.0290, 0), mat=DARK)
    p.turned([(0.0052, -0.0225), (0.0060, -0.0215), (0.0060, 0.0215), (0.0052, 0.0225)], (0.1540, 0, 0.0940), 12, BRASS, (math.pi / 2, 0, 0))
    p.slab([(-0.0240, 0.0930), (-0.0100, 0.0930), (-0.0060, 0.1040), (-0.0160, 0.1060), (-0.0240, 0.1010)], 0.0180, 0.0020, mat=BRASS)
    for x in (0.0180, 0.0560):
        for s in (-1, 1):
            screw(p, x, s * 0.0200, 0.0980, s, 0.0030)
    rail(p, -0.0020, 0.1460, 0.1100, 0.1096, 0.0040, (0.012, 0.043, 0.074, 0.105, 0.136), 0.0115, (0.010, 0.074, 0.138))
    # the lever its bolt is pulled by, on the left behind the belt
    p.slab([(-0.020, 0.0685), (0.066, 0.0685), (0.068, 0.0712), (0.066, 0.0740), (-0.020, 0.0740), (-0.022, 0.0712)], 0.0536, 0.0002, mat=DARK)
    p.slab([(-0.025, 0.0664), (0.071, 0.0664), (0.073, 0.0712), (0.071, 0.0760), (-0.025, 0.0760), (-0.027, 0.0712)], 0.0528, 0.0002, mat=BRASS)
    ring.block((0.0170, 0.0060, 0.0044), (0.0540, 0.0262, 0.0712), 0.0010, mat=STEEL)
    ring.tube([(0.0560, 0.0270, 0.0712), (0.0560, 0.0350, 0.0712), (0.0530, 0.0420, 0.0720)], [0.0036, 0.0032, 0.0032], 9, STEEL)
    ring.turned([(0.0, -0.0085), (0.0050, -0.0068), (0.0076, -0.0020), (0.0076, 0.0020), (0.0050, 0.0068), (0.0, 0.0085)], (0.0520, 0.0460, 0.0730), 14, BRASS)
    # grip, guard, trigger
    hold(p, [(-0.048, 0.006, 0.0190, 0.0260, 3.0), (-0.061, -0.010, 0.0176, 0.0235, 2.6), (-0.072, -0.031, 0.0164, 0.0208, 2.3), (-0.081, -0.056, 0.0163, 0.0199, 2.2), (-0.090, -0.082, 0.0174, 0.0209, 2.2), (-0.100, -0.104, 0.0189, 0.0227, 2.3), (-0.1055, -0.115, 0.0194, 0.0233, 2.3)],
         (-0.1060, 0, -0.1155), (-0.50, 0, -0.87), 0.96, ((-0.0837, -0.060), 0.0165, 0.28, 0.95))
    guard(p, ((0.058, -0.022), (0.055, -0.037), (0.036, -0.053), (0.004, -0.056), (-0.024, -0.048), (-0.041, -0.032), (-0.062, -0.024), (-0.084, -0.032)), 0.0055, 0.0017)
    trigger(p, 0.002, -0.018, 0.028)
    # walnut under the jacket for the other hand
    p.loft(along(smooth([(0.190, 0.0360, 0.0200, 0.0120, 3.4), (0.204, 0.0345, 0.0245, 0.0150, 3.4), (0.290, 0.0340, 0.0240, 0.0150, 3.2), (0.368, 0.0350, 0.0230, 0.0140, 3.2), (0.382, 0.0365, 0.0190, 0.0110, 3.2)], 14), 20), WALNUT)
    for x in (0.2100, 0.3640):
        p.loft(along([(x - 0.0050, 0.0345, 0.0230, 0.0140, 3.3), (x - 0.0040, 0.0345, 0.0254, 0.0162, 3.3), (x + 0.0040, 0.0345, 0.0254, 0.0162, 3.3), (x + 0.0050, 0.0345, 0.0230, 0.0140, 3.3)], 20), BRASS)
    # the ox behind it
    hammer.tube([(-0.0580, 0, 0.0840), (-0.0720, 0, 0.0890), (-0.0780, 0, 0.0930)], [0.0074, 0.0062, 0.0052], 10, STEEL)
    beast(hammer, "ox", (-0.0750, 0, 0.0940), (0.10, 0, -math.pi / 2), 0.0098)
    skull_lights(hammer, (-0.0824, 0.0958), 0.0064, 0.0031)
    for s in (-1, 1):
        horn(hammer, [(-0.0720, s * 0.0065, 0.0985), (-0.0720, s * 0.0200, 0.0990), (-0.0750, s * 0.0330, 0.1000), (-0.0800, s * 0.0410, 0.1065), (-0.0815, s * 0.0425, 0.1140)], 0.0046, n=8, long=14)
        hammer.turned([(0.0052, -0.0020), (0.0058, -0.0012), (0.0058, 0.0012), (0.0052, 0.0020)], (-0.0720, s * 0.0135, 0.0988), 12, STEEL, (math.pi / 2, 0, 0))


def light_chapel(p, m):
    """Two tall windows with a round one over them, brass round about."""
    p.slab([(-0.085, 0.016), (-0.074, -0.012), (-0.052, -0.022), (0.156, -0.022), (0.174, -0.012), (0.188, 0.008), (0.188, 0.070), (0.174, 0.088), (0.130, 0.093), (-0.030, 0.093), (-0.066, 0.086), (-0.085, 0.062)], 0.0520, 0.0075, mat=IRON, steps=3)
    plate(p, [(-0.066, -0.0050), (-0.004, -0.0050), (0.002, 0.0010), (0.002, 0.0480), (-0.033, 0.0600), (-0.066, 0.0480), (-0.072, 0.0420), (-0.072, 0.0010)], 0.0260, ((-0.0660, 0.0010), (-0.0040, 0.0010), (-0.0660, 0.0430), (-0.0040, 0.0430)), (), 0.0028)
    windows(p, (-0.0460, -0.0240), 0.0050, 0.0170, 0.0150, 0.0130, 0.0270)
    rose(p, -0.0350, 0.0465, 0.0074, 0.0270, 6)
    plate(p, [(0.0180, -0.0150), (0.0640, -0.0150), (0.0720, -0.0080), (0.0640, -0.0010), (0.0180, -0.0010), (0.0100, -0.0080)], 0.0260, ((0.0180, -0.0080), (0.0640, -0.0080)), ((0.0320, -0.0080, 0.0056, 1), (0.0500, -0.0080, 0.0056, -1)), 0.0026)
    windows(p, (0.0230, 0.0440, 0.0650), 0.0100, 0.0270, 0.0150, 0.0140, 0.0260)
    for s in (-1, 1):
        for x, z in ((0.1740, 0.0200), (0.1740, 0.0640), (0.0820, -0.0130), (0.1580, -0.0130), (0.0860, 0.0480)):
            screw(p, x, s * 0.0260, z, s, 0.0044)
    slits(p, (0.1560, 0.1645), 0.0180, 0.0660, 0.0260, 0.0040, 0.0, LIGHT)
    light_works(p, m)


def light_quick(p, m):
    """Slots in the iron with fire behind them, like the front of a stove."""
    p.slab([(-0.082, 0.022), (-0.070, -0.008), (-0.048, -0.022), (0.156, -0.022), (0.178, -0.006), (0.196, 0.018), (0.196, 0.060), (0.176, 0.086), (0.130, 0.093), (-0.026, 0.093), (-0.060, 0.082), (-0.082, 0.058)], 0.0520, 0.0100, mat=IRON, steps=3)
    slits(p, np.arange(-0.0600, 0.072, 0.0148), 0.0060, 0.0560, 0.0260, 0.0066, 0.0095, LIGHT)
    for s in (-1, 1):
        for z in (0.0035, 0.0590):
            p.tube([(-0.0650 + (z > 0.03) * 0.010, s * 0.0261, z), (0.0800 + (z > 0.03) * 0.006, s * 0.0261, z)], 0.0016, 6, BRASS)
        for x, z in ((0.1800, 0.0180), (0.1800, 0.0600), (0.0860, -0.0120), (0.1600, -0.0120), (-0.0660, 0.0700)):
            screw(p, x, s * 0.0260, z, s, 0.0044)
    plate(p, [(-0.044, -0.0165), (0.0640, -0.0165), (0.0740, -0.0085), (0.0640, -0.0015), (-0.044, -0.0015), (-0.054, -0.0085)], 0.0260, ((-0.0450, -0.0088), (0.0650, -0.0088)), ((-0.0250, -0.0088, 0.0056, 1), (-0.0060, -0.0088, 0.0060, -1), (0.0130, -0.0088, 0.0060, 1), (0.0320, -0.0088, 0.0060, -1), (0.0500, -0.0088, 0.0056, 1)), 0.0028)
    rose(p, 0.1735, 0.0390, 0.0150, 0.0260, 8)
    light_works(p, m)


def handle(p):
    """What it is carried by: walnut between arms of brass, leaning out of the way of the eye."""
    for x in (0.2120, 0.3020):
        p.tube([(x, 0.0080, LZ + 0.0170), (x, 0.0170, LZ + 0.0340), (x, 0.0330, LZ + 0.0480)], [0.0044, 0.0038, 0.0044], 8, BRASS)
    t = np.linspace(0, 1, 19)
    p.turned(np.stack([0.0098 + 0.0016 * np.sin(t * math.pi) - 0.0010 * (0.5 + 0.5 * np.cos(t * 7 * 2 * math.pi)) ** 3, 0.2140 + 0.0860 * t], 1), (0, 0.0350, LZ + 0.0500), 12, WALNUT, ALONG)
    for x in (0.2120, 0.3020):
        p.turned([(0.0070, -0.0040), (0.0122, -0.0030), (0.0122, 0.0030), (0.0070, 0.0040)], (x, 0.0350, LZ + 0.0500), 16, BRASS, ALONG)


def light_barrel(p, end, rings, r=0.0125):
    from guns_small import jacket
    jacket(p, 0.1860, 0.4200, 0.0208, LZ, 8, 0.0215, 0.0058, 1.45, LIGHT)
    for x in (0.1960, 0.2560, 0.3170, 0.4150):
        band(p, x, 0.0234, 0.0110, LZ)
    p.turned([(r, 0.4180), (r * 0.94, end)], (0, 0, LZ), 24, IRON, ALONG)
    for x, q, w in rings:
        band(p, x, q, w, LZ)
    p.slab([(0.3820, LZ + 0.0180), (0.4080, LZ + 0.0180), (0.3995, 0.1100), (0.3905, 0.1100)], 0.0090, 0.0018, mat=IRON)
    p.slab([(0.3900, LZ + 0.0270), (0.4010, LZ + 0.0270), (0.3970, 0.1030), (0.3930, 0.1030)], 0.0096, 0.0002, mat=LIGHT)
    bead(p, 0.3950, 0.1190, 1.15)
    handle(p)


def light_short(p, m):
    light_barrel(p, 0.4800, ((0.4440, 0.0165, 0.010),))
    bell(p, 0.4700, 0.0124, LZ, 1.0, 1.55)


def light_long(p, m):
    """... with its two legs folded forward under it, and claws at its mouth."""
    light_barrel(p, 0.6000, ((0.4440, 0.0165, 0.010), (0.5200, 0.0150, 0.008)))
    prongs(p, 0.5960, 0.0150, LZ, 6, 0.0500)
    p.slab([(0.4290, 0.0330), (0.4530, 0.0330), (0.4550, 0.0420), (0.4490, 0.0560), (0.4330, 0.0560), (0.4270, 0.0420)], 0.0340, 0.0030, mat=IRON)
    for s in (-1, 1):
        p.tube([(0.4400, s * 0.0185, 0.0370), (0.5400, s * 0.0170, 0.0340), (0.6240, s * 0.0160, 0.0320)], [0.0048, 0.0040, 0.0034], 8, STEEL)
        p.turned([(0.0056, -0.0040), (0.0064, -0.0030), (0.0064, 0.0030), (0.0056, 0.0040)], (0.5420, s * 0.0170, 0.0340), 12, BRASS, (0, math.pi / 2, 0))
        p.turned([(0.0036, 0.0), (0.0086, 0.0010), (0.0090, 0.0040), (0.0060, 0.0065), (0.0, 0.0075)], (0.6230, s * 0.0160, 0.0320), 12, BRASS, ALONG)
        spool(p, 0.4400, 0.0370, 0.0245, 0.0060) if s > 0 else None


def coffin_box(p, foot, half, cross=True):
    """What the light machine gun is fed from: a coffin of iron bound in brass, a cross of light in its lid."""
    top, x, y = -0.0290, LX, 0.0040
    h = top - foot
    c = [(-0.62, 0.0), (0.62, 0.0), (1.0, -0.26), (0.60, -1.0), (-0.60, -1.0), (-1.0, -0.26)]
    w = 0.0430
    out = lambda k, d=0.0: [(x + a * w * k, top + b * h + (d if b < -0.9 else -d if b > -0.1 else 0)) for a, b in c]
    p.slab(out(1.0), 2 * half, 0.0040, (0, y, 0), mat=IRON, steps=2)
    for s in (-1, 1):
        ring = out(0.93, 0.0030)
        ring = ring + ring[:2]
        p.tube([(a, y + s * (half + 0.0002), b) for a, b in ring[:-1]], 0.0021, 6, BRASS, ends=False)
        if cross:
            z = top - h * 0.36
            for q, r in (((0.0052, h * 0.34), -h * 0.10), ((w * 0.52, 0.0052), 0.0)):
                p.slab([(x - q[0], z + r - q[1]), (x + q[0], z + r - q[1]), (x + q[0], z + r + q[1]), (x - q[0], z + r + q[1])], 0.0012, 0.0003, (0, y + s * (half + 0.0002), 0), mat=LIGHT)
            e = 0.0052
            up, low, wide = z - h * 0.10 + h * 0.34, z - h * 0.10 - h * 0.34, w * 0.52
            edge = [(x - e, up), (x + e, up), (x + e, z + e), (x + wide, z + e), (x + wide, z - e), (x + e, z - e), (x + e, low), (x - e, low), (x - e, z - e), (x - wide, z - e), (x - wide, z + e), (x - e, z + e)]
            for i in range(12):
                a, b = edge[i], edge[(i + 1) % 12]
                p.tube([(a[0], y + s * (half + 0.0010), a[1]), (b[0], y + s * (half + 0.0010), b[1])], 0.0011, 4, BRASS, ends=False)
        for a, b in ((-0.52, -0.075), (0.52, -0.075), (0.76, -0.27), (-0.76, -0.27), (0.46, -0.92), (-0.46, -0.92)):
            p.turned([(0.0026, 0.0), (0.0018, 0.0012)], (x + a * w, y + s * half, top + b * h), 7, BRASS, (-s * math.pi / 2, 0, 0))
    p.slab([(x - w * 0.72, top + 0.0070), (x + w * 0.72, top + 0.0070), (x + w * 0.76, top + 0.0020), (x + w * 0.70, top - 0.0040), (x - w * 0.70, top - 0.0040), (x - w * 0.76, top + 0.0020)], 2 * half + 0.0050, 0.0022, (0, y, 0), mat=BRASS)
    p.block((0.0360, 0.0180, 0.0260), (x, 0, -0.0170), 0.0030, mat=STEEL)
    p.slab([(x - w * 0.64, foot + 0.0050), (x + w * 0.64, foot + 0.0050), (x + w * 0.62, foot - 0.0020), (x - w * 0.62, foot - 0.0020)], 2 * half + 0.0040, 0.0018, (0, y, 0), mat=BRASS)


def light_stock_solid(p, m):
    """Walnut, broad at the shoulder, a spine of iron let into it."""
    p.loft(along(smooth([(-0.078, 0.0440, 0.0220, 0.0270, 3.4), (-0.115, 0.0440, 0.0200, 0.0225, 3.0), (-0.165, 0.0400, 0.0200, 0.0260, 2.8), (-0.235, 0.0300, 0.0215, 0.0400, 2.8), (-0.310, 0.0180, 0.0230, 0.0560, 3.0)], 18), 20), WALNUT)
    butt(p, -0.3080, 0.0180, 0.0232, 0.0560)
    p.loft(along([(-0.0820, 0.0440, 0.0232, 0.0280, 3.4), (-0.0835, 0.0440, 0.0248, 0.0298, 3.4), (-0.0975, 0.0440, 0.0244, 0.0286, 3.4), (-0.0990, 0.0440, 0.0224, 0.0262, 3.4)], 20), BRASS)
    coffins(p, (-0.2600, 0.0230), 0.0218, math.pi / 2 - 0.20, 2.1)
    p.slab([(-0.105, 0.0660), (-0.180, 0.0670), (-0.306, 0.0730), (-0.306, 0.0775), (-0.180, 0.0715), (-0.105, 0.0705)], 0.0110, 0.0018, mat=IRON)


def light_stock_open(p, m):
    """Iron bent round, leather laced over it."""
    p.block((0.0180, 0.0440, 0.0520), (-0.0850, 0, 0.0420), 0.0035, mat=IRON)
    tracery(p, -0.082, -0.300, lambda x: 0.0640 + (x + 0.082) * -0.03, lambda x: 0.0220 + (x + 0.082) * 0.25, ((-0.098, -0.146), (-0.146, -0.208), (-0.208, -0.294)), 0.0060, 0.0030)
    p.loft(along([(-0.2960, 0.0190, 0.0170, 0.0560, 3.0), (-0.2985, 0.0190, 0.0200, 0.0590, 3.0), (-0.3110, 0.0180, 0.0206, 0.0596, 3.0), (-0.3160, 0.0175, 0.0170, 0.0560, 3.0)], 20), WALNUT)
    p.loft(along(smooth([(-0.150, 0.0660, 0.0110, 0.0070, 2.6), (-0.165, 0.0670, 0.0150, 0.0115, 2.8), (-0.215, 0.0685, 0.0155, 0.0120, 2.8), (-0.262, 0.0695, 0.0150, 0.0115, 2.8), (-0.276, 0.0700, 0.0110, 0.0070, 2.6)], 12), 16), LEATHER)


LMG = {
    "frame": (light_chapel, light_quick),
    "barrel": (light_short, light_long),
    "stock": (light_stock_solid, light_stock_open),
    "magazine": (lambda p, m: coffin_box(p, -0.1250, 0.0330), lambda p, m: coffin_box(p, -0.1480, 0.0400)),
    "sights": (lambda p, m: notch(p, -0.0060, 0.1172, 0.0050, 0.0120), lambda p, m: monocle(p, -0.0060, 0.1200, 0.1085, 0.0112))}


# ------------------------------------------------------------------------------------------------------ the rocket launcher
# An organ pipe carried on the shoulder. What it fires is a skull with a tail of fire; the longest of them has a dragon's head.

RZ, RR = 0.0950, 0.0450                                                                       # the height of its tube over the hand, and how wide it is
MOUTH = 0.3800                                                                                # where a rocket sits in it


def wrapped(p, x, z, r, side, wide, foot, up, rise, mat=LIGHT, fine=True):
    """A pointed window laid round a tube: ``foot`` and ``up``: heights along the round of it from its side."""
    t = np.linspace(0, 1, 6)
    h = np.concatenate([[0, up / 2], up + rise * (1 - (1 - t) ** 1.5)])
    w = np.concatenate([[wide / 2, wide / 2], wide / 2 * (1 - (1 - (1 - t) ** 1.5) ** 1.7) ** 0.62 * (t < 1)])
    a = (foot + h) / r
    at = lambda R, dx: np.stack([x + dx, side * np.cos(a) * R, z + np.sin(a) * R], 1)
    N = np.stack([0 * a, side * np.cos(a), np.sin(a)], 1)
    k = len(h)
    p.add(np.concatenate([at(r + 0.0004, -w), at(r + 0.0004, w)]), [(i, i + k, i + k + 1, i + 1)[::-side] for i in range(k - 1)], mat, N=np.concatenate([N, N]))
    p.tube(np.concatenate([at(r + 0.0006, -w), at(r + 0.0006, w)[-2::-1], at(r + 0.0006, -w)[:1]]), wide * 0.080, 4, BRASS, ends=False)
    if fine:
        e = wide * 0.040
        p.add(np.concatenate([at(r + 0.0011, 0 * w - e), at(r + 0.0011, 0 * w + e)]), [(i, i + k, i + k + 1, i + 1)[::-side] for i in range(k - 1)], BRASS, N=np.concatenate([N, N]))
        c = [(foot + up - e) / r, (foot + up + e) / r]
        V = [(x + d, side * math.cos(i) * (r + 0.0012), z + math.sin(i) * (r + 0.0012)) for d, i in ((-wide / 2, c[0]), (wide / 2, c[0]), (wide / 2, c[1]), (-wide / 2, c[1]))]
        p.add(V, [(0, 1, 2, 3)[::-side]], BRASS, N=np.tile([0.0, side * math.cos(c[0]), math.sin(c[0])], (4, 1)))


def rocket_works(p, m):
    hammer = m["hammer"]
    # the tube from end to end: open at the back, where the fire goes out
    p.turned([(RR, -0.3300), (RR, 0.3800)], (0, 0, RZ), 30, IRON, ALONG)
    p.turned([(RR * 0.98, -0.3280), (RR * 1.07, -0.3320), (RR * 1.10, -0.3400), (RR * 1.02, -0.3480), (RR * 1.06, -0.3700), (RR * 1.24, -0.4060), (RR * 1.52, -0.4320), (RR * 1.62, -0.4380), (RR * 1.58, -0.4430), (RR * 1.40, -0.4400), (RR * 1.10, -0.4180), (RR * 0.86, -0.3800), (RR * 0.80, -0.3400)][::-1], (0, 0, RZ), 24, BRASS, ALONG)
    p.turned([(RR * 0.86, -0.3850), (RR * 0.86, -0.3700), (0.0, -0.3700)], (0, 0, RZ), 24, DARK, ALONG)
    for i in range(6):                                                                        # (what goes round the fire at the back)
        a = 2 * math.pi * i / 6 + 0.2
        c, s = math.cos(a), math.sin(a)
        p.tube([(x, c * RR * r, RZ + s * RR * r) for x, r in ((-0.3390, 1.12), (-0.3490, 1.06), (-0.3700, 1.09), (-0.3890, 1.17), (-0.4060, 1.27), (-0.4200, 1.40), (-0.4310, 1.54), (-0.4390, 1.66))], 0.0034, 5, IRON)
    for x, w in ((-0.2900, 0.0140), (-0.0720, 0.0120), (0.1120, 0.0120), (0.3560, 0.0140)):
        band(p, x, RR * 1.08, w, RZ, 26)
    # the box under it, the grip, the guard, the trigger
    p.slab([(-0.0700, 0.0620), (-0.0660, 0.0180), (-0.0500, 0.0040), (0.0580, 0.0040), (0.0780, 0.0180), (0.0860, 0.0620)], 0.0400, 0.0055, mat=IRON, steps=3)
    plate(p, [(-0.0440, 0.0120), (0.0500, 0.0120), (0.0580, 0.0200), (0.0580, 0.0320), (0.0500, 0.0400), (-0.0440, 0.0400), (-0.0520, 0.0320), (-0.0520, 0.0200)], 0.0200, ((-0.0450, 0.0260), (0.0510, 0.0260)),
          ((-0.0260, 0.0260, 0.0086, 1), (0.0030, 0.0260, 0.0104, -1), (0.0320, 0.0260, 0.0086, 1)), 0.0032)
    hold(p, [(-0.024, 0.014, 0.0175, 0.0245, 3.0), (-0.036, -0.002, 0.0166, 0.0225, 2.6), (-0.047, -0.024, 0.0157, 0.0202, 2.3), (-0.056, -0.050, 0.0157, 0.0194, 2.2), (-0.065, -0.076, 0.0168, 0.0204, 2.2), (-0.075, -0.097, 0.0182, 0.0221, 2.3), (-0.0805, -0.108, 0.0187, 0.0227, 2.3)],
         (-0.0810, 0, -0.1085), (-0.50, 0, -0.87), 0.92, ((-0.0587, -0.054), 0.0159, 0.28, 0.9))
    guard(p, ((0.066, 0.006), (0.063, -0.010), (0.046, -0.027), (0.018, -0.031), (-0.006, -0.024), (-0.020, -0.010), (-0.038, -0.002), (-0.060, -0.012)), 0.0052, 0.0016)
    trigger(p, 0.022, 0.006, 0.027)
    # the grip in front
    p.slab([(0.1500, 0.0580), (0.1560, 0.0420), (0.1700, 0.0360), (0.1980, 0.0360), (0.2120, 0.0420), (0.2180, 0.0580)], 0.0340, 0.0040, mat=BRASS)
    t = np.linspace(0, 1, 28)
    r = 0.0150 + 0.0022 * np.sin(t * math.pi * 0.9 + 0.35) - 0.0012 * (0.5 + 0.5 * np.cos(t * 9 * 2 * math.pi)) ** 3 * ((t > 0.12) & (t < 0.86))
    p.turned(np.stack([r, -t * 0.0820], 1)[::-1], (0.1840, 0, 0.0340), 14, WALNUT, (0, 0.10, 0), squash=(1.12, 1.0))
    p.turned([(0.0, -0.0160), (0.0045, -0.0155), (0.0058, -0.0125), (0.0040, -0.0098), (0.0130, -0.0072), (0.0184, -0.0020), (0.0184, 0.0010), (0.0160, 0.0025)], (0.1757, 0, -0.0480), 20, BRASS, (0, 0.10, 0), squash=(1.12, 1.0))
    # the hammer on its left: a dragon
    p.turned([(0.0120, 0.0), (0.0120, 0.0060), (0.0095, 0.0080), (0.0095, 0.0110)], (-0.0300, RR * 0.97 * math.cos(0.45), RZ + RR * 0.97 * math.sin(0.45)), 14, BRASS, (0.45 - math.pi / 2, 0, 0))
    y, z = (RR + 0.0125) * math.cos(0.45), RZ + (RR + 0.0125) * math.sin(0.45)
    hammer.tube([(-0.0300, y, z), (-0.0440, y + 0.0020, z + 0.0070), (-0.0500, y + 0.0020, z + 0.0130)], [0.0072, 0.0060, 0.0050], 10, STEEL)
    beast(hammer, "dragon", (-0.0480, y + 0.0020, z + 0.0170), (0.10, 0, -math.pi / 2), 0.0110)
    for s in (-1, 1):
        ball(hammer, (-0.0560, y + 0.0020 + s * 0.0070, z + 0.0190), 0.0034, STRIP)
        horn(hammer, [(-0.0440, y + 0.0020 + s * 0.0060, z + 0.0240), (-0.0370, y + 0.0020 + s * 0.0100, z + 0.0300), (-0.0260, y + 0.0020 + s * 0.0125, z + 0.0310)], 0.0040, n=7, long=9)


def rocket_nave(p, m):
    """Windows down both of its sides, as down the side of a church."""
    for side in (-1, 1):
        for x in (-0.2450, -0.2150, -0.1850, -0.1550, -0.1250, 0.0030, 0.0330, 0.0630):
            wrapped(p, x, RZ, RR, side, 0.0190, -0.0150, 0.0220, 0.0170, fine=side > 0)
    for i, x in enumerate((0.1400, 0.3280)):
        band(p, x, RR * 1.05, 0.0060, RZ, 26)
    for side in (-1, 1):
        for x in (0.1700, 0.2060, 0.2420, 0.2780):
            wrapped(p, x + 0.0100, RZ, RR, side, 0.0240, -0.0170, 0.0250, 0.0210, fine=side > 0)
    rocket_works(p, m)


def rocket_quick(p, m):
    """Glass tubes of light laid along it, brass between."""
    for side, up in ((1, 0.10), (1, 0.62), (-1, 0.30)):
        y, z = side * (RR + 0.0070) * math.cos(up), RZ + (RR + 0.0070) * math.sin(up)
        if side < 0 or up < 0.5:
            tube_of_light(p, -0.2560, -0.0940, y, z, 0.0070, 12, 12, 16)
        tube_of_light(p, 0.1400, 0.3320, y, z, 0.0070, 12, 12, 16)
    for side in (-1, 1):
        for x in (0.0050, 0.0350, 0.0650):
            wrapped(p, x, RZ, RR, side, 0.0190, -0.0150, 0.0220, 0.0170, fine=side > 0)
    rocket_works(p, m)


def mouth(p, x, r=RR):
    """The dark inside, back from a rim at x."""
    p.turned([(r * 0.90, 0.0), (r * 0.90, 0.10), (0.0, 0.10)], (x - 0.140, 0, RZ), 26, DARK, ALONG)
    p.turned([(r * 0.905, x), (r * 0.905, x - 0.140)], (0, 0, RZ), 26, DARK, ALONG)


def rocket_bell(p, m):
    p.turned([(RR * 1.02, 0.3700), (RR * 1.06, 0.3780), (RR * 1.02, 0.3860), (RR * 1.06, 0.4040), (RR * 1.22, 0.4300), (RR * 1.50, 0.4500), (RR * 1.60, 0.4550), (RR * 1.56, 0.4610), (RR * 1.34, 0.4580), (RR * 1.06, 0.4360), (RR * 0.90, 0.4100)], (0, 0, RZ), 30, BRASS, ALONG)
    mouth(p, 0.4120)


def pipe(p, x0, x1, y, z, r, turn):
    """An organ pipe along the tube: its foot at x0, its lip a little way on, open at the end."""
    p.turned([(0.0022, x0), (0.0030, x0 + 0.0040), (r, x0 + 0.0220), (r, x1), (r * 1.10, x1 + 0.0012), (r * 1.10, x1 + 0.0040), (r * 0.84, x1 + 0.0040), (r * 0.80, x1 + 0.0010)], (0, y, z), 10, BRASS, ALONG)
    p.turned([(r * 0.82, x1 - 0.0100), (r * 0.82, x1 + 0.0024), (0.0, x1 + 0.0024)], (0, y, z), 10, DARK, ALONG)
    c, s = math.cos(turn), math.sin(turn)
    for d, w, mat in ((0.0002, 0.62, DARK), (0.0006, 0.40, LIGHT)):
        q = [(x0 + 0.0290, -r * w), (x0 + 0.0400 + 0.0040 * w, -r * w * 0.8), (x0 + 0.0400 + 0.0060 * w, 0.0), (x0 + 0.0400 + 0.0040 * w, r * w * 0.8), (x0 + 0.0290, r * w)]
        V = [(a, y + c * math.sqrt(max(0, (r + d) ** 2 - b * b)) - s * b, z + s * math.sqrt(max(0, (r + d) ** 2 - b * b)) + c * b) for a, b in q]
        p.add(V, [(4, 3, 2, 1, 0)], mat, N=np.tile([0.0, c, s], (5, 1)))


def rocket_organ(p, m):
    """Organ pipes all round its mouth, one longer than the next."""
    p.turned([(RR, 0.3700), (RR, 0.4680), (RR * 1.06, 0.4690), (RR * 1.08, 0.4740), (RR * 1.02, 0.4780), (RR * 0.92, 0.4780), (RR * 0.90, 0.4740)], (0, 0, RZ), 30, IRON, ALONG)
    mouth(p, 0.4750)
    n = 12
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n + math.pi / 2
        k = abs(((i + 0.5) / n * 2) % 2 - 1)                                                  # (the longest on top)
        r = 0.0078 + 0.0014 * k                                                               # (each a little thicker than the shorter one)
        pipe(p, 0.3500, 0.4560 + 0.0620 * k, math.cos(a) * (RR + r + 0.0006), RZ + math.sin(a) * (RR + r + 0.0006), r, a)
    for x in (0.3860, 0.4420):
        p.turned([(RR * 1.32, -0.0040), (RR * 1.40, -0.0034), (RR * 1.40, 0.0034), (RR * 1.32, 0.0040), (RR * 1.04, 0.0036), (RR * 1.04, -0.0036), (RR * 1.32, -0.0040)][:-1], (x, 0, RZ), 30, IRON, ALONG)


def dragon_shape(P):
    """The head of a dragon round a tube that comes out between its jaws: it looks toward x, the tube's middle along x with a radius of 1."""
    Q = np.stack([P[:, 0], np.abs(P[:, 1]), P[:, 2]], 1)
    d = join(d_limb(Q, (-1.2, 0.0, 0.35), (0.6, 0.0, 0.55), 1.20, 1.10), d_limb(Q, (0.6, 0.0, 0.95), (3.3, 0.0, 1.10), 0.72, 0.40), 0.40)                                   # its neck and head, its snout
    d = join(d, d_ball(Q, (3.25, 0.0, 1.22), (0.52, 0.52, 0.36)), 0.20)
    d = join(d, d_limb(Q, (1.0, 0.62, 0.72), (3.2, 0.40, 0.86), 0.30, 0.20), 0.15)                                                                                         # its lips
    d = join(d, d_limb(Q, (0.10, 0.62, 1.38), (1.50, 0.52, 1.60), 0.26, 0.20), 0.20)                                                                                      # brows
    d = join(d, d_limb(Q, (-0.7, 1.06, 0.10), (0.7, 1.02, 0.18), 0.30, 0.26), 0.25)                                                                                       # cheeks
    jaw = join(d_limb(Q, (-0.8, 0.86, -0.70), (2.7, 0.30, -1.38), 0.34, 0.22), d_limb(Q, (0.2, 0.0, -1.30), (2.75, 0.0, -1.52), 0.34, 0.24), 0.30)
    d = join(d, jaw, 0.22)
    d = cut(d, d_ball(Q, (0.92, 0.80, 1.22), (0.40, 0.30, 0.24)), 0.08)                                                                                                   # eyes
    d = cut(d, d_ball(Q, (3.50, 0.26, 1.42), (0.22, 0.12, 0.10)), 0.06)                                                                                                   # nostrils
    for i in range(3):                                                                                                                                                       # folds behind the cheeks
        d = cut(d, d_limb(Q, (-0.35 - i * 0.42, 1.30, 0.70), (-0.20 - i * 0.42, 1.36, -0.40), 0.07, 0.05), 0.06)
    d = cut(d, np.maximum(np.hypot(Q[:, 1], Q[:, 2]) - 1.0, -(Q[:, 0] + 3)), 0.03)
    for x, y, z, l in ((3.35, 0.30, 0.98, 0.55), (2.80, 0.46, 0.84, 0.36), (2.30, 0.52, 0.78, 0.42), (1.80, 0.58, 0.74, 0.34)):                                         # teeth above
        d = np.minimum(d, d_limb(Q, (x, y, z), (x - 0.05, y + 0.02, z - l), 0.12, 0.015))
    for x, y, z, l in ((2.72, 0.26, -1.36, 0.52), (2.25, 0.42, -1.26, 0.34), (1.75, 0.54, -1.14, 0.38), (1.25, 0.66, -1.02, 0.30)):                                     # and below
        d = np.minimum(d, d_limb(Q, (x, y, z), (x - 0.03, y, z + l), 0.11, 0.015))
    return d


def rocket_dragon(p, m):
    """A dragon's head at its mouth: what it fires comes out between the jaws."""
    p.turned([(RR, 0.3700), (RR, 0.4300)], (0, 0, RZ), 30, IRON, ALONG)
    V, F = graves.kept(("dragon mouth", 2800), lambda: kit.carve(dragon_shape, (-2.7, -1.75, -2.1), (4.0, 1.75, 2.2), 0.055, 2800))
    p.add(V, F, BRASS, (0.4420, 0, RZ), None, RR * 0.98)
    mouth(p, 0.4600, RR * 1.02)
    for s in (-1, 1):
        ball(p, (0.4420 + 0.92 * RR, s * 0.75 * RR, RZ + 1.20 * RR), 0.0074, STRIP)
        horn(p, [(0.4500, s * 0.0260, RZ + 0.0700), (0.4200, s * 0.0380, RZ + 0.0860), (0.3780, s * 0.0470, RZ + 0.0900), (0.3360, s * 0.0480, RZ + 0.0840)], 0.0092, IRON, 7, 6, 16)
        horn(p, [(0.4200, s * 0.0480, RZ + 0.0300), (0.3960, s * 0.0600, RZ + 0.0360), (0.3680, s * 0.0660, RZ + 0.0360)], 0.0062, IRON, 6, 0, 7)
        horn(p, [(0.4160, s * 0.0470, RZ - 0.0140), (0.3920, s * 0.0580, RZ - 0.0180), (0.3680, s * 0.0620, RZ - 0.0240)], 0.0052, IRON, 6, 0, 7)
    band(p, 0.3860, RR * 1.12, 0.0120, RZ, 26)


def rocket(seed=13):
    """What it fires: a brass skull with light in its eyes on a body of iron and glass, four fins behind. Along x, its middle at the origin."""
    p = Piece(seed)
    r = 0.0330
    p.turned([(r * 0.45, -0.1500), (r * 0.62, -0.1480), (r * 0.62, -0.1420), (r * 0.44, -0.1330), (r * 0.70, -0.1180), (r, -0.0950), (r, 0.0400), (r * 0.90, 0.0460)], (0, 0, 0), 22, IRON, ALONG)
    p.turned([(r * 0.44, -0.1496), (r * 0.36, -0.1400), (0.0, -0.1400)][::-1], (0, 0, 0), 14, LIGHT, ALONG)
    for x, w in ((-0.0900, 0.0080), (-0.0340, 0.0070), (0.0340, 0.0080)):
        band(p, x, r * 1.07, w, 0.0, 22)
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        c, s = math.cos(a), math.sin(a)
        R = np.stack([[1, 0, 0], [0, s, -c], [0, c, s]], 1)                                   # x along, y round, z out
        for x0, x1 in ((-0.0800, -0.0440), (-0.0230, 0.0240)):
            q = np.array([(x0, -0.0068), (x1, -0.0068), (x1 + 0.0040, 0.0), (x1, 0.0068), (x0, 0.0068), (x0 - 0.0040, 0.0)])
            up = np.sqrt((r + 0.0006) ** 2 - q[:, 1] ** 2)
            p.add(np.stack([q[:, 0], q[:, 1], up], 1), [(0, 1, 2, 3, 4, 5)], LIGHT, (0, 0, 0), R, N=np.tile([0.0, 0.0, 1.0], (6, 1)))
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        c, s = math.cos(a), math.sin(a)
        R = np.stack([[1, 0, 0], [0, s, -c], [0, c, s]], 1)
        V, F, N, E = kit.slab([(-0.1500, 0.0180), (-0.0960, 0.0300), (-0.0860, 0.0320), (-0.1120, 0.0400), (-0.1580, 0.0430), (-0.1500, 0.0300)], 0.0028, 0.0010)
        p.add(V, F, BRASS, (0, 0, 0), R, N=N, edge=E)
    graves.skull(p, (0.0640, 0, 0.0020), (0.0, 0, math.pi / 2), 0.400, BRASS, faces=1100, jaw=True)
    for s in (-1, 1):
        ball(p, (0.0900, s * 0.0118, 0.0015), 0.0076, LIGHT)
    return p


def rack(p, m):
    """Where a second rocket waits: a cage of brass on the tube's left."""
    a = -0.62
    y, z = (RR + 0.0400) * math.cos(a), RZ + (RR + 0.0400) * math.sin(a)
    for x in (-0.2280, -0.1180):
        t = np.linspace(a + math.pi * 0.80 - math.pi, a + math.pi * 1.20, 17)
        p.tube(np.stack([np.full(17, x), y + np.cos(t) * 0.0370, z + np.sin(t) * 0.0370], 1), 0.0034, 7, BRASS, ends=True)
        p.tube([(x, (RR - 0.002) * math.cos(a), RZ + (RR - 0.002) * math.sin(a)), (x, y - 0.0350 * math.cos(a), z - 0.0350 * math.sin(a))], 0.0060, 8, IRON)
    for k in (-1.1, 0.0, 1.1):
        c, s = math.cos(a + k), math.sin(a + k)
        p.tube([(-0.2420, y + c * 0.0370, z + s * 0.0370), (-0.1040, y + c * 0.0370, z + s * 0.0370)], 0.0024, 6, BRASS)


def rack_place():
    a = -0.62
    return (-0.1650, (RR + 0.0400) * math.cos(a), RZ + (RR + 0.0400) * math.sin(a))


def rocket_plain(p, m):
    """No room for a second: a shield of brass where it would be."""
    a = -0.10
    y, z = (RR + 0.0010) * math.cos(a), RZ + (RR + 0.0010) * math.sin(a)
    p.turned([(0.0165, 0.0), (0.0175, 0.0012), (0.0175, 0.0030), (0.0140, 0.0042), (0.0130, 0.0036), (0.0, 0.0036)], (-0.0900, y - 0.002, z), 22, BRASS, (a - math.pi / 2, 0, 0))
    graves.skull(p, (-0.0900, y + 0.0040, z - 0.0010), (0.0, 0, math.pi), 0.125, BRASS, faces=700, jaw=False)


def rocket_saddle(p, m):
    """A saddle of walnut with leather over it for the shoulder."""
    p.loft(along(smooth([(-0.1240, 0.0400, 0.0240, 0.0120, 3.2), (-0.1400, 0.0380, 0.0310, 0.0170, 3.2), (-0.2100, 0.0420, 0.0330, 0.0140, 3.2), (-0.2700, 0.0370, 0.0310, 0.0180, 3.2), (-0.2860, 0.0380, 0.0240, 0.0130, 3.2)], 14), 20), WALNUT)
    p.loft(along(smooth([(-0.1420, 0.0260, 0.0240, 0.0060, 2.8), (-0.1540, 0.0250, 0.0320, 0.0090, 2.8), (-0.2100, 0.0310, 0.0340, 0.0090, 2.8), (-0.2580, 0.0230, 0.0320, 0.0100, 2.8), (-0.2700, 0.0240, 0.0240, 0.0060, 2.8)], 14), 18), LEATHER)
    for x in (-0.1360, -0.2760):
        t = np.linspace(-math.pi * 0.96, -math.pi * 0.04, 13)
        p.tube(np.stack([np.full(13, x), np.cos(t) * (RR + 0.0030), RZ + np.sin(t) * (RR + 0.0030)], 1), 0.0046, 6, BRASS)


def rocket_yoke(p, m):
    """A yoke of iron, a strap of leather between its ends."""
    for x in (-0.1360, -0.2760):
        p.tube([(x, 0, RZ - RR + 0.004), (x, 0, 0.0300)], 0.0062, 9, IRON)
        ball(p, (x, 0, 0.0290), 0.0086, BRASS)
        band(p, x, RR * 1.06, 0.0100, RZ, 26)
    t = np.linspace(0, 1, 13)
    p.loft(along(np.stack([-0.1300 - 0.1520 * t, 0.0290 + 0.0130 * np.sin(t * math.pi), 0.0230 + 0.0040 * np.sin(t * math.pi), np.full(13, 0.0050)], 1), 18, 3.0), LEATHER)


def rocket_rings(p, m):
    """Two rings of brass on an arm at its left, to bring over each other."""
    for x, r in ((-0.0200, 0.0120), (0.1300, 0.0085)):
        a = 0.62
        p.tube([(x, RR * 0.96 * math.cos(a), RZ + RR * 0.96 * math.sin(a)), (x, SIGHT_Y, RZ + 0.0440), (x, SIGHT_Y, SIGHT_Z - r)], [0.0046, 0.0038, 0.0032], 8, BRASS)
        t = np.linspace(0, 2 * math.pi, 23)
        p.tube(np.stack([np.full(23, x), SIGHT_Y + np.cos(t) * r, SIGHT_Z + np.sin(t) * r], 1), 0.0016, 6, BRASS, ends=False)
    p.turned([(0.0, 0.0), (0.0017, 0.0012), (0.0017, 0.0024), (0.0, 0.0036)], (0.1300, SIGHT_Y, SIGHT_Z - 0.0018), 10, STRIP)
    p.tube([(0.1300, SIGHT_Y, SIGHT_Z - 0.0085), (0.1300, SIGHT_Y, SIGHT_Z - 0.0016)], 0.0008, 5, BRASS)
    for a in (0, math.pi / 2, math.pi, -math.pi / 2):
        p.turned([(0.0016, 0.0), (0.0, 0.0012)], (-0.0216, SIGHT_Y + math.cos(a) * 0.0120, SIGHT_Z + math.sin(a) * 0.0120), 6, STRIP, (0, -math.pi / 2, 0))


SIGHT_Y, SIGHT_Z = 0.0560, 0.1660


def rocket_pane(p, m):
    """A pane of glass in a frame like a church window, its cross in light."""
    a = 0.62
    for x in (0.0400, 0.0700):
        p.tube([(x, RR * 0.96 * math.cos(a), RZ + RR * 0.96 * math.sin(a)), (x, SIGHT_Y, RZ + 0.0460)], [0.0046, 0.0040], 8, BRASS)
    p.block((0.0480, 0.0090, 0.0060), (0.0550, SIGHT_Y, RZ + 0.0480), 0.0012, mat=IRON)
    w, up, rise = 0.0340, 0.0170, 0.0240
    q = [(b - w / 2, 0.0 + up + c) for b, c in kit.pointed(w, rise, 9)]
    rim = [(-w / 2, 0.0), *q, (w / 2, 0.0), (-w / 2, 0.0)]
    z0 = SIGHT_Z - 0.0170
    p.tube([(0.0550, SIGHT_Y + b, z0 + c) for b, c in rim], 0.0020, 6, BRASS)
    p.slab([(b, c) for b, c in [(-w / 2, 0.0), (w / 2, 0.0), *q[::-1]]], 0.0014, 0.0003, (0.0550, SIGHT_Y, z0), (0, 0, math.pi / 2), GLASS)
    p.tube([(0.0550, SIGHT_Y, z0 + 0.0030), (0.0550, SIGHT_Y, z0 + 0.0360)], 0.00045, 4, STRIP, ends=False)
    p.tube([(0.0550, SIGHT_Y - w * 0.42, SIGHT_Z), (0.0550, SIGHT_Y + w * 0.42, SIGHT_Z)], 0.00045, 4, STRIP, ends=False)


ROCKET_LAUNCHER = {
    "frame": (rocket_nave, rocket_quick),
    "barrel": (rocket_bell, rocket_organ, rocket_dragon),
    "stock": (rocket_saddle, rocket_yoke),
    "magazine": (rocket_plain, rack),
    "sights": (rocket_rings, rocket_pane)}
