"""The looter-shooter's guns: the shotgun of the target pictures, the pistol, and what the other five will share with them.

Every gun is a tomb-maker's machine: black iron, brass and walnut, with glass that holds the gun's own light. The light's
colour is the gun's red, green and blue, so a glance tells what it is good at. x is forward, z up, y to the left; metres.

A gun is one Piece, or several (``apart``): what of it moves as it shoots and is loaded is a piece of its own, in the gun's own
place, so that the game can push it back or turn it about where it hangs (HELD says where that is, and where hands go).

  guns.py [out.jpg] [pistol|shotgun]     a sheet of it from the side, from above and as the player sees it
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves
import kit
from kit import Piece, cut, d_ball, d_limb, join

IRON, BRASS, WALNUT, GLASS, LIGHT, STEEL, LEATHER, DARK, STRIP = range(9)
ALONG = (0, math.pi / 2, 0)                                    # turns a lathe's axis from z to x


def linear(rgb):
    """0..255 as the screen shows it, to light."""
    return tuple((c / 255 / 12.92) if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb)


def materials(rgb, name="gun"):
    c = linear(rgb)
    s = kit.surface
    return [s(name + " iron", "steel", vary=0.05, wear=1.0, grime=0.5, scale=3.0, bump=0.7, tint=(0.62, 0.62, 0.66), rough=0.92),
            s(name + " brass", "brass", vary=0.04, wear=0.8, grime=0.75, scale=3.0, bump=0.7, tint=(0.95, 0.90, 0.80)),
            s(name + " walnut", "walnut", uv=True, vary=0.03, wear=0.3, grime=0.6, scale=2.2, rough=0.72, tint=(0.95, 0.88, 0.85)),
            kit.glass(name + " glass"), kit.spark(name + " light", c, 11.0, 130.0), s(name + " steel", "steel", vary=0.05, wear=0.6, grime=0.4, scale=3.0, bump=0.5, tint=(0.95, 0.95, 1.0)),
            s(name + " leather", "leather", uv=True, vary=0.1, wear=0.5, grime=0.6, scale=2.5), kit.plain(name + " bore", (0.004, 0.004, 0.004), 0.9),
            kit.glow(name + " strip", c, 6.0)]


def rounded(half_w, half_h, n=20, square=2.6):
    """A ring between an ellipse and a box, (y, z), anticlockwise."""
    a = 2 * np.pi * np.arange(n) / n + np.pi / n
    c, s = np.cos(a), np.sin(a)
    return np.stack([np.sign(c) * np.abs(c) ** (2 / square) * half_w, np.sign(s) * np.abs(s) ** (2 / square) * half_h], 1)


def along(stations, n=20, square=2.6):
    """Rings down a bent bar: stations of (x, z, half width, half height[, squareness]), each square to the way it runs."""
    S = [tuple(s) + (square,) * (5 - len(s)) for s in stations]
    C = np.array([(s[0], s[1]) for s in S])
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    out = []
    for (x, z, w, h, q), t in zip(S, T):
        r = rounded(w, h, n, q)
        out.append(np.stack([x - t[1] * r[:, 1] * np.sign(t[0]), r[:, 0], z + abs(t[0]) * r[:, 1]], 1))
    return out


def smooth(points, n):
    """More stations between the given ones, on a smooth curve."""
    from scipy.interpolate import PchipInterpolator
    P = np.array(points, float)
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))])
    return PchipInterpolator(u, P)(np.linspace(0, u[-1], n))


def tube_of_light(p, x0, x1, y, z, r=0.0105):
    """A glass tube of the gun's light between brass caps, in a cage of three rods."""
    L = x1 - x0
    p.turned([(r, 0), (r, L)], (x0, y, z), 20, GLASS, ALONG)
    t = np.linspace(0, 1, 40)
    for k in range(2):                                                                      # two threads wound round each other
        a = t * 15 + k * math.pi
        p.tube(np.stack([x0 + 0.004 + (L - 0.008) * t, y + np.cos(a) * r * 0.38, z + np.sin(a) * r * 0.38], 1), r * 0.30, 6, LIGHT)
    cap = [(r * 0.5, -0.013), (r * 1.05, -0.012), (r * 1.18, -0.009), (r * 1.18, -0.003), (r * 1.30, -0.002), (r * 1.30, 0.003), (r * 1.08, 0.005), (r * 1.0, 0.005)]
    p.turned(cap, (x0, y, z), 20, BRASS, ALONG)
    p.turned(cap, (x1, y, z), 20, BRASS, (0, -math.pi / 2, 0))
    m = (x0 + x1) / 2
    p.turned([(r * 1.02, -0.003), (r * 1.16, -0.0025), (r * 1.16, 0.0025), (r * 1.02, 0.003)], (m, y, z), 20, BRASS, ALONG)
    for a in (0.5, 2.6, -1.6):
        p.tube([(x0, y + math.cos(a) * r * 1.16, z + math.sin(a) * r * 1.16), (x1, y + math.cos(a) * r * 1.16, z + math.sin(a) * r * 1.16)], 0.0011, 5, BRASS)


def screw(p, x, y, z, side, r=0.0036, mat=STEEL):
    turn = (math.pi / 2 if side < 0 else -math.pi / 2, 0, 0)
    p.turned([(r, 0), (r, 0.0008), (r * 0.8, 0.0014), (0, 0.0014)], (x, y, z), 12, mat, turn)
    p.block((r * 1.5, 0.0005, r * 0.28), (x, y + side * 0.00145, z), 0.0001, (0, p.rng.uniform(0, 3), 0), DARK, 0)


def scrolls(p, y, places, thin=0.00055, steps=46):
    """Spirals cut into brass at both sides, ``y`` from the middle: (x, z, how wide, which way round) each."""
    t = np.linspace(0, 1, steps)
    for s in (-1, 1):
        for cx, cz, r0, w in places:
            a = t * 11 * w + 1
            r = r0 * (1 - t * 0.86)
            p.tube(np.stack([cx + np.cos(a) * r, np.full(steps, s * y), cz + np.sin(a) * r], 1), thin, 4, DARK)


def cap(p, end, d, size=1.0):
    """The brass foot of a grip, which runs out of it at ``end`` the way d, with a ring on it."""
    end, d = np.asarray(end, float), kit.unit(d)
    turn = np.stack([np.cross([0, 1, 0], d), [0, 1, 0], d], 1)
    p.turned([(r * size, z * size) for r, z in ((0.0222, -0.006), (0.0232, -0.004), (0.0232, 0.002), (0.0215, 0.006), (0.0160, 0.012), (0.0080, 0.016), (0.0050, 0.018), (0.0050, 0.022), (0.0, 0.023))],
             end, 24, BRASS, turn, squash=(1.1, 0.93))
    q = end + d * 0.029 * size
    p.tube([q + 0.0095 * size * (math.cos(t) * d + math.sin(t) * np.array([0, 1, 0])) for t in np.linspace(0, 2 * math.pi, 19)], 0.0016, 6, BRASS, ends=False)


def coffins(p, at, y, lean, size=1.0):
    """A coffin of brass let into each side of the grip."""
    c = [(0.0, 0.017), (0.0055, 0.0155), (0.0075, 0.007), (0.0045, -0.016), (-0.0045, -0.016), (-0.0075, 0.007), (-0.0055, 0.0155)]
    for s in (-1, 1):
        p.slab([(a * size, b * size) for a, b in c], 0.0016, 0.0005, (at[0], s * y, at[1]), (0, lean, 0), BRASS)


def guard(p, points, wide=0.0055, thick=0.0016):
    """The bow round the trigger, down one end and up the other."""
    g = smooth([(x, z, 0, 0) for x, z in points], 26)
    V, F = kit.sweep([(-wide, -thick), (wide, -thick), (wide, thick), (-wide, thick)], np.stack([g[:, 0], 0 * g[:, 0], g[:, 1]], 1), up=(0.02, 0, 1))
    p.add(V, F, BRASS, N=kit._facet(V, F))


def shotgun(seed=4, apart=False):
    """A pump shotgun: eight-sided barrel with a bell muzzle, a brass skull for a hammer."""
    p = Piece(seed)
    pump, hammer = (Piece(seed + 20), Piece(seed + 21)) if apart else (p, p)
    bz, mz = 0.050, 0.0155                                                                   # heights of the barrel and of the tube under it
    # the box
    body = [(-0.066, 0.018), (-0.050, -0.012), (-0.030, -0.021), (0.150, -0.021), (0.172, -0.012), (0.176, 0.000), (0.176, 0.062), (0.166, 0.072), (0.020, 0.076), (-0.024, 0.076), (-0.048, 0.066), (-0.062, 0.044)]
    p.slab(body, 0.046, 0.0065, mat=IRON, steps=3)
    p.slab([(-0.020, 0.072), (0.160, 0.069), (0.158, 0.079), (0.020, 0.083), (-0.010, 0.082)], 0.026, 0.004, mat=IRON)
    # brass plates let into both sides, with a pointed arch in the middle
    q = kit.pointed(0.050, 0.030, 8)
    plate = [(-0.044, -0.0135), (0.054, -0.0135), (0.064, -0.0045), (0.054, 0.0065)] + [(0.030 - a, 0.0065 + b * 0.66) for a, b in q[1:-1]] + [(-0.044, 0.0065), (-0.053, -0.0045)]
    p.slab(plate, 0.0492, 0.0012, mat=BRASS)
    for s in (-1, 1):
        for x, z in ((-0.043, -0.0045), (0.054, -0.0045), (0.005, 0.0185)):
            screw(p, x, s * 0.0246, z, s)
        for x, z in ((0.090, -0.010), (0.158, -0.008), (0.158, 0.026)):
            screw(p, x, s * 0.0230, z, s, 0.0042)
        tube_of_light(p, 0.020, 0.150, s * 0.0275, 0.0485)
        p.slab([(0.006, 0.034), (0.164, 0.034), (0.164, 0.063), (0.006, 0.063)], 0.004, 0.0015, (0, s * 0.0215, 0), mat=DARK)
    scrolls(p, 0.0247, ((-0.021, -0.0035, 0.0078, 1), (0.0055, -0.0015, 0.0098, -1), (0.032, -0.0035, 0.0078, -1)))
    # the port shells go out of, on the right
    p.slab([(0.068, 0.002), (0.136, 0.002), (0.140, 0.008), (0.140, 0.024), (0.064, 0.024), (0.064, 0.006)], 0.002, 0.0008, (0, -0.0228, 0), mat=DARK)
    pump.turned([(0.0, 0), (0.0085, 0), (0.0088, 0.002), (0.0088, 0.062), (0.0075, 0.066), (0.0, 0.066)], (0.070, -0.0195, 0.013), 14, BRASS, ALONG)
    # barrel: eight sides, then round, then the bell
    a8 = math.pi / 8
    p.turned([(0.0185, 0.170), (0.0185, 0.392), (0.0165, 0.397)], (0, 0, bz), 8, IRON, ALONG, spin=a8, flat=True)
    p.turned([(0.0150, 0.395), (0.0145, 0.560), (0.0150, 0.592), (0.0175, 0.622), (0.0225, 0.645), (0.0242, 0.652), (0.0235, 0.657), (0.0205, 0.6555), (0.0150, 0.640), (0.0112, 0.615)], (0, 0, bz), 28, IRON, ALONG)
    p.turned([(0.0112, 0.0), (0.0112, 0.03), (0.0, 0.03)], (0.588, 0, bz), 20, DARK, ALONG)
    p.turned([(0.0116, 0.612), (0.0118, 0.5)], (0, 0, bz), 20, DARK, ALONG)
    for x, r, w in ((0.178, 0.0215, 0.012), (0.396, 0.0200, 0.014), (0.588, 0.0172, 0.010)):
        p.turned([(r * 0.86, -w / 2), (r * 0.97, -w / 2), (r, -w / 2 + 0.0015), (r, -0.0012), (r * 0.95, 0), (r, 0.0012), (r, w / 2 - 0.0015), (r * 0.97, w / 2), (r * 0.86, w / 2)], (x, 0, bz), 28, BRASS, ALONG)
    # the rib along the top, light showing between its posts
    for i in range(10):
        x = 0.196 + i * 0.0425
        p.block((0.008, 0.006, 0.008), (x, 0, bz + 0.0215 - (0.0035 if x > 0.4 else 0)), 0.001, mat=IRON)
    p.slab([(0.186, bz + 0.024), (0.584, bz + 0.0225), (0.584, bz + 0.0265), (0.186, bz + 0.0285)], 0.0085, 0.0012, mat=IRON)
    p.block((0.190, 0.0042, 0.0014), (0.291, 0, bz + 0.0192), 0.0003, mat=STRIP)
    p.turned([(0.0042, 0), (0.0042, 0.003), (0.003, 0.006), (0.0034, 0.008), (0.0026, 0.0108), (0.0, 0.0118)], (0.575, 0, bz + 0.0262), 12, BRASS)
    p.turned([(0.0, 0), (0.0018, 0.0012), (0.0018, 0.0026), (0.0, 0.0038)], (0.575, 0, bz + 0.0362), 10, STRIP)
    # the tube under the barrel, its cap and the clamp that ties the two
    p.turned([(0.0128, 0.172), (0.0128, 0.540)], (0, 0, mz), 22, STEEL, ALONG)
    p.turned([(0.0128, 0), (0.0155, 0.001), (0.0160, 0.004), (0.0160, 0.020), (0.0140, 0.024), (0.0148, 0.028), (0.0120, 0.034), (0.0060, 0.037), (0.0, 0.0375)], (0.532, 0, mz), 22, BRASS, ALONG)
    ring = [(math.cos(t) * 0.0185, bz + math.sin(t) * 0.0185) for t in np.linspace(-0.6, math.pi + 0.6, 15)] + [(math.cos(t) * 0.0165, mz + math.sin(t) * 0.0165) for t in np.linspace(math.pi + 0.0, 2 * math.pi, 11)]
    p.slab(ring, 0.014, 0.002, (0.512, 0, 0), (0, 0, math.pi / 2), IRON)
    # the pump
    st = []
    for i, u in enumerate(np.linspace(0, 1, 47)):
        x = 0.262 + 0.158 * u
        end = min(u, 1 - u)
        k = 0.86 + 0.14 * min(1, end / 0.07) ** 0.5
        groove = 1 - 0.075 * (0.5 + 0.5 * math.cos((u - 0.5) * 9 * 2 * math.pi)) ** 3 * (0.12 < u < 0.88)
        st.append((x, mz - 0.0035 + 0.002 * math.sin(math.pi * u), 0.0262 * k * groove, 0.0232 * k * groove, 2.7))
    pump.loft(along(st, 26), WALNUT)
    for x in (0.261, 0.421):
        pump.loft(along([(x - 0.004, mz - 0.003, 0.0225, 0.0198), (x - 0.0035, mz - 0.003, 0.0245, 0.0215), (x + 0.0035, mz - 0.003, 0.0245, 0.0215), (x + 0.004, mz - 0.003, 0.0225, 0.0198)], 26, 2.7), BRASS)
    for s in (-1, 1):
        pump.slab([(0.150, mz - 0.003), (0.262, mz - 0.003), (0.262, mz + 0.004), (0.150, mz + 0.004)], 0.003, 0.0008, (0, s * 0.0185, 0), mat=STEEL)
    # the grip: walnut, turning down and ending in a beak, a brass cap with a ring on it
    st = smooth([(-0.046, 0.034, 0.0205, 0.0290, 3.0), (-0.062, 0.025, 0.0192, 0.0265, 2.6), (-0.080, 0.004, 0.0176, 0.0225, 2.3), (-0.092, -0.024, 0.0170, 0.0205, 2.2),
                 (-0.101, -0.054, 0.0178, 0.0205, 2.2), (-0.112, -0.082, 0.0196, 0.0225, 2.3), (-0.128, -0.106, 0.0205, 0.0240, 2.3)], 30)
    p.loft(along(st, 24), WALNUT)
    cap(p, (-0.128, 0, -0.106), (-0.62, 0, -0.78))
    coffins(p, (-0.0955, -0.036), 0.0173, 0.30)
    # guard, trigger
    guard(p, ((0.045, -0.020), (0.040, -0.034), (0.016, -0.050), (-0.014, -0.051), (-0.036, -0.040), (-0.048, -0.022), (-0.070, -0.012), (-0.098, -0.020)))
    p.tube([(-0.004, 0, -0.018), (-0.001, 0, -0.026), (0.001, 0, -0.034), (0.006, 0, -0.041)], [0.0036, 0.0030, 0.0028, 0.0022], 8, STEEL)
    # the hammer: a brass skull that looks back at whoever holds the gun
    hammer.tube([(-0.034, 0, 0.064), (-0.046, 0, 0.074), (-0.050, 0, 0.086), (-0.049, 0, 0.099)], [0.0070, 0.0058, 0.0050, 0.0050], 10, STEEL)
    graves.skull(hammer, (-0.050, 0, 0.1005), (0.10, 0, -math.pi / 2), 0.165, BRASS, faces=1400, jaw=False)
    for s in (-1, 1):
        V, F = kit.rock((0.0042, 0.0042, 0.0042), 1, 2, rough=0, flats=0)
        hammer.add(V, F, STRIP, (-0.0612, s * 0.0050, 0.1000))
    return {"": p, "pump": pump, "hammer": hammer} if apart else p


def shell(seed=9):
    """What the shotgun is loaded with: a cartridge of glass full of its light, in brass; it lies along x, its middle at the origin."""
    p = Piece(seed)
    p.turned([(0.0, -0.0290), (0.0098, -0.0290), (0.0104, -0.0282), (0.0104, -0.0268), (0.0092, -0.0262), (0.0092, -0.0105), (0.0096, -0.0095), (0.0096, -0.0080), (0.0086, -0.0075)], (0, 0, 0), 20, BRASS, ALONG)
    p.turned([(0.0088, -0.0080), (0.0088, 0.0240)], (0, 0, 0), 20, GLASS, ALONG)
    p.turned([(0.0, -0.0078), (0.0058, -0.0070), (0.0064, 0.0080), (0.0056, 0.0225), (0.0, 0.0232)], (0, 0, 0), 12, LIGHT, ALONG)
    p.turned([(0.0086, 0.0232), (0.0095, 0.0238), (0.0095, 0.0262), (0.0070, 0.0290), (0.0, 0.0290)], (0, 0, 0), 20, BRASS, ALONG)
    return p


def raven_shape(P):
    """A raven's skull as a distance function: it looks toward -y, the middle of its head at the origin; its head is about 2 wide."""
    Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
    d = join(d_ball(Q, (0, 0.10, 0.02), (0.86, 1.12, 0.86)), d_ball(Q, (0, -0.95, -0.14), (0.50, 0.85, 0.52)), 0.45)
    N = Q * [1.25, 1, 1]
    beak = [((0, -1.2, -0.02), 0.46), ((0, -2.2, -0.02), 0.36), ((0, -3.1, -0.22), 0.23), ((0, -3.65, -0.60), 0.10), ((0, -3.80, -0.92), 0.035)]
    for (a, r0), (b, r1) in zip(beak[:-1], beak[1:]):
        d = join(d, d_limb(N, a, b, r0, r1) / 1.12, 0.10)
    d = join(d, d_limb(N, (0, -0.70, -0.66), (0, -2.95, -0.62), 0.27, 0.10) / 1.12, 0.05)                 # the lower half of it, a seam between
    d = cut(d, d_limb(Q, (0.62, -1.15, -0.44), (0.30, -2.9, -0.44), 0.035, 0.03), 0.04)
    d = join(d, d_limb(Q, (0.44, -1.10, 0.40), (0.78, -0.22, 0.52), 0.13, 0.12), 0.18)                    # brows
    d = cut(d, d_ball(Q, (0.88, -0.62, 0.04), (0.50, 0.44, 0.42)), 0.10)                                  # eyes
    d = cut(d, d_limb(Q, (0.34, -1.55, 0.16), (0.25, -2.10, 0.12), 0.085, 0.05), 0.05)                    # nostrils
    return cut(d, d_ball(Q, (1.05, 0.35, -0.42), (0.34, 0.46, 0.30)), 0.25)                               # hollows behind the cheeks


def raven(p, at, turn, size, mat, faces=1400):
    V, F = graves.kept(("raven", faces), lambda: kit.carve(raven_shape, (-1.2, -4.1, -1.3), (1.2, 1.5, 1.2), 0.045, faces))
    return p.add(V, F, mat, at, turn, size)


def pistol(seed=5, apart=False):
    """A duelling pistol grown into a machine: an eight-sided barrel, three chapel windows full of light down each side, a bolt that
    runs back out of it, a raven's skull for a hammer; its magazine is an hourglass in a cage of brass before the guard."""
    p = Piece(seed)
    bolt, hammer, glass = (Piece(seed + 20), Piece(seed + 21), Piece(seed + 22)) if apart else (p, p, p)
    bz = 0.046                                                                                # the height of the barrel
    # the box
    body = [(-0.058, 0.020), (-0.050, -0.002), (-0.036, -0.010), (0.049, -0.010), (0.053, -0.018), (0.097, -0.018), (0.102, -0.010), (0.104, 0.050), (0.096, 0.0615), (0.010, 0.0640), (-0.038, 0.0640), (-0.054, 0.0570), (-0.058, 0.0440)]
    p.slab(body, 0.0340, 0.0052, mat=IRON, steps=3)
    # windows of pointed arches, light behind them, a brass moulding round each and a bar down its middle
    wide, foot, up = 0.0125, 0.0185, 0.0150
    for x in (-0.012, 0.012, 0.036):
        arch = [(a - wide / 2 + x, foot + up + b) for a, b in kit.pointed(wide, 0.0115, 8)]
        p.slab([(x + wide / 2, foot), *arch[::-1], (x - wide / 2, foot)], 0.0346, 0.0002, mat=LIGHT)
        for s in (-1, 1):
            rim = [(x - wide / 2, foot), *arch, (x + wide / 2, foot), (x - wide / 2, foot)]
            p.tube([(a, s * 0.0174, b) for a, b in rim], 0.0011, 6, BRASS)
            p.tube([(x, s * 0.0175, foot), (x, s * 0.0175, foot + up + 0.0100)], 0.00065, 5, BRASS)
            p.tube([(x - wide / 2, s * 0.0175, foot + up), (x + wide / 2, s * 0.0175, foot + up)], 0.00055, 5, BRASS)
    # brass let into its sides under them
    plate = [(-0.040, -0.0055), (0.046, -0.0055), (0.052, 0.0000), (0.052, 0.0080), (0.046, 0.0135), (-0.040, 0.0135), (-0.046, 0.0080), (-0.046, 0.0000)]
    p.slab(plate, 0.0358, 0.0010, mat=BRASS)
    scrolls(p, 0.0180, ((-0.024, 0.0040, 0.0066, 1), (-0.004, 0.0040, 0.0074, -1), (0.017, 0.0040, 0.0074, 1), (0.036, 0.0040, 0.0062, -1)), 0.00048, 28)
    for s in (-1, 1):
        for x, z in ((-0.041, 0.0040), (0.0475, 0.0040)):
            screw(p, x, s * 0.0179, z, s, 0.0027)
        for x, z in ((0.078, 0.046), (0.078, -0.006), (-0.044, 0.044)):
            screw(p, x, s * 0.0170, z, s, 0.0036)
        p.slab([(0.060, 0.004), (0.092, 0.004), (0.095, 0.012), (0.095, 0.031), (0.060, 0.031), (0.057, 0.012)], 0.0012, 0.0005, (0, s * 0.0171, 0), mat=BRASS)
        q = kit.pointed(0.018, 0.015, 7)
        p.slab([(0.085, 0.0075), *[(0.067 + a, 0.0125 + b) for a, b in q][::-1], (0.067, 0.0075)], 0.0012, 0.0003, (0, s * 0.0174, 0), mat=DARK)
    # the port, on the right, and the bolt behind it with ears to pull it by
    p.slab([(0.008, 0.0500), (0.054, 0.0500), (0.056, 0.0530), (0.056, 0.0585), (0.006, 0.0585), (0.006, 0.0530)], 0.0012, 0.0004, (0, -0.0170, 0), mat=DARK)
    p.turned([(0.0126, 0.0), (0.0150, 0.0), (0.0157, 0.0012), (0.0157, 0.0036), (0.0142, 0.0052), (0.0126, 0.0056), (0.0122, 0.004)], (-0.0568, 0, bz), 24, BRASS, (0, -math.pi / 2, 0))
    p.turned([(0.0122, 0), (0.0122, 0.030), (0.0, 0.030)], (-0.0565, 0, bz), 20, DARK, ALONG)
    bolt.turned([(0.0106, -0.040), (0.0106, 0.0075), (0.0100, 0.0082)], (-0.0565, 0, bz), 22, STEEL, (0, -math.pi / 2, 0))
    ribs = [q for i in range(4) for q in ((0.0128, 0.0090 + i * 0.0020), (0.0128, 0.0100 + i * 0.0020), (0.0121, 0.0104 + i * 0.0020), (0.0121, 0.0106 + i * 0.0020))]
    bolt.turned([(0.0100, 0.0078), (0.0124, 0.0080), *ribs, (0.0126, 0.0172), (0.0112, 0.0190), (0.0060, 0.0200), (0.0056, 0.0192), (0.0, 0.0192)], (-0.0565, 0, bz), 24, BRASS, (0, -math.pi / 2, 0))
    bolt.turned([(0.0052, 0.0194), (0.0040, 0.0206), (0.0, 0.0212)], (-0.0565, 0, bz), 16, STRIP, (0, -math.pi / 2, 0))
    for s in (-1, 1):
        ear = [(-0.0060, -0.0045), (0.0060, -0.0045), (0.0060, 0.0045), (0.0, 0.0062), (-0.0060, 0.0045)]
        bolt.slab(ear, 0.0085, 0.0014, (-0.0700, s * 0.0162, bz), (0, 0, 0), IRON)
        for k in (-1, 0, 1):
            bolt.block((0.0009, 0.0010, 0.0075), (-0.0700 + k * 0.0030, s * 0.0206, bz), 0.0003, mat=IRON)
    # barrel: eight sides, then round, then a small bell
    a8 = math.pi / 8
    p.turned([(0.0142, 0.098), (0.0142, 0.170), (0.0126, 0.174)], (0, 0, bz), 8, IRON, ALONG, spin=a8, flat=True)
    p.turned([(0.0112, 0.172), (0.0108, 0.204), (0.0112, 0.214), (0.0132, 0.226), (0.0164, 0.2355), (0.0174, 0.2390), (0.0168, 0.2420), (0.0146, 0.2412), (0.0104, 0.2320), (0.0078, 0.2180)], (0, 0, bz), 26, IRON, ALONG)
    p.turned([(0.0079, 0.0), (0.0079, 0.02), (0.0, 0.02)], (0.200, 0, bz), 18, DARK, ALONG)
    p.turned([(0.0081, 0.2185), (0.0081, 0.200)], (0, 0, bz), 18, DARK, ALONG)
    for x, r, w in ((0.1065, 0.0176, 0.0090), (0.1725, 0.0158, 0.0100), (0.2110, 0.0130, 0.0070)):
        p.turned([(r * 0.86, -w / 2), (r * 0.97, -w / 2), (r, -w / 2 + 0.0012), (r, -0.0010), (r * 0.95, 0), (r, 0.0010), (r, w / 2 - 0.0012), (r * 0.97, w / 2), (r * 0.86, w / 2)], (x, 0, bz), 26, BRASS, ALONG)
    # the rib: light down the middle of it, a notch at one end and a bead at the other
    for i in range(5):
        p.block((0.0065, 0.0050, 0.0090), (0.116 + i * 0.0215, 0, bz + 0.0168 - (0.0022 if i > 2 else 0)), 0.0009, mat=IRON)
    p.slab([(-0.036, 0.0625), (0.100, 0.0615), (0.214, 0.0640), (0.214, 0.0672), (-0.036, 0.0685)], 0.0098, 0.0012, mat=IRON)
    p.slab([(-0.020, 0.0670), (0.196, 0.0660), (0.196, 0.0682), (-0.020, 0.0692)], 0.0034, 0.0003, mat=STRIP)
    for i in range(7):                                                                         # (clasped by brass, so that it is seven lights and not one)
        x = -0.0205 + i * 0.0362
        p.slab([(x - 0.0016, 0.0655), (x + 0.0016, 0.0655), (x + 0.0016, 0.0699), (x - 0.0016, 0.0699)], 0.0108, 0.0004, mat=BRASS)
    for s in (-1, 1):
        p.slab([(-0.0365, 0.0670), (-0.0275, 0.0670), (-0.0290, 0.0765), (-0.0345, 0.0765)], 0.0032, 0.0007, (0, s * 0.0044, 0), mat=BRASS)
        V, F = kit.rock((0.0021, 0.0021, 0.0021), 1, 2, rough=0, flats=0)
        p.add(V, F, STRIP, (-0.0344, s * 0.0044, 0.0742))
    p.turned([(0.0036, 0), (0.0036, 0.0022), (0.0024, 0.0040), (0.0029, 0.0056), (0.0020, 0.0070), (0.0, 0.0076)], (0.206, 0, 0.0668), 12, BRASS)
    p.turned([(0.0, 0), (0.0016, 0.0010), (0.0016, 0.0022), (0.0, 0.0032)], (0.206, 0, 0.0740), 10, STRIP)
    # the hourglass: brass above and below, three posts, two bulbs with the light run down into the lower one
    gx, top, foot = 0.0745, -0.0180, -0.1010
    p.turned([(0.0145, 0.004), (0.0205, 0.003), (0.0212, 0.0005), (0.0212, -0.0025), (0.0198, -0.0040), (0.0150, -0.0042)], (gx, 0, top), 26, BRASS)
    glass.turned([(0.0, 0.020), (0.0098, 0.020), (0.0112, 0.0185), (0.0112, -0.004), (0.0186, -0.0046), (0.0198, -0.0060), (0.0198, -0.0084), (0.0186, -0.0100), (0.0120, -0.0108)], (gx, 0, top), 26, BRASS)
    m, h = (top - 0.0105 + foot + 0.0105) / 2, (top - foot - 0.0210) / 2
    u = np.linspace(-1, 1, 27)
    r = 0.0026 + 0.0128 * np.abs(np.sin(np.clip(np.abs(u) ** 0.86, 0, 1) * 2.55)) ** 0.92
    glass.turned(np.stack([r, u * h], 1), (gx, 0, m), 26, GLASS)
    low, high = u <= 0.02, u >= 0.30
    glass.turned([(0.0, -h), *zip(r[low] * 0.82, u[low] * h)], (gx, 0, m), 16, LIGHT)
    glass.turned([(0.0011, 0.0), *zip(r[high] * 0.80 * np.minimum(1, (0.95 - u[high]) * 5 + 0.1).clip(0), u[high] * h)][:-1] + [(0.0, 0.80 * h)], (gx, 0, m), 16, LIGHT)
    glass.turned([(0.0105, 0.0098), (0.0186, 0.0092), (0.0198, 0.0076), (0.0198, 0.0050), (0.0180, 0.0032), (0.0120, 0.0020), (0.0060, 0.0002), (0.0044, -0.0030), (0.0058, -0.0056), (0.0040, -0.0082), (0.0, -0.0090)], (gx, 0, foot), 26, BRASS)
    for a in (0.35, 0.35 + 2 * math.pi / 3, 0.35 - 2 * math.pi / 3):
        q = np.array([gx + math.cos(a) * 0.0172, math.sin(a) * 0.0172])
        z = np.linspace(top - 0.0095, foot + 0.0090, 15)
        knots = 0.0014 + 0.0010 * (np.abs(np.linspace(-1, 1, 15)) < 0.10) + 0.0006 * (np.abs(np.abs(np.linspace(-1, 1, 15)) - 0.86) < 0.08)
        glass.tube(np.stack([np.full(15, q[0]), np.full(15, q[1]), z], 1), knots, 7, BRASS)
    glass.turned([(0.0036, 0.0011), (0.0050, 0.0007), (0.0052, 0.0), (0.0050, -0.0007), (0.0036, -0.0011)], (gx, 0, m), 18, BRASS)
    # the grip, its foot, the guard and the trigger
    st = smooth([(-0.036, 0.024, 0.0160, 0.0250, 3.0), (-0.049, 0.011, 0.0154, 0.0225, 2.6), (-0.061, -0.011, 0.0148, 0.0195, 2.3), (-0.069, -0.036, 0.0150, 0.0186, 2.2),
                 (-0.077, -0.062, 0.0162, 0.0196, 2.2), (-0.087, -0.084, 0.0178, 0.0216, 2.3), (-0.094, -0.096, 0.0184, 0.0224, 2.3)], 28)
    p.loft(along(st, 24), WALNUT)
    cap(p, (-0.0945, 0, -0.0965), (-0.55, 0, -0.84), 0.90)
    coffins(p, (-0.0715, -0.042), 0.0152, 0.28, 0.88)
    guard(p, ((0.047, -0.010), (0.045, -0.022), (0.030, -0.038), (0.004, -0.041), (-0.018, -0.034), (-0.031, -0.018), (-0.050, -0.010), (-0.074, -0.018)), 0.0048, 0.0015)
    t = np.linspace(0, 1, 9)
    p.tube(np.stack([0.007 + 0.0055 * np.sin(t * 2.2) + 0.0060 * t ** 3, 0 * t, -0.007 - 0.0250 * t], 1), 0.0034 - 0.0012 * t, 8, STEEL)
    # the hammer behind the bolt: a raven's skull, its beak to cock it by
    hammer.tube([(-0.0560, 0, 0.0100), (-0.0730, 0, 0.0170), (-0.0835, 0, 0.0300), (-0.0865, 0, 0.0440), (-0.0860, 0, 0.0560)], [0.0062, 0.0056, 0.0048, 0.0042, 0.0044], 10, STEEL)
    hammer.turned([(0.0068, -0.0075), (0.0074, -0.0068), (0.0074, 0.0068), (0.0068, 0.0075)], (-0.0560, 0, 0.0100), 16, BRASS, (math.pi / 2, 0, 0))
    raven(hammer, (-0.0850, 0, 0.0625), (0.12, 0, -math.pi / 2), 0.0098, BRASS)
    for s in (-1, 1):
        V, F = kit.rock((0.0030, 0.0030, 0.0030), 1, 2, rough=0, flats=0)
        hammer.add(V, F, STRIP, (-0.0905, s * 0.0056, 0.0632))
    return {"": p, "bolt": bolt, "hammer": hammer, "glass": glass} if apart else p


def case(seed=11):
    """What the pistol throws out: a bottle of brass, along x, its middle at the origin."""
    p = Piece(seed)
    p.turned([(0.0, -0.0110), (0.0050, -0.0110), (0.0052, -0.0106), (0.0052, -0.0098), (0.0043, -0.0094), (0.0043, -0.0086), (0.0050, -0.0080), (0.0049, 0.0040), (0.0036, 0.0064), (0.0036, 0.0110), (0.0031, 0.0110)], (0, 0, 0), 16, BRASS, ALONG)
    p.turned([(0.0031, 0.0110), (0.0031, 0.0040), (0.0, 0.0040)], (0, 0, 0), 12, DARK, ALONG)
    return p


# Where a gun is held, in its own axes: the middle of the right palm; where the left one goes; where its shots come out; how high the
# eye looks over it; where the left hand puts what it is loaded with; where it throws out what is spent; what its hammer turns about;
# how far back its pump or its bolt goes; and where its light is.
HELD = {"shotgun": {"palm": (-0.0930, 0, -0.0300), "left": (0.3400, 0, -0.0115), "muzzle": (0.6570, 0, 0.0500), "sight": (0.5750, 0, 0.0876), "feeds": (0.1040, 0, -0.0230), "port": (0.1040, -0.0240, 0.0130),
                    "hangs": (-0.0360, 0, 0.0650), "back": 0.0720, "shines": (0.0850, 0, 0.0485)},
        "pistol": {"palm": (-0.0650, 0, -0.0230), "left": (-0.0450, 0.0200, -0.0510), "muzzle": (0.2420, 0, 0.0460), "sight": (0.2060, 0, 0.0756), "feeds": (0.0745, 0, -0.0180), "port": (0.0300, -0.0190, 0.0540),
                   "hangs": (-0.0560, 0, 0.0100), "back": 0.0300, "shines": (0.0400, 0, 0.0100)}}


def loot(at, rgb, turn=math.pi - 0.42):
    """A gun someone left: it floats, turns, and lights the stones under it in its own colour."""
    p = shotgun(7)
    ob = p.make("loot", materials(rgb, "loot"), at, (0.16, -0.22, turn))
    c = linear(rgb)
    kit.lamp((at[0], at[1] - 0.1, at[2] - 0.12), c, 15, 0.12)
    return ob, (tuple(at), c, 15.0)


def sheet(out, what="shotgun"):
    from PIL import Image
    kit.fresh()
    p = {"shotgun": shotgun, "pistol": pistol}[what]()
    kit.log(what, p.triangles(), "triangles")
    p.make(what, materials((90, 210, 230)))
    kit.sky((0.16, 0.18, 0.22), 1.0)
    kit.lamp((0.4, 1.2, 1.3), (1.0, 0.82, 0.62), 22, 0.35)
    kit.lamp((-0.8, 0.6, 0.5), (0.5, 0.65, 1.0), 9, 0.3)
    kit.lamp((0.2, -1.0, 0.8), (0.6, 0.75, 1.0), 16, 0.3)
    f = Piece(1)
    f.add([(-3, 0.5, -3), (3, 0.5, -3), (3, 0.5, 3), (-3, 0.5, 3)], [(0, 1, 2, 3)])
    shots = []
    views = {"shotgun": (((0.13, 1.25, 0.12), (0.13, 0, 0.015), 50), ((-0.33, 0.115, 0.215), (0.30, -0.01, 0.03), 62), ((0.05, 0.42, 0.20), (0.07, 0, 0.03), 46)),
             "pistol": (((0.055, 0.72, 0.03), (0.055, 0, -0.012), 40), ((-0.30, 0.085, 0.175), (0.08, -0.005, 0.02), 44), ((0.21, 0.27, -0.03), (0.05, 0, 0.005), 46))}[what]
    for i, (at, to, fov) in enumerate(views):
        for o in list(kit.bpy.data.objects):
            if o.type == "CAMERA":
                kit.bpy.data.objects.remove(o)
        kit.camera(at, to, fov)
        light, _ = kit.render(out, 1100, 560, 40)
        shots.append(kit.finish(light, out, 1.0))
    page = Image.new("RGB", (1100, 1680))
    for i, im in enumerate(shots):
        page.paste(im, (0, i * 560))
    page.save(out)


if __name__ == "__main__":
    sheet(*(sys.argv[1:] or ["/tmp/shotgun.jpg"]))
