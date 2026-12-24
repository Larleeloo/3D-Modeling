"""What the looter-shooter's guns are made with: what they are made of, and the tools that shape barrels, rings, windows, grips and skulls.

Every gun is a tomb-maker's machine: black iron, brass and walnut, with glass that holds the gun's own light. x is forward, z up,
y to the left; metres. The guns themselves are in guns_small.py, guns_long.py and guns_heavy.py, and guns.py puts them together.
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


def tube_of_light(p, x0, x1, y, z, r=0.0105, n=16, turns=15, steps=24):
    """A glass tube of the gun's light between brass caps, in a cage of three rods. ``turns``: how far its threads wind round each other, radians, in so many steps."""
    L = x1 - x0
    p.turned([(r, 0), (r, L)], (x0, y, z), n, GLASS, ALONG)
    t = np.linspace(0, 1, steps)
    for k in range(2):                                                                      # two threads wound round each other
        a = t * turns + k * math.pi
        p.tube(np.stack([x0 + 0.004 + (L - 0.008) * t, y + np.cos(a) * r * 0.38, z + np.sin(a) * r * 0.38], 1), r * 0.30, 4, LIGHT, ends=False)
    cap = [(r * 0.5, -0.013), (r * 1.05, -0.012), (r * 1.18, -0.009), (r * 1.18, -0.003), (r * 1.30, -0.002), (r * 1.30, 0.003), (r * 1.08, 0.005)]
    p.turned(cap, (x0, y, z), n, BRASS, ALONG)
    p.turned(cap, (x1, y, z), n, BRASS, (0, -math.pi / 2, 0))
    m = (x0 + x1) / 2
    p.turned([(r * 1.02, -0.003), (r * 1.16, -0.0025), (r * 1.16, 0.0025), (r * 1.02, 0.003)], (m, y, z), n, BRASS, ALONG)
    for a in (0.5, 2.6, -1.6):
        p.tube([(x0, y + math.cos(a) * r * 1.16, z + math.sin(a) * r * 1.16), (x1, y + math.cos(a) * r * 1.16, z + math.sin(a) * r * 1.16)], 0.0011, 5, BRASS)


def screw(p, x, y, z, side, r=0.0036, mat=STEEL):
    turn = (math.pi / 2 if side < 0 else -math.pi / 2, 0, 0)
    p.turned([(r, 0), (r * 0.97, 0.0009), (r * 0.78, 0.0014)], (x, y, z), 9, mat, turn)
    a = p.rng.uniform(0, 3)
    c, d = math.cos(a) * r * 0.75, math.sin(a) * r * 0.75
    q = np.array([(c - d * 0.19, d + c * 0.19), (-c - d * 0.19, -d + c * 0.19), (-c + d * 0.19, -d - c * 0.19), (c + d * 0.19, d - c * 0.19)])
    p.add(np.stack([x + q[:, 0], np.full(4, y + side * 0.0016), z + q[:, 1]], 1), [(0, 1, 2, 3)[::-side]], DARK, N=np.tile([0.0, side, 0.0], (4, 1)))


def scrolls(p, y, places, thin=0.00060, steps=30):
    """Spirals cut into brass at both sides, ``y`` from the middle: (x, z, how wide, which way round) each."""
    t = np.linspace(0, 1, steps)
    for s in (-1, 1):
        for cx, cz, r0, w in places:
            a = t * 11 * w + 1
            c, d, r = np.cos(a), np.sin(a), r0 * (1 - t * 0.86)
            V = np.concatenate([np.stack([cx + c * (r + k * thin), np.full(steps, s * (y + 0.0002)), cz + d * (r + k * thin)], 1) for k in (-1, 1)])
            F = [(i, i + 1, i + 1 + steps, i + steps)[::s * w] for i in range(steps - 1)]
            p.add(V, F, DARK, N=np.tile([0.0, s, 0.0], (2 * steps, 1)))


def cap(p, end, d, size=1.0):
    """The brass foot of a grip, which runs out of it at ``end`` the way d, with a ring on it."""
    end, d = np.asarray(end, float), kit.unit(d)
    turn = np.stack([np.cross([0, 1, 0], d), [0, 1, 0], d], 1)
    p.turned([(r * size, z * size) for r, z in ((0.0222, -0.006), (0.0232, -0.004), (0.0232, 0.002), (0.0215, 0.006), (0.0160, 0.012), (0.0080, 0.016), (0.0050, 0.018), (0.0050, 0.022), (0.0, 0.023))],
             end, 20, BRASS, turn, squash=(1.1, 0.93))
    q = end + d * 0.029 * size
    p.tube([q + 0.0095 * size * (math.cos(t) * d + math.sin(t) * np.array([0, 1, 0])) for t in np.linspace(0, 2 * math.pi, 15)], 0.0016, 5, BRASS, ends=False)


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


def band(p, x, r, w, z, n=18, mat=BRASS, y=0.0):
    """A ring round a barrel, with a groove in it."""
    p.turned([(r * 0.96, -w / 2), (r, -w / 2 + 0.0012), (r, -0.0010), (r * 0.95, 0), (r, 0.0010), (r, w / 2 - 0.0012), (r * 0.96, w / 2)], (x, y, z), n, mat, ALONG)


def eight(p, x0, x1, r, z, mat=IRON):
    """A barrel with eight sides, drawn in a little at its end."""
    p.turned([(r, x0), (r, x1), (r * 0.89, x1 + 0.0045)], (0, 0, z), 8, mat, ALONG, spin=math.pi / 8, flat=True)


def bore(p, x, r, z, n=18):
    """The dark in a muzzle whose rim is at x."""
    p.turned([(r, 0.0), (r, 0.02), (0.0, 0.02)], (x - 0.042, 0, z), n, DARK, ALONG)
    p.turned([(r * 1.03, x - 0.010), (r * 1.03, x - 0.042)], (0, 0, z), n, DARK, ALONG)


def bell(p, x, r, z, size=1.0, flare=1.0, hole=0.70, n=26):
    """A muzzle that opens like a bell, from a barrel of radius r at x on. How far it reaches."""
    q = [(1.0, 0.0), (0.965, 0.032), (1.0, 0.042), (1 + 0.18 * flare, 0.054), (1 + 0.46 * flare, 0.0635), (1 + 0.555 * flare, 0.067), (1 + 0.50 * flare, 0.070), (1 + 0.30 * flare, 0.0692),
         (max(hole * 1.02, 0.93), 0.060), (hole, 0.046)]
    p.turned([(a * r, x + b * size) for a, b in q], (0, 0, z), n, IRON, ALONG)
    bore(p, x + 0.066 * size, r * hole, z)
    return x + 0.070 * size


def crown(p, x, r, z, teeth=8, high=0.011, mat=BRASS, hole=0.62):
    """A muzzle with a crown on it: a brass ring whose rim is a battlement. How far it reaches."""
    p.turned([(r * 1.0, 0), (r * 1.22, 0.001), (r * 1.26, 0.004), (r * 1.16, 0.007), (r * 1.14, 0.016), (r * 1.24, 0.019), (r * 1.26, 0.023), (r * hole * 1.25, 0.024), (r * hole, 0.021)], (x, 0, z), 26, mat, ALONG)
    for i in range(teeth):
        a = 2 * math.pi * i / teeth
        c, s = math.cos(a), math.sin(a)
        p.block((high, 2 * math.pi * r * 1.12 / teeth * 0.52, r * 0.26), (x + 0.023 + high / 2 - 0.001, c * r * 1.11, z + s * r * 1.11), 0.0008, (a - math.pi / 2, 0, 0), mat, 0)
    bore(p, x + 0.024, r * hole, z)
    return x + 0.023 + high


def brake(p, x, r, z, slots=3, wide=1.75, high=1.5, step=0.0125):
    """A muzzle that turns its own kick aside: a block of iron with slots through its sides, brass before and behind. How far it reaches."""
    long = 0.012 + slots * step
    w, h = r * wide, r * high
    p.slab([(x, -h), (x + long, -h), (x + long + 0.004, -h * 0.6), (x + long + 0.004, h * 0.6), (x + long, h), (x, h), (x - 0.004, h * 0.6), (x - 0.004, -h * 0.6)], 2 * w, r * 0.34, (0, 0, z), mat=IRON)
    for i in range(slots):
        c = x + 0.012 + i * step
        p.slab([(c - 0.0030, -h * 0.55), (c + 0.0020, -h * 0.55), (c + 0.0050, h * 0.55), (c, h * 0.55)], 2 * w + 0.0006, 0.0001, (0, 0, z), mat=DARK)
    for c in (x - 0.001, x + long + 0.001):
        band(p, c, r * 1.36 * max(wide, high) / 1.5, 0.0050, z)
    p.turned([(r * 1.0, 0), (r * 1.0, 0.0075), (r * 0.62, 0.0080), (r * 0.62, 0.0)], (x + long, 0, z), 22, STEEL, ALONG)
    bore(p, x + long + 0.0076, r * 0.62, z)
    return x + long + 0.008


def prongs(p, x, r, z, n=5, long=0.036):
    """A muzzle of claws, bent in at their tips round what comes out of it. How far it reaches."""
    p.turned([(r, 0), (r * 1.20, 0.001), (r * 1.24, 0.005), (r * 1.10, 0.010), (r * 0.66, 0.011), (r * 0.60, 0.008)], (x, 0, z), 24, BRASS, ALONG)
    t = np.linspace(0, 1, 9)
    for i in range(n):
        a = 2 * math.pi * (i + 0.5) / n
        far = r * (0.95 + 0.42 * np.sin(t * math.pi * 0.95) - 0.30 * t ** 3)
        p.tube(np.stack([x + 0.006 + (long - 0.006) * t, np.cos(a) * far, z + np.sin(a) * far], 1), r * 0.24 * (1 - 0.72 * t ** 2), 7, IRON)
    bore(p, x + 0.011, r * 0.60, z)
    return x + long


def rail(p, x0, x1, z0, z1, foot, clasps=(), wide=0.0098, posts=()):
    """The rib over a barrel: a bar from (x0, z0) to (x1, z1), its light down the middle of it, clasped by brass; ``foot``: how far its posts reach down."""
    at = lambda x: z0 + (z1 - z0) * (x - x0) / (x1 - x0)
    p.slab([(x0, z0 - 0.0050), (x1, z1 - 0.0050), (x1, z1 - 0.0012), (x0, z0 - 0.0012)], wide, 0.0012, mat=IRON)
    p.slab([(x0 + 0.001, z0 - 0.0030), (x1 - 0.004, z1 - 0.0030), (x1 - 0.004, z1), (x0 + 0.001, z0)], wide * 0.35, 0.0003, mat=STRIP)
    for x in clasps:
        z = at(x)
        p.slab([(x - 0.0016, z - 0.0030), (x + 0.0016, z - 0.0030), (x + 0.0016, z + 0.0010), (x - 0.0016, z + 0.0010)], wide * 1.10, 0.0004, mat=BRASS)
    for x in posts:
        z = at(x)
        p.block((0.0065, wide * 0.52, foot), (x, 0, z - 0.0050 - foot / 2 + 0.001), 0.0009, mat=IRON)


def bead(p, x, z, size=1.0):
    """The sight at the front: a bead of light on a brass foot; z: where the light is."""
    s = size
    p.turned([(0.0036 * s, 0), (0.0036 * s, 0.0022 * s), (0.0024 * s, 0.0040 * s), (0.0029 * s, 0.0056 * s), (0.0020 * s, 0.0070 * s), (0.0, 0.0076 * s)], (x, 0, z - 0.0088 * s), 12, BRASS)
    p.turned([(0.0, 0), (0.0016 * s, 0.0010 * s), (0.0016 * s, 0.0022 * s), (0.0, 0.0032 * s)], (x, 0, z - 0.0016 * s), 10, STRIP)


def notch(p, x, z, apart=0.0044, high=0.0095):
    """The sight at the back: two brass posts with a light on each, the eye between them; z: where the lights are."""
    for s in (-1, 1):
        p.slab([(x - 0.0045, z + 0.0023 - high), (x + 0.0045, z + 0.0023 - high), (x + 0.0030, z + 0.0023), (x - 0.0025, z + 0.0023)], 0.0032, 0.0007, (0, s * apart, 0), mat=BRASS)
        V, F = kit.rock((0.0021, 0.0021, 0.0021), 1, 2, rough=0, flats=0)
        p.add(V, F, STRIP, (x - 0.0024, s * apart, z))


def monocle(p, x, z, foot, r=0.0092):
    """... or a ring of brass on a stalk to look through, with four little lights in it."""
    t = np.linspace(0, 2 * math.pi, 25)
    p.tube(np.stack([np.full(25, x), np.cos(t) * r, z + np.sin(t) * r], 1), 0.0014, 6, BRASS, ends=False)
    p.tube(np.stack([np.full(25, x + 0.0014), np.cos(t) * r * 0.88, z + np.sin(t) * r * 0.88], 1), 0.0006, 3, DARK, ends=False)
    p.turned([(0.0052, 0), (0.0052, 0.0022), (0.0030, 0.0040), (0.0022, z - r - foot)], (x, 0, foot), 14, BRASS)
    for a in (0, math.pi / 2, math.pi, -math.pi / 2):
        p.turned([(0.0014, 0.0), (0.0, 0.0010)], (x - 0.0012, math.cos(a) * r, z + math.sin(a) * r), 6, STRIP, (0, -math.pi / 2, 0))


def windows(p, xs, foot, up, wide, rise, half, cross=True):
    """Pointed windows through a frame that is ``half`` thick to each side, light behind them, brass round them and across."""
    for x in xs:
        arch = [(a - wide / 2 + x, foot + up + b) for a, b in kit.pointed(wide, rise, 7)]
        p.slab([(x + wide / 2, foot), *arch[::-1], (x - wide / 2, foot)], 2 * half + 0.0006, 0.0002, mat=LIGHT)
        for s in (-1, 1):
            rim = [(x - wide / 2, foot), *arch, (x + wide / 2, foot), (x - wide / 2, foot)]
            p.tube([(a, s * (half + 0.0004), b) for a, b in rim], wide * 0.088, 5, BRASS, ends=False)
            if cross:
                p.tube([(x, s * (half + 0.0005), foot), (x, s * (half + 0.0005), foot + up + rise * 0.87)], wide * 0.052, 4, BRASS, ends=False)
                p.tube([(x - wide / 2, s * (half + 0.0005), foot + up), (x + wide / 2, s * (half + 0.0005), foot + up)], wide * 0.044, 4, BRASS, ends=False)


def rose(p, x, z, r, half, petals=6, light=LIGHT, sides=(-1, 1)):
    """A round window through a frame: brass round it, and petals of brass before the light."""
    p.turned([(r, -half - 0.0003), (r, half + 0.0003)], (x, 0, z), 24, light, (math.pi / 2, 0, 0))
    for s in sides:
        y = s * (half + 0.0005)
        for q, thick, n, k in ((1.0, 0.075, 25, 5), (0.27, 0.050, 13, 3)):
            t = np.linspace(0, 2 * math.pi, n)
            p.tube(np.stack([x + np.cos(t) * r * q, np.full(n, y), z + np.sin(t) * r * q], 1), r * thick, k, BRASS, ends=False)
        a = np.linspace(-0.5, 0.5, 7)
        for i in range(petals):
            m = 2 * math.pi * (i + 0.5) / petals
            c, d = np.array([math.cos(m), math.sin(m)]), np.array([-math.sin(m), math.cos(m)])
            leaf = r * (0.27 + 0.72 * (1 - (2 * a) ** 2) ** 0.62)[:, None] * c + r * a[:, None] * (2.05 * math.sin(math.pi / petals)) * d * (0.40 + 0.60 * (1 - (2 * a) ** 2))[:, None]
            p.tube(np.stack([x + leaf[:, 0], np.full(7, y), z + leaf[:, 1]], 1), r * 0.048, 3, BRASS, ends=False)


def slits(p, places, low, high, half, wide=0.0042, lean=0.006, mat=DARK):
    """Slots cut through a frame, side by side, leaning."""
    for x in places:
        p.slab([(x, low), (x + wide, low), (x + wide + lean, high), (x + lean, high)], 2 * half + 0.0006, 0.0001, mat=mat)


def plate(p, outline, half, screws=(), curls=(), size=0.0030):
    """Brass let into both sides of a frame that is ``half`` thick there, screwed on and engraved."""
    p.slab(outline, 2 * half + 0.0020, 0.0010, mat=BRASS)
    for s in (-1, 1):
        for x, z in screws:
            screw(p, x, s * (half + 0.0010), z, s, size)
    if curls:
        scrolls(p, half + 0.0012, curls, 0.00055, 24)


def trigger(p, x, z, long=0.025):
    t = np.linspace(0, 1, 9)
    p.tube(np.stack([x + 0.0055 * np.sin(t * 2.2) + 0.0060 * t ** 3, 0 * t, z - long * t], 1), 0.0034 - 0.0012 * t, 8, STEEL)


def spool(p, x, z, half, r=0.0080):
    """The brass pin that something hangs on, right through it."""
    p.turned([(r * 0.90, -half), (r, -half + 0.0008), (r, half - 0.0008), (r * 0.90, half)], (x, 0, z), 18, BRASS, (math.pi / 2, 0, 0))


def ball(p, at, r, mat):
    V, F = kit.rock((r, r, r), 1, 2, rough=0, flats=0)
    p.add(V, F, mat, at)


def horn(p, points, r, mat=BRASS, n=8, rings=0, long=18):
    """A horn along a smooth curve through these points, thick at its root, with ``rings`` round it."""
    from scipy.interpolate import CubicSpline
    P = np.array(points, float)
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, 1, long)
    thick = r * (1 - 0.93 * t ** 1.25) * (1 + (0.07 * np.sin(t * rings * 2 * math.pi) if rings else 0))
    p.tube(CubicSpline(u, P)(t * u[-1]), thick, n, mat)


def beast_shape(P, long=2.3, wide=0.36, deep=0.42, drop=0.30, eyes=0.36, fangs=0.0):
    """The skull of a beast as a distance function, like the raven's: its snout ``long``, so wide and deep at its end, and so far down there."""
    Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
    d = join(d_ball(Q, (0, 0.15, 0.04), (0.82, 1.05, 0.80)), d_limb(Q, (0, -0.55, -0.12), (0, -long + wide, -drop), 0.62, wide), 0.40)
    d = join(d, d_ball(Q, (0, -long + 0.35, -drop + 0.02), (wide * 1.15, 0.50, deep)), 0.18)
    d = join(d, d_limb(Q, (0.50, -0.05, -0.30), (0.56, -1.05, -0.34), 0.15, 0.13), 0.12)                 # cheekbones
    d = join(d, d_limb(Q, (0.34, -0.98, 0.42), (0.74, -0.35, 0.44), 0.14, 0.13), 0.16)                    # brows
    d = cut(d, d_ball(Q, (0.70, -0.72, 0.10), (eyes * 1.15, eyes, eyes * 0.92)), 0.08)
    d = cut(d, d_limb(Q, (0.20, -long - 0.02, -drop + 0.12), (0.15, -long + 0.40, -drop + 0.24), 0.12, 0.07), 0.05)
    d = cut(d, d_ball(Q, (0.92, 0.10, -0.42), (0.34, 0.50, 0.26)), 0.18)                                  # hollows behind the cheeks
    jaw = join(d_limb(Q, (0.42, 0.10, -0.95), (0.16, -long + 0.42, -drop - deep - 0.24), 0.16, 0.14), d_limb(Q, (0.0, -long + 0.42, -drop - deep - 0.24), (0.16, -long + 0.42, -drop - deep - 0.24), 0.15, 0.14), 0.10)
    d = np.minimum(d, join(jaw, d_limb(Q, (0.46, 0.22, -0.30), (0.42, 0.10, -0.95), 0.13, 0.16), 0.10))
    if fangs:
        x, y, z = wide * 0.78, -long + 0.38, -drop - deep * 0.55
        d = np.minimum(d, d_limb(Q, (x, y, z), (x * 0.92, y - 0.03, z - fangs), 0.095, 0.02))
    return d


BEASTS = {"cat": dict(long=1.35, wide=0.40, deep=0.34, drop=0.24, eyes=0.42, fangs=0.62), "ram": dict(long=2.35, wide=0.30, deep=0.36, drop=0.46), "ox": dict(long=2.75, wide=0.46, deep=0.36, drop=0.50, eyes=0.32),
          "jackal": dict(long=2.65, wide=0.21, deep=0.26, drop=0.30, eyes=0.33, fangs=0.40), "dragon": dict(long=2.45, wide=0.38, deep=0.30, drop=0.22, eyes=0.34, fangs=0.55)}


def beast(p, name, at, turn, size, mat=BRASS, faces=1200):
    V, F = graves.kept((name, faces), lambda: kit.carve(lambda P: beast_shape(P, **BEASTS[name]), (-1.3, -3.4, -1.6), (1.3, 1.5, 1.2), 0.05, faces))
    return p.add(V, F, mat, at, turn, size)


def bent(stations, n=20, square=3.4, rise=0.0):
    """Rings down a bar that may bend any way in the gun's own plane, back on itself too: (x, z, half its thickness, half its height[, squareness])."""
    S = [tuple(s) + (square,) * (5 - len(s)) for s in stations]
    C = np.array([(s[0], s[1]) for s in S], float)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    return [np.stack([x - t[1] * r[:, 1], r[:, 0], z + t[0] * r[:, 1]], 1) for (x, z, w, h, q), t in zip(S, T) for r in (rounded(w, h, n, q),)]


def bows(p, path, wide, thick, places, mat=BRASS, more=1.08, long=0.0026):
    """Ribs round a bar: ``path``: its stations, ``places``: at which of them, from 0 to 1."""
    P = np.array([s[:4] for s in path], float)
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))])
    for q in places:
        s = q * u[-1]
        st = []
        for d, k in ((-1.0, 0.95), (-0.72, 1.0), (0.72, 1.0), (1.0, 0.95)):
            at = [np.interp(np.clip(s + d * long, 0, u[-1]), u, P[:, i]) for i in range(4)]
            if s + d * long < 0 or s + d * long > u[-1]:                                    # (past its end: straight on)
                e = (P[1] - P[0]) / u[1] if s + d * long < 0 else (P[-1] - P[-2]) / (u[-1] - u[-2])
                at[0] += e[0] * (s + d * long - np.clip(s + d * long, 0, u[-1])); at[1] += e[1] * (s + d * long - np.clip(s + d * long, 0, u[-1]))
            st.append((at[0], at[1], at[2] * more * k, at[3] * more * k))
        p.loft(bent(st, wide, thick), mat)


def curl(p, at, s, r, thick, turns=1.15, out=0.010, mat=BRASS, start=0.6, rings=8, tall=1.0, n=7):
    """A ram's horn: it curls round beside the head at ``at`` (the root of it), away to the side ``s`` as it goes."""
    t = np.linspace(0, 1, 25)
    a = start + t * turns * 2 * math.pi
    q = r * (1 - 0.62 * t)
    c = np.array([at[0] + math.cos(start) * -r, at[2] - math.sin(start) * r * tall])
    p.tube(np.stack([c[0] + np.cos(a) * q, at[1] + s * out * t ** 1.3, c[1] + np.sin(a) * q * tall], 1), thick * (1 - 0.86 * t ** 1.3) * (1 + 0.08 * np.sin(t * rings * 2 * math.pi)), n, mat)


def skull_lights(p, at, y, r=0.0029):
    for s in (-1, 1):
        ball(p, (at[0], s * y, at[1]), r, STRIP)


def lens(p, x, r, z, way=1, mat=GLASS):
    """A round glass across a tube, bulging the way it looks."""
    p.turned([(r, 0), (r * 0.72, r * 0.16), (r * 0.36, r * 0.25), (0, r * 0.28)], (x, 0, z), 20, mat, (0, way * math.pi / 2, 0))


def butt(p, x, z, half_w, half_h, lean=0.0, mat=BRASS, thick=0.0085):
    """The plate at the end of a stock, against the shoulder."""
    d = lean * half_h
    p.loft(along([(x, z, half_w * 0.96, half_h * 0.97, 3.0), (x - 0.0015, z, half_w * 1.04, half_h * 1.02, 3.0), (x - thick, z - d * 0.0, half_w * 1.04, half_h * 1.02, 3.0), (x - thick - 0.0025, z, half_w * 0.90, half_h * 0.96, 3.0)], 22), mat)


def tracery(p, x0, x1, top, low, bays, thick=0.0050, bow=0.0026):
    """Open work between two bars of iron from x0 back to x1, like the head of a church's window; ``top`` and ``low``: how high they are at x."""
    p.tube([(x, 0, top(x)) for x in np.linspace(x0, x1, 5)], thick, 10, IRON)
    p.tube([(x, 0, low(x)) for x in np.linspace(x0, x1, 5)], thick, 10, IRON)
    for a, b in bays:
        q = kit.pointed(1.0, 0.90, 9)
        x = a + (b - a) * q[:, 0]
        p.tube(np.stack([x, 0 * x, [low(i) + (top(i) - low(i)) * min(1, j / 0.90 * 0.98) for i, j in zip(x, q[:, 1])]], 1), bow, 8, BRASS)
        c = (a + b) / 2
        p.tube([(c, 0, low(c)), (c, 0, low(c) + (top(c) - low(c)) * 0.93)], bow * 0.65, 7, BRASS)


def hold(p, stations, foot, d, size=0.92, inlay=None, n=17, sides=18):
    """A grip of walnut down these stations, with its brass foot."""
    p.loft(along(smooth(stations, n), sides), WALNUT)
    if foot is not None:
        cap(p, foot, d, size)
    if inlay:
        coffins(p, *inlay)
