"""The looter-shooter's guns: the shotgun of the target pictures, and what the other six will share with it.

Every gun is a tomb-maker's machine: black iron, brass and walnut, with glass tubes that hold the gun's own light. The light's
colour is the gun's red, green and blue, so a glance tells what it is good at. x is forward, z up, y to the left; metres.

  guns.py [out.jpg]     a sheet of the shotgun from the side, from above and as the player sees it
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves
import kit
from kit import Piece, rot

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


def shotgun(seed=4):
    """A pump shotgun: eight-sided barrel with a bell muzzle, a brass skull for a hammer."""
    p = Piece(seed)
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
        t = np.linspace(0, 1, 46)                                                         # scrolls cut into the brass
        for cx, cz, r0, w, d in ((-0.021, -0.0035, 0.0078, 1, 11), (0.0055, -0.0015, 0.0098, -1, 11), (0.032, -0.0035, 0.0078, -1, 11)):
            a = t * d * w + 1
            r = r0 * (1 - t * 0.86)
            p.tube(np.stack([cx + np.cos(a) * r, np.full(46, s * 0.0247), cz + np.sin(a) * r], 1), 0.00055, 4, DARK)
        tube_of_light(p, 0.020, 0.150, s * 0.0275, 0.0485)
        p.slab([(0.006, 0.034), (0.164, 0.034), (0.164, 0.063), (0.006, 0.063)], 0.004, 0.0015, (0, s * 0.0215, 0), mat=DARK)
    # the port shells go out of, on the right
    p.slab([(0.068, 0.002), (0.136, 0.002), (0.140, 0.008), (0.140, 0.024), (0.064, 0.024), (0.064, 0.006)], 0.002, 0.0008, (0, -0.0228, 0), mat=DARK)
    p.turned([(0.0085, 0), (0.0088, 0.002), (0.0088, 0.062), (0.0075, 0.066)], (0.070, -0.0195, 0.013), 14, BRASS, ALONG)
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
    p.loft(along(st, 26), WALNUT)
    for x in (0.261, 0.421):
        p.loft(along([(x - 0.004, mz - 0.003, 0.0225, 0.0198), (x - 0.0035, mz - 0.003, 0.0245, 0.0215), (x + 0.0035, mz - 0.003, 0.0245, 0.0215), (x + 0.004, mz - 0.003, 0.0225, 0.0198)], 26, 2.7), BRASS)
    for s in (-1, 1):
        p.slab([(0.150, mz - 0.003), (0.262, mz - 0.003), (0.262, mz + 0.004), (0.150, mz + 0.004)], 0.003, 0.0008, (0, s * 0.0185, 0), mat=STEEL)
    # the grip: walnut, turning down and ending in a beak, a brass cap with a ring on it
    st = smooth([(-0.046, 0.034, 0.0205, 0.0290, 3.0), (-0.062, 0.025, 0.0192, 0.0265, 2.6), (-0.080, 0.004, 0.0176, 0.0225, 2.3), (-0.092, -0.024, 0.0170, 0.0205, 2.2),
                 (-0.101, -0.054, 0.0178, 0.0205, 2.2), (-0.112, -0.082, 0.0196, 0.0225, 2.3), (-0.128, -0.106, 0.0205, 0.0240, 2.3)], 30)
    p.loft(along(st, 24), WALNUT)
    end, d = np.array([-0.128, 0, -0.106]), kit.unit([-0.62, 0, -0.78])
    turn = np.stack([np.cross([0, 1, 0], d), [0, 1, 0], d], 1)
    p.turned([(0.0222, -0.006), (0.0232, -0.004), (0.0232, 0.002), (0.0215, 0.006), (0.0160, 0.012), (0.0080, 0.016), (0.0050, 0.018), (0.0050, 0.022), (0.0, 0.023)], end, 24, BRASS, turn, squash=(1.1, 0.93))
    q = end + d * 0.029
    p.tube([q + 0.0095 * (math.cos(t) * d + math.sin(t) * np.array([0, 1, 0])) for t in np.linspace(0, 2 * math.pi, 19)], 0.0016, 6, BRASS, ends=False)
    for s in (-1, 1):                                                                     # a coffin of brass let into each side of the grip
        c = [(0.0, 0.017), (0.0055, 0.0155), (0.0075, 0.007), (0.0045, -0.016), (-0.0045, -0.016), (-0.0075, 0.007), (-0.0055, 0.0155)]
        p.slab(c, 0.0016, 0.0005, (-0.0955, s * 0.0173, -0.036), (0, 0.30, 0), BRASS)
    # guard, trigger
    g = smooth([(0.045, -0.020, 0, 0), (0.040, -0.034, 0, 0), (0.016, -0.050, 0, 0), (-0.014, -0.051, 0, 0), (-0.036, -0.040, 0, 0), (-0.048, -0.022, 0, 0), (-0.070, -0.012, 0, 0), (-0.098, -0.020, 0, 0)], 26)
    V, F = kit.sweep([(-0.0055, -0.0016), (0.0055, -0.0016), (0.0055, 0.0016), (-0.0055, 0.0016)], np.stack([g[:, 0], 0 * g[:, 0], g[:, 1]], 1), up=(0.02, 0, 1))
    p.add(V, F, BRASS, N=kit._facet(V, F))
    p.tube([(-0.004, 0, -0.018), (-0.001, 0, -0.026), (0.001, 0, -0.034), (0.006, 0, -0.041)], [0.0036, 0.0030, 0.0028, 0.0022], 8, STEEL)
    # the hammer: a brass skull that looks back at whoever holds the gun
    p.tube([(-0.034, 0, 0.064), (-0.046, 0, 0.074), (-0.050, 0, 0.086), (-0.049, 0, 0.099)], [0.0070, 0.0058, 0.0050, 0.0050], 10, STEEL)
    graves.skull(p, (-0.050, 0, 0.1005), (0.10, 0, -math.pi / 2), 0.165, BRASS, faces=1400, jaw=False)
    for s in (-1, 1):
        V, F = kit.rock((0.0042, 0.0042, 0.0042), 1, 2, rough=0, flats=0)
        p.add(V, F, STRIP, (-0.0612, s * 0.0050, 0.1000))
    return p


def loot(at, rgb, turn=math.pi - 0.42):
    """A gun someone left: it floats, turns, and lights the stones under it in its own colour."""
    p = shotgun(7)
    ob = p.make("loot", materials(rgb, "loot"), at, (0.16, -0.22, turn))
    c = linear(rgb)
    kit.lamp((at[0], at[1] - 0.1, at[2] - 0.12), c, 15, 0.12)
    return ob, (tuple(at), c, 15.0)


def sheet(out):
    from PIL import Image
    kit.fresh()
    p = shotgun()
    kit.log("shotgun", p.triangles(), "triangles")
    gun = p.make("shotgun", materials((90, 210, 230)))
    kit.sky((0.16, 0.18, 0.22), 1.0)
    kit.lamp((0.4, 1.2, 1.3), (1.0, 0.82, 0.62), 22, 0.35)
    kit.lamp((-0.8, 0.6, 0.5), (0.5, 0.65, 1.0), 9, 0.3)
    kit.lamp((0.2, -1.0, 0.8), (0.6, 0.75, 1.0), 16, 0.3)
    f = Piece(1)
    f.add([(-3, 0.5, -3), (3, 0.5, -3), (3, 0.5, 3), (-3, 0.5, 3)], [(0, 1, 2, 3)])
    shots = []
    for i, (at, to, fov) in enumerate((((0.13, 1.25, 0.12), (0.13, 0, 0.015), 50), ((-0.33, 0.115, 0.215), (0.30, -0.01, 0.03), 62), ((0.05, 0.42, 0.20), (0.07, 0, 0.03), 46))):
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
    sheet(sys.argv[1] if len(sys.argv) > 1 else "/tmp/shotgun.jpg")
