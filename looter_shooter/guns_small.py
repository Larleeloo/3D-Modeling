"""The looter-shooter's small guns in parts: the pistol and the submachine gun. How they go together: guns.py; what with: gunsmith.py.

Every part is made in its gun's own place, so that any barrel goes with any frame. ``m``: what of it moves, a piece of its own each
(``slides``: the bolt; ``hammer``: which turns about ``hangs``).
"""
import math

import numpy as np

import kit
from gunsmith import *
from gunsmith import ALONG, BRASS, DARK, GLASS, IRON, LEATHER, LIGHT, STEEL, STRIP, WALNUT

# ------------------------------------------------------------------------------------------------------------- the pistol
# A duelling pistol grown into a machine: an eight-sided barrel, chapel windows full of light down each side, a bolt that runs back
# out of it, a raven's skull for a hammer; its magazine is an hourglass in a cage of brass before the guard.

PZ = 0.046                                                                                    # the height of its barrel
PX, PTOP = 0.0745, -0.0180                                                                    # where its magazine hangs


def pistol_works(p, m):
    """What both its frames have: the port on the right, the bolt behind it with ears to pull it by, the hammer, the guard, the trigger, the neck of the magazine."""
    bolt, hammer = m["slides"], m["hammer"]
    p.slab([(0.008, 0.0500), (0.054, 0.0500), (0.056, 0.0530), (0.056, 0.0585), (0.006, 0.0585), (0.006, 0.0530)], 0.0012, 0.0004, (0, -0.0170, 0), mat=DARK)
    p.turned([(0.0126, 0.0), (0.0150, 0.0), (0.0157, 0.0012), (0.0157, 0.0036), (0.0142, 0.0052), (0.0126, 0.0056), (0.0122, 0.004)], (-0.0568, 0, PZ), 24, BRASS, (0, -math.pi / 2, 0))
    p.turned([(0.0122, 0), (0.0122, 0.030), (0.0, 0.030)], (-0.0565, 0, PZ), 20, DARK, ALONG)
    bolt.turned([(0.0106, -0.040), (0.0106, 0.0075), (0.0100, 0.0082)], (-0.0565, 0, PZ), 22, STEEL, (0, -math.pi / 2, 0))
    ribs = [q for i in range(4) for q in ((0.0128, 0.0091 + i * 0.0020), (0.0128, 0.0100 + i * 0.0020), (0.0121, 0.0105 + i * 0.0020))]
    bolt.turned([(0.0100, 0.0078), (0.0124, 0.0080), *ribs, (0.0126, 0.0172), (0.0112, 0.0190), (0.0060, 0.0200), (0.0056, 0.0192), (0.0, 0.0192)], (-0.0565, 0, PZ), 24, BRASS, (0, -math.pi / 2, 0))
    bolt.turned([(0.0052, 0.0194), (0.0040, 0.0206), (0.0, 0.0212)], (-0.0565, 0, PZ), 16, STRIP, (0, -math.pi / 2, 0))
    for s in (-1, 1):
        ear = [(-0.0060, -0.0045), (0.0060, -0.0045), (0.0060, 0.0045), (0.0, 0.0062), (-0.0060, 0.0045)]
        bolt.slab(ear, 0.0085, 0.0014, (-0.0700, s * 0.0162, PZ), (0, 0, 0), IRON)
        for k in (-1, 0, 1):
            bolt.block((0.0009, 0.0010, 0.0075), (-0.0700 + k * 0.0030, s * 0.0206, PZ), 0.0003, mat=IRON)
    p.turned([(0.0145, 0.004), (0.0205, 0.003), (0.0212, 0.0005), (0.0212, -0.0025), (0.0198, -0.0040), (0.0150, -0.0042)], (PX, 0, PTOP), 26, BRASS)
    guard(p, ((0.047, -0.010), (0.045, -0.022), (0.030, -0.038), (0.004, -0.041), (-0.018, -0.034), (-0.031, -0.018), (-0.050, -0.010), (-0.074, -0.018)), 0.0048, 0.0015)
    trigger(p, 0.007, -0.007)
    # the hammer behind the bolt: a raven's skull, its beak to cock it by
    hammer.tube([(-0.0560, 0, 0.0100), (-0.0730, 0, 0.0170), (-0.0835, 0, 0.0300), (-0.0865, 0, 0.0440), (-0.0860, 0, 0.0560)], [0.0062, 0.0056, 0.0048, 0.0042, 0.0044], 10, STEEL)
    hammer.turned([(0.0068, -0.0075), (0.0074, -0.0068), (0.0074, 0.0068), (0.0068, 0.0075)], (-0.0560, 0, 0.0100), 16, BRASS, (math.pi / 2, 0, 0))
    raven(hammer, (-0.0850, 0, 0.0625), (0.12, 0, -math.pi / 2), 0.0098, BRASS)
    for s in (-1, 1):
        ball(hammer, (-0.0905, s * 0.0056, 0.0632), 0.0030, STRIP)
    rail(p, -0.036, 0.1005, 0.0692, 0.0686, 0.004, (-0.0205, 0.0157, 0.0519, 0.0881))


def pistol_chapel(p, m):
    """Three pointed windows, brass under them with spirals cut into it."""
    p.slab([(-0.058, 0.020), (-0.050, -0.002), (-0.036, -0.010), (0.049, -0.010), (0.053, -0.018), (0.097, -0.018), (0.102, -0.010), (0.104, 0.050), (0.096, 0.0615), (0.010, 0.0640), (-0.038, 0.0640), (-0.054, 0.0570), (-0.058, 0.0440)],
           0.0340, 0.0052, mat=IRON, steps=3)
    windows(p, (-0.012, 0.012, 0.036), 0.0185, 0.0150, 0.0125, 0.0115, 0.0170)
    plate(p, [(-0.040, -0.0055), (0.046, -0.0055), (0.052, 0.0000), (0.052, 0.0080), (0.046, 0.0135), (-0.040, 0.0135), (-0.046, 0.0080), (-0.046, 0.0000)], 0.0170, ((-0.041, 0.0040), (0.0475, 0.0040)),
          ((-0.024, 0.0040, 0.0066, 1), (-0.004, 0.0040, 0.0074, -1), (0.017, 0.0040, 0.0074, 1), (0.036, 0.0040, 0.0062, -1)), 0.0027)
    for s in (-1, 1):
        for x, z in ((0.078, 0.046), (0.078, -0.006), (-0.044, 0.044)):
            screw(p, x, s * 0.0170, z, s, 0.0036)
        p.slab([(0.060, 0.004), (0.092, 0.004), (0.095, 0.012), (0.095, 0.031), (0.060, 0.031), (0.057, 0.012)], 0.0012, 0.0005, (0, s * 0.0171, 0), mat=BRASS)
        q = kit.pointed(0.018, 0.015, 7)
        p.slab([(0.085, 0.0075), *[(0.067 + a, 0.0125 + b) for a, b in q][::-1], (0.067, 0.0075)], 0.0012, 0.0003, (0, s * 0.0174, 0), mat=DARK)
    pistol_works(p, m)


def pistol_quick(p, m):
    """A round window, and slots before it with the light behind them: more for a gun that is in a hurry."""
    p.slab([(-0.054, 0.022), (-0.047, -0.001), (-0.034, -0.010), (0.049, -0.010), (0.053, -0.018), (0.097, -0.018), (0.108, -0.006), (0.113, 0.014), (0.106, 0.027), (0.106, 0.0530), (0.092, 0.0625), (0.010, 0.0640), (-0.034, 0.0640), (-0.052, 0.0560), (-0.057, 0.0430)],
           0.0340, 0.0060, mat=IRON, steps=3)
    rose(p, -0.0135, 0.0325, 0.0150, 0.0170, 6)
    slits(p, (0.0120, 0.0210, 0.0300, 0.0390), 0.0190, 0.0450, 0.0170, 0.0040, 0.0075, LIGHT)
    for s in (-1, 1):
        p.tube([(0.0075, s * 0.0172, 0.0168), (0.0480, s * 0.0172, 0.0168), (0.0535, s * 0.0172, 0.0320), (0.0560, s * 0.0172, 0.0472), (0.0150, s * 0.0172, 0.0472)], 0.0010, 5, BRASS)
        coffin = [(0.0, 0.017), (0.0060, 0.0150), (0.0085, 0.0065), (0.0050, -0.016), (-0.0050, -0.016), (-0.0085, 0.0065), (-0.0060, 0.0150)]
        p.slab([(a * 0.92, b * 0.92) for a, b in coffin], 0.0018, 0.0006, (0.0790, s * 0.0172, 0.0140), None, BRASS)
        p.slab([(a * 0.50, b * 0.62) for a, b in coffin], 0.0018, 0.0003, (0.0790, s * 0.0176, 0.0135), None, DARK)
        for x, z in ((0.0790, 0.0460), (0.0960, 0.0020), (-0.0420, 0.0500)):
            screw(p, x, s * 0.0170, z, s, 0.0034)
    plate(p, [(-0.034, -0.0060), (0.040, -0.0060), (0.051, 0.0035), (0.040, 0.0125), (-0.034, 0.0125), (-0.046, 0.0035)], 0.0170, ((-0.037, 0.0035), (0.0425, 0.0035)),
          ((-0.0185, 0.0033, 0.0064, 1), (0.0030, 0.0033, 0.0070, -1), (0.0240, 0.0033, 0.0064, 1)), 0.0026)
    pistol_works(p, m)


def pistol_barrel(p, x8, muzzle, end, rings, sight):
    eight(p, 0.098, x8, 0.0142, PZ)
    for x, r, w in rings:
        band(p, x, r, w, PZ)
    posts = [x for x in np.arange(0.116, sight + 0.004, 0.0215)]
    rail(p, 0.0995, sight + 0.008, 0.0686, 0.0682, 0.0068, [x for x in (0.1243, 0.1605, 0.1967, 0.2329) if x < sight - 0.006], posts=posts)
    bead(p, sight, 0.0762)
    return end


def pistol_short(p, m):
    pistol_barrel(p, 0.146, None, 0.2, ((0.1065, 0.0176, 0.0090), (0.1490, 0.0160, 0.0090)), 0.168)
    p.turned([(0.0126, 0.145), (0.0126, 0.155)], (0, 0, PZ), 26, IRON, ALONG)
    bell(p, 0.150, 0.0122, PZ, 0.62, 1.15)


def pistol_middle(p, m):
    pistol_barrel(p, 0.170, None, 0.242, ((0.1065, 0.0176, 0.0090), (0.1725, 0.0158, 0.0100), (0.2110, 0.0130, 0.0070)), 0.206)
    bell(p, 0.172, 0.0112, PZ)


def pistol_long(p, m):
    pistol_barrel(p, 0.206, None, 0.30, ((0.1065, 0.0176, 0.0090), (0.2085, 0.0156, 0.0095), (0.2620, 0.0132, 0.0070)), 0.257)
    p.turned([(0.0110, 0.205), (0.0104, 0.268)], (0, 0, PZ), 26, IRON, ALONG)
    crown(p, 0.266, 0.0112, PZ, 7, 0.0085)
    # a rod of brass under it, as if to ram it with
    p.turned([(0.0036, 0.100), (0.0036, 0.236), (0.0050, 0.238), (0.0056, 0.242), (0.0034, 0.247), (0.0044, 0.251), (0.0, 0.256)], (0, 0, 0.0270), 12, BRASS, ALONG)
    for x in (0.150, 0.2085):
        p.slab([(x - 0.004, 0.0225), (x + 0.004, 0.0225), (x + 0.003, 0.0350), (x - 0.003, 0.0350)], 0.0095, 0.0014, mat=IRON)


def pistol_grip(p, stations, foot, d, size, inlay=None):
    p.loft(along(smooth(stations, 20), 20), WALNUT)
    if size:
        cap(p, foot, d, size)
    if inlay:
        coffins(p, *inlay)


def pistol_club(p, m):
    """Heavy and straight, a pommel of brass at its foot to hit with."""
    pistol_grip(p, [(-0.036, 0.024, 0.0165, 0.0255, 3.4), (-0.050, 0.010, 0.0160, 0.0230, 3.2), (-0.061, -0.011, 0.0157, 0.0206, 3.0), (-0.068, -0.036, 0.0159, 0.0202, 3.0), (-0.075, -0.062, 0.0166, 0.0206, 3.0), (-0.081, -0.082, 0.0172, 0.0212, 2.8)],
                None, None, 0)
    d = kit.unit((-0.27, 0, -0.96))
    turn = np.stack([np.cross([0, 1, 0], d), [0, 1, 0], d], 1)
    p.turned([(0.0205, -0.0050), (0.0218, -0.0030), (0.0218, 0.0020), (0.0180, 0.0050), (0.0172, 0.0080), (0.0215, 0.0130), (0.0238, 0.0200), (0.0230, 0.0275), (0.0185, 0.0340), (0.0105, 0.0375), (0.0050, 0.0385), (0.0, 0.0385)], (-0.0815, 0, -0.0835), 26, BRASS, turn, squash=(1.0, 0.92))
    for x, z, w, h in ((-0.0625, -0.0165, 0.0168, 0.0214), (-0.0735, -0.0560, 0.0174, 0.0214)):
        t = np.array([0.27, 0.96]) * 0.0034
        p.loft(along([(x + t[0], z + t[1], w * 0.94, h * 0.95, 3.0), (x + t[0] * 0.8, z + t[1] * 0.8, w, h, 3.0), (x - t[0] * 0.8, z - t[1] * 0.8, w, h, 3.0), (x - t[0], z - t[1], w * 0.94, h * 0.95, 3.0)], 24), BRASS)


def pistol_beak(p, m):
    pistol_grip(p, [(-0.036, 0.024, 0.0160, 0.0250, 3.0), (-0.049, 0.011, 0.0154, 0.0225, 2.6), (-0.061, -0.011, 0.0148, 0.0195, 2.3), (-0.069, -0.036, 0.0150, 0.0186, 2.2),
                    (-0.077, -0.062, 0.0162, 0.0196, 2.2), (-0.087, -0.084, 0.0178, 0.0216, 2.3), (-0.094, -0.096, 0.0184, 0.0224, 2.3)], (-0.0945, 0, -0.0965), (-0.55, 0, -0.84), 0.90, ((-0.0715, -0.042), 0.0152, 0.28, 0.88))


def pistol_curl(p, m):
    """Slim, bent back like a bird's head, bound with leather, a vein of light down each side."""
    st = [(-0.036, 0.024, 0.0158, 0.0240, 2.7), (-0.049, 0.011, 0.0148, 0.0212, 2.4), (-0.060, -0.011, 0.0143, 0.0186, 2.2), (-0.067, -0.036, 0.0145, 0.0178, 2.1), (-0.077, -0.060, 0.0152, 0.0186, 2.1), (-0.092, -0.077, 0.0150, 0.0186, 2.1), (-0.109, -0.084, 0.0132, 0.0160, 2.1)]
    pistol_grip(p, st, (-0.1095, 0, -0.0842), (-0.95, 0, -0.30), 0.70)
    s = smooth(st, 40)
    for i in range(5):
        k = 13 + i * 2
        q = s[k]
        t = kit.unit((s[k + 1][0] - s[k - 1][0], 0, s[k + 1][1] - s[k - 1][1]))[[0, 2]] * 0.0021
        p.loft(along([(q[0] - t[0], q[1] - t[1], q[2] * 0.99, q[3] * 0.99), (q[0] - t[0] * 0.5, q[1] - t[1] * 0.5, q[2] * 1.055, q[3] * 1.045), (q[0] + t[0] * 0.5, q[1] + t[1] * 0.5, q[2] * 1.055, q[3] * 1.045), (q[0] + t[0], q[1] + t[1], q[2] * 0.99, q[3] * 0.99)], 24, 2.2), LEATHER)
    for side in (-1, 1):
        p.tube([(q[0], side * (q[2] + 0.0001), q[1] + 0.001) for q in s[24:39]], 0.0011, 6, STRIP)
        p.tube([(q[0], side * (q[2] + 0.0001), q[1] + 0.001) for q in s[3:11]], 0.0011, 6, STRIP)


def hourglass(p, bulbs, foot):
    """The pistol's magazine: brass above and below, three posts, bulbs of glass with the light run down into the lower ones."""
    x, top = PX, PTOP
    p.turned([(0.0, 0.020), (0.0098, 0.020), (0.0112, 0.0185), (0.0112, -0.004), (0.0186, -0.0046), (0.0198, -0.0060), (0.0198, -0.0084), (0.0186, -0.0100), (0.0120, -0.0108)], (x, 0, top), 20, BRASS)
    m, h = (top - 0.0105 + foot + 0.0105) / 2, (top - foot - 0.0210) / 2
    u = np.linspace(-1, 1, 8 * bulbs + 4)
    a = 0.59 + (u + 1) / 2 * (math.pi * bulbs - 1.18)
    r = 0.0026 + 0.0128 * np.abs(np.sin(a)) ** 0.92
    p.turned(np.stack([r, u * h], 1), (x, 0, m), 20, GLASS)
    for i in range(bulbs):                                                                    # (what is in the highest one has begun to run out)
        full = 0.62 if i == bulbs - 1 and bulbs > 1 else 0.96
        v = np.linspace(0.10, full, 8)
        b = math.pi * (i + v)
        keep = (b >= 0.50) & (b <= math.pi * bulbs - 0.50)
        b = b[keep]
        z = ((b - 0.59) / (math.pi * bulbs - 1.18) * 2 - 1) * h
        q = (0.0026 + 0.0128 * np.abs(np.sin(b)) ** 0.92) * 0.81
        p.turned([(0.0, z[0] - 0.0006), *zip(q, z), (0.0, z[-1] + 0.0006)], (x, 0, m), 12, LIGHT)
    p.turned([(0.0105, 0.0098), (0.0186, 0.0092), (0.0198, 0.0076), (0.0198, 0.0050), (0.0180, 0.0032), (0.0120, 0.0020), (0.0060, 0.0002), (0.0044, -0.0030), (0.0058, -0.0056), (0.0040, -0.0082), (0.0, -0.0090)], (x, 0, foot), 20, BRASS)
    for a in (0.35, 0.35 + 2 * math.pi / 3, 0.35 - 2 * math.pi / 3):
        z = np.linspace(top - 0.0095, foot + 0.0090, 15)
        w = np.linspace(-1, 1, 15)
        p.tube(np.stack([np.full(15, x + math.cos(a) * 0.0172), np.full(15, math.sin(a) * 0.0172), z], 1), 0.0014 + 0.0010 * (np.abs(w) < 0.10) + 0.0006 * (np.abs(np.abs(w) - 0.86) < 0.08), 6, BRASS)
    for i in range(1, bulbs):
        z = ((math.pi * i - 0.59) / (math.pi * bulbs - 1.18) * 2 - 1) * h
        p.turned([(0.0036, 0.0011), (0.0050, 0.0007), (0.0052, 0.0), (0.0050, -0.0007), (0.0036, -0.0011)], (x, 0, m + z), 18, BRASS)


PISTOL = {
    "frame": (pistol_chapel, pistol_quick),
    "barrel": (pistol_short, pistol_middle, pistol_long),
    "stock": (pistol_club, pistol_beak, pistol_curl),
    "magazine": (lambda p, m: hourglass(p, 1, -0.0660), lambda p, m: hourglass(p, 2, -0.1010), lambda p, m: hourglass(p, 3, -0.1330)),
    "sights": (lambda p, m: notch(p, -0.0320, 0.0742), lambda p, m: monocle(p, -0.0320, 0.0772, 0.0685))}


# ------------------------------------------------------------------------------------------------------ the submachine gun
# Short, and round where the others are long: under it hangs a drum like a church's rose window, full of cartridges and light. A
# jacket with holes round its barrel, a second grip to hold it down by, a cat's skull for a hammer.

SZ = 0.048
SX, STOP = 0.1030, -0.0200                                                                     # where its drum hangs


def smg_works(p, m):
    knob, hammer = m["slides"], m["hammer"]
    # the slot its bolt runs in, and the knob on it
    p.slab([(-0.034, 0.0545), (0.070, 0.0545), (0.072, 0.0570), (0.070, 0.0595), (-0.034, 0.0595), (-0.036, 0.0570)], 0.0386, 0.0002, mat=DARK)
    p.slab([(-0.039, 0.0525), (0.075, 0.0525), (0.077, 0.0570), (0.075, 0.0615), (-0.039, 0.0615), (-0.041, 0.0570)], 0.0378, 0.0002, mat=BRASS)
    knob.turned([(0.0024, -0.004), (0.0024, 0.0060), (0.0056, 0.0066), (0.0066, 0.0082), (0.0066, 0.0120), (0.0056, 0.0138), (0.0028, 0.0146), (0.0, 0.0146)], (0.0620, 0.0190, 0.0570), 18, BRASS, (-math.pi / 2, 0, 0))
    ball(knob, (0.0620, 0.0337, 0.0570), 0.0026, STRIP)
    knob.block((0.0150, 0.0030, 0.0036), (0.0600, 0.0186, 0.0570), 0.0008, mat=STEEL)
    # the grip, its foot, the guard, the trigger
    p.loft(along(smooth([(-0.040, 0.012, 0.0165, 0.0240, 3.0), (-0.052, -0.003, 0.0158, 0.0220, 2.6), (-0.062, -0.022, 0.0150, 0.0196, 2.3), (-0.070, -0.046, 0.0152, 0.0188, 2.2), (-0.078, -0.070, 0.0163, 0.0198, 2.2), (-0.087, -0.090, 0.0178, 0.0216, 2.3), (-0.0925, -0.101, 0.0183, 0.0222, 2.3)], 17), 18), WALNUT)
    cap(p, (-0.0930, 0, -0.1015), (-0.50, 0, -0.87), 0.90)
    coffins(p, (-0.0725, -0.050), 0.0154, 0.28, 0.85)
    guard(p, ((0.054, -0.014), (0.051, -0.028), (0.034, -0.043), (0.006, -0.046), (-0.018, -0.039), (-0.033, -0.024), (-0.052, -0.016), (-0.072, -0.023)), 0.0050, 0.0015)
    trigger(p, 0.006, -0.011)
    # the neck its drum hangs from
    p.slab([(SX - 0.029, STOP + 0.007), (SX + 0.029, STOP + 0.007), (SX + 0.029, STOP - 0.0015), (SX + 0.025, STOP - 0.0045), (SX - 0.025, STOP - 0.0045), (SX - 0.029, STOP - 0.0015)], 0.0420, 0.0022, mat=BRASS)
    # an arm under the barrel, and the second grip
    p.slab([(0.136, 0.0020), (0.222, 0.0100), (0.226, 0.0180), (0.216, 0.0250), (0.150, 0.0270), (0.136, 0.0200)], 0.0170, 0.0030, mat=IRON)
    t = np.linspace(0, 1, 28)
    r = 0.0142 + 0.0020 * np.sin(t * math.pi * 0.9 + 0.35) - 0.0012 * (0.5 + 0.5 * np.cos(t * 9 * 2 * math.pi)) ** 3 * ((t > 0.12) & (t < 0.86))
    p.turned(np.stack([r, -t * 0.0700], 1)[::-1], (0.2050, 0, 0.0100), 14, WALNUT, (0, 0.10, 0), squash=(1.12, 1.0))
    p.turned([(0.0120, 0.0), (0.0172, 0.001), (0.0178, 0.004), (0.0165, 0.008), (0.0150, 0.009)], (0.2050, 0, 0.0050), 24, BRASS, (0, 0.10, 0), squash=(1.12, 1.0))
    p.turned([(0.0, -0.0150), (0.0045, -0.0145), (0.0055, -0.0120), (0.0040, -0.0095), (0.0120, -0.0070), (0.0172, -0.0020), (0.0172, 0.0010), (0.0150, 0.0025)], (0.1978, 0, -0.0600), 24, BRASS, (0, 0.10, 0), squash=(1.12, 1.0))
    # the hammer: a cat's skull that looks back at whoever holds the gun
    hammer.tube([(-0.0560, 0, 0.0640), (-0.0670, 0, 0.0690), (-0.0725, 0, 0.0750)], [0.0060, 0.0050, 0.0042], 10, STEEL)
    beast(hammer, "cat", (-0.0715, 0, 0.0790), (0.10, 0, -math.pi / 2), 0.0098)
    for s in (-1, 1):
        ball(hammer, (-0.0775, s * 0.0060, 0.0806), 0.0029, STRIP)
        horn(hammer, [(-0.0650, s * 0.0058, 0.0850), (-0.0640, s * 0.0085, 0.0905), (-0.0655, s * 0.0105, 0.0950)], 0.0036, n=6, long=7)                # (an ear)
    rail(p, -0.046, 0.146, 0.0800, 0.0800, 0.003, (-0.030, 0.004, 0.038, 0.072, 0.106, 0.138))


def smg_rose(p, m):
    """A round window in its side, brass plates before and behind."""
    p.slab([(-0.068, 0.018), (-0.058, -0.007), (-0.042, -0.014), (0.060, -0.014), (0.068, -0.020), (0.138, -0.020), (0.148, -0.010), (0.154, 0.004), (0.154, 0.060), (0.144, 0.0705), (0.100, 0.0745), (-0.036, 0.0745), (-0.058, 0.0690), (-0.068, 0.0540)], 0.0370, 0.0060, mat=IRON, steps=3)
    rose(p, 0.0180, 0.0230, 0.0215, 0.0185, 8)
    for x0, x1 in ((-0.056, -0.012), (0.048, 0.092)):
        plate(p, [(x0 + 0.004, 0.008), (x1 - 0.004, 0.008), (x1, 0.013), (x1, 0.034), (x1 - 0.004, 0.039), (x0 + 0.004, 0.039), (x0, 0.034), (x0, 0.013)], 0.0185, ((x0 + 0.006, 0.0135), (x1 - 0.006, 0.0135), (x0 + 0.006, 0.0335), (x1 - 0.006, 0.0335)),
              (((x0 + x1) / 2, 0.0235, 0.0105, 1),), 0.0022)
    slits(p, (0.1060, 0.1150, 0.1240, 0.1330), 0.0100, 0.0440, 0.0185, 0.0040, 0.0060)
    for s in (-1, 1):
        for x, z in ((0.1050, 0.0555), (0.1430, 0.0555), (0.0800, -0.0080), (0.1280, -0.0080), (-0.0360, -0.0040)):
            screw(p, x, s * 0.0185, z, s, 0.0032)
    smg_works(p, m)


def smg_vents(p, m):
    """Slots all along it, with light behind them."""
    p.slab([(-0.066, 0.020), (-0.056, -0.006), (-0.040, -0.014), (0.060, -0.014), (0.068, -0.020), (0.138, -0.020), (0.150, -0.012), (0.166, 0.010), (0.166, 0.040), (0.150, 0.0640), (0.110, 0.0745), (-0.034, 0.0745), (-0.058, 0.0660), (-0.068, 0.0480)], 0.0370, 0.0075, mat=IRON, steps=3)
    slits(p, np.arange(-0.040, 0.086, 0.0125), 0.0080, 0.0440, 0.0185, 0.0050, 0.0085, LIGHT)
    for s in (-1, 1):
        for z in (0.0060, 0.0460):
            p.tube([(-0.046, s * 0.0186, z), (0.098, s * 0.0186, z)], 0.0013, 6, BRASS)
        p.slab([(0.104, -0.006), (0.140, -0.006), (0.152, 0.012), (0.152, 0.036), (0.142, 0.050), (0.110, 0.050), (0.110, 0.030)], 0.0016, 0.0006, (0, s * 0.0188, 0), mat=BRASS)
        for x, z in ((0.1100, 0.0000), (0.1445, 0.0140), (0.1430, 0.0350), (0.1165, 0.0440)):
            screw(p, x, s * 0.0196, z, s, 0.0026)
        screw(p, -0.0500, s * 0.0185, 0.0480, s, 0.0034)
    scrolls(p, 0.0198, ((0.1280, 0.0230, 0.0105, 1),))
    smg_works(p, m)


def jacket(p, x0, x1, r, z, rows=8, step=0.0165, hole=0.0044, long=1.55, mat=DARK, first=0.7):
    """An iron sleeve round a barrel, with holes for its heat."""
    p.turned([(r * 0.90, x0), (r, x0 + 0.0015), (r, x1 - 0.0015), (r * 0.90, x1)], (0, 0, z), 30, IRON, ALONG)
    t = 2 * np.pi * np.arange(10) / 10
    for i, x in enumerate(np.arange(x0 + step * first, x1 - step * 0.55, step)):
        for k in range(rows):
            a = 2 * math.pi * (k + 0.5 * (i % 2)) / rows + np.sin(t) * hole / r
            p.add(np.stack([x + np.cos(t) * hole * long, np.cos(a) * (r + 0.0003), z + np.sin(a) * (r + 0.0003)], 1), [tuple(range(10))[::-1]], mat, N=np.stack([0 * a, np.cos(a), np.sin(a)], 1))


def tower(p, x, z0, z, mat=IRON):
    """What carries the front sight over a barrel: z0: where it stands."""
    p.slab([(x - 0.0120, z0), (x + 0.0070, z0), (x + 0.0030, z - 0.0085), (x - 0.0045, z - 0.0085)], 0.0062, 0.0014, mat=mat)
    bead(p, x - 0.001, z)


def smg_short(p, m):
    jacket(p, 0.150, 0.262, 0.0185, SZ)
    for x in (0.1575, 0.2590):
        band(p, x, 0.0208, 0.0105, SZ)
    p.turned([(0.0125, 0.258), (0.0125, 0.272)], (0, 0, SZ), 24, IRON, ALONG)
    bell(p, 0.266, 0.0120, SZ, 0.72, 1.1)
    tower(p, 0.2500, 0.0640, 0.0885)


def smg_middle(p, m):
    jacket(p, 0.150, 0.302, 0.0185, SZ)
    for x in (0.1575, 0.2280, 0.2990):
        band(p, x, 0.0208, 0.0105, SZ)
    p.turned([(0.0125, 0.298), (0.0125, 0.318)], (0, 0, SZ), 24, STEEL, ALONG)
    brake(p, 0.3140, 0.0125, SZ, 3)
    tower(p, 0.2890, 0.0640, 0.0885)


def smg_long(p, m):
    jacket(p, 0.150, 0.336, 0.0178, SZ, 7, 0.0190, 0.0052, 1.5, LIGHT)
    for x in (0.1575, 0.2140, 0.2710, 0.3330):
        band(p, x, 0.0202, 0.0090, SZ)
    prongs(p, 0.3340, 0.0150, SZ, 5, 0.0480)
    tower(p, 0.3230, 0.0640, 0.0885, BRASS)


def drum(p, r, half, petals, load=10):
    """The submachine gun's magazine: a wheel with a rose window in each side, cartridges round its hub."""
    x, z, turn = SX, STOP - 0.0080 - r, (math.pi / 2, 0, 0)
    p.slab([(x - 0.0185, STOP + 0.0140), (x + 0.0185, STOP + 0.0140), (x + 0.0205, z + r * 0.72), (x - 0.0205, z + r * 0.72)], 0.0300, 0.0030, mat=STEEL)
    side = [(r * 0.84, half - 0.0050), (r * 0.86, half), (r * 0.965, half - 0.0004), (r, half - 0.0026), (r, half - 0.0056), (r * 0.955, half - 0.0070)]
    p.turned([(a, -b) for a, b in side] + side[::-1], (x, 0, z), 34, BRASS, turn)
    p.turned([(r * 0.962, -half * 0.52), (r * 0.985, -half * 0.44), (r * 0.985, half * 0.44), (r * 0.962, half * 0.52)], (x, 0, z), 34, IRON, turn)
    for i in range(12):
        a = 2 * math.pi * i / 12
        c, s = math.cos(a), math.sin(a)
        V, F = kit.lathe([(0.0032, 0), (0.0030, 0.0012), (0.0, 0.0026)], 6)
        p.add(V, F, BRASS, (x + c * r * 0.984, 0, z + s * r * 0.984), np.stack([[0, 1, 0], np.cross([c, 0, s], [0, 1, 0]), [c, 0, s]], 1))
    rose(p, x, z, r * 0.855, half - 0.0015, petals)
    for s in (-1, 1):
        for i in range(load):
            a = 2 * math.pi * (i + 0.5) / load
            p.turned([(0.0046, 0), (0.0044, 0.0013), (0.0, 0.0010)], (x + math.cos(a) * r * 0.50, s * (half - 0.0012), z + math.sin(a) * r * 0.50), 8, BRASS, (-s * math.pi / 2, 0, 0))
        p.turned([(r * 0.235, -0.0020), (r * 0.250, 0.0012), (r * 0.200, 0.0030), (r * 0.125, 0.0038), (r * 0.115, 0.0062), (r * 0.080, 0.0070), (0.0, 0.0070)], (x, s * half, z), 22, IRON, (-s * math.pi / 2, 0, 0))
        ball(p, (x, s * (half + 0.0066), z), r * 0.060, STRIP)
        for i in range(3):                                                                   # (wings to wind it with)
            a = 2 * math.pi * i / 3 + 0.5
            p.tube([(x + math.cos(a) * r * 0.10, s * (half + 0.0048), z + math.sin(a) * r * 0.10), (x + math.cos(a) * r * 0.33, s * (half + 0.0052), z + math.sin(a) * r * 0.33)], [r * 0.040, r * 0.052], 8, BRASS)


def smg_block(p, m):
    """Walnut all through, brass behind."""
    p.loft(along(smooth([(-0.060, 0.034, 0.0165, 0.0190, 3.2), (-0.090, 0.034, 0.0165, 0.0170, 3.0), (-0.128, 0.031, 0.0162, 0.0175, 2.7), (-0.180, 0.022, 0.0168, 0.0240, 2.6), (-0.235, 0.008, 0.0182, 0.0370, 2.8), (-0.272, -0.002, 0.0192, 0.0450, 3.0)], 17), 20), WALNUT)
    butt(p, -0.2690, -0.0020, 0.0196, 0.0456)
    p.loft(along([(-0.0640, 0.034, 0.0186, 0.0212, 3.2), (-0.0655, 0.034, 0.0192, 0.0218, 3.2), (-0.0755, 0.034, 0.0192, 0.0214, 3.2), (-0.0770, 0.034, 0.0182, 0.0200, 3.2)], 24), BRASS)
    coffins(p, (-0.2280, 0.008), 0.0180, math.pi / 2 - 0.25, 1.5)


def smg_rods(p, m):
    """Two rods that slide into the frame, and a strap of leather between them."""
    p.block((0.0150, 0.0360, 0.0220), (-0.0720, 0, 0.0320), 0.0030, mat=IRON)
    for s in (-1, 1):
        p.tube([(-0.066, s * 0.0125, 0.0360), (-0.150, s * 0.0125, 0.0330), (-0.236, s * 0.0125, 0.0290), (-0.252, s * 0.0125, 0.0250), (-0.258, s * 0.0125, 0.0120), (-0.262, s * 0.0125, -0.0350), (-0.266, s * 0.0125, -0.0440)], 0.0036, 9, STEEL)
        p.turned([(0.0044, -0.003), (0.0054, -0.0022), (0.0054, 0.0022), (0.0044, 0.003)], (-0.085, s * 0.0125, 0.0354), 14, BRASS, (0, math.pi / 2, 0))
        ball(p, (-0.2665, s * 0.0125, -0.0465), 0.0054, BRASS)
    t = np.linspace(0, 1, 13)
    p.loft(along(np.stack([-0.2590 - 0.0040 * t - 0.006 * np.sin(t * math.pi), 0.0150 - 0.048 * t, np.full(13, 0.0190), 0.0042 + 0.0020 * np.sin(t * math.pi)], 1), 20, 3.0), LEATHER)


def smg_tracery(p, m):
    """Open work, like the head of a church's window: brass bows between two bars of iron."""
    top, low = lambda x: 0.0430 + (x + 0.066) * 0.025, lambda x: 0.0200 + (x + 0.066) * 0.300
    p.block((0.0140, 0.0350, 0.0330), (-0.0710, 0, 0.0320), 0.0030, mat=IRON)
    p.tube([(-0.066, 0, top(-0.066)), (-0.265, 0, top(-0.265))], 0.0050, 10, IRON)
    p.tube([(-0.066, 0, low(-0.066)), (-0.265, 0, low(-0.265))], 0.0050, 10, IRON)
    for a, b in ((-0.080, -0.122), (-0.122, -0.180), (-0.180, -0.260)):
        q = kit.pointed(1.0, 0.90, 9)
        x = a + (b - a) * q[:, 0]
        p.tube(np.stack([x, 0 * x, low(x) + (top(x) - low(x)) * np.minimum(1, q[:, 1] / 0.90 * 0.98)], 1), 0.0026, 8, BRASS)
        c = (a + b) / 2
        p.tube([(c, 0, low(c)), (c, 0, low(c) + (top(c) - low(c)) * 0.93)], 0.0017, 7, BRASS)
    p.loft(along([(-0.2640, -0.0010, 0.0140, 0.0470, 3.0), (-0.2660, -0.0010, 0.0160, 0.0500, 3.0), (-0.2760, -0.0020, 0.0165, 0.0510, 3.0), (-0.2800, -0.0025, 0.0140, 0.0480, 3.0)], 24), WALNUT)


SMG = {
    "frame": (smg_rose, smg_vents),
    "barrel": (smg_short, smg_middle, smg_long),
    "stock": (smg_block, smg_rods, smg_tracery),
    "magazine": (lambda p, m: drum(p, 0.0400, 0.0180, 6, 8), lambda p, m: drum(p, 0.0490, 0.0200, 8, 10), lambda p, m: drum(p, 0.0570, 0.0225, 10, 14)),
    "sights": (lambda p, m: notch(p, -0.0380, 0.0868, high=0.0110), lambda p, m: monocle(p, -0.0380, 0.0895, 0.0790, 0.0098))}
