"""The looter-shooter's guns, put together from their parts: seven types, each its own outline, and no two of a type alike.

  guns.py [out.jpg] [type] [which ...]      guns of a type under each other, from the left; which: the variant of each part, "01110"
  guns.py [out.jpg] [type] own [which]      one as whoever holds it sees it, and from its other side

A gun has five parts - frame, barrel, stock (or grip), magazine, sights - and its colour says which of each: the more accurate it is
the longer its barrel, the more its magazine holds the larger that is, and so on (Parts.java in the game). The parts are in
guns_small.py, guns_long.py and guns_heavy.py; what they are made with is in gunsmith.py. x is forward, z up, y to the left; metres.
"""
import math
import sys

import numpy as np

import guns_heavy
import guns_long
import guns_small
import kit
from gunsmith import ALONG, BRASS, DARK, GLASS, LIGHT, linear, materials
from kit import Piece

PARTS = ("frame", "barrel", "stock", "magazine", "sights")
TYPES = {"pistol": guns_small.PISTOL, "SMG": guns_small.SMG, "shotgun": guns_long.SHOTGUN, "machine gun": guns_long.MACHINE_GUN, "sniper rifle": guns_long.SNIPER_RIFLE,
         "LMG": guns_heavy.LMG, "rocket launcher": guns_heavy.ROCKET_LAUNCHER}
USUAL = "01110"                                                                               # (the pistol and the shotgun as they were first made)

# Where a gun is held, in its own axes. palm: the middle of the right palm; left: where the left one goes, "fist": round a grip of its
# own rather than under a bar; muzzle: where its shots come out, for each barrel; sight: what the eye looks along; feeds: where the
# left hand puts what it is loaded with, "still": what is there stays there (it is loaded one by one); port: where it throws out what is
# spent; hangs: what its hammer turns about; back: how far its pump or its bolt goes; handle: where a hand takes hold of that; axis: the
# line its bolt turns about before it comes back, where it does; shines: where its light is.
_belt = [guns_heavy.belt_at(i * guns_heavy.PITCH / 4)[0] for i in range(int(guns_heavy.belt_at(0)[1] / guns_heavy.PITCH * 4) + 1)]
_dragon = (-0.0300, (guns_heavy.RR + 0.0125) * math.cos(0.45), guns_heavy.RZ + (guns_heavy.RR + 0.0125) * math.sin(0.45))
HELD = {
    "pistol": {"palm": (-0.0650, 0, -0.0230), "left": (-0.0450, 0.0200, -0.0510), "muzzle": ((0.1934, 0, 0.0460), (0.2420, 0, 0.0460), (0.2975, 0, 0.0460)), "sight": (0.2060, 0, 0.0762),
               "feeds": (0.0745, 0, -0.0180), "port": (0.0300, -0.0190, 0.0540), "hangs": (-0.0560, 0, 0.0100), "back": 0.0300, "shines": (0.0400, 0, 0.0100)},
    "SMG": {"palm": (-0.0647, 0, -0.0300), "left": (0.2010, 0, -0.0230), "fist": True, "muzzle": ((0.3164, 0, 0.0480), (0.3715, 0, 0.0480), (0.3820, 0, 0.0480)), "sight": (0.2890, 0, 0.0885),
            "feeds": (0.1030, 0, -0.0200), "port": (0.0400, -0.0200, 0.0570), "hangs": (-0.0560, 0, 0.0640), "back": 0.0420, "handle": (0.0620, 0.0310, 0.0570), "shines": (0.0180, 0, 0.0230)},
    "shotgun": {"palm": (-0.0930, 0, -0.0300), "left": (0.3400, 0, -0.0115), "muzzle": ((0.5415, 0, 0.0500), (0.6580, 0, 0.0500), (0.7530, 0, 0.0500)), "sight": (0.5750, 0, 0.0880),
                "feeds": (0.1040, 0, -0.0230), "still": True, "port": (0.1040, -0.0240, 0.0130), "hangs": (-0.0360, 0, 0.0650), "back": 0.0720, "shines": (0.0850, 0, 0.0485)},
    "machine gun": {"palm": (-0.0670, 0, -0.0340), "left": (0.2650, 0, 0.0160), "muzzle": ((0.4800, 0, 0.0520), (0.5348, 0, 0.0520), (0.5895, 0, 0.0520)), "sight": (0.3960, 0, 0.0950),
                    "feeds": (0.1180, 0, -0.0200), "port": (0.0640, -0.0225, 0.0630), "hangs": (-0.0560, 0, 0.0660), "back": 0.0560, "handle": (0.0800, 0.0320, 0.0625), "shines": (0.0100, 0, 0.0250)},
    "sniper rifle": {"palm": (-0.0710, 0, -0.0340), "left": (0.2650, 0, 0.0135), "muzzle": ((0.6505, 0, 0.0520), (0.7570, 0, 0.0520), (0.8305, 0, 0.0520)), "sight": (0.1500, 0, 0.1090),
                     "feeds": (0.0960, 0, -0.0170), "port": (0.0480, -0.0200, 0.0510), "back": 0.0600, "handle": (-0.0838, -0.0510, 0.0200), "axis": (0, 0, 0.0520), "shines": (-0.0020, 0, 0.0240)},
    "LMG": {"palm": (-0.0755, 0, -0.0400), "left": (0.2900, 0, 0.0190), "muzzle": ((0.5400, 0, 0.0580), (0.6460, 0, 0.0580)), "sight": (0.3950, 0, 0.1190),
            "feeds": (guns_heavy.LX, 0, -0.0290), "port": (0.0800, -0.0270, 0.0500), "hangs": (-0.0580, 0, 0.0840), "back": 0.0500, "handle": (0.0520, 0.0460, 0.0730), "shines": (0.0300, 0, 0.0300)},
    "rocket launcher": {"palm": (-0.0500, 0, -0.0320), "left": (0.1800, 0, -0.0060), "fist": True, "muzzle": ((0.4600, 0, 0.0950), (0.4780, 0, 0.0950), (0.4900, 0, 0.0950)),
                        "sight": (0.1300, guns_heavy.SIGHT_Y, guns_heavy.SIGHT_Z), "feeds": (guns_heavy.MOUTH, 0, guns_heavy.RZ), "still": True, "port": (-0.4430, 0, guns_heavy.RZ), "hangs": _dragon,
                        "back": 0.0, "shines": (0.2000, 0.0400, 0.0950)}}
BELT = [(guns_heavy.LX, y, z, a) for y, z, a in _belt]                                        # how the light machine gun's belt runs: four places a cartridge
RACK = guns_heavy.rack_place()                                                                # where a second rocket waits


class _Apart(dict):
    """What of a gun moves, a piece of its own each, made as the parts ask for it; or, with ``whole``, all one piece."""

    def __init__(self, seed, whole=None):
        super().__init__()
        self.seed, self.whole = seed, whole

    def __missing__(self, name):
        if self.whole is not None:
            return self.whole
        self[name] = Piece(self.seed + 20 + len(self))
        return self[name]


def part(kind, name, i, seed=4):
    """One part, and what of it moves: {"": the piece, "slides": its bolt, "hammer": ...}."""
    m, p = _Apart(seed), Piece(seed)
    TYPES[kind][name][i](p, m)
    return {"": p, **m}


def lay(p, q, at):
    """Puts a whole piece into another."""
    p.V += [v + np.asarray(at, float) for v in q.V]
    p.N += q.N
    p.rim += q.rim
    p.F += [tuple(i + p.count for i in f) for f in q.F]
    p.count += q.count
    p.seed += q.seed
    p.edge += q.edge
    p.mat += q.mat
    p.UV += q.UV


def build(kind, which=USUAL, seed=4):
    """A whole gun in one piece, loaded."""
    p = Piece(seed)
    for name, k in zip(PARTS, which):
        f = TYPES[kind][name]
        f[min(int(k), len(f) - 1)](p, _Apart(seed, p))
    if kind == "LMG":
        guns_heavy.belt(p)
    if kind == "rocket launcher":
        for at in [HELD[kind]["feeds"]] + [RACK] * (int(which[3]) > 0):
            lay(p, guns_heavy.rocket(), at)
    return p


def shotgun(seed=4):
    return build("shotgun", USUAL, seed)


def shell(seed=9):
    """What the shotgun is loaded with: a cartridge of glass full of its light, in brass; it lies along x, its middle at the origin."""
    p = Piece(seed)
    p.turned([(0.0, -0.0290), (0.0098, -0.0290), (0.0104, -0.0282), (0.0104, -0.0268), (0.0092, -0.0262), (0.0092, -0.0105), (0.0096, -0.0095), (0.0096, -0.0080), (0.0086, -0.0075)], (0, 0, 0), 20, BRASS, ALONG)
    p.turned([(0.0088, -0.0080), (0.0088, 0.0240)], (0, 0, 0), 20, GLASS, ALONG)
    p.turned([(0.0, -0.0078), (0.0058, -0.0070), (0.0064, 0.0080), (0.0056, 0.0225), (0.0, 0.0232)], (0, 0, 0), 12, LIGHT, ALONG)
    p.turned([(0.0086, 0.0232), (0.0095, 0.0238), (0.0095, 0.0262), (0.0070, 0.0290), (0.0, 0.0290)], (0, 0, 0), 20, BRASS, ALONG)
    return p


def case(seed=11, long=1.0, wide=1.0):
    """What the others throw out: a bottle of brass, along x, its middle at the origin."""
    p = Piece(seed)
    q = [(0.0, -0.0110), (0.0050, -0.0110), (0.0052, -0.0106), (0.0052, -0.0098), (0.0043, -0.0094), (0.0043, -0.0086), (0.0050, -0.0080), (0.0049, 0.0040), (0.0036, 0.0064), (0.0036, 0.0110), (0.0031, 0.0110)]
    p.turned([(r * wide, x * long) for r, x in q], (0, 0, 0), 16, BRASS, ALONG)
    p.turned([(0.0031 * wide, 0.0110 * long), (0.0031 * wide, 0.0040 * long), (0.0, 0.0040 * long)], (0, 0, 0), 12, DARK, ALONG)
    return p


# What each type throws out or is loaded with, a thing of its own.
ROUND = {"pistol": case, "SMG": case, "shotgun": shell, "machine gun": lambda: case(12, 1.5, 1.1), "sniper rifle": lambda: case(13, 2.3, 1.35), "LMG": guns_heavy.cartridge, "rocket launcher": guns_heavy.rocket}


def loot(at, rgb, turn=math.pi - 0.42):
    """A gun someone left: it floats, turns, and lights the stones under it in its own colour."""
    p = shotgun(7)
    ob = p.make("loot", materials(rgb, "loot"), at, (0.16, -0.22, turn))
    c = linear(rgb)
    kit.lamp((at[0], at[1] - 0.1, at[2] - 0.12), c, 15, 0.12)
    return ob, (tuple(at), c, 15.0)


# --------------------------------------------------------------------------------------------------------- looking at them

COLOURS = ((90, 210, 230), (230, 120, 70), (150, 120, 240), (200, 220, 90))


def lit(at, far):
    for off, c, w in (((0.4, 1.3, 0.8), (1.0, 0.82, 0.62), 26), ((-0.8, 0.8, 0.0), (0.5, 0.65, 1.0), 12), ((0.1, -1.0, 0.8), (0.6, 0.75, 1.0), 16)):
        kit.lamp(tuple(np.add(at, off)), c, w * max(1, far / 1.2), 0.35)


def sheet(out, kind="shotgun", whiches=("00000", "11111", "12220"), samples=24):
    """Guns of a type, one under the other, from their left."""
    kit.fresh()
    made = [build(kind, w, 5) for w in whiches]
    box = [(np.concatenate(p.V).min(0), np.concatenate(p.V).max(0)) for p in made]
    lo, hi = min(b[0][0] for b in box), max(b[1][0] for b in box)
    gap, z = 0.03, 0.0
    for i, (w, p, (a, b)) in enumerate(zip(whiches, made, box)):
        kit.log(kind, w, p.triangles(), "triangles,", round(b[0] - a[0], 2), "m long")
        p.make("gun %d" % i, materials(COLOURS[i % 4], "g%d" % i), (0, 0, z - b[2]))
        z -= b[2] - a[2] + gap
    wide, tall, at = hi - lo + 0.04, gap - z, ((hi + lo) / 2, 0, z / 2 + gap / 2)
    far = max(wide, tall * 1.25) * 1.9
    kit.sky((0.16, 0.18, 0.22), 1.0)
    lit(at, far)
    f = Piece(1)
    f.add([(-3, -0.6, -3 + z), (3, -0.6, -3 + z), (3, -0.6, 3), (-3, -0.6, 3)], [(3, 2, 1, 0)])
    w = 1500
    h = int(w * min(1.35, max(0.3, tall / wide)))
    kit.camera((at[0], far, at[2] + 0.03), at, math.degrees(2 * math.atan(max(wide, tall * w / h) / 2 / (far - 0.02))))
    light, _ = kit.render(out, w, h, samples)
    kit.finish(light, out, 1.0).save(out, quality=92)


def own(out, kind="shotgun", which=USUAL, samples=24):
    """A gun as whoever holds it sees it, and from its other side a little behind."""
    from PIL import Image
    kit.fresh()
    p = build(kind, which, 5)
    V = np.concatenate(p.V)
    lo, hi = V.min(0), V.max(0)
    p.make("gun", materials(COLOURS[0]))
    kit.sky((0.10, 0.12, 0.16), 1.0)
    lit((0.1, 0, 0.05), 1.0)
    page = Image.new("RGB", (1100, 1524), (10, 10, 12))
    for i, (at, to, wide) in enumerate((((-0.50, 0.17, 0.225), (0.30, 0.02, 0.02), 58), ((0.05 - (hi[0] - lo[0]) * 0.55, -(hi[0] - lo[0]), 0.16 + (hi[0] - lo[0]) * 0.15), ((hi[0] + lo[0]) / 2, 0, -0.005), 46))):
        for o in [o for o in kit.bpy.data.objects if o.type == "CAMERA"]:
            kit.bpy.data.objects.remove(o)
        kit.camera(at, to, wide)
        light, _ = kit.render(out, 1100, 760, samples)
        page.paste(kit.finish(light, out, 1.1), (0, i * 764))
    page.save(out, quality=92)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) > 2 and a[2] == "own":
        own(a[0], a[1], *a[3:4])
    else:
        sheet(a[0] if a else "/tmp/guns.jpg", *a[1:2], *([a[2:]] if a[2:] else []))
