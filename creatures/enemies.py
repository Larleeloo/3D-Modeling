"""
The enemies of Larson's Game that are creatures of their own - not people in
the character's sheets - modelled and drawn as the animals are (animals.py,
creature_sprites.py): rigid parts on a small skeleton, posed frame by frame,
24 views, pixel art in the game's 128 colours.

    boar        the wild boar: a pig's build, heavier in the shoulder, a ridge
                of bristles down its back, tusks; the animals' states
    buffalo     a shaggy, humped buffalo with swept horns; the animals' states
    vernees     the Vérnees: a serpent of another world, five metres of it,
                that flies as a ribbon does - fly (the wave running down its
                body), attack (the head drawn back and thrown forward, jaws
                wide), fall (limp, rolling over)
    bortzal_*   the Bortzal: a mad scientist's brutes - hunched, long in the
                arm, big in the ear and the tusk, bolts in their necks - five
                ragged outfits for each sex (bortzal_m1..m5, bortzal_f1..f5).
                Outfits 2 and 4 carry a bow, the others a club: idle, walk,
                run, attack (the club brought down from overhead, or the bow
                drawn and loosed: the blow lands, the arrow leaves, at frame
                4 of 7), hurt, fall

The game tints the boar's and the buffalo's coat, the Vérnees' skin (red,
burgundy, mauve, grey-green, forest green) and the Bortzal's (goblin yellow
or ashy purple) - profile.json's "tint" - and draws each larger or smaller.

    /opt/bpy52/bin/python creatures/enemies.py passes CACHE [only=boar,vernees] [threads=4]
    /opt/bpy52/bin/python creatures/enemies.py draw CACHE \\
        /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import creature_sprites as cs                                  # noqa: E402
from creature_sprites import Creature, Part, ellipsoid, tube, merge, rot  # noqa: E402
from critters import between, knee, apply, unit_tube          # noqa: E402
from animals import Quadruped, res_for, place, squash, ease, FRONT_LIT, EYES, HOOF  # noqa: E402


# ================================================================== the boar and the buffalo

IVORY = ["#41362f", "#b8a28c", "#e0be8f", "#f6e0b5", "#ffffff"]
BRISTLE = ["#0b0b10", "#171618", "#231c18", "#41362f", "#64585a"]


class Boar(Quadruped):
    name = "boar"
    res = res_for(2.15)
    pivot = 0.5
    BODY = (0.27, 0.52, 0.3)
    HEIGHT = 0.62
    SHOULDER = (0.15, -0.36, -0.16)
    HIP = (0.14, 0.38, -0.13)
    FRONT = (0.17, 0.16, 0.07)
    HIND = (0.18, 0.17, 0.07)
    LEG_R = (0.075, 0.05, 0.042)
    NECK_AT = (0.0, -0.46, 0.02)
    NECK = 0.16
    NECK_UP = 0
    NECK_R = (0.25, 0.18)
    HEAD_TILT = 18
    HEAD = (0.14, 0.15, 0.14)
    SNOUT = (0.2, 0.07, 0.065)
    EAT_NECK = 40
    EAT_HEAD = 30
    EARS = "point"
    EAR = (0.045, 0.1)
    TAIL = (0.2, 0.02, 0.012)
    TAIL_DROP = 55
    TAIL_TIP = "mane"
    WALK = (0.34, 0.07)
    RUN = (0.7, 0.16)
    GAIT = "gallop"
    ramps = {"coat": ["#171618", "#2d1a0e", "#4d2a14", "#6d4224", "#8a5a33"],
             "mane": BRISTLE,
             "snout": ["#171618", "#41362f", "#64585a", "#7f7570", "#9a9590"],
             "hoof": HOOF, "nose": ["#171618", "#231c18", "#41362f", "#64585a", "#918780"],
             "tusk": IVORY, "eye": EYES}
    MATS = dict(Quadruped.MATS, snout="snout", nose="nose")
    EXTRA = (
        ("hump", "coat", ellipsoid((0, -0.3, 0.12), (0.25, 0.28, 0.27), 12, 8), "body"),
        ("ridge", "mane", tube([[0, -0.5, 0.3], [0, -0.3, 0.4], [0, 0.0, 0.33], [0, 0.3, 0.3]],
                               [0.045, 0.06, 0.045, 0.02], seg=8), "body"),
    )
    shiny = {"eye", "tusk"}

    def head_parts(self):
        parts = super().head_parts()
        hx, hy, hz = self.HEAD
        sl, sw, sh = self.SNOUT
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"tusk_{side}", "tusk", "head", tube(
                [[s * sw * 0.75, -hy * 0.6 - sl * 0.62, -hz * 0.36],
                 [s * (sw + 0.035), -hy * 0.6 - sl * 0.8, -hz * 0.2],
                 [s * (sw + 0.045), -hy * 0.6 - sl * 0.82, hz * 0.12]], [0.022, 0.018, 0.005], seg=6)))
        parts.append(Part("crest", "mane", "head", ellipsoid((0, 0.04, hz * 0.85), (0.05, 0.1, 0.05), 8, 6)))
        return parts


class Buffalo(Quadruped):
    name = "buffalo"
    res = res_for(3.0)
    pivot = 0.9
    BODY = (0.38, 0.85, 0.43)
    HEIGHT = 1.06
    SHOULDER = (0.24, -0.6, -0.2)
    HIP = (0.22, 0.62, -0.14)
    FRONT = (0.4, 0.33, 0.13)
    HIND = (0.42, 0.35, 0.13)
    LEG_R = (0.09, 0.055, 0.05)
    NECK_AT = (0.0, -0.8, 0.0)
    NECK = 0.3
    NECK_UP = -6
    NECK_R = (0.3, 0.22)
    NECK_DEEP = (1.3, 1.1)
    HEAD_TILT = 42
    HEAD = (0.17, 0.19, 0.18)
    SNOUT = (0.26, 0.12, 0.11)
    EAT_NECK = 50
    EAT_HEAD = 30
    EAT_DROP = 0.03
    EARS = "floppy"
    EAR = (0.05, 0.12)
    HORNS = 0.24
    TAIL = (0.7, 0.035, 0.03)
    TAIL_DROP = 80
    TAIL_TIP = "shag"
    WALK = (0.55, 0.12)
    RUN = (1.0, 0.25)
    ramps = {"coat": ["#171618", "#2d1a0e", "#4d2a14", "#6d4224", "#8a5a33"],
             "shag": ["#0b0b10", "#171618", "#2d1a0e", "#4d2a14", "#6d4224"],
             "hoof": HOOF, "nose": ["#171618", "#171618", "#231c18", "#41362f", "#64585a"],
             "horn": ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"], "eye": EYES}
    MATS = dict(Quadruped.MATS, nose="nose", snout="shag", ear="shag", head="shag", chest="shag")
    EXTRA = (
        ("hump", "shag", ellipsoid((0, -0.5, 0.3), (0.34, 0.42, 0.36), 14, 9), "body"),
        ("mantle", "shag", ellipsoid((0, -0.62, -0.02), (0.4, 0.34, 0.42), 14, 9), "body"),
        ("beard", "shag", ellipsoid((0, -0.08, -0.2), (0.09, 0.12, 0.16), 8, 6), "head"),
        ("crown", "shag", ellipsoid((0, 0.02, 0.15), (0.16, 0.14, 0.1), 10, 7), "head"),
    )
    shiny = {"eye", "nose", "horn"}
    tint_mats = ("coat", "shag")


# ================================================================== the Vérnees

def aim(at, forward):
    """A joint at `at` whose model's front (-y) points along `forward`, its top as near up as it can be."""
    y = -np.asarray(forward, float)
    y = y / max(np.linalg.norm(y), 1e-9)
    ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y, z
    M[:3, 3] = at
    return M


def fin(points, thickness=0.03):
    """A flat fin from an outline in a joint's xy plane."""
    return cs.plate(points, thickness)


class Vernees(Creature):
    light = FRONT_LIT
    name = "vernees"
    LENGTH = 5.0
    SEGS = 18
    res = res_for(5.9)
    pivot = 0.9
    fps = 10
    super = 2
    states = {"fly": 8, "attack": 6, "fall": 6}
    ramps = {"skin": ["#310303", "#92022c", "#ca1525", "#fa3c28", "#ff9c8a"],
             "belly": ["#4d1b02", "#d18806", "#fab33e", "#fcdd9e", "#fff0db"],
             "fin": ["#231101", "#6f2201", "#a44f08", "#d9740d", "#fb992c"],
             "horn": IVORY,
             "mouth": ["#171618", "#310216", "#400127", "#92022c", "#ca1525"],
             "eye": ["#231101", "#d18806", "#fab33e", "#fff0db", "#ffffff"]}
    shiny = {"skin", "eye", "horn"}
    tint_mats = ("skin",)
    smooth_parts = ("seg", "under")
    inner_lines = False

    def radius(self, s):
        if s < 0.22:
            return 0.14 + 0.06 * (s / 0.22)
        return 0.2 * (1 - 0.86 * ((s - 0.22) / 0.78) ** 1.4)

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        for j in ["head", "jaw"] + [f"seg_{i}" for i in range(self.SEGS)]:
            sk.add(j, None, (0, 0, 0))
        parts = []
        n = self.SEGS
        for i in range(n):
            r0, r1 = self.radius(i / n), self.radius((i + 1) / n)
            parts.append(Part(f"seg_{i}", "skin", f"seg_{i}", unit_tube(r0, r1, 12)))
            v, f = unit_tube(r0 * 0.78, r1 * 0.78, 10)
            v = np.array(v, float)
            v[:, 2] -= 0.3 * (r0 + (r1 - r0) * np.clip(v[:, 1], 0, 1))
            parts.append(Part(f"under_{i}", "belly", f"seg_{i}", (v, f)))
            if i % 2 == 1 and i < n - 2:
                # a spine on its back, raked to the tail
                parts.append(Part(f"spine_{i}", "fin", f"seg_{i}", tube(
                    [[0, 0.2, r0 * 0.9], [0, 0.5, r0 + 0.1], [0, 0.85, r0 + 0.16]], [0.035, 0.025, 0.006], seg=6)))
            if i in (3, 9):
                # a pair of fins it steers with
                w = 0.5 if i == 3 else 0.36
                for s in (-1, 1):
                    parts.append(Part(f"fin_{i}_{'l' if s < 0 else 'r'}", "fin", f"seg_{i}", fin(
                        [(s * r0 * 0.8, 0.1), (s * (r0 + w * 0.6), 0.2), (s * (r0 + w), 0.75),
                         (s * (r0 + w * 0.5), 0.7), (s * r0 * 0.8, 0.6)])))
        # the tail's fluke
        parts.append(Part("fluke", "fin", f"seg_{n - 1}", ellipsoid((0, 0.95, 0), (0.02, 0.32, 0.13), 8, 6)))
        parts += [
            Part("skull", "skin", "head", ellipsoid((0, -0.1, 0.02), (0.15, 0.26, 0.13), 12, 8)),
            Part("snout", "skin", "head", ellipsoid((0, -0.36, 0.0), (0.1, 0.2, 0.07), 10, 7)),
            Part("brow_l", "skin", "head", ellipsoid((-0.1, -0.24, 0.1), (0.05, 0.09, 0.035), 8, 6)),
            Part("brow_r", "skin", "head", ellipsoid((0.1, -0.24, 0.1), (0.05, 0.09, 0.035), 8, 6)),
            Part("eye_l", "eye", "head", ellipsoid((-0.115, -0.27, 0.06), (0.03, 0.04, 0.028), 8, 6)),
            Part("eye_r", "eye", "head", ellipsoid((0.115, -0.27, 0.06), (0.03, 0.04, 0.028), 8, 6)),
            Part("gape", "mouth", "head", ellipsoid((0, -0.26, -0.05), (0.075, 0.2, 0.03), 8, 6)),
            Part("fang_l", "horn", "head", ellipsoid((-0.055, -0.5, -0.07), (0.016, 0.02, 0.045), 6, 5)),
            Part("fang_r", "horn", "head", ellipsoid((0.055, -0.5, -0.07), (0.016, 0.02, 0.045), 6, 5)),
            Part("jaw", "belly", "jaw", ellipsoid((0, -0.22, -0.015), (0.09, 0.23, 0.04), 10, 6)),
        ]
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"horn_{side}", "horn", "head", tube(
                [[s * 0.08, -0.02, 0.1], [s * 0.14, 0.22, 0.2], [s * 0.17, 0.55, 0.26]],
                [0.04, 0.03, 0.006], seg=6)))
            parts.append(Part(f"whisker_{side}", "fin", "head", tube(
                [[s * 0.1, -0.3, -0.02], [s * 0.3, -0.1, -0.08], [s * 0.42, 0.3, -0.14]],
                [0.02, 0.014, 0.004], seg=5)))
            parts.append(Part(f"frill_{side}", "fin", "head", fin(
                [(s * 0.12, 0.0), (s * 0.34, 0.12), (s * 0.3, 0.34), (s * 0.13, 0.2)])))
        return parts

    def spine(self, t, wave=1.0, lunge=0.0, droop=0.0, roll=0.0):
        """Its spine's points, head first, with the wave `t` of the way down it."""
        n = self.SEGS
        L = self.LENGTH * 0.9
        z0 = 0.85
        pts = []
        for i in range(n + 1):
            s = i / n
            a = (0.1 + 0.3 * s) * wave
            b = 0.26 * s * wave
            y = (s - 0.5) * L
            z = a * math.sin(2 * math.pi * (1.5 * s - t))
            x = b * math.sin(2 * math.pi * (1.0 * s - t) + 1.0)
            front = max(0.0, 1 - s / 0.35)
            y -= lunge * front
            z += 0.25 * abs(lunge) * front * (1 if lunge < 0 else -0.4)
            z -= droop * (front + 0.6 * max(0.0, (s - 0.6) / 0.4))
            if roll:
                c, sn = math.cos(roll), math.sin(roll)
                x, z = x * c - z * sn, x * sn + z * c
            pts.append(np.array([x, y, z + z0]))
        return pts

    def frame(self, pts, jaw=4.0):
        out = {}
        n = self.SEGS
        for i in range(n):
            out[f"seg_{i}"] = between(pts[i], pts[i + 1])
        ahead = pts[0] - pts[1]
        ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
        H = aim(pts[0] + ahead * 0.02, ahead)
        out["head"] = H
        J = np.eye(4)
        J[:3, :3] = rot(jaw, 0, 0)
        J[:3, 3] = (0, -0.02, -0.06)
        out["jaw"] = H @ J
        return out

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        if state == "fly":
            return self.frame(self.spine(t), jaw=4 + 3 * math.sin(2 * math.pi * t))
        if state == "attack":
            lunge = [-0.2, -0.45, -0.1, 0.75, 0.5, 0.15][f]
            jaw = [8, 26, 44, 48, 22, 8][f]
            return self.frame(self.spine(t * 0.6, lunge=lunge), jaw=jaw)
        k = [0.0, 0.2, 0.5, 0.8, 0.97, 1.0][f]
        return self.frame(self.spine(t * 0.3, wave=1 - 0.75 * k, droop=0.35 * k, roll=math.radians(80) * k),
                          jaw=4 + 30 * k)


# ================================================================== the Bortzal

SKIN = ["#231101", "#7a6a12", "#b8a428", "#e0d058", "#fff8a0"]          # goblin yellow; the game tints it
CLOTHS = {
    1: ["#231101", "#4d2a14", "#6d4224", "#98774a", "#b8a28c"],         # dirty brown rags
    2: ["#011c10", "#2e3b1a", "#4f5a2a", "#7e8850", "#b0b878"],         # a hunter's olive
    3: ["#310303", "#601b17", "#7c3c24", "#a44f08", "#d9740d"],         # a rust-red tunic
    4: ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"],         # grey fur
    5: ["#0b0b10", "#1a2438", "#2a3a58", "#4a5a78", "#7a8aa8"],         # scrap and blue-grey
}
LEATHER = ["#120c08", "#2a1609", "#46260f", "#6a3c18", "#8f5a2a"]
BRASS = ["#231101", "#7a5210", "#b08a2a", "#e0b848", "#fff0a0"]
IRON = ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"]
WOOD = ["#120c08", "#3a2412", "#5a3a1c", "#7c5630", "#a07848"]
HAIR = ["#0b0b10", "#171618", "#231c18", "#41362f", "#64585a"]


def ring(z, rx, ry, r=0.022, y0=0.0, n=14):
    """A rope round a waist: a closed tube, an ellipse at height z."""
    pts = [[rx * math.cos(2 * math.pi * k / n), y0 + ry * math.sin(2 * math.pi * k / n), z] for k in range(n + 1)]
    return tube(pts, r, seg=6, cap=False)


class Bortzal(Creature):
    light = FRONT_LIT
    fps = 10
    super = 3
    res = res_for(2.7)
    pivot = 0.85
    tint_mats = ("skin",)
    shiny = {"eye", "metal", "brass", "tusk"}
    inner_lines = True
    THIGH, SHIN = 0.36, 0.34
    UPPER, FORE = 0.4, 0.4
    CLUB = 0.9

    def __init__(self, sex, outfit):
        self.sex = sex
        self.outfit = outfit
        self.name = f"bortzal_{sex}{outfit}"
        self.bow = outfit in (2, 4)
        self.states = {"idle": 6, "walk": 8, "run": 6, "attack": 7, "hurt": 3, "fall": 6}
        self.ramps = {"skin": SKIN, "cloth": CLOTHS[outfit], "leather": LEATHER, "brass": BRASS, "metal": IRON,
                      "wood": WOOD, "hair": HAIR, "tusk": IVORY, "string": IVORY,
                      "eye": ["#171618", "#310303", "#ca1525", "#fa3c28", "#ffffff"],
                      "mouth": ["#171618", "#231101", "#4d1b02", "#6f2201", "#a44f08"]}
        self.female = sex == "f"
        self.chest_w = 0.27 if self.female else 0.31
        self.hip_w = 0.25 if self.female else 0.22

    # --- the model ---

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        joints = ["pelvis", "torso", "head", "club", "bow", "string_a", "string_b", "arrow"]
        for s in ("l", "r"):
            joints += [f"thigh_{s}", f"shin_{s}", f"foot_{s}", f"upper_{s}", f"fore_{s}", f"hand_{s}"]
        for j in joints:
            sk.add(j, None, (0, 0, 0))
        cw, hw = self.chest_w, self.hip_w
        parts = [
            Part("hips", "skin", "pelvis", ellipsoid((0, 0, 0), (hw, 0.17, 0.15), 12, 8)),
            Part("belly", "skin", "torso", ellipsoid((0, -0.03, 0.14), (0.25 if not self.female else 0.22, 0.21, 0.22),
                                                    12, 8)),
            Part("chest", "skin", "torso", ellipsoid((0, -0.05, 0.42), (cw, 0.21, 0.23), 14, 9)),
            Part("hunch", "skin", "torso", ellipsoid((0, 0.08, 0.5), (cw * 0.85, 0.2, 0.2), 12, 8)),
            Part("neck", "skin", "torso", ellipsoid((0, -0.08, 0.64), (0.12, 0.12, 0.12), 8, 6)),
            # the mad scientist's bolts
            Part("bolt_l", "brass", "torso", tube([[-0.1, -0.08, 0.66], [-0.2, -0.08, 0.68]], 0.028, seg=6)),
            Part("bolt_r", "brass", "torso", tube([[0.1, -0.08, 0.66], [0.2, -0.08, 0.68]], 0.028, seg=6)),
            Part("skull", "skin", "head", ellipsoid((0, -0.02, 0.09), (0.17, 0.19, 0.17), 12, 8)),
            Part("jaw", "skin", "head", ellipsoid((0, -0.1, -0.03), (0.145, 0.15, 0.09), 10, 7)),
            Part("lip", "mouth", "head", ellipsoid((0, -0.2, 0.0), (0.1, 0.05, 0.022), 8, 5)),
            Part("nose", "skin", "head", ellipsoid((0, -0.215, 0.075), (0.05, 0.05, 0.045), 8, 6)),
            Part("brow", "skin", "head", ellipsoid((0, -0.155, 0.165), (0.145, 0.07, 0.04), 10, 6)),
            Part("eye_l", "eye", "head", ellipsoid((-0.075, -0.185, 0.115), (0.03, 0.02, 0.026), 8, 6)),
            Part("eye_r", "eye", "head", ellipsoid((0.075, -0.185, 0.115), (0.03, 0.02, 0.026), 8, 6)),
            Part("tusk_l", "tusk", "head", ellipsoid((-0.085, -0.2, 0.04), (0.02, 0.02, 0.05), 6, 5)),
            Part("tusk_r", "tusk", "head", ellipsoid((0.085, -0.2, 0.04), (0.02, 0.02, 0.05), 6, 5)),
        ]
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"ear_{side}", "skin", "head", squash(tube(
                [[s * 0.14, 0.0, 0.1], [s * 0.3, 0.05, 0.17], [s * 0.42, 0.1, 0.25]], [0.06, 0.045, 0.008], seg=6),
                ky=0.45, about=(s * 0.14, 0.0, 0.1))))
            parts.append(Part(f"thigh_{side}", "skin", f"thigh_{side}", unit_tube(0.11, 0.08, 8)))
            parts.append(Part(f"shin_{side}", "skin", f"shin_{side}", unit_tube(0.075, 0.055, 8)))
            parts.append(Part(f"foot_{side}", "skin", f"foot_{side}", squash(unit_tube(0.06, 0.075, 8), kz=0.6)))
            parts.append(Part(f"upper_{side}", "skin", f"upper_{side}", unit_tube(0.095, 0.07, 8)))
            parts.append(Part(f"fore_{side}", "skin", f"fore_{side}", unit_tube(0.07, 0.065, 8)))
            parts.append(Part(f"hand_{side}", "skin", f"hand_{side}", ellipsoid((0, 0, 0), (0.075, 0.085, 0.075), 8, 6)))
            parts.append(Part(f"shoulder_{side}", "skin", "torso",
                              ellipsoid((s * (cw + 0.02), -0.03, 0.5), (0.12, 0.13, 0.12), 8, 6)))
        parts += self.clothes()
        if self.bow:
            limb = [[0, 0.02, -0.58], [0, -0.09, -0.32], [0, -0.13, 0.0], [0, -0.09, 0.32], [0, 0.02, 0.58]]
            parts.append(Part("bow", "wood", "bow", tube(limb, [0.012, 0.022, 0.03, 0.022, 0.012], seg=6)))
            parts.append(Part("string_a", "string", "string_a", unit_tube(0.007, 0.007, 4)))
            parts.append(Part("string_b", "string", "string_b", unit_tube(0.007, 0.007, 4)))
            parts.append(Part("arrow", "wood", "arrow", unit_tube(0.011, 0.011, 5)))
            parts.append(Part("arrow_head", "metal", "arrow", tube([[0, 0.9, 0], [0, 1.0, 0]], [0.03, 0.004], seg=5)))
            parts.append(Part("quiver", "leather", "torso", tube([[0.12, 0.2, 0.18], [-0.08, 0.24, 0.66]],
                                                               [0.06, 0.07], seg=8)))
            parts.append(Part("shafts", "wood", "torso", merge(*[tube(
                [[-0.08 + dx, 0.24, 0.66], [-0.12 + dx, 0.25, 0.8]], 0.012, seg=4) for dx in (-0.03, 0.0, 0.03)])))
        else:
            parts.append(Part("club", "wood", "club", tube(
                [[0, 0, 0], [0, 0.42, 0], [0, 0.7, 0], [0, 0.94, 0], [0, 1.0, 0]],
                [0.03, 0.036, 0.085, 0.095, 0.05], seg=8)))
            studs = [ellipsoid((0.085 * math.cos(a), y, 0.085 * math.sin(a)), (0.022, 0.022 / self.CLUB, 0.022), 5, 4)
                     for y in (0.74, 0.88) for a in (0.4, 1.9, 3.5, 5.0)]
            parts.append(Part("studs", "metal", "club", merge(*studs)))
        return parts

    def clothes(self):
        o, hw, cw = self.outfit, self.hip_w, self.chest_w
        mat = "cloth"
        out = [
            # every one wears a loincloth, held up with a rope
            Part("loin_front", mat, "pelvis", ellipsoid((0, -0.15, -0.14), (0.13, 0.035, 0.19), 8, 6)),
            Part("loin_back", mat, "pelvis", ellipsoid((0, 0.15, -0.12), (0.14, 0.035, 0.17), 8, 6)),
            Part("rope", "leather", "pelvis", ring(0.06, hw + 0.01, 0.18)),
        ]
        if self.female:
            out.append(Part("wrap", mat, "torso", ellipsoid((0, -0.06, 0.42), (cw + 0.012, 0.225, 0.11), 14, 6)))
        if o == 2:
            # a strap across the chest for the quiver, wrists bound
            out.append(Part("strap", "leather", "torso", tube(
                [[cw * 0.9, -0.16, 0.6], [0.0, -0.27, 0.4], [-cw * 0.85, -0.14, 0.14], [-cw * 0.6, 0.18, 0.14],
                 [0.0, 0.3, 0.42], [cw * 0.9, 0.12, 0.62], [cw * 0.9, -0.16, 0.6]], 0.03, seg=6, cap=False)))
            for s in ("l", "r"):
                out.append(Part(f"bracer_{s}", "leather", f"fore_{s}", tube([[0, 0.55, 0], [0, 0.9, 0]], 0.08, seg=8)))
        elif o == 3:
            # a ragged sleeveless tunic to the thigh
            out.append(Part("tunic_chest", mat, "torso", ellipsoid((0, -0.05, 0.4), (cw + 0.015, 0.225, 0.24), 14, 9)))
            out.append(Part("tunic_belly", mat, "torso", ellipsoid((0, -0.03, 0.13), (0.265, 0.225, 0.23), 12, 8)))
            out.append(Part("tunic_skirt", mat, "pelvis", ellipsoid((0, 0, -0.08), (hw + 0.03, 0.2, 0.2), 12, 8)))
        elif o == 4:
            # a fur over the shoulders, a necklace of teeth
            out.append(Part("fur", mat, "torso", ellipsoid((0, 0.02, 0.56), (cw + 0.11, 0.26, 0.15), 14, 8)))
            out.append(Part("fur_tail", mat, "torso", ellipsoid((0, 0.2, 0.36), (0.2, 0.08, 0.26), 10, 7)))
            teeth = [ellipsoid((0.16 * math.sin(a), -0.24 - 0.02 * math.cos(a), 0.52 - 0.07 * math.cos(a)),
                               (0.014, 0.014, 0.03), 5, 4) for a in (-1.0, -0.5, 0.0, 0.5, 1.0)]
            out.append(Part("teeth", "tusk", "torso", merge(*teeth)))
        elif o == 5:
            # scrap: a plate on one shoulder, straps crossed on the chest, goggles pushed up
            out.append(Part("pauldron", "metal", "torso", ellipsoid((cw + 0.04, -0.03, 0.56), (0.17, 0.17, 0.12),
                                                                  10, 7)))
            for s in (-1, 1):
                out.append(Part(f"cross_{'l' if s < 0 else 'r'}", "leather", "torso", tube(
                    [[s * cw * 0.9, -0.15, 0.6], [0.0, -0.275, 0.36], [-s * cw * 0.8, -0.16, 0.12]], 0.03, seg=6)))
            out.append(Part("buckle", "brass", "torso", ellipsoid((0, -0.28, 0.36), (0.05, 0.025, 0.05), 8, 6)))
            out.append(Part("goggle_band", "leather", "head", ring(0.2, 0.165, 0.185, r=0.02, y0=-0.02)))
            for s in (-1, 1):
                out.append(Part(f"goggle_{'l' if s < 0 else 'r'}", "brass", "head",
                                ellipsoid((s * 0.07, -0.19, 0.205), (0.045, 0.03, 0.04), 8, 6)))
        # hair: his a strip or none, hers tied up
        if self.female:
            if o in (1, 3):
                out.append(Part("topknot", "hair", "head", ellipsoid((0, 0.04, 0.3), (0.07, 0.07, 0.09), 8, 6)))
            elif o in (2, 5):
                out.append(Part("tail", "hair", "head", tube([[0, 0.14, 0.2], [0, 0.3, 0.16], [0, 0.36, -0.08]],
                                                           [0.06, 0.05, 0.02], seg=6)))
            else:
                out.append(Part("braids", "hair", "head", merge(
                    tube([[-0.13, 0.05, 0.12], [-0.17, 0.02, -0.12], [-0.15, -0.02, -0.3]], [0.04, 0.035, 0.015], seg=5),
                    tube([[0.13, 0.05, 0.12], [0.17, 0.02, -0.12], [0.15, -0.02, -0.3]], [0.04, 0.035, 0.015], seg=5))))
            out.append(Part("scalp", "hair", "head", ellipsoid((0, 0.03, 0.16), (0.16, 0.17, 0.12), 10, 6)))
        elif o in (3, 5):
            out.append(Part("crest", "hair", "head", tube([[0, -0.1, 0.25], [0, 0.03, 0.31], [0, 0.17, 0.2]],
                                                        [0.03, 0.045, 0.02], seg=6)))
        return out

    # --- the poses ---

    def frame(self, bob=0.0, lean=18.0, twist=0.0, head=(0.0, 0.0), feet=None, hand_l=None, hand_r=None,
              club=(0.05, -0.5, -0.86), bow_tilt=18.0, draw=None, shift=0.0, tip=0.0):
        """Every joint, placed: the pelvis `bob` higher, the torso leant `lean` forward and turned
        `twist`, the feet at (forward, up) from their rest, the hands at points in its own space
        (x to its side, y back, z up), the club lying along `club`; `draw` (0-1) draws the bow."""
        out = {}
        feet = feet or {}
        P = place((0, shift, 0.72 + bob), 0, 0, twist * 0.3)
        T = P @ place((0, 0, 0.07), lean, 0, twist)
        out["pelvis"], out["torso"] = P, T
        out["head"] = T @ place((0, -0.1, 0.72), head[0] - lean * 0.65, 0, head[1])
        for s, side in ((-1, "l"), (1, "r")):
            hip = apply(P, (s * 0.13, 0, -0.03))
            fy, fz = feet.get(side, (0.0, 0.0))
            heel = np.array([s * 0.17, fy + 0.1 + shift, fz + 0.045])
            toe = np.array([s * 0.2, fy - 0.14 + shift, fz + 0.035])
            ank = heel + np.array([0, -0.03, 0.05])
            kn = knee(hip, ank, self.THIGH, self.SHIN, (s * 0.35, -1.0, 0.0))
            out[f"thigh_{side}"] = between(hip, kn)
            out[f"shin_{side}"] = between(kn, ank)
            out[f"foot_{side}"] = between(heel, toe)
        rest = {"l": (-0.42, -0.14, 0.5 + bob), "r": (0.42, -0.14, 0.5 + bob)}
        hands = {"l": np.asarray(hand_l if hand_l is not None else rest["l"], float),
                 "r": np.asarray(hand_r if hand_r is not None else rest["r"], float)}
        for s, side in ((-1, "l"), (1, "r")):
            sh = apply(T, (s * (self.chest_w + 0.03), -0.03, 0.5))
            h = hands[side] + np.array([0, shift, 0])
            d = h - sh
            reach = self.UPPER + self.FORE - 0.01
            if np.linalg.norm(d) > reach:
                h = sh + d / np.linalg.norm(d) * reach
            el = knee(sh, h, self.UPPER, self.FORE, (s * 1.0, 0.7, -0.3))
            out[f"upper_{side}"] = between(sh, el)
            out[f"fore_{side}"] = between(el, h)
            out[f"hand_{side}"] = place(h)
            hands[side] = h
        gone = np.diag([1e-4, 1e-4, 1e-4, 1.0])
        gone[:3, 3] = (0, 0, 0.5)
        for j in ("club", "bow", "string_a", "string_b", "arrow"):
            out[j] = gone
        if self.bow:
            B = place(hands["l"], bow_tilt, 0, 0)
            out["bow"] = B
            top, bottom = apply(B, (0, 0.02, 0.58)), apply(B, (0, 0.02, -0.58))
            nock = apply(B, (0, 0.02, 0.0)) if draw is None else hands["r"]
            out["string_a"] = between(top, nock)
            out["string_b"] = between(bottom, nock)
            if draw is not None and draw > 0.05:
                out["arrow"] = between(nock, nock + (hands["l"] - nock) / max(np.linalg.norm(hands["l"] - nock), 1e-6)
                                       * 0.78)
        else:
            d = np.asarray(club, float)
            d = d / np.linalg.norm(d)
            out["club"] = between(hands["r"] - d * 0.14 * self.CLUB, hands["r"] + d * 0.86 * self.CLUB)
        if tip:
            # going over backwards: everything turned about its heels
            G = np.eye(4)
            G[:3, :3] = rot(-86 * tip, 0, 0)
            G[:3, 3] = (0, -0.7 * tip, 0.2 * tip)
            out = {k: G @ v for k, v in out.items()}
        return out

    def step(self, t, stride, lift, duty=0.6):
        feet = {}
        for side, ph in (("l", 0.0), ("r", 0.5)):
            u = (t - ph) % 1.0
            if u < duty:
                feet[side] = (-stride / 2 + stride * (u / duty), 0.0)
            else:
                s = (u - duty) / (1 - duty)
                feet[side] = (stride / 2 - stride * ease(s), lift * math.sin(math.pi * s))
        return feet

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        w = 2 * math.pi * t
        if state == "idle":
            b = 0.012 * math.sin(w)
            return self.frame(bob=b, lean=18 + 2 * math.sin(w), head=(3 * math.sin(w), 10 * math.sin(w)),
                              hand_r=(0.42, -0.16, 0.5 + b), hand_l=(-0.42, -0.14, 0.5 + b))
        if state in ("walk", "run"):
            run = state == "run"
            feet = self.step(t, 0.75 if run else 0.42, 0.22 if run else 0.1, 0.45 if run else 0.6)
            sw = (0.3 if run else 0.16) * math.sin(w)
            b = (0.035 if run else 0.018) * math.cos(2 * w)
            z = 0.62 if run else 0.5
            return self.frame(bob=b - (0.03 if run else 0.0), lean=30 if run else 21, twist=(9 if run else 5) * math.sin(w),
                              feet=feet, hand_l=(-0.42, -0.14 + sw, z + b + 0.08 * abs(sw)),
                              hand_r=(0.42, -0.14 - sw, z + b + 0.08 * abs(sw)),
                              club=(0.05, -0.35 if run else -0.5, -0.6 if run else -0.86),
                              head=(4 if run else 0, 0))
        if state == "attack":
            if self.bow:
                up = [0.3, 0.8, 1.0, 1.0, 1.0, 0.7, 0.2][f]
                pull = [0.0, 0.2, 0.65, 1.0, 0.0, 0.0, 0.0][f]
                bow = np.array([-0.2, -0.62 * up - 0.14 * (1 - up), 0.5 + 0.72 * up])
                if f in (1, 2, 3):
                    string = bow + np.array([0.06, 0.06 + 0.52 * pull, 0.0])
                    return self.frame(lean=8, twist=-14 * up, head=(0, 6), hand_l=bow, hand_r=string, bow_tilt=4,
                                      draw=pull)
                back = [0.1, 0, 0, 0, 0.62, 0.4, 0.2][f]
                return self.frame(lean=8, twist=-14 * up, head=(0, 6), hand_l=bow,
                                  hand_r=(0.3, -0.25 + back * 0.6, 0.6 + 0.6 * up), bow_tilt=4 + 14 * (1 - up))
            hand = [(0.4, -0.2, 0.62), (0.32, 0.02, 1.5), (0.26, 0.12, 1.66), (0.3, -0.42, 1.36), (0.3, -0.66, 0.66),
                    (0.36, -0.5, 0.56), (0.4, -0.26, 0.52)][f]
            club = [(0.05, -0.5, -0.86), (0, 0.45, 0.9), (0, 0.72, 0.7), (0, -0.62, 0.78), (0, -0.92, -0.38),
                    (0, -0.7, -0.7), (0.05, -0.5, -0.86)][f]
            lean = [18, 8, 3, 24, 42, 34, 22][f]
            return self.frame(lean=lean, hand_r=hand, club=club, hand_l=(-0.4, -0.25 - 0.1 * (lean > 20), 0.62),
                              head=(-6 if f in (1, 2) else 4, 0), bob=-0.04 if f in (4, 5) else 0.0,
                              feet={"l": (-0.12, 0.0), "r": (0.1, 0.0)})
        if state == "hurt":
            k = [1.0, 0.7, 0.25][f]
            return self.frame(lean=18 - 30 * k, head=(-14 * k, 12 * k), bob=-0.03 * k, shift=0.08 * k,
                              hand_l=(-0.55, -0.1 + 0.1 * k, 0.6 + 0.3 * k), hand_r=(0.55, -0.1 + 0.1 * k, 0.6 + 0.2 * k),
                              feet={"l": (0.06 * k, 0.0), "r": (-0.1 * k, 0.0)})
        k = [0.0, 0.2, 0.5, 0.8, 0.97, 1.0][f]
        return self.frame(lean=18 - 22 * k, head=(-20 * k, 0), tip=k,
                          hand_l=(-0.42 - 0.3 * k, -0.14 + 0.1 * k, 0.5 + 0.55 * k),
                          hand_r=(0.42 + 0.3 * k, -0.14 + 0.1 * k, 0.5 + 0.5 * k),
                          club=(0.4 * k + 0.05, -0.5 + 0.3 * k, -0.86 + 0.6 * k),
                          feet={"l": (-0.06 * k, 0.0), "r": (0.05 * k, 0.0)}, bow_tilt=18 + 50 * k)


CREATURES = [Boar(), Buffalo(), Vernees()] + [Bortzal(sex, o) for sex in ("m", "f") for o in (1, 2, 3, 4, 5)]


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(cs.main(argv, CREATURES, __doc__))
