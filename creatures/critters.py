"""
The little creatures of Larson's Game's Ambient milestone: a frog, a field
cricket and a dragonfly, each modelled here from a few rigid parts on a small
skeleton and drawn as 32-pixel pixel art (0.6 m across, the character's
1.875 cm a pixel) from the game's 24 views by creature_sprites.py. The
fireflies need no sprite: the game draws them as points of light.

    frog        a common frog, a little larger than life (17 cm), green with
                dark spots, a pale belly and gold eyes
        idle    12 frames, loops: sitting, breathing, the throat pulsing
        croak   10 frames, once: the throat swelling into a pale sac and back
        hop      8 frames, once: crouch, legs flung out behind, arms reaching,
                 landing, settling (the game carries it along the arc)
    cricket     a black field cricket (9 cm, twice life so it is seen at all)
        idle     8 frames, loops: feelers twitching
        chirp    6 frames, loops: wings raised and rubbed together
        hop      6 frames, once: the hind legs kicking
    dragonfly   a blue dragonfly (13 cm long, 15 cm across the wings)
        fly      4 frames, loops at 24 fps: the fore and hind wings beating
                 in turn (the game moves it, darting and hovering)

    /opt/bpy52/bin/python creatures/critters.py passes CACHE [only=frog] [threads=4]
    /opt/bpy52/bin/python creatures/critters.py draw CACHE \\
        /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]

What it writes, for each, the game's object-sprite contract:

    <name>/profile.json                    32 x 32 frames, 0.6 m, pivot, fps
    <name>/body/<state>_<elev>_<dir>.png   every state from every view
"""

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import creature_sprites as cs                                  # noqa: E402
from creature_sprites import Creature, Part, ellipsoid, tube, plate, ellipse, merge  # noqa: E402


def between(a, b, roll=0.0):
    """The matrix that lays a segment modelled from the origin along +y, one
    metre long, from a to b (scaled along its length only)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = max(np.linalg.norm(d), 1e-9)
    y = d / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = x, y * L, z
    M[:3, 3] = a
    return M


def knee(h, f, l1, l2, bend):
    """Where the joint between two segments of lengths l1, l2 from h to f
    lies, bent towards `bend`."""
    h, f, bend = np.asarray(h, float), np.asarray(f, float), np.asarray(bend, float)
    d = f - h
    L = np.linalg.norm(d)
    L = min(max(L, abs(l1 - l2) + 1e-6), l1 + l2 - 1e-6)
    u = d / max(np.linalg.norm(d), 1e-9)
    a = (l1 * l1 - l2 * l2 + L * L) / (2 * L)
    r = math.sqrt(max(l1 * l1 - a * a, 0.0))
    side = bend - (bend @ u) * u
    side /= max(np.linalg.norm(side), 1e-9)
    return h + u * a + side * r


def apply(M, p):
    return (M @ np.append(np.asarray(p, float), 1.0))[:3]


def unit_tube(r0, r1, seg=8):
    """A segment one metre long along +y, its radius r0 at the start and r1 at the end."""
    return tube([[0, 0, 0], [0, 0.5, 0], [0, 1, 0]], [r0, (r0 + r1) / 2, r1], seg=seg)


# ================================================================== the frog

class Frog(Creature):
    name = "frog"
    # drawn at game scale - about twice a real frog's size, a bullfrog of a frog - so it reads at the
    # camera's distance, at the character's pixel size (64 px over 1.2 m)
    res = 64
    pivot = 0.16
    scale = 2.6
    no_line = {"leg"}
    fps = 12
    states = {"idle": 12, "croak": 10, "hop": 8}
    ramps = {
        "skin": ["#213623", "#355316", "#5e8f2a", "#8edb7a", "#c3fec0"],
        "leg": ["#213623", "#355316", "#5e8f2a", "#7ea644", "#8edb7a"],
        "spot": ["#151506", "#011c10", "#01412b", "#355316", "#7ea644"],
        "belly": ["#41362f", "#b8a28c", "#e0be8f", "#f6e0b5", "#ffffff"],
        "throat": ["#64412b", "#e0be8f", "#f6e0b5", "#fff4d8", "#ffffff"],
        "eye": ["#171618", "#231101", "#a44f08", "#f9c36d", "#ffffff"],
    }
    shiny = {"eye", "skin"}
    BODY = np.array([0.0, 0.0, 0.048])
    HIP = (0.03, 0.05, -0.006)
    SHOULDER = (0.026, -0.03, -0.016)
    THIGH, SHIN, FOOT = 0.052, 0.05, 0.034

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", self.BODY)
        sk.add("throat", "body", (0, -0.05, -0.017))
        parts = [
            Part("torso", "skin", "body", ellipsoid((0, 0.012, 0), (0.042, 0.058, 0.03))),
            Part("belly", "belly", "body", ellipsoid((0, 0.004, -0.009), (0.038, 0.05, 0.024))),
            Part("head", "skin", "body", ellipsoid((0, -0.047, 0.006), (0.037, 0.032, 0.022))),
            Part("eye_l", "eye", "body", ellipsoid((-0.021, -0.052, 0.024), (0.012, 0.012, 0.012), 10, 6)),
            Part("eye_r", "eye", "body", ellipsoid((0.021, -0.052, 0.024), (0.012, 0.012, 0.012), 10, 6)),
            Part("spots", "spot", "body", merge(
                ellipsoid((-0.017, 0.018, 0.024), (0.011, 0.015, 0.008), 8, 5),
                ellipsoid((0.017, 0.022, 0.024), (0.01, 0.013, 0.008), 8, 5),
                ellipsoid((0, 0.048, 0.019), (0.012, 0.01, 0.008), 8, 5))),
            Part("throat", "throat", "throat", ellipsoid((0, 0, 0), (0.018, 0.016, 0.012), 10, 6)),
        ]
        for s, side in ((-1, "l"), (1, "r")):
            for seg, r0, r1 in (("thigh", 0.012, 0.009), ("shin", 0.009, 0.007), ("foot", 0.007, 0.005),
                                ("arm", 0.0065, 0.005)):
                j = sk.add(f"{seg}_{side}", None, (0, 0, 0))
                parts.append(Part(f"{seg}_{side}", "leg", j, unit_tube(r0, r1)))
        return parts

    # a pose: the body's height and pitch, the throat's swell, where each
    # ankle and toe and hand is (x out from the middle, y back, z up)
    def frame(self, lift=0.0, pitch=-18.0, swell=1.0, ankle=(0.05, 0.036, 0.012), toe=(0.062, -0.004, 0.002),
              hand=(0.034, -0.058, 0.003), knee_bend=(0.5, -1.0, 0.6)):
        out = {}
        body = cs.Skeleton()
        body.add("root", None, (0, 0, 0))
        body.add("body", "root", self.BODY + [0, 0, lift])
        W = body.solve({"body": (pitch, 0, 0)})
        B = W["body"]
        out["body"] = B
        out["throat"] = ((0, 0, 0), (0, 0, 0), (swell, swell, swell * 0.9))
        for s, side in ((-1, "l"), (1, "r")):
            hip = apply(B, (s * self.HIP[0], self.HIP[1], self.HIP[2]))
            an = np.array([s * ankle[0], ankle[1], ankle[2]])
            tp = np.array([s * toe[0], toe[1], toe[2]])
            kn = knee(hip, an, self.THIGH, self.SHIN, (s * knee_bend[0], knee_bend[1], knee_bend[2]))
            out[f"thigh_{side}"] = between(hip, kn)
            out[f"shin_{side}"] = between(kn, an)
            out[f"foot_{side}"] = between(an, tp)
            sh = apply(B, (s * self.SHOULDER[0], self.SHOULDER[1], self.SHOULDER[2]))
            out[f"arm_{side}"] = between(sh, (s * hand[0], hand[1], hand[2]))
        return out

    def pose(self, state, f):
        if state == "idle":
            t = f / self.states["idle"]
            return self.frame(lift=0.0015 * math.sin(2 * math.pi * t), swell=1.0 + 0.18 * max(0, math.sin(4 * math.pi * t)))
        if state == "croak":
            sw = [1.0, 1.35, 1.8, 2.2, 2.35, 2.3, 2.0, 1.5, 1.15, 1.0][f]
            return self.frame(swell=sw, pitch=-18 - 4 * (sw - 1) / 1.35)
        # the hop
        keys = [
            dict(lift=-0.008, pitch=-24),                                          # crouch
            dict(lift=0.006, pitch=-30, ankle=(0.04, 0.085, 0.02), toe=(0.045, 0.11, 0.004),
                 hand=(0.03, -0.07, 0.03)),                                         # push off
            dict(lift=0.01, pitch=-12, ankle=(0.035, 0.115, 0.03), toe=(0.035, 0.15, 0.025),
                 hand=(0.03, -0.095, 0.03), knee_bend=(0.6, 0.2, 1.0)),             # stretched out
            dict(lift=0.01, pitch=-4, ankle=(0.04, 0.11, 0.03), toe=(0.04, 0.145, 0.02),
                 hand=(0.032, -0.09, 0.012), knee_bend=(0.6, 0.0, 1.0)),
            dict(lift=0.006, pitch=4, ankle=(0.05, 0.08, 0.03), toe=(0.055, 0.1, 0.012),
                 hand=(0.034, -0.08, 0.0), knee_bend=(0.6, -0.5, 1.0)),              # arms down to land
            dict(lift=-0.006, pitch=-6, ankle=(0.052, 0.05, 0.02), toe=(0.06, 0.03, 0.004),
                 hand=(0.036, -0.066, 0.002)),                                      # landed
            dict(lift=-0.006, pitch=-16),
            dict(lift=-0.002, pitch=-18),
        ]
        return self.frame(**keys[f])


# ================================================================== the cricket

class Cricket(Creature):
    name = "cricket"
    res = 64
    pivot = 0.12
    scale = 2.5
    fps = 12
    states = {"idle": 8, "chirp": 6, "hop": 6}
    ramps = {
        "shell": ["#171618", "#171618", "#231c18", "#41362f", "#918780"],
        "wing": ["#171618", "#231101", "#4d1b02", "#6d361a", "#884d2d"],
        "leg": ["#171618", "#231101", "#41362f", "#64412b", "#98774a"],
    }
    shiny = {"shell"}
    no_line = {"leg", "shell_thin"}
    BODY = np.array([0.0, 0.004, 0.018])

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", self.BODY)
        sk.add("wings", "body", (0, -0.004, 0.008))
        parts = [
            Part("abdomen", "shell", "body", ellipsoid((0, 0.02, 0), (0.012, 0.026, 0.009))),
            Part("thorax", "shell", "body", ellipsoid((0, -0.012, 0.002), (0.012, 0.011, 0.01))),
            Part("head", "shell", "body", ellipsoid((0, -0.027, 0.003), (0.011, 0.01, 0.01))),
            Part("wing_l", "wing", "wings", merge(plate(ellipse(-0.006, 0.022, 0.009, 0.027)))),
            Part("wing_r", "wing", "wings", merge(plate(ellipse(0.006, 0.022, 0.009, 0.027)))),
        ]
        for side in ("l", "r"):
            for seg, r0, r1 in (("femur", 0.0065, 0.004), ("tibia", 0.004, 0.003), ("front", 0.0035, 0.003),
                                ("mid", 0.0035, 0.003), ("feeler", 0.0032, 0.0025)):
                j = sk.add(f"{seg}_{side}", None, (0, 0, 0))
                parts.append(Part(f"{seg}_{side}", "leg" if seg != "feeler" else "shell", j, unit_tube(r0, r1, 6)))
        return parts

    def frame(self, lift=0.0, pitch=0.0, wing=(0, 0), knee_up=0.032, foot=(0.024, 0.052, 0.0), feeler=(0.0, 0.0)):
        sk = cs.Skeleton()
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", self.BODY + [0, 0, lift])
        sk.add("wings", "body", (0, -0.004, 0.008))
        W = sk.solve({"body": (pitch, 0, 0), "wings": (wing[0], 0, wing[1])})
        B = W["body"]
        out = {"body": B, "wings": W["wings"]}
        for s, side in ((-1, "l"), (1, "r")):
            hip = apply(B, (s * 0.009, 0.006, -0.004))
            ft = np.array([s * foot[0], foot[1], foot[2]])
            kn = knee(hip, ft, 0.034, 0.034, (s * 0.3, 0.2, 1.0))
            kn[2] = max(kn[2], min(knee_up, kn[2] + 0.01))
            out[f"femur_{side}"] = between(hip, kn)
            out[f"tibia_{side}"] = between(kn, ft)
            out[f"front_{side}"] = between(apply(B, (s * 0.008, -0.014, -0.006)), (s * 0.022, -0.034, 0.0))
            out[f"mid_{side}"] = between(apply(B, (s * 0.009, -0.002, -0.006)), (s * 0.027, 0.004, 0.0))
            fa = feeler[0] if s < 0 else feeler[1]
            base = apply(B, (s * 0.004, -0.034, 0.007))
            tip = apply(B, (s * (0.03 + 0.01 * math.sin(math.radians(fa))), -0.085, 0.028 + 0.012 * math.cos(math.radians(fa))))
            out[f"feeler_{side}"] = between(base, tip)
        return out

    def pose(self, state, f):
        if state == "idle":
            a = [0, 20, 35, 20, 0, -15, -25, -10][f]
            b = [10, 0, -15, -25, -10, 10, 25, 20][f]
            return self.frame(feeler=(a, b))
        if state == "chirp":
            return self.frame(wing=(-22, [6, -6, 6, -6, 6, -6][f]), feeler=(10, -10))
        keys = [dict(lift=-0.004, pitch=-8, foot=(0.024, 0.045, 0.0)),
                dict(lift=0.004, pitch=-20, foot=(0.02, 0.08, 0.0)),
                dict(lift=0.006, pitch=-10, foot=(0.018, 0.09, 0.01)),
                dict(lift=0.004, pitch=0, foot=(0.02, 0.075, 0.008)),
                dict(lift=0.0, pitch=4, foot=(0.024, 0.058, 0.0)),
                dict(lift=0.0, pitch=0)]
        return self.frame(**keys[f])


# ================================================================== the dragonfly

class Dragonfly(Creature):
    name = "dragonfly"
    res = 64
    pivot = 0.12
    scale = 2.2
    fps = 24
    states = {"fly": 4}
    ramps = {
        "thorax": ["#001f21", "#1a7961", "#2f9c75", "#55c77b", "#8edb7a"],
        "tail": ["#1a024e", "#3711a4", "#5d86fa", "#92b9ff", "#c2e4ff"],
        "eye": ["#001f21", "#01412b", "#118952", "#55c77b", "#c3fec0"],
        "wing": ["#636092", "#92b9ff", "#c2e4ff", "#e6f4ff", "#ffffff"],
    }
    shiny = {"tail", "eye", "wing"}
    no_line = {"tail"}
    alpha = {"wing": 0.6}
    BODY = np.array([0.0, 0.0, 0.04])
    WINGS = {"fore_l": (-0.004, -0.017, 0.009), "fore_r": (0.004, -0.017, 0.009),
             "hind_l": (-0.004, -0.004, 0.009), "hind_r": (0.004, -0.004, 0.009)}

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", self.BODY)
        parts = [
            Part("thorax", "thorax", "body", ellipsoid((0, -0.01, 0), (0.011, 0.016, 0.012))),
            Part("head", "eye", "body", ellipsoid((0, -0.032, 0.002), (0.013, 0.009, 0.011))),
            Part("tail", "tail", "body", tube([[0, 0.004, 0], [0, 0.04, 0.002], [0, 0.075, 0.004], [0, 0.1, 0.007]],
                                              [0.0075, 0.0065, 0.006, 0.005], seg=8)),
        ]
        for name, at in self.WINGS.items():
            s = -1 if name.endswith("_l") else 1
            hind = name.startswith("hind")
            sk.add(name, "body", at)
            parts.append(Part(name, "wing", name, plate(
                [(s * x, y) for x, y in ellipse(0.039, 0.0, 0.036, 0.011 if hind else 0.009, n=16)])))
        return parts

    def pose(self, state, f):
        fore = [32, 6, -28, 6][f]
        hind = [-26, 6, 34, 6][f]
        out = {}
        for name in self.WINGS:
            s = -1 if name.endswith("_l") else 1
            a = fore if name.startswith("fore") else hind
            sweep = -6 if name.startswith("fore") else 8
            out[name] = (0, -s * a, s * sweep)
        return out


CREATURES = [Frog(), Cricket(), Dragonfly()]

if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    sys.exit(cs.main(argv, CREATURES, __doc__))
