"""
The animals of Larson's Game: the farm's, the woods', the water's and a few
small ones - each modelled here from rigid parts on a small skeleton, posed
frame by frame, and drawn by creature_sprites.py as pixel art (the
character's 1.875 cm a pixel) from the game's 24 views (8 directions x 3
camera heights), the object-sprite contract the critters use.

    four legs      horse, cow, bear, sheep, pig, dog, fox, cat
                   idle (breathing, the tail and ears going), walk, run (a
                   gallop for the hoofed and the bear, a trot - in a bound
                   for the cat and the fox), eat (head down, grazing or
                   sniffing at the ground)
    hoppers        rabbit, squirrel: idle (sitting up, nose and ears
                   twitching), hop, eat (nibbling)
    birds          duck, goose, swan: idle, walk (a waddle), swim (the
                   game sinks it to its waterline), fly, attack (neck out,
                   wings up, hissing: the goose and the swan), eat
    insects        butterfly, bee: fly (drawn at game scale, several times
                   life, so they are seen at all)
    lizard         iguana: idle (the head bobbing), walk (the body swinging)
    saddled        horse_saddled: the horse with its tack on - a red pad, the
                   leather seat with its pommel and cantle, the flaps, the
                   girth, the stirrups on their leathers, the bridle and the
                   reins from the bit to the pommel - in the horse's states,
                   for the game to sit the rider on

    /opt/bpy52/bin/python creatures/animals.py passes CACHE [only=horse,cow] [threads=4]
    /opt/bpy52/bin/python creatures/animals.py draw CACHE \\
        /path/to/Larsons-Game/assets/sprites/objects [preview=creatures/previews]
    python creatures/animals.py mount creatures/mount/horse_mount.npz \\
        /path/to/Larsons-Game/assets/sprites/objects

`mount` writes the saddled horse standing as a mesh (the rider's scene holds
it out: generic_feminine_model/feminine_model_ride.py) and, beside its sheets,
ride.json: where the seat is standing and in each frame of each state, which
the game sits the rider on.

Each writes <name>/profile.json and <name>/body/<state>_<elev>_<dir>.png.
Every animal faces -y (its front towards the "s" view's camera), +z up, its
feet on z = 0; the game moves it about and turns it.
"""

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import creature_sprites as cs                                  # noqa: E402
from creature_sprites import Creature, Part, ellipsoid, tube, plate, ellipse, merge, rot  # noqa: E402
from critters import between, knee, apply, unit_tube          # noqa: E402

PIXEL = cs.PIXEL


def res_for(metres):
    """The frame's pixels for `metres` across at the character's pixel size, a multiple of 8."""
    return int(math.ceil(metres / PIXEL / 8.0) * 8)


def place(at, rx=0.0, ry=0.0, rz=0.0):
    """A joint placed outright at `at`, turned (degrees, x then y then z)."""
    M = np.eye(4)
    M[:3, :3] = rot(rx, ry, rz)
    M[:3, 3] = at
    return M


# the light from the upper left and in front, towards the viewer (the normals' camera space has z
# going into the picture)
FRONT_LIT = (-0.55, 0.62, -0.56)


def deepen(mesh, k0, k1):
    """A segment's mesh (along +y, 0 to 1) made deeper than wide: its z stretched k0 times at the
    start and k1 at the end - a horse's neck, flat-sided and deep where it leaves the chest."""
    v, f = mesh
    v = np.array(v, float)
    v[:, 2] *= k0 + (k1 - k0) * np.clip(v[:, 1], 0, 1)
    return v, f


def squash(mesh, kx=1.0, ky=1.0, kz=1.0, about=(0.0, 0.0, 0.0)):
    """A mesh scaled along its axes about a point."""
    v, f = mesh
    c = np.asarray(about, float)
    return (np.array(v, float) - c) * np.array([kx, ky, kz]) + c, f


def _quat(R):
    """The unit quaternion (w, x, y, z) of a rotation matrix."""
    t = np.trace(R)
    if t > 0:
        k = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * k, (R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k])
    i = int(np.argmax(np.diag(R)))
    j, m = (i + 1) % 3, (i + 2) % 3
    k = math.sqrt(1.0 + R[i, i] - R[j, j] - R[m, m]) * 2
    q = np.zeros(4)
    q[0] = (R[m, j] - R[j, m]) / k
    q[1 + i] = 0.25 * k
    q[1 + j] = (R[j, i] + R[i, j]) / k
    q[1 + m] = (R[m, i] + R[i, m]) / k
    return q


def _rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def blend(A, B, w):
    """A placement between A and B (w: 0 A, 1 B): the turn slerped, the scale and the place mixed."""
    sa, sb = np.linalg.norm(A[:3, :3], axis=0), np.linalg.norm(B[:3, :3], axis=0)
    qa, qb = _quat(A[:3, :3] / sa), _quat(B[:3, :3] / sb)
    if qa @ qb < 0:
        qb = -qb
    d = min(1.0, max(-1.0, float(qa @ qb)))
    th = math.acos(d)
    q = qa * (1 - w) + qb * w if th < 1e-4 else (math.sin((1 - w) * th) * qa + math.sin(w * th) * qb) / math.sin(th)
    M = np.eye(4)
    M[:3, :3] = _rotation(q) @ np.diag(sa * (1 - w) + sb * w)
    M[:3, 3] = A[:3, 3] * (1 - w) + B[:3, 3] * w
    return M


def ease(s):
    return 0.5 - 0.5 * math.cos(math.pi * s)


# ================================================================== four legs

class Quadruped(Creature):
    """A four-legged animal from a handful of numbers: its barrel, neck,
    head, ears, tail and legs (metres, at life size), its colours, and how it
    goes. Subclasses set the numbers; the poses are worked out here."""
    light = FRONT_LIT

    states = {"idle": 8, "walk": 8, "run": 6, "eat": 8}
    fps = 10
    super = 3
    inner_lines = False
    # the barrel: half its width, half its length, half its height, and how high its middle stands
    BODY = (0.3, 0.75, 0.35)
    HEIGHT = 1.15
    # where the legs meet it (x out, y back, z up from its middle), the front's and the hind's
    SHOULDER = (0.2, -0.55, -0.15)
    HIP = (0.2, 0.55, -0.1)
    # each leg's two long bones and its foot (pastern and hoof, or paw), and their thickness
    FRONT = (0.5, 0.42, 0.14)
    HIND = (0.52, 0.45, 0.14)
    LEG_R = (0.07, 0.045, 0.04)
    # the neck: where it leaves the barrel, its length, its angle above level, its thickness
    NECK_AT = (0.0, -0.7, 0.2)
    NECK = 0.75
    NECK_UP = 45.0
    NECK_R = (0.2, 0.12)
    NECK_DEEP = (1.0, 1.0)               # the neck's depth over its width, at the chest and at the head
    HEAD_TILT = 10.0                     # how far the nose points below level, standing
    # the head: its skull's radii, its snout's length and radii, the eye's size
    HEAD = (0.11, 0.15, 0.12)
    SNOUT = (0.32, 0.08, 0.09)
    EYE = 0.025
    EARS = "point"                       # point, round, floppy, long
    EAR = (0.035, 0.11)                  # its width and length
    HORNS = 0.0
    # the tail: its length, its thickness at the root and the tip, how it hangs (degrees below level)
    TAIL = (0.6, 0.06, 0.05)
    TAIL_DROP = 70.0
    TAIL_HAIR = False                    # a horse's: hair, not a tail of its own
    MANE = False
    # how it goes: the walk's and the run's stride and the foot's lift, and its run's gait
    WALK = (0.6, 0.12)
    RUN = (1.2, 0.3)
    GAIT = "gallop"                      # gallop, trot, bound
    EAT_DROP = 0.0                       # how far the shoulders sink as it grazes
    EAT_NECK = 55.0                      # grazing: the neck's angle below level
    EAT_HEAD = 35.0                      # and the head's further tilt
    EXTRA = ()                           # (name, material, mesh, joint) more parts: patches, an udder
    MATS = {"coat": "coat", "belly": "coat", "leg": "coat", "foot": "hoof", "snout": "coat", "nose": "nose",
            "ear": "coat", "tail": "coat", "chest": "coat", "head": "coat"}

    # --- the model ---

    def build(self, sk):
        bw, bl, bh = self.BODY
        m = self.MATS
        sk.add("root", None, (0, 0, 0))
        for j in ("body", "neck", "head", "tail_1", "tail_2"):
            sk.add(j, None, (0, 0, 0))
        parts = [
            Part("barrel", m["coat"], "body", ellipsoid((0, 0, 0), (bw, bl, bh), 16, 10)),
            Part("chest", m["chest"], "body", ellipsoid((0, -bl * 0.55, -bh * 0.02), (bw * 0.97, bl * 0.45,
                                                                                      bh * 0.97), 14, 9)),
            Part("rump", m["coat"], "body", ellipsoid((0, bl * 0.55, bh * 0.06), (bw * 0.98, bl * 0.42, bh * 0.92),
                                                      14, 9)),
            Part("belly", m["belly"], "body", ellipsoid((0, 0.0, -bh * 0.35), (bw * 0.85, bl * 0.7, bh * 0.6), 14, 8)),
        ]
        r0, r1 = self.NECK_R
        parts.append(Part("neck", m["coat"], "neck", deepen(unit_tube(r0, r1, 12), *self.NECK_DEEP)))
        if self.MANE:                    # along the crest, the neck's deeper side
            k0, k1 = self.NECK_DEEP
            crest = [[0, t, (r0 + (r1 - r0) * t) * (k0 + (k1 - k0) * min(t, 1.0)) * 0.93]
                     for t in (0.0, 0.35, 0.7, 1.08)]
            parts.append(Part("mane", "mane", "neck", tube(crest, [0.05, 0.05, 0.045, 0.035], seg=8)))
        parts += self.head_parts()
        tl, t0, t1 = self.TAIL
        tm = "mane" if self.TAIL_HAIR else m["tail"]
        parts.append(Part("tail_1", tm, "tail_1", unit_tube(t0, (t0 + t1) / 2, 8)))
        parts.append(Part("tail_2", self.TAIL_TIP if hasattr(self, "TAIL_TIP") else tm, "tail_2",
                          unit_tube((t0 + t1) / 2, t1, 8)))
        for leg in ("fl", "fr", "hl", "hr"):
            ra, rb, rc = self.LEG_R
            for seg, a, b, mat in (("upper", ra, rb, m["leg"] if leg[0] == "f" else m["leg"]),
                                   ("lower", rb, rc, m["leg"]), ("foot", rc, rc * 1.15, m["foot"])):
                j = sk.add(f"{leg}_{seg}", None, (0, 0, 0))
                upper_mat = m["coat"] if seg == "upper" else mat
                parts.append(Part(f"{leg}_{seg}", upper_mat, j, unit_tube(a, b, 8)))
        for name, mat, mesh, joint in self.EXTRA:
            parts.append(Part(name, mat, joint, mesh))
        return parts

    def head_parts(self):
        hx, hy, hz = self.HEAD
        sl, sw, sh = self.SNOUT
        m = self.MATS
        parts = [
            Part("skull", m["head"], "head", ellipsoid((0, 0, 0), (hx, hy, hz), 12, 8)),
            # the muzzle: a tube tapering from inside the skull to the nose, narrower than it is deep
            Part("snout", m["snout"], "head", squash(tube(
                [[0, -hy * 0.1, -hz * 0.12], [0, -hy * 0.6 - sl * 0.45, -hz * 0.3], [0, -hy * 0.6 - sl, -hz * 0.32]],
                [hz * 0.8, sh * 1.05, sh * 0.9], seg=12), kx=sw / sh)),
            Part("nose", m["nose"], "head", ellipsoid((0, -hy * 0.6 - sl * 1.08, -hz * 0.22), (sw * 0.65, sw * 0.32,
                                                                                               sh * 0.55), 8, 6)),
            Part("eye_l", "eye", "head", ellipsoid((-hx * 0.78, -hy * 0.42, hz * 0.32), (self.EYE,) * 3, 8, 6)),
            Part("eye_r", "eye", "head", ellipsoid((hx * 0.78, -hy * 0.42, hz * 0.32), (self.EYE,) * 3, 8, 6)),
        ]
        ew, el = self.EAR
        for s, side in ((-1, "l"), (1, "r")):
            if self.EARS == "point":
                mesh = tube([[s * hx * 0.55, hy * 0.05, hz * 0.7], [s * hx * 0.62, hy * 0.1, hz * 0.7 + el * 0.55],
                             [s * hx * 0.66, hy * 0.12, hz * 0.7 + el]], [ew, ew * 0.7, ew * 0.15], seg=6)
            elif self.EARS == "long":
                mesh = tube([[s * hx * 0.35, hy * 0.2, hz * 0.7], [s * hx * 0.5, hy * 0.45, hz * 0.7 + el * 0.55],
                             [s * hx * 0.55, hy * 0.55, hz * 0.7 + el]], [ew, ew * 1.1, ew * 0.5], seg=6)
            elif self.EARS == "round":
                mesh = ellipsoid((s * hx * 0.72, hy * 0.15, hz * 0.85), (ew, ew * 0.55, el), 8, 6)
            else:                           # floppy: hanging at the sides
                mesh = tube([[s * hx * 0.85, hy * 0.05, hz * 0.55], [s * (hx + el * 0.45), -hy * 0.1, hz * 0.25],
                             [s * (hx + el * 0.55), -hy * 0.25, hz * -0.15]], [ew * 0.6, ew, ew * 0.5], seg=6)
            parts.append(Part(f"ear_{side}", m["ear"], "head", mesh))
            if self.HORNS > 0:
                h = self.HORNS
                parts.append(Part(f"horn_{side}", "horn", "head", tube(
                    [[s * hx * 0.6, hy * 0.15, hz * 0.8], [s * (hx + h * 0.6), hy * 0.1, hz * 0.85 + h * 0.2],
                     [s * (hx + h * 0.8), -hy * 0.1, hz * 0.95 + h * 0.6]], [h * 0.22, h * 0.15, h * 0.04], seg=6)))
        return parts

    # --- the poses ---

    def gait(self, kind):
        if kind == "walk":
            return {"hl": 0.0, "fl": 0.25, "hr": 0.5, "fr": 0.75}, 0.62
        if self.GAIT == "trot":
            return {"fl": 0.0, "hr": 0.0, "fr": 0.5, "hl": 0.5}, 0.45
        if self.GAIT == "bound":
            return {"hl": 0.0, "hr": 0.06, "fl": 0.5, "fr": 0.56}, 0.38
        return {"hl": 0.0, "hr": 0.1, "fl": 0.42, "fr": 0.52}, 0.36

    def foot_path(self, u, duty, stride, lift):
        """Where a foot is, back from its rest (y) and up (z), at u of its cycle - planted for `duty` of it."""
        if u < duty:
            s = u / duty
            return -stride / 2 + stride * s, 0.0, 0.0
        s = (u - duty) / (1 - duty)
        return stride / 2 - stride * ease(s), lift * math.sin(math.pi * s), math.sin(math.pi * s)

    def frame(self, bob=0.0, pitch=0.0, neck_up=None, neck_yaw=0.0, head_pitch=0.0, tail=(0.0, 0.0),
              feet=None, ears=0.0, breathe=1.0, shoulders=0.0):
        bw, bl, bh = self.BODY
        out = {}
        B = place((0, 0, self.HEIGHT + bob), pitch, 0, 0)
        if breathe != 1.0:
            S = np.diag([breathe, 1.0, breathe, 1.0])
            B = B @ S
        out["body"] = B
        a = math.radians(self.NECK_UP if neck_up is None else neck_up)
        yaw = math.radians(neck_yaw)
        n0 = apply(B, self.NECK_AT)
        d = np.array([math.sin(yaw) * math.cos(a), -math.cos(yaw) * math.cos(a), math.sin(a)])
        n1 = n0 + d * self.NECK
        out["neck"] = between(n0, n1)
        hy = self.HEAD[1]
        out["head"] = place(n1 + d * hy * 0.35 + np.array([0, 0, -self.HEAD[2] * 0.15]),
                            head_pitch + self.HEAD_TILT, 0, neck_yaw)
        tl = self.TAIL[0]
        t0 = apply(B, (0, bl * 0.95, bh * 0.45))
        drop = math.radians(self.TAIL_DROP + tail[1])
        sw = math.radians(tail[0])
        t1 = t0 + np.array([math.sin(sw) * math.cos(drop), math.cos(sw) * math.cos(drop), -math.sin(drop)]) * tl * 0.5
        drop2 = drop + math.radians(12)
        sw2 = sw * 1.6
        t2 = t1 + np.array([math.sin(sw2) * math.cos(drop2), math.cos(sw2) * math.cos(drop2),
                            -math.sin(drop2)]) * tl * 0.5
        out["tail_1"] = between(t0, t1)
        out["tail_2"] = between(t1, t2)
        feet = feet or {}
        for leg in ("fl", "fr", "hl", "hr"):
            front = leg[0] == "f"
            s = -1 if leg[1] == "l" else 1
            at = self.SHOULDER if front else self.HIP
            top = apply(B, (s * at[0], at[1], at[2]))
            l1, l2, l3 = self.FRONT if front else self.HIND
            fy, fz, fold = feet.get(leg, (0.0, 0.0, 0.0))
            toe = np.array([s * (at[0] + 0.01), at[1] + fy, fz])
            if front:
                toe[2] += shoulders * 0
            ank = toe + np.array([0, -l3 * 0.55 * fold if front else l3 * 0.55 * fold,
                                  l3 * math.sqrt(max(0.0, 1 - 0.3 * fold * fold))])
            kn = knee(top, ank, l1, l2, (0, -1.0 if front else 1.0, 0.0))
            out[f"{leg}_upper"] = between(top, kn)
            out[f"{leg}_lower"] = between(kn, ank)
            out[f"{leg}_foot"] = between(ank, toe)
        out.update(self.extra_pose(B, ears))
        return out

    def extra_pose(self, B, ears):
        return {}

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        if state == "idle":
            return self.frame(bob=0.006 * math.sin(2 * math.pi * t), breathe=1.0 + 0.02 * math.sin(2 * math.pi * t),
                              tail=(18 * math.sin(2 * math.pi * t), 0), neck_yaw=10 * math.sin(2 * math.pi * t),
                              head_pitch=4 * math.sin(4 * math.pi * t))
        if state == "eat":
            chew = math.sin(2 * math.pi * t)
            return self.frame(neck_up=-self.EAT_NECK, head_pitch=self.EAT_HEAD + 6 * chew,
                              bob=-self.EAT_DROP, pitch=4, tail=(12 * math.sin(2 * math.pi * t), 0),
                              neck_yaw=6 * math.sin(2 * math.pi * t))
        kind = "walk" if state == "walk" else "run"
        phases, duty = self.gait(kind)
        stride, lift = self.WALK if kind == "walk" else self.RUN
        feet = {}
        for leg, ph in phases.items():
            u = (t - ph) % 1.0
            feet[leg] = self.foot_path(u, duty, stride, lift)
        if kind == "walk":
            bob = 0.012 * math.cos(4 * math.pi * t)
            return self.frame(bob=bob, feet=feet, neck_up=self.NECK_UP - 4 + 4 * math.cos(4 * math.pi * t),
                              tail=(10 * math.sin(2 * math.pi * t), 0))
        # the run: the body rocks with the stride and stretches out
        rock = math.sin(2 * math.pi * t)
        return self.frame(bob=0.04 * math.cos(2 * math.pi * t) - 0.02, pitch=5 * rock, feet=feet,
                          neck_up=self.NECK_UP - 12 + 6 * rock, tail=(0, -25 + 8 * rock))


CREAM = ["#41362f", "#b8a28c", "#e0be8f", "#f6e0b5", "#ffffff"]
WHITE = ["#41362f", "#9a9590", "#d8d4cf", "#f4f1ec", "#ffffff"]
BLACKISH = ["#171618", "#171618", "#231c18", "#41362f", "#64585a"]
EYES = ["#171618", "#171618", "#231101", "#41362f", "#ffffff"]
HOOF = ["#171618", "#231c18", "#41362f", "#64585a", "#7f7570"]
PINK = ["#64412b", "#c97b7b", "#eba0a0", "#f8c4c0", "#ffe0dc"]


class Horse(Quadruped):
    name = "horse"
    res = res_for(2.9)
    pivot = 1.05
    BODY = (0.27, 0.72, 0.33)
    HEIGHT = 1.22
    SHOULDER = (0.17, -0.52, -0.16)
    HIP = (0.17, 0.55, -0.1)
    FRONT = (0.46, 0.4, 0.17)
    HIND = (0.5, 0.42, 0.17)
    LEG_R = (0.075, 0.045, 0.038)
    NECK_AT = (0.0, -0.5, 0.08)
    NECK = 0.92
    NECK_UP = 52
    NECK_R = (0.18, 0.11)
    NECK_DEEP = (1.75, 1.2)
    HEAD_TILT = 42
    HEAD = (0.105, 0.14, 0.12)
    SNOUT = (0.36, 0.08, 0.095)
    EAT_NECK = 62
    EAT_HEAD = 35
    EAT_DROP = 0.04
    EYE = 0.024
    EAR = (0.03, 0.12)
    TAIL = (0.75, 0.07, 0.06)
    TAIL_DROP = 72
    TAIL_HAIR = True
    MANE = True
    WALK = (0.62, 0.14)
    RUN = (1.3, 0.32)
    ramps = {"coat": ["#231101", "#4d1b02", "#884d2d", "#b4703f", "#d9a066"],
             "mane": ["#171618", "#171618", "#231c18", "#41362f", "#64412b"],
             "hoof": HOOF, "nose": ["#171618", "#231c18", "#41362f", "#64412b", "#884d2d"], "eye": EYES}
    MATS = dict(Quadruped.MATS, nose="nose")
    shiny = {"eye", "coat"}


# ================================================================== the saddled horse

LEATHER = ["#120c08", "#2a1609", "#46260f", "#6a3c18", "#8f5a2a"]
BLANKET = ["#231101", "#5a1414", "#8c1c1c", "#b83a2a", "#d8644a"]
STRAP = ["#120c08", "#1c120a", "#2e1c0e", "#46260f", "#6a3c18"]
IRON = ["#171618", "#41362f", "#64585a", "#9a9590", "#d8d4cf"]


class SaddledHorse(Horse):
    """The horse with its tack on, for riding: a saddle (a red pad under it,
    a dipped leather seat rising to the pommel and the cantle, the flaps
    down its sides), the girth round its belly, the stirrups hanging on their
    leathers, a bridle on its head and the reins from the bit back to the
    pommel. The game swaps the horse's sheets for these when it is saddled.

    Its rider is drawn by the game over it, from the character's own sheets
    (the ride states, generic_*_model/*_ride.py), sitting at SEAT - where
    on the saddle that is frame by frame is in ride.json (`mount`, below)."""
    name = "horse_saddled"
    # the seat's lowest point (body frame: x side, y back, z up from the barrel's middle) is worked
    # out from the barrel: SEAT_Y along it, on the leather
    SEAT_Y = -0.08
    SEAT_LIFT = 0.035
    STIRRUP = (0.32, -0.14, -0.30)       # the stirrup's tread (x out, y back, z up from the body's middle)
    BIT = (0.075, -0.40, -0.07)          # the bit's rings on the head (x out, y back, z up)
    ramps = dict(Horse.ramps, leather=LEATHER, blanket=BLANKET, strap=STRAP, iron=IRON)
    shiny = Horse.shiny | {"iron", "leather"}
    # what the rider is cut against and the cloth falls on (mount.npz): the horse and the saddle,
    # not the thin tack - the reins, the leathers and the stirrups, the bridle's straps
    THIN = ("rein", "leather_", "stirrup_", "noseband", "cheek_", "crown", "bit_")

    # --- the barrel's surface, for laying the tack on it

    def _shapes(self):
        bw, bl, bh = self.BODY
        return [((0, 0, 0), (bw, bl, bh)),
                ((0, -bl * 0.55, -bh * 0.02), (bw * 0.97, bl * 0.45, bh * 0.97)),
                ((0, bl * 0.55, bh * 0.06), (bw * 0.98, bl * 0.42, bh * 0.92)),
                ((0, 0.0, -bh * 0.35), (bw * 0.85, bl * 0.7, bh * 0.6))]

    def surface(self, y, a):
        """How far from the body's axis at y its skin is, going out at angle a
        (radians from straight up, + to +x): the barrel, the chest, the rump and
        the belly, whichever reaches furthest."""
        o = np.array([0.0, y, 0.0])
        d = np.array([math.sin(a), 0.0, math.cos(a)])
        best = 0.0
        for c, r in self._shapes():
            c, r = np.asarray(c, float), np.asarray(r, float)
            oc, dd = (o - c) / r, d / r
            A, B, C = dd @ dd, 2 * oc @ dd, oc @ oc - 1
            disc = B * B - 4 * A * C
            if disc < 0:
                continue
            best = max(best, (-B + math.sqrt(disc)) / (2 * A))
        return best

    def on(self, y, a, lift):
        t = self.surface(y, a) + lift
        return np.array([math.sin(a) * t, y, math.cos(a) * t])

    def drape(self, y0, y1, a0, a1, inner, outer, nu=9, nv=11):
        """A slab laid over the skin between y0..y1 and angles a0..a1 (degrees):
        its underside `inner` off the skin, its top outer(y, a) - a number or
        a function of where (u, v 0..1)."""
        ys = np.linspace(y0, y1, nu)
        an = np.radians(np.linspace(a0, a1, nv))
        top = outer if callable(outer) else (lambda u, v, k=outer: k)
        verts = []
        for side, lift in (("in", None), ("out", None)):
            for i, y in enumerate(ys):
                for j, a in enumerate(an):
                    k = inner if side == "in" else top(i / (nu - 1), j / (nv - 1))
                    verts.append(self.on(y, a, k))
        n = nu * nv
        faces = []
        idx = lambda s, i, j: s * n + i * nv + j
        for i in range(nu - 1):
            for j in range(nv - 1):
                faces.append((idx(1, i, j), idx(1, i + 1, j), idx(1, i + 1, j + 1), idx(1, i, j + 1)))
                faces.append((idx(0, i, j), idx(0, i, j + 1), idx(0, i + 1, j + 1), idx(0, i + 1, j)))
        for i in range(nu - 1):                         # the two long edges
            for j in (0, nv - 1):
                faces.append((idx(0, i, j), idx(0, i + 1, j), idx(1, i + 1, j), idx(1, i, j)))
        for j in range(nv - 1):                         # the front and the back
            for i in (0, nu - 1):
                faces.append((idx(0, i, j), idx(1, i, j), idx(1, i, j + 1), idx(0, i, j + 1)))
        return np.array(verts), faces

    def seat(self):
        """The seat's lowest point on the leather (body frame)."""
        return self.on(self.SEAT_Y, 0.0, self.SEAT_LIFT)

    # --- the model

    def build(self, sk):
        parts = super().build(sk)
        for j in ("rein_l1", "rein_l2", "rein_r1", "rein_r2"):
            sk.add(j, None, (0, 0, 0))
        y0, y1 = -0.30, 0.10

        def seat_top(u, v):
            # dipped in the middle, up at the pommel (front) and the cantle (back), most at the middle line
            mid = math.cos(math.pi * (v - 0.5)) ** 2
            front = max(0.0, 1 - u / 0.22) ** 2
            back = max(0.0, (u - 0.72) / 0.28) ** 2
            return 0.035 + mid * (0.07 * front + 0.10 * back)
        parts += [
            Part("pad", "blanket", "body", self.drape(-0.37, 0.17, -66, 66, 0.002, 0.016)),
            Part("seat", "leather", "body", self.drape(y0, y1, -50, 50, 0.012, seat_top, nu=13, nv=13)),
            Part("flap_a", "leather", "body", self.drape(-0.22, 0.0, 46, 86, 0.016, 0.03, nu=6, nv=7)),
            Part("flap_b", "leather", "body", self.drape(-0.22, 0.0, -86, -46, 0.016, 0.03, nu=6, nv=7)),
        ]
        # the girth: round the belly, under the flaps
        ring = [self.on(-0.16, math.radians(a), 0.008) for a in np.linspace(62, 298, 17)]
        parts.append(Part("girth", "strap", "body", tube(ring, 0.016, seg=6, cap=True)))
        # the stirrups on their leathers, hanging from under the flaps' middle
        sx, sy, sz = self.STIRRUP
        for s, side in ((1, "a"), (-1, "b")):
            top = self.on(-0.11, s * math.radians(80), 0.03)
            foot = np.array([s * sx, sy, sz + 0.085])
            parts.append(Part(f"leather_{side}", "strap", "body", tube([top, (top + foot) / 2, foot], 0.011, seg=6)))
            loop = [[s * sx, sy + 0.05 * math.cos(t), sz + 0.045 + 0.045 * math.sin(t)]
                    for t in np.linspace(0, 2 * math.pi, 13)]
            parts.append(Part(f"stirrup_{side}", "iron", "body", tube(loop, 0.011, seg=6, cap=False)))
        # the bridle: the noseband round the muzzle, the cheek straps, the crown over the poll, the bit
        hx, hy, hz = self.HEAD
        nb = [[0.088 * math.cos(t), -0.27, -0.035 + 0.108 * math.sin(t)] for t in np.linspace(0, 2 * math.pi, 15)]
        parts.append(Part("noseband", "strap", "head", tube(nb, 0.012, seg=6, cap=False)))
        for s, side in ((1, "a"), (-1, "b")):
            parts.append(Part(f"cheek_{side}", "strap", "head",
                              tube([[s * 0.088, -0.27, -0.01], [s * 0.1, -0.1, 0.06], [s * 0.1, 0.05, 0.1]], 0.011, seg=6)))
            bx, by, bz = self.BIT
            parts.append(Part(f"bit_{side}", "iron", "head", ellipsoid((s * bx, by, bz), (0.012, 0.02, 0.02), 6, 5)))
        crown = [[0.1 * math.cos(t), 0.05, 0.1 + 0.035 * math.sin(t)] for t in np.linspace(0, math.pi, 7)]
        parts.append(Part("crown", "strap", "head", tube(crown, 0.011, seg=6)))
        for j in ("rein_l1", "rein_l2", "rein_r1", "rein_r2"):
            parts.append(Part(j, "strap", j, unit_tube(0.01, 0.01, 6)))
        return parts

    def frame(self, **kw):
        out = super().frame(**kw)
        # the reins: from the bit back to the pommel, sagging between
        H, B = out["head"], out["body"]
        bx, by, bz = self.BIT
        for s, side in ((1, "l"), (-1, "r")):
            bit = apply(H, (s * bx, by - 0.01, bz))
            pommel = apply(B, self.on(-0.27, s * math.radians(14), 0.09))
            mid = (bit + pommel) / 2 + np.array([0.0, 0.0, -0.09])
            out[f"rein_{side}1"] = between(bit, mid)
            out[f"rein_{side}2"] = between(mid, pommel)
        return out

    # --- for the rider

    def seat_track(self):
        """Where the seat is, frame by frame of every state: (y back, z up) in
        the horse's own metres, its feet on z = 0."""
        sk = cs.Skeleton()
        self.build(sk)
        seat = self.seat()
        out = {}
        for state, n in self.states.items():
            W = [sk.solve(self.pose(state, f)) for f in range(n)]
            out[state] = [[round(float(c), 4) for c in apply(w["body"], seat)[1:]] for w in W]
        return out

    def mount(self, path):
        """The horse and its saddle standing still (idle, its first frame) as
        one mesh - metres, its front to -y, its feet on z = 0 - with the seat
        and the stirrups: what a rider's sprites are cut against and what
        their clothes fall on (generic_*_model/*_ride.py)."""
        sk = cs.Skeleton()
        parts = self.build(sk)
        W = sk.solve(self.pose("idle", 0))
        verts, tris = [], []
        base = 0
        for p in parts:
            if p.name.startswith(self.THIN):
                continue
            v = np.asarray(p.verts, float)
            M = W[p.joint]
            v = (M[:3, :3] @ v.T).T + M[:3, 3]
            verts.append(v)
            for f in p.faces:
                for k in range(1, len(f) - 1):
                    tris.append((base + f[0], base + f[k], base + f[k + 1]))
            base += len(v)
        B = W["body"]
        sx, sy, sz = self.STIRRUP
        np.savez_compressed(path, verts=np.concatenate(verts).astype(np.float32), tris=np.array(tris, np.int32),
                            seat=apply(B, self.seat()).astype(np.float32),
                            stirrups=np.array([apply(B, (s * sx, sy, sz)) for s in (1, -1)], np.float32))
        return path


class Cow(Quadruped):
    name = "cow"
    res = res_for(2.6)
    pivot = 0.8
    BODY = (0.33, 0.78, 0.38)
    HEIGHT = 1.0
    SHOULDER = (0.22, -0.55, -0.18)
    HIP = (0.22, 0.58, -0.14)
    FRONT = (0.38, 0.32, 0.12)
    HIND = (0.4, 0.34, 0.12)
    LEG_R = (0.08, 0.05, 0.045)
    NECK_AT = (0.0, -0.74, 0.1)
    NECK = 0.42
    NECK_UP = 18
    NECK_R = (0.24, 0.16)
    NECK_DEEP = (1.35, 1.1)
    HEAD_TILT = 30
    HEAD = (0.13, 0.15, 0.14)
    SNOUT = (0.28, 0.11, 0.1)
    EAT_NECK = 58
    EAT_HEAD = 40
    EAT_DROP = 0.03
    EARS = "floppy"
    EAR = (0.05, 0.14)
    HORNS = 0.12
    TAIL = (0.8, 0.035, 0.03)
    TAIL_DROP = 82
    TAIL_TIP = "patch"
    WALK = (0.55, 0.12)
    RUN = (1.0, 0.25)
    ramps = {"coat": WHITE, "patch": BLACKISH, "hoof": HOOF, "nose": PINK, "udder": PINK,
             "horn": ["#41362f", "#b8a28c", "#e0be8f", "#f6e0b5", "#ffffff"], "eye": EYES}
    MATS = dict(Quadruped.MATS, nose="nose", snout="coat", ear="patch", head="coat")
    EXTRA = (
        ("patch_1", "patch", ellipsoid((0.17, -0.1, 0.2), (0.18, 0.28, 0.2), 10, 7), "body"),
        ("patch_2", "patch", ellipsoid((-0.2, 0.35, 0.12), (0.15, 0.24, 0.24), 10, 7), "body"),
        ("patch_3", "patch", ellipsoid((0.0, 0.55, 0.3), (0.2, 0.16, 0.12), 10, 7), "body"),
        ("patch_4", "patch", ellipsoid((-0.16, -0.5, 0.18), (0.18, 0.2, 0.2), 10, 7), "body"),
        ("udder", "udder", ellipsoid((0, 0.45, -0.36), (0.13, 0.13, 0.1), 10, 7), "body"),
    )
    shiny = {"eye", "nose"}


class Bear(Quadruped):
    name = "bear"
    res = res_for(2.2)
    pivot = 0.6
    BODY = (0.36, 0.62, 0.38)
    HEIGHT = 0.78
    SHOULDER = (0.22, -0.42, -0.18)
    HIP = (0.22, 0.45, -0.14)
    FRONT = (0.3, 0.26, 0.09)
    HIND = (0.32, 0.27, 0.09)
    LEG_R = (0.12, 0.09, 0.085)
    NECK_AT = (0.0, -0.58, 0.12)
    NECK = 0.3
    NECK_UP = 8
    NECK_R = (0.26, 0.2)
    HEAD = (0.16, 0.16, 0.15)
    SNOUT = (0.16, 0.08, 0.075)
    EAT_NECK = 50
    EAT_HEAD = 30
    EARS = "round"
    EAR = (0.05, 0.05)
    TAIL = (0.1, 0.06, 0.04)
    TAIL_DROP = 40
    WALK = (0.5, 0.12)
    RUN = (1.0, 0.24)
    ramps = {"coat": ["#171618", "#2d1a0e", "#4d2a14", "#6d4224", "#8a5a33"],
             "muzzle": ["#231101", "#6d4224", "#98774a", "#c0a070", "#dcc090"],
             "paw": ["#171618", "#171618", "#231c18", "#2d1a0e", "#41362f"],
             "nose": ["#171618", "#171618", "#171618", "#41362f", "#918780"], "eye": EYES}
    MATS = dict(Quadruped.MATS, snout="muzzle", foot="paw", nose="nose")
    EXTRA = (("hump", "coat", ellipsoid((0, -0.38, 0.22), (0.3, 0.3, 0.26), 12, 8), "body"),)
    shiny = {"eye", "nose"}


class Sheep(Quadruped):
    name = "sheep"
    res = res_for(1.55)
    pivot = 0.5
    BODY = (0.26, 0.42, 0.27)
    HEIGHT = 0.64
    SHOULDER = (0.13, -0.28, -0.14)
    HIP = (0.13, 0.3, -0.12)
    FRONT = (0.2, 0.18, 0.07)
    HIND = (0.21, 0.19, 0.07)
    LEG_R = (0.04, 0.025, 0.022)
    NECK_AT = (0.0, -0.4, 0.1)
    NECK = 0.2
    NECK_UP = 30
    NECK_R = (0.15, 0.1)
    HEAD_TILT = 25
    HEAD = (0.075, 0.09, 0.08)
    SNOUT = (0.13, 0.05, 0.055)
    EAT_NECK = 55
    EAT_HEAD = 45
    EARS = "floppy"
    EAR = (0.03, 0.09)
    TAIL = (0.14, 0.05, 0.04)
    TAIL_DROP = 75
    WALK = (0.36, 0.08)
    RUN = (0.7, 0.18)
    GAIT = "bound"
    ramps = {"wool": ["#64412b", "#b8a28c", "#e6dcc8", "#f8f2e4", "#ffffff"],
             "face": ["#171618", "#231c18", "#41362f", "#64585a", "#7f7570"],
             "hoof": HOOF, "nose": ["#171618", "#171618", "#231c18", "#41362f", "#64585a"], "eye": EYES}
    MATS = dict(coat="wool", belly="wool", leg="face", foot="hoof", snout="face", nose="nose", ear="face",
                tail="wool", chest="wool", head="face")
    EXTRA = tuple((f"tuft_{i}", "wool", ellipsoid(c, r, 10, 7), "body") for i, (c, r) in enumerate([
        ((0.0, -0.2, 0.2), (0.2, 0.2, 0.14)), ((0.12, 0.1, 0.18), (0.16, 0.2, 0.14)),
        ((-0.12, 0.12, 0.17), (0.16, 0.22, 0.14)), ((0.0, 0.32, 0.12), (0.2, 0.16, 0.16)),
        ((0.2, -0.05, 0.0), (0.1, 0.24, 0.18)), ((-0.2, -0.05, 0.0), (0.1, 0.24, 0.18))]))

    def head_parts(self):
        parts = super().head_parts()
        parts.append(Part("topknot", "wool", "head", ellipsoid((0, 0.02, 0.07), (0.065, 0.07, 0.05), 8, 6)))
        return parts


class Pig(Quadruped):
    name = "pig"
    res = res_for(1.45)
    pivot = 0.42
    BODY = (0.24, 0.46, 0.25)
    HEIGHT = 0.5
    SHOULDER = (0.13, -0.32, -0.14)
    HIP = (0.13, 0.34, -0.12)
    FRONT = (0.13, 0.12, 0.06)
    HIND = (0.14, 0.13, 0.06)
    LEG_R = (0.065, 0.048, 0.04)
    NECK_AT = (0.0, -0.4, 0.04)
    NECK = 0.14
    NECK_UP = 5
    NECK_R = (0.2, 0.15)
    HEAD_TILT = 15
    HEAD = (0.12, 0.12, 0.12)
    SNOUT = (0.12, 0.065, 0.06)
    EAT_NECK = 45
    EAT_HEAD = 35
    EARS = "floppy"
    EAR = (0.045, 0.08)
    TAIL = (0.12, 0.018, 0.012)
    TAIL_DROP = 10
    WALK = (0.3, 0.06)
    RUN = (0.55, 0.12)
    GAIT = "trot"
    ramps = {"coat": PINK, "snout": ["#64412b", "#b86868", "#d88888", "#eba0a0", "#f8c4c0"],
             "hoof": ["#41362f", "#64412b", "#98774a", "#b8a28c", "#e0be8f"],
             "nose": ["#41362f", "#9a5050", "#b86868", "#d88888", "#eba0a0"], "eye": EYES}
    MATS = dict(Quadruped.MATS, snout="snout", nose="nose")
    shiny = {"eye", "coat"}


class Dog(Quadruped):
    name = "dog"
    res = res_for(1.35)
    pivot = 0.42
    BODY = (0.15, 0.31, 0.165)
    HEIGHT = 0.45
    SHOULDER = (0.09, -0.22, -0.08)
    HIP = (0.09, 0.24, -0.06)
    FRONT = (0.165, 0.15, 0.055)
    HIND = (0.18, 0.16, 0.055)
    LEG_R = (0.048, 0.032, 0.028)
    NECK_AT = (0.0, -0.27, 0.06)
    NECK = 0.19
    NECK_UP = 50
    NECK_R = (0.095, 0.075)
    NECK_DEEP = (1.25, 1.0)
    HEAD_TILT = 0
    HEAD = (0.085, 0.09, 0.085)
    SNOUT = (0.12, 0.045, 0.048)
    EAT_NECK = 55
    EAT_HEAD = 40
    EARS = "floppy"
    EAR = (0.038, 0.095)
    TAIL = (0.3, 0.035, 0.022)
    TAIL_DROP = -25
    WALK = (0.36, 0.08)
    RUN = (0.8, 0.18)
    GAIT = "bound"
    ramps = {"coat": ["#231101", "#8a5a2a", "#c08040", "#e0a860", "#f0c890"],
             "white": CREAM, "dark": ["#171618", "#231101", "#4d2a14", "#6d4224", "#8a5a33"],
             "nose": ["#171618", "#171618", "#171618", "#41362f", "#918780"], "eye": EYES}
    MATS = dict(coat="coat", belly="white", leg="coat", foot="white", snout="white", nose="nose", ear="dark",
                tail="coat", chest="white", head="coat")
    shiny = {"eye", "nose"}

    def pose(self, state, f):
        if state == "idle":            # the tail wagging
            t = f / self.states[state]
            return self.frame(bob=0.004 * math.sin(2 * math.pi * t), tail=(35 * math.sin(4 * math.pi * t), 0),
                              neck_yaw=8 * math.sin(2 * math.pi * t), head_pitch=-6)
        return super().pose(state, f)


class Fox(Quadruped):
    name = "fox"
    scale = 1.15  # drawn larger than life, so it reads
    res = res_for(1.25 * 1.15)
    pivot = 0.3 * 1.15
    BODY = (0.1, 0.27, 0.11)
    HEIGHT = 0.34
    SHOULDER = (0.06, -0.2, -0.06)
    HIP = (0.06, 0.22, -0.04)
    FRONT = (0.13, 0.12, 0.05)
    HIND = (0.14, 0.13, 0.05)
    LEG_R = (0.03, 0.018, 0.016)
    NECK_AT = (0.0, -0.26, 0.04)
    NECK = 0.14
    NECK_UP = 38
    NECK_R = (0.065, 0.05)
    HEAD_TILT = 5
    HEAD = (0.06, 0.065, 0.055)
    SNOUT = (0.1, 0.03, 0.028)
    EAT_NECK = 50
    EAT_HEAD = 40
    EARS = "point"
    EAR = (0.028, 0.08)
    TAIL = (0.4, 0.06, 0.07)
    TAIL_DROP = 30
    TAIL_TIP = "white"
    WALK = (0.3, 0.06)
    RUN = (0.75, 0.16)
    GAIT = "bound"
    ramps = {"coat": ["#4d1b02", "#a44f08", "#e07020", "#f89848", "#ffc080"],
             "white": CREAM, "dark": ["#171618", "#171618", "#231c18", "#41362f", "#64412b"],
             "nose": ["#171618", "#171618", "#171618", "#41362f", "#918780"], "eye": EYES}
    MATS = dict(coat="coat", belly="white", leg="dark", foot="dark", snout="white", nose="nose", ear="coat",
                tail="coat", chest="white", head="coat")
    shiny = {"eye", "nose"}


class Cat(Quadruped):
    name = "cat"
    scale = 1.3  # drawn larger than life, so it reads
    res = res_for(0.9 * 1.3)
    pivot = 0.22 * 1.3
    BODY = (0.085, 0.2, 0.09)
    HEIGHT = 0.23
    SHOULDER = (0.05, -0.15, -0.045)
    HIP = (0.05, 0.16, -0.035)
    FRONT = (0.085, 0.08, 0.03)
    HIND = (0.095, 0.085, 0.03)
    LEG_R = (0.027, 0.019, 0.017)
    NECK_AT = (0.0, -0.19, 0.04)
    NECK = 0.09
    NECK_UP = 45
    NECK_R = (0.045, 0.04)
    HEAD_TILT = 0
    HEAD = (0.058, 0.054, 0.052)
    SNOUT = (0.035, 0.026, 0.022)
    EAT_NECK = 45
    EAT_HEAD = 40
    EARS = "point"
    EAR = (0.022, 0.045)
    TAIL = (0.26, 0.022, 0.017)
    TAIL_DROP = -30
    WALK = (0.22, 0.05)
    RUN = (0.55, 0.12)
    GAIT = "bound"
    ramps = {"coat": ["#171618", "#4a4a52", "#7a7a84", "#a4a4ae", "#c8c8d0"],
             "white": WHITE, "stripe": ["#171618", "#231c18", "#41362f", "#4a4a52", "#64585a"],
             "nose": PINK, "eye": ["#171618", "#171618", "#118952", "#55c77b", "#c3fec0"]}
    MATS = dict(coat="coat", belly="white", leg="coat", foot="white", snout="white", nose="nose", ear="coat",
                tail="coat", chest="white", head="coat")
    TAIL_TIP = "stripe"
    EXTRA = tuple((f"stripe_{i}", "stripe", ellipsoid((0, y, 0.062), (0.08, 0.022, 0.035), 10, 6), "body")
                  for i, y in enumerate((-0.12, -0.03, 0.06, 0.15)))
    shiny = {"eye"}


# ================================================================== hoppers

class Hopper(Creature):
    """A rabbit or a squirrel: sits on its haunches, hops with the hind legs."""
    light = FRONT_LIT
    states = {"idle": 8, "hop": 6, "eat": 6}
    fps = 12
    super = 4

    def frame(self, lift=0.0, pitch=-10.0, reach=0.0, head=0.0, ears=0.0, tail=0.0, fore=(0.0, 0.0)):
        raise NotImplementedError

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        if state == "idle":
            return self.frame(head=4 * math.sin(4 * math.pi * t), ears=8 * math.sin(2 * math.pi * t),
                              tail=6 * math.sin(2 * math.pi * t), nose=t)
        if state == "eat":
            return self.frame(pitch=0, head=28 + 6 * math.sin(4 * math.pi * t), ears=-6, nose=t,
                              fore=(0.0, 0.02 * math.sin(4 * math.pi * t)))
        keys = [dict(lift=-0.01, pitch=-4), dict(lift=0.03, pitch=-28, reach=0.6, fore=(-0.03, 0.03)),
                dict(lift=0.07, pitch=-8, reach=1.0, fore=(-0.06, 0.06), ears=-25),
                dict(lift=0.06, pitch=12, reach=0.7, fore=(-0.07, 0.0), ears=-20),
                dict(lift=0.02, pitch=8, reach=0.2, fore=(-0.03, -0.01)), dict(lift=0.0, pitch=-6)]
        return self.frame(**keys[f])


class Rabbit(Hopper):
    name = "rabbit"
    scale = 1.7  # drawn larger than life, as the critters are, so it reads
    res = res_for(0.72 * 1.7)
    pivot = 0.17 * 1.7
    ramps = {"fur": ["#231c18", "#6b5a48", "#98826a", "#bca88e", "#dccab0"],
             "white": WHITE, "pink": PINK, "eye": EYES,
             "nose": PINK}
    shiny = {"eye"}

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        for j in ("body", "head", "ear_l", "ear_r", "tail", "haunch_l", "haunch_r", "foot_l", "foot_r",
                  "arm_l", "arm_r"):
            sk.add(j, None, (0, 0, 0))
        parts = [
            Part("body", "fur", "body", ellipsoid((0, 0.03, 0.005), (0.075, 0.095, 0.085), 12, 8)),
            Part("chest", "fur", "body", ellipsoid((0, -0.06, 0.025), (0.055, 0.06, 0.065), 10, 7)),
            Part("belly", "white", "body", ellipsoid((0, -0.02, -0.035), (0.05, 0.08, 0.045), 10, 6)),
            Part("head", "fur", "head", ellipsoid((0, 0, 0), (0.045, 0.055, 0.045), 10, 7)),
            Part("muzzle", "white", "head", ellipsoid((0, -0.045, -0.012), (0.026, 0.022, 0.02), 8, 6)),
            Part("nose", "nose", "head", ellipsoid((0, -0.064, -0.004), (0.009, 0.006, 0.006), 6, 4)),
            Part("eye_l", "eye", "head", ellipsoid((-0.032, -0.018, 0.014), (0.011,) * 3, 8, 5)),
            Part("eye_r", "eye", "head", ellipsoid((0.032, -0.018, 0.014), (0.011,) * 3, 8, 5)),
            Part("tail", "white", "tail", ellipsoid((0, 0, 0), (0.03, 0.025, 0.03), 8, 6)),
        ]
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"ear_{side}", "fur", f"ear_{side}", ellipsoid((0, 0, 0.055), (0.024, 0.012, 0.06), 8, 6)))
            parts.append(Part(f"inner_{side}", "pink", f"ear_{side}", ellipsoid((0, -0.007, 0.055), (0.014, 0.007, 0.045), 6, 5)))
            parts.append(Part(f"haunch_{side}", "fur", f"haunch_{side}", ellipsoid((0, 0, 0), (0.035, 0.065, 0.055), 8, 6)))
            parts.append(Part(f"foot_{side}", "fur", f"foot_{side}", ellipsoid((0, 0, 0), (0.018, 0.055, 0.014), 8, 5)))
            parts.append(Part(f"arm_{side}", "fur", f"arm_{side}", unit_tube(0.014, 0.012, 6)))
        return parts

    def frame(self, lift=0.0, pitch=-10.0, reach=0.0, head=0.0, ears=0.0, tail=0.0, fore=(0.0, 0.0), nose=0.0):
        out = {}
        B = place((0, 0.02, 0.085 + lift), pitch - 12, 0, 0)
        out["body"] = B
        out["head"] = place(apply(B, (0, -0.11, 0.09)), head - pitch * 0.5, 0, 0)
        for s, side in ((-1, "l"), (1, "r")):
            out[f"ear_{side}"] = out["head"] @ place((s * 0.02, 0.022, 0.03), -14 + ears, s * 10, 0)
            hp = apply(B, (s * 0.055, 0.06, -0.025))
            out[f"haunch_{side}"] = place(hp, pitch * 0.6, 0, 0)
            fy = 0.09 + reach * 0.12
            out[f"foot_{side}"] = place((s * 0.05, fy - 0.02, 0.014 + max(0, lift - 0.02) * 0.4), -reach * 30, 0, 0)
            sh = apply(B, (s * 0.035, -0.08, -0.03))
            out[f"arm_{side}"] = between(sh, (s * 0.035, -0.11 + fore[0], max(0.006, fore[1] + 0.006 + lift * 0.6)))
        out["tail"] = place(apply(B, (0, 0.13, 0.02)), 0, 0, tail)
        return out


class Squirrel(Hopper):
    name = "squirrel"
    scale = 1.8  # drawn larger than life, so it reads
    res = res_for(0.66 * 1.8)
    pivot = 0.15 * 1.8
    ramps = {"fur": ["#4d1b02", "#8a3a10", "#c05a20", "#e08040", "#f0a868"],
             "belly": CREAM, "eye": EYES, "nose": ["#171618", "#231c18", "#41362f", "#64412b", "#884d2d"]}
    shiny = {"eye"}

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        for j in ("body", "head", "ear_l", "ear_r", "tail_1", "tail_2", "haunch_l", "haunch_r", "foot_l",
                  "foot_r", "arm_l", "arm_r"):
            sk.add(j, None, (0, 0, 0))
        parts = [
            Part("body", "fur", "body", ellipsoid((0, 0.01, 0), (0.045, 0.08, 0.05), 10, 7)),
            Part("belly", "belly", "body", ellipsoid((0, -0.03, -0.015), (0.035, 0.06, 0.035), 8, 6)),
            Part("head", "fur", "head", ellipsoid((0, 0, 0), (0.032, 0.04, 0.032), 10, 7)),
            Part("cheek", "belly", "head", ellipsoid((0, -0.03, -0.012), (0.02, 0.016, 0.014), 8, 5)),
            Part("nose", "nose", "head", ellipsoid((0, -0.045, -0.004), (0.006, 0.005, 0.005), 6, 4)),
            Part("eye_l", "eye", "head", ellipsoid((-0.022, -0.012, 0.01), (0.009,) * 3, 8, 5)),
            Part("eye_r", "eye", "head", ellipsoid((0.022, -0.012, 0.01), (0.009,) * 3, 8, 5)),
            Part("tail_1", "fur", "tail_1", unit_tube(0.035, 0.05, 8)),
            Part("tail_2", "fur", "tail_2", unit_tube(0.05, 0.035, 8)),
        ]
        for s, side in ((-1, "l"), (1, "r")):
            parts.append(Part(f"ear_{side}", "fur", f"ear_{side}", ellipsoid((0, 0, 0.016), (0.01, 0.005, 0.018), 6, 5)))
            parts.append(Part(f"haunch_{side}", "fur", f"haunch_{side}", ellipsoid((0, 0, 0), (0.022, 0.04, 0.032), 8, 6)))
            parts.append(Part(f"foot_{side}", "fur", f"foot_{side}", ellipsoid((0, 0, 0), (0.011, 0.035, 0.009), 6, 5)))
            parts.append(Part(f"arm_{side}", "fur", f"arm_{side}", unit_tube(0.009, 0.008, 6)))
        return parts

    def frame(self, lift=0.0, pitch=-10.0, reach=0.0, head=0.0, ears=0.0, tail=0.0, fore=(0.0, 0.0), nose=0.0):
        out = {}
        B = place((0, 0.01, 0.06 + lift), pitch - 15, 0, 0)
        out["body"] = B
        out["head"] = place(apply(B, (0, -0.09, 0.05)), head - pitch * 0.5 + 15, 0, 0)
        for s, side in ((-1, "l"), (1, "r")):
            out[f"ear_{side}"] = out["head"] @ place((s * 0.018, 0.012, 0.022), -10 + ears, s * 10, 0)
            hp = apply(B, (s * 0.035, 0.05, -0.015))
            out[f"haunch_{side}"] = place(hp, pitch * 0.6, 0, 0)
            out[f"foot_{side}"] = place((s * 0.032, 0.06 + reach * 0.08, 0.009 + max(0, lift - 0.02) * 0.4),
                                        -reach * 30, 0, 0)
            sh = apply(B, (s * 0.022, -0.055, -0.02))
            out[f"arm_{side}"] = between(sh, (s * 0.022, -0.075 + fore[0], max(0.005, fore[1] + 0.005 + lift * 0.6)))
        # the tail: up along the back and curled over, swaying
        t0 = apply(B, (0, 0.085, 0.0))
        sw = math.radians(tail)
        t1 = t0 + np.array([math.sin(sw) * 0.05, 0.07 - reach * 0.03, 0.1 - reach * 0.04])
        t2 = t1 + np.array([math.sin(sw) * 0.06, -0.02 + reach * 0.08, 0.08 - reach * 0.06])
        out["tail_1"] = between(t0, t1)
        out["tail_2"] = between(t1, t2)
        return out


# ================================================================== birds

class Bird(Creature):
    """A duck, a goose or a swan: a boat of a body, a neck in a curve, a bill,
    folded wings that open to fly, webbed feet."""
    light = FRONT_LIT
    states = {"idle": 8, "walk": 6, "swim": 8, "fly": 6, "attack": 6, "eat": 6}
    fps = 10
    super = 3
    BODY = (0.11, 0.2, 0.1)          # half width, length, height
    HEIGHT = 0.2                     # the body's middle above the feet, standing
    NECK = (0.12, 0.05, 0.035)       # its length and thickness at the root and the head
    NECK_CURVE = 20.0                # how much it bends back (an S for the swan)
    HEAD = 0.045
    BILL = (0.06, 0.024, 0.012)      # its length, half width, half height
    WING = (0.3, 0.12)               # one wing's span and chord
    FOLD = 0.55                      # how much of its span shows folded (the rest under the others)
    LEG = (0.05, 0.05)
    TAIL = 0.06
    ramps = {}
    MATS = {"body": "body", "belly": "body", "neck": "body", "head": "head", "bill": "bill", "wing": "wing",
            "leg": "foot", "tail": "wing"}

    def build(self, sk):
        bw, bl, bh = self.BODY
        m = self.MATS
        sk.add("root", None, (0, 0, 0))
        for j in ("body", "neck_1", "neck_2", "head", "wing_l", "wing_r", "leg_l", "leg_r", "foot_l", "foot_r"):
            sk.add(j, None, (0, 0, 0))
        n, r0, r1 = self.NECK
        parts = [
            Part("body", m["body"], "body", ellipsoid((0, 0, 0), (bw, bl, bh), 14, 9)),
            Part("breast", m["belly"], "body", ellipsoid((0, -bl * 0.35, -bh * 0.15), (bw * 0.92, bl * 0.55, bh * 0.85), 12, 8)),
            Part("tail", m["tail"], "body", ellipsoid((0, bl * 1.0, bh * 0.35), (bw * 0.5, self.TAIL, bh * 0.25), 8, 6)),
            Part("neck_1", m["neck"], "neck_1", unit_tube(r0, (r0 + r1) / 2, 10)),
            Part("neck_2", m["neck"], "neck_2", unit_tube((r0 + r1) / 2, r1, 10)),
            Part("head", m["head"], "head", ellipsoid((0, 0, 0), (self.HEAD * 0.85, self.HEAD * 1.1, self.HEAD), 10, 7)),
            Part("eye_l", "eye", "head", ellipsoid((-self.HEAD * 0.7, -self.HEAD * 0.25, self.HEAD * 0.3),
                                                   (self.HEAD * 0.22,) * 3, 6, 5)),
            Part("eye_r", "eye", "head", ellipsoid((self.HEAD * 0.7, -self.HEAD * 0.25, self.HEAD * 0.3),
                                                   (self.HEAD * 0.22,) * 3, 6, 5)),
        ]
        bl_, bw_, bh_ = self.BILL
        parts.append(Part("bill", m["bill"], "head", ellipsoid((0, -self.HEAD * 0.9 - bl_ * 0.5, -self.HEAD * 0.2),
                                                               (bw_, bl_ * 0.55, bh_), 8, 6)))
        parts += self.head_extra()
        span, chord = self.WING
        for s, side in ((-1, "l"), (1, "r")):
            outline = [(s * x, y) for x, y in
                       [(0.0, -chord * 0.4), (span * 0.35, -chord * 0.5), (span * 0.75, -chord * 0.25),
                        (span, chord * 0.2), (span * 0.7, chord * 0.55), (span * 0.3, chord * 0.6), (0.0, chord * 0.5)]]
            parts.append(Part(f"wing_{side}", m["wing"], f"wing_{side}", plate(outline, chord * 0.18)))
            parts.append(Part(f"leg_{side}", m["leg"], f"leg_{side}", unit_tube(0.012, 0.009, 6)))
            foot = [(0.0, 0.0), (-0.03, -0.05), (0.0, -0.065), (0.03, -0.05)]
            k = self.LEG[1] / 0.05
            parts.append(Part(f"foot_{side}", m["leg"], f"foot_{side}", plate([(x * k, y * k) for x, y in foot], 0.006)))
        return parts

    def head_extra(self):
        return []

    def frame(self, lift=0.0, pitch=0.0, neck=(1.0, 0.0), head_pitch=0.0, wings=0.0, flap=0.0,
              legs="stand", step=0.0, tuck=False, yaw=0.0, raised=0.0):
        bw, bl, bh = self.BODY
        n, r0, r1 = self.NECK
        out = {}
        B = place((0, 0, self.HEIGHT + lift), pitch, 0, 0)
        out["body"] = B
        reach, lean = neck                 # 1: upright; less: stretched forward; lean: bowed (degrees)
        base = apply(B, (0, -bl * 0.75, bh * 0.45))
        up = math.radians(80 * reach - lean)
        c = math.radians(self.NECK_CURVE)
        d1 = np.array([math.sin(math.radians(yaw)) * math.cos(up - c),
                       -math.cos(math.radians(yaw)) * math.cos(up - c), math.sin(up - c)])
        mid = base + d1 * n * 0.5
        d2 = np.array([math.sin(math.radians(yaw)) * math.cos(up + c),
                       -math.cos(math.radians(yaw)) * math.cos(up + c), math.sin(up + c)])
        top = mid + d2 * n * 0.5
        out["neck_1"] = between(base, mid)
        out["neck_2"] = between(mid, top)
        out["head"] = place(top + np.array([0, -self.HEAD * 0.3, self.HEAD * 0.2]), head_pitch, 0, yaw)
        span, chord = self.WING
        for s, side in ((-1, "l"), (1, "r")):
            # folded: laid back along the side, the tips over the tail; open: out and beating
            folded = np.eye(4)
            back = np.array([0.0, 1.0, -0.12]) / math.hypot(1.0, 0.12)
            down = np.array([0.0, 0.12, 1.0]) / math.hypot(1.0, 0.12)
            down = -down
            folded[:3, 0] = s * back * self.FOLD
            folded[:3, 1] = down * 0.75
            folded[:3, 2] = np.cross(folded[:3, 0], folded[:3, 1]) / (self.FOLD * 0.75)
            folded[:3, :3] = B[:3, :3] @ folded[:3, :3]
            folded[:3, 3] = apply(B, (s * bw * 0.92, -bl * 0.35, bh * 0.45))
            opened = place(apply(B, (s * bw * 0.75, -bl * 0.1, bh * 0.4)), 0, -s * flap, -s * 4)
            out[f"wing_{side}"] = folded if wings <= 0 else opened if wings >= 1 else blend(folded, opened, wings)
            if raised > 0:
                # an angry goose's, a swan's: half open, arched up over the back
                span = np.array([s * 0.45, 0.4, 0.8])
                span /= np.linalg.norm(span)
                trail = np.array([0.0, 1.0, -0.35])
                trail -= (trail @ span) * span
                trail /= np.linalg.norm(trail)
                up = np.eye(4)
                up[:3, 0] = s * span * 0.75
                up[:3, 1] = trail * 0.85
                up[:3, 2] = np.cross(span, trail) * s
                up[:3, :3] = B[:3, :3] @ up[:3, :3]
                up[:3, 3] = apply(B, (s * bw * 0.8, -bl * 0.2, bh * 0.5))
                out[f"wing_{side}"] = blend(folded, up, raised)
            hip = apply(B, (s * bw * 0.45, bl * 0.15, -bh * 0.6))
            if tuck:
                foot = hip + np.array([0, 0.06, -0.02])
                out[f"leg_{side}"] = between(hip, foot)
                out[f"foot_{side}"] = place(foot, -80, 0, 0)
            else:
                swing = step * (1 if s < 0 else -1)
                foot = np.array([s * bw * 0.4, bl * 0.12 + 0.05 * swing, 0.006 + max(0.0, 0.025 * swing)])
                out[f"leg_{side}"] = between(hip, foot + np.array([0, 0, 0.004]))
                out[f"foot_{side}"] = place(foot, 0, 0, 0)
        return out

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        w = 2 * math.pi * t
        if state == "idle":
            return self.frame(neck=(1.0, 0), head_pitch=6 * math.sin(w), yaw=12 * math.sin(w),
                              lift=0.003 * math.sin(2 * w))
        if state == "walk":
            return self.frame(step=math.sin(w), lift=0.008 * abs(math.cos(w)), pitch=-3,
                              yaw=6 * math.sin(w), neck=(0.95, 4 * math.sin(2 * w)))
        if state == "swim":
            return self.frame(tuck=True, lift=0.004 * math.sin(w), neck=(1.0, 0), head_pitch=4 * math.sin(w),
                              yaw=10 * math.sin(w))
        if state == "fly":
            flap = 55 * math.cos(w)
            return self.frame(wings=1.0, flap=flap, tuck=True, neck=(0.25, 0), pitch=-6,
                              lift=self.FLY_LIFT if hasattr(self, "FLY_LIFT") else 0.0)
        if state == "attack":
            k = [0.2, 0.6, 1.0, 1.0, 0.7, 0.3][f]
            return self.frame(raised=k, neck=(1 - 0.75 * k, -10 * k), head_pitch=-15 * k,
                              pitch=-8 * k, step=0.4 * math.sin(w))
        # eat: dipping the head to the ground (or the water)
        k = [0.3, 0.8, 1.0, 1.0, 0.8, 0.3][f]
        return self.frame(neck=(1 - 1.25 * k, 25 * k), head_pitch=55 * k, pitch=12 * k)


class Duck(Bird):
    name = "duck"
    scale = 1.3  # drawn larger than life, so it reads
    res = res_for(1.0 * 1.3)
    pivot = 0.2 * 1.3
    BODY = (0.1, 0.18, 0.085)
    HEIGHT = 0.15
    NECK = (0.12, 0.04, 0.032)
    HEAD = 0.042
    BILL = (0.055, 0.022, 0.009)
    WING = (0.42, 0.13)
    TAIL = 0.05
    FLY_LIFT = 0.05
    ramps = {"body": ["#231c18", "#64585a", "#9a9590", "#c8c4bf", "#e8e4df"],
             "brown": ["#231101", "#4d2a14", "#6d4224", "#98774a", "#c0a070"],
             "head": ["#011c10", "#01412b", "#118952", "#2fbf71", "#8edb7a"],
             "ring": WHITE, "bill": ["#4d1b02", "#a47a08", "#e0b818", "#f8e048", "#fff8a0"],
             "wing": ["#231c18", "#4a4a52", "#7a7a84", "#a4a4ae", "#c8c8d0"],
             "foot": ["#4d1b02", "#a44f08", "#e07020", "#f89848", "#ffc080"], "eye": EYES}
    MATS = dict(Bird.MATS, belly="brown", neck="head")
    shiny = {"head", "eye"}

    def head_extra(self):
        return [Part("ring", "ring", "neck_1", unit_tube(0.042, 0.041, 10) if False else
                     tube([[0, 0.92, 0], [0, 1.0, 0]], [0.04, 0.038], seg=10))]


class Goose(Bird):
    name = "goose"
    res = res_for(1.75)
    pivot = 0.35
    BODY = (0.15, 0.3, 0.14)
    HEIGHT = 0.3
    NECK = (0.32, 0.06, 0.04)
    NECK_CURVE = 10.0
    HEAD = 0.055
    BILL = (0.07, 0.026, 0.016)
    WING = (0.75, 0.22)
    TAIL = 0.07
    LEG = (0.08, 0.07)
    FLY_LIFT = 0.1
    ramps = {"body": ["#231c18", "#6b5a48", "#98826a", "#bca88e", "#dccab0"],
             "belly": WHITE, "head": ["#231c18", "#4a4038", "#6b5a48", "#98826a", "#bca88e"],
             "bill": ["#4d1b02", "#a44f08", "#e07020", "#f89848", "#ffc080"],
             "wing": ["#171618", "#41362f", "#6b5a48", "#98826a", "#bca88e"],
             "foot": ["#4d1b02", "#a44f08", "#e07020", "#f89848", "#ffc080"], "eye": EYES}
    MATS = dict(Bird.MATS, belly="belly")
    shiny = {"eye"}


class Swan(Bird):
    name = "swan"
    res = res_for(2.4)
    pivot = 0.45
    BODY = (0.2, 0.4, 0.17)
    HEIGHT = 0.36
    NECK = (0.6, 0.06, 0.04)
    NECK_CURVE = 32.0
    HEAD = 0.06
    BILL = (0.09, 0.028, 0.016)
    WING = (1.05, 0.3)
    TAIL = 0.08
    LEG = (0.1, 0.09)
    FLY_LIFT = 0.12
    ramps = {"body": WHITE, "head": WHITE,
             "bill": ["#4d1b02", "#a44f08", "#e07020", "#f89848", "#ffc080"],
             "wing": ["#41362f", "#b8b4af", "#e4e0db", "#f8f6f2", "#ffffff"],
             "foot": BLACKISH, "eye": EYES, "knob": BLACKISH}
    shiny = {"eye", "body"}

    def head_extra(self):
        return [Part("knob", "knob", "head", ellipsoid((0, -self.HEAD * 0.95, 0.0), (0.022, 0.02, 0.02), 8, 5))]


# ================================================================== insects (at game scale)

class Butterfly(Creature):
    light = FRONT_LIT
    name = "butterfly"
    res = 48
    pivot = 0.3
    scale = 5.0                     # drawn at game scale, several times life, so it is seen at all
    fps = 16
    states = {"fly": 6}
    ramps = {"wing": ["#4d1b02", "#c05a10", "#f08020", "#f8a848", "#ffd080"],
             "edge": ["#171618", "#171618", "#231c18", "#41362f", "#64585a"],
             "spot": WHITE, "body": BLACKISH}
    shiny = {"wing"}
    no_line = {"body"}

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", (0, 0, 0.06))
        parts = [Part("body", "body", "body", tube([[0, -0.012, 0], [0, 0.0, 0], [0, 0.02, 0]], [0.003, 0.0035, 0.0025], 6)),
                 Part("feelers", "body", "body", merge(
                     tube([[-0.001, -0.012, 0.001], [-0.006, -0.026, 0.008]], 0.0008, 4),
                     tube([[0.001, -0.012, 0.001], [0.006, -0.026, 0.008]], 0.0008, 4)))]
        for s, side in ((-1, "l"), (1, "r")):
            for wing, (cy, rx, ry) in (("fore", (-0.006, 0.019, 0.014)), ("hind", (0.01, 0.014, 0.012))):
                name = f"{wing}_{side}"
                sk.add(name, "body", (s * 0.002, 0, 0.001))
                parts.append(Part(name + "_edge", "edge", name, plate([(s * x, y) for x, y in
                                                                       ellipse(rx, cy, rx * 1.08, ry * 1.08, 14)], 0.0007)))
                parts.append(Part(name, "wing", name, plate([(s * x, y) for x, y in
                                                             ellipse(rx * 0.95, cy, rx * 0.85, ry * 0.82, 14)], 0.0012)))
                if wing == "fore":
                    parts.append(Part(name + "_spot", "spot", name, plate([(s * x, y) for x, y in
                                                                           ellipse(rx * 1.6, cy - 0.003, 0.003, 0.003, 8)],
                                                                          0.0016)))
        return parts

    def pose(self, state, f):
        a = [70, 40, 5, -20, 5, 40][f]
        out = {"body": ((0, 0, 0), (0, 0, 0.004 * math.sin(2 * math.pi * f / 6)))}
        for s, side in ((-1, "l"), (1, "r")):
            out[f"fore_{side}"] = (0, -s * a, 0)
            out[f"hind_{side}"] = (0, -s * (a - 8), 0)
        return out


class Bee(Creature):
    light = FRONT_LIT
    name = "bee"
    res = 32
    pivot = 0.2
    scale = 10.0
    fps = 24
    states = {"fly": 4}
    ramps = {"yellow": ["#4d1b02", "#a47a08", "#e0b818", "#f8e048", "#fff8a0"],
             "black": BLACKISH,
             "wing": ["#636092", "#92b9ff", "#c2e4ff", "#e6f4ff", "#ffffff"]}
    shiny = {"yellow", "wing"}
    alpha = {"wing": 0.55}

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        sk.add("body", "root", (0, 0, 0.02))
        parts = [
            Part("thorax", "black", "body", ellipsoid((0, -0.002, 0), (0.0035, 0.0035, 0.0035), 8, 6)),
            Part("head", "black", "body", ellipsoid((0, -0.0065, 0.0005), (0.0025, 0.0022, 0.0025), 8, 5)),
            Part("abdomen", "yellow", "body", ellipsoid((0, 0.005, -0.0005), (0.0038, 0.0055, 0.0036), 10, 7)),
        ]
        for i, y in enumerate((0.0035, 0.0065)):
            parts.append(Part(f"band_{i}", "black", "body", ellipsoid((0, y, -0.0005), (0.0041, 0.0011, 0.0039), 10, 5)))
        parts.append(Part("sting", "black", "body", ellipsoid((0, 0.0105, -0.001), (0.0012, 0.0016, 0.0012), 6, 4)))
        for s, side in ((-1, "l"), (1, "r")):
            sk.add(f"wing_{side}", "body", (s * 0.001, -0.002, 0.003))
            parts.append(Part(f"wing_{side}", "wing", f"wing_{side}",
                              plate([(s * x, y) for x, y in ellipse(0.005, 0.002, 0.0048, 0.0026, 12)], 0.0004)))
        return parts

    def pose(self, state, f):
        a = [40, 0, -30, 0][f]
        return {"wing_l": (0, a, 0), "wing_r": (0, -a, 0),
                "body": ((0, 0, 0), (0, 0, 0.0008 * math.sin(math.pi * f / 2)))}


# ================================================================== the iguana

class Iguana(Creature):
    light = FRONT_LIT
    name = "iguana"
    scale = 1.3  # drawn larger than life, so it reads
    res = res_for(1.4 * 1.3)
    pivot = 0.1 * 1.3
    fps = 10
    super = 3
    states = {"idle": 8, "walk": 8}
    ramps = {"skin": ["#011c10", "#2e6b2a", "#4f9a3a", "#7ec850", "#b0e878"],
             "dark": ["#011c10", "#01412b", "#2e6b2a", "#4f9a3a", "#7ec850"],
             "dewlap": ["#4d1b02", "#a47a08", "#c8a030", "#e0c860", "#f8e898"],
             "eye": ["#171618", "#4d1b02", "#a44f08", "#f9c36d", "#ffffff"]}
    shiny = {"skin", "eye"}
    SEGS = 6

    def build(self, sk):
        sk.add("root", None, (0, 0, 0))
        joints = ["chest", "hips", "head"] + [f"tail_{i}" for i in range(self.SEGS)] + \
                 [f"{l}_{s}" for l in ("fl", "fr", "hl", "hr") for s in ("upper", "lower")]
        for j in joints:
            sk.add(j, None, (0, 0, 0))
        parts = [
            Part("chest", "skin", "chest", ellipsoid((0, 0, 0), (0.06, 0.11, 0.045), 12, 8)),
            Part("hips", "skin", "hips", ellipsoid((0, 0, 0), (0.055, 0.1, 0.042), 12, 8)),
            Part("spines", "dark", "chest", merge(*[ellipsoid((0, y, 0.045), (0.006, 0.01, 0.018), 6, 4)
                                                    for y in (-0.08, -0.04, 0.0, 0.04, 0.08)])),
            Part("head", "skin", "head", ellipsoid((0, -0.03, 0), (0.035, 0.06, 0.032), 10, 7)),
            Part("jaw", "skin", "head", ellipsoid((0, -0.05, -0.015), (0.025, 0.045, 0.02), 8, 6)),
            Part("dewlap", "dewlap", "head", ellipsoid((0, -0.01, -0.035), (0.008, 0.035, 0.028), 8, 6)),
            Part("eye_l", "eye", "head", ellipsoid((-0.028, -0.04, 0.01), (0.008,) * 3, 6, 5)),
            Part("eye_r", "eye", "head", ellipsoid((0.028, -0.04, 0.01), (0.008,) * 3, 6, 5)),
        ]
        for i in range(self.SEGS):
            r0 = 0.04 * (1 - i / self.SEGS) + 0.006
            r1 = 0.04 * (1 - (i + 1) / self.SEGS) + 0.004
            parts.append(Part(f"tail_{i}", "skin" if i % 2 == 0 else "dark", f"tail_{i}", unit_tube(r0, r1, 8)))
        for leg in ("fl", "fr", "hl", "hr"):
            parts.append(Part(f"{leg}_upper", "skin", f"{leg}_upper", unit_tube(0.018, 0.014, 6)))
            parts.append(Part(f"{leg}_lower", "dark", f"{leg}_lower", unit_tube(0.014, 0.01, 6)))
        return parts

    def frame(self, sway=0.0, head=0.0, bob=0.0, step=None):
        out = {}
        a = math.radians(sway)
        chest_at = np.array([math.sin(a) * 0.1, -0.1, 0.06])
        hips_at = np.array([-math.sin(a) * 0.05, 0.1, 0.055])
        out["chest"] = place(chest_at, 0, 0, sway)
        out["hips"] = place(hips_at, 0, 0, -sway)
        out["head"] = place(apply(out["chest"], (0, -0.13, 0.03 + bob)), -8 - bob * 300, 0, sway * 1.5 + head)
        p = apply(out["hips"], (0, 0.09, 0.0))
        ang = -sway
        seg = 0.11
        for i in range(self.SEGS):
            ang += sway * 0.6 * math.sin(i * 0.9)
            r = math.radians(ang)
            q = p + np.array([math.sin(r) * seg, math.cos(r) * seg, -0.008 if p[2] > 0.02 else 0.0])
            out[f"tail_{i}"] = between(p, q)
            p = q
        for leg in ("fl", "fr", "hl", "hr"):
            s = -1 if leg[1] == "l" else 1
            body = out["chest"] if leg[0] == "f" else out["hips"]
            top = apply(body, (s * 0.045, -0.03 if leg[0] == "f" else 0.03, -0.01))
            ph = (step or {}).get(leg, (0.0, 0.0))
            foot = np.array([top[0] + s * 0.09, top[1] + ph[0], ph[1]])
            elbow = np.array([top[0] + s * 0.06, (top[1] + foot[1]) / 2, 0.075])
            out[f"{leg}_upper"] = between(top, elbow)
            out[f"{leg}_lower"] = between(elbow, foot)
        return out

    def pose(self, state, f):
        n = self.states[state]
        t = f / n
        if state == "idle":
            bob = [0, 0.012, 0.018, 0.006, 0, 0, 0, 0][f]
            return self.frame(bob=bob, head=4 * math.sin(2 * math.pi * t))
        w = 2 * math.pi * t
        step = {"fl": (0.06 * math.cos(w), 0.02 * max(0, math.sin(w))),
                "hr": (0.06 * math.cos(w), 0.02 * max(0, math.sin(w))),
                "fr": (-0.06 * math.cos(w), 0.02 * max(0, -math.sin(w))),
                "hl": (-0.06 * math.cos(w), 0.02 * max(0, -math.sin(w)))}
        return self.frame(sway=12 * math.sin(w), step=step)


CREATURES = [Horse(), SaddledHorse(), Cow(), Bear(), Sheep(), Pig(), Dog(), Fox(), Cat(), Rabbit(), Squirrel(),
             Duck(), Goose(), Swan(), Butterfly(), Bee(), Iguana()]

def write_mount(out_npz, game_objects=None):
    """`mount`: the saddled horse as the riders' holdout (mount.npz) and, for
    the game, where its seat is frame by frame (ride.json in its sheets'
    folder)."""
    h = SaddledHorse()
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    h.mount(out_npz)
    d = np.load(out_npz)
    info = {"seat": [round(float(c), 4) for c in d["seat"]],
            "stirrups": [[round(float(c), 4) for c in s] for s in d["stirrups"]],
            "track": h.seat_track()}
    print(f"[mount] {out_npz}: {len(d['verts'])} vertices, seat {info['seat']}", flush=True)
    if game_objects:
        path = os.path.join(game_objects, h.name, "ride.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(info, fh, indent=1)
        print(f"[mount] {path}", flush=True)
    return info


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    if argv and argv[0] == "mount":
        write_mount(argv[1], argv[2] if len(argv) > 2 else None)
        sys.exit(0)
    sys.exit(cs.main(argv, CREATURES, __doc__))
