"""The ghost one fights, for the game: the bones of somebody in a hooded shroud too thin and too torn to hide them, with a cold light
where the heart was.

  wraith.py <folder> [draft] [hung]    wraith.glb (bones, shroud, eyes and their pictures); draft: coarser; hung: the cloth as it was hung
                                       last time, which is what takes long

It stands as the arcade's characters do, on the arcade's bones, so that the game can pose it; it has no feet, and hangs in the air. The
shroud hung on it as cloth while its arms came forward (drape.py); from the waist down, below the sleeves and behind the hood it is
carried by chains of bones that swing by themselves in the game. How it moves is worked out there.
"""
import math
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drape
import flesh
import glb
import graves
import kit
import risen
from bodies import MIX
from flesh import Field, Work, ball
from kit import cut, d_ball, d_box, d_limb, join, noise, unit
from risen import HEAD, UP, mix, ramp, srgb

GAPE = 0.36                                                     # how far its jaw hangs open, radians
HEART = np.array([0, 0.000, 1.285 + UP])                        # where its light is


# ---------------------------------------------------------------------------------------------------------------- its bones

def flat(a, b, c, thick):
    """A thin plate with three corners."""
    a, b, c = (np.asarray(q, float) for q in (a, b, c))
    n = unit(np.cross(b - a, c - a))

    def f(P):
        q = P - a
        h = q @ n
        out = np.full(len(P), -1.0)
        for u, v in ((a, b), (b, c), (c, a)):
            out = np.maximum(out, (P - u) @ np.cross(unit(v - u), n))
        return np.where(out > 0, np.hypot(np.maximum(out, 0), h), np.abs(h)) - thick
    return f


def shaft(a, b, r, knobs=(1.9, 1.8), bow=(0, 0, 0)):
    """A long bone from a to b, r thick in its middle, its ends so much thicker."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.array([0.0, 0.05, 0.12, 0.25, 0.5, 0.75, 0.88, 0.95, 1.0])
    k = np.array([knobs[0], knobs[0] * 1.05, 1 + 0.55 * (knobs[0] - 1), 1.05, 0.92, 1.05, 1 + 0.55 * (knobs[1] - 1), knobs[1] * 1.05, knobs[1]])
    return flesh.line(a + t[:, None] * (b - a) + np.sin(np.pi * t)[:, None] * np.asarray(bow, float), r * k), (a, b)


def blade(rows, thick):
    """A curved plate through a net of points (rows of as many each), as thick at each as ``thick`` says."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial import cKDTree
    Q = np.concatenate([np.asarray(rows, float), np.asarray(thick, float)[..., None]], 2)
    for axis in (0, 1):
        n = Q.shape[axis]
        Q = CubicSpline(np.arange(n), Q, axis)(np.linspace(0, n - 1, 100))
    Q = Q.reshape(-1, 4)
    tree = cKDTree(Q[:, :3])

    def f(P):
        d, i = tree.query(P, 4)
        return (d - Q[i, 3]).min(1)
    return f


class Bones(Work):
    """Its skeleton down to the hips as one distance function; every piece of it belongs to one bone of the rig."""

    def __init__(self, b):
        super().__init__(lambda P: np.full(len(P), 0.05))
        self.b, self.goes = b, []
        self.at = lambda n: b.head[b.at[MIX + n]]
        self.skull()
        self.back()
        self.chest()
        self.hips()
        for s, side in ((1, "Left"), (-1, "Right")):
            self.arm(s, side)

    def put(self, bone, f, points, k=0.0, more=0.03, op=None):
        self.goes.append((bone, op is None))
        return self.on(f, points, k, more, op)

    def skull(self):
        long = np.array([0.97, 1.02, 1.07])                                                          # a longer face than anybody has

        def f(P):
            q = (P - HEAD) * 100 / long
            d = graves.skull_shape(q, True, True, GAPE)
            Q = np.stack([np.abs(q[:, 0]), q[:, 1], q[:, 2]], 1)
            d = join(d, d_limb(Q, (0.7, -8.2, 1.0), (4.9, -6.7, 2.7), 0.80, 0.70), 0.7)                 # a brow that frowns
            d = cut(d, d_ball(Q, (2.95, -8.4, -0.55), (1.95, 4.2, 1.75)), 0.35)
            d = cut(d, d_ball(Q, (5.6, -5.0, -4.6), (1.5, 2.4, 1.9)), 0.5)                            # cheeks fallen in
            hole = np.minimum(d_limb(Q, (0.0, -8.6, -1.5), (0.62, -8.6, -3.0), 0.55, 0.85), d_ball(Q, (0.5, -7.2, -2.6), (0.85, 1.8, 1.0)))
            d = cut(d, np.maximum(hole, 0.10 - np.abs(q[:, 0] + 0.12)), 0.18)                          # no nose, and what stood in the middle of it
            return (d + 0.05 * noise(q, 0.55, 3, 3)) * 0.0097
        self.put("Head", f, (HEAD - [0.09, 0.115, 0.165], HEAD + [0.09, 0.125, 0.125]), 0, 0.004)

    def back(self):
        """Twenty-four bones one over the other, each with its three spurs."""
        z = np.array([1.600, 1.445, 1.300, 1.160, 1.030, 0.985]) + UP
        y = np.array([0.024, 0.044, 0.072, 0.066, 0.042, 0.050])
        h = 1.592 + UP
        for i in range(24):
            neck, waist = i < 7, i > 18
            tall = 0.0185 if neck else 0.0300 if waist else 0.0245
            c = np.array([0, np.interp(-h, -z, y), h])
            r = np.array([0.0135, 0.0115, 0.0072]) if neck else np.array([0.0215, 0.0170, 0.0118]) if waist else np.array([0.0160, 0.0145, 0.0098])
            bone = "Neck" if i < 6 else "Spine2" if i < 13 else "Spine1" if i < 18 else "Spine" if i < 22 else "Hips"
            self.put(bone, ball(c, r), c, 0.0, 0.035)
            back, wide = (0.022, 0.020) if neck else (0.034, 0.032) if waist else (0.029, 0.024)
            self.put(bone, shaft(c + [0, 0.008, 0], c + [0, back, -0.012 if not neck else -0.005], 0.0038, (1.3, 1.5))[0], c, 0.004, 0.05)
            for s in (-1, 1):
                self.put(bone, shaft(c + [s * 0.006, 0.010, 0], c + [s * wide, 0.018, 0.002], 0.0036, (1.2, 1.4))[0], c, 0.004, 0.05)
            h -= tall

    def chest(self):
        wide = np.array([0.064, 0.090, 0.108, 0.120, 0.128, 0.132, 0.134, 0.133, 0.129, 0.121, 0.108, 0.094])
        deep = np.array([0.052, 0.070, 0.082, 0.090, 0.095, 0.098, 0.099, 0.099, 0.097, 0.092, 0.086, 0.080])
        self.ribs = []
        for s in (-1, 1):
            for k in range(12):
                top = UP + 1.474 - 0.0255 * k
                y0 = np.interp(-top, -np.array([1.60, 1.445, 1.30, 1.16]) - UP, [0.024, 0.044, 0.072, 0.066]) + 0.010
                far = 0.955 if k < 7 else (0.90, 0.80, 0.70, 0.56, 0.42)[k - 7]
                a = np.linspace(0.10, math.pi * far, 22)
                t = a / math.pi
                x = s * wide[k] * np.sin(a) ** 0.86
                y = 0.010 + deep[k] * np.cos(a)
                y += (y0 - y[0]) * np.clip(1 - t / 0.25, 0, 1) ** 1.5
                z = top - (0.062 + 0.0050 * k) * np.sin(np.clip(t / 0.84, 0, 1) * math.pi / 2) ** 1.6 + (0.010 + 0.0085 * k) * np.clip((t - 0.76) / 0.20, 0, 1) ** 1.4 * (k < 10)
                x = np.where(t > 0.80, np.maximum(np.abs(x), 0.013) * s, x)
                q = np.stack([x, y, z], 1)
                r = np.interp(t, [0, 0.06, 0.5, 0.80, 0.97], [0.0062, 0.0056, 0.0052, 0.0050, 0.0062]) * (1 - 0.014 * k)
                squash = np.array([1, 1, 0.66])                                                     # taller than they are thick
                self.put("Spine2" if k < 8 else "Spine1", (lambda g: lambda P: g(P * squash))(flesh.line(q * squash, r * 0.86)), q, 0.0, 0.02)
                self.ribs.append(q)
        plate = [(0, -0.071, 1.424 + UP), (0, -0.083, 1.385 + UP), (0, -0.090, 1.330 + UP), (0, -0.092, 1.268 + UP), (0, -0.089, 1.238 + UP)]
        thin = np.array([1, 2.1, 1])
        self.put("Spine2", (lambda g: lambda P: g(P * thin))(flesh.line(np.array(plate) * thin, np.array([0.022, 0.0165, 0.0175, 0.0150, 0.006]))), plate, 0.003, 0.03)
        for s, side in ((-1, "Right"), (1, "Left")):
            up = lambda *q: np.array(q) * [s, 1, 1] + [0, 0, UP]
            q = np.array([up(0.017, -0.073, 1.426), up(0.040, -0.081, 1.438), up(0.074, -0.074, 1.450), up(0.110, -0.047, 1.460), up(0.148, -0.012, 1.464), up(0.186, 0.011, 1.451)])
            self.put(side + "Shoulder", flesh.line(q, np.array([0.0108, 0.0076, 0.0060, 0.0056, 0.0066, 0.0092])), q, 0.0, 0.02)
            inner, tip, outer = up(0.062, 0.092, 1.415), up(0.074, 0.103, 1.268), up(0.168, 0.042, 1.408)
            self.put(side + "Shoulder", flat(inner, tip, outer, 0.0030), (inner, tip, outer), 0.0, 0.02)
            for a, b, r in ((inner, tip, 0.0046), (tip, outer, 0.0052), (up(0.064, 0.099, 1.392), up(0.190, 0.030, 1.444), 0.0058)):
                self.put(side + "Shoulder", shaft(a, b, r, (1.1, 1.3))[0], (a, b), 0.004, 0.02)

    def hips(self):
        """Two curved blades, the empty sockets of its legs, a loop below each, and between them the end of its back."""
        low = np.array([0, 0, UP])
        # five bones of its back grown into one, bent like a hook, with four pairs of holes in it
        t = np.linspace(0, 1, 5)
        mid = lambda t: low + [0, 0.047 + 0.034 * math.sin(t * 2.1), 1.022 - 0.104 * t]
        rows = np.array([[mid(u) + [w * a, 0.006 * a * a * (1 - u), 0] for a in (-1, -0.5, 0, 0.5, 1)] for u, w in zip(t, (0.044, 0.040, 0.030, 0.021, 0.011))])
        thick = np.interp(t, [0, 1], [0.0125, 0.0055])[:, None] * [0.72, 0.92, 1, 0.92, 0.72]
        self.put("Hips", blade(rows, thick), rows, 0.004, 0.04)
        self.put("Hips", ball(low + [0, 0.043, 1.028], (0.0235, 0.0165, 0.0105)), low + [0, 0.043, 1.028], 0.006, 0.05)
        for u in (0.08, 0.30, 0.52, 0.74):
            self.put("Hips", ball(mid(u) + [0, 0.014 - 0.006 * u, 0], (0.0044, 0.0085 - 0.003 * u, 0.0085)), mid(u), 0.006, 0.05)
            for s in (-1, 1):
                q = mid(u + 0.11) + [s * (0.0215 - 0.0105 * u), 0, 0]
                for y in (-1, 1):
                    far, near = q + [0, y * 0.030, 0], q + [0, y * (0.0075 - 0.0040 * u), 0]
                    self.put("Hips", flesh.bar(far, near, 0.0042 - 0.0012 * u), (far, near), 0.003, 0.006, cut)
        tail = low + np.array([(0, 0.0760, 0.918), (0, 0.0740, 0.902), (0, 0.0660, 0.889)])
        self.put("Hips", flesh.line(tail, np.array([0.0085, 0.0062, 0.0036])), tail, 0.004, 0.03)
        for s in (-1, 1):
            up = lambda *q: np.asarray(q, float) * [s, 1, 1] + low
            # the blade: its rim, the hollow in it, and where it runs together over the socket
            rim = [(0.036, 0.081, 0.985), (0.050, 0.089, 1.022), (0.080, 0.071, 1.050), (0.113, 0.034, 1.054), (0.132, -0.012, 1.032), (0.123, -0.054, 0.990)]
            hollow = [(0.042, 0.068, 0.972), (0.060, 0.072, 0.997), (0.086, 0.056, 1.008), (0.110, 0.027, 1.008), (0.124, -0.008, 0.996), (0.118, -0.044, 0.970)]
            neck = [(0.049, 0.055, 0.956), (0.063, 0.044, 0.957), (0.077, 0.029, 0.954), (0.088, 0.012, 0.951), (0.096, -0.008, 0.948), (0.101, -0.028, 0.944)]
            foot = [(0.066, 0.040, 0.934), (0.072, 0.031, 0.932), (0.079, 0.020, 0.930), (0.086, 0.008, 0.928), (0.091, -0.005, 0.926), (0.095, -0.018, 0.925)]
            rows = np.array([[up(*q) for q in row] for row in (rim, hollow, neck, foot)])
            thick = np.array([[62, 60, 55, 68, 55, 66], [62, 40, 26, 26, 30, 52], [68, 66, 70, 78, 78, 70], [70, 85, 100, 110, 100, 80]]) / 1e4
            self.put("Hips", blade(rows, thick), rows, 0.004, 0.02)
            a, b = up(0.066, 0.042, 0.931), up(0.058, 0.052, 0.917)
            self.put("Hips", shaft(a, b, 0.0052, (1.2, 0.7))[0], (a, b), 0.006, 0.02)
            joint, out = up(0.089, -0.003, 0.914), unit([s * 0.80, -0.38, -0.46])
            self.put("Hips", ball(joint, 0.0275), joint, 0.010, 0.05)
            # the loop: along the front to the middle, and back below to what one sits on
            front, seat = up(0.0105, -0.058, 0.882), up(0.062, 0.012, 0.836)
            for q, r in (([up(0.078, -0.022, 0.914), up(0.052, -0.046, 0.913), up(0.028, -0.057, 0.905), up(0.011, -0.060, 0.893)], (0.0125, 0.0082, 0.0078, 0.0085)),
                         ([up(0.084, 0.016, 0.900), up(0.077, 0.026, 0.876), up(0.069, 0.022, 0.850), seat], (0.0165, 0.0120, 0.0135, 0.0112)),
                         ([seat, up(0.043, -0.012, 0.842), up(0.026, -0.036, 0.856), up(0.0125, -0.055, 0.872)], (0.0105, 0.0066, 0.0062, 0.0070))):
                self.put("Hips", flesh.line(np.array(q), np.array(r)), q, 0.008, 0.03)
            self.put("Hips", ball(front, (0.0078, 0.0070, 0.0185)), front, 0.006, 0.04)
            # the socket looks out, down and a little forward
            self.put("Hips", ball(joint + out * 0.0135, 0.0225), joint, 0.0025, 0.05, cut)
            self.put("Hips", ball(joint + out * 0.002 - [0, 0, 0.010], (0.010, 0.010, 0.013)), joint, 0.003, 0.05, cut)

    def arm(self, s, side):
        a, e, h = (self.at(side + n) for n in ("Arm", "ForeArm", "Hand"))
        self.put(side + "Arm", *shaft(a + [s * 0.004, 0, 0], e - [s * 0.006, 0, 0], 0.0108, (2.0, 1.75), (0, 0.004, 0)))
        self.put(side + "Arm", ball(a + [s * 0.008, -0.004, 0.004], 0.0235), a, 0.008, 0.03)
        for y in (-0.019, 0.019):
            self.put(side + "Arm", ball(e + [-s * 0.012, y, 0], (0.013, 0.010, 0.012)), e, 0.010, 0.03)
        self.put(side + "ForeArm", *shaft(e + [s * 0.010, -0.014, 0], h + [-s * 0.006, -0.013, 0.001], 0.0064, (1.65, 2.05), (0, -0.007, 0.002)))
        self.put(side + "ForeArm", *shaft(e + [-s * 0.014, 0.017, 0.002], h + [-s * 0.010, 0.015, 0.001], 0.0062, (2.1, 1.35), (0, 0.007, 0)))
        rng = np.random.default_rng(9)
        for i in range(8):                                                                          # the small stones of the wrist
            c = h + [s * (0.006 + 0.0125 * (i // 4)), 0.0255 - 0.0165 * (i % 4), 0.001 + rng.normal(0, 0.0015)]
            self.put(side + "Hand", ball(c, rng.uniform(0.0068, 0.0092, 3)), c, 0.0008, 0.02)
        for k, f in enumerate(("Index", "Middle", "Ring", "Pinky", "Thumb")):
            j = [self.at(f"{side}Hand{f}{n}") for n in (1, 2, 3, 4)]
            if f == "Thumb":
                root, j = h + [s * 0.012, -0.024, -0.002], j
                self.finger(side, f, [root] + j[1:], s, 0.0052)
            else:
                self.put(side + "Hand", *shaft(h + [s * 0.026, (1.5 - k) * -0.0125 + 0.002, 0.001], j[0] - [s * 0.003, 0, 0], 0.0040, (1.5, 1.9), (0, 0, 0.004)))
                self.finger(side, f, j, s, 0.0046 if k < 3 else 0.0040)

    def finger(self, side, name, j, s, r):
        """Three bones, the last of them a claw."""
        for n in range(2):
            self.put(f"{side}Hand{name}{n + 1}", *shaft(j[n] + 0.04 * (j[n + 1] - j[n]), j[n] + 0.96 * (j[n + 1] - j[n]), r * (1 - 0.10 * n), (1.55, 1.45), (0, 0, 0.0015)))
        w = unit(j[3] - j[2])
        q = np.array([j[2] + w * 0.002, j[2] + w * 0.016, j[2] + w * 0.030 + [0, 0, -0.001], j[2] + w * 0.046 + [0, 0, -0.005], j[2] + w * 0.060 + [0, 0, -0.013]])
        self.put(f"{side}Hand{name}3", flesh.line(q, r * np.array([1.40, 0.88, 0.95, 0.66, 0.14])), q)

    def only(self, which):
        """The pieces of some bones alone: those for whose name ``which`` says so."""
        w = Work(self.base)
        w.marks = [m for m, (n, _) in zip(self.marks, self.goes) if which(n)]
        return w

    def owners(self, V):
        """For each point the piece it is of: the name of its bone."""
        best, who = np.full(len(V), 9.0), np.zeros(len(V), int)
        names = sorted({n for n, _ in self.goes})
        for (a, b, f, _, _), (n, there) in zip(self.marks, self.goes):
            if not there:                                                                           # what is taken away is of no bone
                continue
            i = np.nonzero(((V > a) & (V < b)).all(1))[0]
            if len(i):
                d = np.abs(f(V[i]))
                k = d < best[i]
                best[i[k]], who[i[k]] = d[k], names.index(n)
        return names, who


# ---------------------------------------------------------------------------------------------------------------- its shroud

def hover(b, k):
    """The body a share k of the way from standing with its arms out to how it hangs in the air most of the time."""
    b.rest()
    for n, x in (("Hips", 0.05), ("Spine", 0.07), ("Spine1", 0.07), ("Spine2", 0.06), ("Neck", -0.08)):
        b.turn(n, kit.rot(x * k, 0, 0))
    for side, s in (("Left", 1), ("Right", -1)):
        b.aim(side + "Arm", drape.toward((s, 0, 0), (s * 0.42, -0.58, -0.70), k))
        for n in ("ForeArm", "Hand"):
            b.aim(side + n, drape.toward((s, 0, 0), (s * 0.06, -0.97, -0.10), k))
    return b.world()


def strands(c, how_wide, long, seed):
    """Loose threads at a torn edge: how far each reaches out of it (0 beside them), at places ``c`` counted across the threads."""
    i = np.floor(c / how_wide).astype(int)
    r = np.random.default_rng(seed).random(4096)
    t = c / how_wide - i
    return np.where(np.abs(t - 0.5) < 0.30, long * r[i % 4096] ** 2.2 * (r[(i * 7 + 13) % 4096] < 0.7), 0)


class Shroud:
    """Its robe, its hood with a mantle, and strips torn from both: cut, hung, thinned, and painted on one picture. What is left of the
    cloth at a place, and how fine it is torn there, is a function of where that place was when the cloth was still whole."""

    def __init__(self, b, skin, weights, solid, rig, goes, fine=1.0, hung=None):
        """``hung``: the robe and the hood as they were hung before (all but how they are cut)."""
        self.b, self.skin, self.weights, self.solid, self.rig, self.goes = b, skin, weights, solid, rig, goes
        robe, hood = hung or self.dressed(fine)
        robe["left"], hood["left"] = self.robe_left, self.hood_left
        self.all = [robe, hood, self.rags(robe, hood)]

    def dressed(self, fine):
        b, skin, weights, solid = self.b, self.skin, self.weights, self.solid
        head = lambda P: d_ball(P, HEAD + [0, 0.012, 0.030], (0.082, 0.104, 0.098))
        self.body = lambda P: join(join(solid(P), head(P), 0.02), d_limb(P, (0, 0.03, 1.50), (0, 0.03, 1.70), 0.045), 0.03)
        near = Field((-1.0, -0.22, 0.55), (1.0, 0.24, 1.92), 0.008, 0.02).fill(lambda P: np.maximum(self.body(P), 0.62 - P[:, 2]))
        V, F = kit.thin(*near.mesh(), 9000)
        F = np.array([f for f in F if len(f) == 3])
        W = drape.weights(V, skin, weights)
        up = ramp(V[:, 2], 1.555 + UP, 1.600 + UP) * (np.abs(V[:, 0]) < 0.12)                         # the head is one piece
        W *= (1 - up)[:, None]
        W[:, b.at[MIX + "Head"]] += up
        poses = [hover(b, k) for k in np.linspace(0, 1, 7)[1:]]
        kit.log("the body it hangs on")
        body = (V, F, W)
        robe = self.hang("Robe", self.robe(0.0115 * fine), body, poses, 7600)
        over = (np.concatenate([V, robe["V"]]), np.concatenate([F, robe["F"] + len(V)]), np.concatenate([W, robe["W"]]))
        hood = self.hang("Hood", self.hood(0.0095 * fine), over, poses, 3600, stiff=1.6, pins=self.rim)
        return robe, hood

    # ---- how much cloth is left at a place (metres from the edge of what is torn away; below 0: gone)

    def robe_left(self, c):
        x, y, z, s = np.abs(c[:, 0]), c[:, 1], c[:, 2] - UP, np.sign(c[:, 0])
        n, m = noise(c, 9.0, 3, 6), noise(c, 30.0, 2, 7)
        a = np.arctan2(c[:, 0], -(y - 0.02))
        # its sleeves: long points below the wrists
        cuff = 0.665 + 0.030 * n + 0.012 * m - 0.10 * np.clip(noise(np.stack([z * 0.0 + s, z, 0 * z], 1), 11.0, 2, 8), 0, 1) - x
        # its hem, torn into long tails, on one side higher than on the other
        t = np.sin(a * 7 + 1.8 * noise(np.stack([np.cos(a), np.sin(a), 0 * a], 1), 1.5, 2, 9))
        hem = z - (0.24 + 0.05 * np.sin(a + 0.6) + 0.20 * np.clip(t, 0, 1) ** 1.5 + 0.10 * np.clip(np.sin(a * 17 + 3 * n), 0, 1) ** 2 + 0.030 * n + 0.012 * m)
        hem = np.where(z < 1.05, hem, 1)
        # open in front, down to where it has no middle any more
        gap = 0.024 + 0.030 * np.clip((1.36 - z) / 0.10, 0, 1) * np.clip((z - 1.02) / 0.12, 0, 1) + 0.080 * np.clip((0.98 - z) / 0.7, 0, 1) + 0.070 * np.clip((z - 1.40) / 0.06, 0, 1)
        front = np.where(y < 0.03, np.abs(c[:, 0] - 0.018 * np.sin(z * 9)) - gap - 0.012 * n - 0.007 * m, 1)
        # torn upward from the hem here and there, and worn through
        slit = np.full(len(c), 1.0)
        for at, top, wide in ((2.35, 0.86, 0.030), (-1.75, 0.70, 0.022), (-2.85, 0.95, 0.034), (1.35, 0.62, 0.020)):
            d = np.abs((a - at + 0.16 * noise(c * [0, 0, 1.0], 5.0, 2, int(at * 100) % 97) + np.pi) % (2 * np.pi) - np.pi) * np.hypot(c[:, 0], y - 0.02)
            slit = np.minimum(slit, np.where(z < top, d - wide * np.clip((top - z) / 0.3, 0, 1) - 0.004 * m, np.hypot(d, z - top)))
        hole = 0.030 * (0.98 - noise(c, 8.0, 3, 25) - 0.45 * noise(c, 27.0, 2, 26))
        return np.minimum.reduce([cuff, hem, front, slit, hole, 1.500 - z])

    def hood_left(self, c):
        x, y, z = np.abs(c[:, 0]), c[:, 1], c[:, 2]
        n, m = noise(c, 11.0, 3, 16), noise(c, 34.0, 2, 17)
        face = np.where(y < HEAD[1] + 0.02, (np.hypot(c[:, 0] / 0.074, (z - HEAD[2] + 0.018) / 0.122) - 1) * 0.085, 1) - 0.0035 * m
        throat = np.where((y < 0.02) & (z < HEAD[2] - 0.06), x - 0.020 - 0.09 * np.clip((HEAD[2] - 0.10 - z) / 0.30, 0, 1) - 0.010 * n, 1)
        a = np.arctan2(c[:, 0], -(y - 0.02))
        far = np.hypot(c[:, 0] * 0.92, (y - 0.02) * 1.10)
        t = np.clip(np.sin(a * 9 + 2.0 * noise(np.stack([np.cos(a), np.sin(a), 0 * a], 1), 1.6, 2, 19)), 0, 1) ** 1.6
        low = np.where(y > 0.05, 1.265, 1.335) + UP + 0.115 * t + 0.022 * n + 0.010 * m
        hem = np.where(z < 1.56 + UP, np.where(far < 0.24, z - low, 0.345 - 0.10 * t + 0.02 * n - np.abs(c[:, 0])), 1)
        hole = 0.030 * (1.12 - noise(c, 9.0, 3, 35) - 0.45 * noise(c, 27.0, 2, 36))
        return np.minimum.reduce([face, throat, hem, hole])

    # ---- the shapes they are cut from

    def robe(self, step):
        def f(P):
            x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
            d = np.maximum(self.solid(P) - 0.024, np.maximum(z - 1.53 - UP, 0.95 - z))
            # sleeves, wider and wider, most of it below the arm
            t = np.clip((x - 0.20) / 0.50, 0, 1)
            drop = 0.012 + 0.43 * ramp(t, 0.10, 1.0) ** 1.15
            tall, wide = 0.056 + 0.006 * t + drop / 2, 0.056 + 0.026 * t
            mid = 1.474 + 0.004 * t - drop / 2
            q = np.hypot((y - 0.016) / wide, (z - mid) / tall)
            d = join(d, np.maximum((q - 1) * np.minimum(wide, tall), np.maximum(0.17 - x, x - 0.80)), 0.03)
            # and from the chest down it stands away from the body
            k = np.clip((1.24 + UP - z) / 1.1, 0, 1)
            a = np.arctan2(P[:, 0], -(y - 0.02))
            folds = 1 + k * (0.13 * np.sin(8 * a + 1.3 * z) + 0.07 * np.sin(13 * a - 1.7 * z + 1) + 0.05 * np.sin(21 * a + 2))
            wide, deep = (0.150 + 0.250 * k) * folds, (0.118 + 0.250 * k) * folds
            q = np.hypot(P[:, 0] / wide, (y - 0.012 - 0.05 * k) / deep)
            return join(d, np.maximum((q - 1) * np.minimum(wide, deep), z - 1.24 - UP), 0.05)
        g = Field((-0.84, -0.46, 0.18), (0.84, 0.56, 1.64), step, 0.05).fill(f, 4, 0.0)
        return drape.cloth(g, lambda c: self.robe_left(c) > -0.022)

    def hood(self, step):
        H = HEAD + [0, 0.012, 0.030]

        def f(P):
            x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
            d = d_ball(P, H, (0.114, 0.142, 0.148))
            d = join(d, d_limb(P, H + [0, -0.030, 0.062], H + [0, -0.135, 0.050], 0.092, 0.062), 0.05)               # its brow juts out over the face
            d = join(d, d_limb(P, H + [0, -0.115, 0.00], H + [0, -0.085, -0.130], 0.070, 0.060), 0.05)              # and its cheeks beside it
            d = join(d, d_limb(P, H + [0, 0.075, 0.085], H + [0, 0.235, -0.030], 0.072, 0.022), 0.08)                # a point at the back
            d = join(d, d_limb(P, (0, 0.028, 1.60 + UP), (0, 0.030, 1.50 + UP), 0.100, 0.115), 0.07)
            low = np.maximum(self.solid(P) - 0.052, np.maximum(x - 0.40, 1.16 + UP - z))
            low = np.maximum(low, z - 1.56 - UP)
            d = join(d, low, 0.06)
            i = np.nonzero(np.abs(d) < 0.05)[0]                                                       # more cloth than it needs, in folds that run back from the brow
            q = P[i]
            over = np.arctan2(np.abs(q[:, 0]), q[:, 2] - H[2] + 0.05)
            d[i] += 0.0075 * np.sin(over * 11 + 9 * q[:, 1] + 1.6 * noise(q, 9.0, 2, 61)) * np.clip((q[:, 1] - H[1] + 0.13) / 0.08, 0, 1) * np.clip((q[:, 2] - 1.42 - UP) / 0.1, 0, 1)
            return d
        g = Field((-0.44, -0.30, 1.18), (0.44, 0.36, 2.02), step, 0.05).fill(f, 4, 0.0)
        return drape.cloth(g, lambda c: self.hood_left(c) > -0.018)

    def rim(self, V):
        """What of the hood does not hang but stands: the rim round the face."""
        face = np.hypot(V[:, 0] / 0.074, (V[:, 2] - HEAD[2] + 0.018) / 0.122)
        return (face < 1.30) & (V[:, 1] < HEAD[1] - 0.02) & (V[:, 2] > HEAD[2] - 0.05)

    def hang(self, name, cut_, body, poses, faces, pins=None, **how):
        V, F = cut_
        W = drape.weights(V, self.skin, self.weights)
        at = lambda n: self.b.at[MIX + n]
        if name == "Robe":                                                                              # below the waist it goes with the hips alone
            low = ramp(1.06 + UP - V[:, 2], 0, 0.14) * (np.abs(V[:, 0]) < 0.45)
            W *= (1 - low)[:, None]
            W[:, at("Hips")] += low
            for side, s in (("Left", 1), ("Right", -1)):                                                 # and what hangs from an arm with that arm, not with the hand
                for n in self.b.names:
                    if n.startswith(MIX + side + "Hand"):
                        W[:, at(side + "ForeArm")] += W[:, self.b.at[n]]
                        W[:, self.b.at[n]] = 0
        else:
            up = ramp(V[:, 2], 1.545 + UP, 1.600 + UP) * (np.abs(V[:, 0]) < 0.2)
            W *= (1 - up)[:, None]
            W[:, at("Head")] += up
        A = drape.neighbours(len(V), F)
        n = np.asarray(A.sum(1)).ravel()[:, None]
        for _ in range(14):
            W = 0.5 * W + 0.5 * (A @ W) / n
        kit.log(name, "cut:", len(F), "triangles")
        X = drape.drape(V, F, W, body, poses, np.nonzero(pins(V))[0] if pins else None, **how)
        kit.log(name, "hung")
        X = X * 0.6 + 0.4 * (A @ X) / n
        L, G = kit.thin(X, F, faces)
        return {"name": name, "whole": V, "V": X, "F": F, "W": W, "N": flesh.ways(X, F), "low": L, "tri": np.array([t for t in G if len(t) == 3])}

    # ---- what has torn loose

    def rags(self, robe, hood):
        """Long strips: from the robe's hem, from the mantle down its back, out of the sleeves, off the point of the hood."""
        rng = np.random.default_rng(21)
        arms = [self.b.at[MIX + side + n] for side in ("Left", "Right") for n in ("Arm", "ForeArm", "Hand")]
        near = [np.concatenate([g["V"][(g["left"](g["whole"]) > 0.004) & (g["W"][:, arms].sum(1) < 0.12) & (np.abs(g["V"][:, 0]) < 0.32)] for g in some])
                for some in ((robe,), (robe, hood))]
        round_ = [(np.arctan2(V[:, 0], -(V[:, 1] - 0.03)), V) for V in near]
        self.strips = []

        def down(a, top, long, wide, over):
            """One that lies on the robe, from the height ``top`` down, at the angle a (0: in front)."""
            z = top - np.linspace(0, 1, 12) * long
            at, V = round_[over]
            a = a + 0.10 * np.sin(np.linspace(0, 4, 12) * rng.uniform(0.6, 1.2) + rng.uniform(0, 6)) * np.linspace(0, 1, 12)
            r = np.zeros(12)
            for k in range(12):
                i = (np.abs((at - a[k] + np.pi) % (2 * np.pi) - np.pi) < 0.12) & (np.abs(V[:, 2] - z[k]) < 0.05)
                r[k] = np.quantile(np.hypot(V[i, 0], V[i, 1] - 0.03), 0.92) if i.sum() > 2 else r[k - 1] + 0.004 if k else 0.19
                r[k] = np.clip(r[k], r[k - 1] - 0.022, r[k - 1] + 0.022) if k else min(r[k], 0.24)          # (it falls, whatever the cloth beside it does)
            for _ in range(2):
                r[1:-1] = (r[:-2] + r[1:-1] + r[2:]) / 3
            r += 0.007 + 0.014 * np.linspace(0, 1, 12)
            out = np.stack([np.sin(a), -np.cos(a), 0 * a], 1)
            self.strip(out * r[:, None] + np.stack([0 * z, 0 * z + 0.03, z], 1), out, wide, 0)
        for k in range(15):
            down(0.35 + (2 * np.pi - 0.70) * (k + rng.uniform(-0.3, 0.3)) / 14, UP + rng.uniform(0.55, 0.92), rng.uniform(0.52, 0.86), rng.uniform(0.020, 0.044), 0)
        for a, top, long, wide in ((2.45, 1.30, 0.80, 0.036), (3.05, 1.27, 1.02, 0.046), (-2.65, 1.29, 0.92, 0.034), (-2.05, 1.30, 0.62, 0.030), (1.85, 1.29, 0.56, 0.028)):
            down(a, top + UP, long, wide, 1)
        for s in (1, -1):                                                                               # below each sleeve
            V = robe["V"][(robe["left"](robe["whole"]) > 0.004) & (robe["V"][:, 0] * s > 0.44)]
            edge = np.quantile(V[:, 0] * s, 0.96)
            for u, long, wide in ((0.05, 0.40, 0.024), (0.40, 0.52, 0.032), (0.85, 0.34, 0.022)):
                x = edge - 0.012 - u * 0.16
                i = np.abs(V[:, 0] * s - x) < 0.02
                low = V[i][np.argsort(V[i][:, 2])[:6]].mean(0)
                q = low + np.linspace(-0.05, 1, 12)[:, None] * [s * 0.03, 0.02 * rng.normal(), -long]
                out = np.tile([0, 1.0 if u < 0.5 else -1.0, 0], (12, 1))
                self.strip(q + out * 0.006, out, wide, 1)
        V = near[1][near[1][:, 2] > HEAD[2] - 0.05]
        tip = V[np.argsort(-V[:, 1])[:8]].mean(0)
        for x, long, wide in ((0.012, 0.33, 0.026), (-0.014, 0.22, 0.020)):
            t = np.linspace(0, 1, 12)
            q = tip + np.stack([x * (1 + t), -0.012 + 0.035 * np.sin(t * 2.2), 0.010 - long * t], 1)
            self.strip(q, np.tile([0, 1.0, 0], (12, 1)), wide, 2)
        V, F, C, at = [], [], [], 0
        for k, (q, out, w, L, _) in enumerate(self.strips):
            n = len(q)
            along = np.gradient(q, axis=0)
            t = flesh.unit_rows(np.cross(along, out))
            turn = np.linspace(0, 1, n) * rng.uniform(-0.9, 0.9)                                             # it turns a little on its way down
            t = np.cos(turn)[:, None] * t + np.sin(turn)[:, None] * flesh.unit_rows(np.cross(t, along))
            v = np.linspace(0, L, n)
            for u in (-1, 0, 1):
                V.append(q + t * u * w + out * (0.22 * w * (u == 0)))
                C.append(np.stack([np.full(n, u * w), v, np.full(n, float(k))], 1))
            for a in (0, 1):
                i = np.arange(n - 1) + at + a * n
                F += [np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)]
            at += 3 * n
        V, F, C = np.concatenate(V), np.concatenate(F), np.concatenate(C)
        # a strip goes with the place it hangs from, all of it: what is beside its lower end may be something else altogether
        W = np.zeros((len(V), robe["W"].shape[1]))
        sleeve = robe["W"][:, arms].sum(1)
        for k, (q, _, _, _, on) in enumerate(self.strips):
            g, j = ((robe, sleeve < 0.12), (robe, (sleeve > 0.6) & (robe["V"][:, 0] * q[0][0] > 0)), (hood, slice(None)))[on]
            W[np.round(C[:, 2]) == k] = drape.weights(q[:1], g["V"][j], g["W"][j], 4)
        return {"name": "Rags", "left": self.strip_left, "whole": C, "V": V, "F": F, "W": W, "N": flesh.ways(V, F), "low": V, "tri": F}

    def strip(self, q, out, wide, on):
        """Its middle line, which way it faces, half its width; on: 0 the robe, 1 a sleeve, 2 the hood."""
        self.strips.append((q, flesh.unit_rows(out), wide, np.linalg.norm(np.diff(q, axis=0), axis=1).sum(), on))

    def strip_left(self, c):
        """For a strip: c says how far beside its middle, how far down it, and which one."""
        k = np.round(c[:, 2]).astype(int)
        w, L = np.array([g[2] for g in self.strips])[k], np.array([g[3] for g in self.strips])[k]
        p = np.stack([c[:, 0], c[:, 1], k * 3.7], 1)
        t = c[:, 1] / L
        side = w * (1 - 0.45 * t ** 2) * 0.86 - np.abs(c[:, 0]) - 0.0070 * noise(p, 16.0, 3, 41) - 0.0025 * noise(p, 60.0, 2, 42)
        nick = 0.012 * (1.0 - noise(p * [1, 1, 1], 21.0, 2, 43) * 1.2)
        end = (0.965 - t) * L - np.abs(c[:, 0] - 0.4 * w * np.sin(k * 2.1)) * (1.5 + np.sin(k * 1.3)) - 0.012 * noise(p, 40.0, 2, 44)
        return np.minimum.reduce([side, nick, end])

    # ---- thinned and painted

    def paint(self, size):
        from scipy.spatial import cKDTree
        X, G, who, at = [], [], [], 0
        for k, g in enumerate(self.all):
            _, j = cKDTree(g["V"]).query(g["low"])
            g["c"] = g["whole"][j]
            left = g["left"](g["c"])[g["tri"]].max(1)
            g["tri"] = g["tri"][left > -0.004]                                                          # (what is nothing but edge is left out)
            X.append(g["low"] + [2.5 * k, 0, 0])
            G.append(g["tri"] + at)
            who.append(np.full(len(g["tri"]), k))
            at += len(g["low"])
        self.V, self.F, self.who, self.c = np.concatenate([g["low"] for g in self.all]), np.concatenate(G), np.concatenate(who), np.concatenate([g["c"] for g in self.all])
        self.uv = flesh.unwrap(np.concatenate(X), self.F, 0.002, 70)
        sheet = flesh.Sheet(self.uv, size)
        kit.log(f"shroud's sheet: {sheet.full:.0%} used")
        n = flesh.ways(self.V, self.F)
        P, C = sheet.of(self.V, self.F), sheet.of(self.c, self.F)
        N = flesh.unit_rows(sheet.of(n, self.F))
        self.N, self.W = np.zeros_like(self.V), np.zeros((len(self.V), len(self.rig.names)))
        M, fold, left = np.array(N), np.zeros(len(P)), np.zeros(len(P))
        for k, g in enumerate(self.all):
            tree = cKDTree(g["V"])
            A = drape.neighbours(len(g["V"]), g["F"])
            m = np.maximum(np.asarray(A.sum(1)).ravel()[:, None], 1)
            hollow = (((A @ g["V"]) / m - g["V"]) * g["N"]).sum(1)
            for _ in range(3):
                hollow = 0.5 * hollow + 0.5 * (A @ hollow) / m[:, 0]
            i = np.nonzero(self.who[sheet.tri] == k)[0]
            left[i] = g["left"](C[i])
            if g["name"] != "Rags":
                d, j = tree.query(P[i], 5, workers=-1)
                w = 1 / (d + 0.0025) ** 2
                w /= w.sum(1, keepdims=True)
                same = np.sign(np.einsum("ijk,ik->ij", g["N"][j], N[i]))                                    # (the other side of a fold looks the other way)
                M[i] = flesh.unit_rows(np.einsum("ijk,ij->ik", g["N"][j], w * same) + 1e-6 * N[i])
                fold[i] = (hollow[j] * same * w).sum(1) / 0.0011
            c = np.unique(g["tri"]) + sum(len(h["low"]) for h in self.all[:k])
            d, j = tree.query(self.V[c], 4)
            w = 1 / (d + 0.003) ** 2
            full = np.einsum("ijk,ij->ik", g["W"][j], w / w.sum(1, keepdims=True))
            for b, name in enumerate(self.b.names):
                self.W[c, self.goes[name]] += full[:, b]
            same = np.sign(np.einsum("ijk,ik->ij", g["N"][j], n[c]))
            self.N[c] = flesh.unit_rows(np.einsum("ijk,ij->ik", g["N"][j], w * same) + 1e-6 * n[c])
        N = flesh.unit_rows(sheet.of(self.N, self.F))
        # creases and weave: fine lines down the cloth
        t = flesh.unit_rows(np.cross(M, np.where(np.abs(M[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
        b, h = np.cross(M, t), 0.0006
        fine = lambda Q: 0.00045 * noise(Q * [1, 1, 0.30], 210.0, 2, 64) + 0.00130 * noise(Q * [1, 1, 0.45], 62.0, 3, 65) + 0.00020 * noise(Q, 620.0, 2, 63)
        d0, d1, d2 = (fine(P + o) for o in (0 * t, t * h, b * h))
        way = flesh.unit_rows(M - t * ((d1 - d0) / h)[:, None] - b * ((d2 - d0) / h)[:, None])
        along, across = flesh.axes(self.V, self.F, self.uv)
        normal = flesh.bumps(N, way, along[sheet.tri], across[sheet.tri])
        col, rough, cover = self.stuff(P, C, fold, left, self.who[sheet.tri], d0)
        self.pictures = {"colour": sheet.picture(np.clip(col, 0, 1)), "normal": sheet.picture(normal), "rough": sheet.picture(np.stack([cover, rough, 0 * rough], 1))}
        kit.log("shroud painted")

    def stuff(self, P, C, fold, left, who, deep):
        """Its colour, how rough it is, and how much of it there is: linen that was white, gone thin."""
        big, mid, small = noise(P, 3.4, 3, 101), noise(P, 15.0, 3, 102), noise(P * [1, 1, 0.35], 190.0, 2, 103)
        col = mix(ramp(big, -0.45, 0.5), srgb(176, 182, 176), srgb(138, 150, 150))
        stain = ramp(mid + 0.7 * big, 0.28, 0.42) * (1 - 0.6 * ramp(mid + 0.7 * big, 0.48, 0.70))                    # with rims, as water leaves them
        col = mix(stain * 0.55, col, srgb(96, 98, 82))
        col = mix(ramp(1.02 - P[:, 2], -0.1, 0.75) * ramp(mid, -0.5, 0.6) * 0.65, col, srgb(74, 78, 70))              # the grave's damp from below
        col = col * (1 + 0.16 * small + 0.10 * mid)[:, None]
        col = mix(np.clip(-fold, 0, 1) * 0.30, col, col * 1.5 + 0.02)
        col = mix(np.clip(fold, 0, 1) * 0.60, col, col * 0.35)
        col = mix(np.clip(-deep / 0.0016, 0, 1) * 0.30, col, col * 0.5)
        edge = np.exp(-np.maximum(left, 0) / 0.010)
        col = mix(edge * 0.55, col, col * 0.45)
        # how much of it: worn to gauze in places and toward its edges; threads that hang out of these
        gauze = ramp(noise(P, 6.5, 3, 111) + 0.35 * mid, 0.05, 0.75)
        thin = 1 - 0.42 * gauze - 0.30 * np.exp(-np.maximum(left, 0) / 0.016)
        thin *= 1 - 0.22 * ramp(noise(P * [1, 1, 0.16], 260.0, 2, 112), 0.1, 0.7)                                # threads missing
        solid = np.clip(left / 0.0016 + 0.5, 0, 1)
        a = np.where(who == 2, C[:, 0] + 0.31 * C[:, 2], np.arctan2(C[:, 0], -(C[:, 1] - 0.02)) * 0.26)
        hang = strands(a, 0.0034, 0.030, 5) * np.where(who == 2, 0.6, 1.0)
        rung = strands(np.where(who == 2, C[:, 1], C[:, 2]), 0.0040, 0.014, 6)
        loose = (left > -np.maximum(hang, rung)) * (0.55 + 0.25 * small)
        cover = np.maximum(solid * np.clip(thin, 0.25, 1), np.where(left < 0.001, loose, 0))
        return col, np.clip(0.86 + 0.06 * small, 0.5, 1), np.clip(cover, 0, 1)


# ---------------------------------------------------------------------------------------------------------------- what swings

TOP, LINK = 1.030 + UP, 0.185                                                                           # its skirts hang on chains from here down, a bone so long
ROUND, LINKS = 8, 5


def chains(shroud):
    """Where they hang: (name, the bone they hang from, their joints from the top to the end)."""
    robe, hood = shroud.all[0], shroud.all[1]
    there = lambda g: g["V"][g["left"](g["whole"]) > 0]
    V, out = there(robe), []
    low = V[np.abs(V[:, 0]) < 0.45]
    a = np.arctan2(low[:, 0], -(low[:, 1] - 0.03))
    for k in range(ROUND):
        th, q = (k + 0.5) * 2 * np.pi / ROUND, []
        for i in range(LINKS + 1):
            z = TOP - LINK * i
            near = (np.abs((a - th + np.pi) % (2 * np.pi) - np.pi) < 0.38) & (np.abs(low[:, 2] - z) < 0.07)
            r = np.median(np.hypot(low[near, 0], low[near, 1] - 0.03)) if near.sum() > 8 else np.linalg.norm(q[-1][:2] - [0, 0.03])
            q.append(np.array([math.sin(th) * r, 0.03 - math.cos(th) * r, z]))
        out.append((f"skirt {k + 1}", "Hips", np.array(q)))
    for s, side in ((1, "Left"), (-1, "Right")):
        W = V[(V[:, 0] * s > 0.42) & (V[:, 2] < 1.41)]
        z = np.linspace(1.415, np.quantile(W[:, 2], 0.02) - 0.06, 4)
        q = [W[np.abs(W[:, 2] - min(max(h, W[:, 2].min() + 0.03), 1.39)) < 0.035].mean(0) for h in z]
        out.append((side.lower() + " sleeve", side + "ForeArm", np.stack([np.array(q)[:, 0], np.array(q)[:, 1], z], 1)))
    V = there(hood)
    V = V[V[:, 2] > HEAD[2] - 0.05]
    tip = V[np.argsort(-V[:, 1])[:8]].mean(0)
    out.append(("hood", "Head", np.array([HEAD + [0, 0.115, 0.085], tip + [0, -0.004, 0.004], tip + [0, 0.010, -0.17], tip + [0, 0.012, -0.36]])))
    return out


def rigged(hangs):
    rig, goes = risen.frame()
    for name, up, q in hangs:
        up = MIX + up
        for k in range(len(q) - 1):
            rig.add(f"{name} {k + 1}", up, glb.y_up(q[k]), glb.y_up(q[k + 1] - q[k]))
            up = f"{name} {k + 1}"
    return rig, goes


def along_chain(V, q):
    """How far down a chain each point is, counted in its bones."""
    t = np.zeros(len(V))
    best = np.full(len(V), 9.0)
    for k in range(len(q) - 1):
        d = q[k + 1] - q[k]
        u = np.clip((V - q[k]) @ d / (d @ d), 0 if k else -9, 1 if k < len(q) - 2 else 9)
        e = np.linalg.norm(V - q[k] - np.clip(u, 0, 1)[:, None] * d, axis=1)
        t, best = np.where(e < best, k + u, t), np.minimum(best, e)
    return t


def carried(rig, hangs, V, W):
    """The shroud's weights, with what hangs loose given over to the chains."""
    W, base = np.array(W), np.array(W)
    has = lambda *names: sum(base[:, rig.index[MIX + n]] for n in names)

    def give(own, q, name, share=1.0):
        t, n = along_chain(V, q), len(q) - 1
        for j in range(n):
            hat = np.clip(1.5 - t, 0, 1) if j == 0 else np.clip(t - (n - 1.5), 0, 1) if j == n - 1 else np.clip(1 - np.abs(t - (j + 0.5)), 0, 1)
            W[:, rig.index[f"{name} {j + 1}"]] += own * share * hat
    by = {name: q for name, _, q in hangs}
    for side in ("Left", "Right"):
        arm = np.clip(1.6 * has(side + "Arm", side + "ForeArm", side + "Hand") - 0.3, 0, 1) * ramp(np.abs(V[:, 0]), 0.30, 0.44)
        own = arm * ramp(1.474 - V[:, 2], 0.075, 0.21)
        W *= (1 - own)[:, None]
        give(own, by[side.lower() + " sleeve"], side.lower() + " sleeve")
        base = base * (1 - own)[:, None]
    q = by["hood"]
    own = np.clip(1.5 * has("Head") - 0.25, 0, 1) * ramp(V[:, 1], q[0][1] + 0.01, q[1][1] - 0.01) * ramp(V[:, 2], q[1][2] - 0.60, q[1][2] - 0.30)
    W *= (1 - own)[:, None]
    give(own, q, "hood")
    base = base * (1 - own)[:, None]
    skirt = ramp(TOP + 0.03 - V[:, 2], 0, 0.17) * ramp(base.sum(1), 0.2, 0.8)
    a = np.arctan2(V[:, 0], -(V[:, 1] - 0.03))
    th = (np.arange(ROUND) + 0.5) * 2 * np.pi / ROUND
    d = np.abs((a[:, None] - th + np.pi) % (2 * np.pi) - np.pi)
    d = d + np.where((np.sin(th) * V[:, :1] < 0) & (np.cos(th) > 0.5) & (np.abs(V[:, :1]) > 0.004), 0.9, 0)       # not across the front, which is open
    k = np.argsort(d, 1)[:, :2]
    d0, d1 = np.take_along_axis(d, k, 1).T
    s = np.clip(0.5 + 0.9 * (d1 - d0) / np.maximum(d0 + d1, 1e-6), 0, 1)
    W *= (1 - skirt)[:, None]
    for j in range(ROUND):
        give(skirt, by[f"skirt {j + 1}"], f"skirt {j + 1}", np.where(k[:, 0] == j, s, 0) + np.where(k[:, 1] == j, 1 - s, 0))
    return W / W.sum(1, keepdims=True)


# ---------------------------------------------------------------------------------------------------------------- the paint on its bones

class Bare:
    """The skeleton thinned to what the game draws, and its pictures; one of them is the light of its heart on it."""

    def __init__(self, shape, rig, step=0.0025, size=2048):
        self.s, self.rig = shape, rig
        self.field = Field((-1.00, -0.16, 0.86), (1.00, 0.17, 1.90), step, 0.02).fill(shape, 5, 0.004)
        # each part for itself, in as many triangles as it is worth: a rib is a thread that thins to nothing beside a skull
        V, F, at = [], [], 0
        hand = lambda side: lambda n: n.startswith(side + "Hand")
        arm = lambda side: lambda n: n in (side + "Arm", side + "ForeArm")
        rest = lambda n: n not in ("Head", "Hips") and "Hand" not in n and not n.endswith("Arm")
        for which, lo, hi, faces in ((lambda n: n == "Head", HEAD - [0.10, 0.13, 0.17], HEAD + [0.10, 0.14, 0.13], 3000),
                                     (hand("Left"), (0.66, -0.13, 1.40), (0.96, 0.10, 1.50), 1500), (hand("Right"), (-0.96, -0.13, 1.40), (-0.66, 0.10, 1.50), 1500),
                                     (arm("Left"), (0.16, -0.06, 1.42), (0.73, 0.08, 1.53), 420), (arm("Right"), (-0.73, -0.06, 1.42), (-0.16, 0.08, 1.53), 420),
                                     (lambda n: n == "Hips", (-0.16, -0.10, 0.86), (0.16, 0.13, 1.18), 1500), (rest, (-0.24, -0.14, 1.04), (0.24, 0.16, 1.70), 4700)):
            X, G = Field(lo, hi, 0.0022, 0.02).fill(shape.only(which), 4, 0.004).mesh(0.0002)
            X, G = kit.thin(X, G, faces)
            V.append(X)
            F.append(np.array([t for t in G if len(t) == 3]) + at)
            at += len(X)
        V, F = np.concatenate(V), np.concatenate(F)
        kit.log("bones in", len(F), "triangles")
        self.V, self.F = V, F
        names, who = shape.owners(V)
        self.W = np.zeros((len(V), len(rig.names)))
        self.W[np.arange(len(V)), [rig.index[MIX + names[i]] for i in who]] = 1
        self.jaw(rig, V)
        head, hand = np.linalg.norm(V - HEAD, axis=1) < 0.17, np.abs(V[:, 0]) > 0.69
        self.uv = flesh.unwrap(*flesh.apart(V, F, np.where(head[F].all(1), 1.55, np.where(hand[F].all(1), 1.2, 1.0))), 0.0025, 62)
        self.N = flesh.ways(V, F)
        kit.log("unwrapped")
        self.paint(size)

    def jaw(self, rig, V):
        q = (V - HEAD) * 100 / [0.97, 1.02, 1.07]
        r = q - [0, 1.4, -2.2]
        c, s = math.cos(GAPE), math.sin(GAPE)
        r = np.stack([r[:, 0], r[:, 1] * c + r[:, 2] * s, r[:, 2] * c - r[:, 1] * s], 1) + [0, 1.4, -2.2]
        head = self.W[:, rig.index[MIX + "Head"]]
        side = np.abs(q[:, 0]) > 4.4                                                                     # its two ends stand beside the skull
        jaw = head * np.where(side & (r[:, 1] > -2.6) & (r[:, 1] < 3.0), np.clip((-2.9 - r[:, 2]) / 0.8, 0, 1), np.clip((-6.95 - r[:, 2]) / 0.15, 0, 1))
        self.W[:, rig.index[MIX + "Head"]] -= jaw
        self.W[:, rig.index["jaw"]] += jaw

    def paint(self, size):
        f, V, F = self.field, self.V, self.F
        sheet = flesh.Sheet(self.uv, size)
        kit.log(f"bones' sheet: {sheet.full:.0%} used")
        P, N = sheet.of(V, F), flesh.unit_rows(sheet.of(self.N, F))
        X = f.onto(P, N, 6, 0.006)
        X = np.where(np.linalg.norm(X - P, axis=1, keepdims=True) < 0.008, X, P)
        M = f.way(X, f.step)
        lost = (M * N).sum(1) < 0.15
        M[lost] = N[lost]
        crack = lambda Q: np.abs(noise(Q, 88.0, 3, 79))
        fine = lambda Q: 0.00022 * noise(Q, 480.0, 2, 78) + 0.00050 * noise(Q, 110.0, 2, 77) - 0.00080 * np.clip(1 - crack(Q) / 0.05, 0, 1) - 0.0014 * np.clip(noise(Q, 170.0, 2, 76) - 0.55, 0, 1)
        t = flesh.unit_rows(np.cross(M, np.where(np.abs(M[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
        b, h = np.cross(M, t), 0.00045
        d0, d1, d2 = (fine(X + o) for o in (0 * t, t * h, b * h))
        way = flesh.unit_rows(M - t * ((d1 - d0) / h)[:, None] - b * ((d2 - d0) / h)[:, None])
        along, across = flesh.axes(V, F, self.uv)
        normal = flesh.bumps(N, way, along[sheet.tri], across[sheet.tri])
        sky = flesh.open_sky(f, X, M, 0.016, 5)
        kit.log("open to the sky")
        big, mid, small = noise(X, 6.0, 3, 81), noise(X, 26.0, 3, 82), noise(X, 150.0, 2, 83)
        col = mix(ramp(big, -0.4, 0.5), srgb(196, 192, 172), srgb(158, 160, 146)) * (1 + 0.12 * small + 0.08 * mid)[:, None]
        col = mix(ramp(mid + 0.4 * big, 0.2, 0.8) * 0.45, col, srgb(112, 104, 84))
        col = mix(np.clip(1 - crack(X) / 0.05, 0, 1) * 0.6, col, srgb(58, 52, 44))
        col = mix(ramp(1 - sky, 0.18, 0.80) * 0.85, col, srgb(34, 34, 32))
        rough = np.clip(0.62 + 0.10 * small + 0.08 * mid + 0.15 * ramp(1 - sky, 0.2, 0.8), 0.3, 1)
        # the light where its heart was, and a little of it in its skull
        glow = np.zeros(len(X))
        for at, soft, strong in ((HEART, 0.055, 1.0), (HEAD + [0, -0.020, -0.004], 0.026, 0.75), (HEAD + [0, -0.030, -0.085], 0.022, 0.45)):
            r = at - X
            d = np.linalg.norm(r, axis=1)
            glow += strong * np.clip((r * M).sum(1) / (d + 1e-6) + 0.12, 0, 1) / (1 + (d / soft) ** 2.2)
        glow *= 1 - 0.35 * np.clip(noise(X, 60.0, 2, 84), 0, 1)
        self.pictures = {"colour": sheet.picture(np.clip(col, 0, 1)), "normal": sheet.picture(normal), "rough": sheet.picture(np.stack([0 * rough, rough, 0 * rough], 1)),
                         "glow": sheet.picture(np.clip(glow, 0, 1)[:, None] * [0.55, 0.85, 1.0])}
        kit.log("bones painted")


# ---------------------------------------------------------------------------------------------------------------- all of it

def eyes():
    """Two points of light in its sockets."""
    P, F = kit.lathe([(0.0001, -0.0066), (0.0047, -0.0047), (0.0066, 0), (0.0047, 0.0047), (0.0001, 0.0066)], 10)
    F = [t for f in F for t in (((f[0], f[1], f[2]),) if len(f) == 3 else ((f[0], f[1], f[2]), (f[0], f[2], f[3])))]
    V = np.concatenate([P + HEAD + [s * 0.0295, -0.0500, -0.0056] for s in (-1, 1)])
    return V, np.concatenate([np.array(F), np.array(F) + len(P)])


def make(folder, draft=False, hung=False):
    kit.fresh()
    os.makedirs(folder, exist_ok=True)
    size = 1024 if draft else 2048
    b, skin, weights, solid = risen.dead()
    rig, goes = risen.frame()
    kept = os.path.join(folder, "wraith_hung.pkl")
    if hung:
        with open(kept, "rb") as f:
            hung = pickle.load(f)
    shroud = Shroud(b, skin, weights, solid, rig, goes, 1.3 if draft else 1.0, hung or None)
    if not hung:
        with open(kept, "wb") as f:
            pickle.dump([{k: v for k, v in g.items() if k != "left"} for g in shroud.all[:2]], f)
    shroud.paint(size)
    bare = Bare(Bones(b), rig, 0.003 if draft else 0.0025, size)
    for k, o in (("bones", bare), ("shroud", shroud)):
        for n, a in o.pictures.items():
            risen.save(folder, f"wraith_{k}_{n}", a, {"colour": 91, "normal": 92, "rough": 90, "glow": 88}[n], n in ("colour", "glow"))
    i, uv, F = flesh.corners(bare.V, bare.F, bare.uv, bare.N)
    parts = [("Bones", "bones", bare.V[i], bare.N[i], uv, F, bare.W[i])]
    i, uv, F = flesh.corners(shroud.V, shroud.F, shroud.uv, shroud.N)
    parts.append(("Shroud", "shroud", shroud.V[i], shroud.N[i], uv, F, shroud.W[i]))
    V, F = eyes()
    head = np.zeros((len(V), len(rig.names)))
    head[:, rig.index[MIX + "Head"]] = 1
    parts.append(("Eyes", "eyes", V, flesh.ways(V, F), np.zeros((len(V), 2)), F, head))
    with open(os.path.join(folder, "wraith.pkl"), "wb") as f:
        pickle.dump((parts, chains(shroud)), f)
    write(folder)


def write(folder):
    """wraith.glb out of what make() left."""
    with open(os.path.join(folder, "wraith.pkl"), "rb") as f:
        parts, hangs = pickle.load(f)
    rig, _ = rigged(hangs)
    f = glb.File(rig)
    sheet = lambda k, *of: [os.path.join(folder, f"wraith_{k}_{n}.jpg") for n in of]
    of = {"bones": f.material("wraith bones", *sheet("bones", "colour", "normal", "rough", "glow"), shine=(1, 1, 1), strength=6.0),
          "shroud": f.material("wraith shroud", *sheet("shroud", "colour", "normal", "rough")),
          "eyes": f.material("wraith eyes", tint=(0.01, 0.02, 0.03), shine=(0.55, 0.88, 1.0), strength=18.0)}
    for name, m, V, N, uv, F, W in parts:
        W = np.concatenate([W, np.zeros((len(W), len(rig.names) - W.shape[1]))], 1)
        f.part(name, glb.y_up(V), glb.y_up(N), uv, F, carried(rig, hangs, V, W) if name == "Shroud" else W, of[m])
    size = f.write(os.path.join(folder, "wraith.glb"))
    kit.log("wraith.glb", size // 1024, "KB", {p[0]: len(p[5]) for p in parts}, len(rig.names), "bones")


if __name__ == "__main__":
    (write if "again" in sys.argv[2:] else lambda d: make(d, "draft" in sys.argv[2:], "hung" in sys.argv[2:]))(sys.argv[1])
