"""The risen: the zombie one fights, for the game. Sculpted over the arcade's own body and carried by its bones, in what is left of
what it was buried in.

  risen.py <folder> [draft]     risen.glb (body, clothes, hair, their pictures, its movements); draft: coarser, in half the time
  risen.py <folder> moves       only its movements anew

Its body has dried onto its bones: ribs, spine, tendons, a hole in its side with the ribs standing in it, one forearm bare to its two
bones. No blood anywhere: what is under the skin is dust and dark.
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
import moves
from moves import RATE
from bodies import MIX, Body, weld
from flesh import Field, Solid, Work, ball, bar
from kit import cut, d_ball, d_limb, join, noise, unit
from monsters import dead_head, dried

LEGS, ARMS, HANDS = 1.07, 1.12, 1.20                            # how much longer than the arcade's its limbs are, how much larger its hands
UP = 0.916 * (LEGS - 1)                                         # so much higher is all that is over its hips


def grown(P):
    """Where a point of the arcade's body is on this one: longer legs, wider shoulders, longer arms, larger hands."""
    P = np.array(P, float)
    x, s = np.abs(P[..., 0]), np.sign(P[..., 0])
    z = P[..., 2]
    P[..., 2] = np.where((z < 0.916) & (x < 0.3), 0.916 + (z - 0.916) * LEGS, z) + UP
    out = x + 0.016 * np.clip((x - 0.08) / 0.09, 0, 1) + (ARMS - 1) * np.maximum(x - 0.188, 0) + (HANDS - ARMS) * np.maximum(x - 0.632, 0)
    k = 1 + (HANDS - 1) * np.clip((x - 0.612) / 0.035, 0, 1)
    P[..., 1] = 0.010 + (P[..., 1] - 0.010) * k
    P[..., 2] = np.where(x > 0.6, 1.403 + UP + (P[..., 2] - 1.403 - UP) * k, P[..., 2])
    P[..., 0] = s * out
    return P


HEAD = np.array([0, 0.004, 1.668 + UP])                         # the middle of its head, standing
BARE = -1                                                       # the side whose forearm is bones
HOLE = ((0.0, -0.17, 1.08 + UP), (0.18, 0.0, 1.30 + UP))        # the box its fallen-in side is in


class Sculpt(Work):
    """The body as one distance function, in metres, standing with its arms out: x to its left, -y ahead, z up."""

    def __init__(self, which="masculine"):
        self.b = b = dried(Body(which, ("Body",)), 0.62)
        V, F, UV, W, _ = b.parts["Body"]
        X, F, _, kept = weld(V, F, UV)
        X, b.head, b.tail = grown(X), grown(b.head), grown(b.tail)
        self.skin, self.weights = X, W[kept]
        P, N = flesh.smooth_body(X, F, 2)
        k = (P[:, 2] < 1.53 + UP) | (np.abs(P[:, 0]) > 0.15)                                       # its own head comes from dead_head()
        body = Solid(P[k], N[k])

        def lumpy(P):                                                                                # skin that has dried hangs in folds and hollows
            d = body(P)
            i = np.nonzero(np.abs(d) < 0.03)[0]
            if len(i):
                q = P[i]
                d[i] += 0.0032 * noise(q, 13.0, 2, 51) + 0.0016 * noise(q * [1.0, 1.0, 0.45], 42.0, 2, 52) + 0.0030 * np.clip((np.abs(q[:, 0]) - 0.80) / 0.03, 0, 1)
            return np.where(np.abs(P[:, 0]) < 0.15, np.maximum(d, P[:, 2] - 1.55 - UP), d)
        super().__init__(lumpy)
        self.at = lambda n: b.head[b.at[MIX + n]]
        rough = Field((-0.96, -0.17, -0.01), (0.96, 0.19, 1.62), 0.008, 0.05).fill(self.base, 5, 0.02)
        self.caves()
        self.ribs = self.cage(rough)
        self.spine = rough.onto(np.stack([0 * np.arange(17), np.full(17, 0.14), UP + 0.985 + 0.0285 * np.arange(17)], 1), np.tile([0, 1.0, 0], (17, 1)), 10, 0.05) - [0, 0.004, 0]
        for q, r in self.ribs:
            self.rib(q, r + 0.0006, 0.0065)
        limb = lambda a, b, r, r2=None, k=0.012, more=0.04: self.on(bar(np.asarray(a, float), np.asarray(b, float), r, r2), (a, b), k, more)
        up = lambda a, b, *how: limb(np.add(a, (0, 0, UP)), np.add(b, (0, 0, UP)), *how)
        up((0, -0.076, 1.392), (0, -0.090, 1.262), 0.0105, 0.0080, 0.010)                           # breastbone
        for q in self.spine:
            self.on(ball(q, (0.0095, 0.0115, 0.0085)), q, 0.012, 0.04)
        self.rng = np.random.default_rng(6)
        for s, side in ((1, "Left"), (-1, "Right")):
            self.trunk(up, s)
            self.arm(limb, s, side)
            self.leg(limb, s, side)
            j = [self.at(side + n) for n in ("Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot")]
            self.strings(rough, j[0] + [s * 0.02, 0.02, -0.004], j[1] + [-s * 0.012, 0.022, -0.002], 11, 0.0056)
            if s != BARE:
                self.strings(rough, j[1] + [s * 0.02, 0.020, 0], j[2] + [-s * 0.01, 0.012, 0], 9, 0.0042)
            self.strings(rough, j[3] + [0, 0.010, -0.12], j[4] + [0, 0.004, 0.04], 11, 0.0080)
            self.strings(rough, j[4] + [0, 0.015, -0.04], j[5] + [0, 0.02, 0.05], 9, 0.0060)
            u = np.array([0, 0, UP])
            self.sheet(rough, (u + (s * 0.020, -0.08, 1.400), u + (s * 0.030, -0.09, 1.300)), (u + (s * 0.190, -0.02, 1.400), u + (s * 0.165, -0.03, 1.360)), 7, 0.0060, (0, -1, 0))       # breast
            self.sheet(rough, (u + (s * 0.110, -0.03, 1.455), u + (s * 0.100, 0.06, 1.450)), (j[0] + [s * 0.115, -0.010, 0], j[0] + [s * 0.110, 0.045, 0]), 7, 0.0068, (0, 0, 1))            # shoulder
            self.sheet(rough, (u + (s * 0.014, 0.10, 1.50), u + (s * 0.012, 0.12, 1.300)), (u + (s * 0.150, 0.06, 1.450), u + (s * 0.080, 0.11, 1.380)), 6, 0.0062, (0, 1, 0))               # nape and back
            self.sheet(rough, (u + (s * 0.018, -0.08, 1.180), u + (s * 0.055, -0.07, 1.140)), (u + (s * 0.018, -0.08, 0.960), u + (s * 0.050, -0.07, 0.960)), 3, 0.0058, (0, -1, 0))        # belly
        up((0, 0.010, 1.47), (0, 0.004, 1.60), 0.040, 0.036, 0.020, 0.07)                            # the neck, up into the head
        self.on(ball((0, -0.043, 1.512 + UP), (0.013, 0.014, 0.016)), (0, -0.043, 1.512 + UP), 0.012)
        self.on(self.head, (HEAD - [0.10, 0.12, 0.15], HEAD + [0.10, 0.13, 0.12]), 0.012, 0.015)
        # what has gone, and the bones that stand there
        self.on(self.hole, HOLE, 0.003, 0.0, cut)
        e, h = self.at(("Left" if BARE > 0 else "Right") + "ForeArm"), self.at(("Left" if BARE > 0 else "Right") + "Hand")
        self.lower = (e, h - e)
        self.on(self.stripped, (e, h), 0.002, 0.06, cut)
        self.on(self.forearm, (e, h), 0.0, 0.06)
        for q, r in self.ribs:
            if q[0, 0] > 0:
                self.rib(q, r, 0.0)

    def caves(self):
        """Where it has fallen in: the belly under the ribs, the flanks, the small of the back; and the pelvis stands out."""
        u = np.array([0, 0, UP])
        self.on(ball(u + (0, -0.150, 1.075), (0.105, 0.098, 0.092)), (u + (-0.12, -0.16, 0.97), u + (0.12, -0.04, 1.18)), 0.030, 0.04, cut)
        for s in (-1, 1):
            self.on(ball(u + (s * 0.170, 0.0, 1.085), (0.068, 0.11, 0.075)), (u + (s * 0.09, -0.12, 1.0), u + (s * 0.18, 0.12, 1.17)), 0.028, 0.04, cut)
            self.on(ball(u + (s * 0.075, 0.155, 0.925), (0.062, 0.062, 0.075)), (u + (s * 0.005, 0.07, 0.84), u + (s * 0.15, 0.18, 1.01)), 0.03, 0.04, cut)

    def strings(self, rough, a, b, n, r):
        """What is left of the muscles of a limb from a to b: strings under its skin, each from somewhere to somewhere along it."""
        w = unit(b - a)
        u = unit(np.cross(w, (0.0, 1.0, 0.01)))
        v = np.cross(w, u)
        for i in range(n):
            t0, t1 = self.rng.uniform(-0.05, 0.22), self.rng.uniform(0.72, 1.05)
            t = np.linspace(t0, t1, 9)
            th = 2 * math.pi * (i + self.rng.uniform(-0.3, 0.3)) / n + self.rng.uniform(-0.5, 0.5) * t
            out = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
            c = a + t[:, None] * (b - a)
            q = rough.onto(c + out * 0.045, out, 12, 0.012)
            q = q - out * r * 0.55
            R = r * (0.35 + 0.65 * np.sin(np.pi * np.clip((t - t0) / (t1 - t0), 0, 1)) ** 0.6) * self.rng.uniform(0.75, 1.2)
            self.string(q, R, 0.0055)

    def string(self, q, r, k):
        """One string through the points q, as thick at each as r says."""
        r = np.broadcast_to(r, len(q))
        self.on(flesh.line(np.asarray(q, float), r), q, k, 0.025)

    def sheet(self, rough, tops, ends, n, r, out):
        """Strings side by side from one line to another, lying on the body: a muscle that was flat."""
        for i in range(n):
            u = (i + self.rng.uniform(-0.25, 0.25)) / (n - 1)
            a, b = (np.asarray(e[0], float) + (np.asarray(e[1], float) - e[0]) * u for e in (tops, ends))
            t = np.linspace(0, 1, 10)[:, None]
            q = rough.onto(a + (b - a) * t + np.asarray(out) * 0.03, None, 10, 0.012)
            q -= rough.way(q, 0.012) * r * 0.6
            self.string(q, r * (0.4 + 0.6 * np.sin(np.pi * t[:, 0]) ** 0.7) * self.rng.uniform(0.8, 1.2), 0.006)

    def cage(self, rough):
        """The ribs as lines under its skin, from the spine round to the front: (points, how thick)."""
        out = []
        for s in (-1, 1):
            for k in range(10):
                t = np.linspace(0, 1 if k < 8 else 0.76 - 0.2 * (k - 8), 26)                               # (the last two end in the flank)
                a = np.pi * (1 - t * (0.94 if k < 7 else 0.86 - 0.10 * (k - 7)))
                z = UP + 1.428 - 0.0275 * k - (0.050 + 0.004 * k) * np.sin(np.clip(t / 0.80, 0, 1) * np.pi / 2) ** 1.5 + (0.012 + 0.006 * k) * np.clip((t - 0.72) / 0.28, 0, 1) ** 1.5
                wide = 0.105 + 0.040 * math.sin(min(1.0, (k + 1.5) / 7) * math.pi / 2)
                q = rough.onto(np.stack([s * np.sin(a) * wide, 0.012 - np.cos(a) * 0.095, z], 1), None, 8, 0.05)
                q -= rough.way(q, 0.012) * 0.0030
                q[:, 0] = np.where(np.abs(q[:, 0]) < 0.012, s * 0.012, q[:, 0])
                for _ in range(3):                                                               # its kinks taken out
                    q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
                out.append((q, 0.0048 * (1 - 0.018 * k)))
        return out

    def rib(self, q, r, k):
        self.string(q[::2], r, k)

    def trunk(self, limb, s):
        limb((s * 0.040, 0.062, 1.005), (s * 0.118, 0.012, 1.012), 0.012, 0.014, 0.022)               # the rim of the pelvis
        limb((s * 0.118, 0.012, 1.012), (s * 0.112, -0.052, 0.972), 0.014, 0.012, 0.020)
        limb((s * 0.016, -0.066, 1.424), (s * 0.090, -0.050, 1.438), 0.0075, 0.0070, 0.010)            # collarbones
        limb((s * 0.090, -0.050, 1.438), (s * 0.172, 0.006, 1.452), 0.0070, 0.0090, 0.010)
        limb((s * 0.054, 0.104, 1.415), (s * 0.150, 0.058, 1.447), 0.0070, 0.0085, 0.013)              # shoulder blades
        limb((s * 0.054, 0.104, 1.415), (s * 0.078, 0.112, 1.292), 0.0070, 0.0065, 0.014)
        limb((s * 0.050, -0.002, 1.600), (s * 0.016, -0.058, 1.432), 0.0068, 0.0060, 0.012)            # tendons of the neck
        limb((s * 0.030, 0.050, 1.590), (s * 0.052, 0.060, 1.440), 0.0090, 0.0090, 0.016)

    def arm(self, limb, s, side):
        e, h, bone = self.at(side + "ForeArm"), self.at(side + "Hand"), lambda n: self.at(side + "Hand" + n)
        self.on(ball(e + [0, 0.024, -0.004], (0.019, 0.017, 0.019)), e, 0.012, 0.06)                   # the elbow
        if s != BARE:                                                                                # the two bones under the skin, a tendon
            limb(e + [s * 0.02, 0.012, 0.018], h + [-s * 0.015, 0.012, 0.010], 0.0085, 0.0070, 0.012)
            limb(e + [s * 0.02, -0.004, -0.010], h + [-s * 0.02, -0.010, -0.002], 0.0080, 0.0075, 0.012)
            limb(e + [s * 0.05, 0.004, -0.016], h + [-s * 0.005, 0.0, -0.016], 0.0032, 0.0024, 0.007)
        self.on(ball(h + [-s * 0.012, 0.014, 0.014], (0.010, 0.009, 0.009)), h, 0.008, 0.04)
        for k, f in enumerate(("Index", "Middle", "Ring", "Pinky")):
            j = [bone(f"{f}{n}") for n in (1, 2, 3, 4)]
            limb(h + [s * 0.012, (k - 1.5) * 0.010, 0.013], j[0] + [0, 0, 0.0085], 0.0024, 0.0030, 0.007, 0.02)
            for n, r in ((0, 0.0100), (1, 0.0086), (2, 0.0076)):
                self.on(ball(j[n] + [0, 0, 0.0012], r), j[n], 0.006, 0.025)
            w = unit(j[3] - j[2])                                                                  # nails like claws
            self.on(flesh.line(np.array([j[3] - w * 0.010 + [0, 0, 0.003], j[3] + w * 0.012 + [0, 0, 0.002], j[3] + w * 0.028 + [0, 0, -0.007]]), np.array([0.0050, 0.0042, 0.0010])), (j[3] - w * 0.01, j[3] + w * 0.03), 0.0015, 0.02)
        j = [bone(f"Thumb{n}") for n in (2, 3, 4)]
        for n, r in ((0, 0.0110), (1, 0.0095)):
            self.on(ball(j[n] + [0, 0, 0.001], r), j[n], 0.006, 0.025)
        w = unit(j[2] - j[1])
        self.on(flesh.line(np.array([j[2] - w * 0.010 + [0, 0, 0.002], j[2] + w * 0.012, j[2] + w * 0.026 + [0, 0, -0.006]]), np.array([0.0056, 0.0046, 0.0011])), (j[2] - w * 0.01, j[2] + w * 0.03), 0.0015, 0.02)

    def leg(self, limb, s, side):
        k, a = self.at(side + "Leg"), self.at(side + "Foot")
        self.on(ball(k + [0, -0.044, 0.012], (0.024, 0.016, 0.028)), k + [0, -0.044, 0.012], 0.014, 0.06)          # the kneecap
        for u in (-1, 1):
            limb(k + [u * 0.030, -0.012, 0.030], k + [u * 0.022, -0.012, -0.045], 0.011, 0.008, 0.016, 0.05)
            self.on(ball(a + [u * 0.030, 0.010, 0.0], (0.012, 0.013, 0.015)), a + [u * 0.03, 0.01, 0], 0.010, 0.05)
        limb(k + [0, -0.034, -0.045], a + [s * -0.006, -0.016, 0.050], 0.0095, 0.0080, 0.014, 0.05)                 # the shin
        limb(k + [0, 0.052, -0.12], a + [0, 0.052, 0.020], 0.0120, 0.0062, 0.016, 0.05)                              # the string at its heel
        for u in range(5):                                                                                          # the bones of the foot
            x = (u - 2) * 0.0125
            limb(a + [x * 0.6, -0.055, -0.022], a + [x * 1.35, -0.128, -0.063], 0.0036, 0.0042, 0.007, 0.02)

    def hole(self, P):
        """Where its side has fallen in: a ragged place over the lower ribs on its left."""
        n = noise(P, 34.0, 3, 21) * 0.012 + noise(P, 11.0, 2, 22) * 0.016
        return join(d_ball(P, (0.098, -0.070, 1.200 + UP), (0.054, 0.062, 0.068)), d_ball(P, (0.055, -0.095, 1.140 + UP), (0.040, 0.050, 0.038)), 0.02) + n

    def along(self, P):
        """How far along the bare forearm (0 at the elbow, 1 at the wrist), and how far from its axis, ahead and up."""
        e, w = self.lower
        t = (P - e) @ w / (w @ w)
        return t, P - e - t[:, None] * w

    def stripped(self, P):
        """Where one forearm has no flesh left."""
        t, q = self.along(P)
        n = noise(P, 40.0, 3, 31) * 0.05 + 0.045 * np.sin(np.arctan2(q[:, 1], q[:, 2]) * 3)
        return np.maximum(0.20 + n - t, t - 0.80 - n * 0.8) * np.linalg.norm(self.lower[1])

    def forearm(self, P):
        """The two bones there, and one string of a tendon."""
        e, w = self.lower
        at = lambda t, y, z: e + t * w + (0, y, z)
        two = lambda q: join(d_limb(P, at(q[0][0], *q[0][1]), at(q[1][0], *q[1][1]), q[0][2], q[1][2]), d_limb(P, at(q[1][0], *q[1][1]), at(q[2][0], *q[2][1]), q[1][2], q[2][2]), 0.006)
        a = two(((0.03, (0.034, 0.006), 0.0112), (0.50, (0.040, 0.010), 0.0076), (0.98, (0.018, 0.008), 0.0092)))
        b = two(((0.05, (0.014, -0.008), 0.0090), (0.52, (-0.004, -0.007), 0.0074), (0.98, (-0.006, -0.003), 0.0112)))
        return np.minimum(np.minimum(a, b) + 0.0010 * noise(P, 60.0, 2, 33), d_limb(P, at(0.08, 0.016, -0.018), at(0.98, 0.002, -0.013), 0.0024, 0.0021))

    def head(self, P):
        """Skin dried onto a skull (monsters.dead_head), its jaw hanging (it has a bone of its own); one cheek has gone."""
        q = (P - HEAD) * 100
        d = join(dead_head(q), graves.teeth_shape(q, True, 0.42), 0.05)
        d = cut(d, d_ball(q, (4.6, -4.3, -5.0), (1.9, 2.5, 2.1)) + 0.55 * noise(q, 0.9, 3, 41), 0.25)
        return join(d, d_limb(q, (-5.9, -3.6, -2.2), (-4.7, -2.4, -8.4), 0.85, 0.75), 0.9) * 0.01


# ---------------------------------------------------------------------------------------------------------------- paint

def fine(P, far):
    """The finest shape of its skin, metres outward: folds that run round the limbs, leather, cracks and small holes. ``far``: 1 where
    there is skin, 0 where there is bone."""
    x = np.abs(P[:, 0])
    limb = np.clip((x - 0.21) / 0.05, 0, 1)
    leg = np.clip((0.90 - P[:, 2]) / 0.08, 0, 1) * (x < 0.3)
    q = P * np.stack([1 + 1.6 * limb - 0.6 * leg, np.ones(len(P)), 1 - 0.55 * limb * 0 + 0.9 * (1 - limb) * (1 - leg)], 1)
    wrinkle = noise(q + 0.006 * np.stack([noise(P, 30.0, 2, 71), noise(P, 30.0, 2, 72), noise(P, 30.0, 2, 73)], 1), 170.0, 2, 74)
    leather = noise(P, 620.0, 2, 75)
    crack = np.abs(noise(P, 74.0, 3, 76))
    pock = np.clip(noise(P, 120.0, 2, 77) - 0.45, 0, 1)
    skin = 0.00055 * wrinkle + 0.00022 * leather - 0.00085 * np.clip(1 - crack / 0.055, 0, 1) - 0.0022 * pock
    bone = 0.00018 * noise(P, 520.0, 2, 78) - 0.0005 * np.clip(1 - np.abs(noise(P * [1, 1, 1], 95.0, 2, 79)) / 0.05, 0, 1)
    return skin * far + bone * (1 - far)


def srgb(*c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ramp(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(t, a, b):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


class Skin:
    """The body thinned to what the game draws, its corners' bones, and its pictures."""

    def __init__(self, sculpt, rig, goes, step=0.0025, faces=11000, size=2048):
        self.s, self.rig = sculpt, rig
        f = self.field = Field((-1.00, -0.17, -0.01), (1.00, 0.19, 1.87), step, 0.02).fill(sculpt)
        kit.log("field")
        V, F = f.mesh()
        kit.log("skin of", len(F), "triangles")
        V, F = self.thin(V, F, faces)
        kit.log("thinned to", len(F))
        self.V, self.F = V, F
        self.W = self.bones(V, goes)
        # what the face and the hands show is seen from near: they get more of the picture
        head, hand = np.linalg.norm(V - HEAD, axis=1) < 0.16, np.abs(V[:, 0]) > 0.69
        big = np.where(head[F].all(1), 1.55, np.where(hand[F].all(1), 1.25, 1.0))
        uv = self.unwrap(V, F, big)
        n = flesh.ways(V, F)
        self.uv, self.N = uv, n
        kit.log("unwrapped")
        self.paint(uv, n, size)

    def thin(self, V, F, faces):
        """Fewer triangles, but not so few on the face and the hands."""
        bpy = kit.bpy
        me = bpy.data.meshes.new("thin")
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(len(F) * 3)
        me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        me.polygons.add(len(F))
        me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
        me.update(calc_edges=True)
        ob = bpy.data.objects.new("thin", me)
        bpy.context.scene.collection.objects.link(ob)
        g = ob.vertex_groups.new(name="keep")
        near = np.maximum(np.clip(1.5 - np.linalg.norm(V - HEAD, axis=1) / 0.14, 0, 1), np.clip((np.abs(V[:, 0]) - 0.68) / 0.04, 0, 1) * 0.8)
        for level in range(1, 11):
            i = np.nonzero(np.round(near * 10).astype(int) == level)[0]
            if len(i):
                g.add(i.tolist(), level / 10, "REPLACE")
        m = ob.modifiers.new("d", "DECIMATE")
        m.ratio = faces / len(F)
        m.vertex_group, m.vertex_group_factor, m.invert_vertex_group = "keep", 1.2, True
        out = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        X = np.empty(len(out.vertices) * 3)
        out.vertices.foreach_get("co", X)
        T = np.empty(len(out.loops), np.int32)
        out.loops.foreach_get("vertex_index", T)
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
        return X.reshape(-1, 3), T.reshape(-1, 3)

    def unwrap(self, V, F, big):
        X, G, at = [], np.zeros_like(F), 0
        for k in np.unique(big):                                                                    # each part for itself, so much larger
            i = np.nonzero(big == k)[0]
            used, inv = np.unique(F[i], return_inverse=True)
            X.append(V[used] * k + [0, 0, 3.0 * len(X)])
            G[i] = inv.reshape(-1, 3) + at
            at += len(used)
        return flesh.unwrap(np.concatenate(X), G, 0.0025, 62)

    def bones(self, V, goes):
        """Which bones carry each corner: those of the arcade's skin nearest to it; the jaw its own."""
        from scipy.spatial import cKDTree
        d, i = cKDTree(self.s.skin).query(V, 6)
        w = 1 / (d + 0.006) ** 2
        w /= w.sum(1, keepdims=True)
        full = np.einsum("ijk,ij->ik", self.s.weights[i], w)
        W = np.zeros((len(V), len(self.rig.names)))
        for k, n in enumerate(self.s.b.names):
            W[:, goes[n]] += full[:, k]
        at = self.rig.index
        # the head is one piece, but for the jaw; the bare forearm belongs to its bones
        q = (V - HEAD) * 100
        a, piv = 0.42, np.array([0, 1.4, -2.2])
        r = q - piv
        r = np.stack([r[:, 0], r[:, 1] * math.cos(a) + r[:, 2] * math.sin(a), r[:, 2] * math.cos(a) - r[:, 1] * math.sin(a)], 1) + piv
        up = ramp(V[:, 2], 1.555 + UP, 1.600 + UP) * (np.abs(V[:, 0]) < 0.12)
        W *= (1 - up)[:, None]
        jaw = np.clip((-4.6 - r[:, 2]) / 1.6, 0, 1) * np.clip((1.6 - q[:, 1]) / 1.8, 0, 1) * np.clip((13.5 + q[:, 2]) / 2.0, 0, 1) * up
        W[:, at[MIX + "Head"]] += up - jaw
        W[:, at["jaw"]] += jaw
        return W / W.sum(1, keepdims=True)

    def paint(self, uv, n, size):
        f, V, F = self.field, self.V, self.F
        sheet = self.sheet = flesh.Sheet(uv, size)
        kit.log(f"sheet: {sheet.full:.0%} used")
        P, N = sheet.of(V, F), flesh.unit_rows(sheet.of(n, F))
        X = f.onto(P, N, 8, 0.010)
        X = np.where(np.linalg.norm(X - P, axis=1, keepdims=True) < 0.012, X, P)
        M = f.way(X, f.step)
        lost = (M * N).sum(1) < 0.15                                                                   # looked through a thin part at its other side
        M[lost] = N[lost]
        kit.log("on the skin")
        bone = np.minimum(self.rib_near(X), self.s.forearm(X))
        skull = self.skull(X)
        far = ramp(np.minimum(bone, skull), 0.0004, 0.0016)
        # its finest shape, felt for a little to each side
        t = flesh.unit_rows(np.cross(M, np.where(np.abs(M[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
        b, h = np.cross(M, t), 0.00045
        d0, d1, d2 = (fine(X + o, far) for o in (0 * t, t * h, b * h))
        way = flesh.unit_rows(M - t * ((d1 - d0) / h)[:, None] - b * ((d2 - d0) / h)[:, None])
        kit.log("fine shape")
        along, across = flesh.axes(V, F, uv)
        normal = flesh.bumps(N, way, along[sheet.tri], across[sheet.tri])
        sky = flesh.open_sky(f, X, M, 0.018, 5)
        wide = Field(f.lo, f.lo + (f.n - 1) * f.step, 0.010, 0.09).fill(self.s, 4, 0.07)
        shut = flesh.open_sky(wide, X, M, 0.085, 5)
        kit.log("open to the sky")
        colour, rough = self.colours(X, M, far, bone, skull, sky, shut, d0)
        self.pictures = {"colour": sheet.picture(np.clip(colour, 0, 1)), "normal": sheet.picture(normal), "rough": sheet.picture(np.stack([0 * rough, rough, 0 * rough], 1))}

    def rib_near(self, X):
        d = np.full(len(X), 0.05)
        for q, r in self.s.ribs:
            if q[0, 0] > 0:
                i = flesh.box_of(X, q, more=0.02)
                if len(i):
                    d[i] = np.minimum(d[i], flesh.line(q[::2], np.full(len(q[::2]), r))(X[i]))
        i = np.nonzero(d < 0.02)[0]                                                                    # only those that stand free in the hole
        if len(i):
            d[i] = np.where(self.s.hole(X[i]) < 0.004, d[i], 0.05)
        return d

    def claw(self, X):
        """1 on its nails."""
        k = np.zeros(len(X))
        for side in ("Left", "Right"):
            for f, back in (("Index", 0.004), ("Middle", 0.004), ("Ring", 0.004), ("Pinky", 0.004), ("Thumb", 0.004)):
                a, b = self.s.at(f"{side}Hand{f}3"), self.s.at(f"{side}Hand{f}4")
                w = unit(b - a)
                r = X - b
                t = r @ w
                k = np.maximum(k, np.clip((t + back) / 0.004, 0, 1) * (np.linalg.norm(r - t[:, None] * w, axis=1) < 0.014) * (t < 0.05))
        return k

    def skull(self, X):
        """How far from the bare bone of the head: its teeth, and where skin has gone from the brow and the crown."""
        d = np.full(len(X), 0.05)
        i = flesh.box_of(X, HEAD - [0.1, 0.12, 0.14], HEAD + [0.1, 0.13, 0.12])
        q = (X[i] - HEAD) * 100
        teeth = graves.teeth_shape(q, True, 0.42) * 0.01
        gone = noise(q, 0.33, 3, 61) + 0.35 * np.clip((q[:, 2] - 4.0) / 6.0, 0, 1) - 0.62
        d[i] = np.minimum(np.where(teeth < 0.0009, 0.0, 0.05), np.where(gone > 0, 0.0, 0.004 * np.clip(-gone * 8, 0, 1)))
        return d

    def colours(self, X, M, far, bone, skull, sky, shut, deep):
        z, x = X[:, 2], np.abs(X[:, 0])
        big, mid, small = noise(X, 5.0, 3, 81), noise(X, 22.0, 3, 82), noise(X, 140.0, 2, 83)
        col = mix(ramp(big, -0.35, 0.45), srgb(168, 154, 122), srgb(140, 142, 114))                            # dried skin, here browner, there greener
        col = mix(ramp(mid + 0.4 * big, 0.10, 0.65) * 0.70, col, srgb(112, 92, 82))                             # livid blotches
        col = mix(ramp(-mid + 0.3 * small, 0.25, 0.7) * 0.6, col, srgb(190, 176, 142))                          # and paler ones where it is stretched
        col = mix(np.clip((x - 0.60) / 0.24, 0, 1) * 0.75, col, srgb(84, 70, 57) * (1 + 0.35 * small)[:, None])     # the hands it dug itself out with
        col = mix(np.clip((0.34 - z) / 0.32, 0, 1) * 0.70, col, srgb(84, 70, 56))
        col = col * (1 + 0.16 * small + 0.10 * mid)[:, None]
        ivory = mix(ramp(mid, -0.4, 0.5), srgb(206, 188, 150), srgb(164, 140, 104)) * (1 + 0.12 * small)[:, None]
        col = mix(1 - far, col, ivory)
        rim = np.exp(-((np.minimum(bone, skull) - 0.0026) / 0.0016) ** 2) * far                              # the torn rim of the skin round it
        col = mix(rim * 0.70, col, srgb(56, 42, 34))
        claw = self.claw(X)
        col = mix(claw * 0.9, col, srgb(34, 28, 24))
        # earth and dark in all that is deep, dust on what stands out and faces up
        col = mix(ramp(1 - sky, 0.22, 0.85) * 0.72, col, srgb(52, 40, 30))
        col = mix(ramp(1 - shut, 0.45, 1.0) * 0.70, col, srgb(24, 18, 15))
        col = mix(ramp(M[:, 2] + 0.5 * mid, 0.35, 1.1) * 0.30, col, srgb(150, 134, 108))
        col = mix(np.clip(-deep / 0.0014, 0, 1) * 0.45, col, srgb(62, 48, 38))
        inside = ramp(-self.s.hole(X), 0.002, 0.012) * far * (X[:, 0] > 0)
        col = mix(inside * 0.85, col, srgb(24, 17, 14))
        rough = 0.66 + 0.10 * small + 0.10 * mid - 0.14 * ramp(mid, 0.2, 0.7) + 0.16 * ramp(1 - sky, 0.2, 0.8)
        rough = np.where(claw > 0.5, 0.42, rough) * far + (0.58 + 0.08 * small) * (1 - far)
        return col, np.clip(rough, 0.25, 1)


# ---------------------------------------------------------------------------------------------------------------- what it wears

def stand(b, k):
    """The body a share k of the way from standing with its arms out to the pose it walks in."""
    b.rest()
    for n, x in (("Hips", 0.10), ("Spine", 0.14), ("Spine1", 0.12), ("Spine2", 0.08), ("Neck", -0.15)):
        b.turn(n, kit.rot(x * k, 0, 0))
    for side, s in (("Left", 1), ("Right", -1)):
        b.aim(side + "Arm", drape.toward((s, 0, 0), (s * 0.36, -0.46, -0.81), k))
        for n in ("ForeArm", "Hand"):
            b.aim(side + n, drape.toward((s, 0, 0), (s * 0.10, -0.90, -0.42), k))
        b.aim(side + "UpLeg", drape.toward((s * 0.02, 0, -1), (s * 0.07, -0.30 if s > 0 else 0.16, -1), k))
        b.aim(side + "Leg", drape.toward((0, 0.02, -1), (0, 0.12 if s > 0 else 0.36, -1), k))
    return b.world()


def torn(c, deep, seed, often=9.0):
    """How much further up a hem is torn away at the points c: mostly little, here and there a long slit."""
    a = np.arctan2(c[:, 0] - np.sign(c[:, 0]) * 0.0, -c[:, 1])
    n = noise(np.stack([np.cos(a) * often / 6.283, np.sin(a) * often / 6.283, 0 * a + seed], 1), 1.0, 3, seed)
    slit = np.clip(np.sin(a * often + 2.5 * n) - 0.72, 0, 1) / 0.28
    return deep * (0.30 * n + slit ** 0.7)


class Clothes:
    """Trousers, a shirt and a coat, each hung on the body as cloth, thinned, and painted on one picture."""

    def __init__(self, sculpt, rig, goes, size=2048, fine=1.0):
        self.s, self.rig = sculpt, rig
        near = Field((-1.0, -0.2, -0.01), (1.0, 0.22, 1.87), 0.008, 0.02).fill(sculpt)
        V, F = kit.thin(*near.mesh(), 12000)
        F = np.array(F)
        W = drape.weights(V, sculpt.skin, sculpt.weights)
        poses = [stand(sculpt.b, k) for k in np.linspace(0, 1, 7)[1:]]
        self.goes = goes
        body = (V, F, W)
        kit.log("the body to hang them on")
        legs = self.hang("Trousers", self.trousers, 0.010 * fine, body, poses, 3600, waist=0.985 + UP)
        over = (np.concatenate([V, legs["V"]]), np.concatenate([F, legs["F"] + len(V)]), np.concatenate([W, legs["W"]]))
        shirt = self.hang("Shirt", self.shirt, 0.010 * fine, over, poses, 4600)
        coat = self.hang("Coat", self.coat, 0.0125 * fine, over, poses, 5600, heavy=0.45, stiff=0.9, gap=0.007)
        self.all = [legs, shirt, coat]
        self.paint(size)

    def shell(self, away, lo, hi, step, more=None):
        d = lambda P: self.s.base(P) - away
        return Field(lo, hi, step, 0.05).fill((lambda P: join(d(P), more(P), 0.05)) if more else d, 4, 0.0)

    def trousers(self, step):
        """To the shin on one side, over the knee on the other; its thighs and seat worn through in places."""
        f = self.shell(0.022, (-0.32, -0.24, 0.10), (0.32, 0.26, 1.12), step)

        def keep(c):
            q = c - np.where(c[:, :1] > 0, 1, -1) * [0.078, 0, 0]
            hem = np.where(c[:, 0] > 0, 0.27, 0.46) + torn(q, 0.16, 5)
            hole = noise(c, 13.0, 3, 91) + 0.5 * noise(c, 34.0, 2, 92) > 1.02
            return (c[:, 2] < 1.02 + UP) & (c[:, 2] > hem) & ~(hole & (c[:, 2] < 0.95))
        return drape.cloth(f, keep)

    def shirt(self, step):
        """Open in front; one sleeve to below the elbow, the other torn off over it; gone where its side has fallen in."""
        f = self.shell(0.016, (-0.80, -0.24, 0.78), (0.80, 0.26, 1.64), step)

        def keep(c):
            x, z = np.abs(c[:, 0]), c[:, 2] - UP
            n = noise(c, 14.0, 3, 6) * 0.05
            cuff = np.where(c[:, 0] > 0, 0.60, 0.36) - np.clip(noise(c * [0.3, 1, 1], 26.0, 2, 8), 0, 1) * 0.13
            gap = 0.026 + 0.5 * np.abs(n) + 0.055 * np.clip((z - 1.36) / 0.12, 0, 1) + 0.075 * np.clip((1.17 - z) / 0.25, 0, 1)
            side = np.linalg.norm((c - [0.150, -0.045, 1.185 + UP]) / [0.075, 0.075, 0.095], axis=1) + 5.0 * n < 1
            hole = noise(c, 15.0, 3, 95) + 0.5 * noise(c, 40.0, 2, 96) > 1.05
            return (z > 0.84 + torn(c, 0.15, 11, 8.0)) & (z < 1.505) & (x < cuff) & ~((x < gap) & (c[:, 1] < 0.02)) & ~side & ~hole
        return drape.cloth(f, keep)

    def coat(self, step):
        """A mourner's long coat, its skirts in ribbons, one sleeve gone at the shoulder."""
        def skirts(P):
            z = P[:, 2] - UP
            k = np.clip((1.06 - z) / 0.62, 0, 1)
            a, b = 0.165 + 0.110 * k, 0.118 + 0.095 * k
            q = np.hypot(P[:, 0] / a, (P[:, 1] - 0.012 - 0.03 * k) / b)
            return np.maximum((q - 1) * np.minimum(a, b), z - 1.12)
        f = self.shell(0.027, (-0.86, -0.34, 0.36), (0.86, 0.38, 1.66), step, skirts)

        def keep(c):
            x, z = np.abs(c[:, 0]), c[:, 2] - UP
            n = noise(c, 12.0, 3, 16) * 0.05
            cuff = np.where(c[:, 0] > 0, 0.66, 0.225) - np.clip(noise(c * [0.3, 1, 1], 24.0, 2, 18), 0, 1) * 0.09
            gap = 0.050 + 0.4 * np.abs(n) + 0.045 * np.clip((z - 1.34) / 0.14, 0, 1) + 0.10 * np.clip((1.10 - z) / 0.5, 0, 1)
            slit = (x < 0.012 + 0.03 * np.clip((0.95 - z) / 0.4, 0, 1)) & (c[:, 1] > 0) & (z < 0.95)                   # the vent at its back
            hole = noise(c, 9.0, 3, 25) + 0.5 * noise(c, 30.0, 2, 26) > 1.06
            return (z > 0.44 + torn(c, 0.26, 21, 11.0)) & (z < 1.520) & (x < cuff) & ~((x < gap) & (c[:, 1] < 0.02)) & ~slit & ~hole
        return drape.cloth(f, keep)

    def hang(self, name, cut_, step, body, poses, faces, waist=None, **how):
        V, F = cut_(step)
        W = drape.weights(V, self.s.skin, self.s.weights)
        A = drape.neighbours(len(V), F)
        n = np.asarray(A.sum(1)).ravel()[:, None]
        for _ in range(12):                                                                             # cloth hangs between the bones rather than on one
            W = 0.5 * W + 0.5 * (A @ W) / n
        kit.log(name, "cut:", len(F), "triangles")
        X = drape.drape(V, F, W, body, poses, np.nonzero(V[:, 2] > waist)[0] if waist else None, **how)
        kit.log(name, "hung")
        for _ in range(1):
            X = X * 0.6 + 0.4 * (A @ X) / n
        L, G = kit.thin(X, F, faces)
        return {"name": name, "V": X, "F": F, "W": W, "N": flesh.ways(X, F), "low": L, "tri": np.array([t for t in G if len(t) == 3])}

    def paint(self, size):
        at, X, G, who = 0, [], [], []
        for k, g in enumerate(self.all):
            X.append(g["low"] + [2.5 * k, 0, 0])
            G.append(g["tri"] + at)
            who.append(np.full(len(g["tri"]), k))
            at += len(g["low"])
        self.V, self.F, self.who = np.concatenate([g["low"] for g in self.all]), np.concatenate(G), np.concatenate(who)
        self.uv = flesh.unwrap(np.concatenate(X), self.F, 0.002, 70)
        self.N, self.W = np.zeros_like(self.V), np.zeros((len(self.V), len(self.rig.names)))
        from scipy.spatial import cKDTree
        sheet = flesh.Sheet(self.uv, size)
        kit.log(f"clothes' sheet: {sheet.full:.0%} used")
        n = flesh.ways(self.V, self.F)
        P, N = sheet.of(self.V, self.F), flesh.unit_rows(sheet.of(n, self.F))
        M, fold, col, rough = np.array(N), np.zeros(len(P)), np.zeros((len(P), 3)), np.zeros(len(P))
        for k, g in enumerate(self.all):
            tree = cKDTree(g["V"])
            A = drape.neighbours(len(g["V"]), g["F"])
            m = np.asarray(A.sum(1)).ravel()[:, None]
            hollow = (((A @ g["V"]) / m - g["V"]) * g["N"]).sum(1)                                              # how deep in a fold each corner lies
            for _ in range(3):
                hollow = 0.5 * hollow + 0.5 * (A @ hollow) / m[:, 0]
            i = np.nonzero(self.who[sheet.tri] == k)[0]
            d, j = tree.query(P[i], 5, workers=-1)
            w = 1 / (d + 0.0025) ** 2
            w /= w.sum(1, keepdims=True)
            M[i] = flesh.unit_rows(np.einsum("ijk,ij->ik", g["N"][j], w))
            M[i] *= np.where((M[i] * N[i]).sum(1) < 0, -1, 1)[:, None]
            fold[i] = (hollow[j] * w).sum(1) / 0.0011
            col[i], rough[i] = self.stuff(g["name"], P[i], fold[i])
            # and the thin copy's corners
            c = np.unique(g["tri"]) + sum(len(h["low"]) for h in self.all[:k])
            d, j = tree.query(self.V[c], 4)
            w = 1 / (d + 0.003) ** 2
            full = np.einsum("ijk,ij->ik", g["W"][j], w / w.sum(1, keepdims=True))
            for b, name in enumerate(self.s.b.names):
                self.W[c, self.goes[name]] += full[:, b]
            q = flesh.unit_rows(np.einsum("ijk,ij->ik", g["N"][j], w))
            self.N[c] = q * np.where((q * n[c]).sum(1) < 0, -1, 1)[:, None]
        N = flesh.unit_rows(sheet.of(self.N, self.F))
        t = flesh.unit_rows(np.cross(M, np.where(np.abs(M[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
        b, h = np.cross(M, t), 0.0005
        d0, d1, d2 = (0.00030 * noise(P + o, 480.0, 2, 63) + 0.00070 * noise((P + o) * [1, 1, 0.35], 150.0, 2, 64) for o in (0 * t, t * h, b * h))
        way = flesh.unit_rows(M - t * ((d1 - d0) / h)[:, None] - b * ((d2 - d0) / h)[:, None])
        along, across = flesh.axes(self.V, self.F, self.uv)
        normal = flesh.bumps(N, way, along[sheet.tri], across[sheet.tri])
        self.pictures = {"colour": sheet.picture(np.clip(col, 0, 1)), "normal": sheet.picture(normal), "rough": sheet.picture(np.stack([0 * rough, rough, 0 * rough], 1))}
        kit.log("clothes painted")

    def stuff(self, name, P, fold):
        """The colour of a garment, and how rough it is."""
        big, mid, small = noise(P, 4.0, 3, 101), noise(P, 17.0, 3, 102), noise(P, 170.0, 2, 103)
        z = P[:, 2] - UP
        if name == "Shirt":                                                                                      # linen gone yellow
            col = mix(ramp(big, -0.4, 0.5), srgb(176, 162, 126), srgb(150, 138, 108))
            stain = ramp(mid + 0.6 * big, 0.30, 0.42) * (1 - 0.65 * ramp(mid + 0.6 * big, 0.46, 0.62))                  # with rims, as water leaves them
            col, hem, rough = mix(stain * 0.55, col, srgb(104, 84, 58)), 1.02, 0.86
        elif name == "Coat":                                                                                     # wool that was black
            col = mix(ramp(big, -0.4, 0.5), srgb(94, 86, 80), srgb(108, 100, 86))
            col, hem, rough = mix(ramp(mid, 0.25, 0.7) * 0.5, col, srgb(112, 114, 90)), 0.80, 0.93
        else:
            col = mix(ramp(big, -0.4, 0.5), srgb(110, 97, 80), srgb(92, 87, 78))
            col, hem, rough = mix(ramp(mid, 0.2, 0.7) * 0.4, col, srgb(126, 112, 88)), 0.62, 0.90
        col = col * (1 + 0.20 * small + 0.10 * mid)[:, None]
        col = mix(np.clip(-fold, 0, 1) * 0.28, col, col * 1.7 + 0.01)                                                # worn paler on its folds, dark in them
        col = mix(np.clip(fold, 0, 1) * 0.60, col, col * 0.30)
        earth = ramp(noise(P, 24.0, 3, 104) * 0.5 + (hem - z) / 0.34, 0.15, 0.75)                                      # the grave's earth, most of it at the hems
        earth = np.maximum(earth, ramp(noise(P, 8.0, 3, 105), 0.45, 0.85) * 0.75)
        col = mix(earth * 0.80, col, srgb(74, 58, 42) * (1 + 0.35 * small + 0.2 * mid)[:, None])
        return col, np.clip(rough + 0.05 * small + 0.04 * earth, 0.4, 1)


def hair(rng, picture):
    """Lank hair left at the back and the sides of its head: strips (points, texture places, triangles), and their picture."""
    from PIL import Image
    V, T, F = [], [], []
    for i in range(30):
        a = math.pi * (0.10 + 0.80 * (i + rng.uniform(-0.3, 0.3)) / 29) * 1.0 + math.pi * 0.0
        side = np.array([math.cos(a), math.sin(a), 0.0])                                                              # from its left ear round the back to the right
        top = HEAD + [side[0] * 0.052, 0.010 + side[1] * 0.070, 0.072 + rng.uniform(-0.020, 0.012)]
        out = HEAD + [side[0] * 0.078, 0.012 + side[1] * 0.092, 0.005]
        long = rng.uniform(0.10, 0.26)
        q = np.array([top, (top + out) / 2 + side * 0.014 + [0, 0, 0.012], out + side * 0.004, out + side * 0.006 + [rng.normal(0, 0.008), rng.normal(0, 0.006), -0.35 * long], out + side * 0.010 + [rng.normal(0, 0.016), rng.normal(0, 0.012), -long]])
        t = np.linspace(0, 1, 9)
        q = np.stack([np.interp(t, np.linspace(0, 1, 5), q[:, k]) for k in range(3)], 1)
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
        across = flesh.unit_rows(np.cross(np.gradient(q, axis=0), side) + 1e-9) * (rng.uniform(0.012, 0.021) * (1 - 0.35 * t))[:, None]
        n, u = len(V) and sum(len(v) for v in V), rng.integers(0, 4) / 4
        V.append(np.concatenate([q - across, q + across]))
        T.append(np.concatenate([np.stack([0 * t + u + 0.01, 1 - t], 1), np.stack([0 * t + u + 0.24, 1 - t], 1)]))
        F += [f for k in range(8) for f in ((n + k, n + k + 1, n + k + 10), (n + k, n + k + 10, n + k + 9))]
    w, h = 512, 512
    im = np.zeros((h, w, 4))
    y = np.linspace(0, 1, h)
    x = np.arange(w)[None]
    for c in range(4):
        for k in range(46):
            a, r = rng.uniform(0.10, 0.90), rng.uniform(0.25, 1.0)
            path = (c + a + 0.05 * np.sin(y * rng.uniform(3, 9) + rng.uniform(0, 6)) * y) * w / 4
            end = rng.uniform(0.45, 1.0) if k > 8 else 1.0
            on = np.clip(1.5 - np.abs(x - path[:, None]) / rng.uniform(0.7, 1.5), 0, 1) * (y < end)[:, None]
            col = np.array([0.50, 0.46, 0.38]) * r
            im[..., :3] = im[..., :3] * (1 - on[..., None]) + col * on[..., None]
            im[..., 3] = np.maximum(im[..., 3], on)
    solid = im[..., 3:] > 0.3
    im[..., :3] = np.where(solid, im[..., :3], [0.24, 0.22, 0.18])
    Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).save(picture)
    return np.concatenate(V), np.concatenate(T), np.array(F)


def eyes():
    """Two points of light deep in its sockets."""
    P, F = kit.lathe([(0.0001, -0.0062), (0.0044, -0.0044), (0.0062, 0), (0.0044, 0.0044), (0.0001, 0.0062)], 10)
    F = [t for f in F for t in (((f[0], f[1], f[2]),) if len(f) == 3 else ((f[0], f[1], f[2]), (f[0], f[2], f[3])))]
    V = np.concatenate([P + HEAD + [s * 0.0300, -0.0640, -0.0035] for s in (-1, 1)])
    return V, np.concatenate([np.array(F), np.array(F) + len(P)])


# ---------------------------------------------------------------------------------------------------------------- all of it

SKIP = ("hair", "tongue", "lip", "eye", "lid", "cheek", "nostril", "brow", "jig")                    # the arcade's small bones, for faces it has not


TAILS = [("back left", 0.105, 0.165), ("back right", -0.105, 0.165), ("side left", 0.215, 0.030), ("side right", -0.215, 0.030), ("front left", 0.125, -0.140), ("front right", -0.125, -0.140)]
LINKS, LINK = 3, 0.185                                                                                    # the skirts of its coat hang on so many bones each, so long
SKIRTS = 1.030 + UP                                                                                       # from here down


def bones():
    path = os.path.join(os.path.dirname(kit.HERE), "masculine_model_v2", "masculine_model_v2.glb")
    rig, goes = glb.Rig.of(path, lambda n: not n.startswith(SKIP) and not n.endswith("_End") and n[-1] != "4")
    rig.at = glb.y_up(grown(np.stack([rig.at[:, 0], -rig.at[:, 2], rig.at[:, 1]], 1)))
    for name, x, y in TAILS:
        up = MIX + "Hips"
        for k in range(LINKS):
            top = glb.y_up(np.array([x * (0.86 + 0.13 * k), y * (0.86 + 0.13 * k), SKIRTS - 0.02 - LINK * k]))
            rig.add(f"{name} {k + 1}", up, top, (0.0, -1, 0))
            up = f"{name} {k + 1}"
    rig.add("hair 1", MIX + "Head", glb.y_up(HEAD + [0, 0.085, 0.035]), (0.0, -1, 0))
    return rig, goes


def skirted(rig, V, W):
    """The same weights, with what is below the hips given over to the coat's own bones."""
    W = np.array(W)
    t = (SKIRTS - 0.02 - V[:, 2]) / LINK
    own = np.clip((t + 0.15) / 0.55, 0, 1)
    own = own * own * (3 - 2 * own)
    # which of them hang nearest, going round
    a = np.arctan2(V[:, 0], V[:, 1] - 0.01)
    at = np.array([math.atan2(x, y - 0.01) for _, x, y in TAILS])
    d = np.abs((a[:, None] - at + math.pi) % (2 * math.pi) - math.pi)
    side = np.sign(V[:, 0])[:, None] * np.sign([x for _, x, _ in TAILS]) < 0
    d = d + np.where(side & (np.abs(V[:, :1]) > 0.012), 0.9, 0)                                            # not across the vent, nor the open front
    k = np.argsort(d, 1)[:, :2]
    d0, d1 = np.take_along_axis(d, k, 1).T
    s = np.clip(0.5 + 0.9 * (d1 - d0) / np.maximum(d0 + d1, 1e-6), 0, 1)
    W *= (1 - own)[:, None]
    for j in range(LINKS):
        hat = np.clip(1 - np.abs(t - (j + 0.5)) / 1.0, 0, 1) if 0 < j < LINKS - 1 else np.clip(1.5 - t, 0, 1) if j == 0 else np.clip(t - (LINKS - 1.5), 0, 1)
        for i, share in ((k[:, 0], s), (k[:, 1], 1 - s)):
            for q in range(len(TAILS)):
                W[:, rig.index[f"{TAILS[q][0]} {j + 1}"]] += np.where(i == q, hat * own * share, 0)
    return W / W.sum(1, keepdims=True)


def movements(rig):
    """All it does that is not worked out in the game, by name. Three of its kind walk, hurry and run each in its own way (a: both arms
    out; b: bent low, one arm trailing; c: everything loose, its head too); every round of steps begins as the left foot comes down."""
    R = moves.Recorded(rig)
    stiff, hunch, limp = R.loop("105_05", 4.73, 1.77, 40), R.loop("132_35", 7.53, 1.20, 40), R.loop("091_24", 12.97, 1.73, 40)
    jog, lope, run, dash = R.loop("016_36", 0.60, 0.77, 40), R.loop("078_32", 0.47, 0.57, 40), R.loop("139_13", 9.90, 0.40, 40), R.loop("139_12", 2.80, 0.40, 40)
    t = np.linspace(0, 2 * math.pi, 41)                                                                  # once round, left foot to left foot
    both, left, right = [s + a for s in ("Left", "Right") for a in moves.ARM], ["Left" + a for a in moves.ARM], ["Right" + a for a in moves.ARM]
    out = {}

    def add(name, m, long=None):
        speed = m.speed
        m = m.grounded(0.85)
        m = m.at(np.linspace(0, len(m) - 1, round((long or 1) * RATE) + 1)) if long else m
        m.speed = speed
        out[name] = m
        return m

    def loll(m, x, y, z, sway):
        """Its head hangs over, and rolls with every step."""
        m.bend("Neck", 0.4 * x, 0.4 * y, 0.5 * z + sway * np.sin(t - 0.9)).bend("Head", 0.6 * x + 0.5 * sway * np.sin(2 * t), 0.6 * y, 0.5 * z + sway * np.sin(t - 1.4))
        return m

    def rolls(m, lean, by):
        """Leaning into it, its weight thrown from one foot to the other."""
        m.bend("Hips", 0.25 * lean, 0, 0.35 * by * np.sin(t)).bend("Spine", 0.35 * lean, 0.6 * by * np.sin(t - 0.4), 0.6 * by * np.sin(t - 0.3)).bend("Spine2", 0.4 * lean, 0, 0.4 * by * np.sin(t - 0.8))
        return m

    def stumps(m, leg, by):
        """One leg that does not bend as it should."""
        m.less([leg + "Leg", leg + "Foot"], by).less([leg + "UpLeg"], 0.35 * by)
        return m
    # both arms out
    m = hunch.copy().mix(stiff, both, 0.9).mix(stiff, ("Spine2", "Neck", "Head"), 0.6)
    m.speed = hunch.speed
    add("walk a", loll(rolls(stumps(m, "Right", 0.5), 6, 5), -4, 0, 10, 4), 1.20)
    m = jog.copy().mix(stiff, both, 0.92)
    m.speed = jog.speed
    m.bend("LeftArm", -26 + 7 * np.sin(2 * t), 0, 0).bend("RightArm", -12 + 9 * np.sin(2 * t - 0.7), 6 * np.sin(t), 0).bend("RightForeArm", 0, 14, 0)
    add("jog a", loll(rolls(stumps(m, "Right", 0.42), 16, 8), -16, 0, 12, 5), 0.77)
    m = run.copy().mix(stiff, both, 0.85)
    m.speed = run.speed
    m.bend("LeftArm", -44 + 8 * np.sin(2 * t), 0, 0).bend("RightArm", -30 + 10 * np.sin(2 * t - 0.7), 8 * np.sin(t), 0)
    add("run a", loll(rolls(m, 20, 7), -22, 0, 8, 4), 0.40)
    # bent low, one arm trailing
    m = limp.copy()
    m.speed = limp.speed
    add("walk b", loll(rolls(m, 8, 3), -10, 0, -14, 3), 1.73)
    m = lope.copy().mix(limp, left, 0.7).mix(stiff, right, 0.45)
    m.speed = lope.speed
    add("jog b", loll(rolls(stumps(m, "Left", 0.25), -4, 5), -14, 6, -16, 5), 0.57)
    m = dash.copy().mix(lope, moves.BACK, 0.8).mix(limp, left, 0.5).mix(stiff, right, 0.4)
    m.speed = dash.speed
    add("run b", loll(rolls(m, 4, 5), -16, 6, -10, 4), 0.40)
    # everything loose
    m = hunch.copy()
    m.speed = hunch.speed
    add("walk c", loll(rolls(m, 4, 5), 6, 8, 16, 6), 1.20)
    m = jog.copy().mix(hunch, both, 0.75)
    m.speed = jog.speed
    m.bend("LeftArm", -16 * np.sin(t - 0.6), 0, 5 + 5 * np.sin(2 * t)).bend("RightArm", 20 * np.sin(t - 0.6), 0, -5 - 5 * np.sin(2 * t)).bend("LeftForeArm", -10 - 12 * np.sin(t - 1.3), 0, 0).bend("RightForeArm", -10 + 14 * np.sin(t - 1.3), 0, 0)
    add("jog c", loll(rolls(stumps(m, "Left", 0.35), 13, 12), -4, -8, -18, 8), 0.77)
    m = run.copy().mix(hunch, both, 0.55)
    m.speed = run.speed
    m.bend("LeftArm", 14 - 16 * np.sin(t - 0.6), 0, 14).bend("RightArm", 14 + 16 * np.sin(t - 0.6), 0, -14)
    add("run c", loll(rolls(m, 19, 9), -18, -6, -14, 6), 0.40)

    def once(name, clip, a, b, facing, keys, still):
        """Something it does once: the clip from a to b at the pace of ``keys``; its hips' way counts for a share ``still`` less."""
        m = R.ahead(clip, a, b, facing).paced(*keys)
        m.H = (m.H - m.H[0] * [1, 0, 1]) * [1 - still, 1, 1 - still]
        out[name] = m
        return m
    # it stands and sways: there and back
    u = np.linspace(0, 2 * math.pi, 121)
    m = R.ahead("132_35", 1.3, 3.4)
    m = m.at((0.5 - 0.5 * np.cos(u)) * (len(m) - 1))
    m.bend("Hips", 0, 3 * np.sin(u), 2.5 * np.sin(u)).bend("Spine1", 5 + 3 * np.sin(2 * u), 0, 3 * np.sin(u - 0.8)).bend("Neck", 0, 0, 6 + 5 * np.sin(u - 1.2)).bend("Head", 4 * np.sin(2 * u - 1), 0, 6 + 5 * np.sin(u - 1.6))
    out["idle"] = m.grounded(0.85)
    # the blow falls 0.467 s after it begins, the stone flies after 0.667 s
    once("strike", "091_15", 19.75, 21.4, 0, [(0, 0.10), (0.25, 0.62), (0.467, 0.98), (0.62, 1.18), (0.95, 1.50)], 0.8)
    m = once("grab", "105_50", 1.9, 3.4, 0, [(0, 0.10), (0.24, 0.40), (0.467, 0.68), (0.65, 0.84), (1.0, 0.98)], 0.8)
    up = m.at([5])                                                                                       # (no deep bow: its knees and its back only half as far)
    m.mix(up, [s + b for s in ("Left", "Right") for b in ("UpLeg", "Leg", "Foot")] + ["Hips"], 0.66).mix(up, moves.BACK[:3], 0.45).bend("Head", -14)
    once("throw", "086_11", 30.2, 31.8, 0, [(0, 0.10), (0.45, 0.42), (0.667, 0.66), (0.80, 0.80), (1.10, 1.15)], 0.8)
    m = once("flown", "143_09", 2.45, 4.0, 0, [(0, 0.12), (0.45, 0.58), (0.80, 0.95), (1.10, 1.30)], 1.0).forward()                      # (whoever leapt back there turned round as they did)
    v = np.arange(len(m)) / RATE                                                                         # doubled over the hand that threw it
    by = np.interp(v, [0, 0.10, 0.34, 0.80], [0, 1, 0.75, 0])
    m.bend("Spine", 24 * by, 0, 0).bend("Spine2", 16 * by, 0, 0).bend("Neck", 10 * np.interp(v, [0, 0.12, 0.4, 0.9], [0, -1.5, 2, 0]))
    m.bend("LeftArm", -62 * by, -10 * by, 0).bend("RightArm", -54 * by, 14 * by, 0)
    for n in ("strike", "grab", "throw", "flown"):
        out[n].grounded(0.85)
    return out


def save(folder, name, a, quality, linear=False):
    from PIL import Image
    if linear:
        a = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.clip(a, 0, 1) ** (1 / 2.4) - 0.055)
    path = os.path.join(folder, name + ".jpg")
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, quality=quality, subsampling=0 if quality > 90 else 2)
    return path


def make(folder, draft=False):
    """Everything but how it moves: what takes long. Leaves the pictures and risen.pkl in ``folder``."""
    kit.fresh()
    os.makedirs(folder, exist_ok=True)
    size = 1024 if draft else 2048
    sculpt = Sculpt()
    rig, goes = bones()
    kit.log("sculpted")
    skin = Skin(sculpt, rig, goes, 0.004 if draft else 0.0025, 12500, size)
    clothes = Clothes(sculpt, rig, goes, size)
    # under the trousers there is nothing to see
    mid = skin.V[skin.F].mean(1)
    show = ~((mid[:, 2] > 0.62) & (mid[:, 2] < 0.955 + UP) & (np.abs(mid[:, 0]) < 0.3))
    for k, o in (("skin", skin), ("cloth", clothes)):
        for n, q in (("colour", 91), ("normal", 92), ("rough", 86)):
            save(folder, f"risen_{k}_{n}", o.pictures[n], q, n == "colour")
    i, uv, F = flesh.corners(skin.V, skin.F[show], skin.uv[show], skin.N)
    parts = [("Body", "skin", skin.V[i], skin.N[i], uv, F, skin.W[i])]
    for k, g in enumerate(clothes.all):
        t = clothes.who == k
        i, uv, F = flesh.corners(clothes.V, clothes.F[t], clothes.uv[t], clothes.N)
        parts.append((g["name"], "cloth", clothes.V[i], clothes.N[i], uv, F, clothes.W[i]))
    head = np.zeros((1, len(rig.names)))
    head[0, rig.index[MIX + "Head"]] = 1
    V, F = eyes()
    parts.append(("Eyes", "eyes", V, flesh.ways(V, F), np.zeros((len(V), 2)), F, np.repeat(head, len(V), 0)))
    V, T, F = hair(np.random.default_rng(12), os.path.join(folder, "risen_hair.png"))
    W = np.repeat(head, len(V), 0)
    loose = np.clip((HEAD[2] + 0.045 - V[:, 2]) / 0.14, 0, 1)
    W[:, rig.index[MIX + "Head"]], W[:, rig.index["hair 1"]] = 1 - loose, loose
    parts.append(("Hair", "hair", V, flesh.unit_rows(V - HEAD + [0, 0, 0.02]), T, F, W))
    with open(os.path.join(folder, "risen.pkl"), "wb") as f:
        pickle.dump(parts, f)
    write(folder)


def write(folder):
    """risen.glb out of what make() left."""
    with open(os.path.join(folder, "risen.pkl"), "rb") as f:
        parts = pickle.load(f)
    rig, _ = bones()
    f = glb.File(rig)
    sheet = lambda k: [os.path.join(folder, f"risen_{k}_{n}.jpg") for n in ("colour", "normal", "rough")]
    of = {"skin": f.material("risen", *sheet("skin")), "cloth": f.material("risen clothes", *sheet("cloth")), "eyes": f.material("risen eyes", tint=(0.02, 0.01, 0), shine=(1.0, 0.50, 0.10), strength=16.0),
          "hair": f.material("risen hair", os.path.join(folder, "risen_hair.png"), roughness=0.62, cutoff=0.42)}
    for name, m, V, N, uv, F, W in parts:
        f.part(name, glb.y_up(V), glb.y_up(N), uv, F, skirted(rig, V, W) if name == "Coat" else W, of[m])
    for name, m in movements(rig).items():
        f.movement(name, m.whole(), m.H)
    size = f.write(os.path.join(folder, "risen.glb"))
    kit.log("risen.glb", size // 1024, "KB", {p[0]: len(p[5]) for p in parts})


if __name__ == "__main__":
    (write if "moves" in sys.argv[2:] else lambda d: make(d, "draft" in sys.argv[2:]))(sys.argv[1])
