"""How the monsters move: recorded people (motion/cmu.npz) put onto the monsters' own bones, cut into steps that go round and round, and
bent into what a dead man makes of them.

A movement (Move) is every bone's turn against its parent, picture by picture, 30 a second, in the character's own axes (y up, looking
along +z, left at +x), counted from standing with the arms out; and how far its hips are from where they are then.
"""
import math
import os

import numpy as np

import kit                                                                                                  # noqa: F401  (bodies needs it first)
import glb
from bodies import between

MIX = "mixamorig:"
# (ours, theirs, theirs' next, ours' next): which recorded bone drives which of ours, and what points along it
LIMBS = [("Hips", "root", None, None), ("Spine", "lowerback", None, None), ("Spine1", "upperback", None, None), ("Spine2", "thorax", None, None), ("Neck", "lowerneck", None, None), ("Head", "head", None, None)]
for _s, _t in (("Left", "l"), ("Right", "r")):
    LIMBS += [(_s + "Shoulder", _t + "clavicle", None, None), (_s + "Arm", _t + "humerus", _t + "radius", _s + "ForeArm"), (_s + "ForeArm", _t + "radius", _t + "wrist", _s + "Hand"),
              (_s + "Hand", _t + "hand", _t + "fingers", _s + "HandMiddle1"), (_s + "UpLeg", _t + "femur", _t + "tibia", _s + "Leg"), (_s + "Leg", _t + "tibia", _t + "foot", _s + "Foot"),
              (_s + "Foot", _t + "foot", _t + "toes", _s + "ToeBase"), (_s + "ToeBase", _t + "toes", None, None)]
RATE = 30.0
ARM = ("Shoulder", "Arm", "ForeArm", "Hand")
BACK = ("Spine", "Spine1", "Spine2", "Neck", "Head")


def turn(x=0.0, y=0.0, z=0.0):
    """Degrees (each may be an array): over ahead (x), then round to its left (y), then over to its right (z)."""
    x, y, z = np.broadcast_arrays(*(np.radians(np.asarray(v, float)) for v in (x, y, z)))
    o, i = np.zeros_like(x), np.ones_like(x)
    m = lambda *r: np.stack([np.stack(q, -1) for q in r], -2)
    cx, sx, cy, sy, cz, sz = np.cos(x), np.sin(x), np.cos(y), np.sin(y), np.cos(z), np.sin(z)
    return m((cz, -sz, o), (sz, cz, o), (o, o, i)) @ m((cy, o, sy), (o, i, o), (-sy, o, cy)) @ m((i, o, o), (o, cx, -sx), (o, sx, cx))


def slerp(A, B, t):
    """From turns A to turns B by t (each may be an array)."""
    a, b = np.broadcast_arrays(glb.quat(A), glb.quat(B))
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    th = np.arccos(np.clip(np.abs(d), -1, 1))
    t = np.asarray(t, float)[..., None]
    s = np.sin(th)
    ka, kb = np.where(s < 1e-5, 1 - t, np.sin((1 - t) * th) / np.maximum(s, 1e-9)), np.where(s < 1e-5, t, np.sin(t * th) / np.maximum(s, 1e-9))
    q = a * ka + b * kb
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


T = lambda M: np.swapaxes(M, -1, -2)


class Move:
    def __init__(self, rig, L, H):
        self.rig, self.L, self.H = rig, L, H

    def copy(self):
        return Move(self.rig, self.L.copy(), self.H.copy())

    def __len__(self):
        return len(self.H)

    def whole(self):
        """Every bone's turn from rest, not against its parent."""
        D = np.array(self.L)
        for i, p in enumerate(self.rig.up):
            if p >= 0:
                D[:, i] = D[:, p] @ self.L[:, i]
        return D

    def places(self, D=None):
        D = self.whole() if D is None else D
        P = np.zeros((len(D), len(self.rig.names), 3))
        for i, p in enumerate(self.rig.up):
            P[:, i] = self.rig.at[i] + self.H if p < 0 else P[:, p] + np.einsum("fij,j->fi", D[:, p], self.rig.at[i] - self.rig.at[p])
        return P

    def of(self, bone):
        return self.rig.index[MIX + bone]

    def at(self, t):
        """The same at the pictures ``t`` (they need not be whole ones)."""
        t = np.clip(np.asarray(t, float), 0, len(self) - 1)
        i = np.minimum(t.astype(int), max(0, len(self) - 2))
        f, j = t - i, np.minimum(i + 1, len(self) - 1)
        return Move(self.rig, slerp(self.L[i], self.L[j], f[:, None]), self.H[i] + (self.H[j] - self.H[i]) * f[:, None])

    def paced(self, *keys):
        """Keys (second it shall be, second it is now) ...: faster here and slower there, at RATE pictures a second."""
        a, b = np.array(keys, float).T
        from scipy.interpolate import PchipInterpolator
        return self.at(PchipInterpolator(a, b)(np.arange(a[0], a[-1] + 1e-6, 1 / RATE)) * RATE)

    def bend(self, bone, x=0.0, y=0.0, z=0.0, own=False):
        """A bone, and all that hangs on it, so many degrees farther (a number, or one a picture): in the character's axes, or in its own."""
        R, i = turn(x, y, z), self.of(bone)
        if own:
            self.L[:, i] = self.L[:, i] @ R
        else:
            p = self.rig.up[i]
            D = self.whole()[:, p] if p >= 0 else np.eye(3)[None]
            self.L[:, i] = T(D) @ R @ D @ self.L[:, i]
        return self

    def forward(self):
        """Its hips look along +z all the while, however they turned as it was recorded."""
        P = self.places()
        l = P[:, self.of("LeftUpLeg")] - P[:, self.of("RightUpLeg")]
        self.L[:, 0] = turn(0, 90 - np.degrees(np.unwrap(np.arctan2(l[:, 0], l[:, 2]))), 0) @ self.L[:, 0]
        return self

    def mix(self, other, bones, by=1.0):
        """These bones by a share as ``other`` has them (as long as this one, or a single picture)."""
        for b in bones:
            i = self.of(b)
            self.L[:, i] = slerp(self.L[:, i], other.L[:, i], np.full(len(self), 1.0) * by)
        return self

    def less(self, bones, by):
        """These bones swing less: so much of the way to their own middle."""
        for b in bones:
            i = self.of(b)
            q = glb.quat(self.L[:, i])
            q = np.where((q @ q[0])[:, None] < 0, -q, q).mean(0)
            self.L[:, i] = slerp(self.L[:, i], glb.matrix(q / np.linalg.norm(q))[None], np.full(len(self), by))
        return self

    def later(self, bones, by):
        """These bones a share of a round later than the rest (of a movement that goes round and round)."""
        n = len(self) - 1
        m = self.at((np.arange(n + 1) - by * n) % n)
        for b in bones:
            self.L[:, self.of(b)] = m.L[:, self.of(b)]
        return self

    def grounded(self, by=1.0):
        """Up or down as a whole, so that its lowest foot is on the ground at every moment (by a share)."""
        P = self.places()
        low = np.min([P[:, self.of(s + b), 1] - self.rig.at[self.of(s + b), 1] for s in ("Left", "Right") for b in ("Foot", "ToeBase")], 0)
        self.H[:, 1] -= by * low
        return self


def pause(rig, n=1):
    return Move(rig, np.tile(np.eye(3), (n, len(rig.names), 1, 1)), np.zeros((n, 3)))


class Recorded:
    """The recorded clips, on one rig."""

    def __init__(self, rig, path=None):
        self.rig = rig
        f = self.f = np.load(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion", "cmu.npz"))
        self.names = {n: i for i, n in enumerate(f["names"])}
        at, rest = lambda n: rig.at[rig.index[MIX + n]], lambda n: f["rest"][self.names[n]]
        self.fit = {}
        for ours, theirs, their_next, our_next in LIMBS:
            self.fit[rig.index[MIX + ours]] = (self.names[theirs], np.eye(3) if their_next is None else between(at(our_next) - at(ours), rest(their_next) - rest(theirs)))
        leg = lambda p, a, b, c: np.linalg.norm(p(a) - p(b)) + np.linalg.norm(p(b) - p(c))
        self.scale = leg(at, "LeftUpLeg", "LeftLeg", "LeftFoot") / leg(rest, "lfemur", "ltibia", "lfoot")
        self.hips = at("Hips")[1]

    def clip(self, name, a=0.0, b=99.0):
        """A clip from a to b seconds, as it was recorded: wherever it went. Its hips as high as these legs carry them."""
        S, H = self.f[name], self.f[name + " hips"]
        S = np.concatenate([S, np.cross(S[..., 0], S[..., 1])[..., None]], -1).astype(float)
        n, c = len(S), float(self.f[name + " from"])
        t = np.arange(max(0, a - c), min(b - c, (n - 1) * 0.03) + 1e-6, 1 / RATE) / 0.03
        i = np.minimum(t.astype(int), n - 2)
        S = slerp(S[i], S[i + 1], (t - i)[:, None])
        H = (H[i] + (H[i + 1] - H[i]) * (t - i)[:, None]) * self.scale
        D = np.zeros((len(t), len(self.rig.names), 3, 3))
        for k, p in enumerate(self.rig.up):
            if k in self.fit:
                j, A = self.fit[k]
                D[:, k] = S[:, j] @ A
            else:
                D[:, k] = D[:, p] if p >= 0 else np.eye(3)
        L = np.array(D)
        for k, p in enumerate(self.rig.up):
            if p >= 0:
                L[:, k] = T(D[:, p]) @ D[:, k]
        return Move(self.rig, L, H - self.rig.at[self.rig.up.index(-1)] * [1, 0, 1] - [0, self.hips, 0])

    def ahead(self, name, a, b, facing=None):
        """A clip from a to b seconds, on the spot where it begins and looking along +z then (as its shoulders do, or ``facing`` degrees off)."""
        m = self.clip(name, a, b)
        P = m.places()[0]
        l = P[m.of("LeftArm")] - P[m.of("RightArm")]
        h = math.degrees(math.atan2(l[0], l[2])) - 90 + (facing or 0)
        return _round(m, np.full(len(m), -h), m.H[0] * [1, 0, 1])

    def loop(self, name, a, long, pictures=None):
        """One whole round of steps that begins at a and is ``long`` seconds: on the spot, looking along +z, its end leading into its beginning."""
        n = pictures or max(8, round(long * RATE))
        m = self.clip(name, a, a + long + 2 / RATE).at(np.linspace(0, long * RATE, n + 1))
        # which way it walks at its beginning and at its end: across half a round on either side
        c = float(self.f[name + " from"])
        w = self.clip(name, max(c, a - long / 2), a + 1.5 * long)
        k = int(round(min(a - c, long / 2) * RATE))
        go = lambda i, j: math.degrees(math.atan2(*(w.H[min(j, len(w) - 1)] - w.H[max(i, 0)])[[0, 2]]))
        r = int(round(long * RATE))
        h0, h1 = go(k - r // 2, k + r // 2), go(k + r // 2, k + r + r // 2)
        h1 = h0 + (h1 - h0 + 180) % 360 - 180
        t = np.linspace(0, 1, n + 1)
        far = np.linalg.norm((m.H[-1] - m.H[0])[[0, 2]])
        m = _round(m, -(h0 + (h1 - h0) * t), m.H[0] * [1, 0, 1], t[:, None] * (m.H[-1] - m.H[0]) * [1, 0, 1])
        m.H -= [m.H[:, 0].mean(), 0, m.H[:, 2].mean()]
        off = T(m.L[-1]) @ m.L[0]                                                                       # what is missing at the end, shared out along the way
        q = glb.quat(off)
        th = 2 * np.arccos(np.clip(np.abs(q[:, 3]), 0, 1))
        ax = q[:, :3] * np.where(q[:, 3:] < 0, -1, 1)
        ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
        for i, s in enumerate(t - 0.5):
            m.L[i] = m.L[i] @ np.array([glb.matrix([*(ax[b] * math.sin(th[b] * s / 2)), math.cos(th[b] * s / 2)]) for b in range(len(th))])
        m.L[-1] = m.L[0]
        m.H += (t - 0.5)[:, None] * (m.H[0] - m.H[-1])
        m.H[-1] = m.H[0]
        m.speed = far / long
        return m


def _round(m, degrees, middle, less=0.0):
    """All of it turned about the upright, picture by picture, and its path with it."""
    R = turn(0, degrees, 0)
    m.L[:, 0] = R @ m.L[:, 0]
    m.H = np.einsum("fij,fj->fi", R, m.H - middle - less)
    return m
