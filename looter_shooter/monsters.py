"""The looter-shooter's monsters: the mummy of the target picture, whole and ready to be posed.

  monsters.py [out.jpg]     the mummy from the front, from the side and close up, on plain ground

A mummy is one of the arcade's own bodies dried out: limbs shrunk onto their bones, a skull with skin left on it, and linen wound
round everything in strips that follow what is under them. Strips are wound on the standing body and take its bones along, so the
same model walks, claws and falls apart in the game. Loose ends hang from it.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graves
import kit
from bodies import MIX, Body, between
from kit import Piece, carve, cut, d_ball, d_limb, join, noise, rot, unit

DRY = {"Hips": 0.84, "Spine": 0.76, "Spine1": 0.82, "Spine2": 0.90, "Neck": 0.70, "Shoulder": 0.80, "Arm": 0.66, "ForeArm": 0.68, "HandThumb": 0.80, "HandIndex": 0.76, "HandMiddle": 0.76,
       "HandRing": 0.76, "HandPinky": 0.76, "Hand": 0.84, "UpLeg": 0.70, "Leg": 0.68, "Foot": 0.88, "ToeBase": 0.9}


def dried(body, how=1.0):
    """The body with its flesh gone (how much: 0..1): every point drawn toward the bones it hangs on. Changes it in place."""
    V, F, UV, W, m = body.parts["Body"]
    keep, at = np.ones(len(V)), np.zeros_like(V)
    k = np.zeros(len(V))
    for i, n in enumerate(body.names):
        w = W[:, i]
        if w.max() < 1e-4:
            continue
        f = 0.9
        short = n.replace(MIX, "").replace("Left", "").replace("Right", "")
        for name, v in DRY.items():
            if short.rstrip("1234") == name.rstrip("1234") or short == name:
                f = v
        a, b = body.head[i], body.tail[i]
        t = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        at += w[:, None] * (a + t[:, None] * (b - a))
        k += w * f
    X = at + (V - at) * (1 - how * (1 - k))[:, None]
    chest = np.exp(-((X[:, 2] - 1.28) / 0.10) ** 2) * (np.abs(X[:, 0]) < 0.17)
    ribs = np.maximum(0, np.sin((X[:, 2] + 0.45 * np.abs(X[:, 0])) * 2 * np.pi / 0.046)) * 0.006
    X[:, 1] -= np.sign(X[:, 1] - 0.01) * -chest * (ribs - 0.003)
    N = np.zeros_like(X)
    for f in F:
        N[list(f)] += np.cross(X[f[1]] - X[f[0]], X[f[2]] - X[f[0]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    for s in (-1, 1):                                                         # collarbones, shoulder ends, the ridge of the breastbone
        for a, b, r, up in (((s * 0.018, -0.060, 1.425), (s * 0.150, -0.020, 1.445), 0.013, 0.011), ((s * 0.150, -0.020, 1.445), (s * 0.185, 0.02, 1.442), 0.018, 0.008), ((0, -0.085, 1.39), (0, -0.10, 1.24), 0.014, 0.005)):
            X = X + N * (up * np.exp(-(np.maximum(d_limb(X, a, b, 0.0), 0) / r) ** 2))[:, None]
            a, b = np.array(a), np.array(b)
            X = X - N * (0.35 * up * np.exp(-(np.maximum(d_limb(X, a - [0, 0, 0.032], b - [0, 0, 0.032], 0.0), 0) / (1.4 * r)) ** 2))[:, None]
    body.parts["Body"] = (X, F, UV, W, m)
    return body


GAPE = 0.42                                                    # how far its jaw hangs, in radians


def dead_head(P):
    """A skull with skin dried onto it, in centimetres, without its teeth."""
    Q = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1)
    d = graves.skull_shape(P, True, False, GAPE)
    d = join(d, d_limb(Q, (6.4, -2.4, -2.0), (5.2, -0.8, -8.0), 0.55, 0.60), 0.9)                 # what is left of the cheeks
    for (y0, z0), (y1, z1), r in (((-6.6, -4.6), (-3.9, -10.0), 0.20), ((-5.6, -4.4), (-3.2, -9.6), 0.16), ((-4.6, -4.2), (-2.4, -9.0), 0.26)):
        d = join(d, d_limb(Q, (3.75, y0, z0), (3.45, y1, z1), r), 0.55)            # skin torn into strings at the corners of the mouth
    d = join(d, d_limb(Q, (0.4, -7.45, -5.55), (2.3, -6.3, -5.4), 0.26, 0.26), 0.25)               # lips drawn back from the teeth
    d = join(d, d_ball(Q, (7.0, 1.6, -0.6), (0.9, 1.7, 2.2)), 0.6)                               # an ear
    d = join(d, d_limb(Q, (0.0, -9.3, -1.2), (0.0, -8.7, 0.6), 0.36, 0.6), 0.5)                   # the ridge of the nose
    d = join(d, d_ball(Q, (0, 0.5, 3.6), (6.9, 8.6, 6.8)), 0.8)
    d = join(d, d_limb(Q, (0.6, -8.3, 1.9), (4.6, -7.0, 2.1), 0.9, 0.7), 0.8)                     # a heavier brow
    d = cut(d, d_ball(Q, (3.05, -8.6, -0.35), (1.95, 3.2, 1.55)), 0.35)                          # and deep eyes
    crease = noise(P * [1.0, 1.0, 1.7], 0.62, 4, 8)
    lines = np.sin(P[:, 2] * 5.2 + 1.8 * np.sin(P[:, 0] * 0.8) + 2.0 * noise(P, 0.3, 2, 2)) * np.clip((P[:, 2] - 2.0) / 1.5, 0, 1) * np.clip((-P[:, 1] - 3.0) / 3.0, 0, 1)
    return d - 0.14 + 0.13 * crease + 0.08 * noise(P, 2.0, 2, 4) + 0.055 * lines


class Limb:
    """How far a body's skin is from a line through it, all the way round: what strips are wound on."""

    def __init__(self, tree, a, b, front, ns=44, nt=48, reach=0.4, tight=(1.6, 2.2)):
        from scipy.ndimage import gaussian_filter
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.w = unit(self.b - self.a)
        self.u = unit(np.asarray(front, float) - self.w * (np.asarray(front, float) @ self.w))
        self.v = np.cross(self.w, self.u)
        r = np.full((ns, nt), np.nan)
        for i, s in enumerate(np.linspace(-0.02, 1.02, ns)):
            c = self.a + (self.b - self.a) * s
            for j in range(nt):
                t = 2 * np.pi * j / nt
                d = self.u * math.cos(t) + self.v * math.sin(t)
                hit = tree.ray_cast((c + d * reach).tolist(), (-d).tolist(), reach)
                if hit[0] is not None:
                    r[i, j] = reach - hit[3]
        for j in range(nt):                                                                        # what rays missed, from its neighbours
            ok = np.isfinite(r[:, j])
            r[:, j] = np.interp(np.arange(ns), np.nonzero(ok)[0], r[ok, j]) if ok.any() else np.nanmedian(r)
        soft = gaussian_filter(r, tight, mode=("nearest", "wrap"))
        self.r = np.maximum(gaussian_filter(np.maximum(r, soft), 0.7, mode=("nearest", "wrap")), soft)
        self.ns, self.nt = ns, nt

    def at(self, s, t, lift):
        i = np.clip((np.asarray(s) + 0.02) / 1.04 * (self.ns - 1), 0, self.ns - 1.001)
        j = np.mod(np.asarray(t) / (2 * np.pi) * self.nt, self.nt)
        i0, j0 = i.astype(int), j.astype(int) % self.nt
        fi, fj, j1 = i - i0, j - np.floor(j), (j0 + 1) % self.nt
        r = (self.r[i0, j0] * (1 - fi) + self.r[i0 + 1, j0] * fi) * (1 - fj) + (self.r[i0, j1] * (1 - fi) + self.r[i0 + 1, j1] * fi) * fj
        d = np.cos(t)[..., None] * self.u + np.sin(t)[..., None] * self.v
        return self.a + (self.b - self.a) * np.asarray(s)[..., None] + d * (r + lift)[..., None]


def strip(p, P, width_uv, mat=0, ragged=(False, False), seed=None):
    """A ribbon from a grid of points (along, across, 3); its ends torn if asked."""
    n, m = P.shape[:2]
    rng = p.rng
    lo, hi = np.zeros(m - 1, int), np.full(m - 1, n - 1)
    if ragged[0]:
        lo += rng.integers(0, max(2, n // 7), m - 1)
    if ragged[1]:
        hi -= rng.integers(0, max(2, n // 7), m - 1)
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, m // 2], axis=0), axis=1))])
    F, UV, E = [], [], []
    for i in range(n - 1):
        for j in range(m - 1):
            if lo[j] <= i < hi[j]:
                a, b, c, d = i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j
                F.append((a, b, c, d))
                x0, x1 = width_uv * j / (m - 1), width_uv * (j + 1) / (m - 1)
                UV.append([(x0, along[i]), (x1, along[i]), (x1, along[i + 1]), (x0, along[i + 1])])
                E.append(1.0 if j in (0, m - 2) else 0.0)
    return p.add(P.reshape(-1, 3), F, mat, UV=UV, edge=E, seed=seed, rim=np.tile(np.abs(np.linspace(-1, 1, m)), n))


def wind(p, limb, s0, s1, width, overlap=0.35, lift=0.003, slant=0.0, seed=0, turns=None, start=None, wobble=0.10, mat=0, across=4):
    """Winds a strip round a limb from s0 to s1 (0..1 along it), each turn lying partly on the last."""
    L = np.linalg.norm(limb.b - limb.a)
    n = turns if turns is not None else max(1.0, abs(s1 - s0) * L / (width * (1 - overlap)))
    steps = int(n * 18) + 2
    u = np.linspace(0, 1, steps)
    t = (p.rng.uniform(0, 6.283) if start is None else start) + u * n * 2 * np.pi
    a = p.rng.uniform(0, 6.283, 4)
    drift = wobble * width / L * (np.sin(t * 0.37 + a[0]) + 0.7 * np.sin(t * 0.81 + a[1]))
    s = s0 + (s1 - s0) * u + drift + slant * np.cos(t)
    w = width * (1 + 0.16 * np.sin(t * 0.53 + a[3])) / L
    c = np.linspace(-0.5, 0.5, across)
    S = s[:, None] + c[None, :] * w[:, None]
    T = np.repeat(t[:, None], across, 1)
    layer = lift + 0.0016 * (0.5 + 0.5 * np.sin(t * 0.5 + a[1]))[:, None] - 0.0022 * (np.abs(c) * 2)[None, :] ** 3 + 0.0010 * np.sin(T * 5 + c[None, :] * 9 + a[0])
    return strip(p, limb.at(S, T, layer), width, mat, seed=p.rng.random())


def hanging(p, start, way, length=0.4, width=0.045, mat=0, across=4, limp=0.9, twist=0.6, side=None):
    """A loose end: leaves the body along ``way``, then falls, turning as it goes, and is torn off at the bottom."""
    n = max(8, int(length / 0.022))
    P, d = [np.asarray(start, float)], unit(way)
    a = p.rng.uniform(0, 6.283, 3)
    for i in range(n):
        u = i / n
        d = unit(d * (1 - limp * 0.30) + np.array([0.16 * math.sin(a[0] + 7 * u), 0.16 * math.cos(a[1] + 6 * u), -1.0]) * limp * 0.30)
        P.append(P[-1] + d * length / n)
    P = np.array(P)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    s = unit(np.cross(T[0], side if side is not None else (0, 1, 0.2)))
    rows = []
    for i in range(n + 1):
        s = unit(s - T[i] * (s @ T[i]))
        ang = twist * math.sin(a[2] + 3.2 * i / n) * i / n
        q = s * math.cos(ang) + np.cross(T[i], s) * math.sin(ang)
        bow = np.cross(T[i], q)
        w = width * (1 - 0.35 * (i / n) ** 2) * (1 + 0.1 * math.sin(9 * i / n + a[0]))
        c = np.linspace(-0.5, 0.5, across)
        rows.append(P[i] + q * (c * w)[:, None] + bow * (0.10 * w * (4 * c ** 2 - 1) * math.sin(5 * i / n + a[1]))[:, None])
    strip(p, np.array(rows), width, mat, (False, True))
    for k in range(3):                                                                             # threads
        q, L, a = rows[p.rng.integers(n // 2, n)][p.rng.integers(0, across)], p.rng.uniform(0.03, 0.09), p.rng.uniform(0, 6.283, 2)
        p.tube([q + [0.10 * L * (math.sin(a[0] + 4 * u) - math.sin(a[0])), 0.10 * L * (math.sin(a[1] + 5 * u) - math.sin(a[1])), -L * u] for u in np.linspace(0, 1, 7)], 0.00028, 3, mat, seed=0.99, ends=False)
    return p


def materials():
    s = kit.surface
    return {"linen": s("wrappings", "linen", uv=True, vary=0.34, wear=0.55, grime=0.80, tint=(2.15, 2.18, 2.12), scale=2.6, bump=1.0, fray=0.9, crease=1.0),
            "hide": s("dried skin", "hide", vary=0.0, wear=0.0, grime=0.85, tint=(1.45, 1.42, 1.32), scale=3.2, rough=0.72, bump=1.0),
            "teeth": s("teeth", "bone", vary=0.10, wear=0, grime=0.8, scale=3.0, tint=(0.95, 0.82, 0.58), rough=0.7),
            "nail": kit.plain("nail", (0.10, 0.075, 0.045), 0.35), "eye": kit.glow("dead eye", (0.30, 1.0, 0.54), 10.0)}


class Mummy:
    def __init__(self, seed=5, which="masculine"):
        self.b = dried(Body(which, ("Body",)))
        self.p = Piece(seed)
        b, V, F, W = self.b, *self.b.parts["Body"][:2], self.b.parts["Body"][3]
        self.W = W
        from mathutils.bvhtree import BVHTree
        J = lambda n: b.head[b.at[MIX + n]]
        group = lambda *names: [i for i, n in enumerate(b.names) if any(n.replace(MIX, "").startswith(x) for x in names)]

        def tree(names, least=0.5):
            g = W[:, group(*names)].sum(1)
            return BVHTree.FromPolygons(V.tolist(), [f for f in F if min(g[i] for i in f) > least])
        self.head_at = np.array([0, 0.004, 1.668])
        H, HF = carve(dead_head, (-9.2, -11.5, -14.5), (9.2, 12, 11.5), 0.24, 8200)
        self.HV, self.HF = H * 0.01 + self.head_at, HF
        H, self.TF = carve(lambda P: graves.teeth_shape(P, False), (-4, -9.5, -9), (4, -2, -4), 0.12, 1200)        # the lower ones are behind the wrappings
        self.TV = H * 0.01 + self.head_at
        head = BVHTree.FromPolygons(self.HV.tolist(), HF)
        p, r = self.p, self.p.rng
        parts = []                                                                                 # (first point, last, bone or None)

        def mark(bone, do):
            a = p.count
            do()
            parts.append((a, p.count, bone))
        for side, s in (("Left", 1), ("Right", -1)):
            arm, fore, hand = tree([side + "Arm", side + "ForeArm", side + "Shoulder"], 0.4), tree([side + "ForeArm", side + "Arm", side + "Hand"], 0.4), tree([side + "Hand"], 0.4)
            up = Limb(arm, J(side + "Arm") + [s * 0.02, 0, 0], J(side + "ForeArm") + [s * 0.02, 0, 0], (0, 0, 1))
            lo = Limb(fore, J(side + "ForeArm") + [-s * 0.01, 0, 0], J(side + "Hand") + [s * 0.012, 0, 0], (0, 0, 1))
            pa = Limb(hand, J(side + "Hand") + [s * 0.012, 0.004, 0], J(side + "HandMiddle1") + [-s * 0.004, 0.0, 0], (0, 0, 1), 20)
            mark(None, lambda: (wind(p, up, 0.02, 0.97, 0.052, 0.30, 0.0035), wind(p, up, 0.90, 0.10, 0.044, -0.55, 0.0065, 0.05), wind(p, up, 0.3, 0.62, 0.03, -0.2, 0.0085, 0.08)))
            mark(None, lambda: (wind(p, lo, 0.0, 1.0, 0.046, 0.28, 0.0035), wind(p, lo, 0.95, 0.05, 0.038, -0.7, 0.006, 0.06), wind(p, lo, 0.55, 0.92, 0.026, -0.1, 0.0078, -0.05)))
            mark(None, lambda: (wind(p, pa, 0.0, 0.92, 0.030, 0.2, 0.0028), wind(p, pa, 0.75, 0.15, 0.022, -0.5, 0.0045, 0.12)))
            sh = Limb(tree([side + "Arm", side + "Shoulder", "Spine2", "Spine1", "Neck"], 0.4), (s * 0.085, 0.012, 1.395), (s * 0.235, 0.015, 1.40), (0, 0, 1), 30, 48, 0.3)
            sh.r = np.minimum(sh.r, np.linspace(0.125, 0.070, sh.ns)[:, None])
            mark(None, lambda: (wind(p, sh, 0.45, 1.05, 0.050, 0.25, 0.0050, 0.10), wind(p, sh, 0.15, 0.85, 0.046, -0.3, 0.0085, -0.16), wind(p, sh, 0.55, 0.7, 0.040, -0.3, 0.0110, 0.22)))
            thigh, calf = tree([side + "UpLeg", side + "Leg"], 0.4), tree([side + "Leg", side + "Foot"], 0.4)
            a = Limb(thigh, J(side + "UpLeg") + [s * 0.012, 0, -0.10], J(side + "Leg") + [0, 0, 0.0], (0, -1, 0))
            c = Limb(calf, J(side + "Leg") + [0, 0, 0.02], J(side + "Foot") + [0, 0, -0.01], (0, -1, 0))
            mark(None, lambda: (wind(p, a, 0.0, 1.0, 0.062, 0.25, 0.004), wind(p, a, 0.95, 0.0, 0.05, -0.8, 0.007, 0.05)))
            mark(None, lambda: (wind(p, c, 0.0, 1.0, 0.055, 0.25, 0.004), wind(p, c, 0.95, 0.0, 0.045, -0.7, 0.007, -0.05)))
        trunk = tree(["Spine", "Hips", "LeftShoulder", "RightShoulder", "Neck", "LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm"], 0.55)
        body = Limb(trunk, (0, 0.012, 0.85), (0, 0.012, 1.46), (0, -1, 0), 56, 60, 0.36, (1.6, 2.4))
        body.r = np.minimum(body.r, 0.175)
        mark(None, lambda: (wind(p, body, 0.0, 0.60, 0.058, 0.25, 0.005, 0.02), wind(p, body, 0.66, 0.86, 0.052, 0.0, 0.005, 0.05), wind(p, body, 0.06, 0.46, 0.046, -0.5, 0.009, -0.05), wind(p, body, 0.12, 0.30, 0.040, -0.8, 0.012, 0.07)))
        for k in range(9):                                                                          # bands slung over the shoulders, both ways
            a, sl = 0.62 + 0.045 * (k % 5) - 0.02 * (k > 4), (0.20 + 0.02 * (k % 3)) * (1 if k % 2 else -1)
            mark(None, lambda: wind(p, body, a, a + 0.03, 0.052, 0, 0.0085 + 0.0012 * k, 0.0, turns=1.04, start=2.2 + k) if k % 3 == 2 else self._sling(p, body, a - 0.06, sl, 0.052, 0.008 + 0.0014 * k))
        neck = tree(["Neck", "Spine2", "Head"], 0.35)
        nk = Limb(neck, (0, 0.012, 1.44), (0, 0.004, 1.575), (0, -1, 0), 24, 40, 0.2)
        nk.r = np.minimum(nk.r, 0.088)
        mark(None, lambda: (wind(p, nk, 0.0, 0.95, 0.036, 0.25, 0.004, 0.05), wind(p, nk, 0.75, 0.05, 0.030, -0.2, 0.007, -0.08)))
        # the head: round the crown, slanting down over one eye, under the jaw
        hd = Limb(head, self.head_at + [0, 0.012, -0.075], self.head_at + [0, 0.012, 0.104], (0, -1, 0), 60, 60, 0.2, (1.2, 2.0))
        top = Limb(head, self.head_at + [0, -0.070, 0.0], self.head_at + [0, 0.095, 0.0], (0, 0, 1), 40, 60, 0.2, (1.2, 2.0))
        for s0, sl, w, lift, ph in ((0.84, 0.02, 0.034, 0.0022, 0.0), (0.765, -0.03, 0.032, 0.0036, 0.4), (0.92, 0.05, 0.032, 0.0030, 0.7), (0.700, 0.085, 0.029, 0.0050, 1.75), (0.72, 0.045, 0.027, 0.0064, 1.2), (0.61, 0.32, 0.030, 0.0076, -1.45),
                                    (-0.12, 0.22, 0.026, 0.0050, math.pi)):
            mark("Head", lambda: self._ring(p, hd, s0, sl, ph, w, lift))
        for s0, sl, w, lift, ph in ((0.50, 0.04, 0.030, 0.0042, 0.3), (0.38, 0.05, 0.026, 0.0056, 0.0), (0.66, -0.05, 0.030, 0.0068, 0.0)):
            mark("Head", lambda: self._ring(p, top, s0, sl, ph, w, lift))
        self.marks = parts

    def _ring(self, p, limb, s0, slant, phase, width, lift, gap=None):
        """One turn round the head, tilted; gap: angles left open."""
        L = np.linalg.norm(limb.b - limb.a)
        t = np.linspace(np.pi, 3 * np.pi, 41) + phase * 0.3 if gap is None else np.linspace(gap[1], gap[0] + 2 * np.pi, 34)
        c = np.linspace(-0.5, 0.5, 5)
        s = s0 + slant * np.cos(t - phase) + 0.008 * np.sin(3 * t + phase * 3)
        S = s[:, None] + c[None] * width / L * (1 + 0.12 * np.sin(2.3 * t + phase))[:, None]
        T = np.repeat(t[:, None], 5, 1)
        lay = lift - 0.0018 * (np.abs(c) * 2)[None] ** 3 + 0.0009 * np.sin(T * 6 + c[None] * 8 + phase)
        strip(p, limb.at(S, T, lay), width, 0, (gap is not None,) * 2, seed=p.rng.random())

    def _sling(self, p, limb, s0, slant, width, lift):
        """A tilted band round the chest, up over a shoulder."""
        L = np.linalg.norm(limb.b - limb.a)
        t = np.linspace(0, 2 * np.pi, 40)
        c = np.linspace(-0.5, 0.5, 4)
        s = s0 + slant * np.sin(t)
        S = np.minimum(s[:, None] + c[None] * width / L, 1.0)
        T = np.repeat(t[:, None], 4, 1)
        strip(p, limb.at(S, T, lift - 0.002 * (np.abs(c) * 2)[None] ** 3 + 0.001 * np.sin(T * 4)), width, 0, seed=p.rng.random())

    def make(self, mats, at=(0, 0, 0), heading=0.0, loose=16, name="mummy", seed=3, light=True):
        """Puts the mummy into the scene as its body is posed now. at: where its hips' shadow falls."""
        from scipy.spatial import cKDTree
        b = self.b
        R0 = rot(0, 0, heading)
        b.base = (R0, np.asarray(at, float))
        V, F, UV, W, _ = b.parts["Body"]
        world = b.world()

        def move(P, N, w):
            X, M = np.zeros_like(P), np.zeros_like(N)
            for i, (R, t) in enumerate(world):
                k = np.nonzero(w[:, i] > 1e-3)[0]
                if len(k):
                    X[k] += w[k, i, None] * (P[k] @ R.T + t)
                    M[k] += w[k, i, None] * (N[k] @ R.T)
            return X, M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
        # the wrappings take the bones of the skin beneath them
        P, N = np.concatenate(self.p.V), np.concatenate(self.p.N)
        d, i = cKDTree(V).query(P, 4)
        w = np.einsum("ijk,ij->ik", W[i], 1 / (d + 0.004))
        w /= w.sum(1, keepdims=True)
        one = np.zeros(len(b.names), np.float32)
        one[b.at[MIX + "Head"]] = 1
        for a, z, bone in self.marks:
            if bone:
                w[a:z] = one
        X, M = move(P, N, w)
        q = Piece(seed)
        q.V, q.N, q.F, q.UV, q.seed, q.edge, q.mat, q.rim, q.count = [X], [M], list(self.p.F), list(self.p.UV), list(self.p.seed), list(self.p.edge), list(self.p.mat), [np.concatenate(self.p.rim)], len(X)
        r = q.rng
        outward = lambda k: M[k]
        low = [k for k in r.permutation(len(X)) if self.p.count and abs(M[k][2]) < 0.6]
        spots = 0
        for k in low:                                                                              # loose ends, mostly from the arms and the waist
            z = P[k]
            arm = abs(z[0]) > 0.24 and abs(z[0]) < 0.62
            waist = 0.9 < z[2] < 1.12 and abs(z[0]) < 0.2
            head = z[2] > 1.60 and z[1] > 0.02 and abs(z[0]) > 0.05
            if not (arm or waist or head) or head and r.random() < 0.6:
                continue
            hanging(q, X[k] + M[k] * 0.001, unit(M[k] * 0.5 + [0, 0, -0.6] + r.normal(0, 0.25, 3)), r.uniform(0.14, 0.42) * (0.6 if head else 1), r.uniform(0.022, 0.044), side=M[k])
            spots += 1
            if spots >= loose:
                break
        waist = [k for k in low if 0.88 < P[k][2] < 1.0 and abs(P[k][0]) < 0.17]
        for k in waist[:7]:                                                                        # longer ones from the waist
            hanging(q, X[k] + M[k] * 0.002, unit(M[k] * 0.35 + [0, 0, -1.0]), r.uniform(0.30, 0.62), r.uniform(0.045, 0.085), side=M[k], twist=0.35)
        wraps = q.make(name + " linen", [mats["linen"]])
        for n in ("solid",):                                                                       # cloth has a back too
            m = wraps.modifiers.new(n, "SOLIDIFY")
            m.thickness, m.offset = 0.0012, -1
        # skin: the body without its head, then the head and its eyes
        kin = {b.at[MIX + "Head"]}                                                                 # the head's bone and all it carries, eyelids too
        for i, up in enumerate(b.parent):
            if up in kin:
                kin.add(i)
        headless = W[:, sorted(kin)].sum(1) < 0.5
        skin = b.make("Body", name + " skin", keep=lambda V_: headless, subdivide=1, mat=mats["hide"])
        h = Piece(1)
        R, t = world[b.at[MIX + "Head"]]
        h.add(self.HV @ R.T + t, self.HF, 0, seed=0.4)
        h.add(self.TV @ R.T + t, self.TF, 2, seed=0.6)
        eyes = []
        for s in (-1, 1):
            e = self.head_at + np.array([s * 0.0305, -0.0672, -0.0010])
            EV, EF = kit.lathe([(0.0001, -0.0082), (0.0041, -0.0071), (0.0071, -0.0041), (0.0082, 0), (0.0071, 0.0041), (0.0041, 0.0071), (0.0001, 0.0082)], 16)
            h.add((EV + e) @ R.T + t, EF, 1)
            eyes.append(R @ (e + [0, -0.022, 0]) + t)
        h.make(name + " head", [mats["hide"], mats["eye"], mats["teeth"]])
        # claws
        c = Piece(2)
        for side, s in (("Left", 1), ("Right", -1)):
            for f in ("Index", "Middle", "Ring", "Pinky", "Thumb"):
                k = b.at[f"{MIX}{side}Hand{f}{3}"]
                R, t = world[k]
                a, z = b.head[k], b.tail[k]
                d = unit(z - a)
                tip = a + (b.tail[b.at.get(f"{MIX}{side}Hand{f}4", k)] - a) * 0.62
                up = unit(np.array([0, 0, 1.0]) - d * d[2])
                path = np.array([tip + up * 0.0030, tip + d * 0.008 + up * 0.0034, tip + d * 0.017 + up * 0.0015, tip + d * 0.026 - up * 0.004])
                V_, F_, _ = kit.tube(path, [0.0036, 0.0036, 0.0026, 0.0004], 7)
                c.add(V_ @ R.T + t, F_, 0)
        c.make(name + " claws", [mats["nail"]])
        if light:
            for e in eyes:
                kit.lamp(tuple(e), (0.45, 1.0, 0.62), 0.014, 0.006)
        kit.log(name, "linen", q.triangles(), "skin", sum(len(f) - 2 for f in F), "head", len(self.HF), "triangles")
        return [wraps, skin]


def reach(m, seed=0):
    """The pose of the target picture: leaning in, one hand out for you, the other drawn back to strike."""
    b = m.b.rest()
    b.turn("Hips", rot(0.10, 0, 0.10)).turn("Spine", rot(0.16, 0, 0.06)).turn("Spine1", rot(0.14, -0.05, 0.08)).turn("Spine2", rot(0.10, -0.06, 0.10))
    b.turn("Neck", rot(-0.16, 0.10, -0.12)).turn("Head", rot(-0.10, 0.20, -0.10))
    b.aim("RightShoulder", (-0.80, -0.55, 0.02)).aim("RightArm", (-0.46, -0.86, -0.16)).aim("RightForeArm", (-0.10, -0.95, 0.24), 0.2).aim("RightHand", (0.10, -0.66, 0.74), 0.15)
    b.aim("LeftShoulder", (0.92, -0.10, 0.28)).aim("LeftArm", (0.80, -0.30, -0.10)).aim("LeftForeArm", (-0.06, -0.60, 0.80), -0.4).aim("LeftHand", (-0.18, -0.80, 0.52), -0.3)
    b.curl("Right", ((0.10, 0.50, 0.55), (0.12, 0.55, 0.6), (0.18, 0.60, 0.65), (0.28, 0.66, 0.65)), (0.1, 0.45, 0.5))
    for f, a in (("Index", -0.20), ("Ring", 0.14), ("Pinky", 0.30)):                               # fingers apart
        b.turn(f"RightHand{f}1", rot(0, 0, -a)).turn(f"LeftHand{f}1", rot(0, 0, a))
    b.curl("Left", ((0.25, 0.75, 0.7), (0.30, 0.80, 0.7), (0.38, 0.85, 0.7), (0.45, 0.85, 0.7)), (0.15, 0.4, 0.5))
    b.aim("LeftUpLeg", (0.10, -0.34, -0.94)).aim("LeftLeg", (0.02, 0.20, -0.98)).aim("RightUpLeg", (-0.10, 0.16, -0.98)).aim("RightLeg", (-0.02, 0.42, -0.90))
    return m


def shamble(m, phase=0.0, arms=1.0):
    """Walking at you with both arms half up."""
    b, s = m.b.rest(), math.sin(phase)
    b.turn("Spine", rot(0.16, 0.06 * s, 0.10 * s)).turn("Spine1", rot(0.12, 0, 0.08 * s)).turn("Neck", rot(-0.05, 0.12, 0)).turn("Head", rot(0.05, 0.22 * math.cos(phase), 0.1))
    b.aim("RightShoulder", (-0.9, -0.3, 0)).aim("RightArm", (-0.30, -0.62 * arms - 0.05, -0.70 + 0.2 * s)).aim("RightForeArm", (0.10, -0.95, -0.05 + 0.25 * s)).aim("RightHand", (0.05, -0.85, -0.45))
    b.aim("LeftShoulder", (0.9, -0.3, 0)).aim("LeftArm", (0.34, -0.50 * arms - 0.05, -0.80 - 0.2 * s)).aim("LeftForeArm", (-0.05, -0.92, -0.25 - 0.2 * s)).aim("LeftHand", (-0.05, -0.75, -0.6))
    b.curl("Right", (0.35, 0.4, 0.45, 0.5)).curl("Left", (0.4, 0.45, 0.5, 0.55))
    b.aim("LeftUpLeg", (0.06, -0.30 * s, -0.95)).aim("LeftLeg", (0.0, 0.22 - 0.1 * s, -0.97)).aim("RightUpLeg", (-0.06, 0.30 * s, -0.95)).aim("RightLeg", (0.0, 0.22 + 0.1 * s, -0.97))
    return m


# ------------------------------------------------------------------------------------------------- the risen: zombies in what they were buried in

def rotten(mat, tint, patches, holes=0.0, scale=7.0):
    """One of the arcade's own materials gone bad: tinted, blotched, and worn through if ``holes`` says so. It reads three marks of the
    mesh: "gone" (torn away from about 0.5 up), "dark" (sunken) and "earth" (the grave's, still on it)."""
    m = mat.copy()
    t = m.node_tree
    n = kit.Nodes(t)
    b = next(x for x in t.nodes if x.bl_idname == "ShaderNodeBsdfPrincipled")
    link = next((k for k in t.links if k.to_socket == b.inputs["Base Color"]), None)
    col = link.from_socket if link else tuple(b.inputs["Base Color"].default_value)
    at = n("ShaderNodeTexCoord").outputs["Object"]
    blot = n("ShaderNodeTexNoise", _Vector=at, _Scale=scale, _Detail=5.0, _Roughness=0.65).outputs[0]
    col = n.mix(1.0, col, tint, "MULTIPLY")
    col = n.mix(n.range(blot, 0.50, 0.66), col, n.mix(1.0, col, patches, "MULTIPLY"))
    mark = lambda name: n("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]
    col = n.mix(n.math("MULTIPLY", mark("dark"), 0.90), col, (0.030, 0.016, 0.014))
    drip = n("ShaderNodeTexNoise", _Vector=n("ShaderNodeVectorMath", operation="MULTIPLY", _0=at, _1=(1.0, 1.0, 0.35)), _Scale=34.0, _Detail=4.0, _Roughness=0.6).outputs[0]
    earth = n.math("MULTIPLY", mark("earth"), n.range(drip, 0.36, 0.56), True)
    t.links.new(n.mix(earth, col, (0.030, 0.019, 0.011)), b.inputs["Base Color"])
    left = n.math("SUBTRACT", 1.0, n.range(n.math("ADD", mark("gone"), n.math("MULTIPLY", n.math("SUBTRACT", blot, 0.5), 1.6)), 0.49, 0.51))
    if holes:
        worn = n("ShaderNodeTexNoise", _Vector=at, _Scale=scale * 1.7, _Detail=6.0, _Roughness=0.7).outputs[0]
        left = n.math("MULTIPLY", left, n.math("LESS_THAN", worn, 0.5 + 0.17 * (1 - holes)))
    t.links.new(left.outputs[0], b.inputs["Alpha"])
    return m


def near(V, c, r):
    """1 at a place of the standing body, falling away around it."""
    return np.exp(-(((V - np.asarray(c, float)) / np.asarray(r, float)) ** 2).sum(1))


class Zombie:
    """One of the dead, in its clothes; pose its ``b`` and make() it as often as wanted."""

    def __init__(self, which="masculine", clothes=("Cloth_Shirt_02_ButtonDown", "Cloth_Pants_02_TailoredChinos", "Cloth_Shoes_02_LeatherLoafers"), torn=(0.40, 0.46, 0.40, 0.17)):
        """torn: how far out its right and left sleeve still reach, and how far down its right and left trouser leg."""
        self.clothes = clothes
        self.b = dried(Body(which, ("Body", "Eye_L", "Eye_R", "Hair") + tuple(clothes)), 0.55)
        P = self.b.parts
        self.mats = {"Body": rotten(P["Body"][4], (0.92, 1.12, 0.84), (0.50, 0.30, 0.27), 0, 9.0)}
        for c in clothes:
            self.mats[c] = rotten(P[c][4], (0.21, 0.185, 0.145), (0.42, 0.33, 0.25), 0.0 if "Shoes" in c else 0.55)
        if "Hair" in P:
            self.mats["Hair"] = rotten(P["Hair"][4], (0.55, 0.52, 0.48), (0.5, 0.5, 0.5), 0.75, 22.0)
        self.eye = kit.glow("risen eye", (1.0, 0.56, 0.12), 7.0)
        # the face falls in: sockets, cheeks and temples sink, the eyes shrink back to points of light
        eyes = [P[k][0].mean(0) for k in ("Eye_L", "Eye_R")]
        V, F, UV, W, m = P["Body"]
        X = V.copy()
        for e in eyes:
            s = np.sign(e[0])
            for c, r, d in (((s * 0.012, 0.000, -0.056), (0.017, 0.030, 0.022), (-s * 0.0110, 0.0050, 0)), ((s * 0.034, 0.040, 0.034), (0.020, 0.030, 0.028), (-s * 0.0080, 0, 0)),
                            ((0, -0.010, -0.004), (0.020, 0.022, 0.013), (0, 0.0055, 0)), ((s * 0.006, -0.012, -0.022), (0.024, 0.025, 0.007), (0, -0.0030, 0))):
                X += near(V, e + c, r)[:, None] * np.array(d)
        P["Body"] = (X, F, UV, W, m)
        for k, e in zip(("Eye_L", "Eye_R"), eyes):
            V_, *rest = P[k]
            P[k] = (e + (V_ - e) * 0.60 + [0, -0.0005, 0], *rest)
        mid = np.mean(eyes, 0)
        self.marks = {}
        for part in P:
            V = P[part][0]
            x, z = V[:, 0], V[:, 2]
            k = {"dark": np.zeros(len(V)), "earth": np.zeros(len(V)), "gone": np.zeros(len(V))}
            if part == "Body":
                k["dark"] = np.clip(sum(near(V, e + [0, -0.008, -0.002], (0.020, 0.040, 0.0145)) for e in eyes) * 1.25, 0, 1)
                k["earth"] = np.clip(near(V, mid + [0.004, -0.02, -0.092], (0.030, 0.05, 0.034)) * 1.5 + near(V, mid + [0.01, 0, -0.17], (0.045, 0.09, 0.07)) * 0.9, 0, 1)
                k["dark"] = np.maximum(k["dark"], np.clip((np.abs(x) - 0.60) / 0.16, 0, 0.75))    # the hands it dug itself out with
            elif "Shirt" in part:
                k["gone"] = np.clip(0.5 + (np.abs(x) - np.where(x < 0, torn[0], torn[1])) / 0.10, 0, 1.4)
                k["earth"] = np.clip(near(V, (0.02, -0.14, 1.36), (0.085, 0.12, 0.13)) * 1.3, 0, 1)
            elif "Pants" in part:
                k["earth"] = np.clip((0.62 - z) / 0.35, 0, 0.9)
                k["gone"] = np.clip(0.5 + (np.where(x < 0, torn[2], torn[3]) - z) / 0.12, 0, 1.4)
            self.marks[part] = k

    def make(self, at, heading=0.0, name="risen", subdivide=0):
        self.b.base = (rot(0, 0, heading), np.asarray(at, float))
        for part in self.b.parts:
            self.b.make(part, f"{name} {part}", subdivide=subdivide, mat=self.eye if "Eye" in part else self.mats[part], marks=self.marks[part])


def stagger(b, phase=0.0, reach_=0.6, lean=0.25, tilt=0.2):
    """A step of a zombie's walk: leaning, one arm further up than the other, jaw hanging."""
    s, c = math.sin(phase), math.cos(phase)
    b.rest()
    b.turn("Hips", rot(0.05, 0, 0.08 * s)).turn("Spine", rot(lean * 0.6, 0.08 * s, 0.10 * s)).turn("Spine1", rot(lean * 0.5, 0.06, 0.06 * s)).turn("Spine2", rot(lean * 0.4, 0, 0))
    b.turn("Neck", rot(-lean * 0.5, tilt * 0.5, 0)).turn("Head", rot(-0.1, tilt, 0.12 * c)).turn("jaw", rot(0.42, 0, 0))
    b.aim("RightArm", (-0.36, -reach_, -0.85 + 0.55 * reach_)).aim("RightForeArm", (-0.06, -0.85, -0.42 + 0.35 * s)).aim("RightHand", (0.0, -0.75, -0.62))
    b.aim("LeftArm", (0.40, -reach_ * 0.35, -0.95)).aim("LeftForeArm", (0.10, -0.55 - 0.2 * c, -0.75)).aim("LeftHand", (0.05, -0.35, -0.93))
    b.curl("Right", (0.30, 0.36, 0.42, 0.5)).curl("Left", (0.35, 0.42, 0.48, 0.5))
    b.aim("LeftUpLeg", (0.06, -0.34 * s, -0.94)).aim("LeftLeg", (0.02, 0.16 + 0.20 * max(0, -s), -0.97)).aim("LeftFoot", (0.06, -0.86, -0.42))
    b.aim("RightUpLeg", (-0.06, 0.34 * s, -0.94)).aim("RightLeg", (-0.02, 0.16 + 0.20 * max(0, s), -0.97)).aim("RightFoot", (-0.12, -0.86, -0.42))
    return b


def lunge(b):
    """Coming at someone with both arms out, its head to one side and one foot dragging."""
    b.rest()
    b.turn("Hips", rot(0.10, 0.05, 0.12)).turn("Spine", rot(0.20, 0.10, 0.08)).turn("Spine1", rot(0.18, 0.08, 0.05)).turn("Spine2", rot(0.12, 0.04, 0))
    b.turn("Neck", rot(-0.26, 0.16, 0)).turn("Head", rot(-0.20, 0.30, 0.06)).turn("jaw", rot(0.50, 0, 0))
    b.aim("RightShoulder", (-0.85, -0.45, 0.10)).aim("RightArm", (-0.34, -0.93, 0.02)).aim("RightForeArm", (0.06, -0.97, 0.20)).aim("RightHand", (0.05, -0.86, -0.50))
    b.aim("LeftShoulder", (0.90, -0.35, 0.05)).aim("LeftArm", (0.42, -0.76, -0.44)).aim("LeftForeArm", (-0.04, -0.98, 0.10)).aim("LeftHand", (-0.05, -0.78, -0.60))
    b.curl("Right", (0.22, 0.30, 0.42, 0.52)).curl("Left", (0.30, 0.38, 0.46, 0.55))
    b.aim("LeftUpLeg", (0.07, -0.42, -0.90)).aim("LeftLeg", (0.03, 0.02, -1.0)).aim("LeftFoot", (0.10, -0.90, -0.40))
    b.aim("RightUpLeg", (-0.10, 0.26, -0.96)).aim("RightLeg", (-0.05, 0.50, -0.86)).aim("RightFoot", (-0.55, -0.50, -0.66))
    return b


def climbing(b):
    """Out of the ground to the waist, one arm forward in the grass, one still up."""
    b.rest()
    b.turn("Spine", rot(0.42, 0, 0.12)).turn("Spine1", rot(0.30, 0.10, 0.08)).turn("Spine2", rot(0.18, 0.08, 0)).turn("Neck", rot(-0.42, 0, 0)).turn("Head", rot(-0.40, 0.18, 0.1)).turn("jaw", rot(0.5, 0, 0))
    b.aim("RightArm", (-0.52, -0.78, -0.22)).aim("RightForeArm", (0.10, -0.92, -0.42)).aim("RightHand", (0.1, -0.98, 0.05))
    b.aim("LeftArm", (0.72, -0.52, 0.36)).aim("LeftForeArm", (-0.10, -0.62, 0.78)).aim("LeftHand", (-0.12, -0.80, 0.42))
    b.curl("Right", (0.42, 0.45, 0.5, 0.5)).curl("Left", (0.45, 0.5, 0.55, 0.6), (0.2, 0.4, 0.4))
    return b


def ghost_shape(P):
    """A hooded thing with nothing in it, 2 m, looking toward -y, its hem in rags."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    th = np.arctan2(x, -y)
    fold = np.clip((1.45 - z) / 1.0, 0, 1)
    d = d_ball(P, (0, 0.0, 1.74), (0.155, 0.185, 0.195))
    d = join(d, d_limb(P, (0, 0.05, 1.86), (0, 0.26, 1.80), 0.09, 0.02), 0.08)
    d = join(d, d_limb(P, (-0.20, 0.02, 1.46), (0.20, 0.02, 1.46), 0.105), 0.10)
    body = d_limb(P, (0, 0.03, 1.38), (0, 0.24, 0.15), 0.19, 0.44)
    body = body + fold * (0.030 * np.sin(7 * th + 1.4 * z) + 0.020 * np.sin(13 * th - 2.0 * z + 1)) + 0.012 * noise(P, 3.0, 2, 3)
    d = join(d, body, 0.10)
    for s in (-1, 1):                                                          # arms held out, the sleeves hanging off them in long points
        lift = 0.10 if s < 0 else -0.02
        a, b, c = np.array([s * 0.20, 0.0, 1.47]), np.array([s * 0.35, -0.24, 1.36 + lift * 0.4]), np.array([s * 0.30, -0.60, 1.40 + lift])
        arm = join(d_limb(P, a, b, 0.080, 0.070), d_limb(P, b, c, 0.070, 0.080), 0.05)
        for u, drop, r0, r1 in ((0.45, 0.34, 0.060, 0.030), (0.75, 0.52, 0.066, 0.026), (0.97, 0.72, 0.070, 0.014)):
            q = b + (c - b) * u
            arm = join(arm, d_limb(P, q, q + [s * 0.02, 0.10 * u, -drop], r0, r1), 0.075)
        d = join(d, arm + 0.007 * np.sin(P[:, 1] * 38 + 5 * P[:, 2]), 0.06)
        d = cut(d, d_limb(P, c + [0, 0.10, -0.01], c + [0, -0.20, -0.04], 0.045, 0.085), 0.02)
    d = cut(d, d_ball(P, (0, -0.13, 1.725), (0.105, 0.15, 0.140)), 0.02)
    inner = d_limb(P, (0, 0.03, 1.10), (0, 0.26, 0.05), 0.12, 0.40)
    d = cut(d, inner, 0.03)
    rag = 0.42 + 0.26 * np.sin(5 * th + 0.6) * np.sin(3 * th) + 0.12 * np.sin(17 * th) + 0.05 * np.sin(41 * th)
    return np.maximum(d, (rag - z) * 0.6)


def ghost(at, heading=0.0, colour=(0.40, 0.74, 1.0), watts=16.0):
    """A ghost: seen mostly at its edges, fading out toward the hem. Returns the light it gives."""
    p = Piece(4)
    V, F = carve(ghost_shape, (-0.62, -0.92, -0.1), (0.62, 0.95, 2.02), 0.022, 7000)
    p.add(V, F, 0)
    for s in (-1, 1):                                                          # long finger bones out of each sleeve
        w = np.array([s * 0.300, -0.62, 1.40 + (0.10 if s < 0 else -0.02)])
        for k in range(5):
            a = (k - 1.8) * 0.20
            d = unit(np.array([math.sin(a) - s * 0.08, -1.0, 0.16 - 0.07 * abs(k - 2)]))
            up = np.array([0, 0, 1.0])
            q = [w, w + d * 0.10, w + d * 0.155 + up * 0.012, w + d * 0.20 - up * 0.004, w + d * 0.235 - up * 0.030]
            p.tube(q, [0.008, 0.009, 0.007, 0.006, 0.002], 6, 1)
    for s in (-1, 1):
        V, F = kit.lathe([(0.0001, -0.012), (0.010, -0.008), (0.014, 0), (0.010, 0.008), (0.0001, 0.012)], 10)
        p.add(V, F, 2, (s * 0.038, -0.128, 1.745))
    V, F = carve(lambda P: d_ball(P, (0, -0.020, 1.722), (0.100, 0.098, 0.132)), (-0.12, -0.14, 1.56), (0.12, 0.10, 1.88), 0.012)
    p.add(V, F, 3)                                                             # nothing but dark in the hood
    m = kit.bpy.data.materials.new("ghost")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    n = kit.Nodes(t)
    c = n("ShaderNodeTexCoord").outputs["Object"]
    z = n("ShaderNodeSeparateXYZ", _0=c).outputs[2]
    face = n("ShaderNodeLayerWeight", _Blend=0.42).outputs["Facing"]
    wisps = n("ShaderNodeTexNoise", _Vector=n("ShaderNodeVectorMath", operation="MULTIPLY", _0=c, _1=(5.0, 5.0, 1.3)), _Scale=1.0, _Detail=5.0, _Roughness=0.6, _Distortion=0.6).outputs[0]
    fade = n.range(z, 0.15, 1.25)
    k = n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", n.math("POWER", face, 1.9), 0.80), 0.06), n.math("MULTIPLY", fade, n.range(wisps, 0.25, 0.65, 0.45, 1.25)), True)
    e = n("ShaderNodeEmission", _Color=n.mix(n.math("POWER", face, 3.0), colour, (0.85, 0.96, 1.0)), _Strength=0.80)
    out = n("ShaderNodeMixShader", _0=k, _1=n("ShaderNodeBsdfTransparent"), _2=e)
    t.links.new(out.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    ob = p.make("ghost", [m, kit.glow("ghost bone", (0.62, 0.86, 1.0), 1.0), kit.glow("ghost eye", (0.80, 0.97, 1.0), 14.0), kit.plain("dark", (0.004, 0.010, 0.018), 0.9)], at, (0.08, 0, heading))
    ob.visible_shadow = False
    c = np.asarray(at, float) + np.array([0, 0, 1.25])
    kit.lamp(tuple(c), colour, watts, 0.25)
    return (tuple(c), colour, watts)


def risen(h, paths):
    """The dead of the graveyard picture. h: height of the ground at x, y; paths: middle of the path at y. Returns lights."""
    a = Zombie()
    x = float(paths(6.9)) + 0.30
    lunge(a.b)
    a.make((x, 6.9, h(x, 6.9) + 0.02), -0.35, "risen 0", 1)
    c = Zombie("masculine", ("Cloth_Shirt_03_Hoodie", "Cloth_Pants_02_TailoredChinos", "Cloth_Shoes_02_LeatherLoafers"), (0.47, 0.36, 0.20, 0.44))
    for k, (y, off, ph, reach_, lean, tilt, turn) in enumerate(((13.8, -0.60, 4.0, 0.80, 0.36, -0.42, 0.12), (11.6, -3.6, 2.2, 0.60, 0.45, 0.45, 0.35)), 1):
        x = float(paths(y)) + off
        stagger(c.b, ph, reach_, lean, tilt)
        c.make((x, y, h(x, y) + 0.02), turn, f"risen {k}")
    b = Zombie("feminine", ("Cloth_Shirt_02_ButtonDown", "Cloth_Pants_02_TailoredChinos", "Cloth_Shoes_02_LeatherLoafers"))
    climbing(b.b)
    x, y = float(paths(4.9)) + 2.05, 4.9
    b.make((x, y, h(x, y) - 0.98), 0.35, "climbing", 1)
    p = Piece(8)
    for k in range(90):                                                        # the turf it broke through
        t, r = p.rng.uniform(0, 6.283), 0.34 + abs(p.rng.normal(0, 0.16))
        q = (x + math.cos(t) * r, y + math.sin(t) * r * 0.9)
        V, F = kit.rock(p.rng.uniform(0.05, 0.19) * np.array([1.3, 1.1, 0.8]), 300 + k % 13, 2, 0.4)
        p.add(V, F, 0, (*q, h(*q) + 0.02 + 0.10 * max(0, 0.6 - r)), (p.rng.uniform(-0.5, 0.5), p.rng.uniform(-0.5, 0.5), t))
    p.make("broken turf", [kit.surface("clods", "soil", vary=0.25, wear=0, grime=0.6, scale=2.0)])
    for k, (y, off, ph, turn) in enumerate(((19.5, 3.6, 1.2, -0.2), (24.8, 0.2, 5.0, 0.0), (22.0, -5.2, 0.2, 0.3))):
        x = float(paths(y)) + off
        stagger(b.b, ph, 0.7, 0.28, 0.2 * (-1) ** k)
        b.make((x, y, h(x, y) + 0.02), turn, f"risen far {k}")
    x, y = float(paths(11.5)) + 4.35, 11.8
    return [ghost((x, y, h(x, y) + 0.45), -0.95)]


def sheet(out):
    from PIL import Image
    kit.fresh()
    m = Mummy()
    kit.log("wound")
    reach(m)
    m.make(materials())
    f = Piece(1)
    f.add([(-6, -6, 0), (6, -6, 0), (6, 6, 0), (-6, 6, 0)], [(0, 1, 2, 3)])
    f.make("ground", [kit.plain("ground", (0.10, 0.10, 0.11), 0.8)])
    kit.sky((0.10, 0.12, 0.16), 1.0)
    kit.lamp((-1.3, -1.9, 2.3), (1.0, 0.62, 0.32), 75, 0.12)
    kit.lamp((1.7, 1.5, 2.6), (0.45, 0.65, 1.0), 160, 0.15)
    kit.lamp((1.0, -1.8, 1.0), (0.6, 0.75, 1.0), 14, 0.3)
    shots = []
    for at, to, fov, size in (((-0.10, -1.95, 1.50), (0.0, -0.3, 1.36), 50, (960, 640)), ((0.10, -1.02, 1.57), (0.0, -0.3, 1.55), 34, (640, 640)), ((1.0, -3.0, 1.2), (0, 0, 0.95), 40, (640, 640))):
        for o in list(kit.bpy.data.objects):
            if o.type == "CAMERA":
                kit.bpy.data.objects.remove(o)
        kit.camera(at, to, fov)
        light, _ = kit.render(out, *size, 28)
        shots.append(kit.finish(light, out, 1.3))
    page = Image.new("RGB", (2240, 640))
    x = 0
    for im in shots:
        page.paste(im, (x, 0))
        x += im.width
    page.save(out)


if __name__ == "__main__":
    sheet(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mummy.jpg")
