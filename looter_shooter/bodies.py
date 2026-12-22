"""The arcade's own characters (the v2 bodies) for the looter-shooter: posed by numbers, whole or only the arms that hold a gun.

A pose turns bones in the axes of the standing T-shaped body (x to its left, -y the way it faces, z up).
"""
import math
import os

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import kit
from kit import rot, unit

ROOT = os.path.dirname(kit.HERE)
MIX = "mixamorig:"
FINGERS = ("Index", "Middle", "Ring", "Pinky")


def between(a, b):
    """The shortest turn from direction a to direction b."""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        v = unit(np.cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0)))
        return 2 * np.outer(v, v) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def spin(axis, angle):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


class Body:
    def __init__(self, which="masculine", parts=("Body",)):
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(ROOT, f"{which}_model_v2", f"{which}_model_v2.glb"))
        new = [o for o in bpy.data.objects if o not in before]
        arm = next(o for o in new if o.type == "ARMATURE")
        self.names = [b.name for b in arm.data.bones]
        self.at = {n: i for i, n in enumerate(self.names)}
        self.parent = [self.at[b.parent.name] if b.parent else -1 for b in arm.data.bones]
        self.head = np.array([b.head_local[:] for b in arm.data.bones])
        self.tail = np.array([b.tail_local[:] for b in arm.data.bones])
        self.parts = {}
        for o in new:
            if o.type == "MESH" and o.name.split(".")[0] in parts:
                me = o.data
                V = np.array([v.co[:] for v in me.vertices])
                W = np.zeros((len(V), len(self.names)), np.float32)
                groups = [self.at.get(g.name, -1) for g in o.vertex_groups]
                for v in me.vertices:
                    for g in v.groups:
                        if groups[g.group] >= 0:
                            W[v.index, groups[g.group]] += g.weight
                W /= np.maximum(W.sum(1, keepdims=True), 1e-6)
                F = [tuple(p.vertices) for p in me.polygons]
                uv = me.uv_layers[0].data
                UV = [[tuple(uv[i].uv) for i in p.loop_indices] for p in me.polygons]
                self.parts[o.name.split(".")[0]] = (V, F, UV, W, me.materials[0])
        for o in new:
            bpy.data.objects.remove(o)
        self.rest()

    def rest(self):
        self.R = {}
        self.base = (np.eye(3), np.zeros(3))
        return self

    def turn(self, bone, R):
        """Turns a bone (and all it carries) by R, in the body's own axes, on top of what it has."""
        n = bone if bone in self.at else MIX + bone
        self.R[n] = np.asarray(R) @ self.R.get(n, np.eye(3))
        return self

    def world(self):
        """For every bone its turn and its shift: where a point p of the standing body goes, R p + t."""
        out = [None] * len(self.names)
        for i, n in enumerate(self.names):
            Rp, tp = out[self.parent[i]] if self.parent[i] >= 0 else self.base
            R = self.R.get(n)
            out[i] = (Rp, tp) if R is None else (Rp @ R, Rp @ (self.head[i] - R @ self.head[i]) + tp)
        return out

    def place(self, bone, end=False):
        """Where a bone's head (or its far end) is now."""
        i = self.at.get(bone, self.at.get(MIX + bone))
        R, t = self.world()[i]
        return R @ (self.tail[i] if end else self.head[i]) + t

    def aim(self, bone, way, roll=0.0):
        """Points a bone along a direction of the world, by the shortest turn, then rolls it about itself."""
        n = bone if bone in self.at else MIX + bone
        i = self.at[n]
        self.R.pop(n, None)
        R, _ = self.world()[i]
        d = R @ (self.tail[i] - self.head[i])
        Q = spin(way, roll) @ between(d, way)
        self.R[n] = R.T @ Q @ R
        return self

    def curl(self, side, amounts, thumb=(0.3, 0.3, 0.2), spread=0.0):
        """Closes a hand: for each finger the bend of its three joints, in radians."""
        s = 1 if side == "Left" else -1
        for f, a in zip(FINGERS, amounts):
            a = (a, a, a) if np.isscalar(a) else a
            for k in range(3):
                self.turn(f"{side}Hand{f}{k + 1}", rot(0, s * a[k], 0))
        ax = unit(self.tail[self.at[f"{MIX}{side}HandThumb2"]] - self.head[self.at[f"{MIX}{side}HandThumb1"]])
        across = unit(np.cross(ax, (0, 0, 1)))
        for k in range(3):
            self.turn(f"{side}HandThumb{k + 1}", spin(across, -abs(thumb[k])))
        return self

    def skin(self, part, keep=None):
        V, F, UV, W, _ = self.parts[part]
        X = np.zeros_like(V)
        for i, (R, t) in enumerate(self.world()):
            w = W[:, i]
            k = np.nonzero(w > 1e-4)[0]
            if len(k):
                X[k] += w[k, None] * (V[k] @ R.T + t)
        return X

    def make(self, part, name=None, keep=None, subdivide=0, mat=None, at=(0, 0, 0), marks=None):
        """The part as it is posed now, as an object. keep: a test on the standing body's points; the rest is left out.
        marks: numbers for every point of the standing body, by name, for the material to read."""
        V, F, UV, W, m = self.parts[part]
        X = self.skin(part)
        marks = dict(marks or {})
        if keep is not None:
            ok = keep(V)
            idx = np.nonzero([all(ok[i] for i in f) for f in F])[0]
            used = np.unique([i for k in idx for i in F[k]])
            to = {int(v): j for j, v in enumerate(used)}
            X, F, UV = X[used], [tuple(to[i] for i in F[k]) for k in idx], [UV[k] for k in idx]
            marks = {k: v[used] for k, v in marks.items()}
        X, F, UV, kept = weld(X, F, UV)
        me = bpy.data.meshes.new(name or part)
        me.from_pydata(X.tolist(), [], F)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array([c for u in UV for c in u], np.float32).ravel())
        me.materials.append(mat or m)
        me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
        for k, v in marks.items():
            me.attributes.new(k, "FLOAT", "POINT").data.foreach_set("value", np.asarray(v, np.float32)[kept])
        ob = bpy.data.objects.new(name or part, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = at
        if subdivide:
            s = ob.modifiers.new("smooth", "SUBSURF")
            s.levels = s.render_levels = subdivide
        return ob


def weld(V, F, UV, eps=1e-5):
    """Joins points that lie on each other (a glTF splits them along texture seams); says too which point stands for each."""
    key = np.round(np.asarray(V) / eps).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    FF, UU = [], []
    for f, u in zip(F, UV):
        g = tuple(int(inv[i]) for i in f)
        if len(set(g)) == len(g):
            FF.append(g)
            UU.append(u)
    return np.asarray(V)[first], FF, UU, first


def solid(piece):
    """What a hand can feel: the piece's surface."""
    return BVHTree.FromPolygons(np.concatenate(piece.V).tolist(), [list(f) for f in piece.F])


def inside(tree, P, reach=0.02):
    """How deep the deepest of points P is under the surface (0 when none is)."""
    deep = 0.0
    for p in P:
        loc, n, _, d = tree.find_nearest(p.tolist(), reach)
        if loc is not None and (p - np.array(loc)) @ np.array(n) < 0:
            deep = max(deep, d)
    return deep


def hold(body, side, tree, grip, axis, back, elbow, slide=0.0, tilt=0.0, gap=0.017, close=((1.35, 1.75, 1.1),) * 4, start=0.12, trigger=None, thumb=(1.0, 1.0, 1.0), sink=0.0012):
    """Poses one arm so its hand closes round a bar.

    grip    a point on the bar's middle line; ``axis`` the way along it the thumb's side of the hand faces
    back    the way the back of the hand faces
    elbow   where the elbow is; the forearm runs there from the wrist
    tilt    how far the hand is turned across the bar; ``gap``: from the middle of the palm's skin to the bar's middle
    close   the most each joint of each finger may bend, and ``thumb`` how far its joints may go: they stop when they touch
    """
    s = 1 if side == "Left" else -1
    axis = unit(axis)
    back = unit(np.asarray(back, float) - axis * (np.asarray(back, float) @ axis))
    # the hand's own axes: fingers along +-x, thumb to -y, back up
    H = np.stack([np.cross(-axis, back), -axis, back], 1)
    H = H @ rot(0, 0, tilt * s)
    k = MIX + side
    knuckle = body.head[body.at[k + "HandMiddle1"]]
    palm = np.array([knuckle[0] - s * 0.018, 0.004 + slide, knuckle[2] - gap])
    body.rest()
    base = (H, np.asarray(grip, float) - H @ palm)
    wrist = body.head[body.at[k + "Hand"]]
    w = H @ wrist + base[1]
    fore = between(H @ (body.head[body.at[k + "ForeArm"]] - wrist), np.asarray(elbow, float) - w) @ H
    # the forearm carries everything above it; the hand turns back at the wrist
    body.base = (fore, w - fore @ wrist)
    body.R[k + "Hand"] = fore.T @ H
    V, F, UV, W, _ = body.parts["Body"]
    fingers = [(f, trigger if trigger and f == "Index" else c) for f, c in zip(FINGERS, close)]
    for f, most in fingers:
        for j in range(3):
            tips = [body.at[f"{k}Hand{f}{q}"] for q in range(j + 1, 5) if f"{k}Hand{f}{q}" in body.at]
            mine = np.nonzero(W[:, tips].sum(1) > 0.6)[0]
            n = f"{k}Hand{f}{j + 1}"
            a, step = start if j == 0 else 0.05, 0.05
            while a < most[j]:
                body.R[n] = rot(0, s * (a + step), 0)
                if tree is not None and inside(tree, _pose(body, V, W, mine)) > sink:
                    break
                a += step
            body.R[n] = rot(0, s * a, 0)
    # the thumb goes round the other side of the bar: each joint swings toward its place and stops when it touches
    A = np.eye(3)
    for q, (go, most) in enumerate(zip(((0.05, -0.62, -0.78), (0.50, -0.52, -0.69), (0.86, -0.34, -0.38)), thumb), 1):
        n = f"{k}HandThumb{q}"
        i = body.at[n]
        now = A @ unit(body.tail[i] - body.head[i])
        full = between(now, (s * go[0], go[1], go[2]))
        axis_, angle = _axis(full)
        mine = np.nonzero(W[:, [body.at[x] for x in (f"{k}HandThumb{r}" for r in range(max(q, 2), 5)) if x in body.at]].sum(1) > 0.6)[0]
        t = 0.0
        while t < most:
            body.R[n] = A.T @ spin(axis_, angle * (t + 0.05)) @ A
            if tree is not None and inside(tree, _pose(body, V, W, mine)) > sink * 2:
                break
            t += 0.05
        Q = spin(axis_, angle * t)
        body.R[n] = A.T @ Q @ A
        A = Q @ A
    return body


def _axis(R):
    """A turn as an axis and an angle."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v) / 2
    return (unit(v) if s > 1e-6 else np.array([1.0, 0, 0])), math.atan2(s, (np.trace(R) - 1) / 2)


def _pose(body, V, W, idx):
    X = np.zeros((len(idx), 3))
    for i, (R, t) in enumerate(body.world()):
        w = W[idx, i]
        if w.max(initial=0) > 1e-4:
            X += w[:, None] * (V[idx] @ R.T + t)
    return X
