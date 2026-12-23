"""What the monsters of the game are sculpted with: a shape held as distances on a grid (``Field``), cut into triangles, thinned, and its
finest detail painted onto the thin copy's textures.

A monster is one of the arcade's own bodies to begin with (it has its bones, and moves like it), and distance functions on top of
that: ribs, tendons, holes. Where the sculpture ends and the texture begins nobody sees: the bumps in the texture are measured from
the same sculpture.
"""
import math

import numpy as np

import kit
from kit import noise, unit


class Field:
    """How far every point of a box is from a skin (negative: inside), every ``step`` metres; farther off than ``reach`` it only says which side."""

    def __init__(self, lo, hi, step, reach=0.03):
        self.lo, self.step, self.reach = np.asarray(lo, float), step, reach
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / step).astype(int) + 1
        self.d = np.full(self.n, reach, np.float32)

    def points(self, I):
        return self.lo + I * self.step

    def fill(self, f, coarse=5, wide=0.004):
        """Works ``f`` out near the skin: first on every ``coarse``th point, then in all the blocks between them that the skin may pass
        through (or come nearer to than ``wide``)."""
        m = (self.n + coarse - 1) // coarse + 1
        I = np.stack(np.meshgrid(*[np.arange(k) for k in m], indexing="ij"), -1).reshape(-1, 3)
        far = f(self.lo + I * coarse * self.step).reshape(m)
        near = np.abs(far) < wide + 0.9 * coarse * self.step
        for ax in range(3):                                                                         # a block is wanted when any of its corners is
            near = near | np.roll(near, -1, ax)
        ins = far < 0
        J = np.nonzero(near[:-1, :-1, :-1])
        o = np.stack(np.meshgrid(*[np.arange(coarse)] * 3, indexing="ij"), -1).reshape(-1, 3)
        big = np.repeat(np.repeat(np.repeat(ins, coarse, 0), coarse, 1), coarse, 2)[:self.n[0], :self.n[1], :self.n[2]]
        self.d[big] = -self.reach
        K = (np.stack(J, 1)[:, None] * coarse + o).reshape(-1, 3)
        K = K[(K < self.n).all(1)]
        for part in np.array_split(K, max(1, len(K) // 400000)):
            self.d[tuple(part.T)] = np.clip(f(self.points(part)), -self.reach, self.reach)
        return self

    def at(self, P, order=1):
        from scipy.ndimage import map_coordinates
        return map_coordinates(self.d, ((np.asarray(P) - self.lo) / self.step).T, order=order, mode="nearest")

    def way(self, P, h=None):
        """The way out of the skin at P, of length 1."""
        h = h or self.step
        g = np.stack([self.at(P + np.eye(3)[k] * h) - self.at(P - np.eye(3)[k] * h) for k in range(3)], 1)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)

    def onto(self, P, N=None, steps=6, most=0.02):
        """P moved to the skin, along N (or straight there)."""
        X = np.array(P, float)
        for _ in range(steps):
            d = np.clip(self.at(X), -most, most)
            X -= d[:, None] * (N if N is not None else self.way(X))
        return X

    def mesh(self, crumbs=0.002):
        """The skin as points and triangles; pieces smaller than ``crumbs`` of the whole are left out."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from skimage.measure import marching_cubes
        V, F, _, _ = marching_cubes(self.d, 0.0, spacing=(self.step,) * 3)
        V, F = V + self.lo, F[:, ::-1]
        if kit.signed_volume(V, F) < 0:
            F = F[:, ::-1]
        e = np.concatenate([F[:, :2], F[:, 1:]])
        k = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False)[1]
        F = F[np.bincount(k[F[:, 0]])[k[F[:, 0]]] >= crumbs * len(F)]
        used, F = np.unique(F, return_inverse=True)
        return V[used], F.reshape(-1, 3)


class Solid:
    """A closed (or nearly closed) mesh as a distance function: smooth between its corners. ``V``: its corners, ``N``: which way is out."""

    def __init__(self, V, N, k=6):
        from scipy.spatial import cKDTree
        self.tree, self.V, self.N, self.k = cKDTree(V), np.asarray(V), np.asarray(N), k

    def __call__(self, P):
        P = np.asarray(P, float)
        d, i = self.tree.query(P, 1, workers=-1)
        side = ((P - self.V[i]) * self.N[i]).sum(1)
        out = np.where(side < 0, -d, d)                                                           # far off: from the nearest corner itself
        k = np.nonzero(d < 0.018)[0]
        if len(k):
            e, i = self.tree.query(P[k], self.k, workers=-1)
            w = 1 / (e ** 2 + 1e-7)
            flat = (np.einsum("ijk,ijk->ij", P[k][:, None] - self.V[i], self.N[i]) * w).sum(1) / w.sum(1)      # near it: from the planes of the nearest few
            t = np.clip((e[:, 0] - 0.006) / 0.012, 0, 1)
            out[k] = flat * (1 - t) + np.where(flat < 0, -e[:, 0], e[:, 0]) * t
        return out


class Work:
    """A shape made of many small ones, each put on the last where it is: what a sculpture is written as."""

    def __init__(self, base):
        self.base, self.marks = base, []

    def on(self, f, points, k=0.0, more=0.03, op=None):
        """Joins ``f`` on (or ``op``: kit.cut takes it away) as softly as ``k``; it matters only in a box round ``points``, ``more`` wider."""
        Q = np.asarray(points, float).reshape(-1, 3)
        self.marks.append((Q.min(0) - more, Q.max(0) + more, f, k, op or kit.join))
        return self

    def __call__(self, P, cell=0.11):
        P = np.asarray(P, float)
        d = self.base(P)
        key = np.floor(P / cell).astype(np.int64)
        key = (key[:, 0] + 512) * 1048576 + (key[:, 1] + 512) * 1024 + key[:, 2] + 512
        order = np.argsort(key, kind="stable")
        for part in np.split(order, np.nonzero(np.diff(key[order]))[0] + 1):
            Q, e = P[part], d[part]
            lo, hi = Q.min(0), Q.max(0)
            for a, b, f, k, op in self.marks:
                if (a > hi).any() or (b < lo).any():
                    continue
                i = np.nonzero(((Q > a) & (Q < b)).all(1))[0]
                if len(i):
                    e[i] = op(e[i], f(Q[i]), k)
            d[part] = e
        return d


def box_of(P, *points, more=0.0):
    """Which of P are in a box round ``points``."""
    Q = np.concatenate([np.asarray(q, float).reshape(-1, 3) for q in points])
    return np.nonzero(((P > Q.min(0) - more) & (P < Q.max(0) + more)).all(1))[0]


def together(*shapes, k=0.0):
    """Several distance functions as one."""
    def f(P):
        d = shapes[0](P)
        for g in shapes[1:]:
            d = kit.join(d, g(P), k)
        return d
    return f


def line(q, r):
    """A string through the points q, as thick at each as r says, one shape."""
    def f(P):
        a, ab = q[:-1], np.diff(q, axis=0)
        t = np.clip(((P[:, None] - a) * ab).sum(2) / ((ab * ab).sum(1) + 1e-12), 0, 1)
        d = np.linalg.norm(P[:, None] - a - t[..., None] * ab, axis=2) - (r[:-1] + (r[1:] - r[:-1]) * t)
        return d.min(1)
    return f


def bar(a, b, r, r2=None):
    return lambda P: kit.d_limb(P, a, b, r, r2)


def ball(c, r):
    return lambda P: kit.d_ball(P, c, r)


def smooth_body(V, F, levels=2):
    """Corners and ways out of the mesh subdivided until it is smooth."""
    bpy = kit.bpy
    me = bpy.data.meshes.new("smooth")
    me.from_pydata(np.asarray(V).tolist(), [], [tuple(int(i) for i in f) for f in F])
    ob = bpy.data.objects.new("smooth", me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("s", "SUBSURF")
    m.levels = m.render_levels = levels
    out = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    P, N = np.empty(len(out.vertices) * 3), np.empty(len(out.vertices) * 3)
    out.vertices.foreach_get("co", P)
    out.vertex_normals.foreach_get("vector", N)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return P.reshape(-1, 3), N.reshape(-1, 3)


def thinned(V, F, faces, keep):
    """The mesh in fewer triangles, but not so few where ``keep`` (0..1, one a corner) is high."""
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
    for level in range(1, 11):
        i = np.nonzero(np.round(keep * 10).astype(int) == level)[0]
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


# ---------------------------------------------------------------------------------------------------------------- textures

def apart(V, F, big):
    """The mesh to be unwrapped, in parts that get so much more of the picture (``big``: one number a triangle)."""
    X, G, at = [], np.zeros_like(F), 0
    for k in np.unique(big):
        i = np.nonzero(big == k)[0]
        used, inv = np.unique(F[i], return_inverse=True)
        X.append(V[used] * k + [0, 0, 3.0 * len(X)])
        G[i] = inv.reshape(-1, 3) + at
        at += len(used)
    return np.concatenate(X), G


def unwrap(V, F, margin=0.004, angle=66):
    """Texture coordinates for a mesh: (triangles, 3, 2), its patches packed into the square."""
    bpy = kit.bpy
    me = bpy.data.meshes.new("unwrap")
    me.from_pydata(np.asarray(V).tolist(), [], [tuple(int(i) for i in f) for f in F])
    ob = bpy.data.objects.new("unwrap", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="ANY", scale=True, margin_method="SCALED", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers[0].data.foreach_get("uv", uv)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return uv.reshape(-1, 3, 2)


class Sheet:
    """Which triangle every texel of a square texture belongs to, and where in it: what a texture is painted from."""

    def __init__(self, uv, size, spill=3):
        """uv: (triangles, 3, 2), v up. Texels up to ``spill`` outside a patch take after its rim, so that no seam shows."""
        self.size = size
        who = np.full((size, size), -1, np.int32)
        where = np.zeros((size, size, 3), np.float32)
        T = uv.copy()
        T[..., 1] = 1 - T[..., 1]
        T = T * size - 0.5
        lo, hi = np.floor(T.min(1)).astype(int), np.ceil(T.max(1)).astype(int)
        for i in range(len(T)):
            (x0, y0), (x1, y1) = np.maximum(lo[i], 0), np.minimum(hi[i], size - 1)
            if x1 < x0 or y1 < y0:
                continue
            a, b, c = T[i]
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9:
                continue
            x, y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            v = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
            w = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
            in_ = (v >= -1e-4) & (w >= -1e-4) & (v + w <= 1.0001)
            who[y[in_], x[in_]] = i
            where[y[in_], x[in_]] = np.stack([1 - v - w, v, w], -1)[in_]
        self.y, self.x = np.nonzero(who >= 0)
        self.tri, self.by = who[self.y, self.x], where[self.y, self.x].astype(float)
        from scipy.ndimage import distance_transform_edt
        d, (iy, ix) = distance_transform_edt(who < 0, return_indices=True)
        self.back = (iy, ix)
        self.full = float((who >= 0).mean())

    def of(self, A, F):
        """What each texel has of ``A``, given for every corner."""
        A = np.asarray(A, float)
        return np.einsum("ij,ij...->i...", self.by, A[np.asarray(F)[self.tri]])

    def picture(self, C, back=0.0):
        """The texels' values as a picture; the empty ones take after the nearest."""
        C = np.asarray(C, float)
        im = np.full((self.size, self.size) + C.shape[1:], back, np.float32)
        im[self.y, self.x] = C
        return im[self.back]


def corners(V, F, uv, N, eps=1e-5):
    """The mesh as the card wants it: a corner for every different (point, texture place). Returns points' numbers, uv, triangles."""
    F = np.asarray(F)
    key = np.concatenate([F.reshape(-1, 1), np.round(uv.reshape(-1, 2) / eps).astype(np.int64)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return F.reshape(-1)[first], uv.reshape(-1, 2)[first], inv.reshape(-1, 3)


def ways(V, F):
    """The way out at every corner, the triangles round it weighed by their angles there."""
    V, F = np.asarray(V, float), np.asarray(F)
    N = np.zeros_like(V)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = unit_rows(np.cross(b - a, c - a))
    for i, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        t = np.arccos(np.clip((unit_rows(q - p) * unit_rows(r - p)).sum(1), -1, 1))
        np.add.at(N, F[:, i], n * t[:, None])
    return unit_rows(N)


def unit_rows(A):
    return A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-12)


def bumps(N, M, along, across):
    """A glTF normal map's colours: the way ``M`` a texel should face, on a triangle that faces ``N`` there. ``along``: which way the
    texture's u grows on it, ``across``: which way its v does (up the picture). The game finds its own two from the picture's coordinates."""
    t = unit_rows(along - N * (along * N).sum(1, keepdims=True))
    b = unit_rows(across - N * (across * N).sum(1, keepdims=True))
    m = np.stack([(M * t).sum(1), (M * b).sum(1), np.maximum((M * N).sum(1), 0.05)], 1)
    return unit_rows(m) * 0.5 + 0.5


def axes(V, F, uv):
    """For every triangle the way its u and its v grow."""
    V, F = np.asarray(V, float), np.asarray(F)
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-14, 1e-14, r)[:, None]
    return unit_rows((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r), unit_rows((e2 * d1[:, :1] - e1 * d2[:, :1]) / r)


def open_sky(field, P, N, reach=0.12, steps=5):
    """How open the sculpture is at P: 1 on a bulge, toward 0 deep in a hole."""
    shut = np.zeros(len(P))
    for k in range(1, steps + 1):
        h = reach * (k / steps) ** 1.6
        shut += np.clip(h - field.at(P + N * h), 0, None) / h * 0.75 ** (k - 1)
    return np.clip(1 - shut / 2.2, 0, 1)
