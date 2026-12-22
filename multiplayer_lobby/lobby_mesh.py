"""
Meshes as the lobby's v2 characters are put together from them
(lobby_characters_v2.py and the clothes of lobby_wardrobe_v2.py): one
primitive of a GLB in numpy arrays, in the rig's rest pose, and what both
builders do to them - cut, joined, smoothed, their normals made again, their
nearest points and what lies over them found.

Needs numpy; scipy for what goes along a surface and Blender's mathutils (its
BVH trees) for what looks for one.
"""

import numpy as np


def item(part):
    """A part's item: its name up to a ~ or an @ (the game's Cosmetics.item)."""
    i, j = part.find("~"), part.find("@")
    k = i if j < 0 else j if i < 0 else min(i, j)
    return part if k < 0 else part[:k]


def slot_of(part):
    it = item(part)
    if it in ("body", "body_head"):
        return it
    return it.split("_")[0]


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Prim:
    """One primitive, in the rig's rest pose and world space (metres, y up)."""

    def __init__(self, pos, nrm, uv, joints, weights, idx, material, targets=None, names=None):
        self.pos, self.nrm, self.uv = pos, nrm, uv
        self.joints, self.weights, self.idx = joints, weights, idx
        self.material = material
        self.targets = targets or []        # [(dpos, dnrm)]
        self.names = names or []            # the targets' names

    def subset(self, tris):
        """The triangles tris (a boolean mask or indices) with only the vertices they use; targets that move
        none of those vertices are left out."""
        idx = self.idx[tris]
        used, inv = np.unique(idx.reshape(-1), return_inverse=True)
        p = Prim(self.pos[used], self.nrm[used], None if self.uv is None else self.uv[used],
                 self.joints[used], self.weights[used], inv.reshape(-1, 3), self.material)
        for (dp, dn), nm in zip(self.targets, self.names):
            if np.abs(dp[used]).max(initial=0) > 1e-7 or (dn is not None and np.abs(dn[used]).max(initial=0) > 1e-6):
                p.targets.append((dp[used], None if dn is None else dn[used]))
                p.names.append(nm)
        return p

    def copy(self, **new):
        """The same (its arrays shared), with what new gives instead."""
        p = Prim(self.pos, self.nrm, self.uv, self.joints, self.weights, self.idx, self.material,
                 list(self.targets), list(self.names))
        for k, v in new.items():
            setattr(p, k, v)
        return p

    def moved(self, pos):
        """The same with its points at pos, each normal turned as the surface round it turned."""
        nrm = np.einsum("vij,vj->vi", turn(surface_normals([self], self.pos), surface_normals([self], pos)), self.nrm)
        return self.copy(pos=pos, nrm=unit(nrm))

    def weld(self):
        """The same with the points that are the same in everything (where two cells of one piece met) as one."""
        key = np.concatenate([np.round(self.pos / 1e-6), np.round(self.nrm / 1e-3), np.round(self.uv / 1e-5),
                              self.joints, np.round(self.weights / 1e-4)], 1).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        p = Prim(self.pos[first], self.nrm[first], self.uv[first], self.joints[first], self.weights[first],
                 inv.reshape(-1)[self.idx], self.material)
        p.targets = [(dp[first], None if dn is None else dn[first]) for dp, dn in self.targets]
        p.names = list(self.names)
        return p

    @staticmethod
    def join(prims):
        """Several primitives as one (their targets, matched by name, side by side)."""
        off, idx = 0, []
        for p in prims:
            idx.append(p.idx + off)
            off += len(p.pos)
        out = Prim(np.concatenate([p.pos for p in prims]), np.concatenate([p.nrm for p in prims]),
                   np.concatenate([p.uv for p in prims]), np.concatenate([p.joints for p in prims]),
                   np.concatenate([p.weights for p in prims]), np.concatenate(idx), prims[0].material)
        names = []
        for p in prims:
            for n in p.names:
                if n not in names:
                    names.append(n)
        for n in names:
            dps, dns = [], []
            for p in prims:
                if n in p.names:
                    dp, dn = p.targets[p.names.index(n)]
                    dps.append(dp)
                    dns.append(dn if dn is not None else np.zeros_like(dp))
                else:
                    dps.append(np.zeros_like(p.pos))
                    dns.append(np.zeros_like(p.pos))
            out.targets.append((np.concatenate(dps), np.concatenate(dns)))
            out.names.append(n)
        return out


def turn(a, b):
    """The rotations (3x3 each) that take unit vectors a to unit vectors b the shortest way."""
    v = np.cross(a, b)
    c = (a * b).sum(1)
    k = 1.0 / np.maximum(1.0 + c, 1e-6)
    vx = np.zeros((len(a), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 0] = -v[:, 2], v[:, 1], v[:, 2]
    vx[:, 1, 2], vx[:, 2, 0], vx[:, 2, 1] = -v[:, 0], -v[:, 1], v[:, 0]
    R = np.eye(3)[None] + vx + np.einsum("vij,vjk->vik", vx, vx) * k[:, None, None]
    R[c < -0.999] = np.eye(3)
    return R


def welded(prims):
    """The points of prims (one after another), the same point in several parts (a cell's edge) or twice
    in one (a seam of its texture) taken as one: each point's index among those, how many there are,
    which of them are neighbours (a sparse matrix) and how many neighbours each has."""
    import scipy.sparse as sp
    P = np.concatenate([p.pos for p in prims])
    _, inv = np.unique(np.round(P / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = int(inv.max()) + 1
    rows, cols, off = [], [], 0
    for p in prims:
        t = inv[p.idx + off]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            rows += [t[:, a], t[:, b]]
            cols += [t[:, b], t[:, a]]
        off += len(p.pos)
    A = sp.coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    return inv, n, A, deg


def smooth_field(prims, d, passes=8):
    """d (a vector at each point of prims, one after another) smoothed along their surface: the same
    point in several parts (a cell's edge) counts once."""
    inv, n, A, deg = welded(prims)
    D = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(D, inv, d)
    np.add.at(cnt, inv, 1)
    D /= cnt[:, None]
    for _ in range(passes):
        D = 0.5 * D + 0.5 * (A @ D) / deg
    return D[inv]


def surface_normals(prims, pos):
    """The normal of the surface of prims (one after another) at each of their points, were they at pos:
    its triangles' round each point (the same point in several parts as one), by their areas."""
    inv, n, _, _ = welded(prims)
    offs = np.cumsum([0] + [len(p.pos) for p in prims])[:-1]
    I = np.concatenate([p.idx + o for p, o in zip(prims, offs)])
    a, b, c = pos[I[:, 0]], pos[I[:, 1]], pos[I[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros((n, 3))
    for k in range(3):
        np.add.at(N, inv[I[:, k]], fn)
    return unit(N[inv])


def tri_frames(p):
    a, b, c = p.pos[p.idx[:, 0]], p.pos[p.idx[:, 1]], p.pos[p.idx[:, 2]]
    centre = (a + b + c) / 3
    n = unit(p.nrm[p.idx[:, 0]] + p.nrm[p.idx[:, 1]] + p.nrm[p.idx[:, 2]])
    return a, b, c, centre, n


def adjacency(idx):
    """Each triangle's neighbours across its edges."""
    edges = {}
    for t, (a, b, c) in enumerate(idx):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(e), max(e)), []).append(t)
    nb = [[] for _ in range(len(idx))]
    for ts in edges.values():
        for t in ts:
            nb[t].extend(u for u in ts if u != t)
    return nb


def pieces(p, at_seams=False):
    """The connected pieces of prim p: each triangle's piece, and how many there are, the largest first. Points
    at the same place are one, unless it is to come apart at_seams, where they are doubled."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    t = p.idx
    if not at_seams:
        _, inv = np.unique(np.round(p.pos / 1e-5).astype(np.int64), axis=0, return_inverse=True)
        t = inv.reshape(-1)[p.idx]
    n = int(t.max()) + 1
    A = sp.coo_matrix((np.ones(2 * len(t)), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(n, n))
    of = connected_components(A, directed=False)[1][t[:, 0]]
    order = np.argsort(-np.bincount(of, minlength=of.max() + 1), kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[of], int((np.bincount(of) > 0).sum())


def blend(p, corners, share):
    """New points of prim p, each between three of its own (corners, their indices) as share says (0..1 of each):
    their places, normals, texture places, bones and weights (the four strongest)."""
    n = int(p.joints.max()) + 1
    w = np.zeros((len(corners), n))
    for c in range(3):
        for j in range(4):
            np.add.at(w, (np.arange(len(corners)), p.joints[corners[:, c], j]),
                      share[:, c] * p.weights[corners[:, c], j])
    joints = np.argsort(-w, axis=1, kind="stable")[:, :4]
    weights = np.take_along_axis(w, joints, 1)
    mix = lambda a: (a[corners] * share[:, :, None]).sum(1)  # noqa: E731
    return mix(p.pos), unit(mix(p.nrm)), mix(p.uv), joints, weights / weights.sum(1, keepdims=True)


def split(p, longest):
    """Prim p with each of its edges longer than longest halved, again and again until there are none: its triangles
    in two, three or four, as many of their edges as are."""
    while True:
        i = p.idx
        e, at = np.unique(np.sort(np.stack([i, np.roll(i, -1, 1)], 2), 2).reshape(-1, 2), axis=0, return_inverse=True)
        long = np.linalg.norm(p.pos[e[:, 0]] - p.pos[e[:, 1]], axis=1) > longest
        if not long.any():
            return p
        mid = np.where(long, len(p.pos) - 1 + np.cumsum(long), -1)[at.reshape(-1, 3)]     # (between 01, 12, 20)
        e = e[long]
        new = blend(p, np.c_[e, e[:, 0]], np.tile([0.5, 0.5, 0.0], (len(e), 1)))
        both = [np.concatenate([x, y]) for x, y in zip((p.pos, p.nrm, p.uv, p.joints, p.weights), new)]
        # each triangle turned so that its one long edge comes first, or its one short edge last
        halved = mid >= 0
        n = halved.sum(1)
        first = np.where(n == 1, halved.argmax(1), np.where(n == 2, halved.argmin(1) + 1, 0))
        order = (first[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(i, order, 1).T
        ab, bc, ca = np.take_along_axis(mid, order, 1).T
        into = {0: [(a, b, c)], 1: [(a, ab, c), (ab, b, c)], 2: [(ab, b, bc), (a, ab, bc), (a, bc, c)],
                3: [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]}
        p = Prim(*both, np.concatenate([np.stack(t, 1)[n == k] for k, ts in into.items() for t in ts]), p.material)


def cut(p, over):
    """Prim p cut in two where over (how far each of its points is over the cut) is nothing: (what is under it, what
    is over it)."""
    up = over[p.idx] > 0
    n = up.sum(1)
    through = (n == 1) | (n == 2)
    t = p.idx[through]
    lone = (up[through] == (n[through] == 1)[:, None]).argmax(1)        # its corner that is alone on its side
    a, b, c = (np.take_along_axis(t, ((lone + k) % 3)[:, None], 1)[:, 0] for k in range(3))
    e, at = np.unique(np.sort(np.concatenate([np.c_[a, b], np.c_[a, c]]), axis=1), axis=0, return_inverse=True)
    ab, ac = at.reshape(2, -1) + len(p.pos)
    f = over[e[:, 0]] / (over[e[:, 0]] - over[e[:, 1]])
    new = blend(p, np.c_[e, e[:, 0]], np.c_[1 - f, f, np.zeros(len(f))])
    both = [np.concatenate([x, z]) for x, z in zip((p.pos, p.nrm, p.uv, p.joints, p.weights), new)]
    tip, rest, tip_up = np.c_[a, ab, ac], np.stack([np.c_[ab, b, c], np.c_[ab, c, ac]], 1), n[through] == 1
    above = np.concatenate([p.idx[n == 3], tip[tip_up], rest[~tip_up].reshape(-1, 3)])
    below = np.concatenate([p.idx[n == 0], tip[~tip_up], rest[tip_up].reshape(-1, 3)])
    return tuple(Prim(*both, idx, p.material).subset(slice(None)) for idx in (below, above))


def bvh(prims, keep=None):
    """Blender's tree of the triangles of prims (keep: of those of them alone, a mask over them all), for
    rays; None if there are none."""
    from mathutils.bvhtree import BVHTree
    P = np.concatenate([p.pos for p in prims])
    off, idx = 0, []
    for p in prims:
        idx.append(p.idx + off)
        off += len(p.pos)
    idx = np.concatenate(idx)
    if keep is not None:
        idx = idx[keep]
    if not len(idx):
        return None
    return BVHTree.FromPolygons([tuple(v) for v in P], [tuple(t) for t in idx], all_triangles=True)


def along(tree, origin, direction, far):
    """How far along a ray each surface of tree it goes through is, nearest first."""
    from mathutils import Vector
    o, d = Vector(origin), Vector(direction)
    out, at = [], 0.0
    while at < far:
        hit = tree.ray_cast(o + d * at, d, far - at)
        if hit[0] is None:
            break
        out.append((hit[0] - o).length)
        at = out[-1] + 1e-5
    return out
