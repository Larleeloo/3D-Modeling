"""What the looter-shooter's models and target pictures are put together from (run with Blender's Python).

  Piece      many small parts in one model: blocks with worn edges, turned shapes, tubes, ribs swept along an arch,
             each part with a number of its own ("seed") that shifts and tints its texture, so no two blocks match
  arches     points along pointed and round arches, half arches for vaults
  surface    a material from one of surfaces.py's surfaces: bumps, wear on the edges, moss on top, grime in corners, wet
  light      candles, lamps, the moon
  picture    renders with Cycles, held to what the game's own renderer can do, and finished as the game finishes a frame
             (bloom, its exposure and its ACES curve)

Models are in metres, z up, and count their triangles (triangles()) against LIMITS, the sizes the style guide allows.
"""
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTURES = os.environ.get("LOOTER_TEXTURES", os.path.join(HERE, "textures"))
T0 = time.time()

# the most triangles each kind of model may have, seen from near by (the style guide's table; "wall" is one piece 4 m long)
LIMITS = {"wall": 3000, "column": 3500, "prop": 1500, "large prop": 3000, "showpiece": 8000, "tree": 24000, "monster": 25000, "boss": 60000,
          "gun": 20000, "gun on the ground": 4000, "arms": 17000, "player": 25000, "far": 1000}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def asked(name):
    """What the command line asks of a picture script: [out.jpg] [width] [samples]. Unless told, it writes to work/ here, which git skips."""
    a = sys.argv[1:]
    out = os.path.abspath(a[0] if a else os.path.join(HERE, "work", name + ".jpg"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    numbers = [int(v) for v in a[1:3] if v.isdigit()]
    return out, *numbers, *(1920, 128)[len(numbers):]


def fresh():
    _IMAGES.clear()                                                                           # (they go with the scene they were in)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


# ------------------------------------------------------------------------------------------------- shapes in arrays

def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def rot(rx=0.0, ry=0.0, rz=0.0):
    """Turns about x, then y, then z (radians), as a 3x3 for row vectors: P @ rot(...).T is P turned."""
    return np.array(Matrix.Rotation(rz, 3, "Z") @ Matrix.Rotation(ry, 3, "Y") @ Matrix.Rotation(rx, 3, "X"))


def _across(V, F, first=False):
    """Each face's way out, as long as twice its area, in one go for all with as many corners. first: only of its first three corners."""
    V, out, n = np.asarray(V, float), np.zeros((len(F), 3)), np.fromiter((len(f) for f in F), np.int64, len(F))
    for k in np.unique(n):
        which = np.flatnonzero(n == k)
        p = V[np.array([F[i][:3] if first else F[i] for i in which], np.int64)]
        a, b = p[:, 1:-1] - p[:, :1], p[:, 2:] - p[:, :1]
        out[which] = np.stack([(a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]).sum(1), (a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]).sum(1),
                               (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(1)], 1)
    return out


def _spread(n, F, way):
    """What each face says, added up at its corners: n of them."""
    count = np.fromiter((len(f) for f in F), np.int64, len(F))
    at = np.fromiter((i for f in F for i in f), np.int64, int(count.sum()))
    of = np.repeat(way, count, 0)
    return np.stack([np.bincount(at, of[:, k], n) for k in range(3)], 1)


def _cube():
    corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    idx = {c: i for i, c in enumerate(corners)}
    faces, edge = [], []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s in (-1, 1):
            ring = []
            for sb, sc in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                k = [0, 0, 0]
                k[a], k[b], k[c] = s, sb, sc
                ring.append(idx[tuple(k)] * 3 + a)
            faces.append(tuple(ring if s > 0 else ring[::-1]))
            edge.append(0.0)
        for sb in (-1, 1):
            for sc in (-1, 1):
                p, q = [0, 0, 0], [0, 0, 0]
                p[a], p[b], p[c] = -1, sb, sc
                q[a], q[b], q[c] = 1, sb, sc
                i, j = idx[tuple(p)] * 3, idx[tuple(q)] * 3
                quad = (i + b, j + b, j + c, i + c)
                faces.append(quad if sb * sc < 0 else quad[::-1])
                edge.append(1.0)
    for c, i in idx.items():
        tri = (i * 3, i * 3 + 1, i * 3 + 2)
        faces.append(tri if c[0] * c[1] * c[2] > 0 else tri[::-1])
        edge.append(1.0)
    return np.array(corners, float), faces, edge


_CORNERS, _BOX_FACES, _BOX_EDGE = _cube()


def box(size, bevel=0.015, chips=0.0, rng=None):
    """A block with its edges cut off (44 triangles). chips: how often a corner is broken further back."""
    h = np.asarray(size, float) / 2
    b = np.full(8, min(bevel, 0.45 * h.min()))
    if chips and rng is not None:
        b = np.minimum(b * np.where(rng.random(8) < chips, rng.uniform(1.6, 4.5, 8), rng.uniform(0.7, 1.3, 8)), 0.45 * h.min())
    V, N = np.zeros((24, 3)), np.zeros((24, 3))
    for a in range(3):
        V[a::3] = _CORNERS * (h - b[:, None])
        V[a::3, a] = _CORNERS[:, a] * h[a]
        N[a::3, a] = _CORNERS[:, a]
    return V, _BOX_FACES, _BOX_EDGE, N


def lathe(profile, n=16, turn=0.0, squash=None):
    """A turned shape: (radius, height) points from the bottom up, spun round z."""
    p = np.asarray(profile, float)
    ang = turn + 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.cos(ang), np.sin(ang)], 1)
    V = np.concatenate([np.concatenate([ring * r, np.full((n, 1), z)], 1) for r, z in p])
    if squash is not None:
        V[:, :2] *= squash
    F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(p) - 1) for j in range(n)]
    if p[0, 0] > 1e-6:
        F.append(tuple(range(n))[::-1])
    if p[-1, 0] > 1e-6:
        F.append(tuple((len(p) - 1) * n + j for j in range(n)))
    return V, F


def frames(path):
    """A forward, a side and an up along a path that do not twist."""
    P = np.asarray(path, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    side = np.cross(T[0], (0, 0, 1))
    if np.linalg.norm(side) < 1e-3:
        side = np.cross(T[0], (0, 1, 0))
    S = [unit(side)]
    for i in range(1, len(P)):
        s = S[-1] - T[i] * (S[-1] @ T[i])
        S.append(unit(s))
    S = np.array(S)
    return T, S, np.cross(S, T)


def tube(path, radius, n=8, ends=True):
    """A tube along a path; radius may change along it. Texture runs along its length."""
    P = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius, float), (len(P),))
    _, S, U = frames(P)
    a = 2 * np.pi * np.arange(n) / n
    V = np.concatenate([P[i] + r[i] * (np.cos(a)[:, None] * S[i] + np.sin(a)[:, None] * U[i]) for i in range(len(P))])
    F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + (j + 1) % n, i * n + (j + 1) % n) for i in range(len(P) - 1) for j in range(n)]
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    w = 2 * np.pi * r.mean() / n                                      # one width all along, so the grain does not slant
    UV = [[(j * w, along[i]), (j * w, along[i + 1]), ((j + 1) * w, along[i + 1]), ((j + 1) * w, along[i])] for i in range(len(P) - 1) for j in range(n)]
    if ends:
        F += [tuple(range(n)), tuple((len(P) - 1) * n + j for j in range(n))[::-1]]
        UV += [[(0, 0)] * n] * 2
    return V, F, UV


def sweep(section, path, up=(0, 0, 1), ends=True):
    """A cross section (x across, y up; anticlockwise) drawn along a path, sharp along its corners."""
    P, sec = np.asarray(path, float), np.asarray(section, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    S = np.cross(T, np.asarray(up, float))
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    U = np.cross(S, T)
    V, F, k = [], [], len(sec)
    for e in range(k):
        a, b = sec[e], sec[(e + 1) % k]
        at = len(V) * 1
        rows = []
        for i in range(len(P)):
            rows.append(P[i] + a[0] * S[i] + a[1] * U[i])
            rows.append(P[i] + b[0] * S[i] + b[1] * U[i])
        V += rows
        F += [(at + 2 * i, at + 2 * i + 2, at + 2 * i + 3, at + 2 * i + 1) for i in range(len(P) - 1)]
    if ends:
        for i, flip in ((0, True), (len(P) - 1, False)):
            at = len(V)
            V += [P[i] + s[0] * S[i] + s[1] * U[i] for s in sec]
            ring = tuple(range(at, at + k))
            F.append(ring if flip else ring[::-1])
    return np.array(V), F


def noise(P, scale=1.0, octaves=3, seed=0):
    """Smooth noise at points (about -1..1): sums of waves in random directions, enough to roughen a shape."""
    rng = np.random.default_rng(seed)
    P, out, amp = np.asarray(P, float) * scale, 0.0, 1.0
    for o in range(octaves):
        d = rng.normal(size=(7, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a = rng.uniform(0, 6.283, 7)
        w = np.sin(P @ d.T * rng.uniform(0.8, 1.25, 7) * 2 ** o * 2.2 + a + 1.3 * np.sin(P @ np.roll(d, 1, 0).T * 2 ** o * 1.7 + a[::-1]))
        out = out + amp * w.mean(1) * 1.9
        amp *= 0.5
    return out / 1.5


def rock(size, seed=0, detail=2, rough=0.28, flats=5):
    """A broken stone: a ball with planes struck off it."""
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=detail, radius=1.0)
    bm.verts.index_update()
    V, F = np.array([v.co[:] for v in bm.verts]), [tuple(v.index for v in f.verts) for f in bm.faces]
    bm.free()
    rng = np.random.default_rng(seed)
    V *= 1 + rough * noise(V, 1.1, 3, seed)[:, None]
    for _ in range(flats):
        d = unit(rng.normal(size=3))
        far = V @ d - rng.uniform(0.45, 0.8)
        V -= np.maximum(far, 0)[:, None] * d * 0.92
    return V * np.asarray(size, float) / 2, F


def carve(f, lo, hi, step, faces=None, crumbs=0.01):
    """A solid from a distance function (negative inside), as points and triangles; ``faces``: thinned to about so many."""
    from skimage.measure import marching_cubes
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ax = [np.arange(lo[i], hi[i] + step, step) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    d = np.concatenate([f(part.reshape(-1, 3)).reshape(part.shape[:3]) for part in np.array_split(G, max(1, len(ax[0]) // 12))])
    V, F, _, _ = marching_cubes(d, 0.0, spacing=(step,) * 3)
    V, F = V + lo, F[:, ::-1]
    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, :2], F[:, 1:]])
    k = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False)[1]
    big = np.bincount(k[F[:, 0]])                                        # crumbs of the noise go
    keep = big[k[F[:, 0]]] >= crumbs * len(F)
    if not keep.all():
        F = F[keep]
        used, F = np.unique(F, return_inverse=True)
        V, F = V[used], F.reshape(-1, 3)
    return thin(V, F, faces) if faces and faces < len(F) else (V, [tuple(int(i) for i in t) for t in F])


def signed_volume(V, F):
    V = np.asarray(V, float)
    return float((V[np.fromiter((f[0] for f in F), np.int64, len(F))] * _across(V, F)).sum()) / 6


def thin(V, F, faces):
    """The same shape in fewer triangles (Blender's decimate)."""
    me = bpy.data.meshes.new("thin")
    me.from_pydata(np.asarray(V).tolist(), [], [tuple(int(i) for i in f) for f in F])
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio = faces / max(1, sum(len(f) - 2 for f in F))
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out = ev.to_mesh()
    V2, F2 = np.array([v.co[:] for v in out.vertices]), [tuple(p.vertices) for p in out.polygons]
    ev.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return V2, F2


# distance functions to carve with: P is n points, the answer n distances, negative inside

def d_ball(P, c, r):
    """A ball, or an egg when r is three numbers (roughly right close to its skin)."""
    r = np.broadcast_to(np.asarray(r, float), (3,))
    q = (P - np.asarray(c, float)) / r
    k = np.linalg.norm(q, axis=1)
    return k * (k - 1) / (np.linalg.norm(q / r, axis=1) + 1e-9)


def d_limb(P, a, b, ra, rb=None):
    """A bar from a to b with round ends, thicker at one end if rb differs."""
    a, b, rb = np.asarray(a, float), np.asarray(b, float), ra if rb is None else rb
    ab = b - a
    t = np.clip((P - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(P - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


def d_box(P, c, half, r=0.0, turn=None):
    q = P - np.asarray(c, float)
    if turn is not None:
        q = q @ (rot(*turn) if np.ndim(turn) == 1 else np.asarray(turn))
    q = np.abs(q) - np.asarray(half, float) + r
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def join(a, b, k=0.0):
    """Both solids, melted together over a distance k."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cut(a, b, k=0.0):
    """a with b taken out of it."""
    return -join(-a, b, k)


def inset(poly, d):
    """An outline (anticlockwise) drawn in by d, its corners kept."""
    P = np.asarray(poly, float)
    e = np.roll(P, -1, 0) - P
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    n = np.stack([-e[:, 1], e[:, 0]], 1)                              # into the shape
    m = np.roll(n, 1, 0)
    return P + (n + m) * (d / np.maximum(1 + (n * m).sum(1), 0.35))[:, None]


def slab(outline, thick, bevel=0.003, steps=2):
    """An outline (across, up) cut from a plate ``thick`` deep, its edges rounded: faces -y and +y. V, F, normals, edges."""
    P = np.asarray(outline, float)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    P = P if area > 0 else P[::-1]
    n, h = len(P), thick / 2
    b = min(bevel, h * 0.9)
    a = np.linspace(0, np.pi / 2, steps + 1)
    rings = [(inset(P, b * (1 - math.sin(t))), h - b * (1 - math.cos(t))) for t in a]       # from the flat out to the side
    layers = [(r, -y) for r, y in rings] + [(r, y) for r, y in rings[::-1]]
    V = np.concatenate([np.stack([r[:, 0], np.full(n, y), r[:, 1]], 1) for r, y in layers])
    F, E = [tuple(range(n))], [0.0]
    for k in range(len(layers) - 1):
        for i in range(n):
            j = (i + 1) % n
            F.append((k * n + i, (k + 1) * n + i, (k + 1) * n + j, k * n + j))
            E.append(0.0 if k == steps else 1.0)
    F.append(tuple(range((len(layers) - 1) * n, len(layers) * n))[::-1])
    E.append(0.0)
    # normals: flat on the big faces, turning over the edge, sharp at the outline's corners past 35 degrees
    VV, FF, NN = [], [], []
    side = np.roll(P, -1, 0) - P
    side = np.stack([side[:, 1], -side[:, 0]], 1) / (np.linalg.norm(side, axis=1, keepdims=True) + 1e-12)
    corner = lambda i, j: unit(side[i] + side[j]) if side[i] @ side[j] > 0.82 else side[j]
    tilt = np.concatenate([np.stack([np.sin(a), -np.cos(a)], 1), np.stack([np.sin(a[::-1]), np.cos(a[::-1])], 1)])
    for f, e in zip(F, E):
        if len(f) == n and f in (F[0], F[-1]):
            nn = [np.array([0, -1.0 if f is F[0] or f == F[0] else 1.0, 0])] * n
        else:
            i = f[0] % n
            out0, out1 = corner((i - 1) % n, i), corner((i + 1) % n, i)
            nn = []
            for v in f:
                o, (s, c) = (out0 if v % n == i else out1), tilt[v // n]
                nn.append(np.array([o[0] * s, c, o[1] * s]))
        FF.append(tuple(range(len(VV), len(VV) + len(f))))
        VV += [V[v] for v in f]
        NN += nn
    return np.array(VV), FF, np.array(NN), E


def loft(rings, close=True):
    """A skin over rings of points (each the same number, anticlockwise seen from the far end looking back)."""
    n = len(rings[0])
    V = np.concatenate([np.asarray(r, float) for r in rings])
    F = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(len(rings) - 1) for i in range(n)]
    along = np.concatenate([[0], np.cumsum([np.linalg.norm(np.mean(rings[k + 1], 0) - np.mean(rings[k], 0)) for k in range(len(rings) - 1)])])
    w = np.mean([np.linalg.norm(np.roll(r, -1, 0) - r, axis=1).sum() for r in map(np.asarray, rings)]) / n
    UV = [[(i * w, along[k]), ((i + 1) * w, along[k]), ((i + 1) * w, along[k + 1]), (i * w, along[k + 1])] for k in range(len(rings) - 1) for i in range(n)]
    if close:
        F += [tuple(range(n))[::-1], tuple(range((len(rings) - 1) * n, len(rings) * n))]
        UV += [[(0, 0)] * n] * 2
    if signed_volume(V, F) < 0:
        F, UV = [f[::-1] for f in F], [u[::-1] for u in UV]
    return V, F, UV


def pointed(width, rise, n=12):
    """A pointed arch over 0..width: points up one side and down the other, (across, up)."""
    half = half_arch(width, rise, n)
    return np.concatenate([half, (np.array([width, 0]) + half[::-1] * [-1, 1])[1:]])


def half_arch(width, rise, n=12):
    """The first half of a pointed arch (of a round one when rise is half the width), from the ground to its top."""
    if rise < width / 2:
        x = np.linspace(0, width / 2, n)                              # flatter than round: part of an ellipse
        return np.stack([x, rise * np.sqrt(np.clip(1 - ((x - width / 2) / (width / 2)) ** 2, 0, 1))], 1)
    r = (width * width / 4 + rise * rise) / width
    top = math.atan2(rise, r - width / 2)
    a = np.linspace(0, top, n)
    return np.stack([r - r * np.cos(a), r * np.sin(a)], 1)


# ------------------------------------------------------------------------------------------------- many parts, one model

def remember(name, what):
    """Keeps something with the scene (to_game.py reads it back): anything json can write."""
    import json
    bpy.context.scene[name] = json.dumps(what)


class Piece:
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(seed)
        self.V, self.F, self.N, self.UV = [], [], [], []
        self.seed, self.edge, self.mat, self.rim = [], [], [], []
        self.count = 0

    def add(self, V, F, mat=0, at=(0, 0, 0), turn=None, scale=1.0, N=None, UV=None, edge=None, seed=None, flat=False, rim=None):
        """Puts a shape in: turned by ``turn`` (3x3 or three angles), then moved to ``at``. flat: no smoothing."""
        V = np.asarray(V, float) * scale
        if flat and N is None:
            way = _across(V, F, True)
            way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-12
            begin = [0, *np.cumsum([len(f) for f in F]).tolist()]
            V, N = V[[i for f in F for i in f]], np.repeat(way, np.diff(begin), 0)
            F = [tuple(range(a, b)) for a, b in zip(begin[:-1], begin[1:])]
        elif N is None:
            N = _spread(len(V), F, _across(V, F))
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        if turn is not None:
            R = rot(*turn) if np.ndim(turn) == 1 else np.asarray(turn)
            V, N = V @ R.T, N @ R.T
        V = V + np.asarray(at, float)
        self.V.append(V)
        self.N.append(N)
        self.rim.append(np.zeros(len(V)) if rim is None else np.asarray(rim, float))
        self.F += [tuple(i + self.count for i in f) for f in F]
        self.count += len(V)
        s = self.rng.random() if seed is None else seed
        self.seed += [s] * len(F)
        self.edge += list(edge) if edge is not None else [0.0] * len(F)
        self.mat += [mat] * len(F)
        self.UV += UV if UV is not None else [None] * len(F)
        return self

    def cut(self):
        """Where in its picture the next piece of wood is cut from: no two boards have the same grain."""
        return np.array([self.count * 0.381966 % 1, self.count * 0.618034 % 1]) * 1.5

    def block(self, size, at, bevel=0.015, turn=None, mat=0, chips=0.25, seed=None):
        V, F, e, N = box(size, bevel, chips, self.rng)
        # (if it is of wood, the grain runs along it)
        off, long, UV = self.cut(), int(np.argmax(size)), []
        for f in F:
            k = int(np.argmax(np.abs(N[list(f)].sum(0))))
            v = long if long != k else max((i for i in range(3) if i != k), key=lambda i: size[i])
            u = 3 - k - v
            UV.append([(V[c, u] + off[0], V[c, v] + off[1]) for c in f])
        return self.add(V, F, mat, at, turn, N=N, edge=e, seed=seed, UV=UV)

    def turned(self, profile, at=(0, 0, 0), n=16, mat=0, turn=None, spin=0.0, flat=False, seed=None, squash=None):
        V, F = lathe(profile, n, spin, squash)
        off, r, UV = self.cut(), max(abs(q[0]) for q in profile), []
        t = np.arctan2(V[:, 1], V[:, 0])
        for f in F:
            a = np.array([t[c] for c in f])
            a = a[0] + (a - a[0] + np.pi) % (2 * np.pi) - np.pi
            UV.append([(b * r + off[0], V[c, 2] + off[1]) for b, c in zip(a, f)])
        return self.add(V, F, mat, at, turn, flat=flat, seed=seed, UV=UV)

    def tube(self, path, radius, n=8, mat=0, seed=None, ends=True):
        V, F, UV = tube(path, radius, n, ends)
        return self.add(V, F, mat, UV=UV, seed=seed)

    def slab(self, outline, thick, bevel=0.003, at=(0, 0, 0), turn=None, mat=0, steps=2, seed=None):
        V, F, N, E = slab(outline, thick, bevel, steps)
        off = self.cut()
        return self.add(V, F, mat, at, turn, N=N, edge=E, seed=seed, UV=[[(V[c, 0] + V[c, 1] + off[0], V[c, 2] + off[1]) for c in f] for f in F])

    def loft(self, rings, mat=0, at=(0, 0, 0), turn=None, seed=None):
        V, F, UV = loft(rings)
        return self.add(V, F, mat, at, turn, UV=UV, seed=seed)

    def rib(self, section, path, mat=0, joints=0, up=(0, 0, 1), gap=0.004, core=False):
        """A moulding along a path, cut into ``joints`` stones; core: nobody sees through between them."""
        P = np.asarray(path, float)
        if core:
            self.rib(np.asarray(section) * 0.92, P, mat, up=up)
        if joints < 2:
            V, F = sweep(section, P, up)
            off, sec, m = self.cut(), np.asarray(section, float), len(P)
            round_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(sec, -1, 0) - sec, axis=1))])
            far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            strips = 2 * m * len(sec)                                                                 # (sweep gives each strip two points for each of the path's)
            UV = [[(round_[c // (2 * m) + c % 2] + off[0], far[c % (2 * m) // 2] + off[1]) if c < strips else (off[0], off[1]) for c in f] for f in F]
            return self.add(V, F, mat, flat=False, N=_facet(V, F), UV=UV)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        cuts = np.linspace(0, cum[-1], joints + 1)
        for a, b in zip(cuts[:-1], cuts[1:]):
            inside = cum[(cum > a + gap * 2) & (cum < b - gap * 2)]
            s = np.concatenate([[a + gap], inside, [b - gap]])
            Q = np.stack([np.interp(s, cum, P[:, i]) for i in range(3)], 1)
            V, F = sweep(np.asarray(section) * self.rng.uniform(0.985, 1.015), Q, up)
            self.add(V, F, mat, N=_facet(V, F))
        return self

    def triangles(self):
        return sum(len(f) - 2 for f in self.F)

    def make(self, name, mats, at=(0, 0, 0), turn=None):
        """The model as an object, with its materials."""
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(self.V).tolist(), [], self.F)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.array(self.mat, np.int32))
        me.attributes.new("seed", "FLOAT", "FACE").data.foreach_set("value", np.array(self.seed, np.float32))
        me.attributes.new("edge", "FLOAT", "FACE").data.foreach_set("value", np.array(self.edge, np.float32))
        rim = np.concatenate(self.rim)
        if rim.any():
            me.attributes.new("rim", "FLOAT", "POINT").data.foreach_set("value", rim.astype(np.float32))
        if any(u is not None for u in self.UV):
            uv = me.uv_layers.new(name="uv")
            flat = np.array([c for f, u in zip(self.F, self.UV) for c in (u if u is not None else [(0, 0)] * len(f))], np.float32)
            uv.data.foreach_set("uv", flat.ravel())
        me.polygons.foreach_set("use_smooth", np.ones(len(self.F), bool))
        me.normals_split_custom_set_from_vertices(np.concatenate(self.N).tolist())
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = at
        if turn is not None:
            ob.rotation_euler = turn
        return ob


def _facet(V, F):
    """Normals for swept shapes: smooth along the path, sharp across it (each strip has its own points)."""
    way = _across(V, F)
    four = np.fromiter((len(f) == 4 for f in F), bool, len(F))
    way[four] = _across(V, F, True)[four]
    N = _spread(len(V), F, way)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def triangles(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def wall(p, width, height, at=(0, 0, 0), turn=None, course=0.42, deep=0.35, holes=(), bevel=0.018, mat=0, rough=0.02):
    """Courses of stones in the x-z plane, face toward -y. holes: (x0, x1, z0, z1) left open, on the course lines."""
    R = np.eye(3) if turn is None else rot(*turn)
    rows = max(1, int(round(height / course)))
    h = height / rows
    for r in range(rows):
        z0, z1 = r * h, (r + 1) * h
        spans, x = [], 0.0
        inside = [(a, b) for a, b, c, d in holes if z0 + h / 2 > c and z0 + h / 2 < d]
        free, x = [], 0.0
        for a, b in sorted(inside):
            free.append((x, a))
            x = b
        free.append((x, width))
        for a, b in free:
            if b - a < 0.05:
                continue
            n = max(1, int(round((b - a) / 0.75)))
            cuts = np.linspace(a, b, n + 1)
            if n > 1:
                cuts[1:-1] += p.rng.uniform(-0.14, 0.14, n - 1) + (0.18 if r % 2 else -0.10)
            spans += list(zip(cuts[:-1], cuts[1:]))
        for a, b in spans:
            g = 0.006
            c = np.array([(a + b) / 2, deep / 2 + p.rng.uniform(-rough, rough), (z0 + z1) / 2])
            p.block((b - a - g, deep, h - g), c @ R.T + np.asarray(at, float), bevel * p.rng.uniform(0.7, 1.4), R @ rot(p.rng.normal(0, 0.004), 0, p.rng.normal(0, 0.006)), mat)
    return p


# ------------------------------------------------------------------------------------------------- materials

_IMAGES = {}


def image(path, data=False):
    if path not in _IMAGES:
        img = bpy.data.images.load(path)
        img.colorspace_settings.name = "Non-Color" if data else "sRGB"
        _IMAGES[path] = img
    return _IMAGES[path]


class Nodes:
    """Shorthand for wiring a material: n("ShaderNodeMath", operation="ADD", _0=a, _1=b) gives the node."""

    def __init__(self, tree):
        self.tree = tree

    def __call__(self, kind, **kw):
        node = self.tree.nodes.new(kind)
        for k, v in kw.items():
            if k.startswith("_"):
                key = k[1:]
                s = node.inputs[int(key)] if key.isdigit() else node.inputs[key.replace("_", " ")]
                if hasattr(v, "outputs"):
                    v = v.outputs[0]
                if isinstance(v, bpy.types.NodeSocket):
                    self.tree.links.new(v, s)
                else:
                    s.default_value = v
            else:
                setattr(node, k, v)
        return node

    def math(self, op, a, b=0.0, clamp=False):
        return self("ShaderNodeMath", operation=op, use_clamp=clamp, _0=a, _1=b)

    def mix(self, t, a, b, mode="MIX"):
        node = self.tree.nodes.new("ShaderNodeMix")
        node.data_type, node.blend_type, node.clamp_factor = "RGBA", mode, True
        for s, v in ((node.inputs[0], t), (node.inputs[6], a), (node.inputs[7], b)):
            v = v.outputs[0] if hasattr(v, "outputs") else v
            if isinstance(v, bpy.types.NodeSocket):
                self.tree.links.new(v, s)
            else:
                s.default_value = v if not (isinstance(v, tuple) and len(v) == 3) else (*v, 1)
        return node.outputs[2]

    def range(self, v, a, b, c=0.0, d=1.0, smooth=True):
        node = self("ShaderNodeMapRange", _0=v, _1=a, _2=b, _3=c, _4=d)
        node.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        return node


def surface(name, key, uv=False, tint=(1, 1, 1), vary=0.22, bump=1.0, rough=1.0, wet=0.0, moss=0.0, dust=0.0, grime=0.5,
            wear=0.35, scale=1.0, glow=None, metal=None, low=0.0, blend=0.2, fray=0.0, crease=0.0):
    """A material from one of surfaces.py's surfaces.

    uv      the model's own texture coordinates (in metres) instead of laying the picture on from the three axes
    vary    how much each part's brightness differs; ``wear`` how much paler the cut edges are
    moss, dust   how much lies on what faces up; ``grime`` how dark the corners are; ``low`` damp and dirt near the ground
    wet     how much of it is wet (patches), 1 is all of it
    fray    how far a strip's rim is eaten away; ``crease`` how deep the folds along it are (both need the model's own coordinates)
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = Nodes(t)
    metres, deep = (float(x) for x in open(os.path.join(TEXTURES, key + ".txt")).read().split())
    seed = n("ShaderNodeAttribute", attribute_name="seed")
    edge = n("ShaderNodeAttribute", attribute_name="edge")
    where = n("ShaderNodeTexCoord")
    base = n("ShaderNodeUVMap", uv_map="uv").outputs[0] if uv else where.outputs["Object"]
    shift = n("ShaderNodeVectorMath", operation="MULTIPLY_ADD", _0=seed.outputs["Fac"], _1=(17.31, 9.17, 23.73), _2=base)
    at = n("ShaderNodeVectorMath", operation="SCALE", _0=shift, _Scale=scale / metres)

    def tex(kind, ext="jpg", data=True):
        node = n("ShaderNodeTexImage", _0=at)
        node.image = image(os.path.join(TEXTURES, f"{key}_{kind}.{ext}"), data)
        node.projection, node.projection_blend = ("FLAT", 0) if uv else ("BOX", blend)
        return node

    col = tex("albedo", data=False).outputs[0]
    r = tex("rough").outputs[0]
    geo = n("ShaderNodeNewGeometry")
    up = n("ShaderNodeSeparateXYZ", _0=geo.outputs["Normal"]).outputs[2]
    height = n("ShaderNodeSeparateXYZ", _0=geo.outputs["Position"]).outputs[2]
    cloud = n("ShaderNodeTexNoise", _Vector=geo.outputs["Position"], _Scale=1.7, _Detail=5.0, _Roughness=0.62).outputs[0]
    fine = n("ShaderNodeTexNoise", _Vector=geo.outputs["Position"], _Scale=14.0, _Detail=4.0, _Roughness=0.6).outputs[0]
    # each part a little lighter or darker than the next
    col = n.mix(1.0, col, n("ShaderNodeCombineColor", _0=n.range(seed.outputs["Fac"], 0, 1, tint[0] * (1 - vary), tint[0] * (1 + vary), False),
                            _1=n.range(seed.outputs["Fac"], 0, 1, tint[1] * (1 - vary), tint[1] * (1 + vary), False),
                            _2=n.range(seed.outputs["Fac"], 0, 1, tint[2] * (1 - vary * 0.8), tint[2] * (1 + vary * 0.8), False)), "MULTIPLY")
    if wear:
        t_ = n.math("MULTIPLY", edge.outputs["Fac"], n.range(fine, 0.35, 0.65, 0.2 * wear, wear))
        col = n.mix(t_, col, n.mix(1.0, col, (2.3, 2.2, 2.05), "MULTIPLY"))
    if grime:
        ao = n("ShaderNodeAmbientOcclusion", samples=3, _Distance=0.5)
        dark = n.range(ao.outputs["AO"], 0.25, 0.85, grime, 0.0)
        col = n.mix(dark, col, n.mix(1.0, col, (0.24, 0.22, 0.19), "MULTIPLY"))
    if low:
        damp = n.math("MULTIPLY", n.range(n.math("ADD", height, n.math("MULTIPLY", cloud, -0.9)), -0.35, 0.45, 1.0, 0.0), low)
        col = n.mix(damp, col, n.mix(1.0, col, (0.38, 0.36, 0.30), "MULTIPLY"))
        r = n.math("MULTIPLY", r, n.range(damp, 0, 1, 1.0, 0.55, False))
    if moss:
        on = n.math("MULTIPLY", n.range(up, 0.1, 0.75), n.range(n.math("ADD", cloud, n.math("MULTIPLY", fine, 0.35)), 0.80 - 0.35 * moss, 0.98 - 0.35 * moss))
        col = n.mix(on, col, n.mix(fine, (0.035, 0.05, 0.016), (0.11, 0.14, 0.045)))
        r = n.mix(on, r, (0.95, 0.95, 0.95))
    if dust:
        on = n.math("MULTIPLY", n.range(up, 0.35, 0.95), n.range(cloud, 0.62 - 0.4 * dust, 0.9 - 0.4 * dust))
        col = n.mix(n.math("MULTIPLY", on, 0.75), col, (0.20, 0.175, 0.14))
        r = n.mix(on, r, (0.95, 0.95, 0.95))
    if wet:
        on = n.range(cloud, 0.75 - 0.6 * wet, 0.95 - 0.6 * wet) if wet < 1 else 1.0
        col = n.mix(on, col, n.mix(1.0, col, (0.55, 0.55, 0.55), "MULTIPLY"))
        r = n.mix(on, r, n.mix(1.0, r, (0.30, 0.30, 0.30), "MULTIPLY"))
    if rough != 1.0:
        r = n.math("MULTIPLY", r, rough, True)
    b = n("ShaderNodeBump", _Strength=min(1.0, bump), _Distance=deep / scale * max(1.0, bump), _Height=tex("height", "png").outputs[0])
    threads = lambda across, along, detail: n("ShaderNodeTexNoise", _Vector=n("ShaderNodeVectorMath", operation="MULTIPLY", _0=shift, _1=(across, along, 1.0)), _Scale=1.0, _Detail=detail, _Roughness=0.6).outputs[0]
    if crease:
        fold = threads(150.0, 16.0, 3.0)
        b = n("ShaderNodeBump", _Strength=1.0, _Distance=0.004 * crease, _Height=fold, _Normal=b)
        col = n.mix(n.range(fold, 0.30, 0.52, 0.7 * crease, 0.0), col, n.mix(1.0, col, (0.30, 0.25, 0.20), "MULTIPLY"))
    bsdf = n("ShaderNodeBsdfPrincipled", _Base_Color=col, _Roughness=r, _Normal=b)
    if fray:
        rim = n("ShaderNodeAttribute", attribute_name="rim").outputs["Fac"]
        eaten = n.math("ADD", rim, n.math("MULTIPLY", n.math("SUBTRACT", threads(260.0, 420.0, 3.0), 0.5), 0.75 * fray))
        eaten = n.math("ADD", eaten, n.math("MULTIPLY", n.math("SUBTRACT", threads(20.0, 45.0, 2.0), 0.5), 0.9 * fray))
        t.links.new(n.math("LESS_THAN", eaten, 1.0 - 0.18 * fray).outputs[0], bsdf.inputs["Alpha"])
    if metal is not None:
        bsdf.inputs["Metallic"].default_value = metal
    elif os.path.exists(os.path.join(TEXTURES, key + "_metal.jpg")):
        t.links.new(tex("metal").outputs[0], bsdf.inputs["Metallic"])
    if glow is not None:
        bsdf.inputs["Emission Color"].default_value = (*glow[:3], 1)
        bsdf.inputs["Emission Strength"].default_value = glow[3]
    t.links.new(bsdf.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


def plain(name, colour, rough=0.5, metal=0.0, glow=0.0, alpha=1.0, glow_colour=None, sub=0.0):
    """A material of one colour (linear), glowing if asked to."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Subsurface Weight"].default_value = sub
    if glow:
        b.inputs["Emission Color"].default_value = (*(glow_colour or colour), 1)
        b.inputs["Emission Strength"].default_value = glow
    return mat


def glass(name, colour=(1, 1, 1), rough=0.03, tint=0.0):
    """Clear glass as a game draws it: see-through, bright where it catches the light at a slant."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = Nodes(t)
    f = n("ShaderNodeFresnel", _IOR=1.5)
    clear = n("ShaderNodeBsdfTransparent", _Color=(*[1 - tint * (1 - c) for c in colour], 1))
    out = n("ShaderNodeMixShader", _0=n.math("ADD", f.outputs[0], 0.02, True), _1=clear, _2=n("ShaderNodeBsdfGlossy", _Color=(1, 1, 1, 1), _Roughness=rough))
    t.links.new(out.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


def spark(name, colour, strength, scale=60.0, dark=0.15):
    """Something alive with light in a glass: ``colour`` in drifting threads, whiter where it is strongest."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = Nodes(t)
    at = n("ShaderNodeTexCoord").outputs["Object"]
    a = n("ShaderNodeTexNoise", _Vector=at, _Scale=scale, _Detail=4.0, _Roughness=0.6, _Distortion=1.2).outputs[0]
    k = n.range(a, 0.36, 0.66, dark, 1.0)
    hot = n.range(a, 0.56, 0.78, 0.0, 0.75)
    e = n("ShaderNodeEmission", _Color=n.mix(hot, colour, (1.0, 1.0, 1.0)), _Strength=n.math("MULTIPLY", k, strength))
    t.links.new(e.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


def glow(name, colour, strength):
    """Only light: flames, eyes, runes. The camera sees it; it lights the scene only as a lamp beside it does."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    t.nodes.clear()
    n = Nodes(t)
    e = n("ShaderNodeEmission", _Color=(*colour, 1), _Strength=strength)
    t.links.new(e.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    return mat


# ------------------------------------------------------------------------------------------------- light and camera

def lamp(at, colour, watts, size=0.05, kind="POINT", to=None, cone=None, name="lamp"):
    d = bpy.data.lights.new(name, kind)
    d.color, d.energy = colour, watts
    if kind == "SUN":
        d.angle = size
    elif kind == "AREA":
        d.size = size
    else:
        d.shadow_soft_size = size
    if cone:
        d.spot_size, d.spot_blend = cone, 0.5
    ob = bpy.data.objects.new(name, d)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = at
    if to is not None:
        ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    return ob


def camera(at, to, across=80, roll=0.0):
    """The player's eyes: ``across`` is the field of view, side to side, in degrees."""
    c = bpy.data.cameras.new("camera")
    c.sensor_width = 36
    c.lens = 18 / math.tan(math.radians(across) / 2)
    c.clip_start, c.clip_end = 0.02, 3000
    ob = bpy.data.objects.new("camera", c)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = at
    q = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y")
    ob.rotation_euler = (q.to_matrix() @ Matrix.Rotation(math.radians(roll), 3, "Z")).to_euler()
    bpy.context.scene.camera = ob
    return ob


def card(name, picture, size, at, turn=None, strength=0.0, cast=False):
    """A flat picture with see-through parts (flames, webs, leaves), as the game draws them. strength: it glows."""
    w, h = size
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)], [], [(0, 1, 2, 3)])
    me.uv_layers.new().data.foreach_set("uv", [0, 0, 1, 0, 1, 1, 0, 1])
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = at
    if turn is not None:
        ob.rotation_euler = turn
    key = f"card {picture} {strength}"
    mat = bpy.data.materials.get(key)
    if mat is None:
        mat = bpy.data.materials.new(key)
        mat.use_nodes = True
        t = mat.node_tree
        t.nodes.clear()
        n = Nodes(t)
        img = n("ShaderNodeTexImage")
        img.image = image(picture)
        clear = n("ShaderNodeBsdfTransparent")
        if strength:                                                     # light added to what is behind it
            e = n("ShaderNodeEmission", _Color=img.outputs[0], _Strength=n.math("MULTIPLY", img.outputs[1], strength))
            out = n("ShaderNodeAddShader", _0=e, _1=clear)
        else:
            out = n("ShaderNodeMixShader", _0=img.outputs[1], _1=clear, _2=n("ShaderNodeBsdfDiffuse", _Color=img.outputs[0]))
        t.links.new(out.outputs[0], n("ShaderNodeOutputMaterial").inputs[0])
    me.materials.append(mat)
    if not cast:
        ob.visible_shadow = ob.visible_diffuse = False
    return ob


def save_picture(path, rgba):
    """An array 0..1 (rows from the top, colours as the eye sees them) as a .png."""
    from PIL import Image
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path)
    return path


def flame_picture(path, seed=0, w=256, h=512):
    """A tongue of fire: heat rising through noise, white-hot at the foot and red at the tips."""
    y, x = np.mgrid[0:h, 0:w]
    u, v = (x + 0.5) / w * 2 - 1, 1 - (y + 0.5) / h
    P = np.stack([u.ravel() * 1.3, v.ravel() * 2.4, np.zeros(w * h)], 1)
    a = noise(P + [0, -3, 0], 1.3, 3, seed).reshape(h, w)
    b = noise(P * [1, 0.8, 1], 2.3, 4, seed + 1).reshape(h, w)
    bend = a * 0.42 * v
    wide = 0.62 * np.sqrt(np.clip(v * 9, 0, 1)) * np.clip(1 - v, 0, 1) ** 0.75 * (1 + 0.45 * b * v)
    heat = np.clip(1 - np.abs(u + bend) / np.maximum(wide, 1e-3), 0, 1)
    heat = np.clip(heat * 1.8, 0, 1) ** 1.2 * np.clip(1.25 - v * 1.05 + 0.6 * b * v, 0, 1)
    rgb = np.stack([np.clip(heat * 2.1, 0, 1), np.clip(heat * 1.35 - 0.12, 0, 1) ** 1.25, np.clip(heat * 1.25 - 0.62, 0, 1) ** 1.6], -1)
    return save_picture(path, np.concatenate([rgb, np.clip(heat * 1.6, 0, 1)[..., None]], -1))


def web_picture(path, seed=0, n=768):
    """A cobweb across a corner: threads from one point, joined by sagging ones, torn here and there."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    big = Image.new("L", (n * 2, n * 2), 0)
    d = ImageDraw.Draw(big)
    a = np.sort(np.concatenate([[0.02, 1.55], rng.uniform(0.08, 1.5, 9)]))
    far = rng.uniform(0.7, 1.0, len(a)) * n * 1.95
    at = lambda i, r: (np.cos(a[i]) * r, np.sin(a[i]) * r)
    for i in range(len(a)):
        d.line([(0, 0), at(i, far[i])], fill=int(rng.uniform(120, 220)), width=3)
    for i in range(len(a) - 1):
        for r in np.linspace(0.08, 1, 22) ** 1.15:
            if rng.random() < 0.16 + 0.3 * r:
                continue
            R = r * min(far[i], far[i + 1])
            p, q = np.array(at(i, R)), np.array(at(i + 1, R * rng.uniform(0.96, 1.04)))
            mid = (p + q) / 2 * (0.93 - 0.05 * rng.random())
            t = np.linspace(0, 1, 9)[:, None]
            d.line([tuple(c) for c in (1 - t) ** 2 * p + 2 * t * (1 - t) * mid + t ** 2 * q], fill=int(rng.uniform(70, 170)), width=2)
    m = np.asarray(big.resize((n, n), Image.LANCZOS), float) / 255
    y, x = np.mgrid[0:n, 0:n] / n
    dirt = np.clip(0.10 * (1 - np.hypot(x, y)) * (1 + noise(np.stack([x.ravel() * 5, y.ravel() * 5, 0 * x.ravel()], 1), 1, 4, seed).reshape(n, n)), 0, 1)
    return save_picture(path, np.dstack([np.full((n, n, 3), 0.5), np.clip(m * 0.75 + dirt, 0, 1)]))


def night(moon, size=1.0, seed=3, w=4096, seen=None):
    """A night sky all round as light (rows from the top): stars, torn clouds lit from behind by the moon. moon: the way to it.

    seen: the way the camera looks; a wide lens draws the moon out toward the edge of the picture, and this takes that back.
    """
    h = w // 2
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    az, el = (x + 0.5) / w * 2 * np.pi, np.pi / 2 - (y + 0.5) / h * np.pi
    D = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)], -1)     # az 0 is +y, going round by +x
    m = unit(moon)
    near = np.arccos(np.clip(D @ m, -1, 1))
    up = np.clip(D[..., 2], 0, 1)
    sky_ = np.array([0.020, 0.045, 0.085]) * (1 - up[..., None]) ** 2.2 * 1.5 + np.array([0.004, 0.009, 0.022])
    rng = np.random.default_rng(seed)
    low = D[..., 2:]
    P = (D / np.where(low > 0.2, low, 0.10 + 2.5 * low ** 2)).reshape(-1, 3)                # a layer of cloud overhead, flat but for its far end, which comes down
    f, amp, total = np.zeros(len(P), np.float32), 1.0, 0.0
    from scipy.ndimage import map_coordinates
    G = rng.random((256, 256)).astype(np.float32)
    for o in range(7):
        q = np.stack([P[:, 0] * 2.1 * 2 ** o + 13.7 * o + 40, P[:, 1] * 1.5 * 2 ** o + 7.1 * o + 40])
        f += amp * map_coordinates(G, q, order=1, mode="wrap")
        total += amp
        amp *= 0.56
    f = (f / total).reshape(h, w)
    cloud = np.clip((f - 0.42) / 0.27, 0, 1) ** 1.3 * np.clip(up * 6, 0, 1)
    thin = np.clip(1 - np.abs(cloud - 0.42) / 0.46, 0, 1) ** 1.5
    halo = np.exp(-near / 0.14) * 0.9 + np.exp(-near / 0.45) * 0.22
    lit = np.array([0.55, 0.72, 1.0])
    stars = np.zeros((h, w), np.float32)
    n = 2600
    sy, sx = (np.arccos(rng.uniform(0, 1, n)) / np.pi * h).astype(int), rng.integers(0, w, n)
    stars[sy, sx] = rng.pareto(2.2, n).clip(0, 5) * 0.20
    out = sky_ + stars[..., None] * np.array([0.9, 0.95, 1.0]) * (1 - cloud[..., None]) ** 2
    out = out * (1 - 0.55 * cloud[..., None]) + lit * (cloud * (0.010 + 0.40 * halo) + thin * halo * 0.55 + halo * 0.07)[..., None]
    r = 0.030 * size                                                                       # the moon itself, with its seas
    away = unit(seen if seen is not None else m + np.array([0, 0, 1e-3]))
    e1 = unit(away - m * (away @ m))
    u, v = D @ e1 / (r * (away @ m if seen is not None else 1.0)), D @ np.cross(e1, m) / r
    disc = np.clip((1 - np.hypot(u, v)) * 24, 0, 1) * (D @ m > 0)
    on = disc > 0
    ball = np.stack([u[on], v[on], np.sqrt(np.clip(1 - u[on] ** 2 - v[on] ** 2, 0, 1))], 1)
    seas = np.clip((noise(ball + 5.3, 1.5, 4, seed + 40) + 0.10) / 0.35, 0, 1)
    face = np.zeros_like(u)
    face[on] = (0.60 - 0.34 * seas + 0.10 * noise(ball, 7.0, 3, seed + 41)) * (0.55 + 0.45 * ball[:, 2] ** 0.5)
    out = out * (1 - disc * (1 - 0.72 * cloud))[..., None] + (disc * (1 - 0.72 * cloud) * face)[..., None] * np.array([1.0, 0.96, 0.88])
    return np.where(D[..., 2:] < 0, sky_ * 0.35, out).astype(np.float32)


def sky_round(rgb, strength=1.0):
    """A picture of light all round (from night()) as the world: seen, mirrored in water, and lighting everything a little."""
    h, w = rgb.shape[:2]
    img = bpy.data.images.new("sky", w, h, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(np.concatenate([rgb[::-1], np.ones((h, w, 1), np.float32)], -1).ravel())
    img.pack()
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    world.use_nodes = True
    n = Nodes(world.node_tree)
    at = n("ShaderNodeSeparateXYZ", _0=n("ShaderNodeTexCoord").outputs["Generated"])
    # Blender's own round picture starts at -x; this one starts at +y and goes round by +x
    a = n.math("ARCTAN2", at.outputs[0], at.outputs[1])
    u = n.math("FRACT", n.math("DIVIDE", a, 2 * math.pi))
    v = n.math("ADD", n.math("DIVIDE", n.math("ARCSINE", at.outputs[2]), math.pi), 0.5)
    tex = n("ShaderNodeTexImage", _0=n("ShaderNodeCombineXYZ", _0=u, _1=v))
    tex.image, tex.extension = img, "EXTEND"
    b = world.node_tree.nodes["Background"]
    world.node_tree.links.new(tex.outputs[0], b.inputs[0])
    b.inputs[1].default_value = strength


def sky(colour, strength=1.0):
    w = bpy.data.worlds.new("sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    b = w.node_tree.nodes["Background"]
    b.inputs[0].default_value = (*colour, 1)
    b.inputs[1].default_value = strength


# ------------------------------------------------------------------------------------------------- the picture

def render(path, width=1920, height=1080, samples=128, bounces=2, layer=False):
    """Renders to an .exr beside ``path``: (light, depth in metres) as arrays, top row first.

    Two bounces of soft light stand for what the game is to work out once a room; a third would be more than it can.
    layer: gives back (light, how much each pixel is covered) instead, for a picture to be laid over another.
    """
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = width, height, 100
    c = s.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", samples, True, 0.015
    c.use_denoising, c.denoiser, c.denoising_input_passes = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = bounces + 2, bounces, 2
    c.transmission_bounces, c.transparent_max_bounces, c.volume_bounces = 2, 16, 0
    c.sample_clamp_indirect, c.sample_clamp_direct = 4.0, 0.0
    c.caustics_reflective = c.caustics_refractive = False
    c.use_light_tree = True
    s.render.use_persistent_data = False
    s.view_settings.view_transform = "Raw" if "Raw" in _views(s) else "Standard"
    vl = s.view_layers[0]
    vl.use_pass_z = True
    s.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    s.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    s.render.image_settings.color_depth = "32"
    raw = os.path.splitext(path)[0] + ".exr"
    s.render.filepath = raw
    log("rendering", width, "x", height, samples, "samples")
    bpy.ops.render.render(write_still=True)
    log("rendered")
    return read(raw, layer)


def _views(s):
    return [i.identifier for i in s.view_settings.bl_rna.properties["view_transform"].enum_items]


def read(raw, layer=False):
    """The light and the depth (or, for a layer, the cover) out of a rendered .exr."""
    import OpenEXR
    with OpenEXR.File(raw) as f:
        ch = {k: v.pixels for part in f.parts for k, v in part.channels.items()}
    light = next(v for k, v in ch.items() if "Combined" in k)
    if layer:
        return np.array(light[..., :3], np.float32), np.array(light[..., 3], np.float32)
    depth = next((v for k, v in ch.items() if "Depth" in k), None)
    return np.array(light[..., :3], np.float32), None if depth is None else np.array(depth, np.float32)


def rays(cam, w, h):
    """Where the camera is, and for every pixel the way it looks, one metre deep."""
    M = np.array(cam.matrix_world)
    half = 18 / cam.data.lens * cam.data.sensor_width / 36
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x = ((x + 0.5) / w * 2 - 1) * half + 0.0
    y = (1 - (y + 0.5) / h * 2) * half * h / w
    return M[:3, 3].astype(np.float32), (x[..., None] * M[:3, 0] + y[..., None] * M[:3, 1] - M[:3, 2]).astype(np.float32)


def mist(light, depth, cam, thick=0.02, low=0.10, top=0.8, colour=(0.05, 0.08, 0.13), lamps=(), beams=(), lit=0.02, seed=4, drift=0.55, steps=56, far=90.0, ceiling=1e9, power=1.6, wide=1.0):
    """Fog as the game would draw it, over a finished picture: thin everywhere, thick near the ground, drifting,
    lit by the lamps in it and cut by moonbeams.

    thick   fog a metre everywhere; ``low`` more of it at the ground, thinning out by the height ``top``
    colour  what the fog itself gives off (sky light)
    lamps   (place, colour, watts)
    beams   (from, to, radius at from, radius at to, colour, strength): shafts of light, bright only in themselves
    far     how far the fog goes on where nothing is hit; ``ceiling`` the height at which the thin fog has thinned to a third
    """
    from scipy.ndimage import gaussian_filter, median_filter
    H, W = light.shape[:2]
    k = 2                                                                # the fog at half size, as the game would
    assert H % k == 0 and W % k == 0
    z = np.minimum(np.where(np.isfinite(depth), depth, far), far).astype(np.float32)
    z = median_filter(z, 3)                                              # a twig thinner than a pixel takes the fog of what is behind it
    cells = z.reshape(H // k, k, W // k, k)
    o, d = rays(cam, W // k, H // k)
    rng = np.random.default_rng(seed)
    jitter = rng.random((H // k, W // k)).astype(np.float32)
    edges = (np.linspace(0, 1, steps + 1) ** power).astype(np.float32)
    waves = [(rng.normal(size=3) * [1, 1, 1.6], rng.uniform(0, 6.3)) for _ in range(9)]

    def through(zs, d, jitter):
        """How much light gets through to each of these depths, and what the fog adds on the way: (n, 4)."""
        clear, glow = np.ones_like(zs), np.zeros(zs.shape + (3,), np.float32)
        length = np.linalg.norm(d, axis=-1)
        for i in range(steps):
            t = zs * (edges[i] + (edges[i + 1] - edges[i]) * jitter)
            dt = zs * (edges[i + 1] - edges[i]) * length
            P = o + d * t[..., None]
            swirl = sum(np.sin(P @ (np.asarray(w) * 0.55 / wide * 1.33 ** j).astype(np.float32) + a) / 1.25 ** j for j, (w, a) in enumerate(waves)) / 3.2
            up = np.maximum(P[..., 2], 0)
            dens = (thick * np.exp(-up / ceiling) + low * np.exp(-up / top * 1.6)) * np.clip(1 + drift * swirl, 0.12, 3)
            gain = np.empty(zs.shape + (3,), np.float32)
            gain[:] = colour
            for at, c, watts in lamps:
                r2 = ((P - np.asarray(at, np.float32)) ** 2).sum(-1) + 0.05
                gain += (watts * lit / r2)[..., None] * np.asarray(c, np.float32)
            for a, b, ra, rb, c, strength in beams:
                a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
                ab = b - a
                s = ((P - a) @ ab) / (ab @ ab)
                off = np.linalg.norm(P - a - np.clip(s, 0, 1)[..., None] * ab, axis=-1) / (ra + (rb - ra) * np.clip(s, 0, 1))
                inside = np.clip((1 - off) * 2.2, 0, 1) * np.clip(s * 12, 0, 1) * np.clip((1.02 - s) * 12, 0, 1)
                gain += (inside * strength)[..., None] * np.asarray(c, np.float32)
            take = 1 - np.exp(-dens * dt)
            glow += (clear * take)[..., None] * gain
            clear *= 1 - take
        return np.concatenate([glow, clear[..., None]], -1)

    def soften(fog, z):
        """Takes out the grain, without letting fog run over an edge between near and far."""
        total, weight = fog.copy(), np.ones_like(z)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx or dy:
                    zz = np.roll(z, (dy, dx), (0, 1))
                    w = np.exp(-((zz - z) / (0.06 * z + 0.02)) ** 2 - (dx * dx + dy * dy) / 2.9)
                    total += np.roll(fog, (dy, dx), (0, 1)) * w[..., None]
                    weight += w
        return total / weight[..., None]
    # each cell's nearest depth and, where an edge runs through it, its farthest; every pixel takes the fog of its own
    near, back = cells.min((1, 3)), cells.max((1, 3))
    front = through(near, d, jitter)
    split = back > near * 1.02
    behind = front.copy()
    behind[split] = through(back[split], d[split], jitter[split])
    front, behind = soften(front, near), soften(behind, back)
    up = lambda m: np.repeat(np.repeat(m, k, 0), k, 1)
    s = np.clip((z - up(near)) / np.maximum(up(back - near), 1e-4), 0, 1)[..., None]
    fog = gaussian_filter(up(front) * (1 - s) + up(behind) * s, (0.6, 0.6, 0))        # as soft at an edge as the picture itself
    return light * fog[..., 3:] + fog[..., :3]


def aces(x):
    """The game's own tone curve (Renderer.java's COMPOSITE_FS)."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def finish(light, path, exposure=1.0, bloom=0.07, saturation=1.0, contrast=1.0, vignette=0.12, tint=(1, 1, 1)):
    """Bloom, exposure and tone curve as the game does them, and the picture saved (.png or .jpg)."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter, zoom
    h, w = light.shape[:2]
    out = np.nan_to_num(np.maximum(light, 0), posinf=100.0)
    small, total = np.minimum(out, 60.0), np.zeros_like(out)
    level = small[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3))
    for i in range(6):                                                   # the game's six halvings, added up
        g = gaussian_filter(level, (1.6, 1.6, 0))
        up = np.stack([zoom(g[..., c], (h / g.shape[0], w / g.shape[1]), order=1) for c in range(3)], -1)[:h, :w]
        total[: up.shape[0], : up.shape[1]] += up
        hh, ww = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
        level = g[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, 3).mean((1, 3))
    out = aces((out + total * bloom) * exposure * np.asarray(tint, np.float32))
    lum = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    out = lum[..., None] + (out - lum[..., None]) * saturation
    out = np.clip((out - 0.5) * contrast + 0.5, 0, 1) ** (1 / 2.2)
    if vignette:
        y, x = np.mgrid[0:h, 0:w]
        r2 = ((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2
        out = out * (1 - vignette * np.clip(r2 / 2, 0, 1) ** 1.4)[..., None]
    rng = np.random.default_rng(1)
    out = out + (rng.random((h, w, 1)) - 0.5) / 255
    img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    img.save(path, **({"quality": 93} if path.endswith("jpg") else {}))
    log("saved", path)
    return img
