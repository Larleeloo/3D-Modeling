"""
The arcade's pets - the prize counter's (Larsons-Multiplayer-Game: tokens/Unlockables) - as mid-poly,
rigged and fully animated models that follow their owner round the lobby, and that later games can
play as characters.

  pet          file(s) in export/pets/        breeds or colours                       made in
  puppy        pet_puppy_<0..9>.glb           10 breeds, each its own shape and skeleton pets_quadruped
  kitten       pet_kitten_<0..9>.glb          10 breeds                                pets_quadruped
  lizard       pet_lizard_<0..2>.glb          3 colours                                pets_reptile
  snail        pet_snail_<0..4>.glb           5 colours                                pets_snail
  tiger        pet_tiger_0.glb                a full-sized Bengal tiger                pets_quadruped
  narwhal      pet_narwhal_<0..2>.glb         3 colours (tiny, swims through the air)  pets_narwhal
  stegosaurus  pet_stegosaurus_<0..2>.glb     3 colours (tiny)                         pets_quadruped
  alien        pet_alien_<0..19>.glb          20 patterns, some glowing in the dark    pets_alien

(each with its .blend). The breeds and colours themselves are in pets_species.py (the aliens' patterns in
pets_alien_coats.py), in the game's order (Unlockables.PUPPIES ...): the n-th is variant n.

Every pet is made in code, the same way (pets_*.py say what each is):

  shape     solids on its bones (ellipsoids, round cones, rounded boxes) blended smoothly into one
            surface: their signed distances sampled on a grid, the surface where that is zero found
            by marching cubes, decimated to a mid-poly mesh and unwrapped
  coat      painted texel by texel from where each texel is on the body (which solid it is on, how
            far along the body, which way it faces) and patterns of noise, spots and stripes,
            darkened in the creases (ambient occlusion from the same field)
  eyes      spheres of their own (stretched to almonds for the alien), glossy, painted with an iris, a
            pupil and a catchlight
  rig       bones where the solids were put; each vertex goes with the bones of the solids nearest
            it, shared with the next bone up or down the limb near a joint
  clips     authored a pose a frame at 30 frames a second: the legs set by inverse kinematics on
            the footfalls of a gait, the spine, head, ears and tail by curves on the cycle

The armature's extras (the game reads them): "pet" (puppy), "variant" (3), "breed" (its name),
"walk_speed", "run_speed" and "sprint_speed" (metres a second each gait covers at its own pace), "size"
(its height) and "hover" (how high over the floor a swimmer floats: the narwhal).

    /opt/bpy52/bin/python multiplayer_lobby/lobby_pets.py <pet ...|all> [only=0,3] [out=<dir>]
        [quick] (fewer clips, smaller texture: a look while working on one)

Needs numpy, scipy and scikit-image in Blender's Python (pip install scikit-image).
"""

import math
import os
import sys
import time

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import glb_finish                                     # noqa: E402

FPS = 30
T0 = time.time()


def log(msg):
    print(f"[pets {time.time() - T0:6.1f}s] {msg}", flush=True)


# ====================================================================== maths

def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rot_xyz(rx=0.0, ry=0.0, rz=0.0):
    """A turn (degrees) about the fixed axes: x first, then y, then z."""
    a, b, c = math.radians(rx), math.radians(ry), math.radians(rz)
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


def rot_between(a, b):
    """The least turn taking direction a to direction b (3x3)."""
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        axis = unit(np.cross(a, [1, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 1, 0]))
        return axis_angle(axis, math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def axis_angle(axis, angle):
    x, y, z = unit(axis)
    c, s, C = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, float)
    if np.ndim(a) or np.ndim(b):
        t = t[..., None] if np.ndim(t) and np.ndim(np.asarray(a)) > np.ndim(t) else t
    return np.asarray(a, float) * (1 - t) + np.asarray(b, float) * t


def srgb(hexcol):
    """'rrggbb' as sRGB floats."""
    h = hexcol.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


# ====================================================================== noise

_PERM = np.random.default_rng(1729).permutation(4096)
_RAND = np.random.default_rng(31337).random(4096)
_RVEC = np.random.default_rng(4242).random((4096, 3))


def _hash(ix, iy, iz, seed=0):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (iz.astype(np.int64) * 83492791) \
        ^ (seed * 2654435761)
    return _PERM[(h & 0x7FFFFFFF) % 4096]


def value_noise(P, freq=1.0, seed=0):
    """Smooth value noise in -1..1 at points P (n, 3), `freq` cells a metre."""
    Q = np.asarray(P, float) * freq
    i = np.floor(Q).astype(np.int64)
    f = Q - i
    u = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * \
                    (u[:, 2] if dz else 1 - u[:, 2])
                out = out + w * _RAND[_hash(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)]
    return out * 2 - 1


def fbm(P, freq=1.0, octaves=4, seed=0, gain=0.5):
    out, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        out = out + amp * value_noise(P, freq * 2 ** o, seed + o * 17)
        tot += amp
        amp *= gain
    return out / tot


def worley(P, freq=1.0, seed=0, jitter=0.9):
    """Distance to the nearest and second-nearest scattered point (in cells: 0..~1.2), and the nearest's id."""
    Q = np.asarray(P, float) * freq
    i = np.floor(Q).astype(np.int64)
    d1 = np.full(len(Q), 9.0)
    d2 = np.full(len(Q), 9.0)
    ident = np.zeros(len(Q), np.int64)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + np.array([dx, dy, dz])
                h = _hash(c[:, 0], c[:, 1], c[:, 2], seed)
                fp = c + 0.5 + (_RVEC[h] - 0.5) * jitter
                d = np.linalg.norm(Q - fp, axis=1)
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                ident = np.where(closer, h, ident)
                d1 = np.where(closer, d, d1)
    return d1, d2, ident


# ====================================================================== solids

class Solid:
    """One solid of a body: its signed distance, its bone, the region of the coat it is, and how
    softly it blends into what came before it (k, metres; sub: carved out instead)."""

    def __init__(self, bone, region, k=0.0, sub=False, weight=True):
        self.bone, self.region, self.k, self.sub, self.weight = bone, region, k, sub, weight

    def dist(self, P):
        raise NotImplementedError

    def bounds(self):
        raise NotImplementedError


class Ellipsoid(Solid):
    def __init__(self, c, r, bone, region, k=0.0, rot=None, **kw):
        super().__init__(bone, region, k, **kw)
        self.c = np.asarray(c, float)
        self.r = np.asarray(r, float)
        self.R = np.eye(3) if rot is None else (rot_xyz(*rot) if len(np.shape(rot)) == 1 else np.asarray(rot))

    def dist(self, P):
        q = (np.asarray(P) - self.c) @ self.R
        k0 = np.linalg.norm(q / self.r, axis=1)
        k1 = np.linalg.norm(q / (self.r * self.r), axis=1)
        return np.where(k1 > 1e-9, k0 * (k0 - 1.0) / np.maximum(k1, 1e-9), -self.r.min())

    def bounds(self):
        e = np.abs(self.R) @ self.r
        return self.c - e, self.c + e


class Cone(Solid):
    """A round cone from a (radius ra) to b (rb): a capsule when the two are equal. flat: a direction
    across the cone it is pressed thin along (thin: how thin, 0..1) - an ear, a fin."""

    def __init__(self, a, b, ra, rb, bone, region, k=0.0, flat=None, thin=1.0, **kw):
        super().__init__(bone, region, k, **kw)
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.ra, self.rb = float(ra), float(rb)
        self.flat = None if flat is None else unit(flat)
        self.thin = float(thin)

    def dist(self, P):
        P = np.asarray(P, float)
        if self.flat is not None and self.thin < 1:
            q = P - self.a
            c = q @ self.flat
            P = self.a + q + np.outer(c * (1.0 / self.thin - 1.0), self.flat)
        d = round_cone(P, self.a, self.b, self.ra, self.rb)
        return d * self.thin if (self.flat is not None and self.thin < 1) else d

    def bounds(self):
        r = max(self.ra, self.rb)
        return np.minimum(self.a, self.b) - r, np.maximum(self.a, self.b) + r

    def along(self, P):
        ba = self.b - self.a
        return np.clip((np.asarray(P) - self.a) @ ba / max(ba @ ba, 1e-12), 0, 1)


def round_cone(P, a, b, r1, r2):
    """Inigo Quilez's exact round cone between points a and b."""
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = P - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - np.outer(y, ba)
    x2 = np.einsum("ij,ij->i", xv, xv)
    y2 = y * y * l2
    z2 = z * z * l2
    k = math.copysign(1.0, rr) * rr * rr * x2
    d3 = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - r1
    d1 = np.sqrt(x2 + z2) * il2 - r2
    d2 = np.sqrt(x2 + y2) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))


class Box(Solid):
    def __init__(self, c, half, rnd, bone, region, k=0.0, rot=None, **kw):
        super().__init__(bone, region, k, **kw)
        self.c, self.h, self.rnd = np.asarray(c, float), np.asarray(half, float), float(rnd)
        self.R = np.eye(3) if rot is None else (rot_xyz(*rot) if len(np.shape(rot)) == 1 else np.asarray(rot))

    def dist(self, P):
        q = np.abs((np.asarray(P) - self.c) @ self.R) - self.h + self.rnd
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - self.rnd

    def bounds(self):
        e = np.abs(self.R) @ self.h
        return self.c - e, self.c + e


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


# ====================================================================== bones

class Bone:
    def __init__(self, name, head, tail, parent=None, zone=None):
        self.name, self.parent = name, parent
        self.head, self.tail = np.asarray(head, float), np.asarray(tail, float)
        # how far from either end a vertex on it is shared with the bone next to it (metres)
        self.zone = zone


class Body:
    """What a pet is made of: its bones (parents first), its solids, its eyes and what it is."""

    def __init__(self, name):
        self.name = name
        self.bones = {}
        self.solids = []
        self.eyes = []                  # (centre, radius, gaze, up, bone, shape)
        self.extras = {}

    def bone(self, name, head, tail, parent=None, zone=None):
        self.bones[name] = Bone(name, head, tail, parent, zone)
        return self.bones[name]

    def add(self, *solids):
        self.solids.extend(solids)

    def eye(self, centre, radius, gaze, up=(0, 0, 1), bone="head", shape=None):
        """An eye: a ball of `radius`, or stretched by shape (across, up, along the gaze) - an alien's almond."""
        self.eyes.append((np.asarray(centre, float), float(radius), unit(gaze), unit(up), bone, shape))

    def children(self, name):
        return [b for b in self.bones.values() if b.parent == name]


# ====================================================================== the surface

def sample(body, step, pad):
    """The body's signed distance on a grid (step metres a cell): (field, origin)."""
    lo = np.min([s.bounds()[0] for s in body.solids if not s.sub], axis=0) - pad
    hi = np.max([s.bounds()[1] for s in body.solids if not s.sub], axis=0) + pad
    n = np.ceil((hi - lo) / step).astype(int) + 1
    F = np.full(n, 1.0, np.float32)
    axes = [lo[i] + step * np.arange(n[i]) for i in range(3)]
    for s in body.solids:
        blo, bhi = s.bounds()
        blo, bhi = blo - s.k - pad, bhi + s.k + pad
        i0 = np.clip(np.floor((blo - lo) / step).astype(int), 0, n - 1)
        i1 = np.clip(np.ceil((bhi - lo) / step).astype(int) + 1, 1, n)
        X, Y, Z = np.meshgrid(axes[0][i0[0]:i1[0]], axes[1][i0[1]:i1[1]], axes[2][i0[2]:i1[2]], indexing="ij")
        P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        d = s.dist(P).reshape(X.shape).astype(np.float32)
        sub = F[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        F[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] = smax(sub, -d, s.k) if s.sub else smin(sub, d, s.k)
    return F, lo


def surface(F, lo, step):
    from skimage import measure
    v, f, _n, _ = measure.marching_cubes(F, level=0.0, spacing=(step, step, step), allow_degenerate=False)
    return v + lo, f


def field_at(F, lo, step, P):
    """The field at points P, trilinear (outside the grid: 1)."""
    from scipy.ndimage import map_coordinates
    g = ((np.asarray(P) - lo) / step).T
    return map_coordinates(F, g, order=1, mode="constant", cval=1.0)


def new_mesh_object(name, verts, faces, coll=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(int(i) for i in f) for f in faces])
    me.update()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    return ob


def keep_largest(ob):
    """Drops loose bits (specks the field left), keeping every piece over a hundredth of the largest."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.verts.ensure_lookup_table()
    seen, pieces = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        stack, piece = [v], []
        seen.add(v)
        while stack:
            u = stack.pop()
            piece.append(u)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        pieces.append(piece)
    big = max(len(p) for p in pieces)
    drop = [v for p in pieces if len(p) < big * 0.01 for v in p]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data)
    bm.free()
    return len(drop)


def decimate(ob, faces):
    n = len(ob.data.polygons)
    if n <= faces:
        return
    m = ob.modifiers.new("decimate", "DECIMATE")
    m.ratio = faces / n
    m.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    old = ob.data
    ob.modifiers.remove(m)
    ob.data = me
    bpy.data.meshes.remove(old)


def smooth_shade(ob):
    for p in ob.data.polygons:
        p.use_smooth = True


def select_only(ob):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob


def unwrap(ob, margin=0.004, angle=35):
    """UV islands by smart projection. A wide angle limit joins faces turned well apart into one island,
    and on a thin part (an ear) its front and back then land on the same texels: 35 degrees never did."""
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=0.0,
                             correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


# ====================================================================== painting

def mesh_arrays(ob):
    me = ob.data
    me.calc_loop_triangles()
    nv, nt = len(me.vertices), len(me.loop_triangles)
    co = np.empty(nv * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nrm = np.empty(nv * 3)
    me.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    tv = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("vertices", tv)
    tl = np.empty(nt * 3, np.int64)
    me.loop_triangles.foreach_get("loops", tl)
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    return co, nrm, tv.reshape(-1, 3), uv[tl.reshape(-1, 3)]


def rasterize(ob, size):
    """Where each texel of the object's UV map is on it: positions, normals, and a mask of the texels
    covered (texture rows go up, as Blender's v)."""
    co, nrm, tv, tuv = mesh_arrays(ob)
    pos = np.zeros((size, size, 3), np.float32)
    nor = np.zeros((size, size, 3), np.float32)
    mask = np.zeros((size, size), bool)
    hits = np.zeros((size, size), np.int16)        # triangles strictly over each texel (2+: UVs overlap)
    px = tuv * size - 0.5
    for t in range(len(tv)):
        p = px[t]
        x0, y0 = np.floor(p.min(axis=0)).astype(int)
        x1, y1 = np.ceil(p.max(axis=0)).astype(int)
        x0, y0 = max(x0 - 1, 0), max(y0 - 1, 0)
        x1, y1 = min(x1 + 1, size - 1), min(y1 + 1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        (ax, ay), (bx, by), (cx, cy) = p
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        w0 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
        w1 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
        w2 = 1 - w0 - w1
        e = -0.02
        inside = (w0 >= e) & (w1 >= e) & (w2 >= e)
        if not inside.any():
            continue
        w = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
        w = np.clip(w, 0, None)
        w /= w.sum(axis=1, keepdims=True)
        iy, ix = ys[inside], xs[inside]
        strict = (w0 > 0.02) & (w1 > 0.02) & (w2 > 0.02)
        hits[ys[strict], xs[strict]] += 1
        pos[iy, ix] = w @ co[tv[t]]
        nn = w @ nrm[tv[t]]
        nor[iy, ix] = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        mask[iy, ix] = True
    return pos, nor, mask, int((hits > 1).sum())


def regions(body, P, tau):
    """How much each region of the coat a point is (by the solids nearest it), {region: weights}."""
    D = np.stack([s.dist(P) for s in body.solids if not s.sub], axis=1)
    names = [s.region for s in body.solids if not s.sub]
    dmin = D.min(axis=1, keepdims=True)
    C = np.exp(-np.clip(D - dmin, 0, None) / tau)
    C /= C.sum(axis=1, keepdims=True)
    out = {}
    for j, n in enumerate(names):
        out[n] = out.get(n, 0) + C[:, j]
    return out


def euclidean(F, step):
    """The field remade as true distances (metres) to its surface. The solids' own distances are only
    bounds - a thin one (an ear, a fin) is pressed flat, and its distance grows several times slower
    than the real one - and occlusion measured with them comes out dark and speckled round them."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    inside = F < 0
    out = distance_transform_edt(~inside)
    inn = distance_transform_edt(inside)
    # (softened a little: whole cells make rings of shade on a smooth skin - a narwhal's)
    return gaussian_filter(np.where(inside, -(inn - 0.5), out - 0.5), 2.0).astype(np.float32) * step


def occlusion(F, lo, step, P, N, reach):
    """Ambient occlusion from the field (true distances: euclidean): how much the surface round a point
    closes over it (1: open)."""
    ao = np.zeros(len(P))
    tot = 0.0
    for i, d in enumerate(reach * np.array([0.12, 0.25, 0.5, 1.0])):
        f = field_at(F, lo, step, P + N * d)
        w = 1.0 / (1.6 ** i)
        ao += w * np.clip((d - f) / d, 0, 1)
        tot += w
    return np.clip(1 - ao / tot * 1.6, 0, 1)


def dilate(img, mask, rounds=12):
    """Spreads the painted texels into the empty ones round them (so the seams do not bleed)."""
    img = img.copy()
    m = mask.copy()
    for _ in range(rounds):
        acc = np.zeros_like(img)
        cnt = np.zeros(m.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            sh = np.roll(np.roll(m, dy, 0), dx, 1)
            acc += np.roll(np.roll(img * m[..., None], dy, 0), dx, 1)
            cnt += sh
        grow = (~m) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        m = m | grow
    img[~m] = img[m].mean(axis=0) if m.any() else 0.5
    return img


def to_image(name, rgb, alpha=None):
    """An sRGB array (rows from the bottom, as Blender's images) as a packed Blender image."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, w, h, alpha=alpha is not None)
    a = np.ones((h, w, 1)) if alpha is None else alpha[..., None]
    img.pixels.foreach_set(np.concatenate([np.clip(rgb, 0, 1), a], axis=2).astype(np.float32).ravel())
    img.pack()
    return img


def material(name, image=None, rough=0.75, metal=0.0, colour=(1, 1, 1), emit_image=None, emit=0.0,
             alpha_blend=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if alpha_blend:
            nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    if emit_image is not None:
        et = nt.nodes.new("ShaderNodeTexImage")
        et.image = emit_image
        nt.links.new(et.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emit
    if alpha_blend:
        m.surface_render_method = "BLENDED"
    return m


# ====================================================================== eyes

def eye_mesh(centre, radius, gaze, up, rings=10, segs=18, shape=None):
    """A sphere with its pole along the gaze, UVs a disc seen down the gaze (the back at the rim); shape
    stretches it (across, up, along the gaze)."""
    g, u = unit(gaze), unit(up)
    x = unit(np.cross(u, g))
    y = np.cross(g, x)
    sx, sy, sg = (1.0, 1.0, 1.0) if shape is None else shape
    verts, uvs = [], []
    for i in range(rings + 1):
        th = math.pi * i / rings                     # 0 at the front pole
        for j in range(segs):
            ph = 2 * math.pi * j / segs
            d = g * (sg * math.cos(th)) + (x * (sx * math.cos(ph)) + y * (sy * math.sin(ph))) * math.sin(th)
            verts.append(centre + d * radius)
            rr = 0.5 * th / math.pi                   # the disc: front at the middle, back at the rim
            uvs.append((0.5 + rr * math.cos(ph), 0.5 + rr * math.sin(ph)))
    faces = []
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            c, d = (i + 1) * segs + (j + 1) % segs, (i + 1) * segs + j
            faces.append((a, b, c, d) if i else (a, c, d))
    faces = [f for f in faces if len(set(f)) == len(f)]
    return np.array(verts), faces, uvs


def eye_texture(size, iris, pupil="round", iris_r=0.42, pupil_r=0.2, sclera=(0.92, 0.9, 0.86), rim=(0.05, 0.04, 0.03),
                glow=None):
    """An eye seen straight on (the disc eye_mesh maps): the iris's colour (rim darker), the pupil (round, a
    slit up and down, or none), two catchlights; the back of the eye at the rim. Sizes are of the disc's
    half-width (the front half of the eye is the inner half of the disc)."""
    ys, xs = np.mgrid[0:size, 0:size]
    u = (xs + 0.5) / size - 0.5
    v = (ys + 0.5) / size - 0.5
    r = np.hypot(u, v) * 2                               # 0 at the front, 1 at the back pole
    ang = np.arctan2(v, u)
    iris = np.asarray(iris, float)
    col = np.empty((size, size, 3))
    col[:] = sclera
    ir = iris_r * 0.5                                    # (the front hemisphere is r < 0.5)
    t = r / max(ir, 1e-6)
    fib = 0.85 + 0.15 * np.sin(ang * 23 + 3 * np.sin(ang * 7)) * smoothstep(0.3, 0.9, t)
    irc = iris[None, None, :] * fib[..., None] * (1.15 - 0.45 * smoothstep(0.55, 1.0, t))[..., None]
    col = np.where((t < 1)[..., None], irc, col)
    col = np.where(((t >= 1) & (t < 1.12))[..., None], np.asarray(rim)[None, None, :], col)
    pr = pupil_r * 0.5
    if pupil == "round":
        pm = r < pr
    elif pupil == "slit":
        pm = (np.abs(u) * 2 / (pr * 0.32) + (np.abs(v) * 2 / (ir * 0.95)) ** 2) < 1
    elif pupil == "wide":
        pm = (np.abs(u) * 2 / (pr * 1.0)) ** 2 + (np.abs(v) * 2 / (ir * 0.9)) ** 2 < 1
    else:
        pm = np.zeros_like(r, bool)
    col[pm] = (0.01, 0.01, 0.012)
    # catchlights: a big one up and to one side, a small one opposite
    for cu, cv, cr in ((-0.32, 0.36, 0.16), (0.3, -0.3, 0.07)):
        d = np.hypot(u * 2 - cu * ir * 2, v * 2 - cv * ir * 2)
        col = np.where((d < cr * ir * 2)[..., None], 1.0, col)
    col[r > 0.5] = np.asarray(sclera) * 0.6
    if glow is not None:
        return col, np.where(((t < 1) & ~pm)[..., None], np.asarray(glow)[None, None, :], 0.0)
    return col, None


# ====================================================================== the rig

def build_armature(body, name):
    arm = bpy.data.armatures.new(name)
    ob = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(ob)
    select_only(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    for b in body.bones.values():
        eb = arm.edit_bones.new(b.name)
        eb.head, eb.tail = Vector(b.head), Vector(b.tail)
        eb.use_deform = True
        # x (lateral) as the bone's own x where it can be: rolls that agree make the poses' sums easier
        eb.align_roll(Vector((0, 0, 1)) if abs(unit(b.tail - b.head)[2]) < 0.9 else Vector((0, -1, 0)))
    for b in body.bones.values():
        if b.parent:
            arm.edit_bones[b.name].parent = arm.edit_bones[b.parent]
            arm.edit_bones[b.name].use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in ob.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return ob


def segment_t(P, b):
    ba = b.tail - b.head
    return np.clip((P - b.head) @ ba / max(ba @ ba, 1e-12), 0, 1)


def weights(body, P, tau):
    """Each vertex's bones and weights (dict bone -> array): the bones of the solids nearest it, a
    vertex near a joint shared with the bone across it."""
    sol = [s for s in body.solids if not s.sub and s.weight]
    D = np.stack([s.dist(P) for s in sol], axis=1)
    dmin = D.min(axis=1, keepdims=True)
    C = np.exp(-np.clip(D - dmin, 0, None) / tau)
    C /= C.sum(axis=1, keepdims=True)
    W = {}
    for j, s in enumerate(sol):
        W[s.bone] = W.get(s.bone, 0) + C[:, j]
    # near a joint: shared with the bone across it (the parent at the head, the child at the tail)
    out = {k: np.zeros(len(P)) for k in body.bones}
    for name, w in W.items():
        b = body.bones[name]
        L = np.linalg.norm(b.tail - b.head)
        zone = b.zone if b.zone is not None else 0.3 * L
        s = segment_t(P, b) * L
        give_up = 0.5 * (1 - smoothstep(0, zone, s)) if (b.parent and zone > 0) else 0
        kids = [c for c in body.children(name) if np.linalg.norm(c.head - b.tail) < 0.25 * L + 1e-6]
        give_down = 0.5 * (1 - smoothstep(0, zone, L - s)) if (kids and zone > 0) else 0
        out[name] += w * (1 - give_up - give_down)
        if b.parent:
            out[b.parent] += w * give_up
        if kids:
            if len(kids) == 1:
                out[kids[0].name] += w * give_down
            else:
                dk = np.stack([np.linalg.norm(P - c.head, axis=1) for c in kids], axis=1)
                pick = dk.argmin(axis=1)
                for i, c in enumerate(kids):
                    out[c.name] += w * give_down * (pick == i)
    # the four heaviest, summing to one
    names = list(out)
    M = np.stack([out[n] for n in names], axis=1)
    if M.shape[1] > 4:
        cut = np.sort(M, axis=1)[:, -4][:, None]
        M = np.where(M >= cut, M, 0)
    M /= np.maximum(M.sum(axis=1, keepdims=True), 1e-9)
    return {n: M[:, i] for i, n in enumerate(names)}


def skin(ob, arm, W):
    for name, w in W.items():
        idx = np.nonzero(w > 1e-3)[0]
        if not len(idx):
            continue
        g = ob.vertex_groups.new(name=name)
        for i in idx:
            g.add([int(i)], float(w[i]), "REPLACE")
    ob.parent = arm
    m = ob.modifiers.new("armature", "ARMATURE")
    m.object = arm


# ====================================================================== posing

class Pose:
    """One frame: each bone's turn (3x3, about the armature's axes as they are at rest, applied at the
    bone's head, after its parent's) and the root's shift (metres)."""

    def __init__(self, body):
        self.body = body
        self.R = {n: np.eye(3) for n in body.bones}
        self.shift = np.zeros(3)
        self.scale = {}                 # bone -> (x, y, z): eyes closing

    def turn(self, bone, rx=0.0, ry=0.0, rz=0.0):
        """Turns `bone` further: degrees about x (pitch: a leg back, a head down), y (roll), z (yaw)."""
        if bone in self.R:
            self.R[bone] = rot_xyz(rx, ry, rz) @ self.R[bone]
        return self

    def deltas(self):
        """Each bone's rest-to-posed transform (3x3, 3): what a rest point on it goes to."""
        out = {}
        for b in self.body.bones.values():
            if b.parent:
                L0, t0 = out[b.parent]
            else:
                L0, t0 = np.eye(3), self.shift.copy()
            R = self.R[b.name]
            # x -> L0 (R (x - h) + h) + t0
            out[b.name] = (L0 @ R, L0 @ (b.head - R @ b.head) + t0)
        return out


def ik_leg(pose, chain, target, bend, foot_dirs=(), lift_axis=(1, 0, 0)):
    """Sets a leg's turns so the end of its second bone is at `target` (armature space): chain is the
    bones, top down; bend: which way the middle joint goes (a direction, roughly forward or back);
    foot_dirs: for the bones after the second, the direction each points (armature space)."""
    D = pose.deltas()
    top = pose.body.bones[chain[0]]
    par = top.parent
    Lp, tp = D[par] if par else (np.eye(3), pose.shift)
    inv = np.linalg.inv(Lp)
    T = inv @ (np.asarray(target) - tp)                  # the target in the parent's rest space
    b1, b2 = pose.body.bones[chain[0]], pose.body.bones[chain[1]]
    hip = b1.head
    L1 = np.linalg.norm(b1.tail - b1.head)
    L2 = np.linalg.norm(b2.tail - b2.head)
    v = T - hip
    dist = np.clip(np.linalg.norm(v), abs(L1 - L2) + 1e-4, (L1 + L2) * 0.999)
    vd = unit(v)
    bend = inv @ np.asarray(bend, float)
    bn = unit(bend - vd * (bend @ vd))                     # the bend's direction across the reach
    cosA = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist)
    A = math.acos(np.clip(cosA, -1, 1))
    d1 = vd * math.cos(A) + bn * math.sin(A)               # the first bone's direction
    knee = hip + d1 * L1
    d2 = unit(hip + vd * dist - knee)
    # (the first bone's turn replaces what it had; the second's is taken in the first's turned frame)
    pose.R[chain[0]] = rot_between(unit(b1.tail - b1.head), d1)
    pose.R[chain[1]] = rot_between(unit(b2.tail - b2.head), pose.R[chain[0]].T @ d2)
    acc = pose.R[chain[0]] @ pose.R[chain[1]]
    for name, want in zip(chain[2:], foot_dirs):
        b = pose.body.bones[name]
        w = inv @ unit(want)                               # the direction wanted, in the parent's rest space
        pose.R[name] = rot_between(unit(b.tail - b.head), acc.T @ w)
        acc = acc @ pose.R[name]
    return knee


def write_action(arm, body, name, poses):
    """Keys poses (a list, one a frame from frame 0) as action `name`."""
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act
    root = [b.name for b in body.bones.values() if not b.parent][0]
    scaled = set()
    for pose in poses:
        scaled |= set(pose.scale)
    rest = {pb.name: np.array(pb.bone.matrix_local.to_3x3()) for pb in arm.pose.bones}
    prev = {}
    for f, pose in enumerate(poses):
        for pb in arm.pose.bones:
            B = rest[pb.name]
            R = pose.R[pb.name]
            q = Matrix((B.T @ R @ B).tolist()).to_quaternion()
            if pb.name in prev and q.dot(prev[pb.name]) < 0:
                q = -q
            prev[pb.name] = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f, group=pb.name)
            if pb.name == root:
                pb.location = Vector((B.T @ pose.shift).tolist())
                pb.keyframe_insert("location", frame=f, group=pb.name)
            if pb.name in scaled:
                pb.scale = Vector(pose.scale.get(pb.name, (1, 1, 1)))
                pb.keyframe_insert("scale", frame=f, group=pb.name)
    for fc in iter_fcurves(act):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    return act


def iter_fcurves(action):
    if hasattr(action, "layers") and action.layers:
        for lay in action.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    yield from cb.fcurves
    else:
        yield from action.fcurves


# ====================================================================== making one

class Made:
    pass


def make_body_mesh(body, step, faces, pad, name="body"):
    t = time.time()
    F, lo = sample(body, step, pad)
    v, f = surface(F, lo, step)
    log(f"{body.name}: field {F.shape} ({time.time() - t:.1f} s), surface {len(f):,} triangles")
    ob = new_mesh_object(name, v, f)
    dropped = keep_largest(ob)
    decimate(ob, faces)
    smooth_shade(ob)
    log(f"{body.name}: decimated to {len(ob.data.polygons):,} faces" + (f", {dropped} loose vertices dropped"
                                                                         if dropped else ""))
    return ob, F, lo


def paint(body, ob, F, lo, step, size, coat, variant, tau, ao_reach):
    t = time.time()
    # where the UV map lays two parts on the same texels, unwrap again with islands of faces turned less apart
    for angle in (None, 28, 22, 16):
        if angle is not None:
            unwrap(ob, angle=angle)
        pos, nor, mask, over = rasterize(ob, size)
        if over <= size * size // 100000:          # (a few texels: a smaller angle packs the map worse)
            break
        log(f"{body.name}: {over:,} texels where the UV map overlaps itself" + ("" if angle == 16 else ": again"))
    P, N = pos[mask].astype(float), nor[mask].astype(float)
    R = regions(body, P, tau)
    col = np.clip(coat(P, N, R, variant), 0, 1)
    if ao_reach > 0:
        ao = occlusion(euclidean(F, step), lo, step, P, N, ao_reach)
        col = col * (0.45 + 0.55 * ao)[:, None]
    img = np.zeros((size, size, 3))
    img[mask] = col
    img = dilate(img, mask)
    log(f"{body.name}: painted {mask.sum():,} texels ({time.time() - t:.1f} s)")
    return img


def add_eyes(body, arm, eye_img, eye_glow=None, name="eyes", rough=0.12):
    """The eyes as one object, on their bones (each eye wholly on its own)."""
    verts, faces, uvs, owners = [], [], [], []
    for (c, r, g, u, bone, shape) in body.eyes:
        v, f, uv = eye_mesh(c, r, g, u, shape=shape)
        base = len(verts)
        verts.extend(v)
        faces.extend([tuple(i + base for i in ff) for ff in f])
        uvs.extend(uv)
        owners.extend([bone] * len(v))
    ob = new_mesh_object(name, verts, faces)
    me = ob.data
    uvl = me.uv_layers.new(name="UVMap")
    for poly in me.polygons:
        for li in poly.loop_indices:
            uvl.data[li].uv = uvs[me.loops[li].vertex_index]
    smooth_shade(ob)
    mat = material("pet_eyes", eye_img, rough=rough, emit_image=eye_glow, emit=4.0 if eye_glow is not None else 0)
    me.materials.append(mat)
    for bone in set(owners):
        g = ob.vertex_groups.new(name=bone)
        g.add([i for i, o in enumerate(owners) if o == bone], 1.0, "REPLACE")
    ob.parent = arm
    m = ob.modifiers.new("armature", "ARMATURE")
    m.object = arm
    return ob


def fresh_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = FPS


def export(path, arm, extras):
    for k, v in extras.items():
        arm[k] = v
    for a in bpy.data.actions:
        a.use_fake_user = True
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_animation_mode="ACTIONS",
                              export_apply=False, export_yup=True, export_skins=True, export_influence_nb=4,
                              export_morph=False, export_extras=True, export_force_sampling=True,
                              export_optimize_animation_size=True, export_image_format="AUTO",
                              export_vertex_color="NONE", export_jpeg_quality=90, export_def_bones=False,
                              export_lights=False, export_cameras=False)
    g = glb_finish.Glb(path)
    glb_finish.plain_materials(g)
    share_accessors(g)
    size = g.save(path)
    log(f"exported {path} ({size / 1e6:.2f} MB)")


def share_accessors(g):
    """Parts that are the same shape (a colour each) share their vertices in the file."""
    seen = {}
    remap = {}
    for i, a in enumerate(g.js.get("accessors", [])):
        if "bufferView" not in a:
            continue
        key = (a["componentType"], a["count"], a["type"], a.get("byteOffset", 0),
               hash(bytes(g.view(a["bufferView"]))))
        if key in seen:
            remap[i] = seen[key]
        else:
            seen[key] = i
    for mesh in g.js.get("meshes", []):
        for p in mesh["primitives"]:
            p["attributes"] = {k: remap.get(v, v) for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = remap.get(p["indices"], p["indices"])


def save_blend(path):
    for a in bpy.data.actions:
        a.use_fake_user = True
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)


# ====================================================================== the command line

def main(argv):
    import pets_species
    kinds, only, out, quick = [], None, os.path.join(HERE, "export", "pets"), False
    for a in argv:
        if a.startswith("only="):
            only = [int(x) for x in a[5:].split(",") if x]
        elif a.startswith("out="):
            out = a[4:]
        elif a == "quick":
            quick = True
        else:
            kinds.append(a)
    if not kinds or kinds == ["all"]:
        kinds = list(pets_species.KINDS)
    os.makedirs(out, exist_ok=True)
    for k in kinds:
        pets_species.KINDS[k](out, only=only, quick=quick)
    log("done")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
