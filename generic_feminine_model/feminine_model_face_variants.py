"""
Swappable facial features for the feminine model - the base for game variations.

Each feature comes in three variants, each variant in its own collection
(tick one per group in the Outliner, or run the "face_variants.py" text:
set_face_variant("mouth", "B")):

  Mouths    Mouth_A_Full      full lips (the rebuilt face's own)
            Mouth_B_Wide      wide, thinner lips, corners turned up a touch
            Mouth_C_Heart     small, pouty, a strong cupid's bow
            (each with its own teeth and tongue inside the mouth pocket)
  Noses     Nose_A_Straight   the rebuilt face's own
            Nose_B_Button     shorter, upturned, softer bridge
            Nose_C_Aquiline   higher bridge, longer tip
  Ears      Ears_A_Round      rounded human ears
            Ears_B_Pointed    half-elf points
            Ears_C_Elven      long, swept-back elven ears
  Eyebrows  Brows_A_Arched    the painted brows
            Brows_B_Soft      soft, straighter, brown
            Brows_C_Thin      thin, high-arched
  Makeup    Makeup_A_Noir     black winged liner, black lipstick
            Makeup_B_Rose     bronze liner, rose-gold shadow, peach blush, rose lips
            Makeup_C_Plum     smoky plum shadow, plum lips

The mouth, nose and ears are cut out of the body and become separate part
objects; every variant of a part shares the cut's edge loop exactly (same
positions, weights and normals), so any variant closes the body seamlessly.
The old ears go (their place is smoothed over) and new, clean parametric ears
sit on the head. Eyebrows and makeup (liner, lashes, shadow, blush) are decal
shells over the face; the base face texture loses its painted brows, liner and
lipstick. Lipstick is the lip colour of whichever mouth is active, set by the
active makeup collection (a driver on the "Lipstick" node group).

Usage (writes a new file):
  blender -b feminine_model_jump_shirt_clothsim.blend --factory-startup \\
      --python feminine_model_face_variants.py -- generic_feminine_model.blend

Runs on the file made by feminine_model_face_rebuild.py. The face rig (bones,
weights, expressions, animations) is added by feminine_model_face_rig.py.
Spaces: the rig's bone REST space; the face frame of feminine_model_face_rebuild.
"""

import bpy
import bmesh
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B            # noqa: E402
import feminine_model_face_hair_pants as FH      # noqa: E402
import feminine_model_face_rebuild as F          # noqa: E402

log = B.log
smoothstep = FH.smoothstep
HERE = os.path.dirname(os.path.abspath(__file__))
TEX_DIR = os.path.join(HERE, "face_variants")

MZ = F.MOUTH_Z
R9_U = F.MOUTH_W + F.MOUTH_RINGS[-1][0]          # the mouth's outer edge loop (the cut)
R9_Z = F.MOUTH_RINGS[-1][1]
NSEG = F.MOUTH_SEGS

MOUTHS = {
    "A": dict(name="Full", W=1.63, up=0.47, lo=0.76, bulge=(0.10, 0.13), bow=0.04, lift=0.0),
    "B": dict(name="Wide", W=1.90, up=0.31, lo=0.48, bulge=(0.07, 0.09), bow=0.025, lift=0.05),
    "C": dict(name="Heart", W=1.30, up=0.50, lo=0.60, bulge=(0.14, 0.17), bow=0.09, lift=-0.025),
}
NOSES = {
    "A": dict(name="Straight"),
    "B": dict(name="Button", tip_back=0.36, tip_up=0.20, bridge=-0.16, narrow=0.10),
    "C": dict(name="Aquiline", tip_back=-0.10, tip_up=-0.22, bridge=0.32, narrow=0.08),
}
EARS = {
    "A": dict(name="Round", H=3.3, Wd=1.75, tip=0.0, tip_deg=60.0, sharp=10, flare=20.0),
    "B": dict(name="Pointed", H=3.4, Wd=1.75, tip=0.95, tip_deg=62.0, sharp=14, flare=24.0),
    "C": dict(name="Elven", H=3.6, Wd=1.8, tip=2.6, tip_deg=58.0, sharp=24, flare=30.0),
}
# the nose part (u, z of its left half; mirrored)
NOSE_OUTLINE = [(0.0, 43.25), (0.55, 43.2), (0.75, 42.6), (0.95, 41.9), (1.25, 41.2), (1.45, 40.6),
                (1.45, 40.1), (1.2, 39.8), (0.7, 39.72), (0.0, 39.72)]
EAR_CUT = (2.5, 3.02, 41.5, 1.45, 2.35)          # |x| over, (y, z) centre, semi-axes of the cut
EAR_FILL_H = 0.22                                # the new skin's grid over the old ears' place
EAR_AXIS_Y, EAR_R = 1.5, 5.0                     # the head seen as a cylinder there
TEETH_UP = (0.22, 0.18, 0.18, 0.17, 0.17, 0.22)  # tooth widths, centre outwards (for W = 1.63)
TEETH_UP_H = (0.34, 0.31, 0.34, 0.30, 0.29, 0.28)
TEETH_LO = (0.16, 0.15, 0.16, 0.16, 0.17, 0.21)
TEETH_LO_H = (0.30, 0.29, 0.31, 0.28, 0.27, 0.26)



# ================================================================ small helpers
def mesh_loops(me):
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    cv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", cv)
    mi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", mi)
    return ls, lt, cv, mi


def corner_normals(me):
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", cn)
    return cn.reshape(-1, 3)


def boundary_loop(faces, all_faces=None):
    """The single boundary loop (ordered vertex ids) of a set of faces - with
    all_faces given, only where the set meets the rest (not the mesh's own
    holes inside it)."""
    cnt = {}
    for f in faces:
        for k in range(len(f)):
            e = (min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)]))
            cnt[e] = cnt.get(e, 0) + 1
    tot = None
    if all_faces is not None:
        tot = {}
        for f in all_faces:
            for k in range(len(f)):
                e = (min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)]))
                if e in cnt:
                    tot[e] = tot.get(e, 0) + 1
    nbr = {}
    for (a, b), c in cnt.items():
        if c == 1 and (tot is None or tot[(a, b)] == 2):
            nbr.setdefault(a, []).append(b)
            nbr.setdefault(b, []).append(a)
    if any(len(v) != 2 for v in nbr.values()):
        raise RuntimeError("the cut is not a clean loop")
    s0 = next(iter(nbr))
    loop, prev, cur = [s0], s0, nbr[s0][0]
    while cur != s0:
        loop.append(cur)
        a, b = nbr[cur]
        prev, cur = cur, (b if a == prev else a)
    if len(loop) != len(nbr):
        raise RuntimeError("the cut has more than one loop")
    return np.array(loop)


def thin_plate(X, free, edges, complete):
    """Minimise the squared umbrella Laplacian over the free vertices (the rest
    held): a smooth (thin-plate) fill. complete: vertices whose neighbourhood is
    fully in `edges`."""
    E = np.unique(np.sort(np.asarray(edges), 1), axis=0)
    E = np.concatenate([E, E[:, ::-1]])
    N = len(X)
    near = np.zeros(N, bool)
    near[E[free[E[:, 1]], 0]] = True
    rows = np.nonzero((free | near) & complete)[0]
    cols = np.unique(np.concatenate([rows, E[np.isin(E[:, 0], rows), 1]]))
    ci = -np.ones(N, np.int64)
    ci[cols] = np.arange(len(cols))
    ri = -np.ones(N, np.int64)
    ri[rows] = np.arange(len(rows))
    deg = np.bincount(E[:, 0], minlength=N).astype(float)
    Lm = np.zeros((len(rows), len(cols)))
    Lm[np.arange(len(rows)), ci[rows]] = -1.0
    er = E[np.isin(E[:, 0], rows)]
    np.add.at(Lm, (ri[er[:, 0]], ci[er[:, 1]]), 1.0 / deg[er[:, 0]])
    fc = free[cols]
    LF, LK = Lm[:, fc], Lm[:, ~fc]
    X = X.copy()
    X[cols[fc]] = np.linalg.solve(LF.T @ LF + 1e-9 * np.eye(LF.shape[1]), LF.T @ (-LK @ X[cols[~fc]]))
    return X


def ensure_collection(parent_name, child_name=None):
    sc = bpy.context.scene
    par = bpy.data.collections.get(parent_name) or bpy.data.collections.new(parent_name)
    if par.name not in sc.collection.children:
        sc.collection.children.link(par)
    if child_name is None:
        return par
    col = bpy.data.collections.get(child_name) or bpy.data.collections.new(child_name)
    if col.name not in par.children:
        par.children.link(col)
    for o in list(col.objects):
        me_ = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me_ is not None and me_.users == 0 and isinstance(me_, bpy.types.Mesh):
            bpy.data.meshes.remove(me_)
    return col


def mix_node(nt, data_type='RGBA', blend='MIX', loc=(0, 0)):
    """A Mix node and its enabled (factor, a, b, result) sockets."""
    nd = nt.nodes.new("ShaderNodeMix")
    nd.data_type = data_type
    nd.blend_type = blend
    nd.location = loc
    ins = [x for x in nd.inputs if x.enabled]
    out = [x for x in nd.outputs if x.enabled][0]
    return nd, ins[0], ins[1], ins[2], out


class Parts:
    """Makes part objects: skinned like the body, in the body's space."""

    def __init__(self, arm, body):
        self.arm, self.body = arm, body
        self.A = FH.rest_space(body, arm)
        self.src_mod = next(m for m in body.modifiers if m.type == 'ARMATURE')

    def make(self, name, col, V, faces, mats, *, fmat=None, uv=None, uv2=None, groups=None,
             normals=None, attrs=None, rig="skin"):
        """V rest-space (n, 3); faces lists of vertex ids; uv / uv2 per vertex (n, 2);
        groups {name: (n,) weights}; normals: (ids, (k, 3) rest-space normals) to
        fix (the seam), the rest smooth; attrs {name: (n,) float point data}."""
        me = bpy.data.meshes.new(name)
        me.from_pydata(FH.from_rest(self.A, np.asarray(V)).tolist(), [], [list(map(int, f)) for f in faces])
        me.update()
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        for nm, arr in (("UVMap", uv), ("UV2", uv2)):
            if arr is not None:
                layer = me.uv_layers.new(name=nm)
                layer.data.foreach_set("uv", np.asarray(arr, np.float32)[lv].ravel())
        if uv is not None:
            me.uv_layers["UVMap"].active_render = True
        for m in mats:
            me.materials.append(m)
        if fmat is not None:
            me.polygons.foreach_set("material_index", np.asarray(fmat, np.int32))
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        for nm, arr in (attrs or {}).items():
            at = me.attributes.new(nm, 'FLOAT', 'POINT')
            at.data.foreach_set("value", np.asarray(arr, np.float32))
        me.update()
        if normals is not None:
            ids, nr = normals
            vn = np.empty(len(me.vertices) * 3)
            me.vertex_normals.foreach_get("vector", vn)
            vn = vn.reshape(-1, 3)
            vn[ids] = FH.from_rest_dir(self.A, np.asarray(nr))
            me.normals_split_custom_set(vn[lv].tolist())
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        for gname, w in (groups or {}).items():
            vg = ob.vertex_groups.new(name=gname)
            w = np.asarray(w, float)
            for val in np.unique(np.round(w[w > 1e-4], 4)):
                vg.add([int(i) for i in np.nonzero(np.abs(np.round(w, 4) - val) < 1e-9)[0]], float(val), 'REPLACE')
        md = ob.modifiers.new("Armature", 'ARMATURE')
        md.object = self.arm
        md.use_deform_preserve_volume = self.src_mod.use_deform_preserve_volume
        ob.parent = self.arm
        ob.matrix_parent_inverse = self.arm.matrix_world.inverted() @ self.body.matrix_world.copy()
        ob.matrix_world = self.body.matrix_world.copy()
        ob["face_rig"] = rig
        return ob


# ================================================================ the body, cut
class Body:
    """The body mesh in rest space, with what the parts need from it."""

    def __init__(self, arm, body):
        self.ob, self.me = body, body.data
        self.A = FH.rest_space(body, arm)
        co, self.tri, _ed = FH.mesh_arrays(self.me)
        self.P = FH.to_rest(self.A, co)
        self.u, self.z, self.r = F.xyz_to_uzr(self.P)
        self.ls, self.lt, self.cv, self.mi = mesh_loops(self.me)
        cn = corner_normals(self.me) @ np.array(self.A.to_3x3()).T
        vn = np.zeros_like(self.P)
        np.add.at(vn, self.cv, cn)
        self.vn = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)
        uv = np.empty(len(self.me.loops) * 2, np.float32)
        self.me.uv_layers["UVMap"].data.foreach_get("uv", uv)
        self.uv_loop = uv.reshape(-1, 2)
        self.faces = [self.cv[s:s + t] for s, t in zip(self.ls, self.lt)]
        cen = np.array([self.P[f].mean(0) for f in self.faces])
        self.cu, self.cz, self.cr = F.xyz_to_uzr(cen)
        self.cen = cen
        self.gnames = [g.name for g in body.vertex_groups]
        W = np.zeros((len(self.P), len(self.gnames)))
        for v in self.me.vertices:
            for g in v.groups:
                W[v.index, g.group] = g.weight
        self.W = W
        self.bvh = FH._bvh(self.P, self.tri)
        md = np.zeros(len(self.P))
        if "mouth_depth" in self.me.attributes:
            self.me.attributes["mouth_depth"].data.foreach_get("value", md)
        self.mouth_depth = md

    def weights_of(self, ids):
        return {g: self.W[ids, k] for k, g in enumerate(self.gnames) if self.W[ids, k].max() > 1e-4}

    def weights_at(self, pts):
        """Body weights at the nearest body-surface point of every point."""
        Wp = F.weights_at(self.bvh, self.P[self.tri], self.W[self.tri], np.asarray(pts))
        return {g: Wp[:, k] for k, g in enumerate(self.gnames) if Wp[:, k].max() > 1e-4}

    def extract(self, fmask):
        """Vertices (old ids), local faces, per-vertex UVs and material ids of a face set."""
        fids = np.nonzero(fmask)[0]
        vids = np.unique(np.concatenate([self.faces[f] for f in fids]))
        loc = -np.ones(len(self.P), np.int64)
        loc[vids] = np.arange(len(vids))
        faces = [loc[self.faces[f]] for f in fids]
        uv = np.zeros((len(vids), 2))
        for f in fids:
            s, t = self.ls[f], self.lt[f]
            uv[loc[self.cv[s:s + t]]] = self.uv_loop[s:s + t]
        seam = boundary_loop([self.faces[f] for f in fids], self.faces)
        return dict(vids=vids, faces=faces, uv=uv, mat=self.mi[fids], seam=seam, seam_loc=loc[seam])


def select_parts(bd):
    front = np.abs(bd.cu) < 9.0
    ell = (bd.cu / R9_U) ** 2 + ((bd.cz - MZ) / R9_Z) ** 2
    mouth = front & ((ell < 0.999) | (bd.mi == 2)) & (bd.cr > 2.5)
    half = np.array(NOSE_OUTLINE)
    npoly = np.concatenate([half, half[::-1][1:-1] * [-1, 1]])
    nose = front & F.inside(npoly, np.stack([bd.cu, bd.cz], 1)) & ~mouth & (bd.mi == 1)
    ears = {}
    xo, yc, zc, ay, az = EAR_CUT
    for side, key in ((1, "L"), (-1, "R")):
        cut = (side * bd.cen[:, 0] > xo) & (((bd.cen[:, 1] - yc) / ay) ** 2 + ((bd.cen[:, 2] - zc) / az) ** 2 < 1)
        ears[key] = untangle_cut(bd, cut, side)
    return mouth, nose, ears


def ear_cyl(P, side):
    """The head round the ears seen as a cylinder: (arc length, z)."""
    return np.stack([np.arctan2(P[:, 1] - EAR_AXIS_Y, side * P[:, 0]) * EAR_R, P[:, 2]], 1)


def untangle_cut(bd, cut, side, rounds=12):
    """Grow the cut where its outline, seen round the head, crosses itself
    (the skin folds under the old ear's lobe)."""
    vf = {}
    for f, fv in enumerate(bd.faces):
        for v in fv:
            vf.setdefault(int(v), []).append(f)
    for _ in range(rounds):
        loop = boundary_loop([bd.faces[f] for f in np.nonzero(cut)[0]], bd.faces)
        uz = ear_cyl(bd.P[loop], side)
        n = len(uz)
        a, b = uz, np.roll(uz, -1, 0)
        bad = set()
        for i in range(n):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                def cr(p, q, r):
                    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                if cr(a[i], b[i], a[j]) * cr(a[i], b[i], b[j]) < 0 and cr(a[j], b[j], a[i]) * cr(a[j], b[j], b[i]) < 0:
                    bad.update((i, (i + 1) % n, j, (j + 1) % n))
        if not bad:
            return cut
        for k in bad:
            cut[vf[int(loop[k])]] = True
    raise RuntimeError("could not untangle the ear cut")


# ================================================================ mouths
def mouth_base_surface(bd):
    """r(u, z) of the face round the mouth with the lips taken away: the face as
    it is, less the rebuilt mouth's own lip bulge and lip-line groove (so every
    mouth meets the face as smoothly as the first)."""
    h = 0.03
    U = np.arange(-2.9, 2.9 + 1e-6, h)
    Z = np.arange(37.2, 40.1 + 1e-6, h)
    r = np.full((len(Z), len(U)), np.nan)
    sn, cs = np.sin(U / F.R0), np.cos(U / F.R0)
    for j, z in enumerate(Z):
        o = Vector((F.FACE_X0, F.AXIS_Y, float(z)))
        for i in range(len(U)):
            d = Vector((sn[i], -cs[i], 0.0))
            hit = bd.bvh.ray_cast(o + d * 30.0, -d, 30.0)
            if hit[0] is not None:
                r[j, i] = (hit[0] - o).length
    UU, ZZ = np.meshgrid(U, Z)
    r = np.where(np.isnan(r), np.nanmean(r), r)
    inside_ = (UU / R9_U) ** 2 + ((ZZ - MZ) / R9_Z) ** 2 < 1.0
    bs = [b for _a, b in F.MOUTH_RINGS[:len(F.MOUTH_CREASE) + 1]]
    crease = np.interp(np.abs(ZZ - MZ), bs, list(F.MOUTH_CREASE) + [0.0])
    crease *= np.clip(1 - (UU / (F.MOUTH_W + 0.12)) ** 2, 0, 1) ** 0.25 * (np.abs(UU) < F.MOUTH_W + 0.12)
    G = np.where(inside_, r - F.lip_bulge(UU, ZZ) - crease, r)

    def at(u, z):
        return FH._bilinear(G, (np.asarray(z, float) - Z[0]) / h, (np.asarray(u, float) - U[0]) / h)
    return at


def lip_shape(v, u):
    """Upper / lower lip heights over the slit, and the slit's height, at u."""
    W = v["W"]
    u = np.asarray(u, float)
    t = np.clip(1.0 - (u / W) ** 2, 0.0, None)
    up = v["up"] * t ** 0.8 - v["bow"] * np.exp(-(u / 0.16) ** 2) * t
    lo = v["lo"] * t ** 0.9
    slit = MZ + v["lift"] * np.clip(np.abs(u) / W, 0, 1.2) ** 2
    return up, lo, slit


def lip_bulge_v(v, u, z):
    up, lo, slit = lip_shape(v, u)
    dz = np.asarray(z, float) - slit
    t = np.where(dz >= 0, dz / np.maximum(up, 1e-6), -dz / np.maximum(lo, 1e-6))
    amp = np.where(dz >= 0, v["bulge"][0], v["bulge"][1]) * np.clip(1 - (np.asarray(u, float) / v["W"]) ** 2, 0, 1)
    return amp * np.where(t < 1, np.sin(np.pi * np.clip(t, 0, 1)) ** 2, 0.0)


def ring9_order(bd, part):
    """The cut's vertices (body ids) in the order of the mouth's edge loops."""
    seam = part["seam"]
    phi = np.arctan2((bd.z[seam] - MZ) / R9_Z, bd.u[seam] / R9_U) % (2 * np.pi)
    j = np.round(phi / (2 * np.pi) * NSEG).astype(int) % NSEG
    if len(np.unique(j)) != NSEG:
        raise RuntimeError("the mouth's outer loop is not the expected 64-vertex loop")
    out = np.empty(NSEG, np.int64)
    out[j] = seam
    return out


def build_mouth(bd, v, r_base, r9):
    """Rings round the slit (outwards, the last one the cut), the pocket (inwards):
    rest-space vertices, faces (quads, material 0 lips / 1 pocket) and data."""
    phi = 2 * np.pi * np.arange(NSEG) / NSEG
    cs, sn = np.cos(phi), np.sin(phi)
    q = NSEG // 4
    cs[[q, 3 * q]] = 0.0
    sn[[0, 2 * q]] = 0.0
    W = v["W"]
    a9 = R9_U - W
    V, UZ, ZE, DEP, rings = [], [], [], [], []
    for k, (a, b) in enumerate(F.MOUTH_RINGS):
        if k == len(F.MOUTH_RINGS) - 1:
            ids = np.arange(len(V), len(V) + NSEG)
            V.extend(bd.P[r9])
            UZ.extend(np.stack([bd.u[r9], bd.z[r9]], 1))
            ZE.extend(bd.z[r9])
            DEP.extend(np.zeros(NSEG))
            rings.append(ids)
            continue
        a_ = a * a9 / F.MOUTH_RINGS[-1][0]
        u = (W + a_) * cs
        fade = 1.0 - k / (len(F.MOUTH_RINGS) - 1)
        lift = v["lift"] * np.clip(np.abs(u) / W, 0, 1.2) ** 2 * fade
        z = MZ + b * sn + lift
        crease = F.MOUTH_CREASE[k] if k < len(F.MOUTH_CREASE) else 0.0
        r = r_base(u, z) + lip_bulge_v(v, u, z) + crease
        ids = np.arange(len(V), len(V) + NSEG)
        V.extend(F.uz_to_xyz(u, z, r))
        UZ.extend(np.stack([u, z], 1))
        ZE.extend(MZ + 0.06 * sn if k == 0 else z - lift)
        DEP.extend(np.zeros(NSEG))
        rings.append(ids)
    pocket = []
    dmax = F.MOUTH_POCKET[-1][0] + 0.12
    for d, hh, nn in F.MOUTH_POCKET:
        u, z = (W - nn * W / F.MOUTH_W) * cs, MZ + hh * sn
        r = r_base(u, np.full_like(u, MZ)) + F.MOUTH_CREASE[0] - d
        ids = np.arange(len(V), len(V) + NSEG)
        V.extend(F.uz_to_xyz(u, z, r))
        UZ.extend(np.stack([u, z], 1))
        ZE.extend(z)
        DEP.extend(np.full(NSEG, d / dmax))
        pocket.append(ids)
    cap = len(V)
    V.append(F.uz_to_xyz(0.0, MZ, float(r_base(0.0, MZ)) + F.MOUTH_CREASE[0] - dmax))
    UZ.append((0.0, MZ))
    ZE.append(MZ)
    DEP.append(1.0)
    faces, fmat = [], []
    for quad in F.ring_quads(rings[::-1]):
        faces.append(quad)
        fmat.append(0)
    for quad in F.ring_quads([rings[0]] + pocket):
        faces.append(quad)
        fmat.append(1)
    last = pocket[-1]
    for j in range(NSEG):
        faces.append((last[j], last[(j + 1) % NSEG], cap))
        fmat.append(1)
    return dict(V=np.array(V), UZ=np.array(UZ), faces=faces, fmat=fmat, z_eff=np.array(ZE),
                depth=np.array(DEP), seam=rings[-1])


def mouth_from_body(bd, part):
    """Variant A: the rebuilt face's own mouth, as it is; the slit's upper and
    lower edge vertices (which coincide) told apart by their neighbours."""
    vids = part["vids"]
    V = bd.P[vids]
    u, z = bd.u[vids], bd.z[vids]
    ze = z.copy()
    slit = (np.abs(z - MZ) < 1e-4) & (np.abs(u) < F.MOUTH_W - 1e-3)
    nb = {i: [] for i in np.nonzero(slit)[0]}
    for f, m in zip(part["faces"], part["mat"]):
        if m != 1:
            continue
        for i in f:
            if i in nb:
                nb[i].extend(int(k) for k in f if not slit[k])
    for i, ks in nb.items():
        side = np.sign(np.mean(z[ks]) - MZ) if ks else 0.0
        ze[i] = MZ + 0.06 * side
    fmat = [0 if m == 1 else 1 for m in part["mat"]]
    return dict(V=V, UZ=np.stack([u, z], 1), faces=part["faces"], fmat=fmat, z_eff=ze,
                depth=bd.mouth_depth[vids], seam=part["seam_loc"])


def superellipsoid(nu=10, nv=8, e=0.35):
    """Unit rounded box: vertices and quads (poles as triangles)."""
    th = np.linspace(-np.pi / 2, np.pi / 2, nv + 1)
    ph = np.linspace(-np.pi, np.pi, nu, endpoint=False)

    def sp(x, p):
        return np.sign(x) * np.abs(x) ** p
    V = [(0.0, 0.0, -1.0)]
    for t in th[1:-1]:
        for p in ph:
            V.append((sp(np.cos(t), e) * sp(np.cos(p), e), sp(np.cos(t), e) * sp(np.sin(p), e), sp(np.sin(t), e)))
    V.append((0.0, 0.0, 1.0))
    V = np.array(V)
    F_ = []
    rows = nv - 1
    idx = lambda r, c: 1 + r * nu + (c % nu)
    for c in range(nu):
        F_.append((0, idx(0, c + 1), idx(0, c)))
    for r in range(rows - 1):
        for c in range(nu):
            F_.append((idx(r, c), idx(r, c + 1), idx(r + 1, c + 1), idx(r + 1, c)))
    top = len(V) - 1
    for c in range(nu):
        F_.append((idx(rows - 1, c), idx(rows - 1, c + 1), top))
    return V, F_


def build_teeth(v, r_base, upper):
    """A row of rounded teeth on an arch inside the mouth pocket, their roots
    buried in its wall: rest-space vertices and faces."""
    W = v["W"]
    s = W / F.MOUTH_W
    widths = np.array(TEETH_UP if upper else TEETH_LO) * s
    heights = np.array(TEETH_UP_H if upper else TEETH_LO_H)
    d0 = 0.50 if upper else 0.58
    k_arch = (1.15 - d0) / (0.72 * W) ** 2
    uv, fv = superellipsoid()
    V, Fs = [], []
    for side in (1, -1):
        arc = 0.0
        for w_, h_ in zip(widths, heights):
            uc = side * (arc + w_ / 2)
            arc += w_ * 1.02
            dc = d0 + k_arch * uc ** 2
            tu, td = 1.0, 2 * k_arch * uc
            n = math.hypot(tu, td)
            tu, td = tu / n, td / n
            thick = 0.13 if abs(uc) < 0.5 * s else 0.19
            # local box: x along the arch, y through the tooth, z up
            half = np.array([w_ / 2 * 0.92, thick / 2, h_ / 2])
            p = uv * half
            zc = (MZ + 0.005 + h_ / 2) if upper else (MZ - 0.005 - h_ / 2)
            uu = uc + p[:, 0] * tu - p[:, 1] * td
            dd = dc + p[:, 0] * td + p[:, 1] * tu
            zz = zc + p[:, 2]
            rr = r_base(uu, np.full_like(uu, MZ)) + F.MOUTH_CREASE[0] - dd
            base = len(V)
            V.extend(F.uz_to_xyz(uu, zz, rr))
            Fs.extend([tuple(base + i for i in f) for f in fv])
    return np.array(V), Fs


def build_tongue(v, r_base):
    W = v["W"]
    uv, fv = superellipsoid(16, 10, 0.8)
    half = np.array([0.62 * W / F.MOUTH_W * 1.05, 0.5, 0.15])
    p = uv * half
    p[:, 2] = np.where(p[:, 2] > 0, p[:, 2] * 0.8, p[:, 2])
    uu, dd, zz = p[:, 0], 1.2 + p[:, 1], MZ - 0.33 + p[:, 2] - 0.06 * (p[:, 1] / half[1])
    rr = r_base(uu, np.full_like(uu, MZ)) + F.MOUTH_CREASE[0] - dd
    return F.uz_to_xyz(uu, zz, rr), fv


# ================================================================ noses
def nose_variant(bd, part, v):
    vids = part["vids"]
    u, z, r = bd.u[vids].copy(), bd.z[vids].copy(), bd.r[vids].copy()
    if "tip_back" not in v:
        return bd.P[vids]
    seam_uz = np.stack([bd.u[part["seam"]], bd.z[part["seam"]]], 1)
    d = F.dist_to_poly(seam_uz, np.stack([u, z], 1))
    T = smoothstep(0.06, 0.5, d)
    g_tip = np.exp(-((u / 0.55) ** 2 + ((z - 40.45) / 0.5) ** 2))
    g_br = np.exp(-(u / 0.34) ** 2) * smoothstep(40.5, 41.3, z) * (1 - smoothstep(42.5, 43.1, z))
    g_al = np.exp(-(((np.abs(u) - 0.62) / 0.36) ** 2 + ((z - 40.05) / 0.32) ** 2))
    dr = (-v["tip_back"] * g_tip + v["bridge"] * g_br) * T
    dz = v["tip_up"] * np.maximum(g_tip, 0.6 * g_al) * T
    du = -v["narrow"] * np.sign(u) * g_al * T
    return F.uz_to_xyz(u + du, z + dz, r + dr)


# ================================================================ ears
def fill_ear_hole(bd, cut_faces):
    """New smooth skin over the hole the old ear leaves: a triangulation of the
    hole (seen round the head) faired (thin plate) into the head round it.
    Returns the new vertices (rest), their faces (negative ids = the cut's
    vertices, -1 - k) and the cut loop (body ids)."""
    loop = boundary_loop([bd.faces[f] for f in np.nonzero(cut_faces)[0]], bd.faces)
    nl = len(loop)
    PL = bd.P[loop]
    side = np.sign(PL[:, 0].mean())
    # the hole seen round the head (a cylinder about a vertical axis through the
    # head): u = arc length, z - a simple outline there
    uz = ear_cyl(PL, side)
    if F.signed_area(uz) < 0:
        loop, PL, uz = loop[::-1], PL[::-1], uz[::-1]
    h = EAR_FILL_H
    GU, GZ = np.meshgrid(np.arange(uz[:, 0].min(), uz[:, 0].max() + h, h), np.arange(uz[:, 1].min(), uz[:, 1].max() + h, h))
    G2 = np.stack([GU.ravel(), GZ.ravel()], 1)
    G2 = G2[F.inside(uz, G2)]
    G2 = G2[F.dist_to_poly(uz, G2) > 0.6 * h]
    pts = np.concatenate([uz, G2])
    edges = [(k, (k + 1) % nl) for k in range(nl)]
    T = F.cdt(pts, edges)
    T = F.ccw(F.keep_regions(T, pts, edges, lambda c: F.inside(uz, c)), pts)
    # new points start on a cylinder through the cut (radius: the cut's mean)
    rad = np.hypot(side * PL[:, 0], PL[:, 1] - EAR_AXIS_Y).mean()
    th = G2[:, 0] / EAR_R
    G = np.stack([side * rad * np.cos(th), EAR_AXIS_Y + rad * np.sin(th), G2[:, 1]], 1)
    # faces: new vertices 0.., the cut's -1 - k
    T = [tuple(int(i) - nl if i >= nl else -1 - int(i) for i in t) for t in T]
    q0 = [PL[-1 - i] if i < 0 else G[i] for i in T[0]]
    if np.cross(q0[1] - q0[0], q0[2] - q0[0])[0] * side < 0:
        T = [t[::-1] for t in T]
    Xn = G
    # the old skin round the cut (two rings) held, for the fairing
    kept = ~cut_faces
    ring1 = set()
    on_loop = np.zeros(len(bd.P), bool)
    on_loop[loop] = True
    near_faces = [f for f in np.nonzero(kept)[0] if on_loop[bd.faces[f]].any()]
    for f in near_faces:
        ring1.update(int(i) for i in bd.faces[f])
    r1 = np.zeros(len(bd.P), bool)
    r1[list(ring1)] = True
    near2 = [f for f in np.nonzero(kept)[0] if r1[bd.faces[f]].any()]
    old_ids = {int(v): len(G) + k for k, v in enumerate(loop)}
    extra = []
    Eall = []
    for f in near2:
        for i in bd.faces[f]:
            if int(i) not in old_ids:
                old_ids[int(i)] = len(G) + nl + len(extra)
                extra.append(int(i))
        idx = np.array([old_ids[int(i)] for i in bd.faces[f]])
        Eall.append(np.stack([idx, np.roll(idx, -1)], 1))
    Tm = [[i if i >= 0 else len(G) + (-1 - i) for i in t] for t in T]
    for t in Tm:
        Eall.append(np.array([[t[k], t[(k + 1) % len(t)]] for k in range(len(t))]))
    X = np.concatenate([Xn, bd.P[loop], bd.P[extra]])
    free = np.zeros(len(X), bool)
    free[:len(G)] = True
    complete = np.zeros(len(X), bool)
    complete[:len(G) + nl] = True
    for f in near_faces:                     # ring-1 vertices: their faces are all in near2
        for i in bd.faces[f]:
            complete[old_ids[int(i)]] = True
    X = thin_plate(X, free, np.concatenate(Eall), complete)
    return X[:len(G)], [tuple(t) for t in T], loop, side


def ear_frame(bd, Pn, side):
    """The ear's anchor on the head (after the fill) and its axes: out (the
    head's normal), up (tilted back a little), back."""
    yc, zc = EAR_CUT[1], EAR_CUT[2]
    d = np.hypot(Pn[:, 1] - yc, Pn[:, 2] - zc)
    near = Pn[d < 0.9]
    c = near.mean(0)
    _u, _s, vt = np.linalg.svd(near - c)
    n = vt[2] * np.sign(vt[2][0] * side)
    up = np.array([0.0, 0.22, 1.0])
    up -= (up @ n) * n
    up /= np.linalg.norm(up)
    back = np.cross(up, n)
    if back[1] < 0:
        back = -back
    return c, n, up, back


def build_ear(v, c, n, up, back, side):
    """A stylised ear: a leaf-shaped lamina (outline per variant) standing off
    the head, flaring back from its front edge, with a rolled rim (helix), a
    bowl (concha) and the front edge and back sheet buried in the head."""
    a, cc = v["Wd"] / 2, v["H"] / 2
    O = np.array([0.1, 0.05])                   # the shape's centre (back, up) from the anchor
    psi = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    R = 1.0 / np.sqrt((np.cos(psi) / a) ** 2 + (np.sin(psi) / cc) ** 2)
    R *= 1.0 - 0.10 * np.clip(-np.sin(psi), 0, 1) ** 2        # a narrower lobe
    tip = math.radians(v["tip_deg"])
    R += v["tip"] * np.clip(np.cos(psi - tip), 0, 1) ** v["sharp"]
    dirs = np.stack([np.cos(psi), np.sin(psi)], 1)
    b_front = O[0] - a * 0.85
    alpha = math.radians(v["flare"])
    t_front = [0.0, 0.15, 0.3, 0.45, 0.6, 0.72, 0.82, 0.9, 0.95, 1.0]
    t_back = [0.95, 0.85, 0.7, 0.5, 0.3]
    q_con = O + np.array([-0.12, -0.3])

    def base_w(q):
        return (q[..., 0] - b_front) * math.tan(alpha) - 0.06

    def relief(t, q):
        rim = 0.13 * smoothstep(0.72, 0.97, t)
        bowl = 0.15 * np.exp(-np.sum((q - q_con) ** 2, -1) / (2 * 0.36 ** 2)) * (1 - smoothstep(0.6, 0.9, t))
        anti = 0.07 * np.exp(-((t - 0.62) / 0.1) ** 2) * np.clip(np.sin(psi + 0.4), 0, 1)
        return rim - bowl + anti

    V, AO, rings = [], [], []
    thick = 0.2
    for t in t_front:
        q = O[None] + dirs * (t * R)[:, None]
        w = np.maximum(base_w(q) + thick / 2 + relief(t, q), base_w(q) - thick / 2 + 0.07)
        ao = 1.0 - 0.55 * np.exp(-np.sum((q - q_con) ** 2, -1) / (2 * 0.36 ** 2)) * (1 - smoothstep(0.6, 0.9, t))
        if t == 0.0:
            q, w, ao = q[:1], w[:1], ao[:1]
        rings.append(np.arange(len(V), len(V) + len(q)))
        V.extend(zip(q[:, 0], q[:, 1], w))
        AO.extend(ao)
    # the rim: rolled over from the front sheet to the back one
    q1 = O[None] + dirs * R[:, None]
    wf = base_w(q1) + thick / 2 + relief(1.0, q1)
    wb = base_w(q1) - thick / 2
    rho = (wf - wb) / 2
    for th in np.linspace(0, np.pi, 6)[1:-1]:
        q = O[None] + dirs * (R + rho * np.sin(th) * 0.9)[:, None]
        w = (wf + wb) / 2 + rho * np.cos(th)
        rings.append(np.arange(len(V), len(V) + len(q)))
        V.extend(zip(q[:, 0], q[:, 1], w))
        AO.extend(np.full(len(q), 1.0))
    for t in [1.0] + t_back:
        q = O[None] + dirs * (t * R)[:, None]
        w = base_w(q) - thick / 2
        rings.append(np.arange(len(V), len(V) + len(q)))
        V.extend(zip(q[:, 0], q[:, 1], w))
        AO.extend(np.full(len(q), 0.8))
    V = np.array(V)
    faces = []
    ns = len(psi)
    c0 = rings[0][0]
    for j in range(ns):
        faces.append((c0, rings[1][j], rings[1][(j + 1) % ns]))
    for ra, rb in zip(rings[1:-1], rings[2:]):
        for j in range(ns):
            faces.append((ra[j], rb[j], rb[(j + 1) % ns], ra[(j + 1) % ns]))
    # rest space: anchor + back * b + up * h + out * w (mirrored per side by the axes)
    P = c[None] + V[:, :1] * back[None] + V[:, 1:2] * up[None] + V[:, 2:3] * n[None]
    if side < 0:
        faces = [f[::-1] for f in faces]
    # outward winding check: the front sheet's normal points along n
    f0 = faces[ns + 5]
    nrm = np.cross(P[f0[1]] - P[f0[0]], P[f0[2]] - P[f0[0]])
    if nrm @ n < 0:
        faces = [f[::-1] for f in faces]
    uv = (V[:, :2] - V[:, :2].min(0)) / np.ptp(V[:, :2], 0).max()
    return P, faces, np.array(AO), uv


def ear_skin_uv(bd, fills):
    """A texture coordinate on plain skin right next to the ear cuts: the one
    (of the skin along the cuts) whose colour is closest to their median."""
    cut = bd.ear_cut["L"] | bd.ear_cut["R"]
    on = np.zeros(len(bd.P), bool)
    for fill in fills.values():
        on[fill[2]] = True
    uvs = []
    for f in np.nonzero(~cut)[0]:
        s_, t_ = bd.ls[f], bd.lt[f]
        for k in range(t_):
            if on[bd.cv[s_ + k]]:
                uvs.append(bd.uv_loop[s_ + k])
    uvs = np.array(uvs)
    px = F._img_array("skin_basecolor.png")
    col = F._sample(px, uvs)[:, :3]
    del px
    return uvs[np.argmin(np.linalg.norm(col - np.median(col, 0), axis=1))]


def ear_material(bd):
    """The body's skin shader with its textures replaced by the values of the
    skin next to the ears (base colour times a little shading in the bowl)."""
    if "Ear_Skin" in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials["Ear_Skin"])
    m = bd.me.materials[0].copy()
    m.name = "Ear_Skin"
    nt = m.node_tree
    for nd in [n_ for n_ in nt.nodes if n_.type == 'TEX_IMAGE' and n_.image is not None]:
        img = nd.image
        px = F._img_array(img.name)
        val = F._sample(px, bd.ear_uv[None])[0, :3]
        del px
        is_color = img.colorspace_settings.name == 'sRGB'
        if is_color:
            val = np.where(val <= 0.04045, val / 12.92, ((val + 0.055) / 1.055) ** 2.4)
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.location = nd.location
        rgb.outputs[0].default_value = tuple(float(x) for x in val) + (1.0,)
        targets = [l.to_socket for l in nd.outputs["Color"].links]
        nt.nodes.remove(nd)
        src = rgb.outputs[0]
        if is_color:
            at = nt.nodes.new("ShaderNodeAttribute")
            at.attribute_name = "ear_ao"
            at.location = (rgb.location.x - 200, rgb.location.y - 160)
            _n, fac, a_, b_, res = mix_node(nt, 'RGBA', 'MULTIPLY', (rgb.location.x + 220, rgb.location.y))
            fac.default_value = 1.0
            nt.links.new(rgb.outputs[0], a_)
            nt.links.new(at.outputs["Fac"], b_)
            src = res
        for sock in targets:
            nt.links.new(src, sock)
    return m


# ================================================================ the build
def cut_body(bd, cut, ear_fills):
    """Remove the parts' faces from the body and close the old ears' holes."""
    me = bd.me
    at = me.attributes.new("_cn_old", 'FLOAT_VECTOR', 'CORNER')
    at.data.foreach_set("vector", corner_normals(me).ravel())
    bm = bmesh.new()
    bm.from_mesh(me)
    dl = bm.verts.layers.deform.verify()
    fl = bm.verts.layers.int.new("_fill")
    uvl = bm.loops.layers.uv["UVMap"]
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    loops_bv = {key: [bm.verts[int(i)] for i in fill[2]] for key, fill in ear_fills.items()}
    # texture: plain skin from right next to the cuts (one texel, no atlas seams)
    ref_mat = {}
    for key, bvs in loops_bv.items():
        lp = next(l for l in bvs[0].link_loops if not cut[l.face.index])
        ref_mat[key] = lp.face.material_index
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if cut[f.index]], context='FACES')
    for key, (Pn, faces, _loop, _side) in ear_fills.items():
        wts = {}
        for v in loops_bv[key]:
            for g, w in v[dl].items():
                wts[g] = wts.get(g, 0.0) + w / len(loops_bv[key])
        new = []
        for p in FH.from_rest(bd.A, Pn):
            v = bm.verts.new(tuple(p))
            for g, w in wts.items():
                v[dl][g] = w
            v[fl] = 1
            new.append(v)
        for f in faces:
            vs = [new[i] if i >= 0 else loops_bv[key][-1 - i] for i in f]
            bf = bm.faces.new(vs)
            bf.material_index = ref_mat[key]
            bf.smooth = True
            for lp in bf.loops:
                lp[uvl].uv = tuple(bd.ear_uv)
    bm.to_mesh(me)
    bm.free()
    me.update()
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.attributes["_cn_old"].data.foreach_get("vector", cn)
    cn = cn.reshape(-1, 3)
    me.attributes.remove(me.attributes["_cn_old"])
    fill = np.empty(len(me.vertices), np.int32)
    me.attributes["_fill"].data.foreach_get("value", fill)
    me.attributes.remove(me.attributes["_fill"])
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    vn = np.empty(len(me.vertices) * 3)
    me.vertex_normals.foreach_get("vector", vn)
    vn = vn.reshape(-1, 3)
    # the ear fills and the skin round them: their own normals
    fillv = fill == 1
    E_ = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", E_)
    E_ = E_.reshape(-1, 2)
    grow = fillv.copy()
    for _ in range(2):
        grow[E_[grow[E_[:, 0]], 1]] = True
        grow[E_[grow[E_[:, 1]], 0]] = True
    use_new = grow[lv] | (np.linalg.norm(cn, axis=1) < 1e-6)
    me.normals_split_custom_set(np.where(use_new[:, None], vn[lv], cn).tolist())
    me.update()
    log(f"body: mouth, nose and old ears cut out; ear holes filled ({int(fillv.sum())} vertices); "
        f"now {len(me.vertices)} vertices")


def build_parts(arm, body):
    bd = Body(arm, body)
    mouth, nose, ears = select_parts(bd)
    bd.ear_cut = ears
    bd.ear_faces = np.nonzero(ears["L"] | ears["R"])[0]
    pm = bd.extract(mouth)
    pn = bd.extract(nose)
    log(f"parts: mouth {int(mouth.sum())} faces (cut loop {len(pm['seam'])}), nose {int(nose.sum())} "
        f"faces (cut loop {len(pn['seam'])}), ears {int(ears['L'].sum())} + {int(ears['R'].sum())} faces")
    parts = Parts(arm, body)
    face_skin = bpy.data.materials["Face_Skin"]
    mouth_in = bpy.data.materials["Mouth_Inside"]
    teeth_m, tongue_m = teeth_materials()

    # ---- mouths
    r_base = mouth_base_surface(bd)
    r9 = ring9_order(bd, pm)
    seam_n = bd.vn[r9]
    ensure_collection("Mouths")
    for key, v in MOUTHS.items():
        col = ensure_collection("Mouths", f"Mouth_{key}_{v['name']}")
        g = mouth_from_body(bd, pm) if key == "A" else build_mouth(bd, v, r_base, r9)
        if key == "A":
            groups = bd.weights_of(pm["vids"])
            seam_ids, seam_nr = pm["seam_loc"], bd.vn[pm["seam"]]
        else:
            groups = bd.weights_at(g["V"])
            for k_, gname in enumerate(bd.gnames):              # the cut: exactly the body's
                if bd.W[r9, k_].max() > 1e-4 or gname in groups:
                    groups.setdefault(gname, np.zeros(len(g["V"])))[g["seam"]] = bd.W[r9, k_]
            seam_ids, seam_nr = g["seam"], seam_n
        uv = np.stack([(g["UZ"][:, 0] - F.TEX_U[0]) / (F.TEX_U[1] - F.TEX_U[0]),
                       (g["UZ"][:, 1] - F.TEX_Z[0]) / (F.TEX_Z[1] - F.TEX_Z[0])], 1)
        uv2 = lip_uv(g["UZ"])
        ob = parts.make(f"Mouth_{v['name']}", col, g["V"], g["faces"], [face_skin, mouth_in], fmat=g["fmat"],
                        uv=uv, uv2=uv2, groups=groups, normals=(seam_ids, seam_nr),
                        attrs={"mouth_depth": g["depth"], "z_eff": g["z_eff"]}, rig="skin")
        ob["mouth_variant"] = key
        for upper in (True, False):
            Vt, Ft = build_teeth(v, r_base, upper)
            gname = "mixamorig:Head" if upper else "jaw"
            parts.make(f"Teeth_{'Upper' if upper else 'Lower'}_{v['name']}", col, Vt, Ft, [teeth_m],
                       groups={gname: np.ones(len(Vt))}, rig="rigid")
        Vt, Ft = build_tongue(v, r_base)
        parts.make(f"Tongue_{v['name']}", col, Vt, Ft, [tongue_m], groups={"jaw": np.ones(len(Vt))}, rig="tongue")
        log(f"mouth {key} ({v['name']}): {len(g['V'])} vertices, teeth and tongue")

    # ---- noses
    ensure_collection("Noses")
    n_uv = pn["uv"]
    groups = bd.weights_of(pn["vids"])
    z_eff = bd.z[pn["vids"]]
    for key, v in NOSES.items():
        col = ensure_collection("Noses", f"Nose_{key}_{v['name']}")
        Vn = nose_variant(bd, pn, v)
        parts.make(f"Nose_{v['name']}", col, Vn, pn["faces"], [face_skin], uv=n_uv, groups=groups,
                   normals=(pn["seam_loc"], bd.vn[pn["seam"]]), attrs={"z_eff": z_eff}, rig="skin")
        log(f"nose {key} ({v['name']}): moved up to {np.linalg.norm(Vn - bd.P[pn['vids']], axis=1).max():.2f}")

    # ---- ears: the old ones cut and smoothed over, new ones on top
    fills = {key: fill_ear_hole(bd, ears[key]) for key in ("L", "R")}
    bd.ear_uv = ear_skin_uv(bd, fills)
    ear_m = ear_material(bd)
    cut = mouth | nose | ears["L"] | ears["R"]
    frames = {key: ear_frame(bd, fills[key][0], fills[key][3]) for key in ("L", "R")}
    ensure_collection("Ears")
    for key, v in EARS.items():
        col = ensure_collection("Ears", f"Ears_{key}_{v['name']}")
        Vs, Fs, AOs, UVs = [], [], [], []
        for side_key in ("L", "R"):
            c, n, up, back = frames[side_key]
            side = fills[side_key][3]
            P, faces, ao, uv = build_ear(v, c, n, up, back, side)
            base = sum(len(x) for x in Vs)
            Vs.append(P)
            Fs.extend([tuple(base + i for i in f) for f in faces])
            AOs.append(ao)
            UVs.append(uv)
        V = np.concatenate(Vs)
        parts.make(f"Ears_{v['name']}", col, V, Fs, [ear_m], uv=np.concatenate(UVs),
                   groups={"mixamorig:Head": np.ones(len(V))}, attrs={"ear_ao": np.concatenate(AOs)}, rig="rigid")
        log(f"ears {key} ({v['name']}): {len(V)} vertices")
    cut_body(bd, cut, fills)
    return bd, cut


def lip_uv(UZ):
    """Second UV map: the lip-mask window."""
    u0, u1, z0, z1 = LIP_WIN
    return np.stack([(UZ[:, 0] - u0) / (u1 - u0), (UZ[:, 1] - z0) / (z1 - z0)], 1)


LIP_WIN = (-2.6, 2.6, 37.5, 39.8)


def teeth_materials():
    out = []
    for name, col, rough, sss in (("Teeth", (0.86, 0.83, 0.76), 0.22, 0.12), ("Tongue", (0.42, 0.10, 0.11), 0.38, 0.35)):
        if name in bpy.data.materials:
            bpy.data.materials.remove(bpy.data.materials[name])
        m = bpy.data.materials.new(name)
        if bpy.app.version < (5, 0, 0):
            m.use_nodes = True
        bsdf = next(nd for nd in m.node_tree.nodes if nd.type == 'BSDF_PRINCIPLED')
        bsdf.inputs["Base Color"].default_value = col + (1.0,)
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Subsurface Weight"].default_value = sss
        m.diffuse_color = col + (1.0,)
        out.append(m)
    return out


# ================================================================ texture painting
BROW_WIN = (-5.8, 5.8, 42.6, 45.5)          # (u0, u1, z0, z1) of the eyebrow decal texture
BROW_RES = (2048, 512)
MAKEUP_WIN = (-5.9, 5.9, 39.0, 44.8)        # ...of the makeup decal texture
MAKEUP_RES = (2048, 1024)
LIP_RES = (1024, 512)
DECAL_OFF = (0.006, 0.004)                  # brows, makeup: this far off the skin

BROWS = {
    "A": dict(name="Arched"),                                   # the face's painted brows
    "B": dict(name="Soft", inner=(1.0, 43.58), peak=(2.85, 44.05), outer=(4.65, 43.78),
              thick=(0.34, 0.27, 0.12), color=(0.10, 0.055, 0.035), density=1.0, soft=0.55),
    "C": dict(name="Thin", inner=(1.1, 43.78), peak=(2.7, 44.58), outer=(4.55, 43.98),
              thick=(0.15, 0.11, 0.05), color=(0.035, 0.022, 0.02), density=1.15, soft=0.35),
}
MAKEUP = {
    "A": dict(name="Noir", liner=(0.02, 0.018, 0.02), liner_w=(0.045, 0.12), wing=0.58, lower=0.03,
              shadow=(0.10, 0.09, 0.10), shadow_a=0.45, shadow_h=0.38, smoky=0.2, blush=None, blush_a=0.0,
              lash=(0.02, 0.018, 0.02), metal=0.0,
              lip=((0.010, 0.006, 0.006), 1.0, 0.45)),
    "B": dict(name="Rose", liner=(0.16, 0.08, 0.05), liner_w=(0.028, 0.06), wing=0.32, lower=0.012,
              shadow=(0.78, 0.47, 0.36), shadow_a=0.55, shadow_h=0.42, smoky=0.05, blush=(0.86, 0.42, 0.34),
              blush_a=0.38, lash=(0.05, 0.03, 0.025), metal=0.35,
              lip=((0.40, 0.07, 0.10), 0.95, 0.25)),
    "C": dict(name="Plum", liner=(0.10, 0.03, 0.09), liner_w=(0.035, 0.075), wing=0.38, lower=0.035,
              shadow=(0.36, 0.11, 0.34), shadow_a=0.68, shadow_h=0.55, smoky=0.55, blush=(0.62, 0.20, 0.30),
              blush_a=0.28, lash=(0.02, 0.015, 0.025), metal=0.1,
              lip=((0.13, 0.015, 0.05), 1.0, 0.32)),
}
NATURAL_LIP = (0.60, 0.46, 0.46)             # natural lips: the skin times this (linear)


def win_grid(win, res):
    nx, ny = res
    u = win[0] + (np.arange(nx) + 0.5) * (win[1] - win[0]) / nx
    z = win[2] + (np.arange(ny) + 0.5) * (win[3] - win[2]) / ny
    return np.meshgrid(u, z)


def curve_frame(curve, UU, ZZ, box=0.8):
    """For every texel near a polyline: distance to it (signed: + on the left of
    its direction), and the curve parameter (0..1) of the nearest point."""
    c = resample_poly(curve, 400)
    seg = np.diff(c, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0], np.cumsum(L)]) / L.sum()
    d = np.full(UU.shape, np.inf)
    t = np.zeros(UU.shape)
    sgn = np.ones(UU.shape)
    m = (UU > c[:, 0].min() - box) & (UU < c[:, 0].max() + box) & (ZZ > c[:, 1].min() - box) & (ZZ < c[:, 1].max() + box)
    P = np.stack([UU[m], ZZ[m]], 1)
    best = np.full(len(P), np.inf)
    bt = np.zeros(len(P))
    bs = np.ones(len(P))
    for i in range(len(seg)):
        a, ab = c[i], seg[i]
        tt = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
        q = a + tt[:, None] * ab
        dd = np.linalg.norm(P - q, axis=1)
        k = dd < best
        best[k] = dd[k]
        bt[k] = cum[i] + tt[k] * (cum[i + 1] - cum[i])
        cr = ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])
        bs[k] = np.where(cr[k] >= 0, 1.0, -1.0)
    d[m], t[m], sgn[m] = best, bt, bs
    return d * sgn, t


def resample_poly(c, n):
    c = np.asarray(c, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    s_ = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s_, L, c[:, 0]), np.interp(s_, L, c[:, 1])], 1)


def over(rgba, col, a):
    """Paint a colour with coverage a over an RGBA (straight alpha) layer."""
    a = np.clip(a, 0, 1)[..., None]
    A0 = rgba[..., 3:4]
    Aout = a + A0 * (1 - a)
    rgb = (np.asarray(col)[None, None] * a + rgba[..., :3] * A0 * (1 - a)) / np.maximum(Aout, 1e-6)
    rgba[..., :3] = np.where(Aout > 1e-6, rgb, rgba[..., :3])
    rgba[..., 3:4] = Aout


def stroke(rgba, UU, ZZ, a, b, width, col, alpha, px):
    """An anti-aliased tapered stroke (a hair) from a to b."""
    lo = np.minimum(a, b) - width - 2 * px
    hi = np.maximum(a, b) + width + 2 * px
    iu = np.nonzero((UU[0] >= lo[0]) & (UU[0] <= hi[0]))[0]
    iz = np.nonzero((ZZ[:, 0] >= lo[1]) & (ZZ[:, 0] <= hi[1]))[0]
    if len(iu) == 0 or len(iz) == 0:
        return
    sl = np.ix_(iz, iu)
    P = np.stack([UU[sl], ZZ[sl]], -1)
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    d = np.linalg.norm(P - (a + t[..., None] * ab), axis=-1)
    w = width * (1 - 0.7 * t)
    cov = np.clip((w - d) / px + 0.5, 0, 1) * alpha
    sub = rgba[sl]
    over(sub, col, cov)
    rgba[sl] = sub


def srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def save_rgba(name, rgba, colorspace='sRGB', alpha=True):
    """rgba: straight-alpha colours in LINEAR (colour data) or data values."""
    h, w = rgba.shape[:2]
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name, w, h, alpha=alpha)
    img.colorspace_settings.name = colorspace
    px = np.array(rgba, np.float32)
    if colorspace == 'sRGB':
        px[..., :3] = srgb(px[..., :3])
    if px.shape[-1] == 3:
        px = np.concatenate([px, np.ones(px.shape[:2] + (1,), np.float32)], -1)
    img.pixels.foreach_set(np.clip(px, 0, 1).ravel())
    os.makedirs(TEX_DIR, exist_ok=True)
    img.filepath_raw = os.path.join(TEX_DIR, name)
    img.file_format = 'PNG'
    img.save()
    img.pack()
    img.alpha_mode = 'STRAIGHT'
    return img


def face_r_of(bd):
    """r(u, z) of the (whole, uncut) face, for placing things in the face frame."""
    h = 0.05
    U = np.arange(F.TEX_U[0], F.TEX_U[1] + 1e-6, h)
    Z = np.arange(F.TEX_Z[0], F.TEX_Z[1] + 1e-6, h)
    r = np.full((len(Z), len(U)), np.nan)
    sn, cs = np.sin(U / F.R0), np.cos(U / F.R0)
    for j, z in enumerate(Z):
        o = Vector((F.FACE_X0, F.AXIS_Y, float(z)))
        for i in range(len(U)):
            d = Vector((sn[i], -cs[i], 0.0))
            hit = bd.bvh.ray_cast(o + d * 30.0, -d, 30.0)
            if hit[0] is not None:
                r[j, i] = (hit[0] - o).length
    r = np.where(np.isnan(r), np.nanmean(r), r)
    return lambda u, z: FH._bilinear(r, (np.asarray(z, float) - Z[0]) / h, (np.asarray(u, float) - U[0]) / h)


def lid_curves(L_uz):
    """Upper and lower lid margins of the (u > 0) eye, inner corner to outer."""
    n_up = len(E_lid_n())
    up = L_uz[:n_up]
    lo = np.concatenate([L_uz[:1], L_uz[n_up:][::-1], L_uz[n_up - 1:n_up]])
    return up, lo


def E_lid_n():
    import feminine_model_eyes as E
    return E.lid_curve(E.EYES[F.EYE_SRC], "upper")


# ---- the base face texture: no brows, liner, lashes or lipstick
def clean_face_textures(bd, L_uz):
    names = {"color": "face_color.png", "rough": "face_rough.png", "bump": "face_bump.png"}
    maps = {k: F._img_array(v)[..., :3].astype(np.float64) for k, v in names.items()}
    n = maps["color"].shape[0]
    Ut = F.TEX_U[0] + (np.arange(n) + 0.5) * (F.TEX_U[1] - F.TEX_U[0]) / n
    Zt = F.TEX_Z[0] + (np.arange(n) + 0.5) * (F.TEX_Z[1] - F.TEX_Z[0]) / n
    UU, ZZ = np.meshgrid(Ut, Zt)
    lum = maps["color"].mean(-1)
    skin = float(np.median(lum[(np.abs(UU) < 4) & (ZZ > 40) & (ZZ < 42)]))
    dark = lum < 0.78 * skin
    brow = (lum < 0.88 * skin) & (np.abs(UU) > 0.3) & (np.abs(UU) < 5.8) & (ZZ > 42.9) & (ZZ < 45.3)
    eyes = np.zeros_like(dark)
    pts = np.stack([UU.ravel(), ZZ.ravel()], 1)
    for poly in (L_uz, L_uz * [-1, 1]):
        # the painted eye inside the opening (behind the eyeball) goes too, or
        # it bleeds back into the lid; and anything darker than skin round it
        ins = F.inside(poly, pts).reshape(UU.shape)
        near = (F.dist_to_poly(poly, pts) < 0.75).reshape(UU.shape)
        eyes |= ins | (near & (lum < 0.9 * skin))
    alpha_l, _t, _dz = F.lip_mask(UU, ZZ)
    lips = (alpha_l > 0.01) | (dark & (np.abs(UU) < 2.3) & (ZZ > 37.5) & (ZZ < 39.4))
    hole = FH._dilate(brow, 4) | FH._dilate(eyes, 4) | FH._dilate(lips, 4)
    orig = {k: v.copy() for k, v in maps.items()}
    for zlo, zhi in ((F.TEX_Z[0], 40.5), (40.5, F.TEX_Z[1])):       # the mouth; the eyes and brows
        rows = np.nonzero((Zt >= zlo) & (Zt < zhi))[0]
        hr = hole[rows]
        if not hr.any():
            continue
        jj, ii = np.nonzero(hr)
        r0, r1 = rows[max(jj.min() - 10, 0)], rows[min(jj.max() + 10, len(rows) - 1)] + 1
        c0, c1 = max(ii.min() - 10, 0), min(ii.max() + 11, n)
        sub = hole[r0:r1, c0:c1]
        for k in maps:
            for ch in range(3):
                maps[k][r0:r1, c0:c1, ch] = F._membrane(maps[k][r0:r1, c0:c1, ch], sub, iters=1500)
    imgs = {}
    for k, v in maps.items():
        cs = bpy.data.images[names[k]].colorspace_settings.name
        rgba = np.concatenate([v, np.ones(v.shape[:2] + (1,))], -1)
        if cs == 'sRGB':      # stored (display) values: save as they are
            rgba[..., :3] = np.where(rgba[..., :3] <= 0.04045, rgba[..., :3] / 12.92,
                                     ((rgba[..., :3] + 0.055) / 1.055) ** 2.4)
        imgs[names[k]] = save_rgba(f"face_base_{k}.png", rgba, cs, alpha=False)
    fs = bpy.data.materials["Face_Skin"]
    for nd in fs.node_tree.nodes:
        if nd.type == 'TEX_IMAGE' and nd.image is not None and nd.image.name in imgs:
            nd.image = imgs[nd.image.name]
    log(f"face texture: brows, liner, lashes and lipstick painted out ({int(hole.sum())} texels)")
    return orig, (Ut, Zt), skin


# ---- lips: a mask per mouth, the colour from the makeup
def lip_mask_image(key, v):
    UU, ZZ = win_grid(LIP_WIN, LIP_RES)
    up, lo, slit = lip_shape(v, UU)
    dz = ZZ - slit
    inside_d = np.where(dz >= 0, up - dz, lo + dz)
    cov = smoothstep(-0.012, 0.012, inside_d) * (np.abs(UU) < v["W"])
    t = np.clip(np.where(dz >= 0, dz / np.maximum(up, 1e-6), -dz / np.maximum(lo, 1e-6)), 0, 1)
    tone = 0.72 + 0.42 * np.sin(np.pi * t) ** 1.2
    tone *= 1.0 - 0.45 * np.exp(-(dz / 0.02) ** 2)
    tone *= 1.0 + 0.05 * np.sin(2 * np.pi * UU / 0.085) * np.sin(np.pi * t)
    rgba = np.stack([cov, tone / 1.5, np.zeros_like(cov), np.ones_like(cov)], -1)
    return save_rgba(f"lips_{key}_{v['name']}.png", rgba, 'Non-Color', alpha=False)


def makeup_vars(drv, sc):
    for key, v in MAKEUP.items():
        var = drv.variables.new()
        var.name = key.lower()
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'SCENE'
        var.targets[0].id = sc
        var.targets[0].data_path = (f'view_layers["{bpy.context.view_layer.name}"].layer_collection'
                                    f'.children["Makeup"].children["Makeup_{key}_{v["name"]}"].exclude')


def lipstick_group(skin_lin):
    """Node group: skin colour / roughness, lip mask -> colour / roughness. The
    lipstick colour, amount and roughness follow the enabled makeup collection
    (drivers on the collections' checkboxes)."""
    name = "Lipstick"
    if name in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[name])
    g = bpy.data.node_groups.new(name, 'ShaderNodeTree')
    g.interface.new_socket("Skin", in_out='INPUT', socket_type='NodeSocketColor')
    g.interface.new_socket("Skin Roughness", in_out='INPUT', socket_type='NodeSocketFloat')
    g.interface.new_socket("Lip Mask", in_out='INPUT', socket_type='NodeSocketColor')
    g.interface.new_socket("Color", in_out='OUTPUT', socket_type='NodeSocketColor')
    g.interface.new_socket("Roughness", in_out='OUTPUT', socket_type='NodeSocketFloat')
    N, L = g.nodes, g.links
    gi = N.new("NodeGroupInput"); gi.location = (-900, 0)
    go = N.new("NodeGroupOutput"); go.location = (700, 0)
    sep = N.new("ShaderNodeSeparateColor"); sep.location = (-700, -250)
    L.new(gi.outputs["Lip Mask"], sep.inputs[0])
    nat = N.new("ShaderNodeRGB"); nat.name = nat.label = "Natural_Lip"; nat.location = (-700, 250)
    nat.outputs[0].default_value = tuple(float(c) for c in np.asarray(skin_lin) * NATURAL_LIP) + (1.0,)
    lipc = N.new("ShaderNodeRGB"); lipc.name = lipc.label = "Lipstick_Color"; lipc.location = (-700, 50)
    amt = N.new("ShaderNodeValue"); amt.name = amt.label = "Lipstick_Amount"; amt.location = (-700, -80)
    lr = N.new("ShaderNodeValue"); lr.name = lr.label = "Lipstick_Roughness"; lr.location = (-700, -420)
    _m1, f1, a1, b1, r1 = mix_node(g, 'RGBA', 'MIX', (-400, 150))
    L.new(amt.outputs[0], f1)
    L.new(nat.outputs[0], a1)
    L.new(lipc.outputs[0], b1)
    tone = N.new("ShaderNodeMath"); tone.operation = 'MULTIPLY'; tone.location = (-400, -250)
    tone.inputs[1].default_value = 1.5
    L.new(sep.outputs[1], tone.inputs[0])
    _m2, f2, a2, b2, r2 = mix_node(g, 'RGBA', 'MULTIPLY', (-150, 150))
    f2.default_value = 1.0
    L.new(r1, a2)
    comb = N.new("ShaderNodeCombineColor"); comb.location = (-250, -250)
    for i in range(3):
        L.new(tone.outputs[0], comb.inputs[i])
    L.new(comb.outputs[0], b2)
    _m3, f3, a3, b3, r3 = mix_node(g, 'RGBA', 'MIX', (150, 100))
    L.new(sep.outputs[0], f3)
    L.new(gi.outputs["Skin"], a3)
    L.new(r2, b3)
    L.new(r3, go.inputs["Color"])
    _m4, f4, a4, b4, r4 = mix_node(g, 'FLOAT', 'MIX', (150, -250))
    L.new(sep.outputs[0], f4)
    L.new(gi.outputs["Skin Roughness"], a4)
    L.new(lr.outputs[0], b4)
    L.new(r4, go.inputs["Roughness"])
    # drivers: the enabled makeup collection picks the lipstick
    sc = bpy.context.scene
    def drive(sock, idx, vals):
        fc = sock.driver_add("default_value", idx) if idx is not None else sock.driver_add("default_value")
        d = fc.driver
        d.type = 'SCRIPTED'
        makeup_vars(d, sc)
        d.expression = " + ".join(f"{val:.4f}*(1-{k.lower()})" for k, val in vals.items())
    for ch in range(3):
        drive(lipc.outputs[0], ch, {k: v["lip"][0][ch] for k, v in MAKEUP.items()})
    drive(amt.outputs[0], None, {k: v["lip"][1] for k, v in MAKEUP.items()})
    drive(lr.outputs[0], None, {k: v["lip"][2] for k, v in MAKEUP.items()})
    return g


def mouth_skin_material(key, v, group, mask_img):
    name = f"Mouth_Skin_{key}_{v['name']}"
    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])
    m = bpy.data.materials["Face_Skin"].copy()
    m.name = name
    nt = m.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == 'BSDF_PRINCIPLED')
    gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = group; gn.location = (bsdf.location.x - 300, bsdf.location.y + 250)
    uv2 = nt.nodes.new("ShaderNodeUVMap"); uv2.uv_map = "UV2"; uv2.location = (gn.location.x - 500, gn.location.y - 300)
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = mask_img; tex.extension = 'EXTEND'
    tex.location = (gn.location.x - 300, gn.location.y - 300)
    nt.links.new(uv2.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], gn.inputs["Lip Mask"])
    for sock_name, gin, gout in (("Base Color", "Skin", "Color"), ("Roughness", "Skin Roughness", "Roughness")):
        link = bsdf.inputs[sock_name].links[0]
        nt.links.new(link.from_socket, gn.inputs[gin])
        nt.links.new(gn.outputs[gout], bsdf.inputs[sock_name])
    return m


# ---- eyebrows
def brow_arched(orig, tex_uv, skin, L_uz):
    """The face's own painted brows, lifted off the texture into a decal (not the
    liner and lash flecks under them)."""
    Ut, Zt = tex_uv
    col = orig["color"]
    lum = col.mean(-1)
    UU, ZZ = win_grid(BROW_WIN, BROW_RES)
    fi = (UU - Ut[0]) / (Ut[1] - Ut[0])
    fj = (ZZ - Zt[0]) / (Zt[1] - Zt[0])
    pts = np.stack([UU.ravel(), ZZ.ravel()], 1)
    d_eye = np.minimum(F.dist_to_poly(L_uz, pts), F.dist_to_poly(L_uz * [-1, 1], pts)).reshape(UU.shape)
    region = (np.abs(UU) > 0.3) & (np.abs(UU) < 5.6) & (ZZ > 43.3) & (ZZ < 45.2) & (d_eye > 0.5)
    region = smoothstep(0.5, 0.62, d_eye) * smoothstep(43.3, 43.4, ZZ) * region
    L_ = FH._bilinear(lum, fj, fi)
    dark = float(np.percentile(lum[(np.abs(Ut)[None] > 1) & (np.abs(Ut)[None] < 4.5) & (Zt[:, None] > 43.3) & (Zt[:, None] < 44.6)], 3))
    a = np.clip((0.92 * skin - L_) / (0.92 * skin - dark), 0, 1) * region
    rgba = np.zeros(UU.shape + (4,))
    c = np.array([0.025, 0.018, 0.016])
    rgba[..., :3] = c
    rgba[..., 3] = a ** 0.8
    return rgba


def brow_painted(v, seed):
    """A brow of hair strokes over a soft base, along an arched centre line."""
    rng = np.random.default_rng(seed)
    UU, ZZ = win_grid(BROW_WIN, BROW_RES)
    px = (BROW_WIN[1] - BROW_WIN[0]) / BROW_RES[0]
    rgba = np.zeros(UU.shape + (4,))
    col = np.array(v["color"])
    ti = np.linspace(0, 1, 200)
    P0, P1, P2 = map(np.array, (v["inner"], v["peak"], v["outer"]))
    # quadratic through the three points (peak at t = 0.55)
    tp = 0.55
    Cc = (P1 - P0 * (1 - tp) ** 2 - P2 * tp ** 2) / (2 * tp * (1 - tp))
    curve = (1 - ti)[:, None] ** 2 * P0 + 2 * ((1 - ti) * ti)[:, None] * Cc + ti[:, None] ** 2 * P2
    th0, th1, th2 = v["thick"]
    thick = np.where(ti < 0.5, th0 + (th1 - th0) * ti / 0.5, th1 + (th2 - th1) * (ti - 0.5) / 0.5)
    for sgn in (1, -1):
        cu = curve * [sgn, 1]
        tan = np.gradient(cu, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
        nrm *= np.sign(nrm[:, 1:2] + 1e-9)                     # pointing up
        d, t = curve_frame(cu if sgn > 0 else cu[::-1], UU, ZZ, box=0.6)
        if sgn < 0:
            t = 1 - t
        th = np.interp(t, ti, thick)
        # soft base
        base = smoothstep(th / 2 + 0.03, th / 2 - 0.05, np.abs(d)) * v["soft"] * 0.55
        base *= smoothstep(0.0, 0.06, t) * (1 - smoothstep(0.93, 1.0, t))
        over(rgba, col * 1.25, base)
        # hairs: at the head of the brow they grow up, along the tail they lie flat
        n_h = int(900 * v["density"])
        for _ in range(n_h):
            tt = rng.uniform(0.0, 1.0) ** 0.9
            k = int(tt * 199)
            off = rng.uniform(-0.5, 0.5) * thick[k]
            root = cu[k] + nrm[k] * (off - 0.08 * thick[k])
            ang = (1 - smoothstep(0.0, 0.35, tt)) * 1.25 + 0.18
            dirv = tan[k] * math.cos(ang) + nrm[k] * math.sin(ang)
            ln = rng.uniform(0.10, 0.19) * (0.7 + 0.6 * thick[k] / max(th0, 1e-6))
            stroke(rgba, UU, ZZ, root, root + dirv * ln, rng.uniform(0.008, 0.013), col * rng.uniform(0.8, 1.2),
                   rng.uniform(0.55, 0.95), px)
    return rgba


# ---- makeup
def makeup_rgba(v, up, lo, seed):
    rng = np.random.default_rng(seed)
    UU, ZZ = win_grid(MAKEUP_WIN, MAKEUP_RES)
    px = (MAKEUP_WIN[1] - MAKEUP_WIN[0]) / MAKEUP_RES[0]
    rgba = np.zeros(UU.shape + (4,))
    for sgn in (1, -1):
        cu_up = up * [sgn, 1]
        cu_lo = lo * [sgn, 1]
        # the lid's normal side: above the upper margin
        d_up, t_up = curve_frame(cu_up if sgn > 0 else cu_up[::-1], UU, ZZ, box=1.2)
        if sgn < 0:
            t_up = 1 - t_up
        # (both curves run inner -> outer after the flip: + is above)
        d_lo, t_lo = curve_frame(cu_lo if sgn > 0 else cu_lo[::-1], UU, ZZ, box=0.8)
        if sgn < 0:
            t_lo = 1 - t_lo
        d_lo = -d_lo                                            # + below the lower lid
        outer = cu_up[-1]
        # blush
        if v["blush"] is not None:
            cb = np.array([sgn * 3.25, 40.55])
            e = ((UU - cb[0]) / 1.05) ** 2 + ((ZZ - cb[1]) / 0.62) ** 2
            over(rgba, np.array(v["blush"]) ** 2.2, v["blush_a"] * np.exp(-1.6 * e))
        # eyeshadow: over the lid from the margin to the crease, heavier outwards
        H = v["shadow_h"] * (0.8 + 0.5 * t_up)
        a_sh = v["shadow_a"] * smoothstep(-0.01, 0.03, d_up) * (1 - smoothstep(0.35 * H, H, d_up))
        a_sh *= smoothstep(0.0, 0.18, t_up)
        # smoky wing past the outer corner
        dz_o = np.hypot(UU - outer[0], ZZ - outer[1])
        a_sm = v["smoky"] * np.exp(-(dz_o / (0.35 + 0.3 * v["smoky"])) ** 2) * (sgn * (UU - outer[0]) > -0.4)
        a_lo = v["smoky"] * 0.6 * smoothstep(-0.01, 0.02, d_lo) * (1 - smoothstep(0.03, 0.16, d_lo)) * smoothstep(0.35, 0.9, t_lo)
        over(rgba, np.array(v["shadow"]) ** 2.2, np.clip(a_sh + a_sm + a_lo, 0, 1) * (np.abs(UU) > 0.5))
        # liner along the upper margin, thickening outwards, into a wing
        w0, w1 = v["liner_w"]
        wl = w0 + (w1 - w0) * t_up ** 1.4
        a_ln = smoothstep(-0.03, -0.005, d_up) * (1 - smoothstep(wl - 0.008, wl + 0.008, d_up)) * smoothstep(0.02, 0.1, t_up)
        a_ln *= (t_up < 0.999) | (d_up < wl)
        over(rgba, np.array(v["liner"]) ** 2.2, a_ln)
        wing_dir = np.array([sgn * 0.85, 0.53])
        wing_end = outer + wing_dir * v["wing"]
        stroke(rgba, UU, ZZ, outer + np.array([-sgn * 0.12, 0.02]), wing_end, w1 * 0.9,
               np.array(v["liner"]) ** 2.2, 1.0, px)
        # lower liner (outer half)
        a_ll = smoothstep(-0.02, 0.0, d_lo) * (1 - smoothstep(v["lower"] - 0.006, v["lower"] + 0.006, d_lo))
        a_ll *= smoothstep(0.45, 0.8, t_lo) * (v["lower"] > 0)
        over(rgba, np.array(v["liner"]) ** 2.2, a_ll)
        # lashes: upper, curling up and outwards, longer outwards; a few lower ones
        cu_d = resample_poly(cu_up, 400)
        tan = np.gradient(cu_d, axis=0)
        tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
        nrm *= np.sign(nrm[:, 1:2] + 1e-9)
        for _ in range(70):
            tt = rng.uniform(0.18, 1.0) ** 0.8
            k = int(tt * 399)
            ang = 0.25 + 0.75 * tt
            dirv = nrm[k] * math.cos(ang) + np.array([sgn, 0.0]) * math.sin(ang)
            ln = (0.10 + 0.16 * tt) * rng.uniform(0.8, 1.15)
            root = cu_d[k] + nrm[k] * 0.02
            mid = root + dirv * ln * 0.55
            tip = mid + (dirv + np.array([sgn * 0.3, 0.25])) / 1.2 * ln * 0.45
            c_ = np.array(v["lash"]) ** 2.2
            stroke(rgba, UU, ZZ, root, mid, 0.011, c_, 0.95, px)
            stroke(rgba, UU, ZZ, mid, tip, 0.007, c_, 0.9, px)
        cl = resample_poly(cu_lo, 400)
        tnl = np.gradient(cl, axis=0)
        tnl /= np.linalg.norm(tnl, axis=1, keepdims=True)
        nl_ = -np.stack([-tnl[:, 1], tnl[:, 0]], 1)
        nl_ *= -np.sign(nl_[:, 1:2] + 1e-9)
        for _ in range(18):
            tt = rng.uniform(0.5, 1.0)
            k = int(tt * 399)
            root = cl[k] + nl_[k] * 0.015
            stroke(rgba, UU, ZZ, root, root + (nl_[k] + np.array([sgn * 0.4, 0])) * 0.06, 0.006,
                   np.array(v["lash"]) ** 2.2, 0.8, px)
    return rgba


def decal_geometry(bd, fmask, win, off):
    """The body's faces in a set, lifted off the skin along its normals, with
    UVs over a texture window."""
    fids = np.nonzero(fmask)[0]
    vids = np.unique(np.concatenate([bd.faces[f] for f in fids]))
    loc = -np.ones(len(bd.P), np.int64)
    loc[vids] = np.arange(len(vids))
    V = bd.P[vids] + bd.vn[vids] * off
    uv = np.stack([(bd.u[vids] - win[0]) / (win[1] - win[0]), (bd.z[vids] - win[2]) / (win[3] - win[2])], 1)
    return V, [loc[bd.faces[f]] for f in fids], uv, vids


def decal_material(name, img, metal=0.0, rough=0.45):
    if name in bpy.data.materials:
        bpy.data.materials.remove(bpy.data.materials[name])
    m = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        m.use_nodes = True
    nt = m.node_tree
    bsdf = next(nd for nd in nt.nodes if nd.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img; tex.extension = 'CLIP'
    tex.location = (bsdf.location.x - 400, bsdf.location.y)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = 'DITHERED'
    else:
        m.blend_method = 'HASHED'
    m.use_backface_culling = False
    return m


def build_looks(arm, body, bd, cut, L_uz):
    """Base face texture, lips per mouth, eyebrow and makeup decals."""
    orig, tex_uv, skin = clean_face_textures(bd, L_uz)
    skin_srgb = np.median(orig["color"][(np.abs(tex_uv[0])[None] < 4) & (tex_uv[1][:, None] > 40.5) & (tex_uv[1][:, None] < 41.5)], 0)
    skin_lin = np.where(skin_srgb <= 0.04045, skin_srgb / 12.92, ((skin_srgb + 0.055) / 1.055) ** 2.4)
    ensure_collection("Makeup")
    for key, v in MAKEUP.items():
        ensure_collection("Makeup", f"Makeup_{key}_{v['name']}")
    group = lipstick_group(skin_lin)
    for key, v in MOUTHS.items():
        ob = bpy.data.objects[f"Mouth_{v['name']}"]
        ob.data.materials[0] = mouth_skin_material(key, v, group, lip_mask_image(key, v))
    parts = Parts(arm, body)
    up, lo = lid_curves(L_uz)
    # eyebrows
    ensure_collection("Eyebrows")
    ok = ~cut & (np.abs(bd.cu) < 9)
    in_eye = F.inside(L_uz, np.stack([bd.cu, bd.cz], 1)) | F.inside(L_uz * [-1, 1], np.stack([bd.cu, bd.cz], 1))
    bmask = ok & (np.abs(bd.cu) > 0.2) & (np.abs(bd.cu) < 5.9) & (bd.cz > BROW_WIN[2] + 0.1) & (bd.cz < BROW_WIN[3] - 0.1) & ~in_eye
    Vb, Fb, UVb, vb = decal_geometry(bd, bmask, BROW_WIN, DECAL_OFF[0])
    for i, (key, v) in enumerate(BROWS.items()):
        col = ensure_collection("Eyebrows", f"Brows_{key}_{v['name']}")
        rgba = brow_arched(orig, tex_uv, skin, L_uz) if key == "A" else brow_painted(v, 101 + i)
        rgba[..., :3] = np.where(rgba[..., :3] <= 0.04045, rgba[..., :3] / 12.92, ((rgba[..., :3] + 0.055) / 1.055) ** 2.4) if key == "A" else rgba[..., :3]
        img = save_rgba(f"brows_{key}_{v['name']}.png", rgba)
        mat = decal_material(f"Brows_{key}_{v['name']}", img, rough=0.6)
        ob = parts.make(f"Brows_{v['name']}", col, Vb, Fb, [mat], uv=UVb, groups=bd.weights_of(vb),
                        normals=(np.arange(len(Vb)), bd.vn[vb]), rig="skin")
        ob.visible_shadow = False
    log(f"eyebrows: {len(BROWS)} decals of {len(Vb)} vertices")
    # makeup
    mmask = ok & (bd.cz > MAKEUP_WIN[2] + 0.05) & (bd.cz < MAKEUP_WIN[3] - 0.05) & (np.abs(bd.cu) < MAKEUP_WIN[1] - 0.05) & ~in_eye
    Vm, Fm, UVm, vm = decal_geometry(bd, mmask, MAKEUP_WIN, DECAL_OFF[1])
    for i, (key, v) in enumerate(MAKEUP.items()):
        col = bpy.data.collections[f"Makeup_{key}_{v['name']}"]
        img = save_rgba(f"makeup_{key}_{v['name']}.png", makeup_rgba(v, up, lo, 211 + i))
        mat = decal_material(f"Makeup_{key}_{v['name']}", img, metal=v["metal"], rough=0.42)
        ob = parts.make(f"Makeup_{v['name']}", col, Vm, Fm, [mat], uv=UVm, groups=bd.weights_of(vm),
                        normals=(np.arange(len(Vm)), bd.vn[vm]), rig="skin")
        ob.visible_shadow = False
    log(f"makeup: {len(MAKEUP)} decals of {len(Vm)} vertices, lipstick driven by the makeup collections")


def set_variant(kind, key):
    """Show one variant of a feature group (the Outliner checkbox)."""
    root = bpy.data.collections[kind]
    for vl in bpy.context.scene.view_layers:
        lroot = next(l for l in vl.layer_collection.children if l.collection == root)
        for lc in lroot.children:
            lc.exclude = lc.collection.name.split("_")[1] != key
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


SWITCH_TEXT = '''"""Pick the face: run this script, or call set_face_variant(kind, key).

  eyes    A Hazel     B IceBlue   C AmberSlit
  mouth   A Full      B Wide      C Heart
  nose    A Straight  B Button    C Aquiline
  ears    A Round     B Pointed   C Elven
  brows   A Arched    B Soft      C Thin
  makeup  A Noir      B Rose      C Plum

Ticking a variant's collection in the Outliner (and unticking the others in
its group) does the same; the lipstick follows the makeup collection.
"""
import bpy

KINDS = {"eyes": "Eyes", "mouth": "Mouths", "nose": "Noses", "ears": "Ears",
         "brows": "Eyebrows", "makeup": "Makeup"}


def set_face_variant(kind, key):
    root = bpy.data.collections[KINDS[kind]]
    for vl in bpy.context.scene.view_layers:
        lroot = next(l for l in vl.layer_collection.children if l.collection == root)
        for lc in lroot.children:
            lc.exclude = lc.collection.name.split("_")[1] != key
            lc.collection.hide_render = False
            lc.collection.hide_viewport = False


LOOK = dict(eyes="A", mouth="A", nose="A", ears="A", brows="A", makeup="A")
for kind_, key_ in LOOK.items():
    set_face_variant(kind_, key_)
'''


def main():
    t0 = time.time()
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_path = os.path.abspath(argv[0]) if argv else os.path.join(HERE, "generic_feminine_model.blend")
    arm = bpy.data.objects[B.ARM_NAME]
    body = bpy.data.objects[B.MESH_NAME]
    if "jaw" not in arm.data.bones:
        raise RuntimeError("run feminine_model_face_rebuild.py first")
    if "Mouths" in bpy.data.collections:
        raise RuntimeError("the face variants are there already")
    sc = bpy.context.scene
    frame0 = sc.frame_current
    bd, cut = build_parts(arm, body)
    L_uz, _R, _O = F.eye_openings_uz(face_r_of(bd))
    build_looks(arm, body, bd, cut, L_uz)
    for kind in ("Eyes", "Mouths", "Noses", "Ears", "Eyebrows", "Makeup"):
        set_variant(kind, "A")
    txt = bpy.data.texts.get("face_variants.py") or bpy.data.texts.new("face_variants.py")
    txt.from_string(SWITCH_TEXT)
    if "eye_variants.py" in bpy.data.texts:          # (face_variants.py does the eyes too)
        bpy.data.texts.remove(bpy.data.texts["eye_variants.py"])
    sc.frame_set(frame0)
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log(f"saved {out_path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
    print("=== DONE ===")
