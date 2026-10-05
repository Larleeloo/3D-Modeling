"""
Make the masculine model's working file from the feminine model's finished
one and the fit of her body to his (masculine_model_fit.py).

Everything made for her is moved onto him:

  * her body and the parts that fill its cuts (the round ears, the straight
    nose, the full mouth) take their fitted places - his shape, her
    topology, UVs, skin weights and face rig weights;
  * the other variants of those parts (pointed and elven ears, button and
    aquiline noses, wide and heart mouths) are their default's fitted shape
    plus their own difference from it, carried by each vertex's fitted
    linear map - so they still close the cut exactly;
  * anything made of pieces that must not bend (the swords, shields,
    scabbards, the weapons, the hoops, the hair ties, the sun hat, the
    bangles, teeth and tongues, eyes) is moved as a whole: the best rigid
    motion (with a scale for those that fit round a part of him - the
    bangles round his wrists, the hat round his head, the teeth in his
    mouth, the eyes in their openings) of its warped vertices;
  * the brows and makeup - decal shells a hair's breadth off her skin, each
    vertex a skin vertex lifted along its normal - are lifted the same way
    off his fitted skin;
  * everything else - garments, hair (its rig meshes, underlayers and
    caps), the caps over the face's cuts - is warped: a
    point goes with the fitted body round it, each body vertex near it
    carrying it by its own rotation (from its neighbourhood), blended by
    distance - so an offset from the skin is kept, not stretched - and then
    pushed back out of his skin wherever it ends up nearer to it than it was
    to hers;
  * any vertex that sat exactly on her body (a cut's edge loop, a cap's rim)
    takes the fitted body's vertex exactly;
  * her rig is re-jointed: the Mixamo bones at his joints (their rolls kept as
    near hers as they can be), the springs, face, jiggle, cape and skirt bones
    warped like the points round them, the eyes' and weapons' bones moved with
    what they carry.

The body is renamed after his Tripo mesh (tripo_node_f83c536a); the cloth
caches are switched off until his are baked (masculine_model_cloth_bake.py).
Her animations are still in the file, keyed for her: his own are authored on
the re-jointed rig by the masculine actions scripts.

Run inside Blender (tools/run_in_blender.sh) on the feminine model's file:

  MODEL_DIR=generic_masculine_model generic_feminine_model/tools/run_in_blender.sh \
      generic_feminine_model/generic_feminine_model.blend masculine_model_transfer LOG \
      FIT.npz generic_masculine_model/generic_masculine_model.blend [objects=Briefs,Sword]

A working file made before the decals were seated (their warp sank a quarter
of the makeup round his eyes under his skin) is mended in two runs - her skin
and decals saved from her file, then his decals seated from them:

  T=generic_feminine_model/tools; export MODEL_DIR=generic_masculine_model
  $T/run_in_blender.sh generic_feminine_model/generic_feminine_model.blend \
      masculine_model_transfer LOG decals_hers /tmp/her_decals.npz
  $T/run_in_blender.sh $MODEL_DIR/generic_masculine_model.blend \
      masculine_model_transfer LOG decals /tmp/her_decals.npz $MODEL_DIR/generic_masculine_model.blend
"""

import os
import sys
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_fit as FIT     # noqa: E402

ARM_NAME = FIT.ARM_NAME
HER_BODY = FIT.MESH_NAME
HIS_BODY = "tripo_node_f83c536a"
# what of hers is not carried over: his old rig and mesh (and its clothes) in her
# file, and her procedural shirt and dress, alternatives no sprite uses
DROP = ["Armature", "tripo_node_f83c536a", "meshes[0]", "meshes[0].001", "meshes[0].002",
        "Shirt", "Dress"]

VARIANTS = {"Ears_Pointed": "Ears_Round", "Ears_Elven": "Ears_Round",
            "Nose_Button": "Nose_Straight", "Nose_Aquiline": "Nose_Straight",
            "Mouth_Wide": "Mouth_Full", "Mouth_Heart": "Mouth_Full"}
# moved as a whole: name -> scale allowed
RIGID = {"Sword": False, "Sword_L": False, "RoundShield": False, "RoundShield_R": False,
         "Scabbard_LeftHip": False, "Scabbard_RightHip": False,
         "BattleAxe": False, "Longbow": False, "BowString": False, "Arrow": False,
         "Crossbow": False, "Bolt": False,
         "SunHat": True, "GoldBangle": True, "GoldBangle_L": True}
SPLIT_RIGID = {"GoldHoops": False}          # one piece each side, by x
TIES = "HairTie_"                           # each tie whole, with a scale
MOUTH_RIGID = ("Teeth_", "Tongue_")         # with the fitted mouth, scaled
EYES = "Eye_"
# shells a hair's breadth off the skin (her face variants' decal_geometry: a
# skin vertex lifted along its normal) - seated on his skin the same way
DECALS = ("Brows_", "Makeup_")
# the bones that go with an object moved as a whole
BONE_WITH = {"bow_string": "Longbow", "bow_arrow": "Arrow", "xbow_bolt": "Bolt"}

SIGMA0 = 0.6           # the warp's blending width at the skin (rest units)
SIGMA_GROW = 0.5       # ... and its growth with the distance from the skin
KNN = 24
ROT_RADIUS = 2.0       # a body vertex's rotation is fitted over its neighbours this near
KEEP_OUT = 1.0         # a point keeps (at least) its old clearance from the skin up to this much
PUSH_SMOOTH = 4        # rounds of smoothing a garment's push-out


def log(*a):
    print("[transfer]", *a, flush=True)


# ----------------------------------------------------------------------- the fit

class Fit:
    """The fitted body as a warp of her rest space."""

    def __init__(self, path, arm):
        d = np.load(path)
        self.her = d["her_co"]
        self.his = d["fitted"]
        self.lin = d["linear"]
        self.weld = d["weld"]
        self.tris = d["tris"]
        self.segs = {str(n): tuple(r) for n, r in zip(d["seg_names"], d["seg_ranges"])}
        self.bones = {str(n): (Matrix(o.tolist()), Matrix(nw.tolist()), float(s))
                      for n, o, nw, s in zip(d["bone_names"], d["bone_old"], d["bone_new"],
                                             d["bone_stretch"])}
        self.eyes = {str(sd): dict(ch=ch, cm=cm, s=float(sc), R=R, kv=float(kv))
                     for sd, ch, cm, sc, R, kv in zip(d["eye_sides"], d["eye_ch"], d["eye_cm"],
                                                      d["eye_s"], d["eye_R"], d["eye_kv"])}
        self.tree = cKDTree(self.her)
        self.rot = self._rotations()
        self.her_bvh = BVHTree.FromPolygons([tuple(p) for p in self.her],
                                            [tuple(t) for t in self.tris], all_triangles=True)
        self.his_bvh = BVHTree.FromPolygons([tuple(p) for p in self.his],
                                            [tuple(t) for t in self.tris], all_triangles=True)
        self.arm = arm
        log(f"fit: {len(self.her)} body vertices, {len(self.bones)} bones re-jointed")

    def _rotations(self):
        """Each body vertex's rotation, her rest -> fitted, fitted (Kabsch) over
        its neighbours within ROT_RADIUS."""
        nb = self.tree.query_ball_point(self.her, ROT_RADIUS)
        R = np.empty((len(self.her), 3, 3))
        for i, js in enumerate(nb):
            js = np.array(js)
            a = self.her[js] - self.her[i]
            b = self.his[js] - self.his[i]
            w = np.exp(-(a ** 2).sum(1) / (2 * (ROT_RADIUS / 2) ** 2))[:, None]
            H = (a * w).T @ b
            U, _, Vt = np.linalg.svd(H)
            Dg = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
            R[i] = Vt.T @ Dg @ U.T
        return R

    def warp(self, P, chunk=100000):
        """Points of her rest space carried with the fitted body."""
        out = np.empty_like(P)
        for s in range(0, len(P), chunk):
            p = P[s:s + chunk]
            d, j = self.tree.query(p, k=KNN)
            sig = np.maximum(SIGMA0, SIGMA_GROW * d[:, :1])
            w = np.exp(-(d ** 2 - d[:, :1] ** 2) / (2 * sig ** 2))
            off = p[:, None, :] - self.her[j]                       # (n, k, 3)
            moved = self.his[j] + np.einsum("nkij,nkj->nki", self.rot[j], off)
            out[s:s + chunk] = (w[..., None] * moved).sum(1) / w.sum(1, keepdims=True)
        return out

    def on_body(self, P, tol=1e-3):
        """Index of the body vertex each point sits exactly on (or -1)."""
        d, j = self.tree.query(P)
        return np.where(d < tol, j, -1)

    def clearance(self, bvh, P):
        """Signed distance from a surface (positive outside), its nearest points and normals."""
        c = np.empty(len(P))
        q = np.empty_like(P)
        nn = np.empty_like(P)
        for i, p in enumerate(P):
            loc, nor, _, dist = bvh.find_nearest(Vector(p))
            q[i], nn[i] = loc, nor
            c[i] = dist if (Vector(p) - loc).dot(nor) >= 0 else -dist
        return c, q, nn


# ------------------------------------------------------------- object coordinates

def rest_matrix(ob, arm):
    return FIT.world_matrix(arm).inverted() @ FIT.world_matrix(ob)


def get_rest(ob, arm):
    A = np.array(rest_matrix(ob, arm))
    co = np.empty((len(ob.data.vertices), 3))
    ob.data.vertices.foreach_get("co", co.ravel())
    return co @ A[:3, :3].T + A[:3, 3]


def set_rest(ob, arm, co):
    Ai = np.array(rest_matrix(ob, arm).inverted())
    loc = co @ Ai[:3, :3].T + Ai[:3, 3]
    ob.data.vertices.foreach_set("co", loc.ravel())
    ob.data.update()


def similarity(P, Q, w=None, scale=True):
    """The best rotation, scale and shift taking P onto Q (Umeyama), weighted."""
    w = np.ones(len(P)) if w is None else w
    w = w / w.sum()
    mp, mq = (P * w[:, None]).sum(0), (Q * w[:, None]).sum(0)
    A, B = P - mp, Q - mq
    U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    Dg = np.eye(3)
    Dg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Dg @ Vt
    c = (S * np.diag(Dg)).sum() / ((A ** 2).sum(1) * w).sum() if scale else 1.0
    M = np.eye(4)
    M[:3, :3] = c * R
    M[:3, 3] = mq - c * R @ mp
    return M


def apply_M(M, P):
    return P @ M[:3, :3].T + M[:3, 3]


def mesh_neighbours(ob):
    n = len(ob.data.vertices)
    e = np.empty((len(ob.data.edges), 2), np.int64)
    ob.data.edges.foreach_get("vertices", e.ravel())
    return n, e


def smooth_field(n, edges, f, rounds):
    """Average a per-vertex field over a mesh's edges."""
    for _ in range(rounds):
        acc = f.copy()
        cnt = np.ones(n)
        np.add.at(acc, edges[:, 0], f[edges[:, 1]])
        np.add.at(acc, edges[:, 1], f[edges[:, 0]])
        np.add.at(cnt, edges[:, 0], 1)
        np.add.at(cnt, edges[:, 1], 1)
        f = acc / cnt[:, None]
    return f


# ----------------------------------------------------------------- how each moves

def move_warped(fit, ob, push=True):
    """Warped with the body, then pushed out where it came nearer the skin
    than it was to hers (up to KEEP_OUT); vertices on her body take its
    fitted vertices exactly."""
    arm = fit.arm
    P = get_rest(ob, arm)
    W = fit.warp(P)
    if push:
        c_her, _, _ = fit.clearance(fit.her_bvh, P)
        c_his, q, nn = fit.clearance(fit.his_bvh, W)
        want = np.minimum(np.maximum(c_her, 0.0), KEEP_OUT)
        need = (c_her > -0.05) & (c_his < want - 0.02) & (c_her < 4 * KEEP_OUT)
        push_v = np.zeros_like(W)
        push_v[need] = nn[need] * (want[need] - c_his[need])[:, None]
        if need.any():
            n, e = mesh_neighbours(ob)
            sm = smooth_field(n, e, push_v, PUSH_SMOOTH)
            # keep at least the push each vertex needed, along its own normal
            along = (sm * nn).sum(1)
            short = need & (along < (want - c_his))
            sm[short] += nn[short] * ((want - c_his)[short] - along[short])[:, None]
            W = W + sm
        log(f"  {ob.name}: warped {len(P)}, {int(need.sum())} pushed out of the skin "
            f"(by up to {float(np.max(want - c_his, initial=0)):.2f})")
    else:
        log(f"  {ob.name}: warped {len(P)}")
    j = fit.on_body(P)
    W[j >= 0] = fit.his[j[j >= 0]]
    set_rest(ob, arm, W)


def move_rigid(fit, ob, scale, parts=None):
    """As a whole: the similarity (or rigid motion) that best takes its
    vertices to their warped places, the ones nearest the skin counting most."""
    arm = fit.arm
    P = get_rest(ob, arm)
    W = fit.warp(P)
    d, _ = fit.tree.query(P)
    w = 1.0 / (0.5 + d) ** 2
    out = P.copy()
    Ms = []
    for idx in (parts if parts is not None else [np.arange(len(P))]):
        M = similarity(P[idx], W[idx], w[idx], scale=scale)
        out[idx] = apply_M(M, P[idx])
        Ms.append(M)
    set_rest(ob, arm, out)
    log(f"  {ob.name}: moved whole" + (f", scaled {np.cbrt(np.linalg.det(Ms[0][:3, :3])):.3f}"
                                         if scale else ""))
    return Ms[0]


def move_variant(fit, ob, default):
    """The default's fitted shape plus this variant's own difference from it,
    carried by the default's vertices' linear maps."""
    arm = fit.arm
    lo, hi = fit.segs[default]
    w_idx = fit.weld[lo:hi]
    base_her = fit.her[w_idx]
    base_his = fit.his[w_idx]
    P = get_rest(ob, arm)
    if len(P) != len(base_her):
        raise RuntimeError(f"{ob.name} does not share {default}'s vertices")
    delta = P - base_her
    out = base_his + np.einsum("nij,nj->ni", fit.lin[w_idx], delta)
    set_rest(ob, arm, out)
    log(f"  {ob.name}: {default}'s fit plus its own shape (differences up to "
        f"{np.linalg.norm(delta, axis=1).max():.2f})")


def move_fitted(fit, ob):
    lo, hi = fit.segs[ob.name]
    set_rest(ob, fit.arm, fit.his[fit.weld[lo:hi]])
    log(f"  {ob.name}: fitted")


def vertex_normals(P, tris):
    """Area-weighted vertex normals of a triangle mesh."""
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    n = np.zeros_like(P)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def seat_decal(her_skin, her_n, his_skin, his_n, P):
    """A decal's points, each lifted off the skin vertex it was made from (her
    skin, her normals) as far as it was, but off his. The warp keeps an offset
    only to within its error, and these are 0.004-0.006 units off the skin:
    warped, a quarter of the makeup round his eyes went under his skin."""
    d, j = cKDTree(her_skin).query(P)
    off = ((P - her_skin[j]) * her_n[j]).sum(1)
    if d.max() > 0.05:
        raise RuntimeError(f"a decal point is {d.max():.3f} from her skin: not a decal")
    return his_skin[j] + his_n[j] * off[:, None]


def move_decal(fit, ob):
    if not hasattr(fit, "her_n"):
        fit.her_n = vertex_normals(fit.her, fit.tris)
        fit.his_n = vertex_normals(fit.his, fit.tris)
    set_rest(ob, fit.arm, seat_decal(fit.her, fit.her_n, fit.his, fit.his_n, get_rest(ob, fit.arm)))
    log(f"  {ob.name}: seated on his skin")


def seat_eyes(fit, eye_objs):
    """Each eye moved as the fit moved her eyeball: turned with the head,
    scaled to his eye's width, its centre where the corners meet his (the
    lids were fitted round it the same way, masculine_model_fit.eye_frames)."""
    arm = fit.arm
    Ms = {}
    for side, f in fit.eyes.items():
        M = np.eye(4)
        M[:3, :3] = f["s"] * f["R"]
        M[:3, 3] = f["cm"] - M[:3, :3] @ f["ch"]
        Ms[side] = M
        log(f"  eyes {side}: scaled {f['s']:.3f}, centre {f['ch'].round(2)} -> {f['cm'].round(2)}")
    for ob in eye_objs:
        side = ob.name[-1]
        set_rest(ob, arm, apply_M(Ms[side], get_rest(ob, arm)))
    return Ms


def mouth_transform(fit):
    lo, hi = fit.segs["Mouth_Full"]
    idx = np.unique(fit.weld[lo:hi])
    return similarity(fit.her[idx], fit.his[idx], scale=True)


# ----------------------------------------------------------------------- the rig

def rejoint_rig(fit, arm, moved):
    """Her rig at his joints. Mixamo bones from the fit; the others warped (or
    moved with what they carry: `moved` maps an object to its 4x4)."""
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    ebs = arm.data.edit_bones
    connected = {eb.name: eb.use_connect for eb in ebs}
    for eb in ebs:
        eb.use_connect = False
    old = {eb.name: (eb.matrix.copy(), eb.length) for eb in ebs}
    for eb in ebs:
        M0, L0 = old[eb.name]
        if eb.name in fit.bones:
            _, new, s = fit.bones[eb.name]
            eb.matrix = new
            eb.length = L0 * s
            continue
        if eb.name in BONE_WITH and BONE_WITH[eb.name] in moved:
            M = Matrix(moved[BONE_WITH[eb.name]].tolist())
            R = M.to_3x3().normalized()
            new = (R.to_4x4() @ M0)
            new.translation = M @ M0.translation
            eb.matrix = new
            eb.length = L0
            continue
        if eb.name in ("eye.L", "eye.R") and eb.name in moved:
            M = Matrix(moved[eb.name].tolist())
            s = M.to_3x3().determinant() ** (1 / 3)
            R = (M.to_3x3() * (1 / s))
            new = R.to_4x4() @ M0
            new.translation = M @ M0.translation
            eb.matrix = new
            eb.length = L0 * s
            continue
        h = np.array(M0.translation)
        t = h + np.array(M0.col[1][:3]) * L0
        hw, tw = fit.warp(np.array([h, t]))
        # the roll: her x axis turned by the body's rotation nearest the head
        _, j = fit.tree.query(h)
        x = fit.rot[j] @ np.array(M0.col[0][:3])
        y = (tw - hw) / np.linalg.norm(tw - hw)
        x = x - y * x.dot(y)
        x /= np.linalg.norm(x)
        z = np.cross(x, y)
        new = Matrix(np.c_[x, y, z].tolist()).to_4x4()
        new.translation = Vector(hw)
        eb.matrix = new
        eb.length = float(np.linalg.norm(tw - hw))
    for eb in ebs:
        if connected[eb.name] and eb.parent and (eb.head - eb.parent.tail).length < 1e-4:
            eb.use_connect = True
    bpy.ops.object.mode_set(mode='OBJECT')
    log(f"rig re-jointed: {len(fit.bones)} Mixamo bones at his joints, "
        f"{len(old) - len(fit.bones)} others moved")


# --------------------------------------------------------------------------- main

def skin_of(ob, arm):
    """A body's rest coordinates and its polygons as fans of triangles (the
    same on any body of the same topology, as Blender's own split is not)."""
    tris = [(p.vertices[0], p.vertices[i], p.vertices[i + 1])
            for p in ob.data.polygons for i in range(1, len(p.vertices) - 1)]
    return get_rest(ob, arm), np.array(tris, np.int64)


def decals_hers(out):
    """(On her file) her skin and her decals, for `decals` on a working file
    made before the decals were seated."""
    arm = bpy.data.objects[ARM_NAME]
    skin, tris = skin_of(bpy.data.objects[HER_BODY], arm)
    d = dict(skin=skin, tris=tris)
    for ob in bpy.data.objects:
        if ob.type == 'MESH' and ob.name.startswith(DECALS):
            d["decal:" + ob.name] = get_rest(ob, arm)
    np.savez(out, **d)
    log(f"her skin and {len(d) - 2} decals saved to {out}")


def decals_his(hers, out):
    """(On his file) each decal seated on his skin from hers, as move_decal does."""
    arm = bpy.data.objects[ARM_NAME]
    h = np.load(hers)
    skin, tris = skin_of(bpy.data.objects[HIS_BODY], arm)
    if not np.array_equal(tris, h["tris"]):
        raise RuntimeError("his body does not share her body's triangles")
    her_n, his_n = vertex_normals(h["skin"], tris), vertex_normals(skin, tris)
    for k in h.files:
        if not k.startswith("decal:"):
            continue
        ob = bpy.data.objects[k[6:]]
        old = get_rest(ob, arm)
        new = seat_decal(h["skin"], her_n, skin, his_n, h[k])
        set_rest(ob, arm, new)
        log(f"  {ob.name}: seated on his skin (moved by up to {np.linalg.norm(new - old, axis=1).max():.3f})")
    # (saved beside it and moved over it: a render starting meanwhile reads one or the other)
    tmp = out + ".tmp.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, relative_remap=True, compress=True, copy=True)
    os.replace(tmp, out)
    log("saved", out)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    if argv[0] == "decals_hers":
        return decals_hers(os.path.abspath(argv[1]))
    if argv[0] == "decals":
        return decals_his(os.path.abspath(argv[1]), os.path.abspath(argv[2]))
    fit_path, out = argv[0], os.path.abspath(argv[1])
    opts = dict(a.split("=", 1) for a in argv[2:] if "=" in a)
    only = set(opts["objects"].split(",")) if "objects" in opts else None
    arm = bpy.data.objects[ARM_NAME]
    for nm in DROP:
        ob = bpy.data.objects.get(nm)
        if ob is not None:
            data = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data) if isinstance(data, bpy.types.Mesh) else \
                    bpy.data.armatures.remove(data)
    fit = Fit(fit_path, arm)
    moved = {}
    meshes = [ob for ob in bpy.data.objects
              if ob.type == 'MESH' and ob.parent == arm and (only is None or ob.name in only)]
    eyes = [ob for ob in meshes if ob.name.startswith(EYES)]
    for ob in meshes:
        nm = ob.name
        if nm in fit.segs:
            move_fitted(fit, ob)
        elif nm in VARIANTS:
            move_variant(fit, ob, VARIANTS[nm])
        elif nm in RIGID:
            moved[nm] = move_rigid(fit, ob, RIGID[nm])
        elif nm in SPLIT_RIGID:
            P = get_rest(ob, arm)
            moved[nm] = move_rigid(fit, ob, SPLIT_RIGID[nm],
                                   parts=[np.nonzero(P[:, 0] > -0.3)[0], np.nonzero(P[:, 0] <= -0.3)[0]])
        elif nm.startswith(TIES):
            moved[nm] = move_rigid(fit, ob, True)
        elif nm.startswith(MOUTH_RIGID):
            M = mouth_transform(fit)
            set_rest(ob, arm, apply_M(M, get_rest(ob, arm)))
            log(f"  {nm}: with the mouth")
        elif nm.startswith(EYES):
            continue
        elif nm.startswith(DECALS):
            move_decal(fit, ob)
        else:
            move_warped(fit, ob)
    if eyes:
        Ms = seat_eyes(fit, eyes)
        moved["eye.L"], moved["eye.R"] = Ms["L"], Ms["R"]
    if only is None:
        rejoint_rig(fit, arm, moved)
        body = bpy.data.objects[HER_BODY]
        body.name = HIS_BODY
        body.data.name = HIS_BODY
        for ob in bpy.data.objects:
            for m in ob.modifiers:
                if m.type == 'MESH_CACHE':
                    m.show_viewport = m.show_render = False
    bpy.ops.wm.save_as_mainfile(filepath=out, relative_remap=True, compress=False)
    log("saved", out)
