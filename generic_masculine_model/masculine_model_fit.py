"""
Fit the feminine model's finished body to the masculine model's shape.

The masculine model is a Tripo mesh on a Mixamo rig (`Walking (1).fbx`), like
the feminine one was before her face was rebuilt, her parts cut and her
wardrobe made. Rather than doing all of that again on his mesh, her finished
body - its topology, UVs, skin weights, face cut-outs and the parts that fill
them, the face rig's weights - is fitted to his surface, so every item made
for her can be moved onto him with the same fit (masculine_model_transfer.py).

  1. His rig is posed into her rest pose (her T-pose: his A-pose arms raised,
     his hands turned so the palms face as hers do) and his skinned mesh
     taken in that pose; he is scaled to 1.80 m (she is 1.70 m, the same 1.0
     unit tall in their files), standing on the same soles.
  2. Her rig is re-jointed at his joints and her body skinned onto it, with
     each bone's flesh stretched along it by the bone's change of length -
     her body in his proportions.
  3. A non-rigid ICP (per-vertex affine transforms, a stiffness that is
     relaxed step by step, nearest points with normal and distance checks,
     landmarks on the face and hands) takes that body onto his surface.

Everything is in the armature's rest space (armature local: Z up, -Y
forward, 100 units to the feminine model's 1.0 world unit).

Run inside Blender (tools/run_in_blender.sh) on the feminine model's file:

  generic_feminine_model/tools/run_in_blender.sh \
      generic_feminine_model/generic_feminine_model.blend masculine_model_fit LOG OUT.npz

with MODEL_DIR=generic_masculine_model. OUT.npz holds the fitted body and the
new joints for masculine_model_transfer.py.
"""

import os
import sys
import math
import numpy as np
import bpy
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
FBX = os.path.join(HERE, "Walking (1).fbx")

ARM_NAME = "Armature.001"            # her rig
MESH_NAME = "tripo_node_bae24199"    # her body
HIS_HEIGHT = 1.80                    # metres
HER_HEIGHT = 1.70
SCALE = HIS_HEIGHT / HER_HEIGHT      # both meshes are 99.8 rest units tall
SOLE_Z = -49.9                       # rest-space height of both soles

# the limbs his rig is posed into her rest directions on; the spine, neck and
# head keep his posture (re-jointing her rig there is enough)
LIMB_ROOTS = ["mixamorig:LeftShoulder", "mixamorig:RightShoulder",
              "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg"]


def log(*a):
    print("[fit]", *a, flush=True)


def import_his():
    """His armature and mesh, imported from the FBX next to this script."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=FBX)
    new = set(bpy.data.objects) - before
    arm = next(o for o in new if o.type == 'ARMATURE')
    mesh = next(o for o in new if o.type == 'MESH')
    arm.name, mesh.name = "His_Armature", "His_Body"
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix()
    return arm, mesh


def descendants(bone):
    out = [bone]
    for c in bone.children:
        out += descendants(c)
    return out


def child_dir(bone):
    """The direction a bone points in at rest, from its head to its first
    child's head (the joint it ends at), else along the bone."""
    kids = [c for c in bone.children if (c.head_local - bone.tail_local).length < 1e-3]
    end = kids[0].head_local if kids else bone.tail_local
    return (end - bone.head_local).normalized()


def palm_normal(bones, side, M=None):
    """The palm's normal from the knuckles (index, pinky) and the wrist, and
    the hand's direction (wrist to the middle knuckle), optionally posed by
    M (bone name -> armature-space matrix of the bone's rest point mapping)."""
    def p(n):
        v = bones[f"mixamorig:{side}{n}"].head_local
        return v if M is None else M[f"mixamorig:{side}{n}"] @ v
    h, i, k, m = p("Hand"), p("HandIndex1"), p("HandPinky1"), p("HandMiddle1")
    return (i - h).cross(k - h).normalized(), (m - h).normalized()


def pose_into(his, hers):
    """Pose his rig (`his` armature object) so his limbs point as her rest
    bones do: every limb bone swung (no twist) onto her bone's direction, the
    hands then turned about their own direction so the palm faces as hers.
    Returns {bone: 4x4 armature-space matrix taking his rest point to his
    posed point}."""
    hb, fb = his.data.bones, hers.data.bones
    M = {}                                   # bone -> rest-to-posed matrix
    order = []
    for root in hb:
        if root.parent is None:
            order = descendants(root)
    limb = set()
    for r in LIMB_ROOTS:
        limb |= {b.name for b in descendants(hb[r])}
    def palm_twist(M, b, head, R, P, side):
        """The turn about the hand's direction that makes its palm face as hers."""
        tmp = dict(M)
        tmp_M = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ P
        for n in ("Hand", "HandIndex1", "HandPinky1", "HandMiddle1"):
            tmp[f"mixamorig:{side}{n}"] = tmp_M
        n_his, d_his = palm_normal(hb, side, tmp)
        n_her, _ = palm_normal(fb, side)
        # both normals across the hand's direction
        a = (n_his - d_his * n_his.dot(d_his)).normalized()
        c = (n_her - d_his * n_her.dot(d_his)).normalized()
        return math.atan2(d_his.dot(a.cross(c)), a.dot(c)), d_his

    # the palm's turn is shared by the upper arm, the forearm and the hand, a
    # third each (all of it at the wrist would wring it): a first pass
    # measures it, the second shares it out, the hand making up the rest
    share = {}
    for rnd in range(2):
        twist = {}
        for b in order:
            P = M[b.parent.name] if b.parent else Matrix()
            if b.name not in limb or b.name not in fb:
                M[b.name] = P
                continue
            head = P @ b.head_local
            d_now = (P.to_3x3() @ child_dir(b)).normalized()
            d_her = child_dir(fb[b.name])
            R = d_now.rotation_difference(d_her).to_matrix().to_4x4()
            side = "Left" if "Left" in b.name else "Right"
            if b.name in (f"mixamorig:{side}Arm", f"mixamorig:{side}ForeArm") and side in share:
                R = Quaternion(d_her, share[side] / 3).to_matrix().to_4x4() @ R
            if b.name == f"mixamorig:{side}Hand":
                ang, d_his = palm_twist(M, b, head, R, P, side)
                twist[side] = ang
                R = Quaternion(d_his, ang).to_matrix().to_4x4() @ R
            M[b.name] = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ P
        if rnd == 0:
            share = dict(twist)
        log(f"palm turn at the wrist, pass {rnd + 1} (deg):",
            {k: round(math.degrees(v), 1) for k, v in twist.items()})
    return M


def apply_pose(arm, M):
    """Set the pose bones so each bone's rest frame is carried by M."""
    for pb in arm.pose.bones:
        b = pb.bone
        posed = M[b.name] @ b.matrix_local
        if b.parent:
            par = M[b.parent.name] @ b.parent.matrix_local
            rel = b.parent.matrix_local.inverted() @ b.matrix_local
            pb.matrix_basis = rel.inverted() @ par.inverted() @ posed
        else:
            pb.matrix_basis = b.matrix_local.inverted() @ posed
    bpy.context.view_layer.update()


def evaluated_rest_space(mesh, arm):
    """The mesh's evaluated vertices (and its triangles) in arm's rest space."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me = ev.to_mesh()
    A = arm.matrix_world.inverted() @ ev.matrix_world
    co = np.empty((len(me.vertices), 3))
    me.vertices.foreach_get("co", co.ravel())
    co = co @ np.array(A.to_3x3()).T + np.array(A.translation)
    me.calc_loop_triangles()
    tri = np.empty((len(me.loop_triangles), 3), np.int64)
    me.loop_triangles.foreach_get("vertices", tri.ravel())
    ev.to_mesh_clear()
    return co, tri


def scale_about_soles(co):
    o = np.array([0.0, 0.0, SOLE_Z])
    return (co - o) * SCALE + o


# ------------------------------------------------------------ her rig, re-jointed

def his_bones(his, M):
    """His posed, scaled bones: name -> (head, tail)."""
    out = {}
    for b in his.data.bones:
        h = scale_about_soles(np.array([M[b.name] @ b.head_local]))[0]
        t = scale_about_soles(np.array([M[b.name] @ b.tail_local]))[0]
        out[b.name] = (Vector(h), Vector(t))
    return out


def rejoint(hers, hisb):
    """Her bones moved onto his joints: name -> (old 4x4, new 4x4, stretch).
    A Mixamo bone takes his head and tail; its roll keeps her x axis as near
    as it can (her rig's frames, which the actions are written in, stay hers).
    Her other bones (springs, face, jiggle, weapons) are left to the transfer;
    here they move with their nearest Mixamo ancestor."""
    out = {}
    for b in hers.data.bones:
        if b.name not in hisb:
            continue
        old = b.matrix_local.copy()
        h, t = hisb[b.name]
        y = (t - h).normalized()
        x0 = old.col[0].to_3d()
        x = (x0 - y * x0.dot(y)).normalized()
        z = x.cross(y)
        new = Matrix((x, y, z)).transposed().to_4x4()
        new.translation = h
        out[b.name] = (old, new, (t - h).length / b.length)
    return out


def bone_transform(old, new, s):
    """The 4x4 that takes her rest flesh about a bone to his: into the bone's
    frame, stretched along it by s, out of the new frame."""
    S = Matrix.Diagonal((1.0, s, 1.0, 1.0))
    return new @ S @ old.inverted()


def mixamo_ancestor(bone):
    while bone is not None and not bone.name.startswith("mixamorig:"):
        bone = bone.parent
    return bone


def skin_to(ob, hers, joints, co):
    """Linear-blend skinning of ob's rest-space vertices co by the re-jointed
    rig (each vertex group's bone, or its nearest Mixamo ancestor)."""
    T = {}
    for g in ob.vertex_groups:
        b = hers.data.bones.get(g.name)
        a = mixamo_ancestor(b) if b else None
        if a is not None and a.name in joints:
            T[g.index] = np.array(bone_transform(*joints[a.name]))
    out = np.zeros_like(co)
    wsum = np.zeros(len(co))
    homog = np.c_[co, np.ones(len(co))]
    for v in ob.data.vertices:
        for ge in v.groups:
            if ge.group in T and ge.weight > 0:
                out[v.index] += ge.weight * (T[ge.group] @ homog[v.index])[:3]
                wsum[v.index] += ge.weight
    ok = wsum > 1e-6
    out[ok] /= wsum[ok, None]
    out[~ok] = co[~ok]
    return out


def skinned_linear(src, hers, joints):
    """Per welded vertex: the linear part of its blended skinning transform."""
    lin = np.zeros((src["n"], 3, 3))
    cnt = np.zeros(src["n"])
    for nm in src["names"]:
        ob = bpy.data.objects[nm]
        lo, _ = src["segs"][nm]
        T = {}
        for g in ob.vertex_groups:
            b = hers.data.bones.get(g.name)
            a = mixamo_ancestor(b) if b else None
            if a is not None and a.name in joints:
                T[g.index] = np.array(bone_transform(*joints[a.name]))[:3, :3]
        for v in ob.data.vertices:
            L = np.zeros((3, 3))
            ws = 0.0
            for ge in v.groups:
                if ge.group in T and ge.weight > 0:
                    L += ge.weight * T[ge.group]
                    ws += ge.weight
            L = L / ws if ws > 1e-6 else np.eye(3)
            wi = src["weld"][lo + v.index]
            lin[wi] += L
            cnt[wi] += 1
    return lin / cnt[:, None, None]


# ------------------------------------------------------------- her fitted surface

# what is fitted to his skin: the body and the parts that fill its cuts (they
# share its edge loops there, so welded they are one surface)
FIT_PARTS = ["Ears_Round", "Nose_Straight", "Mouth_Full"]
NO_DATA_MATERIALS = {"Mouth_Inside"}      # inside the head: carried, not fitted


def world_matrix(ob):
    """An object's world matrix from its parents (matrix_world is stale for
    objects in excluded collections, which are never evaluated)."""
    if ob.parent is None:
        return ob.matrix_basis.copy()
    if ob.parent_type != 'OBJECT':
        raise RuntimeError(f"{ob.name}: parent type {ob.parent_type}")
    return world_matrix(ob.parent) @ ob.matrix_parent_inverse @ ob.matrix_basis


def rest_coords(ob, arm):
    A = world_matrix(arm).inverted() @ world_matrix(ob)
    co = np.empty((len(ob.data.vertices), 3))
    ob.data.vertices.foreach_get("co", co.ravel())
    return co @ np.array(A.to_3x3()).T + np.array(A.translation)


def build_source(hers):
    """Her body and fitted parts as one welded surface: rest positions, LBS
    starts, edges, per-vertex data weights, and where each object's vertices
    are in it."""
    names = [MESH_NAME] + FIT_PARTS
    cos, segs = [], {}
    n = 0
    for nm in names:
        ob = bpy.data.objects[nm]
        c = rest_coords(ob, hers)
        segs[nm] = (n, n + len(c))
        cos.append(c)
        n += len(c)
    co = np.concatenate(cos)
    # weld coincident vertices (the cuts' shared loops)
    from scipy.spatial import cKDTree
    tree = cKDTree(co)
    pairs = tree.query_pairs(1e-3, output_type='ndarray')
    rep = np.arange(n)
    for i, j in sorted(map(tuple, pairs)):
        ri, rj = rep[i], rep[j]
        while rep[ri] != ri:
            ri = rep[ri]
        while rep[rj] != rj:
            rj = rep[rj]
        if ri != rj:
            rep[max(ri, rj)] = min(ri, rj)
    for i in range(n):
        r = i
        while rep[r] != r:
            r = rep[r]
        rep[i] = r
    uniq, weld = np.unique(rep, return_inverse=True)
    log(f"source: {n} vertices, {n - len(uniq)} welded, {len(uniq)} unknowns")
    edges, tris, data_w = set(), [], np.ones(len(uniq))
    for nm in names:
        ob = bpy.data.objects[nm]
        lo, _ = segs[nm]
        me = ob.data
        for e in me.edges:
            a, b = weld[lo + e.vertices[0]], weld[lo + e.vertices[1]]
            if a != b:
                edges.add((min(a, b), max(a, b)))
        me.calc_loop_triangles()
        for t in me.loop_triangles:
            tris.append([weld[lo + k] for k in t.vertices])
        inside = {i for i, m in enumerate(me.materials) if m and m.name in NO_DATA_MATERIALS}
        for p in me.polygons:
            if p.material_index in inside:
                for k in p.vertices:
                    data_w[weld[lo + k]] = 0.0
        if nm == MESH_NAME and "areola" in me.attributes:
            # the nipples keep their own shape on his chest
            ar = np.empty(len(me.vertices))
            me.attributes["areola"].data.foreach_get("value", ar)
            data_w[weld[lo + np.nonzero(ar > 0.02)[0]]] = 0.0
    log(f"{int((data_w == 0).sum())} vertices carried without data (mouth inside, nipples)")
    return dict(co=co, weld=weld, n=len(uniq), edges=np.array(sorted(edges)),
                tris=np.array(tris), data_w=data_w, segs=segs, names=names)


def welded(src, per_vertex):
    """Average a per-source-vertex array onto the welded unknowns."""
    out = np.zeros((src["n"],) + per_vertex.shape[1:])
    cnt = np.zeros(src["n"])
    np.add.at(out, src["weld"], per_vertex)
    np.add.at(cnt, src["weld"], 1)
    return out / cnt.reshape((-1,) + (1,) * (per_vertex.ndim - 1))


def vertex_normals(co, tris):
    fn = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, tris[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------- landmarks

# Points on both faces, read off orthographic renders of the two heads in rest
# space (his already scaled to 1.80 m): (view, horizontal, z). A 'front' point
# is found by a ray from in front (-Y) at x = horizontal; a 'left' or 'right'
# one by a ray from that side at y = horizontal. Her eye corners are the
# nearest vertices of her eye openings' rims instead (a ray there can pass
# through the opening). Her face's midline is at x = -0.3, his at 0.
LANDMARKS = {
    #  name           her                          his
    "eye_out.R":   (("rim", -3.95, 42.90),     ("front", -3.00, 48.15)),
    "eye_in.R":    (("rim", -1.51, 42.30),     ("front", -1.10, 47.95)),
    "eye_in.L":    (("rim", 0.94, 42.30),      ("front", 1.15, 47.90)),
    "eye_out.L":   (("rim", 3.13, 42.90),      ("front", 3.00, 48.10)),
    "lid_up.R":    (("rim", -2.67, 43.16),     ("front", -2.05, 48.50)),
    "lid_lo.R":    (("rim", -2.67, 41.96),     ("front", -2.05, 47.70)),
    "lid_up.L":    (("rim", 2.04, 43.16),      ("front", 2.05, 48.50)),
    "lid_lo.L":    (("rim", 2.04, 42.00),      ("front", 2.05, 47.65)),
    "mouth.R":     (("front", -1.99, 38.68),   ("front", -1.65, 43.72)),
    "mouth.L":     (("front", 1.39, 38.68),    ("front", 1.65, 43.72)),
    "nose_tip":    (("front", -0.30, 40.50),   ("front", 0.00, 45.80)),
    "chin":        (("front", -0.30, 36.80),   ("front", 0.00, 41.90)),
    "ear_top.L":   (("left", 3.20, 43.07),     ("left", -0.80, 49.10)),
    "ear_lobe.L":  (("left", 2.76, 40.20),     ("left", -1.00, 45.70)),
    "ear_back.L":  (("left", 4.00, 42.30),     ("left", 0.80, 47.50)),
    "ear_top.R":   (("right", 3.20, 43.07),    ("right", -0.80, 49.10)),
    "ear_lobe.R":  (("right", 2.76, 40.20),    ("right", -1.00, 45.70)),
    "ear_back.R":  (("right", 4.00, 42.30),    ("right", 0.80, 47.50)),
}
# his eyes and brows are crumpled Tripo geometry: no vertex is pulled to his
# surface inside these boxes (|x|, z) at the front of his face; her lids and
# brows there are carried by the face's stiffness and the eye corners
HIS_EYE_ZONE = ((0.4, 4.2), (47.0, 50.4))
# stiffness floors: a region's stiffness relaxes no lower than this (her face
# keeps its clean shapes, the ears move nearly as a whole)
FACE_FLOOR = 3.0
EAR_FLOOR = 10.0
# his ears, for placing hers on them: points of his surface in these boxes (|x|, y, z)
HIS_EAR_BOX = ((3.6, 6.5), (-2.8, 2.2), (44.6, 50.2))
EAR_WEIGHT = 1.0          # how firmly her ear's vertices are held to their rigid placement


def ray_point(bvh, view, h, z):
    if view == "front":
        o, d = Vector((h, -200.0, z)), Vector((0, 1, 0))
    elif view == "left":
        o, d = Vector((200.0, h, z)), Vector((-1, 0, 0))
    else:
        o, d = Vector((-200.0, h, z)), Vector((1, 0, 0))
    hit = bvh.ray_cast(o, d, 1000.0)[0]
    if hit is None:
        raise RuntimeError(f"landmark ray {view} {h} {z} missed")
    return np.array(hit)


def boundary_vertices(tris, n):
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[c == 1])


def landmark_pairs(her_co, tris, his_co, his_tri):
    """[(her welded vertex, his point)] for LANDMARKS."""
    from mathutils.bvhtree import BVHTree
    hb = BVHTree.FromPolygons([tuple(p) for p in her_co], [tuple(t) for t in tris], all_triangles=True)
    sb = BVHTree.FromPolygons([tuple(p) for p in his_co], [tuple(t) for t in his_tri], all_triangles=True)
    rim = boundary_vertices(tris, len(her_co))
    rim = rim[(her_co[rim, 2] > 41) & (her_co[rim, 2] < 44.5) & (np.abs(her_co[rim, 0]) < 4.6)
              & (her_co[rim, 1] < 0)]
    pairs = []
    for name, (her, his) in LANDMARKS.items():
        if her[0] == "rim":
            dd = (her_co[rim, 0] - her[1]) ** 2 + (her_co[rim, 2] - her[2]) ** 2
            vi = rim[np.argmin(dd)]
        else:
            p = ray_point(hb, *her)
            vi = int(np.argmin(((her_co - p) ** 2).sum(1)))
        q = ray_point(sb, *his)
        pairs.append((vi, q))
        log(f"  landmark {name:11s} her v{vi} {her_co[vi].round(2)} -> his {q.round(2)}")
    return pairs


def rigid_fit(P, Q, iters=30, trim=0.8, scale=True):
    """Similarity ICP of points P onto the point cloud Q: returns the moved P.
    Each round pairs every point with its nearest in Q, drops the worst
    (1 - trim) of the pairs and solves the best rotation, scale and shift
    (Umeyama)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(Q)
    X = P.copy()
    for _ in range(iters):
        d, j = tree.query(X)
        keep = d <= np.quantile(d, trim)
        a, b = X[keep], Q[j[keep]]
        ma, mb = a.mean(0), b.mean(0)
        A, B = a - ma, b - mb
        U, S, Vt = np.linalg.svd(B.T @ A)
        Dg = np.eye(3)
        Dg[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ Dg @ Vt
        c = (S * np.diag(Dg)).sum() / (A ** 2).sum() if scale else 1.0
        X = (X - ma) @ R.T * c + mb
    d, _ = tree.query(X)
    return X, float(np.mean(d))


def ear_targets(X0, src, his_co, lms):
    """Her ears placed on his whole: each ear's vertices moved together (a
    similarity) first so its landmarks sit on his, then by ICP onto his ear's
    surface. Returns (welded vertices, targets)."""
    lo, hi = src["segs"]["Ears_Round"]
    idx = np.unique(src["weld"][lo:hi])
    (x0, x1), (y0, y1), (z0, z1) = HIS_EAR_BOX
    out_i, out_t = [], []
    for sgn, side in ((1, "L"), (-1, "R")):
        mine = idx[np.sign(X0[idx, 0]) == sgn]
        box = ((sgn * his_co[:, 0] > x0) & (sgn * his_co[:, 0] < x1) & (his_co[:, 1] > y0)
               & (his_co[:, 1] < y1) & (his_co[:, 2] > z0) & (his_co[:, 2] < z1))
        Q = his_co[box]
        # start: shift so the ear's top and lobe landmarks' midpoint meets his
        pts = {nm: (vi, q) for nm, (vi, q) in zip(LANDMARKS, lms)}
        her_mid = (X0[pts[f"ear_top.{side}"][0]] + X0[pts[f"ear_lobe.{side}"][0]]) / 2
        his_mid = (pts[f"ear_top.{side}"][1] + pts[f"ear_lobe.{side}"][1]) / 2
        P = X0[mine] + (his_mid - her_mid)
        T, err = rigid_fit(P, Q)
        log(f"  ear {side}: {len(mine)} vertices onto {len(Q)} of his, mean distance {err:.3f}")
        out_i.append(mine)
        out_t.append(T)
    return np.concatenate(out_i), np.concatenate(out_t)


EYE_RIM_WEIGHT = 3.0       # how firmly her eye openings' rims are held on his eyeballs
EYE_LID_WEIGHT = 1.5       # ... and the lids round them
EYE_LID_REACH = 0.6        # the lids: body vertices this far out from her eyeball


def eye_frames(hers, joints, her, lms):
    """Where each eye goes: her eyeball (the eye bone's head, radius 1.16) is
    moved by the head's turn, scaled by his eye's width (corner to corner)
    over hers and placed so its corners meet his; the opening is narrowed to
    his height by squashing the elevation of everything round the eye (seen
    from the eyeball's centre) by kv. Returns {side: dict(ch, cm, s, R, kv)}."""
    pts = {nm: (vi, q) for nm, (vi, q) in zip(LANDMARKS, lms)}
    old, new, _ = joints["mixamorig:Head"]
    R = np.array(new.to_3x3() @ old.to_3x3().inverted())
    out = {}
    for side in "LR":
        ch = np.array(hers.data.bones[f"eye.{side}"].head_local)
        o, i = pts[f"eye_out.{side}"], pts[f"eye_in.{side}"]
        u, d = pts[f"lid_up.{side}"], pts[f"lid_lo.{side}"]
        s = np.linalg.norm(o[1] - i[1]) / np.linalg.norm(her[o[0]] - her[i[0]])
        kv = (u[1][2] - d[1][2]) / ((her[u[0]][2] - her[d[0]][2]) * s)
        f = dict(ch=ch, s=s, R=R, kv=kv, cm=np.zeros(3))
        # the centre: so the corners' images meet his corners (on average)
        f["cm"] = np.mean([q - eye_map(f, her[vi][None])[0] for vi, q in (o, i)], axis=0)
        out[side] = f
    # the two sides read off the renders differ a little: both eyes take the
    # mean scale and squash, and mirror images of one centre (his midline is x = 0)
    s_m = np.mean([f["s"] for f in out.values()])
    kv_m = np.mean([f["kv"] for f in out.values()])
    c_m = np.mean([[abs(f["cm"][0]), f["cm"][1], f["cm"][2]] for f in out.values()], axis=0)
    for side, f in out.items():
        f["s"], f["kv"] = s_m, kv_m
        f["cm"] = c_m * [1 if side == "L" else -1, 1, 1]
        log(f"  eye {side}: scale {f['s']:.3f}, opening squashed to {f['kv']:.2f}, centre {f['cm'].round(2)}")
    return out


def eye_map(f, P):
    """Points round her eye -> round his (f from eye_frames; cm included)."""
    u = P - f["ch"]
    r = np.linalg.norm(u, axis=1)
    dx, dy, dz = (u / r[:, None]).T
    th = np.arctan2(dx, -dy)                          # across, from straight ahead (-Y)
    ph = np.arcsin(np.clip(dz, -1, 1)) * f["kv"]      # up, squashed
    d2 = np.c_[np.cos(ph) * np.sin(th), -np.cos(ph) * np.cos(th), np.sin(ph)]
    return f["cm"] + (f["s"] * r)[:, None] * (d2 @ f["R"].T)


def eye_targets(her, src, frames):
    """Her eye openings' rims and the lids round them, carried with the eyes."""
    rim = set(boundary_vertices(src["tris"], src["n"]).tolist())
    out_i, out_t, out_w = [], [], []
    for side, f in frames.items():
        r = np.linalg.norm(her - f["ch"], axis=1)
        near = np.nonzero((r < 1.16 + EYE_LID_REACH) & (her[:, 1] < f["ch"][1] + 0.5))[0]
        w = np.array([EYE_RIM_WEIGHT if v in rim else EYE_LID_WEIGHT for v in near])
        out_i.append(near)
        out_t.append(eye_map(f, her[near]))
        out_w.append(w)
    return np.concatenate(out_i), np.concatenate(out_t), np.concatenate(out_w)


# ------------------------------------------------------------------- non-rigid ICP

def nearest_on(bvh, pts):
    """Closest points on a BVH, their face normals and distances."""
    q = np.empty_like(pts)
    nn = np.empty_like(pts)
    d = np.empty(len(pts))
    for i, p in enumerate(pts):
        loc, nor, _, dist = bvh.find_nearest(Vector(p))
        q[i], nn[i], d[i] = loc, nor, dist
    return q, nn, d


def nicp(X0, edges, tris, data_w, his_co, his_tri, landmarks=(), edge_floor=None,
         reject=None, soft=None, alphas=(40, 20, 10, 5, 2.5, 1.2, 0.6, 0.3), inner=3, beta=10.0,
         max_dist=(6.0, 2.0), max_angle=60.0):
    """Optimal-step non-rigid ICP (Amberg et al. 2007): every vertex gets an
    affine transform; the stiffness between neighbours' transforms is
    relaxed step by step while each vertex is pulled to its closest point on
    his surface (if it is near enough and faces the same way) and the
    landmarks (vertex index, target point) to theirs. Coordinates are
    centred and scaled to about unit size for the solve."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    from mathutils.bvhtree import BVHTree
    c0 = X0.mean(0)
    k = 1.0 / 50.0
    V = (X0 - c0) * k
    T = (his_co - c0) * k
    bvh = BVHTree.FromPolygons([tuple(p) for p in T], [tuple(t) for t in his_tri], all_triangles=True)
    n = len(V)
    D = sp.csr_matrix((np.c_[V, np.ones(n)].ravel(),
                       (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    m = len(edges)
    Mi = sp.csr_matrix((np.r_[-np.ones(m), np.ones(m)],
                        (np.r_[np.arange(m), np.arange(m)], np.r_[edges[:, 0], edges[:, 1]])),
                       shape=(m, n))
    G = sp.diags([1.0, 1.0, 1.0, 1.0])
    MG = sp.kron(Mi, G).tocsr()
    if edge_floor is None:
        edge_floor = np.zeros(m)
    lm_idx = np.array([i for i, _ in landmarks], int)
    lm_tgt = (np.array([p for _, p in landmarks]).reshape(-1, 3) - c0) * k
    DL = D[lm_idx] if len(lm_idx) else None
    if soft is not None:
        s_idx, s_tgt, s_w = soft
        DS = D[s_idx]
        ST = (s_tgt - c0) * k
    X = np.vstack([np.eye(3), np.zeros((1, 3))])
    X = np.tile(X, (n, 1))                         # identity transforms
    dmax0, dmax1 = max_dist[0] * k, max_dist[1] * k
    cosmax = math.cos(math.radians(max_angle))
    for si, a in enumerate(alphas):
        dmax = dmax0 + (dmax1 - dmax0) * si / max(1, len(alphas) - 1)
        for it in range(inner):
            P = D @ X
            nP = vertex_normals(P, tris)
            q, nq, d = nearest_on(bvh, P)
            ok = (d < dmax) & ((nP * nq).sum(1) > cosmax) & (data_w > 0)
            if reject is not None:
                ok &= ~reject(q / k + c0)
            w = data_w * ok
            Wd = sp.diags(w)
            we = np.repeat(np.maximum(a, edge_floor), 4)
            A = MG.T @ sp.diags(we * we) @ MG + D.T @ (Wd @ Wd) @ D
            B = D.T @ (Wd @ Wd) @ q
            if DL is not None:
                A = A + beta * beta * (DL.T @ DL)
                B = B + beta * beta * (DL.T @ lm_tgt)
            if soft is not None:
                SW = sp.diags(np.broadcast_to(s_w, (len(s_idx),)) ** 2)
                A = A + DS.T @ SW @ DS
                B = B + DS.T @ (SW @ ST)
            solve = spl.factorized(A.tocsc())
            X = np.column_stack([solve(B[:, j]) for j in range(3)])
            P = D @ X
            _, _, d2 = nearest_on(bvh, P)
            used = w > 0
            lm_err = np.linalg.norm(P[lm_idx] - lm_tgt, axis=1).max() / k if len(lm_idx) else 0.0
            log(f"  alpha {a:6.2f} it {it}: {used.mean() * 100:5.1f}% matched, "
                f"distance mean {d2[used].mean() / k:.3f} max {d2[used].max() / k:.3f}, "
                f"landmarks off by up to {lm_err:.3f}")
    return (D @ X) / k + c0, X


def in_his_eye_zone(q):
    (x0, x1), (z0, z1) = HIS_EYE_ZONE
    ax = np.abs(q[:, 0])
    return (ax > x0) & (ax < x1) & (q[:, 2] > z0) & (q[:, 2] < z1) & (q[:, 1] < -3.0)


def region_of(src):
    """Per welded vertex: 0 elsewhere, 1 her face, 2 the ears."""
    reg = np.zeros(src["n"], int)
    for nm in src["names"]:
        ob = bpy.data.objects[nm]
        lo, _ = src["segs"][nm]
        if nm.startswith("Ears_"):
            reg[src["weld"][lo:lo + len(ob.data.vertices)]] = 2
            continue
        face = {i for i, mt in enumerate(ob.data.materials) if mt and mt.name.startswith(("Face_Skin", "Mouth_"))}
        if nm != MESH_NAME:
            face = set(range(len(ob.data.materials)))
        for p in ob.data.polygons:
            if p.material_index in face:
                idx = src["weld"][lo + np.array(p.vertices)]
                reg[idx] = np.maximum(reg[idx], 1)
    return reg


def edge_floors(src):
    reg = region_of(src)
    e = src["edges"]
    r = np.maximum(reg[e[:, 0]], reg[e[:, 1]])
    floor = np.where(r == 2, EAR_FLOOR, np.where(r == 1, FACE_FLOOR, 0.0))
    log(f"stiffness floors: {int((r == 1).sum())} face edges, {int((r == 2).sum())} ear edges")
    return floor


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out = argv[0]
    hers = bpy.data.objects[ARM_NAME]
    his, his_mesh = import_his()
    M = pose_into(his, hers)
    apply_pose(his, M)
    his_co, his_tri = evaluated_rest_space(his_mesh, his)
    his_co = scale_about_soles(his_co)
    hisb = his_bones(his, M)
    joints = rejoint(hers, hisb)
    src = build_source(hers)
    start = np.empty_like(src["co"])
    for nm in src["names"]:
        lo, hi = src["segs"][nm]
        start[lo:hi] = skin_to(bpy.data.objects[nm], hers, joints, src["co"][lo:hi])
    X0 = welded(src, start)
    her = welded(src, src["co"])
    lms = landmark_pairs(her, src["tris"], his_co, his_tri)
    floor = edge_floors(src)
    e_idx, e_tgt = ear_targets(X0, src, his_co, lms)
    data_w = src["data_w"].copy()
    data_w[e_idx] = 0.0
    frames = eye_frames(hers, joints, her, lms)
    r_idx, r_tgt, r_w = eye_targets(her, src, frames)
    data_w[r_idx] = 0.0
    held = {f"ear_{a}.{b}" for a in ("top", "lobe", "back") for b in "LR"}
    held |= {f"{a}.{b}" for a in ("eye_out", "eye_in", "lid_up", "lid_lo") for b in "LR"}
    lms = [lm for nm, lm in zip(LANDMARKS, lms) if nm not in held]
    soft_i = np.concatenate([e_idx, r_idx])
    soft_t = np.concatenate([e_tgt, r_tgt])
    soft_w = np.r_[np.full(len(e_idx), EAR_WEIGHT), r_w]
    fitted, X = nicp(X0, src["edges"], src["tris"], data_w, his_co, his_tri,
                     landmarks=lms, edge_floor=floor, reject=in_his_eye_zone,
                     soft=(soft_i, soft_t, soft_w))
    # each vertex's linear map, her rest -> fitted (column vectors): the
    # skinned start's stretch, then the ICP's own affine part
    lin = np.zeros((src["n"], 3, 3))
    start_lin = skinned_linear(src, hers, joints)
    lin[:] = np.einsum("nij,njk->nik", np.transpose(X.reshape(-1, 4, 3)[:, :3, :], (0, 2, 1)), start_lin)
    np.savez(out, his_co=his_co, his_tri=his_tri, her_co=welded(src, src["co"]),
             start=X0, fitted=fitted, linear=lin, weld=src["weld"], tris=src["tris"],
             bone_names=np.array(list(joints)),
             bone_old=np.array([np.array(o) for o, _, _ in joints.values()]),
             bone_new=np.array([np.array(nw) for _, nw, _ in joints.values()]),
             bone_stretch=np.array([s for _, _, s in joints.values()]),
             eye_sides=np.array(list(frames)),
             eye_ch=np.array([f["ch"] for f in frames.values()]),
             eye_cm=np.array([f["cm"] for f in frames.values()]),
             eye_s=np.array([f["s"] for f in frames.values()]),
             eye_R=np.array([f["R"] for f in frames.values()]),
             eye_kv=np.array([f["kv"] for f in frames.values()]),
             seg_names=np.array(src["names"]),
             seg_ranges=np.array([src["segs"][nm] for nm in src["names"]]))
    log("saved", out)
