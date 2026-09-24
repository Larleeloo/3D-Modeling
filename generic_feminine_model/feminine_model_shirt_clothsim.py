"""
Cloth-simulation fit of the plaid shirt - a comparison with the procedural fit
that build_shirt() in feminine_model_jump_build.py makes.

The standard garment workflow, as far as a Tripo mesh allows it:
  1. SIZE and place: open Tripo's seals and put the shirt loosely around the
     body, posed arms-down the way the shirt was modelled (and the way the jump
     carries the arms), so nothing starts inside the body
  2. DRAPE: Blender's cloth solver - gravity plus collision with the body
  3. SKIN: copy the body's weights (region-limited, at most 4 bones a vertex)
  4. UN-POSE to the rig's T-pose rest with the exact inverse of the
     dual-quaternion skinning, then bind

What it leaves out on purpose: build_shirt's conform, push-out, fold repair,
edge refinement and armpit shrinkwrap. The solver is meant to do that work.

Usage (on the built file; writes a separate comparison file):
  blender -b feminine_model_jump.blend --factory-startup \
      --python feminine_model_shirt_clothsim.py -- feminine_model_jump_shirt_clothsim.blend
"""

import bpy
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feminine_model_jump_build as B      # noqa: E402  (shared fitting helpers)

log = B.log

EASE = 1.30             # garment size over the body's cross-section before the drape
SLEEVE_EASE = 1.55      # sleeve radius over the arm it has to hang round
SLEEVE_CLEAR = 1.35     # ...and never tighter than this at any station
START_OFF = 0.6         # nothing starts closer to the skin than this (rest units)
CUFF_PAST = -0.3        # sleeve ends this far past the wrist joint (negative: before it)
SIM_FRAMES = 90
SIM_QUALITY = 10
MASS = 0.02             # kg per vertex: ~0.35 kg over the shirt, a flannel's weight
BENDING = 3.0           # flannel is stiff enough to hold a collar and pocket flaps
SELF_COLLISION = False  # True crumples this mesh: Tripo bakes collar, placket and
#   pockets as overlapping layers of one surface, and pushing them apart wrecks the drape
MAX_INFLUENCES = 4      # bones per vertex, what a game engine skins with
OUT_NAME = "Shirt_ClothSim"


def rotate_about(P, pivot, axis, ang):
    """Rotate points (n, 3) about the line (pivot, axis) by per-point angles."""
    P = np.asarray(P, np.float64)
    pv = np.asarray(pivot, np.float64)
    ang = np.broadcast_to(np.asarray(ang, np.float64), (len(P),))
    k = np.asarray(axis, np.float64)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    R = np.eye(3)[None] + s * K[None] + (1.0 - c) * (K @ K)[None]
    return pv + np.einsum('nij,nj->ni', R, P - pv)


def dqs_angle(a, theta):
    """The angle dual-quaternion skinning turns a vertex with weight `a` on a bone
    rotated by `theta` (the rest of its weight on bones that stayed put). The
    normalised blend of two rotations about one line is a rotation about that
    line, just not by a * theta - and using the exact angle is what makes the
    un-pose a true inverse of what the armature modifier will do."""
    a = np.clip(np.asarray(a, np.float64), 0.0, 1.0)
    return 2.0 * np.arctan2(a * np.sin(theta / 2.0), (1.0 - a) + a * np.cos(theta / 2.0))


def barycentric_weights(bvh, tris, pts_body, Wb, P):
    """Body weights at the nearest body-surface point of every P (and distance)."""
    W = np.zeros((len(P), Wb.shape[1]))
    dist = np.full(len(P), 99.0)
    for i in range(len(P)):
        loc, _n, ti, d = bvh.find_nearest(Vector(P[i]))
        if loc is None:
            continue
        dist[i] = d
        tri = tris[ti]
        a_, b_, c_ = pts_body[tri[0]], pts_body[tri[1]], pts_body[tri[2]]
        v0, v1, v2 = b_ - a_, c_ - a_, np.array(tuple(loc)) - a_
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12:
            W[i] = Wb[tri[0]]
            continue
        vb = (d11 * (v2 @ v0) - d01 * (v2 @ v1)) / den
        wb = (d00 * (v2 @ v1) - d01 * (v2 @ v0)) / den
        bw = np.clip(np.array([1.0 - vb - wb, vb, wb]), 0.0, 1.0)
        W[i] = (bw / max(bw.sum(), 1e-9)) @ Wb[tri]
    return W, dist


def lift_clear(gv, gob, bvh, off, rounds=8, label=""):
    """Move the cloth out of the body before the solver starts, smoothly.

    A per-vertex push to the nearest skin point welds neighbours together
    wherever they share a nearest point, and a zero-length edge is enough to
    make the solver explode. Here the push is a displacement FIELD, smoothed
    over the mesh each round, so neighbours move together.
    """
    n = len(gv)
    P = np.array([tuple(v) for v in gv], np.float64)
    ed = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed)
    ed = ed.reshape(-1, 2).astype(np.int64)
    e0, e1 = ed[:, 0], ed[:, 1]
    first = None
    for r in range(rounds):
        D = np.zeros((n, 3))
        for i in range(n):
            loc, nrm, _i, _d = bvh.find_nearest(Vector(P[i]))
            if loc is None:
                continue
            sd = (Vector(P[i]) - loc).dot(nrm)
            if sd < off:
                D[i] = np.array(tuple(nrm)) * (off - sd)
        bad = int((np.linalg.norm(D, axis=1) > 1e-6).sum())
        if first is None:
            first = bad
        if not bad:
            break
        for _ in range(6):
            D = 0.5 * D + 0.5 * B._neighbour_sum(D, e0, e1, n)
        P = P + D * 1.5          # smoothing spreads the push thinner; overshoot a little
    log(f"lift clear{label}: {first} verts too close at start, {bad} after {r + 1} rounds")
    return [Vector(v) for v in P]


def set_arms_pose(arm, rots):
    """Rest pose everywhere, except each arm chain turned rigidly about its
    shoulder joint: rots = {bone name: (pivot, 3x3 rotation, armature space)}."""
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    for name, (pivot, R) in rots.items():
        pb = arm.pose.bones[name]
        c = Vector(tuple(pivot))
        pb.matrix = (Matrix.Translation(c) @ Matrix(R.tolist()).to_4x4()
                     @ Matrix.Translation(-c) @ pb.bone.matrix_local)
    bpy.context.view_layer.update()


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    out_path = argv[0]
    clock = {}
    t_all = time.time()

    sc = bpy.context.scene
    arm = bpy.data.objects[B.ARM_NAME]
    mesh = bpy.data.objects[B.MESH_NAME]
    A = arm.matrix_world.inverted() @ mesh.matrix_world
    Ainv = A.inverted()
    Bn = arm.data.bones

    # ================================================= 1. size and place
    t0 = time.time()
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=B.SHIRT_FBX)
    new = [o for o in bpy.data.objects if o not in before]
    gob = next(o for o in new if o.type == 'MESH')
    for o in new:
        if o is not gob:
            bpy.data.objects.remove(o, do_unlink=True)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(gob.data)
    border = [e for e in bm.edges if e.is_boundary]
    if border:
        bmesh.ops.holes_fill(bm, edges=border, sides=0)
    islands, seen = [], set()
    for v in bm.verts:
        if v.index in seen:
            continue
        comp, stack = [], [v]
        seen.add(v.index)
        while stack:
            u = stack.pop()
            comp.append(u)
            for e in u.link_edges:
                w_ = e.other_vert(u)
                if w_.index not in seen:
                    seen.add(w_.index)
                    stack.append(w_)
        islands.append(comp)
    islands.sort(key=len, reverse=True)
    drop = [v for comp in islands[1:] for v in comp]
    if drop:
        bmesh.ops.delete(bm, geom=drop, context='VERTS')
    bm.to_mesh(gob.data)
    bm.free()
    gob.data.update()

    # --- where the sleeves are, and how far along each one a vertex sits
    gv = [B.BRA_ROT @ (gob.matrix_world @ v.co) for v in gob.data.vertices]
    Pd = np.array([tuple(v) for v in gv])
    xd, yd, zd = Pd[:, 0], Pd[:, 1], Pd[:, 2]
    hem_d, top_d = float(zd.min()), float(zd.max())
    H = top_d - hem_d
    sleeve_i, torso_i, x_split, ed = B.sleeve_pieces(gob, Pd, hem_d, H)
    z_sh_d = float(np.percentile(zd[np.abs(xd) > x_split], 99.5))
    z_cuff_d = float(np.percentile(zd[sleeve_i], 0.5))
    mx = np.abs(xd)
    sgn = np.where(xd >= 0, 1.0, -1.0)
    cuff_seed = sleeve_i[zd[sleeve_i] < z_cuff_d + 0.045]
    s = B._graph_distance(ed, Pd, cuff_seed, len(Pd))
    s[~np.isfinite(s)] = np.nanmax(s[np.isfinite(s)])
    span = (z_sh_d - z_cuff_d) * 1.30
    hs, he = np.histogram(s, bins=52, range=(0.0, span))
    baseline = max(float(np.median(hs[7:30])), 1.0)
    s_max = next((float(he[i]) for i in range(30, 52) if hs[i] > baseline * 2.5), span)
    t = np.clip(1.0 - s / s_max, B.SHIRT_T_MIN, 1.0)
    w_arm = B.sleeve_weight(ed, Pd, sleeve_i, torso_i,
                            (s < s_max * 0.95) & (mx > x_split), x_split)
    sleeve_g = (mx > x_split * 0.85) & (w_arm > 0.02)
    core = (w_arm < 0.2) & (mx < x_split * 0.95)
    NB = 30
    s_bins = np.linspace(0.0, s_max, NB)
    C = np.full((NB, 3), np.nan)
    for i, sv_ in enumerate(s_bins):
        m = (w_arm > 0.05) & (np.abs(s - sv_) < s_max / (NB - 1) * 1.5)
        if m.sum() >= 6:
            C[i] = (np.mean(mx[m]), np.mean(yd[m]), np.mean(zd[m]))
    for k in range(3):
        ok = ~np.isnan(C[:, k])
        C[~ok, k] = np.interp(s_bins[~ok], s_bins[ok], C[ok, k])
    C = B._laplacian(C, np.arange(NB - 1), np.arange(1, NB), NB, 10, 0.5)

    # --- the body, and the arms-down pose to fit in: each arm swung about its
    #     shoulder joint to the angle the model's own sleeves hang at
    shoulder_top, _apex, _ub = B.torso_landmarks(mesh, A, log_it=False)
    waist_b, _whw = B.body_waist(mesh, A)
    shoulder_b = shoulder_top - 1.5
    gidx = {g.index: g.name for g in mesh.vertex_groups}
    Pb = np.array([tuple(A @ v.co) for v in mesh.data.vertices])
    torso_m = np.zeros(len(Pb), bool)
    armv = np.zeros(len(Pb), bool)
    ARMG = {"mixamorig:LeftArm", "mixamorig:RightArm", "mixamorig:LeftForeArm",
            "mixamorig:RightForeArm", "mixamorig:LeftHand", "mixamorig:RightHand"}
    for v in mesh.data.vertices:
        if v.groups:
            nm = gidx.get(max(v.groups, key=lambda g: g.weight).group)
            torso_m[v.index] = nm in B.SHIRT_BODY
            armv[v.index] = nm in ARMG

    arm_head = Bn["mixamorig:LeftArm"].head_local
    hand_head = Bn["mixamorig:LeftHand"].head_local
    c_L = np.array(tuple(arm_head))
    c_R = np.array((-c_L[0], c_L[1], c_L[2]))
    q = Vector(tuple(hand_head - arm_head)).normalized().rotation_difference(
        Vector(tuple(C[0] - C[-1])).normalized())
    n_L = np.array(tuple(q.axis))
    n_R = np.array((n_L[0], -n_L[1], -n_L[2]))       # mirror of an axial vector
    theta = float(q.angle)
    deform = {b.name for b in Bn if b.use_deform}
    chain_L = {b.name for b in [Bn["mixamorig:LeftArm"]]
               + list(Bn["mixamorig:LeftArm"].children_recursive)}
    chain_R = {b.name for b in [Bn["mixamorig:RightArm"]]
               + list(Bn["mixamorig:RightArm"].children_recursive)}
    gnames = [g.name for g in mesh.vertex_groups]
    Wb = np.zeros((len(Pb), len(gnames)))
    for v in mesh.data.vertices:
        for g in v.groups:
            Wb[v.index, g.group] = g.weight
    isdef = np.array([n in deform for n in gnames], float)
    tot_b = np.maximum((Wb * isdef).sum(1), 1e-9)
    aL_b = (Wb * np.array([n in chain_L for n in gnames], float)).sum(1) / tot_b
    aR_b = (Wb * np.array([n in chain_R for n in gnames], float)).sum(1) / tot_b
    PbD = rotate_about(Pb, c_L, n_L, dqs_angle(aL_b, theta))
    PbD = rotate_about(PbD, c_R, n_R, dqs_angle(aR_b, theta))
    log(f"fitting pose: arms {math.degrees(theta):.0f} deg down from the T-pose, "
        f"to the sleeves' own hang")

    def profile(pts, zs, lo, hi, nbin=26, core_=None):
        zc = np.linspace(lo, hi, nbin)
        hw, yf, yb = np.zeros(nbin), np.zeros(nbin), np.zeros(nbin)
        st = (hi - lo) / (nbin - 1) * 1.6
        for i, z in enumerate(zc):
            m = np.abs(zs - z) < st
            if core_ is not None:
                m = m & core_
            if m.sum() < 4:
                hw[i] = yf[i] = yb[i] = np.nan
                continue
            hw[i] = np.percentile(np.abs(pts[m, 0]), 92)
            yf[i] = np.percentile(pts[m, 1], 4)
            yb[i] = np.percentile(pts[m, 1], 96)
        for a in (hw, yf, yb):
            ok = ~np.isnan(a)
            a[~ok] = np.interp(zc[~ok], zc[ok], a[ok])
        return zc, hw, yf, yb

    # --- torso: sized to the body's cross-section with EASE to spare
    bz, bhw, byf, byb = profile(Pb, Pb[:, 2], B.SHIRT_HEM_Z - 1.0, B.SHIRT_TOP_Z,
                                nbin=32, core_=torso_m)
    dz, dhw, dyf, dyb = profile(Pd, zd, hem_d, z_sh_d, core_=core)
    z_new = np.interp(zd, [hem_d, z_sh_d, top_d],
                      [B.SHIRT_HEM_Z, shoulder_top + 0.8, B.SHIRT_TOP_Z])
    zc_ = np.clip(z_new, bz[0], bz[-1])
    b_hw = np.interp(zc_, bz, bhw)
    sxb = EASE * b_hw / np.maximum(np.interp(zd, dz, dhw), 1e-6)
    bf, bb = np.interp(zc_, bz, byf), np.interp(zc_, bz, byb)
    bc = 0.5 * (bf + bb)
    bf, bb = bc + (bf - bc) * EASE, bc + (bb - bc) * EASE
    df, db = np.interp(zd, dz, dyf), np.interp(zd, dz, dyb)
    ty = np.clip((yd - df) / np.maximum(db - df, 1e-6), -0.35, 1.35)
    pos_body = np.stack([sgn * np.minimum(mx * sxb, b_hw * EASE * 1.2),
                         bf + ty * (bb - bf), z_new], axis=1)

    # --- sleeves: laid along the arm (tube map, as build_shirt), then swung
    #     down with it into the fitting pose
    sv = np.clip(s, 0.0, s_max)
    cen = np.stack([np.interp(sv, s_bins, C[:, k]) for k in range(3)], axis=1)
    dC = np.stack([np.gradient(C[:, k], s_bins) for k in range(3)], axis=1)
    dtop = dC[-1] / max(np.linalg.norm(dC[-1]), 1e-9)
    cen = cen + dtop[None, :] * np.clip(s - s_max, 0.0, -B.SHIRT_T_MIN * s_max)[:, None]
    Ts = -np.stack([np.interp(sv, s_bins, dC[:, k]) for k in range(3)], axis=1)
    Ts, Fs, Ss = B._frame(Ts)
    rel = np.stack([mx, yd, zd], axis=1) - cen
    rel = rel - Ts * np.sum(rel * Ts, axis=1, keepdims=True)
    ra, rb = np.sum(rel * Fs, axis=1), np.sum(rel * Ss, axis=1)
    r_src = np.hypot(ra, rb)
    seam_x = float(np.interp(shoulder_b, bz, bhw)) * B.SHIRT_LOOSE * 0.90
    apx, apy, apz = np.abs(Pb[armv, 0]), Pb[armv, 1], Pb[armv, 2]
    ax_xs = np.linspace(seam_x, B.SHIRT_SLEEVE_END + 2.0, 18)
    ax_cy, ax_cz = np.full(18, np.nan), np.full(18, np.nan)
    for i, px in enumerate(ax_xs):
        m = np.abs(apx - px) < 1.6
        if m.sum() > 6:
            ax_cy[i] = 0.5 * (np.percentile(apy[m], 4) + np.percentile(apy[m], 96))
            ax_cz[i] = 0.5 * (np.percentile(apz[m], 4) + np.percentile(apz[m], 96))
    for a in (ax_cy, ax_cz):
        ok = ~np.isnan(a)
        a[~ok] = np.interp(ax_xs[~ok], ax_xs[ok], a[ok])
    X = seam_x + (B.SHIRT_SLEEVE_END - seam_x) * t
    y_ax, z_ax = np.interp(X, ax_xs, ax_cy), np.interp(X, ax_xs, ax_cz)
    dX = 1e-3 * (B.SHIRT_SLEEVE_END - seam_x)
    Tt = np.stack([np.full_like(X, dX), np.interp(X + dX, ax_xs, ax_cy) - y_ax,
                   np.interp(X + dX, ax_xs, ax_cz) - z_ax], axis=1)
    Tt, Ft, St = B._frame(Tt)
    prof_x = np.linspace(seam_x, B.SHIRT_SLEEVE_END, 16)
    prof_r = np.full(16, 4.0)
    for i, px in enumerate(prof_x):
        m = np.abs(apx - px) < 2.4
        if m.sum() > 4:
            prof_r[i] = float(np.percentile(np.hypot(apy[m] - np.interp(px, ax_xs, ax_cy),
                                                     apz[m] - np.interp(px, ax_xs, ax_cz)), 99))
    sel = sleeve_g & (np.abs(t - 0.18) < 0.06)
    r_ref = float(np.median(r_src[sel]))
    k_glob = float(np.interp(seam_x + (B.SHIRT_SLEEVE_END - seam_x) * 0.18,
                             prof_x, prof_r)) * SLEEVE_EASE / max(r_ref, 1e-9)
    t_bins = np.linspace(0.0, 1.0, 26)
    ring = np.array([np.median(r_src[(w_arm > 0.5) & (np.abs(t - tb) < 0.048)])
                     if ((w_arm > 0.5) & (np.abs(t - tb) < 0.048)).sum() > 8 else np.nan
                     for tb in t_bins])
    ok = ~np.isnan(ring)
    ring[~ok] = np.interp(t_bins[~ok], t_bins[ok], ring[ok])
    floor_at = np.interp(seam_x + (B.SHIRT_SLEEVE_END - seam_x) * t_bins,
                         prof_x, prof_r) * SLEEVE_CLEAR
    k_st = np.clip(floor_at / np.maximum(ring * k_glob, 1e-9), 1.0, 2.2)
    offs = (ra[:, None] * Ft + rb[:, None] * St) * (k_glob * np.interp(t, t_bins, k_st))[:, None]
    rn = np.linalg.norm(offs, axis=1)
    offs *= np.minimum(1.0, B.SHIRT_SLEEVE_MAXR / np.maximum(rn, 1e-9))[:, None]
    pos_arm = rotate_about(np.stack([X, y_ax, z_ax], axis=1) + offs, c_L, n_L, theta)
    pos_arm[:, 0] *= sgn

    gap0 = np.linalg.norm(pos_arm - pos_body, axis=1)
    seam = (w_arm > 0.2) & (w_arm < 0.8)
    log(f"placement: sleeve and torso maps disagree by {np.median(gap0[seam]):.1f} "
        f"median / {np.percentile(gap0[seam], 95):.1f} p95 units across the armhole")
    gv = [Vector(v) for v in pos_body + (pos_arm - pos_body) * w_arm[:, None]]
    gob.name = gob.data.name = OUT_NAME
    for c in list(gob.users_collection):
        c.objects.unlink(gob)
    sc.collection.objects.link(gob)
    gob.matrix_world = mesh.matrix_world.copy()
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    gv = B.relax_weighted(gv, gob, 4.0 * w_arm * (1.0 - w_arm), iters=18, label=" (armhole)")
    gob.data.vertices.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    gob.data.update()
    for nm_, arr_ in (("shirt_w_arm", w_arm), ("shirt_t", t)):
        gob.data.attributes.new(nm_, 'FLOAT', 'POINT').data.foreach_set(
            "value", np.asarray(arr_, np.float32))

    # --- open the seals against the arms-down body
    mesh.data.calc_loop_triangles()
    tris_all = np.array([tuple(t_.vertices) for t_ in mesh.data.loop_triangles], np.int64)
    bvh_D = BVHTree.FromPolygons([tuple(p) for p in PbD], [tuple(t_) for t_ in tris_all],
                                 all_triangles=True)
    # End the sleeve AT the wrist, a little shorter than the procedural fit: past
    # it the Tripo cuff is double-walled, and the loose inner wall pressed
    # against the hand is what the solver slowly flings away.
    trim_v = (w_arm > 0.5) & (X > abs(hand_head.x) + CUFF_PAST)
    if B.cut_openings(gob, gv, bvh_D, B.SHIRT_CUT_DEPTH, trim_v, w_arm < 0.05,
                      " (clothsim)") is None:
        gv = [A @ v.co for v in gob.data.vertices]

    def attr(nm_):
        a_ = np.empty(len(gob.data.vertices), np.float32)
        gob.data.attributes[nm_].data.foreach_get("value", a_)
        return a_.astype(np.float64)
    w_arm, t = attr("shirt_w_arm"), attr("shirt_t")

    # The solver cannot recover from starting inside the body, so the start is
    # lifted clear - but its REST lengths come from the shape before the lift
    # (a shape key), so the lift does not get baked into the garment.
    gob.shape_key_add(name="Rest", from_mix=False)
    gv = lift_clear(gv, gob, bvh_D, START_OFF, label=" (start)")
    # the stragglers the smooth lift could not reach (deep in the armpit crease)
    # get a plain push - few enough that welding is not a risk
    gv = B.push_outside(gv, bvh_D, START_OFF * 0.8, " (start, stragglers)")
    start = gob.shape_key_add(name="Start", from_mix=False)
    start.data.foreach_set("co", [c for v in gv for c in (Ainv @ v)])
    start.value = 1.0
    gob.data.update()
    clock["size and place"] = time.time() - t0

    # ================================================= 2. drape
    t0 = time.time()
    ad = arm.animation_data
    saved_action = ad.action if ad else None
    saved_slot = getattr(ad, "action_slot", None) if ad else None
    if ad:
        ad.action = None
    set_arms_pose(arm, {"mixamorig:LeftArm": (c_L, np.array(Matrix.Rotation(theta, 3, Vector(tuple(n_L))))),
                        "mixamorig:RightArm": (c_R, np.array(Matrix.Rotation(theta, 3, Vector(tuple(n_R)))))})
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    me_ = ev.to_mesh()
    PbE = np.array([tuple(A @ v.co) for v in me_.vertices])
    ev.to_mesh_clear()
    log(f"fitting pose on the rig matches the analytic one to "
        f"{np.abs(PbE - PbD).max():.3f} units (max)")

    for nm in ("Hair", "Hair_Cap", "Dress", "Bralette", "Shirt"):
        o = bpy.data.objects.get(nm)
        if o is not None:
            o.hide_viewport = o.hide_render = True
    coll = mesh.modifiers.new("Drape_Collision", 'COLLISION')
    mesh.collision.thickness_outer = 0.001
    mesh.collision.thickness_inner = 0.002
    mesh.collision.cloth_friction = 1.0
    cloth = gob.modifiers.new("Drape", 'CLOTH')
    cs = cloth.settings
    cs.quality = SIM_QUALITY
    cs.mass = MASS
    cs.air_damping = 2.0
    cs.tension_stiffness = cs.compression_stiffness = 20.0
    cs.shear_stiffness = 12.0
    cs.bending_stiffness = BENDING
    cs.rest_shape_key = gob.data.shape_keys.key_blocks["Rest"]
    cc = cloth.collision_settings
    cc.use_collision = True
    cc.distance_min = 0.003
    cc.collision_quality = 4
    cc.impulse_clamp = 0.02
    # the collar, placket and pocket flaps are several layers of the same
    # surface; without self-collision they sink through each other and the
    # collar reads as torn
    cc.use_self_collision = SELF_COLLISION
    cc.self_distance_min = 0.0015
    cc.self_impulse_clamp = 0.02
    log(f"drape: gravity {'on' if sc.use_gravity else 'OFF'}, "
        f"{len(gob.data.vertices)} cloth verts, quality {SIM_QUALITY}")
    cloth.point_cache.frame_start = 1
    cloth.point_cache.frame_end = SIM_FRAMES
    saved_gravity = sc.gravity.copy()
    # the rig lies on its back at rest; "down" for the drape is the body's down
    sc.gravity = (arm.matrix_world.to_3x3().normalized() @ Vector((0, 0, -1))) * 9.81
    saved_range = (sc.frame_start, sc.frame_end)
    sc.frame_start, sc.frame_end = 1, SIM_FRAMES

    def cloth_now():
        dg_ = bpy.context.evaluated_depsgraph_get()
        ev_ = gob.evaluated_get(dg_)
        m_ = ev_.to_mesh()
        out_ = np.array([tuple(A @ v.co) for v in m_.vertices])
        ev_.to_mesh_clear()
        return out_

    prev = None
    first = None
    for f in range(1, SIM_FRAMES + 1):
        sc.frame_set(f)
        if f == 1 or f % 10 == 0 or f == SIM_FRAMES:
            cur = cloth_now()
            if first is None:
                first = cur
            if prev is not None:
                mv = np.linalg.norm(cur - prev, axis=1)
                tot = np.linalg.norm(cur - first, axis=1)
                log(f"drape f{f}: last step moved {np.median(mv):.3f} median / "
                    f"{mv.max():.2f} max; since start {np.median(tot):.2f} median, "
                    f"{int((tot > 30).sum())} verts blown away ({time.time() - t0:.0f}s)")
            prev = cur
    draped = prev
    blown = np.linalg.norm(draped - first, axis=1) > 30
    if blown.any():
        log(f"!! {int(blown.sum())} blown verts: w_arm {np.round(w_arm[blown][:8], 2)}, "
            f"t {np.round(t[blown][:8], 2)}, started at "
            f"{np.round(first[blown][:4], 1).tolist()}")
    gob.modifiers.remove(cloth)
    gob.shape_key_clear()              # the drape result becomes the mesh itself
    mesh.modifiers.remove(coll)
    sc.gravity = saved_gravity
    sc.frame_start, sc.frame_end = saved_range
    clock["drape"] = time.time() - t0

    # ================================================= 3. skin
    t0 = time.time()
    P = draped
    # Sample each part of the shirt from the matching part of the body: torso
    # cloth from torso skin, sleeve cloth from arm skin. Sampling everything
    # from the nearest skin and stripping the wrong bones afterwards leaves
    # whole patches with nothing (the back of the armpit is nearest the ARM),
    # and an unweighted vertex stays behind in rest space when the rig moves -
    # a 70-unit spike.
    dom = np.array([gidx.get(max(v.groups, key=lambda g: g.weight).group, "")
                    if v.groups else "" for v in mesh.data.vertices])
    GLUTES = {"jig_glute.L", "jig_glute.R"}
    SHOULDERS = {"mixamorig:LeftShoulder", "mixamorig:RightShoulder"}
    on_torso = np.array([n in B.BRA_TORSO or n in GLUTES for n in dom])
    on_arm = np.array([n in ARMG or n in SHOULDERS for n in dom])

    def sub_bvh(keep):
        sel_ = [i for i, tri in enumerate(tris_all) if keep[tri].sum() >= 2]
        return BVHTree.FromPolygons([tuple(p) for p in PbD],
                                    [tuple(tris_all[i]) for i in sel_],
                                    all_triangles=True), tris_all[sel_]

    is_sleeve = w_arm > 0.5
    free = is_sleeve & (t > 0.22)
    W = np.zeros((len(P), len(gnames)))
    for mask, (bvh_, tris_) in ((~is_sleeve, sub_bvh(on_torso)),
                                (free, sub_bvh(on_arm)),
                                (is_sleeve & ~free, (bvh_D, tris_all))):
        idx = np.nonzero(mask)[0]
        W[idx], _d = barycentric_weights(bvh_, tris_, PbD, Wb, P[idx])
    W *= isdef[None, :]
    for side in ("Left", "Right"):
        fa = gnames.index(f"mixamorig:{side}ForeArm")
        for gi, nm_ in enumerate(gnames):
            if nm_.startswith(f"mixamorig:{side}Hand"):
                W[:, fa] += W[:, gi]         # the hand carries the pronation
                W[:, gi] = 0.0
    ARMSET = {"mixamorig:LeftShoulder", "mixamorig:RightShoulder", "mixamorig:LeftArm",
              "mixamorig:RightArm", "mixamorig:LeftForeArm", "mixamorig:RightForeArm"}
    ok_tor = np.array([n in B.BRA_TORSO or n in GLUTES for n in gnames])
    ok_cap = np.array([n in B.BRA_TORSO or n in GLUTES or n in ARMSET for n in gnames])
    ok_slv = np.array([n in ARMSET for n in gnames])
    allow = np.where(free[:, None], ok_slv[None, :],
                     np.where(is_sleeve[:, None], ok_cap[None, :], ok_tor[None, :]))
    W *= allow
    nv = len(P)
    ed2 = np.empty(len(gob.data.edges) * 2, np.int32)
    gob.data.edges.foreach_get("vertices", ed2)
    ed2 = ed2.reshape(-1, 2).astype(np.int64)
    e0, e1 = ed2[:, 0], ed2[:, 1]
    n_empty = int((W.sum(1) <= 1e-6).sum())
    for _ in range(200):                    # verts left with nothing: take the neighbours'
        empty = W.sum(1) <= 1e-6
        if not empty.any():
            break
        W = np.where(empty[:, None], B._neighbour_sum(W, e0, e1, nv) * allow, W)
    for _ in range(6):
        W = W + 0.5 * (B._neighbour_sum(W, e0, e1, nv) - W)
    # at most MAX_INFLUENCES bones per vertex, renormalised
    if W.shape[1] > MAX_INFLUENCES:
        cut = np.partition(W, -MAX_INFLUENCES, axis=1)[:, -MAX_INFLUENCES][:, None]
        W = np.where(W >= cut, W, 0.0)
    W[W < 0.01] = 0.0
    still = W.sum(1) <= 1e-6
    if still.any():                         # never leave a vertex unskinned
        W[still, gnames.index("mixamorig:Spine2")] = 1.0
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    log(f"skin: {n_empty} verts sampled nothing usable, {int(still.sum())} pinned to "
        f"Spine2 as a last resort; {(W > 0).sum(1).max()} bones per vertex max, "
        f"{(W > 0).sum(1).mean():.1f} mean")

    # ================================================= 4. un-pose and bind
    aL = (W * np.array([n in chain_L for n in gnames], float)).sum(1)
    aR = (W * np.array([n in chain_R for n in gnames], float)).sum(1)
    Prest = rotate_about(P, c_L, n_L, -dqs_angle(aL, theta))
    Prest = rotate_about(Prest, c_R, n_R, -dqs_angle(aR, theta))
    gob.data.vertices.foreach_set("co", [c for p in Prest for c in (Ainv @ Vector(p))])
    gob.data.update()
    for gi in np.nonzero(W.any(0))[0]:
        vg = gob.vertex_groups.new(name=gnames[int(gi)])
        for i in np.nonzero(W[:, gi])[0]:
            vg.add([int(i)], float(W[i, gi]), 'REPLACE')

    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    if ad:
        ad.action = saved_action
        if saved_slot is not None and hasattr(ad, "action_slot"):
            ad.action_slot = saved_slot
    md = gob.modifiers.new("Armature", 'ARMATURE')
    md.object = arm
    md.use_deform_preserve_volume = True
    gob.parent = arm
    gob.matrix_parent_inverse = arm.matrix_world.inverted() @ mesh.matrix_world.copy()
    gob.matrix_world = mesh.matrix_world.copy()
    for m in gob.data.materials:
        if m and m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == 'TEX_IMAGE' and nd.image:
                    nd.image.pack()
                if nd.type == 'BSDF_PRINCIPLED':
                    if "Metallic" in nd.inputs:
                        for l in list(nd.inputs["Metallic"].links):
                            m.node_tree.links.remove(l)
                        nd.inputs["Metallic"].default_value = 0.0
                    for k, v in (("Specular IOR Level", 0.22), ("Sheen Weight", 0.35),
                                 ("Sheen Roughness", 0.5)):
                        if k in nd.inputs and not nd.inputs[k].is_linked:
                            nd.inputs[k].default_value = v
            m.use_backface_culling = False
    gob.data.polygons.foreach_set("use_smooth", [True] * len(gob.data.polygons))
    gob.data.update()

    # the comparison file shows this shirt; the procedural one stays in, hidden
    for nm in ("Hair", "Hair_Cap"):
        o = bpy.data.objects.get(nm)
        if o is not None:
            o.hide_viewport = o.hide_render = False
    for nm in ("Shirt", "Dress", "Bralette"):
        o = bpy.data.objects.get(nm)
        if o is not None:
            o.hide_viewport = o.hide_render = True
    sc.frame_set(B.F_START)
    clock["skin and bind"] = time.time() - t0
    clock["total"] = time.time() - t_all
    log("timing: " + ", ".join(f"{k} {v:.0f}s" for k, v in clock.items()))
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    log("saved", out_path)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
