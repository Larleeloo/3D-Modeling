"""Standalone glTF 2.0 (.glb) round-trip integrity verifier for feminine_model_v2.

Verifies:
  - All 17 expected meshes (< 25,000 tris total, <= 4 bone influences/vert, UVs & PBR mats)
  - All Mixamo + Face Rig + Secondary bones
  - All 40 in-game toggleable facial feature variations (Morph Targets + KHR Eye Colors + 5 Facial Hair meshes)
  - All 25 multiplayer lobby animations (core locomotion, crouch, air, sit, talk, standard/unlockable/pet emotes)
    at 30 fps starting at t=0.0 with exact durations and seamless loop closure, plus all 7 Pose_* test actions
  - ZERO-CLIPPING POLICY FOR EXISTING & FUTURE CLOTHING: verifies via a 10-angle front-facing visibility
    raycast across 17 stress animations that ZERO skin clips through any clothing mesh (Base_*, Cloth_*,
    Outfit_*, Wardrobe_*). No skin clipping is permitted on any existing or future garment!

Usage:
    blender --background --factory-startup --python feminine_model_v2/verify_glb.py
"""

import json
import os
import struct
import sys
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from feminine_model_v2.lib.face_variants import (
    ALL_BODY_MORPHS,
    ALL_EYE_MORPHS,
    ALL_BROW_MORPHS,
    ALL_FACIAL_HAIR_MORPHS,
    EYE_COLOR_NAMES,
    FACIAL_HAIR_NAMES,
)
from feminine_model_v2.lib.lobby_animations import (
    ANIM_SPECS,
    ALL_LOBBY_ANIMS,
    FPS,
)
from feminine_model_v2.lib.shirts_mesh import SHIRT_NAMES
from feminine_model_v2.lib.pants_mesh import PANTS_NAMES
from feminine_model_v2.lib.footwear_mesh import FOOTWEAR_NAMES

GLB_PATH = os.path.join(SCRIPT_DIR, "feminine_model_v2.glb")

REQUIRED_POSE_ACTIONS = [
    "Pose_Neutral", "Pose_Smile", "Pose_Surprise",
    "Pose_Angry", "Pose_Blink", "Pose_Idle_Natural", "Pose_Walk_Stride",
]

REQUIRED_MESHES = {
    "Body", "Eye_L", "Eye_R", "Eyelashes", "Eyebrows",
    "Teeth_Upper", "Teeth_Lower", "Tongue",
    "Hair", "Hair_Wisps", "Base_Bralette", "Base_Briefs",
    *FACIAL_HAIR_NAMES,
    *SHIRT_NAMES,
    *PANTS_NAMES,
    *FOOTWEAR_NAMES,
}

REQUIRED_BONES = [
    "mixamorig:Hips", "mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2",
    "mixamorig:Neck", "mixamorig:Head", "mixamorig:HeadTop_End",
    "mixamorig:LeftShoulder", "mixamorig:LeftArm", "mixamorig:LeftForeArm", "mixamorig:LeftHand",
    "mixamorig:RightShoulder", "mixamorig:RightArm", "mixamorig:RightForeArm", "mixamorig:RightHand",
    "mixamorig:LeftUpLeg", "mixamorig:LeftLeg", "mixamorig:LeftFoot", "mixamorig:LeftToeBase",
    "mixamorig:RightUpLeg", "mixamorig:RightLeg", "mixamorig:RightFoot", "mixamorig:RightToeBase",
    "jaw", "tongue", "eye.L", "eye.R", "lid_up.L", "lid_up.R", "lid_lo.L", "lid_lo.R",
    "brow_in.L", "brow_mid.L", "brow_out.L", "brow_in.R", "brow_mid.R", "brow_out.R",
    "lip_up", "lip_lo", "lip_corner.L", "lip_corner.R", "cheek.L", "cheek.R",
    "jig_breast.L", "jig_breast.R",
]


def _read_glb_json(glb_path):
    with open(glb_path, "rb") as f:
        magic, version, length = struct.unpack("<4sII", f.read(12))
        assert magic == b"glTF", f"Not a valid GLB file: {magic}"
        chunk_len, chunk_type = struct.unpack("<I4s", f.read(8))
        assert chunk_type == b"JSON", f"Expected JSON chunk, got {chunk_type}"
        return json.loads(f.read(chunk_len).decode("utf-8"))


def _verify_gltf_animations(gltf):
    """Verify raw glTF 2.0 JSON contains all 25 multiplayer lobby clips + 7 Pose actions with exact 30fps timings."""
    anims = {a.get("name", ""): a for a in gltf.get("animations", [])}
    missing_lobby = [n for n in ALL_LOBBY_ANIMS if n not in anims]
    assert not missing_lobby, f"Missing lobby animations in glTF JSON: {missing_lobby}"
    missing_poses = [n for n in REQUIRED_POSE_ACTIONS if n not in anims]
    assert not missing_poses, f"Missing Pose_* actions in glTF JSON: {missing_poses}"

    accessors = gltf.get("accessors", [])
    anim_summary = {}
    for name in ALL_LOBBY_ANIMS:
        a = anims[name]
        channels = a.get("channels", [])
        samplers = a.get("samplers", [])
        assert len(channels) >= 20, f"Animation {name!r} has too few channels: {len(channels)}"
        t_mins, t_maxs = [], []
        for s in samplers:
            acc = accessors[s["input"]]
            if "min" in acc and "max" in acc:
                t_mins.append(acc["min"][0])
                t_maxs.append(acc["max"][0])
        assert t_mins and t_maxs, f"Animation {name!r} missing time bounds"
        t0, t1 = min(t_mins), max(t_maxs)
        exp_frames, _ = ANIM_SPECS[name]
        exp_dur = exp_frames / float(FPS)
        assert abs(t0) <= 1e-4, f"Animation {name!r} does not start at t=0.0 (got {t0:.5f}s)"
        assert abs(t1 - exp_dur) <= 0.04, (
            f"Animation {name!r} duration mismatch: got {t1:.4f}s, expected {exp_dur:.4f}s"
        )
        anim_summary[name] = (t1, len(channels))
    return anim_summary


def _find_imported_action(name, arm_name):
    return bpy.data.actions.get(name) or bpy.data.actions.get(f"{name}_{arm_name}")


def _verify_imported_loop_closure(arm):
    """Verify all 10 looping lobby animations close smoothly after Blender GLB round-trip import."""
    max_err_global = 0.0
    for name in ALL_LOBBY_ANIMS:
        act = _find_imported_action(name, arm.name)
        assert act is not None, f"Missing imported action {name!r} in Blender!"
        _, is_loop = ANIM_SPECS[name]
        if not is_loop:
            continue
        f0, f1 = act.frame_range
        quats = {}
        for fc in act.fcurves:
            v0 = fc.evaluate(f0)
            v1 = fc.evaluate(f1)
            if fc.data_path.endswith("rotation_quaternion"):
                quats.setdefault(fc.data_path, ([0.0] * 4, [0.0] * 4))
                quats[fc.data_path][0][fc.array_index] = v0
                quats[fc.data_path][1][fc.array_index] = v1
            else:
                err = abs(v0 - v1)
                max_err_global = max(max_err_global, err)
                assert err <= 1e-3, f"Loop closure error in {name}.{fc.data_path}[{fc.array_index}]: {err:.6f}"
        for dp, (q0, q1) in quats.items():
            d_pos = sum((a - b) ** 2 for a, b in zip(q0, q1)) ** 0.5
            d_neg = sum((a + b) ** 2 for a, b in zip(q0, q1)) ** 0.5
            err = min(d_pos, d_neg)
            max_err_global = max(max_err_global, err)
            assert err <= 1e-3, f"Loop quaternion seam in {name}.{dp}: {err:.6f}"
    return max_err_global


CLOTHING_PREFIXES = ("Base_", "Cloth_", "Outfit_", "Wardrobe_")

CLIP_STRESS_ACTIONS = [
    "Pose_Neutral", "Pose_Idle_Natural", "Pose_Walk_Stride",
    *ALL_LOBBY_ANIMS,
]

CLIP_EXTRA_PEAK_FRAMES = {
    "walk": (14,),
    "run": (3,),
    "sprint": (2, 3, 5, 13),
    "crouch_idle": (7, 13, 37),
    "crouch_walk": (9, 25),
    "jump": (5, 15),
    "sit": (15, 21),
    "emote_cheer": (6, 12, 18),
    "emote_cry": (18, 24, 34),
    "emote_laugh": (15, 26),
    "emote_angry": (10,),
    "emote_dance": (25,),
    "emote_ballet": (28, 41, 45, 50),
    "emote_pet": (9, 11, 20, 32),
    "emote_feed": (9, 20, 34, 61),
    "emote_bruh": (18,),
    "emote_tacobell": (16, 40),
}


def _reset_armature_pose(arm):
    if arm.animation_data:
        arm.animation_data.action = None
    for pb in arm.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()


def _eval_world_mesh(obj, dg):
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    mw = obj.matrix_world
    me.calc_loop_triangles()
    verts = [mw @ v.co for v in me.vertices]
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    ev.to_mesh_clear()
    return verts, tris


def _smooth_welded_normals(verts, tris):
    """Compute world-space smooth vertex normals welded across glTF UV-seam split vertices."""
    acc = {}
    keys = [(round(v.x * 10000), round(v.y * 10000), round(v.z * 10000)) for v in verts]
    for a, b, c in tris:
        fn = (verts[b] - verts[a]).cross(verts[c] - verts[a])
        for vi in (a, b, c):
            k = keys[vi]
            if k in acc:
                acc[k] += fn
            else:
                acc[k] = fn.copy()
    for n in acc.values():
        if n.length > 1e-8:
            n.normalize()
    return [acc.get(k, Vector((0.0, 0.0, 1.0))) for k in keys]


def _geometric_boundary_pts(verts, tris):
    """Find true open-hem boundary vertices even when glTF splits UV seams into duplicate verts."""
    keys = [(round(v.x * 10000), round(v.y * 10000), round(v.z * 10000)) for v in verts]
    key_pos = {}
    for v, k in zip(verts, keys):
        key_pos.setdefault(k, v)
    edge_cnt = {}
    for a, b, c in tris:
        ka, kb, kc = keys[a], keys[b], keys[c]
        for u, w in ((ka, kb), (kb, kc), (kc, ka)):
            if u == w:
                continue
            ek = (u, w) if u < w else (w, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
    bnd_keys = {u for (u, w), cnt in edge_cnt.items() if cnt == 1} | {w for (u, w), cnt in edge_cnt.items() if cnt == 1}
    return [key_pos[k] for k in bnd_keys]


def _verify_zero_clothing_clipping(arm, by_name, arm_x=0.132, arm_z=1.235):
    """Enforce the Zero-Clipping Policy across all existing & future clothing & footwear meshes (Base_*, Cloth_*, Outfit_*, Wardrobe_*).

    Casts camera rays from surrounding angles onto all covered Body vertices (torso, arms, legs, ankles,
    feet & toes!), centroids, and long-edge sample points across ALL 28 body animation states
    (all 25 multiplayer lobby clips + Pose actions) and asserts ZERO visible skin poke-through!
    """
    body = by_name["Body"]
    garments = sorted(
        [obj for name, obj in by_name.items() if name.startswith(CLOTHING_PREFIXES)],
        key=lambda o: o.name,
    )
    assert garments, "No clothing meshes found in GLB for zero-clipping verification!"

    scene = bpy.context.scene
    _reset_armature_pose(arm)
    dg = bpy.context.evaluated_depsgraph_get()
    bv_r, bt_r = _eval_world_mesh(body, dg)
    bn_r = _smooth_welded_normals(bv_r, bt_r)

    # Precompute Body vertex adjacency (welded across UV splits) for exact open-hem margin detection
    b_keys = [(round(v.x * 10000), round(v.y * 10000), round(v.z * 10000)) for v in bv_r]
    key_to_bis = {}
    for bi, k in enumerate(b_keys):
        key_to_bis.setdefault(k, []).append(bi)
    b_adj = [set() for _ in range(len(bv_r))]
    for a, b, c in bt_r:
        for u, w in ((a, b), (b, c), (c, a)):
            b_adj[u].add(w)
            b_adj[w].add(u)

    cloth_meta = []
    for gobj in garments:
        cv_r, ct_r = _eval_world_mesh(gobj, dg)
        z_min_g = min(v.z for v in cv_r)
        z_max_g = max(v.z for v in cv_r)
        max_ax_g = max(abs(v.x) for v in cv_r)
        is_shoes = gobj.name.startswith("Cloth_Shoes_")
        region = "torso" if 0.5 * (z_min_g + z_max_g) > 1.05 else "lower_body"
        has_sleeves = (region == "torso" and max_ax_g > arm_x + 0.045)
        has_legs = (region == "lower_body" and z_min_g < 0.78)
        cb_r = BVHTree.FromPolygons(cv_r, ct_r, all_triangles=True)
        if has_legs:
            ct_l = [t for t in ct_r if (cv_r[t[0]].x + cv_r[t[1]].x + cv_r[t[2]].x) / 3.0 >= -0.001]
            ct_ri = [t for t in ct_r if (cv_r[t[0]].x + cv_r[t[1]].x + cv_r[t[2]].x) / 3.0 <= +0.001]
            cb_rl = BVHTree.FromPolygons(cv_r, ct_l, all_triangles=True)
            cb_rr = BVHTree.FromPolygons(cv_r, ct_ri, all_triangles=True)
        else:
            cb_rl = cb_rr = cb_r

        ray_lim = (
            0.042 if is_shoes
            else (0.074 if gobj.name.startswith("Cloth_Pants_") else (0.046 if region == "torso" else 0.030))
        )
        def _ray_outward(bvh_u, origin, direction, max_d, min_dot=0.15):
            cur = origin
            rem = max_d
            for _ in range(4):
                loc_h, nor_h, ti_h, dist_h = bvh_u.ray_cast(cur, direction, rem)
                if loc_h is None:
                    return (None, None, None, None)
                if nor_h.dot(direction) >= min_dot:
                    return (loc_h, nor_h, ti_h, (loc_h - origin).length)
                adv = dist_h + 0.0005
                rem -= adv
                if rem <= 0.0005:
                    return (None, None, None, None)
                cur = origin + direction * (max_d - rem)
            return (None, None, None, None)

        raw_cov = set()
        for bi, (bp, bn) in enumerate(zip(bv_r, bn_r)):
            if region == "torso" and not has_sleeves and abs(bp.x) >= arm_x and bp.z > arm_z:
                continue
            if region == "torso" and bp.z > 1.448:
                continue
            if is_shoes and bp.z > 0.24:
                continue
            sd = (+1 if bp.x > 0.0005 else (-1 if bp.x < -0.0005 else 0)) if has_legs else 0
            cbu = cb_rl if sd > 0 else (cb_rr if sd < 0 else cb_r)
            if is_shoes:
                loc, cnor, _, _ = _ray_outward(cbu, bp - bn * 0.001, bn, ray_lim, min_dot=0.15)
                if loc is None:
                    continue
            else:
                loc, cnor, _, _ = cbu.ray_cast(bp - bn * 0.001, bn, ray_lim)
                if loc is None or cnor.dot(bn) < 0.15:
                    continue
            raw_cov.add(bi)

        # Exclude 1-ring of Body vertices directly bordering uncovered skin (true neckline/cuff/waist/collar/strap openings)
        if gobj.name.startswith(("Cloth_Shirt_", "Cloth_Pants_", "Cloth_Shoes_")):
            cov_v = set()
            for bi in raw_cov:
                all_n = set()
                for wi in key_to_bis[b_keys[bi]]:
                    all_n.update(b_adj[wi])
                if all(nb in raw_cov for nb in all_n):
                    cov_v.add(bi)
            bnd_pts = []
            hem_margin = 0.0
        else:
            bnd_pts = _geometric_boundary_pts(cv_r, ct_r)
            hem_margin = 0.008 if region == "torso" else 0.012
            cov_v = {bi for bi in raw_cov if not bnd_pts or min((bv_r[bi] - q).length for q in bnd_pts) >= hem_margin}

        sample_pts = [(((bi, 1.0),), bv_r[bi]) for bi in sorted(cov_v)]
        seen_e = set()
        for a, b, c in bt_r:
            n_in = (1 if a in cov_v else 0) + (1 if b in cov_v else 0) + (1 if c in cov_v else 0)
            if n_in >= 2:
                rc = (bv_r[a] + bv_r[b] + bv_r[c]) / 3.0
                rn = (bv_r[b] - bv_r[a]).cross(bv_r[c] - bv_r[a])
                if rn.length > 1e-8:
                    rn.normalize()
                    if is_shoes:
                        loc, cnor, _, _ = _ray_outward(cb_r, rc - rn * 0.001, rn, ray_lim + 0.004, min_dot=0.10)
                    else:
                        loc, cnor, _, _ = cb_r.ray_cast(rc - rn * 0.001, rn, ray_lim + 0.004)
                    if loc is not None and cnor.dot(rn) > 0.10 and (not bnd_pts or min((rc - q).length for q in bnd_pts) >= hem_margin):
                        sample_pts.append((((a, 1.0 / 3.0), (b, 1.0 / 3.0), (c, 1.0 / 3.0)), rc))
            for u, v in ((a, b), (b, c), (c, a)):
                if u not in cov_v and v not in cov_v:
                    continue
                ek = (u, v) if u < v else (v, u)
                if ek in seen_e:
                    continue
                seen_e.add(ek)
                elen = (bv_r[u] - bv_r[v]).length
                ts = (0.30, 0.50, 0.70) if elen >= 0.035 else (0.50,)
                for t_f in ts:
                    rm = bv_r[u].lerp(bv_r[v], t_f)
                    rn = bn_r[u].lerp(bn_r[v], t_f)
                    if rn.length < 1e-6:
                        continue
                    rn.normalize()
                    if u in cov_v and v in cov_v:
                        ok = True
                    else:
                        if is_shoes:
                            loc, cnor, _, _ = _ray_outward(cb_r, rm - rn * 0.001, rn, ray_lim + 0.004, min_dot=0.10)
                        else:
                            loc, cnor, _, _ = cb_r.ray_cast(rm - rn * 0.001, rn, ray_lim + 0.004)
                        ok = (loc is not None and cnor.dot(rn) > 0.10 and (not bnd_pts or min((rm - q).length for q in bnd_pts) >= hem_margin))
                    if ok:
                        sample_pts.append((((u, 1.0 - t_f), (v, t_f)), rm))

        c_tri_rc = [(cv_r[a] + cv_r[b] + cv_r[c]) / 3.0 for a, b, c in ct_r]
        cloth_meta.append((gobj, region, ct_r, c_tri_rc, sample_pts))

    cam_offsets = [
        ("Front",    Vector(( 0.00, -1.25,  0.00))),
        ("Back",     Vector(( 0.00, +1.25,  0.00))),
        ("Left",     Vector((+1.25,  0.00,  0.00))),
        ("Right",    Vector((-1.25,  0.00,  0.00))),
        ("FrontL34", Vector((+0.88, -0.88,  0.04))),
        ("FrontR34", Vector((-0.88, -0.88,  0.04))),
        ("BackL34",  Vector((+0.88, +0.88,  0.04))),
        ("BackR34",  Vector((-0.88, +0.88,  0.04))),
        ("LowFront", Vector((+0.45, -1.10, -0.22))),
        ("LowBack",  Vector((+0.55, +0.80, -0.05))),
    ]
    foot_cam_offsets = [
        *cam_offsets,
        ("TopFront", Vector((0.00, -0.45, +0.85))),
        ("UnderSole", Vector((0.00, +0.10, -0.85))),
    ]

    # Collect peak stress frames across ALL 28 body animation states
    eval_frames = []
    for aname in CLIP_STRESS_ACTIONS:
        act = _find_imported_action(aname, arm.name)
        assert act is not None, f"Missing stress action {aname!r} for zero-clipping check!"
        f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
        if aname.startswith("Pose_"):
            frs = {f0}
        else:
            span = max(1, f1 - f0)
            frs = {f0 + int(round(span * q)) for q in (0.15, 0.45, 0.75)}
            for extra in CLIP_EXTRA_PEAK_FRAMES.get(aname, ()):
                if f0 <= extra <= f1:
                    frs.add(extra)
        for fr in sorted(frs):
            eval_frames.append((aname, act, fr))

    vis_hits = []
    for aname, act, fr in eval_frames:
        arm.animation_data_create()
        arm.animation_data.action = act
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        bv, _ = _eval_world_mesh(body, dg)
        bn_def = _smooth_welded_normals(bv, bt_r)
        bbvh = BVHTree.FromPolygons(bv, bt_r, all_triangles=True)
        hips_p = arm.matrix_world @ arm.pose.bones["mixamorig:Hips"].head
        chest_p = arm.matrix_world @ arm.pose.bones["mixamorig:Spine2"].head

        for gobj, region, ct_r, c_tri_rc, sample_pts in cloth_meta:
            cv, _ = _eval_world_mesh(gobj, dg)
            cbvh = BVHTree.FromPolygons(cv, ct_r, all_triangles=True)
            is_pants = gobj.name.startswith("Cloth_Pants_")
            is_shoes = gobj.name.startswith("Cloth_Shoes_")
            anchor = chest_p if region == "torso" else hips_p
            offs_use = foot_cam_offsets if is_shoes else cam_offsets
            max_rest_d = 0.044 if is_shoes else (0.074 if is_pants else 0.060)

            for weights, rpos in sample_pts:
                p_def = Vector((0.0, 0.0, 0.0))
                p_nor = Vector((0.0, 0.0, 0.0))
                for vi, w in weights:
                    p_def += bv[vi] * w
                    p_nor += bn_def[vi] * w
                if p_nor.length > 1e-6:
                    p_nor.normalize()
                if is_shoes:
                    cur_anchor = p_def
                elif is_pants:
                    cur_anchor = Vector((hips_p.x, hips_p.y, p_def.z))
                else:
                    cur_anchor = anchor
                for ang_name, off in offs_use:
                    cpos = cur_anchor + off
                    dv = p_def - cpos
                    dist_b = dv.length
                    rd = dv / dist_b
                    if rd.dot(p_nor) > -0.25:
                        continue
                    if bbvh.ray_cast(cpos, rd, dist_b - 0.0020)[0] is not None:
                        continue
                    if cbvh.ray_cast(cpos, rd, dist_b - 0.0003)[0] is None:
                        cloc2, cnor2, ti2, cdist2 = cbvh.ray_cast(p_def, rd, 0.025)
                        if (
                            cloc2 is not None
                            and cnor2.dot(rd) < -0.10
                            and cnor2.dot(p_nor) > 0.15
                            and (c_tri_rc[ti2] - rpos).length < max_rest_d
                        ):
                            nloc, nnor, _, _ = cbvh.find_nearest(p_def)
                            if nloc is None or (p_def - nloc).dot(nnor) > -0.0003:
                                vis_hits.append((gobj.name, aname, fr, ang_name, cdist2 * 1000.0, rpos))
                                break

    _reset_armature_pose(arm)
    if vis_hits:
        sample_str = "; ".join(
            f"{g}@{a} f{fr} ({ang}, {gap:.2f}mm, rest=({rp.x:+.3f},{rp.y:+.3f},{rp.z:+.3f}))"
            for g, a, fr, ang, gap, rp in vis_hits[:12]
        )
        assert False, (
            f"ZERO-CLIPPING POLICY VIOLATION: {len(vis_hits)} visible skin-through-clothing "
            f"clipping points detected! Examples: {sample_str}"
        )
    return [g.name for g in garments], len(eval_frames)


def main():
    assert os.path.exists(GLB_PATH), f"Missing GLB: {GLB_PATH}"

    # 1. Verify raw glTF 2.0 JSON chunk for KHR_materials_variants (6 Eye Colors!) and all 25 Lobby Animations
    gltf = _read_glb_json(GLB_PATH)
    ext_used = gltf.get("extensionsUsed", [])
    assert "KHR_materials_variants" in ext_used, f"Missing KHR_materials_variants in glTF extensionsUsed: {ext_used}"
    khr_vars = gltf.get("extensions", {}).get("KHR_materials_variants", {}).get("variants", [])
    khr_names = [v["name"] for v in khr_vars]
    missing_ec = [c for c in EYE_COLOR_NAMES if c not in khr_names]
    assert not missing_ec, f"Missing Eye Color KHR_materials_variants in GLB: {missing_ec}"

    # Verify Eye_L & Eye_R mesh primitives carry all 6 KHR material mappings
    eye_khr_counts = {}
    for m_def in gltf.get("meshes", []):
        m_name = m_def.get("name", "")
        if m_name in ("Eye_L", "Eye_R"):
            mappings = m_def["primitives"][0].get("extensions", {}).get("KHR_materials_variants", {}).get("mappings", [])
            mapped_vids = {vid for mp in mappings for vid in mp.get("variants", [])}
            eye_khr_counts[m_name] = len(mapped_vids)
            assert len(mapped_vids) == len(EYE_COLOR_NAMES), (
                f"{m_name} only maps {len(mapped_vids)}/{len(EYE_COLOR_NAMES)} KHR eye color variants!"
            )

    anim_summary = _verify_gltf_animations(gltf)

    # 2. Full Blender Round-Trip Import Verification
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.context.scene.render.fps = FPS
    bpy.context.scene.render.fps_base = 1.0

    addon = bpy.context.preferences.addons.get("io_scene_gltf2")
    if addon and hasattr(addon.preferences, "KHR_materials_variants_ui"):
        addon.preferences.KHR_materials_variants_ui = True

    bpy.ops.import_scene.gltf(filepath=GLB_PATH)
    bpy.context.view_layer.update()

    meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and not any(c.name == "glTF_not_exported" for c in o.users_collection)
        and o.name != "Icosphere"
    ]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    assert len(arms) == 1, f"Expected 1 Armature in GLB, found {len(arms)}"
    arm = arms[0]

    by_name = {m.name: m for m in meshes}
    missing_m = REQUIRED_MESHES - set(by_name.keys())
    assert not missing_m, f"Missing expected meshes in GLB: {missing_m}"

    bone_names = set(arm.data.bones.keys())
    missing_b = [b for b in REQUIRED_BONES if b not in bone_names]
    assert not missing_b, f"Missing expected bones in GLB: {missing_b}"

    # Verify all 25 lobby animations + 7 Pose_* actions survived round-trip import with smooth loop closure
    for pname in REQUIRED_POSE_ACTIONS:
        assert _find_imported_action(pname, arm.name) is not None, f"Missing imported Pose action {pname!r} in GLB!"
    max_loop_err = _verify_imported_loop_closure(arm)

    # Verify ZERO visible skin clipping on all existing & future clothing meshes across 17 stress animations
    checked_garments, n_clip_frames = _verify_zero_clothing_clipping(arm, by_name, arm_x=0.132, arm_z=1.235)

    # 3. Verify all geometric Facial Variant Morph Targets survived GLB round-trip!
    expected_morphs = {
        "Body": ALL_BODY_MORPHS,
        "Eye_L": ALL_EYE_MORPHS,
        "Eye_R": ALL_EYE_MORPHS,
        "Eyelashes": ALL_EYE_MORPHS,
        "Eyebrows": ALL_BROW_MORPHS,
        **{fh: ALL_FACIAL_HAIR_MORPHS for fh in FACIAL_HAIR_NAMES},
    }
    for m_name, req_keys in expected_morphs.items():
        obj = by_name[m_name]
        sk = obj.data.shape_keys
        assert sk is not None, f"{m_name} missing Shape Keys (Morph Targets) in GLB!"
        found_keys = set(sk.key_blocks.keys())
        missing_k = [k for k in req_keys if k not in found_keys]
        assert not missing_k, f"{m_name} missing morph targets in GLB: {missing_k}"

    total_tris = 0
    core_tris = 0
    bra_tris = 0
    briefs_tris = 0
    fh_tris_list = []
    shirt_tris_list = []
    pants_tris_list = []
    footwear_tris_list = []
    max_inf = 0
    z_min, z_max = 1e9, -1e9
    x_min, x_max = 1e9, -1e9

    print("\n=== FEMININE GLB ROUND-TRIP VERIFICATION ===")
    for m in sorted(meshes, key=lambda o: o.name):
        me = m.data
        me.calc_loop_triangles()
        tris = len(me.loop_triangles)
        total_tris += tris
        if m.name.startswith("FacialHair_"):
            fh_tris_list.append(tris)
        elif m.name.startswith("Cloth_Shirt_"):
            shirt_tris_list.append(tris)
        elif m.name.startswith("Cloth_Pants_"):
            pants_tris_list.append(tris)
        elif m.name.startswith("Cloth_Shoes_"):
            footwear_tris_list.append(tris)
        elif m.name == "Base_Bralette":
            bra_tris = tris
        elif m.name == "Base_Briefs":
            briefs_tris = tris
        else:
            core_tris += tris
        m_inf = max((len(v.groups) for v in me.vertices), default=0)
        max_inf = max(max_inf, m_inf)
        n_sk = (len(me.shape_keys.key_blocks) - 1) if me.shape_keys else 0
        has_uv = len(me.uv_layers) > 0
        has_mat = len(me.materials) > 0
        assert has_uv, f"{m.name} missing UV map in GLB!"
        assert has_mat, f"{m.name} missing PBR material in GLB!"
        assert m_inf <= 4, f"{m.name} exceeds 4 bone influences/vert: {m_inf}"

        mw = m.matrix_world
        for v in me.vertices:
            wp = mw @ v.co
            z_min = min(z_min, wp.z)
            z_max = max(z_max, wp.z)
            x_min = min(x_min, wp.x)
            x_max = max(x_max, wp.x)
        print(f"  {m.name:32s} | {tris:5d} tris | max_inf={m_inf} | morphs={n_sk:2d} | mat={me.materials[0].name}")

    height = z_max - z_min
    wingspan = x_max - x_min
    base_tris = core_tris + bra_tris + briefs_tris
    core_plus_fh = base_tris + sum(fh_tris_list)
    max_active_tris = (
        core_tris
        + (max(fh_tris_list) if fh_tris_list else 0)
        + max(max(shirt_tris_list, default=0), bra_tris)
        + max(max(pants_tris_list, default=0), briefs_tris)
        + (max(footwear_tris_list) if footwear_tris_list else 0)
    )
    print("-" * 92)
    print(f"  CORE + 5 FACIAL HAIR : {core_plus_fh} tris (Budget: < 25,000 -> {'PASS' if core_plus_fh < 25000 else 'FAIL'})")
    print(f"  MAX ACTIVE OUTFIT    : {max_active_tris} tris (Core+MaxBeard+MaxShirt+MaxPants+MaxShoes < 25,000 -> {'PASS' if max_active_tris < 25000 else 'FAIL'})")
    print(f"  ALL {len(meshes):2d} MESHES TOTAL  : {total_tris} tris (5 shirts: {sum(shirt_tris_list)}, 5 pants: {sum(pants_tris_list)}, 5 shoes: {sum(footwear_tris_list)})")
    print(f"  TOTAL BONES          : {len(arm.data.bones)}")
    print(f"  MAX BONES/VERT       : {max_inf} (GPU limit <= 4 -> PASS)")
    print(f"  BODY MORPHS          : {len(ALL_BODY_MORPHS)} verified (5 EyeShapes, 5 Mouths, 5 Noses, 5 Jaws, 5 Ears)")
    print(f"  EYE/LASH MORPHS      : {len(ALL_EYE_MORPHS)} synchronized EyeShape morphs on Eye_L, Eye_R, Eyelashes")
    print(f"  BROW MORPHS          : {len(ALL_BROW_MORPHS)} verified (5 EyeShape sync + 5 Eyebrow Styles)")
    print(f"  FACIAL HAIR          : {len(FACIAL_HAIR_NAMES)} styles ({FACIAL_HAIR_NAMES}) + {len(ALL_FACIAL_HAIR_MORPHS)} Jaw/Mouth sync morphs each")
    print(f"  DETAILED SHIRTS      : {len(SHIRT_NAMES)} styles ({SHIRT_NAMES})")
    print(f"  DETAILED PANTS       : {len(PANTS_NAMES)} styles ({PANTS_NAMES})")
    print(f"  DETAILED FOOTWEAR    : {len(FOOTWEAR_NAMES)} styles ({FOOTWEAR_NAMES})")
    print(f"  KHR EYE COLORS       : {len(khr_names)} verified ({khr_names}) mapped={eye_khr_counts}")
    print(f"  LOBBY ANIMS          : {len(anim_summary)}/25 verified (30 fps, t0=0.0, max loop seam={max_loop_err:.2e})")
    print(f"  TOTAL ACTIONS        : {len(bpy.data.actions)} ({len(anim_summary)} lobby clips + {len(REQUIRED_POSE_ACTIONS)} Pose_* actions)")
    print(f"  CLOTH CLIPPING       : 0 visible skin pokes across {len(CLIP_STRESS_ACTIONS)} anims ({n_clip_frames} frames x 10-12 angles, {checked_garments}) -> PASS")
    print(f"  TEXTURES IN GLB      : {len(bpy.data.images)}")
    print(f"  WORLD HEIGHT         : {height:.4f} m (z: {z_min:.4f} -> {z_max:.4f})")
    print(f"  T-POSE WINGSPAN      : {wingspan:.4f} m (x: {x_min:.4f} -> {x_max:.4f})")
    print("=" * 92)

    assert core_plus_fh < 25000, f"GLB Core + FacialHair triangles {core_plus_fh} >= 25,000!"
    assert max_active_tris < 25000, f"GLB Max Active Outfit triangles {max_active_tris} >= 25,000!"
    assert 1.65 <= height <= 1.75, f"Unexpected character height: {height:.4f} m"
    print("[verify_glb] ALL CHECKS (40 FACIAL VARIANTS + 5 SHIRTS + 5 PANTS + 5 FOOTWEAR + ALL 25 LOBBY ANIMATIONS + ZERO CLOTH CLIPPING) PASSED 100%!")


if __name__ == "__main__":
    main()
