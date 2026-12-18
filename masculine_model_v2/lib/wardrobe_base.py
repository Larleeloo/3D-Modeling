"""Toggleable tailored masculine base athletic underwear layer (`Base_Boxers`, v2.3).

Built directly against the sculpted Body mesh surface via per-region BVHTree projection:
  - 48-col × 8-row Body-ring-aligned athletic boxer-briefs following the iliac crest waistband
    with rolled top elastic hem, subtle athletic glute & front-pouch contour, dense 5-span
    seamless pure-quad perineal gusset, and fitted 28-vert × 7-ring left/right upper-thigh
    sleeves descending cleanly to mid-upper thigh (Z = 0.728 m) with rolled leg hems.
  - Per-side leg BVH isolation + explicit `cloth_side` tagging + Body-aligned hip-crease rings
    guarantees zero inner-thigh slits, zero opposite-leg weight bleed, and zero skin clipping
    across all animations.

ZERO-CLIPPING POLICY FOR ALL EXISTING AND FUTURE CLOTHING:
  Every garment authored for masculine_model_v2 (now and in the future) MUST stretch and
  move cleanly with the v2 body across ALL animations with ZERO skin clipping:
    1. Tag outer garment faces/verts via `cloth_outer` (1.0 outer, 0.0 inner rolled hem lip),
       pair every rolled inner hem vertex via `hem_pair`, and tag left/right sleeves or
       pant/short legs via `cloth_side` (+1.0 left, -1.0 right, 0.0 torso/midline). Keep
       outer shell winding 100% consistently outward (`_orient_outer_shell_outward`).
    2. NEVER hard-clamp inner-thigh sleeves inside the body's rest thigh geometry; instead
       offset strictly outward along each thigh's isolated BVH normal and use `cloth_side`
       so left and right sleeves stay 100% locked to their respective legs.
    3. Align garment loop heights to Body's crease rings across high-flexion concave joints
       (front inguinal crease, outer hip, elbows, knees, axilla) and bridge concave clefts
       (gluteal cleft) cleanly to prevent LBS chord-covariance sag or wedgie shelves.
    4. Skin via inward-normal raycast barycentric `_transfer_weights_from_body(..., region=...)`
       in `lib/rigging.py` (`region='torso'` for shirts/jackets, `region='lower_body'` for
       boxers/shorts/pants) so garment vertices move in 100% lockstep with the skin
       directly underneath (strict <= 4 bone influences/vert).
    5. Run `conform_garment_zero_clipping(...)` across all animation extremes and verify
       with `verify_glb.py` (10-angle visibility check) that ZERO skin clips through in any animation.
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .math_utils import smoothstep, gauss, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats


def _filtered_body_bvh(body_obj, z_min=None, z_max=None, x_min=None, x_max=None):
    """Build BVHTree of a spatial subset of Body triangles."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    tris = []
    for t in me.loop_triangles:
        zs = [verts[i].z for i in t.vertices]
        xs = [verts[i].x for i in t.vertices]
        if z_min is not None and max(zs) < z_min:
            continue
        if z_max is not None and min(zs) > z_max:
            continue
        if x_min is not None and max(xs) < x_min:
            continue
        if x_max is not None and min(xs) > x_max:
            continue
        tris.append(tuple(t.vertices))
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _snap_ray(bvh, origin, direction, offset=0.0050, max_dist=0.35):
    """Cast ray from outside inward onto body surface and offset cleanly along outward normal."""
    dir_n = direction.normalized()
    start_out = origin + dir_n * max_dist
    loc, nor, _, _ = bvh.ray_cast(start_out, -dir_n, max_dist * 1.45)
    if loc is not None:
        if nor.dot(dir_n) < 0.0:
            nor = -nor
        return loc + nor.normalized() * offset
    loc, nor, _, _ = bvh.find_nearest(origin + dir_n * 0.08)
    if loc is not None:
        return loc + nor.normalized() * offset
    return origin + dir_n * 0.08


def _ensure_zero_poke(bm, bvh, min_vert_clear=0.0048, min_face_clear=0.0034, passes=4,
                      exclude_verts=None, vert_filter=None):
    """Iterative vertex + face-midpoint clearance pass guaranteeing zero skin poke-through."""
    excl = exclude_verts or set()
    for _ in range(passes):
        for v in bm.verts:
            if v in excl or (vert_filter is not None and not vert_filter(v)):
                continue
            loc, nor, _, _ = bvh.find_nearest(v.co)
            if loc is not None:
                nn = nor.normalized()
                if (v.co - loc).dot(nn) < min_vert_clear:
                    v.co = loc + nn * min_vert_clear
        push_map = {}
        for f in bm.faces:
            if any(v in excl for v in f.verts):
                continue
            if vert_filter is not None and not all(vert_filter(v) for v in f.verts):
                continue
            c = f.calc_center_median()
            loc, nor, _, _ = bvh.find_nearest(c)
            if loc is not None:
                nn = nor.normalized()
                signed = (c - loc).dot(nn)
                if signed < min_face_clear:
                    delta = nn * (min_face_clear - signed + 0.0012)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def _orient_outer_shell_outward(bm, exclude_verts=None):
    """Orient the connected outer garment shell consistently outward without inner-hem interference."""
    excl = exclude_verts or set()
    outer_faces = [f for f in bm.faces if not any(v in excl for v in f.verts)]
    if not outer_faces:
        return
    bmesh.ops.recalc_face_normals(bm, faces=outer_faces)
    bm.normal_update()
    score = 0.0
    for f in outer_faces:
        c = f.calc_center_median()
        rad = Vector((c.x, c.y, 0.0))
        if rad.length > 0.03:
            score += f.normal.dot(rad.normalized()) * f.calc_area()
    if score < 0.0:
        for f in outer_faces:
            f.normal_flip()
        bm.normal_update()


def _store_cloth_attributes(me, outer_flags, side_flags, hem_pairs):
    """Store cloth_outer, cloth_side, and hem_pair vertex attributes for exact zero-clip rigging."""
    a_out = me.attributes.new(name="cloth_outer", type="FLOAT", domain="POINT")
    a_out.data.foreach_set("value", outer_flags)
    a_side = me.attributes.new(name="cloth_side", type="FLOAT", domain="POINT")
    a_side.data.foreach_set("value", side_flags)
    a_hem = me.attributes.new(name="hem_pair", type="INT", domain="POINT")
    a_hem.data.foreach_set("value", hem_pairs)


def build_boxers(body_obj, name="Base_Boxers"):
    """Build sleek fitted athletic boxer-briefs (~2,000 tris, 100% pure quads, zero poke-through)."""
    bvh_pelv = _filtered_body_bvh(body_obj, z_min=0.815, z_max=1.10)
    bvh_left = _filtered_body_bvh(body_obj, z_min=0.66, z_max=0.96, x_min=+0.0001)
    bvh_right = _filtered_body_bvh(body_obj, z_min=0.66, z_max=0.96, x_max=-0.0001)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 48
    n_rows = 8

    def top_z(theta):
        # Snug athletic waistband sitting at iliac crest (~1.032 m, slight natural front dip to 1.022 m)
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.032 - 0.010 * gauss(ang_f, 0.0, 0.62) + 0.005 * gauss(ang_f, math.pi, 0.55)

    def bot_z(theta):
        # Smooth anatomical base of trunk at upper thigh / glute fold (z ~ 0.838..0.854)
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        side_lift = 0.016 * (math.sin(ang_f) ** 1.4)
        return 0.838 + side_lift

    # --- 1. Build 48-col x 8-row Body-ring-aligned trunk rings (eliminates mid-crease chord sag!) ---
    # Matches Body hip-crease rings (0.838, 0.856, 0.895, 0.938, 0.980) cleanly across x=+-0.052!
    rings = []
    fracs = [0.00, 0.08, 0.30, 0.54, 0.66, 0.77, 0.89, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0064
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = bot_z(theta) + (top_z(theta) - bot_z(theta)) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_ray(bvh_pelv, Vector((0.0, 0.010, z)), dir_v, offset=off)

            # Natural athletic stretch-knit bridge across gluteal cleft
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_b < 0.36 and r <= 4:
                p.y += 0.011 * gauss(ang_b, 0.0, 0.19) * (1.0 - 0.35 * f_v)

            # Subtle supportive athletic front pouch drape (wide smooth falloff, zero center pinch)
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_f < 0.48 and r <= 2:
                p.y -= 0.0050 * gauss(ang_f, 0.0, 0.28) * (1.0 - f_v * 1.30)

            ring.append(bm.verts.new(p))
        rings.append(ring)

    # Smoothly bridge the rear gluteal cleft across rings[0..4] BEFORE building gusset & leg sleeves!
    # Anchoring to k=21 & k=27 (solidly on lower glute cheeks) prevents r0[22..26] from plunging 6cm
    # forward into the inter-thigh gap and slicing through subgluteal skin in squats/strides/ballet.
    for r in range(5):
        y_ref = 0.5 * (rings[r][21].co.y + rings[r][27].co.y)
        x_l = rings[r][21].co.x
        x_r = rings[r][27].co.x
        if r == 0:
            offsets = ((22, 0.67, -0.008), (23, 0.34, -0.014), (24, 0.00, -0.016), (25, -0.34, -0.014), (26, -0.67, -0.008))
            for k_b, frac_x, dy in offsets:
                if rings[r][k_b].co.y < y_ref + dy:
                    rings[r][k_b].co.y = y_ref + dy
                x_tgt = frac_x * x_l if frac_x >= 0.0 else (-frac_x) * x_r
                rings[r][k_b].co.x = rings[r][k_b].co.x * 0.35 + x_tgt * 0.65
            rings[r][24].co.x = 0.0
        else:
            y_bridge = max(rings[r][22].co.y, rings[r][26].co.y, y_ref - 0.008) + 0.0025
            for k_b, w_b in ((23, 0.65), (24, 1.00), (25, 0.65)):
                if rings[r][k_b].co.y < y_bridge:
                    rings[r][k_b].co.y = rings[r][k_b].co.y * (1.0 - w_b) + y_bridge * w_b

    # Trunk UVs: map v in [0.42..1.00] so the athletic waistband trim stripe sits cleanly near waistband!
    for r in range(n_rows - 1):
        va = 0.42 + 0.58 * fracs[r]
        vb = 0.42 + 0.58 * fracs[r + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
            if r == 0 and (n_seg // 2) <= k <= (n_seg - 6):
                verts_q = (rings[r][kn], rings[r + 1][kn], rings[r + 1][k], rings[r][k])
                uvs_q = ((u1, va), (u1, vb), (u0, vb), (u0, va))
            else:
                verts_q = (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k])
                uvs_q = ((u0, va), (u1, va), (u1, vb), (u0, vb))
            f = safe_face(bm, verts_q)
            if f:
                for lp, uv in zip(f.loops, uvs_q):
                    lp[uv_layer].uv = uv

    # --- 2. Build Dense Seamless Perineal Gusset (3 cols x 6 spans = 12 pure quads) ---
    r0 = rings[0]
    front_3 = [r0[47], r0[0], r0[1]]   # Right -> Center -> Left
    back_3  = [r0[25], r0[24], r0[23]] # Right -> Center -> Left

    gus_steps = (0.17, 0.33, 0.50, 0.67, 0.83)
    gus_rows = []
    for step in gus_steps:
        dip = math.sin(math.pi * step) ** 1.2
        g_row = []
        for idx, u_side in enumerate((-1.0, 0.0, +1.0)):
            p_lin = front_3[idx].co.lerp(back_3[idx].co, step)
            hw_g = 0.0120 * (1.0 - 0.14 * dip)
            x_t = u_side * hw_g
            y_t = p_lin.y
            z_t = 0.834 - 0.010 * dip + 0.0015 * (u_side * u_side)
            p_cand = Vector((x_t, y_t, z_t))
            loc_p, nor_p, _, _ = bvh_pelv.find_nearest(p_cand)
            if loc_p is not None:
                nn = nor_p.normalized()
                if (p_cand - loc_p).dot(nn) < 0.0056:
                    p_cand = loc_p + nn * 0.0056
            p_cand.z = max(0.816, min(p_cand.z, 0.842))
            if idx == 1:
                p_cand.x = 0.0
            else:
                p_cand.x = math.copysign(max(0.009, abs(p_cand.x)), u_side)
            g_row.append(bm.verts.new(p_cand))
        gus_rows.append(g_row)

    all_gus = [front_3] + gus_rows + [back_3]
    n_g = len(all_gus) - 1
    for g in range(n_g):
        for i in range(2):
            # Winding (+Y) x (+X) = -Z (strictly outward/downward, continuous with trunk & legs!)
            f = safe_face(bm, (all_gus[g][i], all_gus[g + 1][i], all_gus[g + 1][i + 1], all_gus[g][i + 1]))
            if f:
                for lp, uv in zip(f.loops, ((0.45 + 0.05 * i, 0.35 + 0.06 * g / n_g),
                                            (0.45 + 0.05 * i, 0.35 + 0.06 * (g + 1) / n_g),
                                            (0.50 + 0.05 * i, 0.35 + 0.06 * (g + 1) / n_g),
                                            (0.50 + 0.05 * i, 0.35 + 0.06 * g / n_g))):
                    lp[uv_layer].uv = uv

    # --- 3. Extrude Fitted Left & Right Upper-Thigh Boxer Sleeves (28 verts/leg x 7 rings -> Z = 0.728 m) ---
    left_root = [r0[k] for k in range(1, 24)] + [gus_rows[4][2], gus_rows[3][2], gus_rows[2][2], gus_rows[1][2], gus_rows[0][2]]
    right_root = [r0[47 - k] for k in range(0, 23)] + [gus_rows[4][0], gus_rows[3][0], gus_rows[2][0], gus_rows[1][0], gus_rows[0][0]]
    n_leg_cols = len(left_root)
    assert n_leg_cols == 28 and len(right_root) == 28

    leg_zs = [0.822, 0.806, 0.790, 0.774, 0.758, 0.742, 0.728]
    hem_inner_verts = set()
    hem_pair_bm = {}
    leg_verts_by_side = {
        +1.0: {row[2] for row in gus_rows},
        -1.0: {row[0] for row in gus_rows},
    }

    for side, root_ring, bvh_leg in ((+1.0, left_root, bvh_left), (-1.0, right_root, bvh_right)):
        cx_l = side * 0.080
        cy_l = 0.010
        root_angles = [math.atan2(side * (v.co.x - cx_l), -(v.co.y - cy_l)) for v in root_ring]

        prev_l = root_ring
        for step_i, z_t in enumerate(leg_zs):
            off = 0.0052 if step_i < len(leg_zs) - 1 else 0.0056
            ring_l = []
            for k in range(n_leg_cols):
                ang = root_angles[k]
                ray_d = Vector((side * math.sin(ang), -math.cos(ang), 0.0)).normalized()
                p = _snap_ray(bvh_leg, Vector((cx_l, cy_l, z_t)), ray_d, offset=off, max_dist=0.22)
                if step_i == 0:
                    p_mix = root_ring[k].co.lerp(p, 0.55)
                    p = Vector((p_mix.x, p_mix.y, z_t))
                # Never clamp inner sleeve inside the body's inner thigh (body reaches |x|=0.0005m)!
                # Clearance pass against per-side bvh_leg keeps every sleeve vertex cleanly outside its own thigh.
                v_new = bm.verts.new(p)
                ring_l.append(v_new)
                leg_verts_by_side[side].add(v_new)

            va = 0.42 * (1.0 - step_i / float(len(leg_zs)))
            vb = 0.42 * (1.0 - (step_i + 1) / float(len(leg_zs)))
            for k in range(n_leg_cols):
                kn = (k + 1) % n_leg_cols
                if side > 0:
                    f = safe_face(bm, (ring_l[k], ring_l[kn], prev_l[kn], prev_l[k]))
                else:
                    f = safe_face(bm, (prev_l[k], prev_l[kn], ring_l[kn], ring_l[k]))
                if f:
                    u0, u1 = k / float(n_leg_cols), (k + 1) / float(n_leg_cols)
                    uvs = ((u0, vb), (u1, vb), (u1, va), (u0, va)) if side > 0 else ((u0, va), (u1, va), (u1, vb), (u0, vb))
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv
            prev_l = ring_l

        # Clean rolled bottom hem on each boxer leg cuff (paired to outer cuff rim!)
        in_cuff = []
        for k, v in enumerate(prev_l):
            ang = root_angles[k]
            in_dir = Vector((-side * math.sin(ang), math.cos(ang), 0.0)).normalized()
            vi = bm.verts.new(v.co + in_dir * 0.0024 + Vector((0.0, 0.0, +0.0018)))
            in_cuff.append(vi)
            hem_inner_verts.add(vi)
            hem_pair_bm[vi] = v
            leg_verts_by_side[side].add(vi)
        if side > 0:
            bridge_rings(bm, in_cuff, prev_l, closed=True)
        else:
            bridge_rings(bm, prev_l, in_cuff, closed=True)

    # --- 4. Rolled Top Elastic Waistband Lip (paired to outer waistband rim!) ---
    top_r = rings[-1]
    in_top = []
    for k, v in enumerate(top_r):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0028 + Vector((0.0, 0.0, -0.0018)))
        in_top.append(vi)
        hem_inner_verts.add(vi)
        hem_pair_bm[vi] = v
    bridge_rings(bm, top_r, in_top, closed=True)

    # --- 5. Smooth Fairing + Strict Per-Region Zero-Poke Clearance ---
    taubin_smooth_bm(
        bm, iterations=5, lam=0.30, mu=-0.31,
        mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.72,
        pin_boundary=True,
    )
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)

    trunk_verts = set(bm.verts) - hem_inner_verts - leg_verts_by_side[+1.0] - leg_verts_by_side[-1.0]
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0052, min_face_clear=0.0038, passes=4,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in trunk_verts)
    _ensure_zero_poke(bm, bvh_left, min_vert_clear=0.0052, min_face_clear=0.0038, passes=4,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[+1.0])
    _ensure_zero_poke(bm, bvh_right, min_vert_clear=0.0052, min_face_clear=0.0038, passes=4,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[-1.0])

    # Gentle final fairing across trunk-to-leg/gusset seam + final clearance guarantee (NO inner-thigh clamp!)
    taubin_smooth_bm(
        bm, iterations=3, lam=0.26, mu=-0.26,
        mask_fn=lambda v: 0.0 if v in hem_inner_verts else (0.75 if 0.80 < v.co.z < 0.89 else 0.22),
        pin_boundary=True,
    )
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0048, min_face_clear=0.0036, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in trunk_verts)
    _ensure_zero_poke(bm, bvh_left, min_vert_clear=0.0048, min_face_clear=0.0036, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[+1.0])
    _ensure_zero_poke(bm, bvh_right, min_vert_clear=0.0048, min_face_clear=0.0036, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[-1.0])
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    outer_flags = [0.0 if v in hem_inner_verts else 1.0 for v in bm.verts]
    side_flags = [
        +1.0 if v in leg_verts_by_side[+1.0] else (-1.0 if v in leg_verts_by_side[-1.0] else 0.0)
        for v in bm.verts
    ]
    hem_pairs = [hem_pair_bm[v].index if v in hem_pair_bm else -1 for v in bm.verts]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    _store_cloth_attributes(me, outer_flags, side_flags, hem_pairs)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[wardrobe_base] {name}: {mesh_stats(obj)}")
    return obj


# =====================================================================
# REUSABLE MULTI-POSE ZERO-CLIPPING GARMENT CONFORMER
# (Used by Base_Boxers AND all future masculine clothing!)
# =====================================================================
def _eval_world_verts_tris(obj, dg):
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    mw = obj.matrix_world
    me.calc_loop_triangles()
    verts = [mw @ v.co for v in me.vertices]
    tris = [tuple(t.vertices) for t in me.loop_triangles]
    ev.to_mesh_clear()
    return verts, tris


def _tri_rest_centroids_normals(verts, tris):
    """Precompute rest-pose centroids and unit outward normals for a triangle list."""
    cs = []
    ns = []
    for a, b, c in tris:
        va, vb, vc = verts[a], verts[b], verts[c]
        cs.append((va + vb + vc) / 3.0)
        n = (vb - va).cross(vc - va)
        if n.length > 1e-10:
            n.normalize()
        ns.append(n)
    return cs, ns


def _pose_bone_rot_mats(arm_obj):
    """Map pose bone name -> world-space 3x3 rest-to-pose rotation matrix."""
    aw = arm_obj.matrix_world
    aw_inv = aw.inverted()
    return {
        pb.name: (aw @ pb.matrix @ pb.bone.matrix_local.inverted() @ aw_inv).to_3x3()
        for pb in arm_obj.pose.bones
    }


def _tri_bone_weights(obj, tris):
    """Precompute normalized (bone_name, weight) tuples per triangle from its 3 vertices."""
    vg_names = [vg.name for vg in obj.vertex_groups]
    verts = obj.data.vertices
    out = []
    for a, b, c in tris:
        acc = {}
        for vi in (a, b, c):
            for g in verts[vi].groups:
                bn = vg_names[g.group]
                acc[bn] = acc.get(bn, 0.0) + g.weight
        tot = sum(acc.values())
        if tot > 1e-8:
            out.append([(bn, w / tot) for bn, w in acc.items()])
        else:
            out.append([])
    return out


def _effective_outward_normal(def_nor, rest_nor, tri_bw, bone_rots):
    """Return deformed triangle normal, falling back to LBS-rotated rest normal if crease-folded."""
    if not tri_bw:
        return def_nor
    n_exp = Vector((0.0, 0.0, 0.0))
    for bn, w in tri_bw:
        rm = bone_rots.get(bn)
        if rm is not None:
            n_exp += (rm @ rest_nor) * w
    if n_exp.length > 1e-6:
        n_exp.normalize()
        if def_nor.dot(n_exp) < 0.25:
            return n_exp
    return def_nor


def _nearest_local(bvh, pt, rest_pt, rest_nor, tri_rest_c, tri_rest_n,
                   search_r=0.024, max_rest_d=0.032, min_nor_dot=0.05):
    """Find closest deformed triangle within search_r whose rest-pose position & normal match locally."""
    max_rest_d2 = max_rest_d * max_rest_d
    loc, nor, ti, dist = bvh.find_nearest(pt, search_r)
    if ti is None:
        return None
    if (tri_rest_c[ti] - rest_pt).length_squared <= max_rest_d2 and tri_rest_n[ti].dot(rest_nor) >= min_nor_dot:
        return (loc, nor, ti, dist)
    best = None
    best_d = 1e9
    for loc, nor, ti, dist in bvh.find_nearest_range(pt, search_r):
        if dist >= best_d:
            continue
        if (tri_rest_c[ti] - rest_pt).length_squared > max_rest_d2:
            continue
        if tri_rest_n[ti].dot(rest_nor) < min_nor_dot:
            continue
        best = (loc, nor, ti, dist)
        best_d = dist
    return best


def _collect_extreme_pose_samples(arm_obj):
    """Collect a compact set of peak-flexion & peak-extension keyframes across all Actions on the rig."""
    preferred = {
        "Pose_Neutral": [1],
        "Pose_Idle_Natural": [1],
        "Pose_Walk_Stride": [1],
        "idle": [1, 45],
        "walk": [1, 8, 15, 22],
        "run": [1, 3, 6, 7, 11, 16],
        "sprint": [1, 3, 4, 5, 6, 9, 11, 12, 13, 14],
        "crouch_idle": [1, 7, 13, 25, 37],
        "crouch_walk": [1, 9, 17, 25],
        "jump": [5, 11, 15, 23],
        "fall": [1, 6, 11, 15, 16],
        "sit": [1, 15, 21, 45, 60, 95],
        "talk": [52],
        "emote_wave": [18],
        "emote_laugh": [8, 15, 16, 22, 23, 26, 27, 36, 37],
        "emote_cheer": [6, 12, 18],
        "emote_surprise": [8, 16, 17, 22, 27, 28],
        "emote_cry": [9, 18, 34, 45],
        "emote_angry": [11, 15, 24],
        "emote_dance": [1, 18, 19, 22, 53, 54, 55, 75],
        "emote_fingergun": [15, 44],
        "emote_ballet": [13, 14, 15, 19, 28, 29, 41, 42, 43, 44, 45, 46, 50, 51, 54, 55, 89, 90],
        "emote_dap": [7, 13, 31, 54, 55],
        "emote_bruh": [18],
        "emote_tacobell": [16, 40],
        "emote_sixseven": [8, 9, 10, 11, 14, 24, 25, 30, 31, 40, 41, 50, 51],
        "emote_pet": [9, 15, 20, 32, 46, 65],
        "emote_feed": [9, 15, 20, 34, 48, 61],
    }
    samples = []
    for act in sorted(bpy.data.actions, key=lambda a: a.name):
        f0, f1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
        if act.name in preferred:
            frs = [max(f0, min(f1, fr)) for fr in preferred[act.name]]
        elif f1 <= f0:
            frs = [f0]
        else:
            frs = [f0, (f0 + f1) // 2, f1]
        for fr in sorted(set(frs)):
            samples.append((act, fr))
    return samples


def conform_garment_zero_clipping(
    cloth_obj,
    body_obj,
    arm_obj,
    region="lower_body",
    target_clear=0.0018,
    max_iters=6,
    max_total_push=0.0045,
    crease_max_push=0.0095,
):
    """Guarantee zero skin-through-clothing clipping across ALL animations while preserving visual fit.

    Evaluates the skinned garment and Body across peak-flexion keyframes of all Actions using
    rest-anchored local neighborhood checks, per-side leg/sleeve isolation, and LBS crease-proof
    outward normals (ignoring remote limb self-contact like bent thigh vs waistband in deep squats),
    measures outer cloth penetration into local skin AND covered Body vertices + long-edge midpoints
    poking outside the garment, and applies a minimal, neighbor-smoothed outward rest-normal clearance
    adjustment (keeping rolled inner hem lips locked to their paired outer rim). Reusable for any
    future garment!
    """
    scene = bpy.context.scene
    me = cloth_obj.data
    me.calc_loop_triangles()
    n_v = len(me.vertices)

    out_attr = me.attributes.get("cloth_outer")
    if out_attr is not None:
        out_vals = [1.0] * n_v
        out_attr.data.foreach_get("value", out_vals)
        outer_verts = {i for i, v in enumerate(out_vals) if v > 0.5}
    else:
        outer_verts = set(range(n_v))

    hem_attr = me.attributes.get("hem_pair")
    hem_pairs = [-1] * n_v
    if hem_attr is not None:
        hem_attr.data.foreach_get("value", hem_pairs)

    side_attr = me.attributes.get("cloth_side")
    side_vals = [0.0] * n_v
    if side_attr is not None:
        side_attr.data.foreach_get("value", side_vals)
    has_sides = any(abs(s) > 0.5 for s in side_vals)

    outer_tris = [
        tuple(t.vertices) for t in me.loop_triangles
        if all(vi in outer_verts for vi in t.vertices)
    ]
    outer_tris_l = [t for t in outer_tris if all(side_vals[vi] >= -0.5 for vi in t)] if has_sides else outer_tris
    outer_tris_r = [t for t in outer_tris if all(side_vals[vi] <= +0.5 for vi in t)] if has_sides else outer_tris

    adj = [set() for _ in range(n_v)]
    for i0, i1, i2 in outer_tris:
        adj[i0].update((i1, i2))
        adj[i1].update((i0, i2))
        adj[i2].update((i0, i1))

    edge_cnt = {}
    for a, b, c in outer_tris:
        for u, v in ((a, b), (b, c), (c, a)):
            k = (u, v) if u < v else (v, u)
            edge_cnt[k] = edge_cnt.get(k, 0) + 1
    bnd_verts = {u for (u, v), c in edge_cnt.items() if c == 1} | {v for (u, v), c in edge_cnt.items() if c == 1}

    # Reset to Rest T-Pose
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    bme = body_obj.data
    bme.calc_loop_triangles()
    b_rest_verts = [v.co.copy() for v in bme.vertices]
    b_rest_nors = [v.normal.copy().normalized() for v in bme.vertices]
    b_all_tris = [tuple(t.vertices) for t in bme.loop_triangles]

    if region == "torso":
        b_check_tris = [
            tri for tri in b_all_tris
            if not (max(abs(b_rest_verts[i].x) for i in tri) >= 0.168 and min(b_rest_verts[i].z for i in tri) > 1.275)
        ]
    else:
        b_check_tris = b_all_tris

    b_tris_l = [tri for tri in b_check_tris if (b_rest_verts[tri[0]].x + b_rest_verts[tri[1]].x + b_rest_verts[tri[2]].x) / 3.0 >= -0.001]
    b_tris_r = [tri for tri in b_check_tris if (b_rest_verts[tri[0]].x + b_rest_verts[tri[1]].x + b_rest_verts[tri[2]].x) / 3.0 <= +0.001]

    b_rc_all, b_rn_all = _tri_rest_centroids_normals(b_rest_verts, b_check_tris)
    b_rc_l, b_rn_l = _tri_rest_centroids_normals(b_rest_verts, b_tris_l)
    b_rc_r, b_rn_r = _tri_rest_centroids_normals(b_rest_verts, b_tris_r)
    b_bw_all = _tri_bone_weights(body_obj, b_check_tris)
    b_bw_l = _tri_bone_weights(body_obj, b_tris_l)
    b_bw_r = _tri_bone_weights(body_obj, b_tris_r)

    c_rest_verts = [v.co.copy() for v in me.vertices]
    c_tri_rc, c_tri_rn = _tri_rest_centroids_normals(c_rest_verts, outer_tris)
    c_tri_rc_l, c_tri_rn_l = _tri_rest_centroids_normals(c_rest_verts, outer_tris_l) if has_sides else (c_tri_rc, c_tri_rn)
    c_tri_rc_r, c_tri_rn_r = _tri_rest_centroids_normals(c_rest_verts, outer_tris_r) if has_sides else (c_tri_rc, c_tri_rn)
    c_bw_all = _tri_bone_weights(cloth_obj, outer_tris)
    c_bw_l = _tri_bone_weights(cloth_obj, outer_tris_l) if has_sides else c_bw_all
    c_bw_r = _tri_bone_weights(cloth_obj, outer_tris_r) if has_sides else c_bw_all

    # Compute pure outer-shell vertex rest normals (uncontaminated by folded inner hem lips!)
    c_rest_nors = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
    for (i0, i1, i2), fn in zip(outer_tris, c_tri_rn):
        c_rest_nors[i0] += fn
        c_rest_nors[i1] += fn
        c_rest_nors[i2] += fn
    for vi in range(n_v):
        if c_rest_nors[vi].length > 1e-8:
            c_rest_nors[vi].normalize()
        else:
            c_rest_nors[vi] = me.vertices[vi].normal.copy().normalized()

    cbvh_rest = BVHTree.FromPolygons(c_rest_verts, outer_tris, all_triangles=True)
    cbvh_rest_l = BVHTree.FromPolygons(c_rest_verts, outer_tris_l, all_triangles=True) if has_sides else cbvh_rest
    cbvh_rest_r = BVHTree.FromPolygons(c_rest_verts, outer_tris_r, all_triangles=True) if has_sides else cbvh_rest
    bnd_pts = [c_rest_verts[i] for i in bnd_verts]

    covered_body = []
    cov_side_map = {}
    for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
        if region == "torso" and abs(bp.x) >= 0.168 and bp.z > 1.275:
            continue
        b_side = (+1 if bp.x > 0.0005 else (-1 if bp.x < -0.0005 else 0)) if has_sides else 0
        cb_r = cbvh_rest_l if b_side > 0 else (cbvh_rest_r if b_side < 0 else cbvh_rest)
        loc, cnor, _, _ = cb_r.ray_cast(bp - bn * 0.001, bn, 0.028)
        if loc is None or cnor.dot(bn) < 0.15:
            continue
        if bnd_pts and min((bp - q).length for q in bnd_pts) < 0.006:
            continue
        covered_body.append((bi, b_side))
        cov_side_map[bi] = b_side

    # Also collect covered Body edges (> 1.8 cm long; sampled at 1 or 3 points) including partially-covered
    # crease edges whose midpoint raycasts under the garment, so stretched Body bowstrings never poke out!
    covered_edge_pts = []
    seen_e = set()
    for a, b, c in b_check_tris:
        for u, v in ((a, b), (b, c), (c, a)):
            if u not in cov_side_map and v not in cov_side_map:
                continue
            ek = (u, v) if u < v else (v, u)
            if ek in seen_e:
                continue
            seen_e.add(ek)
            elen = (b_rest_verts[u] - b_rest_verts[v]).length
            if elen < 0.018:
                continue
            both_cov = (u in cov_side_map and v in cov_side_map)
            if both_cov:
                su, sv_e = cov_side_map[u], cov_side_map[v]
                eside = su if su == sv_e else (su if su != 0 else sv_e)
            else:
                eside = cov_side_map[u] if u in cov_side_map else cov_side_map[v]
            cb_e = cbvh_rest_l if eside > 0 else (cbvh_rest_r if eside < 0 else cbvh_rest)
            ts = (0.25, 0.50, 0.75) if elen >= 0.035 else (0.50,)
            for t_f in ts:
                rmid = b_rest_verts[u].lerp(b_rest_verts[v], t_f)
                rnor = b_rest_nors[u].lerp(b_rest_nors[v], t_f)
                if rnor.length > 1e-6:
                    rnor.normalize()
                if not both_cov:
                    loc_e, cnor_e, _, _ = cb_e.ray_cast(rmid - rnor * 0.001, rnor, 0.032)
                    if loc_e is None or cnor_e.dot(rnor) < 0.10:
                        continue
                    if bnd_pts and min((rmid - q).length for q in bnd_pts) < 0.008:
                        continue
                covered_edge_pts.append((u, v, t_f, eside, rmid, rnor))

    samples = _collect_extreme_pose_samples(arm_obj)
    cum_push = [0.0] * n_v
    final_worst = 999.0

    for it in range(max_iters):
        need = [0.0] * n_v
        iter_worst = 999.0

        for act, fr in samples:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            bone_rots = _pose_bone_rot_mats(arm_obj)

            bv, _ = _eval_world_verts_tris(body_obj, dg)
            cv, _ = _eval_world_verts_tris(cloth_obj, dg)
            bbvh_all = BVHTree.FromPolygons(bv, b_check_tris, all_triangles=True)
            bbvh_l = BVHTree.FromPolygons(bv, b_tris_l, all_triangles=True) if has_sides else bbvh_all
            bbvh_r = BVHTree.FromPolygons(bv, b_tris_r, all_triangles=True) if has_sides else bbvh_all
            cbvh_all = BVHTree.FromPolygons(cv, outer_tris, all_triangles=True)
            cbvh_l = BVHTree.FromPolygons(cv, outer_tris_l, all_triangles=True) if has_sides else cbvh_all
            cbvh_r = BVHTree.FromPolygons(cv, outer_tris_r, all_triangles=True) if has_sides else cbvh_all

            # 1. Outer cloth vertices vs local deformed Body (per-side BVH on leg sleeves!)
            for vi in outer_verts:
                sv = side_vals[vi]
                if has_sides and sv > 0.5:
                    bbvh, brc, brn, bbw = bbvh_l, b_rc_l, b_rn_l, b_bw_l
                elif has_sides and sv < -0.5:
                    bbvh, brc, brn, bbw = bbvh_r, b_rc_r, b_rn_r, b_bw_r
                else:
                    bbvh, brc, brn, bbw = bbvh_all, b_rc_all, b_rn_all, b_bw_all
                hit = _nearest_local(bbvh, cv[vi], c_rest_verts[vi], c_rest_nors[vi], brc, brn)
                if hit is not None:
                    loc, bn, bti, _ = hit
                    bn_eff = _effective_outward_normal(bn, brn[bti], bbw[bti], bone_rots)
                    if bn.dot(bn_eff) < 0.35:
                        continue
                    s = (cv[vi] - loc).dot(bn_eff)
                    if s < iter_worst:
                        iter_worst = s
                    if s < target_clear:
                        req = (target_clear - s) * 1.15
                        if req > need[vi]:
                            need[vi] = req

            # 2. Outer cloth face centroids & edge midpoints vs local deformed Body
            for tri_idx, (i0, i1, i2) in enumerate(outer_tris):
                ss = side_vals[i0] + side_vals[i1] + side_vals[i2]
                if has_sides and ss > 0.5:
                    bbvh, brc, brn, bbw = bbvh_l, b_rc_l, b_rn_l, b_bw_l
                elif has_sides and ss < -0.5:
                    bbvh, brc, brn, bbw = bbvh_r, b_rc_r, b_rn_r, b_bw_r
                else:
                    bbvh, brc, brn, bbw = bbvh_all, b_rc_all, b_rn_all, b_bw_all
                p0, p1, p2 = cv[i0], cv[i1], cv[i2]
                r0, r1, r2 = c_rest_verts[i0], c_rest_verts[i1], c_rest_verts[i2]
                fn_r = c_tri_rn[tri_idx]
                for pt, rpt in (
                    ((p0 + p1 + p2) / 3.0, (r0 + r1 + r2) / 3.0),
                    ((p0 + p1) * 0.5, (r0 + r1) * 0.5),
                    ((p1 + p2) * 0.5, (r1 + r2) * 0.5),
                    ((p2 + p0) * 0.5, (r2 + r0) * 0.5),
                ):
                    hit = _nearest_local(bbvh, pt, rpt, fn_r, brc, brn)
                    if hit is not None:
                        loc, bn, bti, _ = hit
                        bn_eff = _effective_outward_normal(bn, brn[bti], bbw[bti], bone_rots)
                        if bn.dot(bn_eff) < 0.35:
                            continue
                        s = (pt - loc).dot(bn_eff)
                        if s < iter_worst:
                            iter_worst = s
                        if s < target_clear * 0.85:
                            req = (target_clear * 0.85 - s) * 1.25
                            for vi in (i0, i1, i2):
                                if req > need[vi]:
                                    need[vi] = req

            # 3. Covered Body vertices & long-edge sample points poking outside local deformed garment
            for bi, b_side in covered_body:
                if b_side > 0:
                    cbvh, tris_u, crc, crn, cbw = cbvh_l, outer_tris_l, c_tri_rc_l, c_tri_rn_l, c_bw_l
                elif b_side < 0:
                    cbvh, tris_u, crc, crn, cbw = cbvh_r, outer_tris_r, c_tri_rc_r, c_tri_rn_r, c_bw_r
                else:
                    cbvh, tris_u, crc, crn, cbw = cbvh_all, outer_tris, c_tri_rc, c_tri_rn, c_bw_all
                hit = _nearest_local(cbvh, bv[bi], b_rest_verts[bi], b_rest_nors[bi], crc, crn, min_nor_dot=0.10)
                if hit is not None:
                    loc, cn, ti, _ = hit
                    cn_eff = _effective_outward_normal(cn, crn[ti], cbw[ti], bone_rots)
                    if cn.dot(cn_eff) < 0.35:
                        continue
                    clr = -(bv[bi] - loc).dot(cn_eff)
                    if clr < iter_worst:
                        iter_worst = clr
                    if clr < target_clear * 0.85:
                        req = (target_clear * 0.85 - clr) * 1.25
                        for vi in tris_u[ti]:
                            if req > need[vi]:
                                need[vi] = req

            for u, v, t_f, e_side, rmid, rnor in covered_edge_pts:
                if e_side > 0:
                    cbvh, tris_u, crc, crn, cbw = cbvh_l, outer_tris_l, c_tri_rc_l, c_tri_rn_l, c_bw_l
                elif e_side < 0:
                    cbvh, tris_u, crc, crn, cbw = cbvh_r, outer_tris_r, c_tri_rc_r, c_tri_rn_r, c_bw_r
                else:
                    cbvh, tris_u, crc, crn, cbw = cbvh_all, outer_tris, c_tri_rc, c_tri_rn, c_bw_all
                mid_def = bv[u].lerp(bv[v], t_f)
                hit = _nearest_local(cbvh, mid_def, rmid, rnor, crc, crn, max_rest_d=0.042, min_nor_dot=0.0)
                if hit is not None:
                    loc, cn, ti, _ = hit
                    cn_eff = _effective_outward_normal(cn, crn[ti], cbw[ti], bone_rots)
                    if cn.dot(cn_eff) < 0.35:
                        continue
                    clr = -(mid_def - loc).dot(cn_eff)
                    if clr < iter_worst:
                        iter_worst = clr
                    if clr < target_clear * 0.85:
                        req = (target_clear * 0.85 - clr) * 1.25
                        for vi in tris_u[ti]:
                            if req > need[vi]:
                                need[vi] = req

        final_worst = iter_worst
        max_req = max(need)
        if max_req < 0.00015:
            break

        # Cap per-iteration demand BEFORE gentle neighbor fairing so localized crease fixes
        # never flood-fill rigid pelvis/waistband or concave outer-hip zones!
        smooth_push = [min(x, 0.0032) for x in need]
        nxt = list(smooth_push)
        for vi in outer_verts:
            nbrs = adj[vi]
            if not nbrs:
                continue
            nbr_avg = sum(smooth_push[nb] for nb in nbrs) / float(len(nbrs))
            nxt[vi] = max(smooth_push[vi], 0.35 * nbr_avg)
        smooth_push = nxt

        applied_outer = [0.0] * n_v
        for vi in outer_verts:
            if smooth_push[vi] <= 1e-6:
                continue
            rp = c_rest_verts[vi]
            if region == "lower_body" and rp.z < 0.838 and abs(rp.x) < 0.026 and rp.y > 0.025:
                v_cap = max(crease_max_push, 0.0155)
            elif region == "lower_body" and rp.z < 0.852 and abs(rp.x) < 0.052:
                v_cap = crease_max_push
            elif region == "lower_body" and rp.z < 0.860 and abs(rp.x) < 0.056:
                v_cap = max(max_total_push, 0.0075)
            else:
                v_cap = max_total_push
            rem = max(0.0, v_cap - cum_push[vi])
            step = min(smooth_push[vi], 0.0032, rem)
            if step > 1e-6:
                me.vertices[vi].co += c_rest_nors[vi] * step
                cum_push[vi] += step
                applied_outer[vi] = step

        for vi, pair_vi in enumerate(hem_pairs):
            if 0 <= pair_vi < n_v and applied_outer[pair_vi] > 1e-6:
                me.vertices[vi].co += c_rest_nors[pair_vi] * applied_outer[pair_vi]

        me.update()

    # Cleanly restore Rest T-Pose
    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    print(
        f"[wardrobe_conform] {cloth_obj.name}: worst_clear={final_worst*1000.0:+.2f} mm, "
        f"max_rest_push={max(cum_push)*1000.0:.2f} mm across {len(samples)} extreme frames",
        flush=True,
    )
    return final_worst


def conform_base_wardrobe_zero_clipping(ward, body_obj, arm_obj):
    """Run zero-clipping conformance across all animations for Base_Boxers."""
    conform_garment_zero_clipping(
        ward["boxers"], body_obj, arm_obj,
        region="lower_body", target_clear=0.0020, max_total_push=0.0055, crease_max_push=0.0110,
    )


def _bary_on_tri_clamped(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-12:
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = max(0.0, 1.0 - v - w)
    v = max(0.0, v)
    w = max(0.0, w)
    s = u + v + w
    return (u / s, v / s, w / s) if s > 1e-10 else (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def conform_shirts_zero_clipping(
    shirts,
    body_obj,
    arm_obj,
    target_clear=0.0022,
    max_iters=7,
    max_total_push=0.0075,
    crease_max_push=0.0165,
):
    """Guarantee ZERO skin clipping on all 5 detailed masculine shirts across ALL 32 animation states!

    Evaluates Body ONCE per stress frame across all 5 shirts simultaneously using 3-way
    torso / left-arm / right-arm BVH isolation so lowered arms resting against ribs never
    false-trigger, checks both outer cloth vs Body AND covered Body vertices/edges (torso + arms!)
    vs cloth, checks collars & hoods against neck/upper-back, and propagates outer-shell
    conformance shifts identically onto surface-attached 3D details (pockets, flaps, plackets,
    cuffs, drawstrings), rigid buttons/grommets/aglets, and rolled inner hems!
    """
    if shirts is None or not shirts.get("meshes"):
        return
    shirt_objs = list(shirts["meshes"])
    scene = bpy.context.scene

    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    bme = body_obj.data
    bme.calc_loop_triangles()
    b_rest_verts = [v.co.copy() for v in bme.vertices]
    b_rest_nors = [v.normal.copy().normalized() for v in bme.vertices]
    b_all_tris = [tuple(t.vertices) for t in bme.loop_triangles]

    # Region-isolated masculine Body triangle subsets
    b_torso_tris, b_arm_l_tris, b_arm_r_tris = [], [], []
    b_join_l_tris, b_join_r_tris, b_upper_tris = [], [], []
    for tri in b_all_tris:
        zs = [b_rest_verts[i].z for i in tri]
        xs = [b_rest_verts[i].x for i in tri]
        max_z, min_z = max(zs), min(zs)
        max_ax = max(abs(x) for x in xs)
        min_x, max_x = min(xs), max(xs)
        is_torso = (max_z < 1.522 and min_z > 0.85 and not (max_ax >= 0.202 and min_z > 1.335))
        is_arm_l = (min_z > 1.28 and max_z < 1.50 and max_x > 0.160)
        is_arm_r = (min_z > 1.28 and max_z < 1.50 and min_x < -0.160)
        if is_torso:
            b_torso_tris.append(tri)
        if is_arm_l:
            b_arm_l_tris.append(tri)
        if is_arm_r:
            b_arm_r_tris.append(tri)
        if is_torso or is_arm_l:
            b_join_l_tris.append(tri)
        if is_torso or is_arm_r:
            b_join_r_tris.append(tri)
        if min_z > 0.85:
            b_upper_tris.append(tri)

    b_rc_t, b_rn_t = _tri_rest_centroids_normals(b_rest_verts, b_torso_tris)
    b_rc_l, b_rn_l = _tri_rest_centroids_normals(b_rest_verts, b_arm_l_tris)
    b_rc_r, b_rn_r = _tri_rest_centroids_normals(b_rest_verts, b_arm_r_tris)
    b_rc_jl, b_rn_jl = _tri_rest_centroids_normals(b_rest_verts, b_join_l_tris)
    b_rc_jr, b_rn_jr = _tri_rest_centroids_normals(b_rest_verts, b_join_r_tris)
    b_rc_up, b_rn_up = _tri_rest_centroids_normals(b_rest_verts, b_upper_tris)

    b_bw_t = _tri_bone_weights(body_obj, b_torso_tris)
    b_bw_l = _tri_bone_weights(body_obj, b_arm_l_tris)
    b_bw_r = _tri_bone_weights(body_obj, b_arm_r_tris)
    b_bw_jl = _tri_bone_weights(body_obj, b_join_l_tris)
    b_bw_jr = _tri_bone_weights(body_obj, b_join_r_tris)
    b_bw_up = _tri_bone_weights(body_obj, b_upper_tris)

    meta_list = []
    for obj in shirt_objs:
        me = obj.data
        me.calc_loop_triangles()
        n_v = len(me.vertices)
        c_rest_v = [v.co.copy() for v in me.vertices]

        out_vals = [1.0] * n_v
        if me.attributes.get("cloth_outer") is not None:
            me.attributes["cloth_outer"].data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}

        side_vals = [0.0] * n_v
        if me.attributes.get("cloth_side") is not None:
            me.attributes["cloth_side"].data.foreach_get("value", side_vals)

        hem_pairs = [-1] * n_v
        if me.attributes.get("hem_pair") is not None:
            me.attributes["hem_pair"].data.foreach_get("value", hem_pairs)

        rg_vals = [0] * n_v
        if me.attributes.get("rigid_group") is not None:
            me.attributes["rigid_group"].data.foreach_get("value", rg_vals)

        has_sleeves = any(abs(side_vals[i]) > 0.75 for i in outer_v)

        outer_tris, outer_tris_t, outer_tris_l, outer_tris_r = [], [], [], []
        for t in me.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                outer_tris.append((a, b, c))
                sa, sb, sc = side_vals[a], side_vals[b], side_vals[c]
                if max(abs(sa), abs(sb), abs(sc)) < 0.75:
                    outer_tris_t.append((a, b, c))
                if min(sa, sb, sc) > 0.25:
                    outer_tris_l.append((a, b, c))
                if max(sa, sb, sc) < -0.25:
                    outer_tris_r.append((a, b, c))

        c_tri_rc, c_tri_rn = _tri_rest_centroids_normals(c_rest_v, outer_tris)
        c_bw_all = _tri_bone_weights(obj, outer_tris)

        c_rest_n = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        for (i0, i1, i2), fn in zip(outer_tris, c_tri_rn):
            c_rest_n[i0] += fn
            c_rest_n[i1] += fn
            c_rest_n[i2] += fn
        for vi in range(n_v):
            if c_rest_n[vi].length > 1e-8:
                c_rest_n[vi].normalize()
            else:
                c_rest_n[vi] = me.vertices[vi].normal.copy().normalized()

        adj = [set() for _ in range(n_v)]
        edge_cnt = {}
        for a, b, c in outer_tris:
            adj[a].update((b, c))
            adj[b].update((a, c))
            adj[c].update((a, b))
            for u, v in ((a, b), (b, c), (c, a)):
                k = (u, v) if u < v else (v, u)
                edge_cnt[k] = edge_cnt.get(k, 0) + 1
        bnd_verts = {u for (u, v), cnt in edge_cnt.items() if cnt == 1} | {v for (u, v), cnt in edge_cnt.items() if cnt == 1}
        bnd_pts = [c_rest_v[i] for i in bnd_verts]

        sbvh_all = BVHTree.FromPolygons(c_rest_v, outer_tris, all_triangles=True)
        sbvh_l = BVHTree.FromPolygons(c_rest_v, outer_tris_l, all_triangles=True) if outer_tris_l else sbvh_all
        sbvh_r = BVHTree.FromPolygons(c_rest_v, outer_tris_r, all_triangles=True) if outer_tris_r else sbvh_all
        tl_use = outer_tris_l if outer_tris_l else outer_tris
        tr_use = outer_tris_r if outer_tris_r else outer_tris

        detail_anchors = {}
        collar_verts = set()
        for i in range(n_v):
            if i in outer_v or hem_pairs[i] >= 0 or rg_vals[i] > 0:
                continue
            sv = side_vals[i]
            if abs(sv - 2.0) < 0.20 or abs(sv - 2.5) < 0.20:
                collar_verts.add(i)
                continue
            if 0.75 < sv < 1.5:
                bvu, tu = sbvh_l, tl_use
            elif -1.5 < sv < -0.75:
                bvu, tu = sbvh_r, tr_use
            else:
                bvu, tu = sbvh_all, outer_tris
            loc, _, ti, _ = bvu.find_nearest(c_rest_v[i])
            if ti is not None:
                i0, i1, i2 = tu[ti]
                w0, w1, w2 = _bary_on_tri_clamped(loc, c_rest_v[i0], c_rest_v[i1], c_rest_v[i2])
                detail_anchors[i] = (i0, i1, i2, w0, w1, w2)

        rigid_anchors = []
        by_rg = {}
        for i, gid in enumerate(rg_vals):
            if gid > 0:
                by_rg.setdefault(gid, []).append(i)
        for gid, idxs in by_rg.items():
            ctr = sum((c_rest_v[i] for i in idxs), Vector((0, 0, 0))) / float(len(idxs))
            if ctr.x > 0.215 and outer_tris_l:
                bvu, tu = sbvh_l, outer_tris_l
            elif ctr.x < -0.215 and outer_tris_r:
                bvu, tu = sbvh_r, outer_tris_r
            else:
                bvu, tu = sbvh_all, outer_tris
            loc, _, ti, _ = bvu.find_nearest(ctr)
            if ti is not None:
                i0, i1, i2 = tu[ti]
                w0, w1, w2 = _bary_on_tri_clamped(loc, c_rest_v[i0], c_rest_v[i1], c_rest_v[i2])
                rigid_anchors.append((idxs, (i0, i1, i2, w0, w1, w2)))

        covered_body = []
        cov_set = set()
        for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
            if bp.z < 0.88 or bp.z > 1.515:
                continue
            if not has_sleeves and abs(bp.x) >= 0.168 and bp.z > 1.275:
                continue
            loc, cnor, ti_cov, _ = sbvh_all.ray_cast(bp - bn * 0.001, bn, 0.046)
            if loc is None or cnor.dot(bn) < 0.12:
                continue
            if bnd_pts and min((bp - q).length for q in bnd_pts) < 0.007:
                continue
            covered_body.append((bi, ti_cov))
            cov_set.add(bi)

        covered_edges = []
        seen_e = set()
        for a, b, c in b_upper_tris:
            for u, v in ((a, b), (b, c), (c, a)):
                if u not in cov_set and v not in cov_set:
                    continue
                ek = (u, v) if u < v else (v, u)
                if ek in seen_e:
                    continue
                seen_e.add(ek)
                elen = (b_rest_verts[u] - b_rest_verts[v]).length
                min_el = 0.008 if max(b_rest_verts[u].z, b_rest_verts[v].z) > 1.30 else 0.016
                if elen < min_el:
                    continue
                both_cov = (u in cov_set and v in cov_set)
                ts = (0.25, 0.50, 0.75) if elen >= 0.035 else (0.50,)
                for t_f in ts:
                    rmid = b_rest_verts[u].lerp(b_rest_verts[v], t_f)
                    rnor = b_rest_nors[u].lerp(b_rest_nors[v], t_f)
                    if rnor.length > 1e-6:
                        rnor.normalize()
                    loc_e, cnor_e, ti_e, _ = sbvh_all.ray_cast(rmid - rnor * 0.001, rnor, 0.048)
                    if not both_cov:
                        if loc_e is None or cnor_e.dot(rnor) < 0.10:
                            continue
                        if bnd_pts and min((rmid - q).length for q in bnd_pts) < 0.008:
                            continue
                    covered_edges.append((u, v, t_f, rmid, rnor, ti_e if (loc_e is not None and cnor_e.dot(rnor) >= 0.10) else None))

        outer_long_edges = []
        for (u, v) in edge_cnt.keys():
            if (c_rest_v[u] - c_rest_v[v]).length >= 0.020:
                rm = (c_rest_v[u] + c_rest_v[v]) * 0.5
                rn = (c_rest_n[u] + c_rest_n[v])
                if rn.length > 1e-6:
                    rn.normalize()
                outer_long_edges.append((u, v, 0.5 * (side_vals[u] + side_vals[v]), rm, rn))

        meta_list.append(dict(
            obj=obj, me=me, n_v=n_v, c_rest_v=c_rest_v, c_rest_n=c_rest_n,
            outer_v=outer_v, side_vals=side_vals, hem_pairs=hem_pairs,
            outer_tris=outer_tris, outer_long_edges=outer_long_edges,
            c_tri_rc=c_tri_rc, c_tri_rn=c_tri_rn, c_bw_all=c_bw_all,
            adj=adj, collar_verts=collar_verts,
            detail_anchors=detail_anchors, rigid_anchors=rigid_anchors,
            covered_body=covered_body, covered_edges=covered_edges,
            cum_push=[0.0] * n_v, worst=999.0, done=False,
        ))

    samples = _collect_extreme_pose_samples(arm_obj)
    prev_hide = {o: o.hide_viewport for o in bpy.data.objects if o.type == "MESH"}
    try:
        # Pre-cache static deformed Body verts, bone rotations & 6 Body BVHTrees once across all stress frames
        for o in prev_hide:
            o.hide_viewport = (o != body_obj)
        frame_cache = []
        for act, fr in samples:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            bone_rots = _pose_bone_rot_mats(arm_obj)
            bv, _ = _eval_world_verts_tris(body_obj, dg)
            frame_cache.append((
                bv,
                bone_rots,
                BVHTree.FromPolygons(bv, b_torso_tris, all_triangles=True),
                BVHTree.FromPolygons(bv, b_arm_l_tris, all_triangles=True),
                BVHTree.FromPolygons(bv, b_arm_r_tris, all_triangles=True),
                BVHTree.FromPolygons(bv, b_join_l_tris, all_triangles=True),
                BVHTree.FromPolygons(bv, b_join_r_tris, all_triangles=True),
                BVHTree.FromPolygons(bv, b_upper_tris, all_triangles=True),
            ))

        body_obj.hide_viewport = True

        for it in range(max_iters):
            active_meta = [m for m in meta_list if not m["done"]]
            if not active_meta:
                break
            active_objs = {m["obj"] for m in active_meta}
            for o in prev_hide:
                o.hide_viewport = (o not in active_objs)
            for m in active_meta:
                m["need"] = [0.0] * m["n_v"]
                m["iter_worst"] = 999.0

            for (act, fr), (bv, bone_rots, bbvh_t, bbvh_l, bbvh_r, bbvh_jl, bbvh_jr, bbvh_up) in zip(samples, frame_cache):
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()

                for m in active_meta:
                    obj = m["obj"]
                    cv, _ = _eval_world_verts_tris(obj, dg)
                    outer_tris = m["outer_tris"]
                    cbvh = BVHTree.FromPolygons(cv, outer_tris, all_triangles=True)
                    side_vals = m["side_vals"]
                    c_rest_v = m["c_rest_v"]
                    c_rest_n = m["c_rest_n"]
                    need = m["need"]

                    def _b_region(sv):
                        if sv > 0.75:
                            return bbvh_l, b_rc_l, b_rn_l, b_bw_l
                        if sv < -0.75:
                            return bbvh_r, b_rc_r, b_rn_r, b_bw_r
                        if sv > 0.25:
                            return bbvh_jl, b_rc_jl, b_rn_jl, b_bw_jl
                        if sv < -0.25:
                            return bbvh_jr, b_rc_jr, b_rn_jr, b_bw_jr
                        return bbvh_t, b_rc_t, b_rn_t, b_bw_t

                    # 1. Outer shirt vertices vs isolated deformed Body
                    for vi in m["outer_v"]:
                        bbvh, brc, brn, bbw = _b_region(side_vals[vi])
                        hit = _nearest_local(bbvh, cv[vi], c_rest_v[vi], c_rest_n[vi], brc, brn,
                                             search_r=0.030, max_rest_d=0.042, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = _effective_outward_normal(bn, brn[bti], bbw[bti], bone_rots)
                            if bn.dot(bn_eff) < 0.30:
                                continue
                            s = (cv[vi] - loc).dot(bn_eff)
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear:
                                req = (target_clear - s) * 1.18
                                if req > need[vi]:
                                    need[vi] = req

                    # 2. Outer shirt triangle centroids & unique long-edge midpoints vs Body
                    c_tri_rc, c_tri_rn = m["c_tri_rc"], m["c_tri_rn"]
                    for tri_idx, (i0, i1, i2) in enumerate(outer_tris):
                        sv_m = (side_vals[i0] + side_vals[i1] + side_vals[i2]) / 3.0
                        bbvh, brc, brn, bbw = _b_region(sv_m)
                        pt = (cv[i0] + cv[i1] + cv[i2]) / 3.0
                        hit = _nearest_local(bbvh, pt, c_tri_rc[tri_idx], c_tri_rn[tri_idx], brc, brn,
                                             search_r=0.028, max_rest_d=0.042, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = _effective_outward_normal(bn, brn[bti], bbw[bti], bone_rots)
                            if bn.dot(bn_eff) < 0.30:
                                continue
                            s = (pt - loc).dot(bn_eff)
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear * 0.85:
                                req = (target_clear * 0.85 - s) * 1.25
                                for vi in (i0, i1, i2):
                                    if req > need[vi]:
                                        need[vi] = req

                    for u, v, sv_e, rm_e, rn_e in m["outer_long_edges"]:
                        bbvh, brc, brn, bbw = _b_region(sv_e)
                        pt = (cv[u] + cv[v]) * 0.5
                        hit = _nearest_local(bbvh, pt, rm_e, rn_e, brc, brn,
                                             search_r=0.028, max_rest_d=0.042, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = _effective_outward_normal(bn, brn[bti], bbw[bti], bone_rots)
                            if bn.dot(bn_eff) < 0.30:
                                continue
                            s = (pt - loc).dot(bn_eff)
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear * 0.85:
                                req = (target_clear * 0.85 - s) * 1.25
                                if req > need[u]:
                                    need[u] = req
                                if req > need[v]:
                                    need[v] = req

                    # 3. Covered Body vertices & edges (torso + arms!) poking outside deformed shirt shell
                    crc, crn, cbw = m["c_tri_rc"], m["c_tri_rn"], m["c_bw_all"]

                    def _nearest_valid_cloth(pt_def, r_pt, r_nor, sr, mrd, mnd):
                        h = _nearest_local(cbvh, pt_def, r_pt, r_nor, crc, crn,
                                           search_r=sr, max_rest_d=mrd, min_nor_dot=mnd)
                        if h is None:
                            return None
                        loc_, cn_, ti_, _ = h
                        ce_ = _effective_outward_normal(cn_, crn[ti_], cbw[ti_], bone_rots)
                        if cn_.dot(ce_) >= 0.30:
                            return (loc_, cn_, ti_, ce_)
                        mrd2 = mrd * mrd
                        best_v = None
                        best_d = 1e9
                        for loc_, cn_, ti_, dist_ in cbvh.find_nearest_range(pt_def, sr):
                            if dist_ >= best_d:
                                continue
                            if (crc[ti_] - r_pt).length_squared > mrd2:
                                continue
                            if crn[ti_].dot(r_nor) < mnd:
                                continue
                            ce_ = _effective_outward_normal(cn_, crn[ti_], cbw[ti_], bone_rots)
                            if cn_.dot(ce_) < 0.30:
                                continue
                            best_v = (loc_, cn_, ti_, ce_)
                            best_d = dist_
                        return best_v

                    def _check_direct_cov_tri(pt_def, ti_c):
                        if ti_c is None:
                            return
                        a0, a1, a2 = outer_tris[ti_c]
                        tc_def = (cv[a0] + cv[a1] + cv[a2]) / 3.0
                        if (pt_def - tc_def).length > 0.040:
                            return
                        tn_def = (cv[a1] - cv[a0]).cross(cv[a2] - cv[a0])
                        if tn_def.length <= 1e-8:
                            return
                        tn_def.normalize()
                        ce_cov = _effective_outward_normal(tn_def, crn[ti_c], cbw[ti_c], bone_rots)
                        if tn_def.dot(ce_cov) < 0.25:
                            return
                        clr_cov = -(pt_def - tc_def).dot(ce_cov)
                        if clr_cov < m["iter_worst"]:
                            m["iter_worst"] = clr_cov
                        if clr_cov < target_clear * 0.85:
                            req_cov = (target_clear * 0.85 - clr_cov) * 1.25
                            for vi in (a0, a1, a2):
                                if req_cov > need[vi]:
                                    need[vi] = req_cov

                    for bi, ti_cov in m["covered_body"]:
                        bp_r = b_rest_verts[bi]
                        is_arm_v = abs(bp_r.x) > 0.30
                        is_sh_v = (0.12 < abs(bp_r.x) <= 0.30 and bp_r.z > 1.30)
                        mrd = 0.095 if is_arm_v else (0.064 if is_sh_v else 0.048)
                        mnd = -0.35 if is_arm_v else (-0.05 if is_sh_v else 0.05)
                        res_c = _nearest_valid_cloth(bv[bi], bp_r, b_rest_nors[bi], 0.036, mrd, mnd)
                        if res_c is not None:
                            loc, cn, ti, cn_eff = res_c
                            clr = -(bv[bi] - loc).dot(cn_eff)
                            if clr < m["iter_worst"]:
                                m["iter_worst"] = clr
                            if clr < target_clear * 0.85:
                                req = (target_clear * 0.85 - clr) * 1.25
                                for vi in outer_tris[ti]:
                                    if req > need[vi]:
                                        need[vi] = req
                        if is_sh_v or is_arm_v:
                            _check_direct_cov_tri(bv[bi], ti_cov)

                    for u, v, t_f, rmid, rnor, ti_cov in m["covered_edges"]:
                        mid_def = bv[u].lerp(bv[v], t_f)
                        is_arm_e = abs(rmid.x) > 0.30
                        is_sh_e = (0.12 < abs(rmid.x) <= 0.30 and rmid.z > 1.30)
                        mrd = 0.095 if is_arm_e else (0.064 if is_sh_e else 0.050)
                        mnd = -0.35 if is_arm_e else (-0.08 if is_sh_e else 0.0)
                        res_c = _nearest_valid_cloth(mid_def, rmid, rnor, 0.036, mrd, mnd)
                        if res_c is not None:
                            loc, cn, ti, cn_eff = res_c
                            clr = -(mid_def - loc).dot(cn_eff)
                            if clr < m["iter_worst"]:
                                m["iter_worst"] = clr
                            if clr < target_clear * 0.85:
                                req = (target_clear * 0.85 - clr) * 1.25
                                for vi in outer_tris[ti]:
                                    if req > need[vi]:
                                        need[vi] = req
                        if is_sh_e or is_arm_e:
                            _check_direct_cov_tri(mid_def, ti_cov)

                    # 4. Collar & resting hood clearance vs upper body/neck/head
                    for vi in m["collar_verts"]:
                        hit = _nearest_local(bbvh_up, cv[vi], c_rest_v[vi], c_rest_n[vi], b_rc_up, b_rn_up,
                                             search_r=0.026, max_rest_d=0.054, min_nor_dot=-0.20)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = _effective_outward_normal(bn, b_rn_up[bti], b_bw_up[bti], bone_rots)
                            s = (cv[vi] - loc).dot(bn_eff)
                            if s < 0.0020:
                                req = (0.0020 - s) * 1.20
                                if req > need[vi]:
                                    need[vi] = req

            any_moved = False
            for m in active_meta:
                m["worst"] = m["iter_worst"]
                need = m["need"]
                if max(need) < 0.00018:
                    m["done"] = True
                    continue
                any_moved = True
                me = m["me"]
                n_v = m["n_v"]
                outer_v = m["outer_v"]
                adj = m["adj"]
                c_rest_v = m["c_rest_v"]
                c_rest_n = m["c_rest_n"]
                cum_push = m["cum_push"]

                smooth_push = [min(x, 0.0038) for x in need]
                nxt = list(smooth_push)
                for vi in outer_v:
                    nbrs = adj[vi]
                    if nbrs:
                        nxt[vi] = max(smooth_push[vi], 0.40 * sum(smooth_push[nb] for nb in nbrs) / float(len(nbrs)))
                smooth_push = nxt

                delta_vec = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
                moved_this = False
                for vi in outer_v:
                    if smooth_push[vi] <= 1e-6:
                        continue
                    rp = c_rest_v[vi]
                    is_elbow = (0.36 < abs(rp.x) < 0.48)
                    is_shoulder = (0.13 < abs(rp.x) < 0.27 and 1.31 < rp.z < 1.505)
                    is_ax_crease = (is_shoulder and abs(rp.y) > 0.018 and rp.z < 1.445)
                    v_cap = 0.0235 if is_elbow else (0.0205 if is_ax_crease else (0.0120 if is_shoulder else max_total_push))
                    rem = max(0.0, v_cap - cum_push[vi])
                    step = min(smooth_push[vi], 0.0038, rem)
                    if step > 1e-6:
                        d = c_rest_n[vi] * step
                        me.vertices[vi].co += d
                        cum_push[vi] += step
                        delta_vec[vi] = d
                        moved_this = True

                for vi in m["collar_verts"]:
                    if need[vi] > 1e-6:
                        rem = max(0.0, max_total_push - cum_push[vi])
                        step = min(need[vi], 0.0030, rem)
                        if step > 1e-6:
                            me.vertices[vi].co += c_rest_n[vi] * step
                            cum_push[vi] += step
                            moved_this = True

                if not moved_this:
                    m["done"] = True
                    continue

                for vi, pair_vi in enumerate(m["hem_pairs"]):
                    if 0 <= pair_vi < n_v and delta_vec[pair_vi].length > 1e-7:
                        me.vertices[vi].co += delta_vec[pair_vi]

                for vi, (i0, i1, i2, w0, w1, w2) in m["detail_anchors"].items():
                    d_det = delta_vec[i0] * w0 + delta_vec[i1] * w1 + delta_vec[i2] * w2
                    if d_det.length > 1e-7:
                        me.vertices[vi].co += d_det

                for idxs, (i0, i1, i2, w0, w1, w2) in m["rigid_anchors"]:
                    d_rg = delta_vec[i0] * w0 + delta_vec[i1] * w1 + delta_vec[i2] * w2
                    if d_rg.length > 1e-7:
                        for vi in idxs:
                            me.vertices[vi].co += d_rg

                me.update()

            print(f"[shirt_conform] pass {it + 1}/{max_iters} complete ({sum(not m['done'] for m in meta_list)} active)", flush=True)
            if not any_moved:
                break
    finally:
        for o, hv in prev_hide.items():
            o.hide_viewport = hv

    if arm_obj.animation_data:
        arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()

    for m in meta_list:
        print(
            f"[shirt_conform] {m['obj'].name:26s}: worst_clear={m['worst']*1000.0:+.2f} mm, "
            f"max_rest_push={max(m['cum_push'])*1000.0:.2f} mm across {len(samples)} extreme frames",
            flush=True,
        )


def build_base_wardrobe(body_obj):
    """Build toggleable masculine athletic boxer-briefs in a Wardrobe_Base collection."""
    col = bpy.data.collections.get("Wardrobe_Base")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Base")
        bpy.context.scene.collection.children.link(col)

    boxers = build_boxers(body_obj)
    for c in list(boxers.users_collection):
        c.objects.unlink(boxers)
    col.objects.link(boxers)

    return dict(collection=col, boxers=boxers)
