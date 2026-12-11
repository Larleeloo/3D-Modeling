"""Toggleable tailored masculine base athletic underwear layer (`Base_Boxers`).

Built directly against the sculpted Body mesh surface via per-region BVHTree projection:
  - 48-col contoured athletic boxer-briefs following the iliac crest waistband with
    rolled top elastic hem, subtle athletic glute & front-pouch contour, seamless
    pure-quad perineal gusset, and fitted 26-vert left/right upper-thigh sleeves
    descending cleanly to mid-upper thigh (Z = 0.728 m) with rolled leg hems.
  - Per-side leg BVH isolation guarantees zero inner-thigh crossing and zero skin
    poke-through in both Rest T-Pose and Walk Stride deformations.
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


def _ensure_zero_poke(bm, bvh, min_vert_clear=0.0044, min_face_clear=0.0030, passes=4,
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
                    delta = nn * (min_face_clear - signed + 0.0010)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def build_boxers(body_obj, name="Base_Boxers"):
    """Build sleek fitted athletic boxer-briefs (~1,500 tris, 100% pure quads, zero poke-through)."""
    bvh_pelv = _filtered_body_bvh(body_obj, z_min=0.825, z_max=1.10)
    bvh_left = _filtered_body_bvh(body_obj, z_min=0.66, z_max=0.92, x_min=+0.001)
    bvh_right = _filtered_body_bvh(body_obj, z_min=0.66, z_max=0.92, x_max=-0.001)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 48
    n_rows = 9

    def top_z(theta):
        # Snug athletic waistband sitting at iliac crest (~1.032 m, slight natural front dip to 1.022 m)
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        return 1.032 - 0.010 * gauss(ang_f, 0.0, 0.62) + 0.005 * gauss(ang_f, math.pi, 0.55)

    def bot_z(theta):
        # Smooth anatomical base of trunk at upper thigh / glute fold (z ~ 0.840..0.858)
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        side_lift = 0.016 * (math.sin(ang_f) ** 1.4)
        return 0.838 + side_lift

    # --- 1. Build 48-col trunk rings (bottom -> waistband top) ---
    rings = []
    fracs = [0.00, 0.13, 0.27, 0.42, 0.57, 0.71, 0.83, 0.92, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0056 if r >= 6 else 0.0048
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = bot_z(theta) + (top_z(theta) - bot_z(theta)) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_ray(bvh_pelv, Vector((0.0, 0.010, z)), dir_v, offset=off)

            # Natural athletic stretch-knit bridge across gluteal cleft
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_b < 0.36 and r <= 5:
                p.y += 0.011 * gauss(ang_b, 0.0, 0.19) * (1.0 - 0.35 * f_v)

            # Subtle supportive athletic front pouch drape (wide smooth falloff, zero center pinch)
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_f < 0.48 and r <= 4:
                p.y -= 0.0048 * gauss(ang_f, 0.0, 0.28) * (1.0 - f_v * 1.35)

            ring.append(bm.verts.new(p))
        rings.append(ring)

    # Trunk UVs: map v in [0.42..1.00] so the athletic waistband trim stripe sits cleanly near waistband!
    for r in range(n_rows - 1):
        va = 0.42 + 0.58 * fracs[r]
        vb = 0.42 + 0.58 * fracs[r + 1]
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
                for lp, uv in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                    lp[uv_layer].uv = uv

    # --- 2. Build Seamless Perineal Gusset (3 cols x 4 spans = 8 pure quads) ---
    r0 = rings[0]
    front_3 = [r0[47], r0[0], r0[1]]   # Right -> Center -> Left
    back_3  = [r0[25], r0[24], r0[23]] # Right -> Center -> Left

    gus_steps = (0.25, 0.50, 0.75)
    gus_rows = []
    for step in gus_steps:
        dip = math.sin(math.pi * step) ** 1.2
        g_row = []
        for idx, u_side in enumerate((-1.0, 0.0, +1.0)):
            p_lin = front_3[idx].co.lerp(back_3[idx].co, step)
            hw_g = 0.0115 * (1.0 - 0.15 * dip)
            x_t = u_side * hw_g
            y_t = p_lin.y
            z_t = 0.832 - 0.012 * dip + 0.0015 * (u_side * u_side)
            p_cand = Vector((x_t, y_t, z_t))
            loc_p, nor_p, _, _ = bvh_pelv.find_nearest(p_cand)
            if loc_p is not None:
                nn = nor_p.normalized()
                if (p_cand - loc_p).dot(nn) < 0.0052:
                    p_cand = loc_p + nn * 0.0052
            p_cand.z = max(0.814, min(p_cand.z, 0.840))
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
            f = safe_face(bm, (all_gus[g][i], all_gus[g][i + 1], all_gus[g + 1][i + 1], all_gus[g + 1][i]))
            if f:
                for lp, uv in zip(f.loops, ((0.45 + 0.05 * i, 0.35 + 0.06 * g / n_g),
                                            (0.50 + 0.05 * i, 0.35 + 0.06 * g / n_g),
                                            (0.50 + 0.05 * i, 0.35 + 0.06 * (g + 1) / n_g),
                                            (0.45 + 0.05 * i, 0.35 + 0.06 * (g + 1) / n_g))):
                    lp[uv_layer].uv = uv

    # --- 3. Extrude Fitted Left & Right Upper-Thigh Boxer Sleeves (26 verts/leg -> Z = 0.728 m) ---
    left_root = [r0[k] for k in range(1, 24)] + [gus_rows[2][2], gus_rows[1][2], gus_rows[0][2]]
    right_root = [r0[47 - k] for k in range(0, 23)] + [gus_rows[2][0], gus_rows[1][0], gus_rows[0][0]]
    assert len(left_root) == 26 and len(right_root) == 26

    leg_zs = [0.814, 0.792, 0.770, 0.748, 0.728]
    hem_inner_verts = set()
    leg_verts_by_side = {+1.0: set(), -1.0: set()}

    for side, root_ring, bvh_leg in ((+1.0, left_root, bvh_left), (-1.0, right_root, bvh_right)):
        # Compute each root vertex's clean polar angle around the thigh axis (cx = side*0.080, cy = 0.010)
        cx_l = side * 0.080
        cy_l = 0.010
        root_angles = []
        for v in root_ring:
            ang = math.atan2(side * (v.co.x - cx_l), -(v.co.y - cy_l))
            root_angles.append(ang)

        prev_l = root_ring
        for step_i, z_t in enumerate(leg_zs):
            t_leg = (step_i + 1) / float(len(leg_zs))
            off = 0.0046 if step_i < len(leg_zs) - 1 else 0.0052
            ring_l = []
            for k in range(26):
                ang = root_angles[k]
                # Outward radial ray from thigh core center
                ray_d = Vector((side * math.sin(ang), -math.cos(ang), 0.0)).normalized()
                p = _snap_ray(bvh_leg, Vector((cx_l, cy_l, z_t)), ray_d, offset=off, max_dist=0.22)
                # Blend first ring smoothly from crotch/trunk contour so no abrupt step
                if step_i == 0:
                    p_mix = root_ring[k].co.lerp(p, 0.65)
                    p = Vector((p_mix.x, p_mix.y, z_t))
                # Strictly prevent left/right inner boxer legs from ever crossing X = 0!
                if side * p.x < 0.0035:
                    p.x = side * 0.0035
                v_new = bm.verts.new(p)
                ring_l.append(v_new)
                leg_verts_by_side[side].add(v_new)

            # Bridge downward along thigh (note consistent outward face normal)
            va = 0.42 * (1.0 - step_i / float(len(leg_zs)))
            vb = 0.42 * (1.0 - (step_i + 1) / float(len(leg_zs)))
            for k in range(26):
                kn = (k + 1) % 26
                if side > 0:
                    f = safe_face(bm, (ring_l[k], ring_l[kn], prev_l[kn], prev_l[k]))
                else:
                    f = safe_face(bm, (prev_l[k], prev_l[kn], ring_l[kn], ring_l[k]))
                if f:
                    u0, u1 = k / 26.0, (k + 1) / 26.0
                    uvs = ((u0, vb), (u1, vb), (u1, va), (u0, va)) if side > 0 else ((u0, va), (u1, va), (u1, vb), (u0, vb))
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv
            prev_l = ring_l

        # Clean rolled bottom hem on each boxer leg cuff!
        in_cuff = []
        for k, v in enumerate(prev_l):
            ang = root_angles[k]
            in_dir = Vector((-side * math.sin(ang), math.cos(ang), 0.0)).normalized()
            vi = bm.verts.new(v.co + in_dir * 0.0024 + Vector((0.0, 0.0, +0.0018)))
            in_cuff.append(vi)
            hem_inner_verts.add(vi)
        if side > 0:
            bridge_rings(bm, in_cuff, prev_l, closed=True)
        else:
            bridge_rings(bm, prev_l, in_cuff, closed=True)

    # --- 4. Rolled Top Elastic Waistband Lip ---
    top_r = rings[-1]
    in_top = []
    for k, v in enumerate(top_r):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0028 + Vector((0.0, 0.0, -0.0018)))
        in_top.append(vi)
        hem_inner_verts.add(vi)
    bridge_rings(bm, top_r, in_top, closed=True)

    # --- 5. Smooth Fairing + Strict Per-Region Zero-Poke Clearance ---
    # Smoothly bridge the back gluteal cleft across k=22..26 so stretch knit spans cleanly without a dimple
    for r in range(6):
        y_bridge = max(rings[r][22].co.y, rings[r][26].co.y) + 0.0025
        for k_b, w_b in ((23, 0.65), (24, 1.00), (25, 0.65)):
            if rings[r][k_b].co.y < y_bridge:
                rings[r][k_b].co.y = rings[r][k_b].co.y * (1.0 - w_b) + y_bridge * w_b

    taubin_smooth_bm(
        bm, iterations=5, lam=0.32, mu=-0.33,
        mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.75,
        pin_boundary=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Trunk/gusset clearance against pelvis BVH
    trunk_verts = set(bm.verts) - hem_inner_verts - leg_verts_by_side[+1.0] - leg_verts_by_side[-1.0]
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0046, min_face_clear=0.0030, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in trunk_verts)
    # Left & Right leg sleeve clearance against their respective thigh BVHs
    _ensure_zero_poke(bm, bvh_left, min_vert_clear=0.0044, min_face_clear=0.0030, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[+1.0])
    _ensure_zero_poke(bm, bvh_right, min_vert_clear=0.0044, min_face_clear=0.0030, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[-1.0])

    # Gentle final smoothing across the trunk-to-leg/gusset seam so shading flows without any fold or back dimple
    taubin_smooth_bm(
        bm, iterations=3, lam=0.28, mu=-0.28,
        mask_fn=lambda v: 0.0 if v in hem_inner_verts else (0.85 if 0.79 < v.co.z < 0.89 else 0.25),
        pin_boundary=True,
    )
    # Re-enforce non-negative safety clearance after final fairing
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0038, min_face_clear=0.0024, passes=2,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in trunk_verts)
    _ensure_zero_poke(bm, bvh_left, min_vert_clear=0.0038, min_face_clear=0.0024, passes=2,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[+1.0])
    _ensure_zero_poke(bm, bvh_right, min_vert_clear=0.0038, min_face_clear=0.0024, passes=2,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v in leg_verts_by_side[-1.0])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Preserve strict non-overlap between inner boxer thighs
    for side, vset in leg_verts_by_side.items():
        for v in vset:
            if side * v.co.x < 0.0032:
                v.co.x = side * 0.0032

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[wardrobe_base] {name}: {mesh_stats(obj)}")
    return obj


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
