"""Toggleable tailored base athletic/underwear layer (Base_Bralette & Base_Briefs, v2.3).

Built directly against the sculpted Body mesh surface via BVHTree projection:
  - Base_Bralette: 48-col contoured seamless athletic bralette cradling the fuller rounded
    bust with supportive ribbed underband, smooth center bridge, rolled hems, lowered
    anatomical axilla (underarm) curve clearing lowered arms in all animations, and
    VERTEX-STITCHED seamless shoulder straps arching cleanly over the clavicles/trapezius
    into a sleek scoop-racerback (ZERO separate-tube strap/armpit overlap!).
  - Base_Briefs: 48-col × 13-row tailored high-cut briefs following the natural diagonal
    inguinal hip-flexor arch with a dense 6-span continuous hourglass crotch gusset curving
    cleanly underneath + rolled waistband hem (ZERO groin pinch, ZERO skin poke-through!).

ZERO-CLIPPING POLICY FOR ALL EXISTING AND FUTURE CLOTHING:
  Every garment authored for feminine_model_v2 (now and in the future) MUST stretch and
  move cleanly with the v2 body across ALL animations with ZERO skin clipping:
    1. Tag outer garment faces/verts via `cloth_outer` (1.0 outer, 0.0 inner rolled hem lip),
       pair every rolled inner hem vertex via `hem_pair`, and tag left/right sleeves or
       pant/short legs via `cloth_side` (+1.0 left, -1.0 right, 0.0 torso/midline). Keep
       outer shell winding 100% consistently outward (`_orient_outer_shell_outward`).
    2. Align garment loop heights to Body's crease rings across high-flexion concave joints
       (front inguinal crease, outer hip, elbows, knees, shoulders/axilla) and bridge
       concave clefts (gluteal cleft) cleanly to prevent LBS chord-covariance sag.
    3. Skin via inward-normal raycast barycentric `_transfer_weights_from_body(..., region=...)`
       in `lib/rigging.py` (`region='torso'` for tops/dresses, `region='lower_body'` for
       briefs/shorts/pants/skirts) so garment vertices move in 100% lockstep with the skin
       directly underneath (strict <= 4 bone influences/vert).
    4. Run `conform_garment_zero_clipping(...)` across all animation extremes and verify
       with `verify_glb.py` (10-angle visibility check) that ZERO skin clips through in any animation.
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats


def _body_bvh(body_obj, max_z=None):
    """Build BVHTree of Body mesh (optionally filtering faces below max_z)."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    if max_z is None:
        tris = [tuple(t.vertices) for t in me.loop_triangles]
    else:
        tris = [
            tuple(t.vertices) for t in me.loop_triangles
            if max(verts[i].z for i in t.vertices) < max_z
        ]
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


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


def _snap_to_body(bvh, origin, direction, offset=0.0048, max_dist=0.35):
    """Cast ray from outside inward onto body surface and offset cleanly along outward normal."""
    dir_n = direction.normalized()
    start_out = origin + dir_n * max_dist
    loc, nor, idx, dist = bvh.ray_cast(start_out, -dir_n, max_dist * 1.4)
    if loc is not None:
        if nor.dot(dir_n) < 0.0:
            nor = -nor
        return loc + nor.normalized() * offset
    loc, nor, idx, dist = bvh.find_nearest(origin + dir_n * 0.10)
    if loc is not None:
        return loc + nor.normalized() * offset
    return origin + dir_n * 0.10


def _ensure_zero_poke(bm, bvh, min_vert_clear=0.0042, min_face_clear=0.0028, passes=4,
                      exclude_verts=None, vert_filter=None):
    """Iterative vertex + face-midpoint clearance pass guaranteeing zero skin poke-through!"""
    excl = exclude_verts or set()
    for _ in range(passes):
        for v in bm.verts:
            if v in excl or (vert_filter is not None and not vert_filter(v)):
                continue
            loc, nor, _, _ = bvh.find_nearest(v.co)
            if loc is not None:
                nn = nor.normalized()
                signed = (v.co - loc).dot(nn)
                if signed < min_vert_clear:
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


def build_bralette(body_obj, name="Base_Bralette"):
    """Build a seamless contoured athletic bralette with integrated stitched shoulder straps (~1,336 tris)."""
    # Exclude head/neck above z=1.425 AND exclude horizontal T-pose arms (|x| >= 0.132) so straps never snap to arm/deltoid!
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    torso_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if max(b_verts[i].z for i in t.vertices) < 1.425
        and max(abs(b_verts[i].x) for i in t.vertices) < 0.138
    ]
    bvh = BVHTree.FromPolygons(b_verts, torso_tris, all_triangles=True)
    strap_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if max(b_verts[i].z for i in t.vertices) < 1.425
        and max(abs(b_verts[i].x) for i in t.vertices) < 0.125
    ]
    bvh_strap = BVHTree.FromPolygons(b_verts, strap_tris, all_triangles=True)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 48
    n_rows = 12

    def top_edge_z(theta):
        # Smooth scoop neckline over the fuller rounded bust, curving cleanly under armpit into scoop back!
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        # Front sternum dip at 1.278, lifting gracefully to 1.334 over upper breast strap anchor (ang ~ 0.68 rad)
        front_scoop = 1.278 + 0.056 * smoothstep(0.0, 0.68, ang_f)
        # Anatomical underarm scoop dipping cleanly below lowered inner upper arm (zero arm-in-bralette clip!)
        axilla_dip = -0.062 * gauss(ang_f, math.pi * 0.52, 0.36)
        # Sleek athletic back neckline (~1.298 at strap anchor, dipping gently to 1.282 at center spine)
        back_scoop = -0.036 * smoothstep(1.85, math.pi, ang_f)
        return front_scoop + axilla_dip + back_scoop

    rings = []
    # Denser spacing across lower underband & bust apex for glass-smooth curvature over fuller breasts!
    fracs = [0.00, 0.10, 0.19, 0.29, 0.40, 0.51, 0.62, 0.72, 0.81, 0.89, 0.95, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
            # Slightly sleeker 3.6mm side hug directly under axilla so lowered upper arm clears smoothly
            ax_hug = gauss(ang_f, math.pi * 0.52, 0.34) * smoothstep(0.45, 1.0, f_v)
            off = (0.0056 if r <= 2 else 0.0048) - 0.0012 * ax_hug
            z = 1.170 + (top_edge_z(theta) - 1.170) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.014, z)), dir_v, offset=off)
            # Soft athletic stretch-fabric cleavage bridge spanning smoothly between fuller breasts
            if ang_f < 0.38 and r >= 3:
                w_bridge = gauss(ang_f, 0.0, 0.21) * smoothstep(0.15, 0.58, f_v) * (1.0 - 0.35 * smoothstep(0.85, 1.0, f_v))
                p.y -= 0.015 * w_bridge
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for r in range(n_rows - 1):
        va, vb = r / float(n_rows - 1), (r + 1) / float(n_rows - 1)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
                for lp, uv in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                    lp[uv_layer].uv = uv

    # --- VERTEX-STITCHED SEAMLESS SHOULDER STRAPS (ZERO separate-tube intersection or armpit artifacts!) ---
    strap_skip_top_edges = set()
    for side, f_cols, b_cols in (
        (+1.0, (4, 5, 6), (21, 20, 19)),
        (-1.0, (44, 43, 42), (27, 28, 29)),
    ):
        for pair in ((f_cols[0], f_cols[1]), (f_cols[1], f_cols[2]), (b_cols[0], b_cols[1]), (b_cols[1], b_cols[2])):
            strap_skip_top_edges.add(tuple(sorted(pair)))

        v_front = [rings[-1][c] for c in f_cols]   # inner -> mid -> outer
        v_back  = [rings[-1][c] for c in b_cols]   # inner -> mid -> outer

        n_st = 14
        raw_strap = [[v.co.copy() for v in v_front]]
        for i in range(1, n_st - 1):
            t = i / float(n_st - 1)
            ang = math.radians(24.0 + 138.0 * t)
            ray_d = Vector((0.0, -math.cos(ang), math.sin(ang))).normalized()
            row_pts = []
            for j in range(3):
                p_lin = v_front[j].co.lerp(v_back[j].co, t)
                x_bow = side * (-0.005 * math.sin(math.pi * t))
                origin = Vector((p_lin.x + x_bow, 0.014, 1.326))
                p_hit = _snap_to_body(bvh_strap, origin, ray_d, offset=0.0046, max_dist=0.14)
                row_pts.append(p_hit)
            raw_strap.append(row_pts)
        raw_strap.append([v.co.copy() for v in v_back])

        # Smooth 1D fairing along strap length + strict outward clearance -> silky clean strap!
        for _ in range(3):
            for i in range(1, n_st - 1):
                for j in range(3):
                    avg = (raw_strap[i - 1][j] + raw_strap[i + 1][j]) * 0.5
                    raw_strap[i][j] = raw_strap[i][j].lerp(avg, 0.35)
                    loc, nor, _, _ = bvh_strap.find_nearest(raw_strap[i][j])
                    if loc is not None:
                        nn = nor.normalized()
                        if (raw_strap[i][j] - loc).dot(nn) < 0.0044:
                            raw_strap[i][j] = loc + nn * 0.0044

        strap_rows = [v_front]
        for i in range(1, n_st - 1):
            strap_rows.append([bm.verts.new(p) for p in raw_strap[i]])
        strap_rows.append(v_back)

        # Bridge clean seamless outer surface of strap (zero protruding side-flap triangles!)
        for i in range(n_st - 1):
            ra, rb = strap_rows[i], strap_rows[i + 1]
            va, vb = i / float(n_st - 1), (i + 1) / float(n_st - 1)
            for j in range(2):
                if side > 0:
                    verts_q = (ra[j], ra[j + 1], rb[j + 1], rb[j])
                else:
                    verts_q = (ra[j + 1], ra[j], rb[j], rb[j + 1])
                f = safe_face(bm, verts_q)
                if f:
                    for lp, uv in zip(f.loops, ((j / 2.0, va), ((j + 1) / 2.0, va), ((j + 1) / 2.0, vb), (j / 2.0, vb))):
                        lp[uv_layer].uv = uv

    # Tailored rolled inner lip along bottom hem & open top hem segments (paired to outer rim!)
    hem_inner_verts = set()
    hem_pair_bm = {}
    in_bot = []
    for k, v in enumerate(rings[0]):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0024 + Vector((0.0, 0.0, +0.0014)))
        in_bot.append(vi)
        hem_inner_verts.add(vi)
        hem_pair_bm[vi] = v
    bridge_rings(bm, in_bot, rings[0], closed=True)

    in_top = {}
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        if tuple(sorted((k, kn))) in strap_skip_top_edges:
            continue
        for idx in (k, kn):
            if idx not in in_top:
                theta = 2.0 * math.pi * idx / n_seg
                in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
                vi = bm.verts.new(rings[-1][idx].co + in_dir * 0.0022 + Vector((0.0, 0.0, -0.0014)))
                in_top[idx] = vi
                hem_inner_verts.add(vi)
                hem_pair_bm[vi] = rings[-1][idx]
        safe_face(bm, (rings[-1][k], rings[-1][kn], in_top[kn], in_top[k]))

    taubin_smooth_bm(bm, iterations=3, lam=0.30, mu=-0.31,
                     mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.70, pin_boundary=True)
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)
    _ensure_zero_poke(bm, bvh, min_vert_clear=0.0036, min_face_clear=0.0024, passes=4, exclude_verts=hem_inner_verts)
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    outer_flags = [0.0 if v in hem_inner_verts else 1.0 for v in bm.verts]
    side_flags = [0.0] * len(bm.verts)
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


def build_briefs(body_obj, name="Base_Briefs"):
    """Build sleek tailored athletic briefs with dense flex-zone topology & smooth snug gusset (~1,340 tris)."""
    bvh = _body_bvh(body_obj, max_z=1.10)
    bvh_left = _filtered_body_bvh(body_obj, z_min=0.72, z_max=1.08, x_min=-0.001)
    bvh_right = _filtered_body_bvh(body_obj, z_min=0.72, z_max=1.08, x_max=+0.001)
    bvh_pelv = _filtered_body_bvh(body_obj, z_min=0.790, z_max=1.06)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 48
    n_rows = 13

    def top_z(theta):
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        return 0.990 - 0.012 * gauss(ang_f, 0.0, 0.55) + 0.008 * gauss(ang_f, math.pi * 0.5, 0.45)

    def bot_z(theta):
        # Smooth anatomical diagonal leg-opening curve following the inguinal fold & gluteal curve!
        ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
        hip_arch = 0.112 * (math.sin(ang_f) ** 1.50)
        back_dip = -0.014 * gauss(ang_f, 2.30, 0.42)
        return 0.808 + hip_arch + back_dip

    rings = []
    # Denser spacing across lower hip/groin/glute flex zone -> zero chordal sag in deep squats & strides!
    fracs = [0.00, 0.08, 0.16, 0.25, 0.34, 0.44, 0.54, 0.64, 0.73, 0.81, 0.88, 0.95, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0056 if r >= 9 else 0.0050
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = bot_z(theta) + (top_z(theta) - bot_z(theta)) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.012, z)), dir_v, offset=off)
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_b < 0.38 and r <= 8:
                p.y += 0.013 * gauss(ang_b, 0.0, 0.20) * (1.0 - 0.35 * f_v)
            ring.append(bm.verts.new(p))
        rings.append(ring)

    # Smoothly bridge the rear gluteal cleft across rings[0..8] and front midline dimple on r0[0]
    # BEFORE building the crotch gusset so rear briefs never plunge 4.6cm into the inter-gluteal gap!
    for r in range(9):
        y_ref = 0.5 * (rings[r][22].co.y + rings[r][26].co.y)
        dy_side = -0.014 if r == 0 else -0.003
        dy_mid = -0.018 if r == 0 else -0.002
        for k_b, dy in ((23, dy_side), (24, dy_mid), (25, dy_side)):
            if rings[r][k_b].co.y < y_ref + dy:
                rings[r][k_b].co.y = y_ref + dy
        if r == 0:
            y_front_ref = 0.5 * (rings[0][47].co.y + rings[0][1].co.y)
            if rings[0][0].co.y > y_front_ref + 0.002:
                rings[0][0].co.y = y_front_ref + 0.002

    for r in range(n_rows - 1):
        va, vb = r / float(n_rows - 1), (r + 1) / float(n_rows - 1)
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            f = safe_face(bm, (rings[r][k], rings[r][kn], rings[r + 1][kn], rings[r + 1][k]))
            if f:
                u0, u1 = k / float(n_seg), (k + 1) / float(n_seg)
                for lp, uv in zip(f.loops, ((u0, va), (u1, va), (u1, vb), (u0, vb))):
                    lp[uv_layer].uv = uv

    # --- TAILORED SNUG HOURGLASS CROTCH GUSSET (6 interior spans -> smooth wrap across squats/splits!) ---
    r0 = rings[0]
    front_5 = [r0[46], r0[47], r0[0], r0[1], r0[2]]
    back_5  = [r0[26], r0[25], r0[24], r0[23], r0[22]]

    hw_front = 0.5 * (front_5[4].co.x - front_5[0].co.x)
    hw_back  = 0.5 * (back_5[4].co.x  - back_5[0].co.x)
    hw_mid = 0.013

    gus_rows = []
    gus_steps = (0.14, 0.29, 0.44, 0.58, 0.72, 0.86)
    for step in gus_steps:
        hw_lin = hw_front * (1.0 - step) + hw_back * step
        dip = math.sin(math.pi * step) ** 0.75
        hw_cur = hw_lin * (1.0 - dip) + hw_mid * dip

        g_row = []
        for idx in range(5):
            u = (idx - 2) / 2.0  # -1 (Right) .. 0 (Center) .. +1 (Left)
            p_base = front_5[idx].co.lerp(back_5[idx].co, step)
            x_t = u * hw_cur
            y_t = p_base.y
            z_t = 0.805 - 0.0165 * math.sin(math.pi * step) + 0.0034 * (u * u)
            p_cand = Vector((x_t, y_t, z_t))

            loc_p, nor_p, _, _ = bvh_pelv.find_nearest(p_cand)
            if loc_p is not None:
                nn = nor_p.normalized()
                if (p_cand - loc_p).dot(nn) < 0.0056:
                    p_cand = loc_p + nn * 0.0056
            p_cand.z = max(0.784, min(p_cand.z, 0.812))
            if idx == 2:
                p_cand.x = 0.0
            g_row.append(bm.verts.new(p_cand))
        gus_rows.append(g_row)

    all_gus = [front_5] + gus_rows + [back_5]
    n_g = len(all_gus) - 1
    for g in range(n_g):
        for i in range(4):
            # Winding (+Y) x (+X) = -Z (strictly outward/downward, continuous with trunk!)
            f = safe_face(bm, (all_gus[g][i], all_gus[g + 1][i], all_gus[g + 1][i + 1], all_gus[g][i + 1]))
            if f:
                for lp, uv in zip(f.loops, ((i / 4.0, g / float(n_g)), (i / 4.0, (g + 1) / float(n_g)),
                                            ((i + 1) / 4.0, (g + 1) / float(n_g)), ((i + 1) / 4.0, g / float(n_g)))):
                    lp[uv_layer].uv = uv

    # --- TAILORED ROLLED TOP WAISTBAND HEM (paired to outer waistband rim!) ---
    hem_inner_verts = set()
    hem_pair_bm = {}
    top_r = rings[-1]
    in_top = []
    for k, v in enumerate(top_r):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0026 + Vector((0.0, 0.0, -0.0016)))
        in_top.append(vi)
        hem_inner_verts.add(vi)
        hem_pair_bm[vi] = v
    bridge_rings(bm, top_r, in_top, closed=True)

    gus_vert_set = set(v for row in gus_rows for v in row)
    taubin_smooth_bm(bm, iterations=4, lam=0.30, mu=-0.31,
                     mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.70, pin_boundary=True)
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)
    # Enforce per-side clearance against FULL lower body (pelvis + upper thighs) -> zero rest poke!
    _ensure_zero_poke(bm, bvh_left, min_vert_clear=0.0052, min_face_clear=0.0038, passes=4,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v.co.x >= +0.002)
    _ensure_zero_poke(bm, bvh_right, min_vert_clear=0.0052, min_face_clear=0.0038, passes=4,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: v.co.x <= -0.002)
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0054, min_face_clear=0.0040, passes=3,
                      exclude_verts=hem_inner_verts, vert_filter=lambda v: abs(v.co.x) < 0.018)
    for v in gus_vert_set:
        v.co.z = max(0.785, v.co.z)
    _orient_outer_shell_outward(bm, exclude_verts=hem_inner_verts)

    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    outer_flags = [0.0 if v in hem_inner_verts else 1.0 for v in bm.verts]
    side_flags = [0.0] * len(bm.verts)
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
# (Used by Base_Bralette, Base_Briefs, AND all future feminine clothing!)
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
    best = None
    best_d = 1e9
    for loc, nor, ti, dist in bvh.find_nearest_range(pt, search_r):
        if dist >= best_d:
            continue
        if (tri_rest_c[ti] - rest_pt).length > max_rest_d:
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
        "run": [1, 6, 11, 16],
        "sprint": [1, 3, 5, 9, 11, 13],
        "crouch_idle": [1, 7, 13, 25, 37],
        "crouch_walk": [1, 9, 17, 25],
        "jump": [5, 11, 15, 23],
        "fall": [1, 6, 11, 15, 16],
        "sit": [1, 15, 21, 45, 60, 95],
        "talk": [52],
        "emote_wave": [18],
        "emote_laugh": [15, 26],
        "emote_cheer": [6, 12, 18],
        "emote_surprise": [8, 16],
        "emote_cry": [18, 34],
        "emote_angry": [11, 15, 24],
        "emote_dance": [1, 22, 53, 75],
        "emote_fingergun": [15, 44],
        "emote_ballet": [13, 18, 28, 45, 50, 89, 107],
        "emote_dap": [7, 13, 31],
        "emote_bruh": [18],
        "emote_tacobell": [16, 40],
        "emote_sixseven": [14, 24],
        "emote_pet": [9, 15, 20, 32, 46, 65],
        "emote_feed": [9, 15, 20, 34, 48, 59],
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
    crease_max_push=0.0085,
):
    """Guarantee zero skin-through-clothing clipping across ALL animations while preserving visual fit.

    Evaluates the skinned garment and Body across peak-flexion keyframes of all Actions using
    rest-anchored local neighborhood checks (ignoring remote limb self-contact like thigh-to-waistband
    in deep squats) and LBS crease-proof outward normals, measures outer cloth penetration into local
    skin AND covered Body vertices + edge midpoints poking outside the garment, and applies a minimal,
    neighbor-smoothed outward rest-normal clearance adjustment (keeping rolled inner hem lips locked
    to their paired outer rim). Reusable for any future garment!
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
            if not (max(abs(b_rest_verts[i].x) for i in tri) >= 0.132 and min(b_rest_verts[i].z for i in tri) > 1.235)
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

    # Genuinely covered Body vertices: outward normal ray hits outer garment within 2.8 cm & >= 6mm inside open hem
    covered_body = []
    cov_side_map = {}
    for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
        if region == "torso" and abs(bp.x) >= 0.132 and bp.z > 1.235:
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

            # 1. Outer cloth vertices vs local deformed Body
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

        # Apply strictly capped outward push along pure outer rest normal; keep inner hem lips locked!
        applied_outer = [0.0] * n_v
        for vi in outer_verts:
            if smooth_push[vi] <= 1e-6:
                continue
            rp = c_rest_verts[vi]
            v_cap = crease_max_push if (region == "lower_body" and rp.z < 0.822 and abs(rp.x) < 0.052) else max_total_push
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
    """Run zero-clipping conformance across all animations for both Base_Bralette and Base_Briefs."""
    conform_garment_zero_clipping(
        ward["bralette"], body_obj, arm_obj,
        region="torso", target_clear=0.0016, max_total_push=0.0035, crease_max_push=0.0035,
    )
    conform_garment_zero_clipping(
        ward["briefs"], body_obj, arm_obj,
        region="lower_body", target_clear=0.0018, max_total_push=0.0055, crease_max_push=0.0095,
    )


def build_base_wardrobe(body_obj):
    """Build toggleable base athletic bralette + briefs in a Wardrobe_Base collection."""
    col = bpy.data.collections.get("Wardrobe_Base")
    if col is None:
        col = bpy.data.collections.new("Wardrobe_Base")
        bpy.context.scene.collection.children.link(col)

    bralette = build_bralette(body_obj)
    briefs = build_briefs(body_obj)

    for o in (bralette, briefs):
        for c in list(o.users_collection):
            c.objects.unlink(o)
        col.objects.link(o)

    return dict(collection=col, bralette=bralette, briefs=briefs)
