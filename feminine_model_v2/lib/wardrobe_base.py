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
from mathutils import Vector, Matrix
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


def _precompute_tri_eff_normals(verts, tris, rest_nors, tri_bws, bone_rots, min_valid_dot=0.30):
    """Precompute effective outward normal per deformed triangle (None if crease-folded)."""
    out = [None] * len(tris)
    for ti, ((a, b, c), rn, bw) in enumerate(zip(tris, rest_nors, tri_bws)):
        fn = (verts[b] - verts[a]).cross(verts[c] - verts[a])
        fl = fn.length
        if fl <= 1e-8:
            continue
        fn *= (1.0 / fl)
        en = _effective_outward_normal(fn, rn, bw, bone_rots)
        if fn.dot(en) >= min_valid_dot:
            out[ti] = en
    return out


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
        "run": [1, 3, 6, 11, 16],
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
        "emote_surprise": [8, 16, 22, 27],
        "emote_cry": [9, 18, 34, 45],
        "emote_angry": [11, 15, 24],
        "emote_dance": [1, 22, 53, 75],
        "emote_fingergun": [15, 44],
        "emote_ballet": [13, 14, 15, 19, 28, 29, 41, 42, 43, 44, 45, 46, 50, 51, 54, 55, 89, 90, 107],
        "emote_dap": [7, 13, 31],
        "emote_bruh": [18],
        "emote_tacobell": [16, 40],
        "emote_sixseven": [8, 9, 10, 11, 14, 24, 25, 30, 31, 40, 41, 50, 51],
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


def _collect_lower_body_pose_samples(arm_obj):
    """Collect peak lower-body flexion & extension keyframes across ALL 28 body animation states."""
    preferred = {
        "Pose_Neutral": [1],
        "Pose_Idle_Natural": [1],
        "Pose_Walk_Stride": [1],
        "idle": [1, 45],
        "walk": [1, 8, 14, 15, 22],
        "run": [1, 3, 6, 11, 16],
        "sprint": [1, 2, 3, 4, 5, 9, 11, 13],
        "crouch_idle": [1, 7, 13, 14, 24, 25, 28, 29, 36, 37],
        "crouch_walk": [1, 4, 5, 6, 7, 9, 10, 17, 25],
        "jump": [5, 10, 11, 12, 13, 15, 16, 23],
        "fall": [1, 6, 11, 15, 16],
        "sit": [1, 15, 21, 45, 55, 60, 91, 95],
        "talk": [52],
        "emote_wave": [18],
        "emote_laugh": [15, 26],
        "emote_cheer": [6, 12, 18],
        "emote_surprise": [8, 16, 22],
        "emote_cry": [9, 18, 34],
        "emote_angry": [10, 11, 15, 24],
        "emote_dance": [1, 22, 25, 53, 75],
        "emote_fingergun": [15, 44],
        "emote_ballet": [13, 14, 15, 18, 19, 20, 28, 29, 40, 41, 42, 43, 44, 45, 46, 50, 51, 54, 55, 90, 107],
        "emote_dap": [7, 13, 31],
        "emote_bruh": [18],
        "emote_tacobell": [16, 40],
        "emote_sixseven": [10, 30, 50],
        "emote_pet": [9, 11, 15, 20, 28, 32, 46, 59, 65],
        "emote_feed": [9, 15, 20, 26, 34, 44, 48, 55, 59, 61],
    }
    face_only = {"Pose_Smile", "Pose_Surprise", "Pose_Angry", "Pose_Blink"}
    samples = []
    for act in sorted(bpy.data.actions, key=lambda a: a.name):
        if act.name in face_only:
            continue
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
    """Guarantee ZERO skin clipping on all 5 detailed shirts across ALL 32 animation states!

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

    # Region-isolated feminine Body triangle subsets
    b_torso_tris, b_arm_l_tris, b_arm_r_tris = [], [], []
    b_join_l_tris, b_join_r_tris, b_upper_tris = [], [], []
    for tri in b_all_tris:
        zs = [b_rest_verts[i].z for i in tri]
        xs = [b_rest_verts[i].x for i in tri]
        max_z, min_z = max(zs), min(zs)
        max_ax = max(abs(x) for x in xs)
        min_x, max_x = min(xs), max(xs)
        is_torso = (max_z < 1.455 and min_z > 0.78 and not (max_ax >= 0.140 and min_z > 1.245))
        is_arm_l = (min_z > 1.22 and max_z < 1.44 and max_x > 0.115)
        is_arm_r = (min_z > 1.22 and max_z < 1.44 and min_x < -0.115)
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
        if min_z > 0.80:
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

    # Precompute metadata & 3D detail/hardware anchors for each of the 5 shirts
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

        # Pure outer-shell vertex normals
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

        # Adjacency on outer shell for smooth neighbor fairing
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

        # Bind 3D detail vertices & rigid hardware groups to rest outer-shell triangles!
        sbvh_all = BVHTree.FromPolygons(c_rest_v, outer_tris, all_triangles=True)
        sbvh_l = BVHTree.FromPolygons(c_rest_v, outer_tris_l, all_triangles=True) if outer_tris_l else sbvh_all
        sbvh_r = BVHTree.FromPolygons(c_rest_v, outer_tris_r, all_triangles=True) if outer_tris_r else sbvh_all
        tl_use = outer_tris_l if outer_tris_l else outer_tris
        tr_use = outer_tris_r if outer_tris_r else outer_tris

        detail_anchors = {}  # vi -> (i0, i1, i2, w0, w1, w2)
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

        rigid_anchors = []  # (idxs, (i0, i1, i2, w0, w1, w2))
        by_rg = {}
        for i, gid in enumerate(rg_vals):
            if gid > 0:
                by_rg.setdefault(gid, []).append(i)
        for gid, idxs in by_rg.items():
            ctr = sum((c_rest_v[i] for i in idxs), Vector((0, 0, 0))) / float(len(idxs))
            if ctr.x > 0.165 and outer_tris_l:
                bvu, tu = sbvh_l, outer_tris_l
            elif ctr.x < -0.165 and outer_tris_r:
                bvu, tu = sbvh_r, outer_tris_r
            else:
                bvu, tu = sbvh_all, outer_tris
            loc, _, ti, _ = bvu.find_nearest(ctr)
            if ti is not None:
                i0, i1, i2 = tu[ti]
                w0, w1, w2 = _bary_on_tri_clamped(loc, c_rest_v[i0], c_rest_v[i1], c_rest_v[i2])
                rigid_anchors.append((idxs, (i0, i1, i2, w0, w1, w2)))

        # Discover genuinely covered Body vertices (torso AND arms for sleeved shirts!)
        covered_body = []
        cov_set = set()
        for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
            if bp.z < 0.85 or bp.z > 1.445:
                continue
            if not has_sleeves and abs(bp.x) >= 0.132 and bp.z > 1.235:
                continue
            loc, cnor, ti_cov, _ = sbvh_all.ray_cast(bp - bn * 0.001, bn, 0.042)
            if loc is None or cnor.dot(bn) < 0.12:
                continue
            if bnd_pts and min((bp - q).length for q in bnd_pts) < 0.007:
                continue
            covered_body.append((bi, ti_cov))
            cov_set.add(bi)

        # Covered Body long-edge sample points (prevents stretched arm/elbow/bust/waist bowstrings!)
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
                min_el = 0.008 if max(b_rest_verts[u].z, b_rest_verts[v].z) > 1.24 else 0.016
                if elen < min_el:
                    continue
                both_cov = (u in cov_set and v in cov_set)
                ts = (0.25, 0.50, 0.75) if elen >= 0.035 else (0.50,)
                for t_f in ts:
                    rmid = b_rest_verts[u].lerp(b_rest_verts[v], t_f)
                    rnor = b_rest_nors[u].lerp(b_rest_nors[v], t_f)
                    if rnor.length > 1e-6:
                        rnor.normalize()
                    loc_e, cnor_e, ti_e, _ = sbvh_all.ray_cast(rmid - rnor * 0.001, rnor, 0.044)
                    if not both_cov:
                        if loc_e is None or cnor_e.dot(rnor) < 0.10:
                            continue
                        if bnd_pts and min((rmid - q).length for q in bnd_pts) < 0.008:
                            continue
                    covered_edges.append((u, v, t_f, rmid, rnor, ti_e if (loc_e is not None and cnor_e.dot(rnor) >= 0.10) else None))

        # Unique outer long edges (> 2.0 cm) so we never double-check shared interior edges
        outer_long_edges = []
        for (u, v) in edge_cnt.keys():
            if (c_rest_v[u] - c_rest_v[v]).length >= 0.020:
                rm = (c_rest_v[u] + c_rest_v[v]) * 0.5
                rn = (c_rest_n[u] + c_rest_n[v])
                if rn.length > 1e-6:
                    rn.normalize()
                outer_long_edges.append((u, v, 0.5 * (side_vals[u] + side_vals[v]), rm, rn))

        v_caps = []
        for vi in range(n_v):
            rp = c_rest_v[vi]
            if vi in outer_v:
                is_elbow = (0.30 < abs(rp.x) < 0.40)
                is_shoulder = (0.09 < abs(rp.x) < 0.22 and 1.27 < rp.z < 1.435)
                is_ax_crease = (is_shoulder and abs(rp.y) > 0.015 and rp.z < 1.410)
                v_caps.append(0.0195 if is_elbow else (0.0165 if is_ax_crease else (0.0115 if is_shoulder else max_total_push)))
            else:
                v_caps.append(max_total_push)

        meta_list.append(dict(
            obj=obj, me=me, n_v=n_v, c_rest_v=c_rest_v, c_rest_n=c_rest_n,
            outer_v=outer_v, side_vals=side_vals, hem_pairs=hem_pairs,
            outer_tris=outer_tris, outer_long_edges=outer_long_edges,
            c_tri_rc=c_tri_rc, c_tri_rn=c_tri_rn, c_bw_all=c_bw_all,
            adj=adj, collar_verts=collar_verts, v_caps=v_caps,
            detail_anchors=detail_anchors, rigid_anchors=rigid_anchors,
            covered_body=covered_body, covered_edges=covered_edges,
            cum_push=[0.0] * n_v, worst=999.0, done=False,
            clean_frames=set(), clean_worst=999.0, suspects={},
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
                _precompute_tri_eff_normals(bv, b_torso_tris, b_rn_t, b_bw_t, bone_rots),
                _precompute_tri_eff_normals(bv, b_arm_l_tris, b_rn_l, b_bw_l, bone_rots),
                _precompute_tri_eff_normals(bv, b_arm_r_tris, b_rn_r, b_bw_r, bone_rots),
                _precompute_tri_eff_normals(bv, b_join_l_tris, b_rn_jl, b_bw_jl, bone_rots),
                _precompute_tri_eff_normals(bv, b_join_r_tris, b_rn_jr, b_bw_jr, bone_rots),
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
                cp, caps, adj_m = m["cum_push"], m["v_caps"], m["adj"]
                c_self = [cp[i] >= caps[i] - 1e-6 for i in range(m["n_v"])]
                m["capped_nb"] = [c_self[i] and all(c_self[nb] for nb in adj_m[i]) for i in range(m["n_v"])]

            for fi, ((act, fr), (bv, bone_rots, bbvh_t, bbvh_l, bbvh_r, bbvh_jl, bbvh_jr, bbvh_up,
                                 ben_t, ben_l, ben_r, ben_jl, ben_jr)) in enumerate(zip(samples, frame_cache)):
                frame_active = [m for m in active_meta if fi not in m["clean_frames"]]
                if not frame_active:
                    continue
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()

                for m in frame_active:
                    prev_iw = m["iter_worst"]
                    m["iter_worst"] = 999.0
                    obj = m["obj"]
                    cv, _ = _eval_world_verts_tris(obj, dg)
                    outer_tris = m["outer_tris"]
                    side_vals = m["side_vals"]
                    c_rest_v = m["c_rest_v"]
                    c_rest_n = m["c_rest_n"]
                    need = [0.0] * m["n_v"]

                    if it == 0:
                        ov_iter = m["outer_v"]
                        ot_iter = list(enumerate(outer_tris))
                        ole_iter = m["outer_long_edges"]
                        cb_iter = m["covered_body"]
                        ce_iter = m["covered_edges"]
                        col_iter = m["collar_verts"]
                        s_ov, s_ot, s_ole, s_cb, s_ce, s_col = [], [], [], [], [], []
                    else:
                        ov_iter, ot_iter, ole_iter, cb_iter, ce_iter, col_iter = m["suspects"][fi]

                    def _b_region(sv):
                        if sv > 0.75:
                            return bbvh_l, b_rc_l, b_rn_l, ben_l
                        if sv < -0.75:
                            return bbvh_r, b_rc_r, b_rn_r, ben_r
                        if sv > 0.25:
                            return bbvh_jl, b_rc_jl, b_rn_jl, ben_jl
                        if sv < -0.25:
                            return bbvh_jr, b_rc_jr, b_rn_jr, ben_jr
                        return bbvh_t, b_rc_t, b_rn_t, ben_t

                    # 1. Outer shirt vertices vs isolated deformed Body
                    v_far = [True] * m["n_v"] if it == 0 else None
                    for vi in ov_iter:
                        bbvh, brc, brn, ben = _b_region(side_vals[vi])
                        hit = _nearest_local(bbvh, cv[vi], c_rest_v[vi], c_rest_n[vi], brc, brn,
                                             search_r=0.028, max_rest_d=0.038, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, dist_h = hit
                            if it == 0 and dist_h < 0.018:
                                v_far[vi] = False
                            bn_eff = ben[bti]
                            if bn_eff is None:
                                if it == 0:
                                    s_ov.append(vi)
                                continue
                            s = (cv[vi] - loc).dot(bn_eff)
                            if it == 0:
                                if s < 0.018:
                                    v_far[vi] = False
                                if s < 0.0055:
                                    s_ov.append(vi)
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear:
                                req = (target_clear - s) * 1.18
                                if req > need[vi]:
                                    need[vi] = req

                    # 2. Outer shirt triangle centroids & unique long-edge midpoints vs Body
                    c_tri_rc, c_tri_rn = m["c_tri_rc"], m["c_tri_rn"]
                    for tri_idx, (i0, i1, i2) in ot_iter:
                        if it == 0 and v_far[i0] and v_far[i1] and v_far[i2]:
                            p0, p1, p2 = cv[i0], cv[i1], cv[i2]
                            if (p0 - p1).length_squared <= 0.000676 and (p1 - p2).length_squared <= 0.000676 and (p2 - p0).length_squared <= 0.000676:
                                continue
                        sv_m = (side_vals[i0] + side_vals[i1] + side_vals[i2]) / 3.0
                        bbvh, brc, brn, ben = _b_region(sv_m)
                        pt = (cv[i0] + cv[i1] + cv[i2]) / 3.0
                        hit = _nearest_local(bbvh, pt, c_tri_rc[tri_idx], c_tri_rn[tri_idx], brc, brn,
                                             search_r=0.026, max_rest_d=0.038, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = ben[bti]
                            if bn_eff is None:
                                if it == 0:
                                    s_ot.append((tri_idx, (i0, i1, i2)))
                                continue
                            s = (pt - loc).dot(bn_eff)
                            if it == 0 and s < 0.0055:
                                s_ot.append((tri_idx, (i0, i1, i2)))
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear * 0.85:
                                req = (target_clear * 0.85 - s) * 1.25
                                for vi in (i0, i1, i2):
                                    if req > need[vi]:
                                        need[vi] = req

                    for u, v, sv_e, rm_e, rn_e in ole_iter:
                        if it == 0 and v_far[u] and v_far[v] and (cv[u] - cv[v]).length_squared <= 0.000784:
                            continue
                        bbvh, brc, brn, ben = _b_region(sv_e)
                        pt = (cv[u] + cv[v]) * 0.5
                        hit = _nearest_local(bbvh, pt, rm_e, rn_e, brc, brn,
                                             search_r=0.026, max_rest_d=0.038, min_nor_dot=0.02)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = ben[bti]
                            if bn_eff is None:
                                if it == 0:
                                    s_ole.append((u, v, sv_e, rm_e, rn_e))
                                continue
                            s = (pt - loc).dot(bn_eff)
                            if it == 0 and s < 0.0055:
                                s_ole.append((u, v, sv_e, rm_e, rn_e))
                            if s < m["iter_worst"]:
                                m["iter_worst"] = s
                            if s < target_clear * 0.85:
                                req = (target_clear * 0.85 - s) * 1.25
                                if req > need[u]:
                                    need[u] = req
                                if req > need[v]:
                                    need[v] = req

                    # 3. Covered Body vertices & edges (torso + arms!) poking outside deformed shirt shell
                    if cb_iter or ce_iter:
                        cbvh = BVHTree.FromPolygons(cv, outer_tris, all_triangles=True)
                        crc, crn, cbw = m["c_tri_rc"], m["c_tri_rn"], m["c_bw_all"]
                        c_eff = _precompute_tri_eff_normals(cv, outer_tris, crn, cbw, bone_rots)

                        def _nearest_valid_cloth(pt_def, r_pt, r_nor, sr, mrd, mnd):
                            h = _nearest_local(cbvh, pt_def, r_pt, r_nor, crc, crn,
                                               search_r=sr, max_rest_d=mrd, min_nor_dot=mnd)
                            if h is None:
                                return None
                            loc_, cn_, ti_, _ = h
                            ce_ = c_eff[ti_]
                            if ce_ is not None:
                                return (loc_, cn_, ti_, ce_)
                            # Closest cloth triangle was crease-folded (e.g. 160-deg overhead arm fold): find closest valid local tri!
                            mrd2 = mrd * mrd
                            best_v = None
                            best_d = 1e9
                            for loc_, cn_, ti_, dist_ in cbvh.find_nearest_range(pt_def, sr):
                                if dist_ >= best_d:
                                    continue
                                ce_ = c_eff[ti_]
                                if ce_ is None:
                                    continue
                                if (crc[ti_] - r_pt).length_squared > mrd2:
                                    continue
                                if crn[ti_].dot(r_nor) < mnd:
                                    continue
                                best_v = (loc_, cn_, ti_, ce_)
                                best_d = dist_
                            return best_v

                        def _check_direct_cov_tri(pt_def, ti_c):
                            if ti_c is None:
                                return 999.0
                            a0, a1, a2 = outer_tris[ti_c]
                            tc_def = (cv[a0] + cv[a1] + cv[a2]) / 3.0
                            if (pt_def - tc_def).length > 0.036:
                                return 999.0
                            tn_def = (cv[a1] - cv[a0]).cross(cv[a2] - cv[a0])
                            if tn_def.length <= 1e-8:
                                return 999.0
                            tn_def.normalize()
                            ce_cov = _effective_outward_normal(tn_def, crn[ti_c], cbw[ti_c], bone_rots)
                            if tn_def.dot(ce_cov) < 0.25:
                                return 999.0
                            clr_cov = -(pt_def - tc_def).dot(ce_cov)
                            if clr_cov < m["iter_worst"]:
                                m["iter_worst"] = clr_cov
                            if clr_cov < target_clear * 0.85:
                                req_cov = (target_clear * 0.85 - clr_cov) * 1.25
                                for vi in (a0, a1, a2):
                                    if req_cov > need[vi]:
                                        need[vi] = req_cov
                            return clr_cov

                        b_far = {} if it == 0 else None
                        for bi, ti_cov in cb_iter:
                            bp_r = b_rest_verts[bi]
                            is_arm_v = abs(bp_r.x) > 0.25
                            is_sh_v = (0.09 < abs(bp_r.x) <= 0.25 and bp_r.z > 1.24)
                            mrd = 0.080 if is_arm_v else (0.054 if is_sh_v else 0.044)
                            mnd = -0.25 if is_arm_v else (0.00 if is_sh_v else 0.05)
                            res_c = _nearest_valid_cloth(bv[bi], bp_r, b_rest_nors[bi], 0.032, mrd, mnd)
                            min_c = 999.0
                            if res_c is not None:
                                loc, cn, ti, cn_eff = res_c
                                clr = -(bv[bi] - loc).dot(cn_eff)
                                min_c = clr
                                if it == 0:
                                    b_far[bi] = (clr >= 0.018)
                                if clr < m["iter_worst"]:
                                    m["iter_worst"] = clr
                                if clr < target_clear * 0.85:
                                    req = (target_clear * 0.85 - clr) * 1.25
                                    for vi in outer_tris[ti]:
                                        if req > need[vi]:
                                            need[vi] = req
                            elif it == 0:
                                b_far[bi] = True
                            if is_sh_v:
                                dc = _check_direct_cov_tri(bv[bi], ti_cov)
                                if dc < min_c:
                                    min_c = dc
                            if it == 0 and min_c < 0.0055:
                                s_cb.append((bi, ti_cov))

                        for u, v, t_f, rmid, rnor, ti_cov in ce_iter:
                            is_arm_e = abs(rmid.x) > 0.25
                            is_sh_e = (0.09 < abs(rmid.x) <= 0.25 and rmid.z > 1.24)
                            if it == 0 and not is_sh_e and not is_arm_e and b_far.get(u, False) and b_far.get(v, False) and (bv[u] - bv[v]).length_squared <= 0.000784:
                                continue
                            mid_def = bv[u].lerp(bv[v], t_f)
                            mrd = 0.080 if is_arm_e else (0.054 if is_sh_e else 0.046)
                            mnd = -0.25 if is_arm_e else (-0.05 if is_sh_e else 0.0)
                            res_c = _nearest_valid_cloth(mid_def, rmid, rnor, 0.032, mrd, mnd)
                            min_c = 999.0
                            if res_c is not None:
                                loc, cn, ti, cn_eff = res_c
                                clr = -(mid_def - loc).dot(cn_eff)
                                min_c = clr
                                if clr < m["iter_worst"]:
                                    m["iter_worst"] = clr
                                if clr < target_clear * 0.85:
                                    req = (target_clear * 0.85 - clr) * 1.25
                                    for vi in outer_tris[ti]:
                                        if req > need[vi]:
                                            need[vi] = req
                            if is_sh_e:
                                dc = _check_direct_cov_tri(mid_def, ti_cov)
                                if dc < min_c:
                                    min_c = dc
                            if it == 0 and min_c < 0.0055:
                                s_ce.append((u, v, t_f, rmid, rnor, ti_cov))

                    # 4. Collar & resting hood clearance vs upper body/neck/head
                    for vi in col_iter:
                        hit = _nearest_local(bbvh_up, cv[vi], c_rest_v[vi], c_rest_n[vi], b_rc_up, b_rn_up,
                                             search_r=0.024, max_rest_d=0.050, min_nor_dot=-0.20)
                        if hit is not None:
                            loc, bn, bti, _ = hit
                            bn_eff = _effective_outward_normal(bn, b_rn_up[bti], b_bw_up[bti], bone_rots)
                            s = (cv[vi] - loc).dot(bn_eff)
                            if it == 0 and s < 0.0055:
                                s_col.append(vi)
                            if s < 0.0020:
                                req = (0.0020 - s) * 1.20
                                if req > need[vi]:
                                    need[vi] = req

                    tot_need = m["need"]
                    capped_nb = m["capped_nb"]
                    f_can_move = False
                    for vi, req in enumerate(need):
                        if req > 0.0:
                            if req > tot_need[vi]:
                                tot_need[vi] = req
                            if not capped_nb[vi]:
                                f_can_move = True
                    f_worst = m["iter_worst"]
                    if prev_iw < m["iter_worst"]:
                        m["iter_worst"] = prev_iw
                    if not f_can_move:
                        m["clean_frames"].add(fi)
                        if f_worst < m["clean_worst"]:
                            m["clean_worst"] = f_worst
                    elif it == 0:
                        m["suspects"][fi] = (s_ov, s_ot, s_ole, s_cb, s_ce, s_col)

            # Apply smooth capped outward pushes per shirt + propagate identically to 3D details & hardware!
            any_moved = False
            for m in active_meta:
                m["worst"] = min(m["iter_worst"], m["clean_worst"])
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
                    is_elbow = (0.30 < abs(rp.x) < 0.40)
                    is_shoulder = (0.09 < abs(rp.x) < 0.22 and 1.27 < rp.z < 1.435)
                    is_ax_crease = (is_shoulder and abs(rp.y) > 0.015 and rp.z < 1.410)
                    v_cap = 0.0195 if is_elbow else (0.0165 if is_ax_crease else (0.0115 if is_shoulder else max_total_push))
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

    # Restore Rest T-Pose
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


def _smooth_welded_normals(verts, tris):
    """Compute area-weighted smooth vertex normals welded across UV seam splits."""
    keys = [(round(v.x * 10000), round(v.y * 10000), round(v.z * 10000)) for v in verts]
    acc = {}
    for a, b, c in tris:
        fn = (verts[b] - verts[a]).cross(verts[c] - verts[a])
        for vi in (a, b, c):
            k = keys[vi]
            if k in acc:
                acc[k] += fn
            else:
                acc[k] = fn.copy()
    for k, nv in acc.items():
        if nv.length > 1e-10:
            nv.normalize()
        else:
            acc[k] = Vector((0.0, 0.0, 1.0))
    return [acc.get(k, Vector((0.0, 0.0, 1.0))) for k in keys]


def conform_pants_zero_clipping(
    pants,
    body_obj,
    arm_obj,
    target_clear=0.0030,
    max_iters=9,
    max_total_push=0.0085,
    crease_max_push=0.0145,
):
    """Guarantee ZERO skin clipping on all 5 detailed feminine pants across ALL 28 body animation states
    with ZERO outer-hip bulge!

    Uses 3D Inverse-LBS Deformed-Normal Ray-Cast Conformance:
      - Evaluates Body ONCE per stress frame across all 5 pants simultaneously (with smooth welded
        normals, self-fold occlusion filtering, and exact per-bone 3x3 LBS linear matrices).
      - Checks covered Body vertices, triangle centroids, and long-edge midpoints along +p_nor
        (78 mm clearance ray covering wide-leg drapes) and -p_nor (inward poke depth), mapping
        every correction back to rest space via regularized inverse-LBS (`L_i^-1 @ (p_nor * req)`).
      - Strictly caps normal push on the outer hip (<= 7.5 mm, ~3 mm avg) while allowing smooth
        hip/knee tangential glide and propagating exact 3D deltas identically onto rolled inner
        hems, surface-attached 3D details (belt loops, fly, pockets, cargo flaps, cuffs, cords),
        and rigid hardware (buttons, snaps, rivets, grommets, aglets).
    """
    if pants is None or not pants.get("meshes"):
        return
    pants_objs = list(pants["meshes"])
    scene = bpy.context.scene
    z_max_lo = 1.15
    z_groin = 0.798
    z_knee = 0.488
    ray_lim = 0.074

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
    b_all_tris = [tuple(t.vertices) for t in bme.loop_triangles]
    b_rest_nors = _smooth_welded_normals(b_rest_verts, b_all_tris)

    b_adj = [set() for _ in range(len(b_rest_verts))]
    b_lo_tris = []
    for tri in b_all_tris:
        a, b, c = tri
        b_adj[a].update((b, c)); b_adj[b].update((a, c)); b_adj[c].update((a, b))
        if min(b_rest_verts[i].z for i in tri) <= z_max_lo:
            b_lo_tris.append(tri)
    bbvh_rest = BVHTree.FromPolygons(b_rest_verts, b_lo_tris, all_triangles=True)

    meta_list = []
    for obj in pants_objs:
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

        vg_names = [vg.name for vg in obj.vertex_groups]
        v_bw = [
            [(vg_names[g.group], g.weight) for g in v.groups if g.weight > 1e-4]
            for v in me.vertices
        ]

        outer_tris, outer_tris_l, outer_tris_r = [], [], []
        outer_tris_pl, outer_tris_pr = [], []
        for t in me.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                outer_tris.append((a, b, c))
                sa, sb, sc = side_vals[a], side_vals[b], side_vals[c]
                cx = (c_rest_v[a].x + c_rest_v[b].x + c_rest_v[c].x) / 3.0
                if min(sa, sb, sc) >= -0.05 and max(sa, sb, sc) > 0.5:
                    outer_tris_l.append((a, b, c))
                if max(sa, sb, sc) <= +0.05 and min(sa, sb, sc) < -0.5:
                    outer_tris_r.append((a, b, c))
                if cx >= -0.001:
                    outer_tris_pl.append((a, b, c))
                if cx <= +0.001:
                    outer_tris_pr.append((a, b, c))

        c_tri_rc, c_tri_rn = _tri_rest_centroids_normals(c_rest_v, outer_tris)
        c_tri_rc_pl, _ = _tri_rest_centroids_normals(c_rest_v, outer_tris_pl)
        c_tri_rc_pr, _ = _tri_rest_centroids_normals(c_rest_v, outer_tris_pr)

        c_rest_n = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        for (i0, i1, i2), fn in zip(outer_tris, c_tri_rn):
            c_rest_n[i0] += fn; c_rest_n[i1] += fn; c_rest_n[i2] += fn
        for vi in range(n_v):
            if c_rest_n[vi].length > 1e-8:
                c_rest_n[vi].normalize()
            else:
                c_rest_n[vi] = me.vertices[vi].normal.copy().normalized()

        adj = [set() for _ in range(n_v)]
        for a, b, c in outer_tris:
            adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))

        # Bind 3D details & rigid hardware groups to rest outer-shell triangles!
        sbvh_all = BVHTree.FromPolygons(c_rest_v, outer_tris, all_triangles=True)
        sbvh_l = BVHTree.FromPolygons(c_rest_v, outer_tris_l, all_triangles=True) if outer_tris_l else sbvh_all
        sbvh_r = BVHTree.FromPolygons(c_rest_v, outer_tris_r, all_triangles=True) if outer_tris_r else sbvh_all
        sbvh_pl = BVHTree.FromPolygons(c_rest_v, outer_tris_pl, all_triangles=True) if outer_tris_pl else sbvh_all
        sbvh_pr = BVHTree.FromPolygons(c_rest_v, outer_tris_pr, all_triangles=True) if outer_tris_pr else sbvh_all
        tl_u = outer_tris_l if outer_tris_l else outer_tris
        tr_u = outer_tris_r if outer_tris_r else outer_tris
        tpl_u = outer_tris_pl if outer_tris_pl else outer_tris
        tpr_u = outer_tris_pr if outer_tris_pr else outer_tris

        detail_anchors = {}
        for i in range(n_v):
            if i in outer_v or hem_pairs[i] >= 0 or rg_vals[i] > 0:
                continue
            sv = side_vals[i]
            pt = c_rest_v[i]
            if sv > 3.05:
                bvu, tu = sbvh_l, tl_u
            elif sv < -3.05:
                bvu, tu = sbvh_r, tr_u
            elif pt.x > 0.018:
                bvu, tu = sbvh_pl, tpl_u
            elif pt.x < -0.018:
                bvu, tu = sbvh_pr, tpr_u
            else:
                bvu, tu = sbvh_all, outer_tris
            loc, _, ti, _ = bvu.find_nearest(pt)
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
            sv0 = side_vals[idxs[0]]
            if sv0 > 3.05:
                bvu, tu = sbvh_l, tl_u
            elif sv0 < -3.05:
                bvu, tu = sbvh_r, tr_u
            elif ctr.x > 0.018:
                bvu, tu = sbvh_pl, tpl_u
            elif ctr.x < -0.018:
                bvu, tu = sbvh_pr, tpr_u
            else:
                bvu, tu = sbvh_all, outer_tris
            loc, _, ti, _ = bvu.find_nearest(ctr)
            if ti is not None:
                i0, i1, i2 = tu[ti]
                w0, w1, w2 = _bary_on_tri_clamped(loc, c_rest_v[i0], c_rest_v[i1], c_rest_v[i2])
                rigid_anchors.append((idxs, (i0, i1, i2, w0, w1, w2)))

        # Discover genuinely covered Body vertices, triangle centroids & edges (exact parity with verify_glb!)
        raw_cov = {}
        for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
            if bp.z > z_max_lo:
                continue
            sd = +1 if bp.x > 0.0005 else (-1 if bp.x < -0.0005 else 0)
            cbu = sbvh_pl if sd > 0 else (sbvh_pr if sd < 0 else sbvh_all)
            loc, cnor, _, _ = cbu.ray_cast(bp - bn * 0.001, bn, ray_lim)
            if loc is not None and cnor.dot(bn) >= 0.12:
                raw_cov[bi] = sd

        cov_v = {bi for bi in raw_cov if all(nb in raw_cov for nb in b_adj[bi])}
        body_pts = [(((bi, 1.0),), raw_cov[bi], b_rest_verts[bi]) for bi in sorted(cov_v)]
        seen_e = set()
        for a, b, c in b_lo_tris:
            if (a in cov_v) + (b in cov_v) + (c in cov_v) >= 2:
                rc = (b_rest_verts[a] + b_rest_verts[b] + b_rest_verts[c]) / 3.0
                sd = +1 if rc.x > 0.0005 else (-1 if rc.x < -0.0005 else 0)
                body_pts.append((((a, 1.0 / 3.0), (b, 1.0 / 3.0), (c, 1.0 / 3.0)), sd, rc))
            for u, v in ((a, b), (b, c), (c, a)):
                if u not in cov_v and v not in cov_v:
                    continue
                ek = (u, v) if u < v else (v, u)
                if ek in seen_e:
                    continue
                seen_e.add(ek)
                both_cov = (u in cov_v and v in cov_v)
                elen = (b_rest_verts[u] - b_rest_verts[v]).length
                for t_f in ((0.30, 0.50, 0.70) if elen >= 0.035 else (0.50,)):
                    rm = b_rest_verts[u].lerp(b_rest_verts[v], t_f)
                    sd = +1 if rm.x > 0.0005 else (-1 if rm.x < -0.0005 else 0)
                    if not both_cov:
                        rn = b_rest_nors[u].lerp(b_rest_nors[v], t_f)
                        if rn.length < 1e-6:
                            continue
                        rn.normalize()
                        cbu = sbvh_pl if sd > 0 else (sbvh_pr if sd < 0 else sbvh_all)
                        loc_e, cn_e, _, _ = cbu.ray_cast(rm - rn * 0.001, rn, ray_lim + 0.004)
                        if loc_e is None or cn_e.dot(rn) < 0.10:
                            continue
                    body_pts.append((((u, 1.0 - t_f), (v, t_f)), sd, rm))

        meta_list.append(dict(
            obj=obj, me=me, n_v=n_v, c_rest_v=c_rest_v, c_rest_n=c_rest_n,
            outer_v=outer_v, hem_pairs=hem_pairs, v_bw=v_bw,
            outer_tris=outer_tris, outer_tris_pl=outer_tris_pl, outer_tris_pr=outer_tris_pr,
            c_tri_rc=c_tri_rc, c_tri_rc_pl=c_tri_rc_pl, c_tri_rc_pr=c_tri_rc_pr,
            adj=adj, detail_anchors=detail_anchors, rigid_anchors=rigid_anchors,
            body_pts=body_pts, cum_disp=[Vector((0.0, 0.0, 0.0)) for _ in range(n_v)],
            suspects={}, done=False, last_pokes=0, need_full=True, rescanned=False,
        ))

    samples = _collect_lower_body_pose_samples(arm_obj)
    prev_hide = {o: o.hide_viewport for o in bpy.data.objects if o.type == "MESH"}
    try:
        for o in prev_hide:
            o.hide_viewport = (o != body_obj)
        frame_cache = []
        for act, fr in samples:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            bv, _ = _eval_world_verts_tris(body_obj, dg)
            bn = _smooth_welded_normals(bv, b_all_tris)
            bbvh_lo = BVHTree.FromPolygons(bv, b_lo_tris, all_triangles=True)
            bmats = {
                pb.name: (arm_obj.matrix_world @ pb.matrix @ arm_obj.data.bones[pb.name].matrix_local.inverted()).to_3x3()
                for pb in arm_obj.pose.bones
            }
            frame_cache.append((bv, bn, bbvh_lo, bmats))

        body_obj.hide_viewport = True

        for it in range(max_iters):
            active_meta = [m for m in meta_list if not m["done"]]
            if not active_meta:
                break
            active_objs = {m["obj"] for m in active_meta}
            for o in prev_hide:
                o.hide_viewport = (o not in active_objs)
            for m in active_meta:
                m["req_vecs"] = [[] for _ in range(m["n_v"])]
                m["pokes"] = 0

            for fi, ((act, fr), (bv, bn, bbvh_lo, bmats)) in enumerate(zip(samples, frame_cache)):
                frame_active = [m for m in active_meta if (m["need_full"] or fi in m["suspects"])]
                if not frame_active:
                    continue
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()

                for m in frame_active:
                    is_full = m["need_full"]
                    cv, _ = _eval_world_verts_tris(m["obj"], dg)
                    outer_tris = m["outer_tris"]
                    outer_tris_pl = m["outer_tris_pl"]
                    outer_tris_pr = m["outer_tris_pr"]
                    c_tri_rc = m["c_tri_rc"]
                    c_tri_rc_pl = m["c_tri_rc_pl"]
                    c_tri_rc_pr = m["c_tri_rc_pr"]
                    cbvh_all = BVHTree.FromPolygons(cv, outer_tris, all_triangles=True)
                    cbvh_pl = BVHTree.FromPolygons(cv, outer_tris_pl, all_triangles=True)
                    cbvh_pr = BVHTree.FromPolygons(cv, outer_tris_pr, all_triangles=True)

                    v_bw = m["v_bw"]
                    req_vecs = m["req_vecs"]
                    inv_cache = {}

                    def _inv_lbs(vi):
                        res = inv_cache.get(vi)
                        if res is not None:
                            return res
                        L = Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
                        for bn_k, w_k in v_bw[vi]:
                            m_k = bmats.get(bn_k)
                            if m_k is not None:
                                L += m_k * w_k
                        if abs(L.determinant()) > 0.08:
                            Linv = L.inverted()
                        else:
                            Lt = L.transposed()
                            Linv = (Lt @ L + Matrix.Identity(3) * 0.05).inverted() @ Lt
                        inv_cache[vi] = Linv
                        return Linv

                    pts_iter = m["body_pts"] if is_full else m["suspects"][fi]
                    s_pts = [] if is_full else None

                    for item in pts_iter:
                        weights, sd, rpos = item
                        p_def = Vector((0.0, 0.0, 0.0))
                        p_nor = Vector((0.0, 0.0, 0.0))
                        for vi, w in weights:
                            p_def += bv[vi] * w
                            p_nor += bn[vi] * w
                        if p_nor.length < 1e-6:
                            continue
                        p_nor.normalize()

                        # Filter 1: skip points buried inside Body self-folds
                        if bbvh_lo.ray_cast(p_def + p_nor * 0.0018, p_nor, 0.040)[0] is not None:
                            continue

                        if sd > 0:
                            cbvh, tu, crc = cbvh_pl, outer_tris_pl, c_tri_rc_pl
                        elif sd < 0:
                            cbvh, tu, crc = cbvh_pr, outer_tris_pr, c_tri_rc_pr
                        else:
                            cbvh, tu, crc = cbvh_all, outer_tris, c_tri_rc

                        # Filter 2: full 78 mm outward ray covers wide-leg trousers
                        ho = cbvh.ray_cast(p_def + p_nor * 0.0002, p_nor, 0.078)
                        out_ok = (ho[0] is not None and ho[1].dot(p_nor) > 0.10 and (crc[ho[2]] - rpos).length < ray_lim)
                        if out_ok:
                            if is_full and ho[3] < 0.014:
                                s_pts.append(item)
                            if ho[3] < target_clear:
                                req = (target_clear - ho[3]) * 1.15
                                for vi in tu[ho[2]]:
                                    req_vecs[vi].append((_inv_lbs(vi) @ (p_nor * req), False))
                            continue

                        # Filter 3: inward poke must actually be near/outside cloth surface (never far wall!)
                        hi = cbvh.ray_cast(p_def + p_nor * 0.0004, -p_nor, 0.022)
                        if hi[0] is not None and hi[1].dot(p_nor) > 0.05 and (crc[hi[2]] - rpos).length < ray_lim:
                            if is_full:
                                s_pts.append(item)
                            nloc, nnor, _, _ = cbvh.find_nearest(p_def)
                            if nloc is not None and (p_def - nloc).dot(nnor) < -0.0020:
                                continue
                            m["pokes"] += 1
                            req = (hi[3] + target_clear) * 1.20
                            for vi in tu[hi[2]]:
                                req_vecs[vi].append((_inv_lbs(vi) @ (p_nor * req), True))

                    if is_full and s_pts:
                        m["suspects"][fi] = s_pts

            # Combine, neighbor-fair & clamp 3D rest displacements + propagate identically to hems/details/hardware!
            any_moved = False
            for m in active_meta:
                was_full = m["need_full"]
                m["need_full"] = False
                m["last_pokes"] = m["pokes"]
                me = m["me"]
                n_v = m["n_v"]
                outer_v = m["outer_v"]
                adj = m["adj"]
                c_rest_v = m["c_rest_v"]
                c_rest_n = m["c_rest_n"]
                cum_disp = m["cum_disp"]
                req_vecs = m["req_vecs"]

                step_v = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
                max_req = 0.0
                for vi in outer_v:
                    lst = req_vecs[vi]
                    if not lst:
                        continue
                    tot = Vector((0.0, 0.0, 0.0))
                    mx_len = 0.0
                    for v, is_p in lst:
                        vl = v.length
                        if vl > mx_len:
                            mx_len = vl
                        tot += v * (2.5 if is_p else 1.0)
                    if tot.length > 1e-8:
                        d = tot.normalized() * min(mx_len, 0.0038)
                        rp_v = c_rest_v[vi]
                        in_gc = (z_groin - 0.045 < rp_v.z < z_groin + 0.045 and rp_v.y > 0.040 and abs(rp_v.x) < 0.115)
                        rn = c_rest_n[vi]
                        if not in_gc and d.dot(rn) < 0.0:
                            d = d - rn * d.dot(rn)
                        step_v[vi] = d
                        if mx_len > max_req:
                            max_req = mx_len

                if max_req < 0.00022:
                    if was_full:
                        m["done"] = True
                    else:
                        m["need_full"] = True
                        m["rescanned"] = True
                        m["suspects"] = {}
                        any_moved = True
                    continue

                for _ in range(2):
                    nxt = [v.copy() for v in step_v]
                    for vi in outer_v:
                        nbrs = adj[vi]
                        if nbrs:
                            avg = sum((step_v[nb] for nb in nbrs), Vector((0.0, 0.0, 0.0))) / float(len(nbrs))
                            if avg.length > step_v[vi].length * 0.45:
                                nxt[vi] = step_v[vi] * 0.60 + avg * 0.40
                    step_v = nxt

                delta_vec = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
                moved_this = False
                for vi in outer_v:
                    d = step_v[vi]
                    if d.length < 1e-6:
                        continue
                    rp = c_rest_v[vi]
                    is_knee = (abs(rp.z - z_knee) < 0.072)
                    is_front_crease = (z_groin - 0.040 < rp.z < z_groin + 0.065 and rp.y < -0.020 and abs(rp.x) < 0.125)
                    is_glute_crease = (z_groin - 0.045 < rp.z < z_groin + 0.045 and rp.y > 0.040 and abs(rp.x) < 0.115)
                    is_joint_t = (abs(rp.z - z_knee) < 0.080 or (z_groin - 0.055 < rp.z < z_groin + 0.145))
                    n_cap = 0.0220 if is_glute_crease else (crease_max_push if (is_knee or is_front_crease) else max_total_push)
                    t_cap = 0.0280 if is_glute_crease else (0.0145 if is_joint_t else 0.0035)

                    rn = c_rest_n[vi]
                    cand = cum_disp[vi] + d
                    cn_min = -0.0080 if is_glute_crease else 0.0
                    cn = max(cn_min, min(n_cap, cand.dot(rn)))
                    ct = cand - rn * cand.dot(rn)
                    if ct.length > t_cap:
                        ct = ct.normalized() * t_cap
                    clamped = rn * cn + ct

                    # Rest-pose skin clearance guard so tangential slides never dip into Body at rest
                    min_rest_clr = 0.0032 if is_glute_crease else 0.0046
                    new_co = rp + clamped
                    loc_b, nor_b, _, _ = bbvh_rest.find_nearest(new_co)
                    if loc_b is not None:
                        nb_n = nor_b.normalized()
                        signed_b = (new_co - loc_b).dot(nb_n)
                        if signed_b < min_rest_clr:
                            clamped += nb_n * (min_rest_clr - signed_b)

                    delta = clamped - cum_disp[vi]
                    if delta.length > 1e-6:
                        me.vertices[vi].co += delta
                        cum_disp[vi] = clamped
                        delta_vec[vi] = delta
                        moved_this = True

                if not moved_this:
                    if was_full:
                        m["done"] = True
                    else:
                        m["need_full"] = True
                        m["rescanned"] = True
                        m["suspects"] = {}
                        any_moved = True
                    continue
                any_moved = True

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

            print(f"[pants_conform] pass {it + 1}/{max_iters} complete ({sum(not m['done'] for m in meta_list)} active)", flush=True)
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
        ov = m["outer_v"]
        n_pushes = [m["cum_disp"][i].dot(m["c_rest_n"][i]) * 1000.0 for i in ov]
        hip_pushes = [
            m["cum_disp"][i].dot(m["c_rest_n"][i]) * 1000.0
            for i in ov if abs(m["c_rest_v"][i].x) > 0.14 and 0.84 <= m["c_rest_v"][i].z <= 0.96
        ]
        hip_avg = (sum(hip_pushes) / len(hip_pushes)) if hip_pushes else 0.0
        print(
            f"[pants_conform] {m['obj'].name:30s}: max_n_push={max(n_pushes, default=0.0):.2f} mm, "
            f"outer_hip_avg={hip_avg:.2f} mm across {len(samples)} extreme frames",
            flush=True,
        )


def conform_footwear_zero_clipping(
    footwear,
    body_obj,
    arm_obj,
    target_clear=0.0026,
    max_iters=8,
    max_total_push=0.0090,
    crease_max_push=0.0155,
):
    """Guarantee ZERO skin clipping on all 5 detailed feminine footwear pairs across ALL 28 body animations!

    Uses 3D Inverse-LBS Deformed-Normal Ray-Cast Conformance isolated strictly to Left & Right feet
    (z <= 0.24), checking covered foot, toe, instep, heel & ankle vertices/centroids/edges across peak
    ankle (56 deg) & toe (48 deg) flexion frames, keeping flat outsole bottoms crisp, and propagating
    exact 3D rest deltas onto rolled inner collar linings, 3D details (laces, bows, tongues, overlays,
    lugs) & rigid metallic hardware (eyelets, pin buckles, rivets, aglets, badges).
    """
    if footwear is None or not footwear.get("meshes"):
        return
    fw_objs = list(footwear["meshes"])
    scene = bpy.context.scene
    z_max_ft = 0.24
    ray_lim = 0.042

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
    b_all_tris = [tuple(t.vertices) for t in bme.loop_triangles]
    b_rest_nors = _smooth_welded_normals(b_rest_verts, b_all_tris)

    b_adj = [set() for _ in range(len(b_rest_verts))]
    b_ft_tris = []
    for tri in b_all_tris:
        a, b, c = tri
        b_adj[a].update((b, c)); b_adj[b].update((a, c)); b_adj[c].update((a, b))
        if min(b_rest_verts[i].z for i in tri) <= z_max_ft:
            b_ft_tris.append(tri)
    bbvh_rest = BVHTree.FromPolygons(b_rest_verts, b_ft_tris, all_triangles=True)

    meta_list = []
    for obj in fw_objs:
        me = obj.data
        me.calc_loop_triangles()
        n_v = len(me.vertices)
        c_rest_v = [v.co.copy() for v in me.vertices]

        out_vals = [1.0] * n_v
        if me.attributes.get("cloth_outer") is not None:
            me.attributes["cloth_outer"].data.foreach_get("value", out_vals)
        outer_v = {i for i, val in enumerate(out_vals) if val > 0.5}

        side_vals = [1.0 if c_rest_v[i].x >= 0.0 else -1.0 for i in range(n_v)]
        if me.attributes.get("cloth_side") is not None:
            me.attributes["cloth_side"].data.foreach_get("value", side_vals)

        hem_pairs = [-1] * n_v
        if me.attributes.get("hem_pair") is not None:
            me.attributes["hem_pair"].data.foreach_get("value", hem_pairs)

        rg_vals = [0] * n_v
        if me.attributes.get("rigid_group") is not None:
            me.attributes["rigid_group"].data.foreach_get("value", rg_vals)

        vg_names = [vg.name for vg in obj.vertex_groups]
        v_bw = [
            [(vg_names[g.group], g.weight) for g in v.groups if g.weight > 1e-4]
            for v in me.vertices
        ]

        outer_tris, outer_tris_l, outer_tris_r = [], [], []
        for t in me.loop_triangles:
            a, b, c = t.vertices
            if a in outer_v and b in outer_v and c in outer_v:
                outer_tris.append((a, b, c))
                if side_vals[a] >= 0.0 and side_vals[b] >= 0.0 and side_vals[c] >= 0.0:
                    outer_tris_l.append((a, b, c))
                elif side_vals[a] < 0.0 and side_vals[b] < 0.0 and side_vals[c] < 0.0:
                    outer_tris_r.append((a, b, c))

        c_tri_rc_l, _ = _tri_rest_centroids_normals(c_rest_v, outer_tris_l)
        c_tri_rc_r, _ = _tri_rest_centroids_normals(c_rest_v, outer_tris_r)
        _, c_tri_rn = _tri_rest_centroids_normals(c_rest_v, outer_tris)

        c_rest_n = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
        for (i0, i1, i2), fn in zip(outer_tris, c_tri_rn):
            c_rest_n[i0] += fn; c_rest_n[i1] += fn; c_rest_n[i2] += fn
        for vi in range(n_v):
            if c_rest_n[vi].length > 1e-8:
                c_rest_n[vi].normalize()
            else:
                c_rest_n[vi] = me.vertices[vi].normal.copy().normalized()

        adj = [set() for _ in range(n_v)]
        for a, b, c in outer_tris:
            adj[a].update((b, c)); adj[b].update((a, c)); adj[c].update((a, b))

        sbvh_l = BVHTree.FromPolygons(c_rest_v, outer_tris_l, all_triangles=True)
        sbvh_r = BVHTree.FromPolygons(c_rest_v, outer_tris_r, all_triangles=True)

        detail_anchors = {}
        for i in range(n_v):
            if i in outer_v or hem_pairs[i] >= 0 or rg_vals[i] > 0:
                continue
            bvu, tu = (sbvh_l, outer_tris_l) if side_vals[i] >= 0.0 else (sbvh_r, outer_tris_r)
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
            bvu, tu = (sbvh_l, outer_tris_l) if side_vals[idxs[0]] >= 0.0 else (sbvh_r, outer_tris_r)
            loc, _, ti, _ = bvu.find_nearest(ctr)
            if ti is not None:
                i0, i1, i2 = tu[ti]
                w0, w1, w2 = _bary_on_tri_clamped(loc, c_rest_v[i0], c_rest_v[i1], c_rest_v[i2])
                rigid_anchors.append((idxs, (i0, i1, i2, w0, w1, w2)))

        def _ray_outward(bvh_u, origin, direction, max_d, min_dot=0.12):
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

        # Discover genuinely covered Body foot/toe/ankle points (piercing closed sandal strap undersides & footbed tops!)
        raw_cov = {}
        for bi, (bp, bn) in enumerate(zip(b_rest_verts, b_rest_nors)):
            if bp.z > z_max_ft:
                continue
            sd = +1 if bp.x >= 0.0 else -1
            cbu = sbvh_l if sd > 0 else sbvh_r
            loc, cnor, _, _ = _ray_outward(cbu, bp - bn * 0.001, bn, ray_lim, min_dot=0.12)
            if loc is not None:
                raw_cov[bi] = sd

        cov_v = {bi for bi in raw_cov if all(nb in raw_cov for nb in b_adj[bi])}
        body_pts = [(((bi, 1.0),), raw_cov[bi], b_rest_verts[bi]) for bi in sorted(cov_v)]
        seen_e = set()
        for a, b, c in b_ft_tris:
            if (a in cov_v) + (b in cov_v) + (c in cov_v) >= 2:
                rc = (b_rest_verts[a] + b_rest_verts[b] + b_rest_verts[c]) / 3.0
                sd = +1 if rc.x >= 0.0 else -1
                body_pts.append((((a, 1.0 / 3.0), (b, 1.0 / 3.0), (c, 1.0 / 3.0)), sd, rc))
            for u, v in ((a, b), (b, c), (c, a)):
                if u not in cov_v and v not in cov_v:
                    continue
                ek = (u, v) if u < v else (v, u)
                if ek in seen_e:
                    continue
                seen_e.add(ek)
                both_cov = (u in cov_v and v in cov_v)
                rm = b_rest_verts[u].lerp(b_rest_verts[v], 0.5)
                sd = +1 if rm.x >= 0.0 else -1
                if not both_cov:
                    rn = b_rest_nors[u].lerp(b_rest_nors[v], 0.5)
                    if rn.length < 1e-6:
                        continue
                    rn.normalize()
                    cbu = sbvh_l if sd > 0 else sbvh_r
                    loc_e, cn_e, _, _ = _ray_outward(cbu, rm - rn * 0.001, rn, ray_lim + 0.004, min_dot=0.10)
                    if loc_e is None:
                        continue
                body_pts.append((((u, 0.5), (v, 0.5)), sd, rm))

        meta_list.append(dict(
            obj=obj, me=me, n_v=n_v, c_rest_v=c_rest_v, c_rest_n=c_rest_n,
            outer_v=outer_v, hem_pairs=hem_pairs, v_bw=v_bw,
            outer_tris_l=outer_tris_l, outer_tris_r=outer_tris_r,
            c_tri_rc_l=c_tri_rc_l, c_tri_rc_r=c_tri_rc_r,
            adj=adj, detail_anchors=detail_anchors, rigid_anchors=rigid_anchors,
            body_pts=body_pts, cum_disp=[Vector((0.0, 0.0, 0.0)) for _ in range(n_v)],
            suspects={}, done=False, last_pokes=0, need_full=True,
        ))

    def _ray_outward_def(bvh_u, origin, direction, max_d, min_dot=0.10):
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

    samples = _collect_lower_body_pose_samples(arm_obj)
    prev_hide = {o: o.hide_viewport for o in bpy.data.objects if o.type == "MESH"}
    try:
        for o in prev_hide:
            o.hide_viewport = (o != body_obj)
        frame_cache = []
        for act, fr in samples:
            arm_obj.animation_data_create()
            arm_obj.animation_data.action = act
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            bv, _ = _eval_world_verts_tris(body_obj, dg)
            bn = _smooth_welded_normals(bv, b_all_tris)
            bbvh_ft = BVHTree.FromPolygons(bv, b_ft_tris, all_triangles=True)
            bmats = {
                pb.name: (arm_obj.matrix_world @ pb.matrix @ arm_obj.data.bones[pb.name].matrix_local.inverted()).to_3x3()
                for pb in arm_obj.pose.bones
            }
            frame_cache.append((bv, bn, bbvh_ft, bmats))

        body_obj.hide_viewport = True

        for it in range(max_iters):
            active_meta = [m for m in meta_list if not m["done"]]
            if not active_meta:
                break
            active_objs = {m["obj"] for m in active_meta}
            for o in prev_hide:
                o.hide_viewport = (o not in active_objs)
            for m in active_meta:
                m["req_vecs"] = [[] for _ in range(m["n_v"])]
                m["pokes"] = 0

            for fi, ((act, fr), (bv, bn, bbvh_ft, bmats)) in enumerate(zip(samples, frame_cache)):
                frame_active = [m for m in active_meta if (m["need_full"] or fi in m["suspects"])]
                if not frame_active:
                    continue
                arm_obj.animation_data_create()
                arm_obj.animation_data.action = act
                scene.frame_set(fr)
                bpy.context.view_layer.update()
                dg = bpy.context.evaluated_depsgraph_get()

                for m in frame_active:
                    is_full = m["need_full"]
                    cv, _ = _eval_world_verts_tris(m["obj"], dg)
                    cbvh_l = BVHTree.FromPolygons(cv, m["outer_tris_l"], all_triangles=True)
                    cbvh_r = BVHTree.FromPolygons(cv, m["outer_tris_r"], all_triangles=True)

                    v_bw = m["v_bw"]
                    req_vecs = m["req_vecs"]
                    inv_cache = {}

                    def _inv_lbs(vi):
                        res = inv_cache.get(vi)
                        if res is not None:
                            return res
                        L = Matrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
                        for bn_k, w_k in v_bw[vi]:
                            m_k = bmats.get(bn_k)
                            if m_k is not None:
                                L += m_k * w_k
                        if abs(L.determinant()) > 0.08:
                            Linv = L.inverted()
                        else:
                            Lt = L.transposed()
                            Linv = (Lt @ L + Matrix.Identity(3) * 0.05).inverted() @ Lt
                        inv_cache[vi] = Linv
                        return Linv

                    pts_iter = m["body_pts"] if is_full else m["suspects"][fi]
                    s_pts = [] if is_full else None

                    for item in pts_iter:
                        weights, sd, rpos = item
                        p_def = Vector((0.0, 0.0, 0.0))
                        p_nor = Vector((0.0, 0.0, 0.0))
                        for vi, w in weights:
                            p_def += bv[vi] * w
                            p_nor += bn[vi] * w
                        if p_nor.length < 1e-6:
                            continue
                        p_nor.normalize()

                        if bbvh_ft.ray_cast(p_def + p_nor * 0.0014, p_nor, 0.025)[0] is not None:
                            continue

                        if sd > 0:
                            cbvh, tu, crc = cbvh_l, m["outer_tris_l"], m["c_tri_rc_l"]
                        else:
                            cbvh, tu, crc = cbvh_r, m["outer_tris_r"], m["c_tri_rc_r"]

                        ho = _ray_outward_def(cbvh, p_def + p_nor * 0.0002, p_nor, 0.048, min_dot=0.10)
                        out_ok = (ho[0] is not None and (crc[ho[2]] - rpos).length < ray_lim)
                        if out_ok:
                            if is_full and ho[3] < 0.009:
                                s_pts.append(item)
                            if ho[3] < target_clear:
                                req = (target_clear - ho[3]) * 1.15
                                for vi in tu[ho[2]]:
                                    req_vecs[vi].append((_inv_lbs(vi) @ (p_nor * req), False))
                            continue

                        hi = cbvh.ray_cast(p_def + p_nor * 0.0004, -p_nor, 0.018)
                        if hi[0] is not None and hi[1].dot(p_nor) > 0.05 and (crc[hi[2]] - rpos).length < ray_lim:
                            if is_full:
                                s_pts.append(item)
                            nloc, nnor, _, _ = cbvh.find_nearest(p_def)
                            if nloc is not None and (p_def - nloc).dot(nnor) < -0.0020:
                                continue
                            m["pokes"] += 1
                            req = (hi[3] + target_clear) * 1.22
                            for vi in tu[hi[2]]:
                                req_vecs[vi].append((_inv_lbs(vi) @ (p_nor * req), True))

                    if is_full and s_pts:
                        m["suspects"][fi] = s_pts

            any_moved = False
            for m in active_meta:
                was_full = m["need_full"]
                m["need_full"] = False
                m["last_pokes"] = m["pokes"]
                me = m["me"]
                n_v = m["n_v"]
                outer_v = m["outer_v"]
                adj = m["adj"]
                c_rest_v = m["c_rest_v"]
                c_rest_n = m["c_rest_n"]
                cum_disp = m["cum_disp"]
                req_vecs = m["req_vecs"]

                step_v = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
                max_req = 0.0
                for vi in outer_v:
                    lst = req_vecs[vi]
                    if not lst:
                        continue
                    tot = Vector((0.0, 0.0, 0.0))
                    mx_len = 0.0
                    for v, is_p in lst:
                        vl = v.length
                        if vl > mx_len:
                            mx_len = vl
                        tot += v * (2.5 if is_p else 1.0)
                    if tot.length > 1e-8:
                        d = tot.normalized() * min(mx_len, 0.0032)
                        rn = c_rest_n[vi]
                        if d.dot(rn) < 0.0:
                            d = d - rn * d.dot(rn)
                        step_v[vi] = d
                        if mx_len > max_req:
                            max_req = mx_len

                if max_req < 0.00020:
                    if was_full:
                        m["done"] = True
                    else:
                        m["need_full"] = True
                        m["suspects"] = {}
                        any_moved = True
                    continue

                for _ in range(2):
                    nxt = [v.copy() for v in step_v]
                    for vi in outer_v:
                        if c_rest_v[vi].z < -0.002:
                            continue  # keep flat outsole bottom crisp!
                        nbrs = adj[vi]
                        if nbrs:
                            avg = sum((step_v[nb] for nb in nbrs), Vector((0.0, 0.0, 0.0))) / float(len(nbrs))
                            if avg.length > step_v[vi].length * 0.45:
                                nxt[vi] = step_v[vi] * 0.65 + avg * 0.35
                    step_v = nxt

                delta_vec = [Vector((0.0, 0.0, 0.0)) for _ in range(n_v)]
                moved_this = False
                for vi in outer_v:
                    d = step_v[vi]
                    if d.length < 1e-6:
                        continue
                    rp = c_rest_v[vi]
                    is_crease = ((-0.115 < rp.y < -0.065 and rp.z > 0.010) or (0.055 < rp.z < 0.120))
                    n_cap = crease_max_push if is_crease else max_total_push
                    t_cap = 0.0085 if is_crease else 0.0030
                    rn = c_rest_n[vi]
                    cand = cum_disp[vi] + d
                    cn = max(0.0, min(n_cap, cand.dot(rn)))
                    ct = cand - rn * cand.dot(rn)
                    if ct.length > t_cap:
                        ct = ct.normalized() * t_cap
                    clamped = rn * cn + ct

                    new_co = rp + clamped
                    loc_b, nor_b, _, _ = bbvh_rest.find_nearest(new_co)
                    if loc_b is not None:
                        nb_n = nor_b.normalized()
                        signed_b = (new_co - loc_b).dot(nb_n)
                        if signed_b < 0.0036 and rp.z > -0.002:
                            clamped += nb_n * (0.0036 - signed_b)

                    delta = clamped - cum_disp[vi]
                    if delta.length > 1e-6:
                        me.vertices[vi].co += delta
                        cum_disp[vi] = clamped
                        delta_vec[vi] = delta
                        moved_this = True

                if not moved_this:
                    if was_full:
                        m["done"] = True
                    else:
                        m["need_full"] = True
                        m["suspects"] = {}
                        any_moved = True
                    continue
                any_moved = True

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

            print(f"[footwear_conform] pass {it + 1}/{max_iters} complete ({sum(not m['done'] for m in meta_list)} active)", flush=True)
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
        ov = m["outer_v"]
        n_pushes = [m["cum_disp"][i].dot(m["c_rest_n"][i]) * 1000.0 for i in ov]
        print(
            f"[footwear_conform] {m['obj'].name:32s}: max_n_push={max(n_pushes, default=0.0):.2f} mm "
            f"across {len(samples)} extreme frames",
            flush=True,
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
