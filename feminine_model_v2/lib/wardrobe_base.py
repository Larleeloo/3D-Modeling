"""Toggleable tailored base athletic/underwear layer (Base_Bralette & Base_Briefs, v2.1).

Built directly against the sculpted Body mesh surface via BVHTree projection:
  - Base_Bralette: 48-col contoured seamless athletic bralette cradling the fuller rounded
    bust with supportive ribbed underband, smooth center bridge, rolled hems, and
    VERTEX-STITCHED seamless shoulder straps arching cleanly over the clavicles/trapezius
    into a sleek scoop-racerback (ZERO separate-tube strap/armpit overlap!).
  - Base_Briefs: 48-col tailored high-cut briefs following the natural diagonal inguinal
    hip-flexor arch with a sculpted, ray-casted continuous hourglass crotch gusset curving
    cleanly underneath at +5.5 mm clearance + rolled waistband & leg-opening hems
    (ZERO groin pinch, ZERO twisted fold, ZERO skin poke-through!).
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


def _ensure_zero_poke(bm, bvh, min_vert_clear=0.0042, min_face_clear=0.0028, passes=4, exclude_verts=None):
    """Iterative vertex + face-midpoint clearance pass guaranteeing zero skin poke-through!"""
    excl = exclude_verts or set()
    for _ in range(passes):
        for v in bm.verts:
            if v in excl:
                continue
            loc, nor, _, _ = bvh.find_nearest(v.co)
            if loc is not None:
                signed = (v.co - loc).dot(nor)
                if signed < min_vert_clear:
                    v.co = loc + nor.normalized() * min_vert_clear
        push_map = {}
        for f in bm.faces:
            if any(v in excl for v in f.verts):
                continue
            c = f.calc_center_median()
            loc, nor, _, _ = bvh.find_nearest(c)
            if loc is not None:
                signed = (c - loc).dot(nor)
                if signed < min_face_clear:
                    delta = nor.normalized() * (min_face_clear - signed + 0.0012)
                    for v in f.verts:
                        if v not in push_map or delta.length > push_map[v].length:
                            push_map[v] = delta
        for v, d in push_map.items():
            v.co += d


def build_bralette(body_obj, name="Base_Bralette"):
    """Build a seamless contoured athletic bralette with integrated stitched shoulder straps (~1,336 tris)."""
    # Exclude head/neck above z=1.425 AND exclude horizontal T-pose arms (|x| >= 0.134) so straps never snap to arm/deltoid!
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    torso_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if max(b_verts[i].z for i in t.vertices) < 1.425
        and max(abs(b_verts[i].x) for i in t.vertices) < 0.145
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
        # Front sternum dip at 1.280, lifting gracefully to 1.334 over upper breast strap anchor (ang ~ 0.72 rad)
        front_scoop = 1.278 + 0.056 * smoothstep(0.0, 0.68, ang_f)
        # Clean curved underarm clearance below deltoid/axilla (ang ~ pi/2 = 1.57)
        axilla_dip = -0.040 * gauss(ang_f, math.pi * 0.52, 0.34)
        # Sleek athletic back neckline (~1.298 at strap anchor, dipping gently to 1.282 at center spine)
        back_scoop = -0.036 * smoothstep(1.85, math.pi, ang_f)
        return front_scoop + axilla_dip + back_scoop

    rings = []
    # Denser spacing across lower underband & bust apex for glass-smooth curvature over fuller breasts!
    fracs = [0.00, 0.10, 0.19, 0.29, 0.40, 0.51, 0.62, 0.72, 0.81, 0.89, 0.95, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0056 if r <= 2 else 0.0048
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = 1.170 + (top_edge_z(theta) - 1.170) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.014, z)), dir_v, offset=off)
            # Soft athletic stretch-fabric cleavage bridge spanning smoothly between fuller breasts
            ang_f = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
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

    # Tailored rolled inner lip along bottom hem & open top hem segments (skipping stitched strap mouths!)
    hem_inner_verts = set()
    in_bot = []
    for k, v in enumerate(rings[0]):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0024 + Vector((0.0, 0.0, +0.0014)))
        in_bot.append(vi)
        hem_inner_verts.add(vi)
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
        safe_face(bm, (rings[-1][k], rings[-1][kn], in_top[kn], in_top[k]))

    taubin_smooth_bm(bm, iterations=3, lam=0.30, mu=-0.31,
                     mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.70, pin_boundary=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _ensure_zero_poke(bm, bvh, min_vert_clear=0.0040, min_face_clear=0.0026, passes=4, exclude_verts=hem_inner_verts)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[wardrobe_base] {name}: {mesh_stats(obj)}")
    return obj


def build_briefs(body_obj, name="Base_Briefs"):
    """Build sleek tailored athletic briefs with smooth snug groin gusset & rolled hems (~1,080 tris, ZERO spikes!)."""
    bvh = _body_bvh(body_obj, max_z=1.10)
    # Build a torso/pelvis-only BVH (strictly above z=0.790) for gusset projection so thighs can NEVER pull gusset down!
    bme = body_obj.data
    bme.calc_loop_triangles()
    b_verts = [v.co.copy() for v in bme.vertices]
    pelv_tris = [
        tuple(t.vertices) for t in bme.loop_triangles
        if min(b_verts[i].z for i in t.vertices) >= 0.792 and max(b_verts[i].z for i in t.vertices) < 1.05
    ]
    bvh_pelv = BVHTree.FromPolygons(b_verts, pelv_tris, all_triangles=True)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    n_seg = 48
    n_rows = 10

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
    fracs = [0.00, 0.12, 0.25, 0.39, 0.53, 0.67, 0.79, 0.88, 0.95, 1.00]
    for r in range(n_rows):
        f_v = fracs[r]
        off = 0.0054 if r >= 7 else 0.0046
        ring = []
        for k in range(n_seg):
            theta = 2.0 * math.pi * k / n_seg
            z = bot_z(theta) + (top_z(theta) - bot_z(theta)) * f_v
            dir_v = Vector((math.sin(theta), -math.cos(theta), 0.0))
            p = _snap_to_body(bvh, Vector((0.0, 0.012, z)), dir_v, offset=off)
            ang_b = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if ang_b < 0.38 and r <= 6:
                p.y += 0.013 * gauss(ang_b, 0.0, 0.20) * (1.0 - 0.35 * f_v)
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

    # --- TAILORED SNUG HOURGLASS CROTCH GUSSET (ZERO SPIKES, ZERO FLAPS, ZERO GROIN POKE!) ---
    # Connect exact 5 front pubis verts (cols 46, 47, 0, 1, 2 = ±15° -> x ~ ±3.8 cm) smoothly underneath
    # to exact 5 back glute-cleft verts (cols 26, 25, 24, 23, 22 = ±15°), ordered Right -> Center -> Left!
    r0 = rings[0]
    front_5 = [r0[46], r0[47], r0[0], r0[1], r0[2]]
    back_5  = [r0[26], r0[25], r0[24], r0[23], r0[22]]

    hw_front = 0.5 * (front_5[4].co.x - front_5[0].co.x)
    hw_back  = 0.5 * (back_5[4].co.x  - back_5[0].co.x)
    # Tailored snug 3.2 cm total gusset width between upper inner thighs (matches real anatomical perineum!)
    hw_mid = 0.016

    gus_rows = []
    gus_steps = (0.20, 0.42, 0.62, 0.82)
    for step in gus_steps:
        hw_lin = hw_front * (1.0 - step) + hw_back * step
        dip = math.sin(math.pi * step) ** 1.25
        hw_cur = hw_lin * (1.0 - dip) + hw_mid * dip

        g_row = []
        for idx in range(5):
            u = (idx - 2) / 2.0  # -1 (Right) .. 0 (Center) .. +1 (Left)
            p_base = front_5[idx].co.lerp(back_5[idx].co, step)
            x_t = u * hw_cur
            y_t = p_base.y
            # Smooth gentle U-cradle right underneath the perineum (c_center.z=0.798 -> briefs sit at 0.792!)
            z_t = 0.806 - 0.0145 * math.sin(math.pi * step) + 0.0038 * (u * u)
            p_cand = Vector((x_t, y_t, z_t))

            # Check ONLY against pelvis BVH (never inner thighs below!) so gusset hugs perineum cleanly!
            loc_p, nor_p, _, _ = bvh_pelv.find_nearest(p_cand)
            if loc_p is not None:
                nn = nor_p.normalized()
                if (p_cand - loc_p).dot(nn) < 0.0048:
                    p_cand = loc_p + nn * 0.0048
            # Strictly guarantee smooth cradle floor & centerline symmetry (NEVER dips below 0.789!)
            p_cand.z = max(0.789, min(p_cand.z, 0.812))
            if idx == 2:
                p_cand.x = 0.0
            g_row.append(bm.verts.new(p_cand))
        gus_rows.append(g_row)

    all_gus = [front_5] + gus_rows + [back_5]
    n_g = len(all_gus) - 1
    for g in range(n_g):
        for i in range(4):
            f = safe_face(bm, (all_gus[g][i], all_gus[g][i + 1], all_gus[g + 1][i + 1], all_gus[g + 1][i]))
            if f:
                for lp, uv in zip(f.loops, ((i / 4.0, g / float(n_g)), ((i + 1) / 4.0, g / float(n_g)),
                                            ((i + 1) / 4.0, (g + 1) / float(n_g)), (i / 4.0, (g + 1) / float(n_g)))):
                    lp[uv_layer].uv = uv

    # --- TAILORED ROLLED TOP WAISTBAND HEM (clean closed top lip; leg openings stay crisp & spike-free!) ---
    hem_inner_verts = set()
    top_r = rings[-1]
    in_top = []
    for k, v in enumerate(top_r):
        theta = 2.0 * math.pi * k / n_seg
        in_dir = Vector((-math.sin(theta), math.cos(theta), 0.0))
        vi = bm.verts.new(v.co + in_dir * 0.0026 + Vector((0.0, 0.0, -0.0016)))
        in_top.append(vi)
        hem_inner_verts.add(vi)
    bridge_rings(bm, top_r, in_top, closed=True)

    # Smooth briefs + gusset gently, then enforce clearance ONLY against pelvis/hips (protecting gusset Z >= 0.789!)
    gus_vert_set = set(v for row in gus_rows for v in row)
    taubin_smooth_bm(bm, iterations=4, lam=0.32, mu=-0.33,
                     mask_fn=lambda v: 0.0 if v in hem_inner_verts else 0.72, pin_boundary=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _ensure_zero_poke(bm, bvh_pelv, min_vert_clear=0.0048, min_face_clear=0.0032, passes=4, exclude_verts=hem_inner_verts)
    for v in gus_vert_set:
        v.co.z = max(0.789, v.co.z)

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
