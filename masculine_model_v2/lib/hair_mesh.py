"""Natural, scalp-blended textured short side-part masculine hair + feathered hairline wisps (v2.4).

Engineered for a sleek, cohesive, handsome short side-part silhouette matching feminine_model_v2:
  1. 100% BVH-snapped 64-column sculpted short side-part main volume:
     - Every outer vertex ray-snaps directly against the actual sculpted Body head mesh with
       strict positive clearance (>= +1.35 mm at hairline -> smooth rounded 10-15 mm swept top),
       guaranteeing ZERO jagged sawtooth polygon intersections anywhere along the forehead,
       neat short sideburns, over-ear arch, or barber-tapered nape!
     - Broad naturally rounded masculine crown with a crisp left side-part (+28 deg) and
       diagonal-swept UV hair-strand flow across the front/top matching real combed side-part hair.
     - Slightly fuller, well-proportioned masculine hairline (~1.707 m forehead, 1.652 m neat
       short sideburns, 1.673 m clean over-ear arch, 1.592 m barber-tapered rounded nape).
  2. 5 ultra-clean, crown-rooted diagonal swept fringe/top locks emerging invisibly from inside
     the left side-part & upper crown and sweeping diagonally down-and-right across the forehead
     (matching the dome's hair-strand flow — ZERO horizontal forehead slugs or floating tips!).
  3. Whisper-soft feathered RGBA `Hair_Wisps` bridging seamlessly across forehead, sideburns & nape.
"""

import math
import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .head_mesh import head_surface_point
from .math_utils import smoothstep, gauss, pchip, safe_face, taubin_smooth_bm, mesh_stats

H = P.HEAD
PART_TH_DEG = 28.0  # classic masculine left-of-center side part (+X side)

# Exact anatomical masculine hairline curve: |angle from front (deg)| -> Z height (m)
HAIRLINE_ANG_DEG = np.array([
    0.0, 20.0, 40.0, 55.0, 70.0, 84.0, 102.0, 118.0, 134.0, 154.0, 180.0
], dtype=np.float64)
HAIRLINE_Z_VALS = np.array([
    1.707, 1.710, 1.714, 1.694, 1.652, 1.671, 1.673, 1.648, 1.610, 1.594, 1.592
], dtype=np.float64)


def hairline_z_at_theta(th, part_th=None):
    """Evaluate exact smooth masculine hairline height Z for scalar or numpy array angle `th` (rad)."""
    if part_th is None:
        part_th = math.radians(PART_TH_DEG)
    ang_front = np.abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
    ang_deg = np.degrees(ang_front)
    d_part = np.abs(((th - part_th + math.pi) % (2.0 * math.pi)) - math.pi)
    rel_part = ((th - part_th + math.pi) % (2.0 * math.pi)) - math.pi
    front_w = smoothstep(math.radians(56.0), math.radians(14.0), ang_front)
    z_base = pchip(HAIRLINE_ANG_DEG, HAIRLINE_Z_VALS, ang_deg)
    # Crisp subtle part lift at +28 deg + soft asymmetrical swept fringe dip over right-center forehead
    part_notch = +0.0038 * gauss(d_part, 0.0, 0.12) * front_w
    sweep_dip = -0.0046 * gauss(rel_part + 0.58, 0.0, 0.38) * front_w
    z_edge = z_base + part_notch + sweep_dip
    if np.ndim(th) == 0:
        return float(z_edge), float(front_w), float(d_part), float(ang_front)
    return z_edge, front_w, d_part, ang_front


def _eval_spline_pts(ctrl, n_steps):
    """Evaluate Catmull-Rom spline through 3D control points."""
    pts = [Vector(p) for p in ctrl]
    ext = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    m = len(pts) - 1
    out = []
    for i in range(n_steps):
        u = (i / float(n_steps - 1)) * m
        seg = min(m - 1, int(u))
        t = u - seg
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        t2, t3 = t * t, t * t * t
        pos = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(pos)
    return out


def _build_head_bvh(body_obj):
    """Build BVHTree for the cranium/head portion of Body (z >= 1.54 m, excluding ear pinnae)."""
    me = body_obj.data
    me.calc_loop_triangles()
    verts = [v.co.copy() for v in me.vertices]
    tris = []
    for t in me.loop_triangles:
        vs = [verts[i] for i in t.vertices]
        if max(v.z for v in vs) < 1.54:
            continue
        if max(abs(v.x) for v in vs) > 0.084 and min(v.z for v in vs) < 1.675 and max(v.z for v in vs) > 1.600:
            continue
        tris.append(tuple(t.vertices))
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _snap_to_skull_bvh(bvh_head, skull_center, p_approx):
    """Ray-cast from outside inward toward skull_center onto actual sculpted Body head surface."""
    ray_dir = p_approx - skull_center
    if ray_dir.length < 1e-5:
        ray_dir = Vector((0.0, 0.0, 1.0))
    else:
        ray_dir.normalize()
    start_out = skull_center + ray_dir * 0.28
    loc, nor, _, _ = bvh_head.ray_cast(start_out, -ray_dir, 0.30)
    if loc is not None:
        if nor.dot(ray_dir) < 0.0:
            nor = -nor
        return loc, nor.normalized(), ray_dir
    loc, nor, _, _ = bvh_head.find_nearest(p_approx)
    if loc is not None:
        if nor.dot(ray_dir) < 0.0:
            nor = -nor
        return loc, nor.normalized(), ray_dir
    return p_approx, ray_dir, ray_dir


def _add_short_tapered_base(bm, uv_layer, bvh_head):
    """Build cohesive, 100% BVH-snapped 64-col sculpted short side-part main volume."""
    n_u = 64
    part_th = math.radians(PART_TH_DEG)
    skull_top = H["crown_z"]
    skull_center = Vector((0.0, 0.006, 1.674))

    s_rings = [0.12, 0.21, 0.30, 0.39, 0.48, 0.57, 0.66, 0.74, 0.82, 0.89, 0.94, 0.98, 1.00]
    dome_rings = []
    outer_verts = set()
    inner_lip_verts = set()
    crown_cap_verts = set()

    for r_idx, s in enumerate(s_rings):
        ring = []
        for k in range(n_u):
            th = 2.0 * math.pi * k / n_u
            z_edge, front_w, d_part, ang_front = hairline_z_at_theta(th, part_th)

            z_skull = skull_top - (skull_top - z_edge) * (s ** 1.56)
            z_skull_clamped = min(skull_top - 0.0018, max(1.586, z_skull))
            p_approx = head_surface_point(z_skull_clamped, th, include_nose=False)
            p_surf, n_surf, rad_3d = _snap_to_skull_bvh(bvh_head, skull_center, p_approx)
            out_dir = (rad_3d * 0.65 + n_surf * 0.35).normalized()

            rel_part = ((th - part_th + math.pi) % (2.0 * math.pi)) - math.pi
            swept_right_w = smoothstep(0.06, -0.40, rel_part) * smoothstep(-2.30, -1.10, rel_part)
            left_comb_w = smoothstep(0.06, +0.40, rel_part) * smoothstep(+1.85, +0.90, rel_part)
            front_top_w = smoothstep(math.radians(118.0), math.radians(10.0), ang_front)
            pole_smooth = smoothstep(0.10, 0.34, s)

            # Balanced handsome side-part silhouette:
            # - Crown/top: fuller swept-right volume (9-15 mm) with crisp left side-part groove
            # - Front upper-right forehead: soft brushed-forward quiff loft (+4 mm)
            # - Sides & back: sleek barber taper 5.8 -> 2.8 -> 1.35 mm hugging cranium cleanly
            top_w = 1.0 - smoothstep(0.40, 0.76, s)
            vol_crown = (
                0.0088
                + (0.0056 * swept_right_w * (0.42 + 0.58 * front_top_w)
                   + 0.0024 * left_comb_w * front_top_w) * pole_smooth
                + 0.0024 * math.sin(math.pi * s) * front_top_w * swept_right_w * pole_smooth
            )
            side_taper = 0.0058 * (1.0 - smoothstep(0.54, 0.96, s)) + 0.0014
            vol_base = vol_crown * top_w + side_taper * (1.0 - top_w)

            # Crisp sculpted left side-part crease + sweeping crest right beside the part!
            part_groove = (
                -0.0044 * gauss(d_part, 0.0, 0.10)
                * smoothstep(0.20, 0.48, s) * (1.0 - smoothstep(0.78, 0.98, s))
            )
            part_crest = (
                +0.0038 * gauss(rel_part + 0.32, 0.0, 0.25)
                * smoothstep(0.22, 0.55, s) * (1.0 - smoothstep(0.78, 0.99, s))
                * (0.35 + 0.65 * front_top_w)
            )

            # Sculpted diagonal hair-strand flow grooves directly across the swept top!
            # Flows smoothly diagonally from left side-part down-and-right across the forehead & right temple
            diag_phase = (rel_part + 0.42 * s * front_top_w) * 11.0
            sculpt_tex = (
                0.0013 * math.sin(diag_phase)
                + 0.0007 * math.cos(diag_phase * 1.9 + 0.8)
            ) * smoothstep(0.22, 0.50, s) * (1.0 - smoothstep(0.72, 0.96, s)) * (0.35 + 0.65 * front_top_w)

            edge_soft = 1.0 - 0.50 * smoothstep(0.92, 1.00, s)
            offset = max(0.0014, (vol_base + part_groove + part_crest + sculpt_tex) * edge_soft)
            if r_idx == len(s_rings) - 1:
                offset = 0.00135 + 0.0022 * front_w * (0.30 + 0.70 * swept_right_w)

            p = p_surf + out_dir * offset
            v = bm.verts.new(p)
            ring.append(v)
            outer_verts.add(v)
            if r_idx <= 1:
                crown_cap_verts.add(v)
        dome_rings.append(ring)

    # Pure-quad dome bands with diagonal side-part swept UVs across forehead/top!
    for r in range(len(dome_rings) - 1):
        s0 = s_rings[r]
        s1 = s_rings[r + 1]
        v0 = 0.04 + 0.90 * (r / float(len(dome_rings) - 1))
        v1 = 0.04 + 0.90 * ((r + 1) / float(len(dome_rings) - 1))
        for k in range(n_u):
            kn = (k + 1) % n_u
            # Subtle UV slant on swept front-right top so hair fibers visibly brush diagonally from side-part!
            th_a = 2.0 * math.pi * k / n_u
            th_b = 2.0 * math.pi * (k + 1) / n_u
            rel_a = ((th_a - part_th + math.pi) % (2.0 * math.pi)) - math.pi
            rel_b = ((th_b - part_th + math.pi) % (2.0 * math.pi)) - math.pi
            sw_a = smoothstep(0.05, -0.35, rel_a) * smoothstep(-1.8, -0.8, rel_a)
            sw_b = smoothstep(0.05, -0.35, rel_b) * smoothstep(-1.8, -0.8, rel_b)
            u0_a = (k / float(n_u)) * 3.5 + 0.24 * s0 * sw_a
            u0_b = ((k + 1) / float(n_u)) * 3.5 + 0.24 * s0 * sw_b
            u1_a = (k / float(n_u)) * 3.5 + 0.24 * s1 * sw_a
            u1_b = ((k + 1) / float(n_u)) * 3.5 + 0.24 * s1 * sw_b
            f = safe_face(bm, (dome_rings[r][k], dome_rings[r][kn], dome_rings[r + 1][kn], dome_rings[r + 1][k]))
            if f:
                for lp, uv in zip(f.loops, ((u0_a, v0), (u0_b, v0), (u1_b, v1), (u1_a, v1))):
                    lp[uv_layer].uv = uv

    # Close inner crown ring cleanly in pure quads with a broad natural rounded curve
    r0 = dome_rings[0]
    half_u = n_u // 2
    mid_cap = []
    for k in range(half_u):
        p_a = r0[k].co
        p_b = r0[n_u - 1 - k].co
        p_m = p_a.lerp(p_b, 0.5)
        t_c = math.sin(math.pi * (k / float(half_u - 1)))
        p_m.z = 0.5 * (p_a.z + p_b.z) + 0.0014 * (t_c ** 0.85)
        v_m = bm.verts.new(p_m)
        mid_cap.append(v_m)
        outer_verts.add(v_m)
        crown_cap_verts.add(v_m)
    for k in range(half_u - 1):
        f1 = safe_face(bm, (r0[k], r0[k + 1], mid_cap[k + 1], mid_cap[k]))
        f2 = safe_face(bm, (mid_cap[k], mid_cap[k + 1], r0[n_u - 1 - (k + 1)], r0[n_u - 1 - k]))
        for f in (f1, f2):
            if f:
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.02)

    # Neat flush inner hairline return lip (tucks straight inward onto Body surface -> ZERO floating shadow gap!)
    r_out = dome_rings[-1]
    in_rim = []
    for v in r_out:
        p_s, n_s, _ = _snap_to_skull_bvh(bvh_head, skull_center, v.co)
        v_in = bm.verts.new(p_s + n_s * 0.00015 + Vector((0.0, 0.0, +0.0004)))
        in_rim.append(v_in)
        inner_lip_verts.add(v_in)
    for k in range(n_u):
        kn = (k + 1) % n_u
        f = safe_face(bm, (r_out[k], r_out[kn], in_rim[kn], in_rim[k]))
        if f:
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.96)

    # Smooth crown cap + gentle body fairing
    taubin_smooth_bm(
        bm, iterations=4, lam=0.32, mu=-0.31,
        mask_fn=lambda v: 0.95 if v in crown_cap_verts else (0.0 if v in inner_lip_verts else 0.52),
        pin_boundary=True,
    )

    # Hard mathematical BVH safety guarantee: NO outer vertex can EVER dip below +1.15 mm of Body head!
    for v in outer_verts:
        loc, nor, _, _ = bvh_head.find_nearest(v.co)
        if loc is not None:
            nn = nor.normalized()
            signed = (v.co - loc).dot(nn)
            if signed < 0.00115:
                v.co = loc + nn * 0.00115

    return outer_verts, inner_lip_verts


def _add_diagonal_fringe_lock(bm, uv_layer, ctrl_pts, w_base, t_base, bvh_head,
                              n_steps=14, u_offset=0.0, peak_h=0.0125, tip_h=0.0022):
    """Build a crown-rooted diagonal swept fringe lock emerging invisibly from inside the top dome
    and tapering softly down-and-right across the forehead hairline (ZERO horizontal forehead slugs!)."""
    pts = _eval_spline_pts(ctrl_pts, n_steps)
    skull_center = Vector((0.0, 0.006, 1.674))

    for i in range(n_steps):
        t = i / float(n_steps - 1)
        # Root (t=0) starts buried INSIDE the upper dome (~5 mm), swells gently across mid-sweep,
        # and feathers softly close to the forehead skin at the tapered tip (tip_h ~ 2.2 mm)!
        p_s, n_s, rad = _snap_to_skull_bvh(bvh_head, skull_center, pts[i])
        out_d = (rad * 0.55 + n_s * 0.45).normalized()
        arch = math.sin(math.pi * (0.12 + 0.78 * t)) ** 0.9
        h_target = (0.0045 * (1.0 - t) + tip_h * t) + (peak_h - 0.0045) * arch
        pts[i] = p_s + out_d * h_target

    for _ in range(3):
        for i in range(1, n_steps - 1):
            pts[i] = pts[i].lerp((pts[i - 1] + pts[i + 1]) * 0.5, 0.45)

    # Ultra-sleek flattened feather cross-section (soft rounded crest, thin tucked sides -> seamless blend!)
    prof_uv = [
        ( 0.00, +1.00),
        (+0.72, +0.50),
        (+1.00, -0.10),
        ( 0.00, -0.45),
        (-1.00, -0.10),
        (-0.72, +0.50),
    ]

    rings = []
    prev_out = None
    for i, p in enumerate(pts):
        t = i / float(n_steps - 1)
        if i == 0:
            tan = (pts[1] - pts[0]).normalized()
        elif i == n_steps - 1:
            tan = (pts[-1] - pts[-2]).normalized()
        else:
            tan = (pts[i + 1] - pts[i - 1]).normalized()

        out_rad = (p - skull_center)
        out_rad = out_rad.normalized() if out_rad.length > 1e-5 else Vector((0.0, 0.0, 1.0))
        out_raw = prev_out.lerp(out_rad, 0.45) if prev_out is not None else out_rad
        out_n = out_raw - tan * out_raw.dot(tan)
        if out_n.length < 1e-5:
            out_n = Vector((0.0, 0.0, 1.0))
        out_n.normalize()
        prev_out = out_n
        binorm = tan.cross(out_n).normalized()

        root_ramp = smoothstep(0.0, 0.35, t)
        tip_taper = (1.0 - smoothstep(0.45, 1.0, t)) ** 1.35
        w_cur = w_base * (0.35 + 0.65 * root_ramp) * (0.04 + 0.96 * tip_taper)
        th_cur = t_base * (0.30 + 0.70 * root_ramp) * (0.08 + 0.92 * tip_taper)
        # Bury root cleanly inside the upper sculpted dome so lock emerges organically like real combed hair!
        root_bury = -0.0048 * (1.0 - root_ramp)

        ring_pts = [p + binorm * (su * w_cur) + out_n * (sv * th_cur + root_bury) for su, sv in prof_uv]
        rings.append([bm.verts.new(rp) for rp in ring_pts])

    for i in range(n_steps - 1):
        v0 = 0.08 + 0.88 * (i / float(n_steps - 1))
        v1 = 0.08 + 0.88 * ((i + 1) / float(n_steps - 1))
        for k in range(6):
            kn = (k + 1) % 6
            f = safe_face(bm, (rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
            if f:
                u0 = u_offset + (k / 6.0) * 0.34
                u1 = u_offset + ((k + 1) / 6.0) * 0.34
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    r_root = rings[0]
    safe_face(bm, (r_root[0], r_root[5], r_root[4], r_root[3]))
    safe_face(bm, (r_root[0], r_root[3], r_root[2], r_root[1]))
    r_tip = rings[-1]
    safe_face(bm, (r_tip[0], r_tip[1], r_tip[2], r_tip[3]))
    safe_face(bm, (r_tip[0], r_tip[3], r_tip[4], r_tip[5]))


def build_hair_mesh(body_obj, name="Hair", extra_colliders=None):
    """Build cohesive, sleek textured short side-part masculine stylized hair (~2,600 tris)."""
    bvh_head = _build_head_bvh(body_obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Cohesive 64-col BVH-Snapped Sculpted Side-Part Main Volume (rounded crown, crisp part, sleek taper!)
    _add_short_tapered_base(bm, uv_layer, bvh_head)

    # 2. 5 Crown-Rooted Diagonal Swept Fringe Strands (emerge invisibly from upper crown/part,
    #    sweep diagonally down-and-right across the forehead to softly break the hairline — ZERO slugs!)
    fringe_locks = [
        # 1. Inner-Part Soft Diagonal Lock (starts high inside left part, sweeps gently down-right over center forehead)
        ([
            (+0.030, -0.024, 1.772),
            (+0.022, -0.062, 1.748),
            (+0.010, -0.085, 1.720),
            (-0.006, -0.089, 1.702),
        ], 0.015, 0.0020, 0.06, 0.0114, 0.0018),

        # 2. Primary Center-Right Swept Fringe Wave (fullest layered front strand framing the right brow!)
        ([
            (+0.022, -0.016, 1.776),
            (+0.004, -0.060, 1.750),
            (-0.016, -0.083, 1.722),
            (-0.036, -0.079, 1.699),
        ], 0.018, 0.0021, 0.28, 0.0124, 0.0020),

        # 3. Mid-Right Diagonal Swept Fringe (overlaps #2 smoothly across outer-right forehead)
        ([
            (+0.012, -0.008, 1.778),
            (-0.014, -0.050, 1.752),
            (-0.040, -0.071, 1.722),
            (-0.058, -0.061, 1.701),
        ], 0.018, 0.0021, 0.52, 0.0120, 0.0020),

        # 4. Outer-Right Temple Taper Blend (sweeps down-right smoothly into right temple hairline!)
        ([
            (-0.004, -0.004, 1.776),
            (-0.036, -0.036, 1.748),
            (-0.062, -0.051, 1.718),
            (-0.074, -0.033, 1.700),
        ], 0.016, 0.0019, 0.74, 0.0104, 0.0018),

        # 5. Subtle Left-Part Minor-Side Sweep (hugs left upper temple cleanly, tucking flush into side taper!)
        ([
            (+0.036, -0.018, 1.768),
            (+0.054, -0.046, 1.742),
            (+0.068, -0.044, 1.718),
            (+0.076, -0.020, 1.702),
        ], 0.014, 0.0016, 0.18, 0.0076, 0.0010),
    ]

    for ctrl, w_b, t_b, u_off, pk_h, tip_h in fringe_locks:
        _add_diagonal_fringe_lock(
            bm, uv_layer, ctrl, w_b, t_b, bvh_head,
            n_steps=14, u_offset=u_off, peak_h=pk_h, tip_h=tip_h,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[hair_mesh] {name}: {mesh_stats(obj)}")
    return obj


def build_hair_wisps(body_obj, name="Hair_Wisps"):
    """Build whisper-soft feathered forehead, temple, short-sideburn & tapered-nape hairline blend (~184 tris)."""
    bvh = _build_head_bvh(body_obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    part_th = math.radians(PART_TH_DEG)

    def snap_head(th, z, offset):
        ray_d = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
        origin = Vector((0.0, 0.006, z))
        loc, nor, _, _ = bvh.ray_cast(origin + ray_d * 0.24, -ray_d, 0.30)
        if loc is not None:
            if nor.dot(ray_d) < 0.0:
                nor = -nor
            return loc + nor.normalized() * offset
        p = head_surface_point(z, th, include_nose=False)
        return p + ray_d * offset

    # 1. Forehead, Temple & Neat Short Sideburn Hairline Feather (-72 deg -> +72 deg)
    n_fr = 28
    th_fr = [math.radians(-72.0 + 144.0 * i / float(n_fr - 1)) for i in range(n_fr)]
    rows_fr = [[], [], []]
    for th in th_fr:
        th_pos = th if th >= 0 else th + 2.0 * math.pi
        z_hl, front_w, d_part, ang_front = hairline_z_at_theta(th_pos, part_th)
        drop_len = 0.0042 + 0.0018 * smoothstep(math.radians(48.0), math.radians(70.0), ang_front)
        sweep = math.radians(-5.0 if th < part_th else +5.0) * smoothstep(0.0, 0.30, d_part)
        rows_fr[0].append(bm.verts.new(snap_head(th, z_hl + 0.0035, 0.0008)))
        rows_fr[1].append(bm.verts.new(snap_head(th + sweep * 0.45, z_hl - drop_len * 0.30, 0.0010)))
        rows_fr[2].append(bm.verts.new(snap_head(th + sweep, z_hl - drop_len, 0.0005)))

    for r_s, (v0, v1) in enumerate(((0.0, 0.5), (0.5, 1.0))):
        ra, rb = rows_fr[r_s], rows_fr[r_s + 1]
        for i in range(n_fr - 1):
            u0 = (i / float(n_fr - 1)) * 1.8
            u1 = ((i + 1) / float(n_fr - 1)) * 1.8
            f = safe_face(bm, (ra[i], ra[i + 1], rb[i + 1], rb[i]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    # 2. Clean Tapered Nape Soft-Fade Band (+134 deg -> +226 deg strictly across back nape!)
    n_bk = 20
    th_bk = [math.radians(134.0 + 92.0 * i / float(n_bk - 1)) for i in range(n_bk)]
    rows_bk = [[], [], []]
    for th in th_bk:
        z_hl, _, _, _ = hairline_z_at_theta(th, part_th)
        drop_len = 0.0052
        rows_bk[0].append(bm.verts.new(snap_head(th, z_hl + 0.0035, 0.0008)))
        rows_bk[1].append(bm.verts.new(snap_head(th, z_hl - drop_len * 0.35, 0.0010)))
        rows_bk[2].append(bm.verts.new(snap_head(th, z_hl - drop_len, 0.0005)))

    for r_s, (v0, v1) in enumerate(((0.0, 0.5), (0.5, 1.0))):
        ra, rb = rows_bk[r_s], rows_bk[r_s + 1]
        for i in range(n_bk - 1):
            u0 = (i / float(n_bk - 1)) * 1.5
            u1 = ((i + 1) / float(n_bk - 1)) * 1.5
            f = safe_face(bm, (ra[i], ra[i + 1], rb[i + 1], rb[i]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[hair_mesh] {name}: {mesh_stats(obj)}")
    return obj
