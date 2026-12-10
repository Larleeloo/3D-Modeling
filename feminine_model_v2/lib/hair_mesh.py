"""Seamless AAA stylized shoulder-flowing layered feminine hair mesh (v2.1, pure quads).

Architecture (designed to flow naturally over shoulders & collarbones with ZERO clipping):
  1. ONE unbroken 40-col sculpted Crown-to-Back Cascade Hair Shell:
     - Smooth rounded side-parted crown dome (x = +0.022)
     - Continuous vertex-for-vertex extrusion wrapping temple -> occiput -> shoulders -> mid-back
     - Layered scalloped V-wave hem + BVH collision draping over BOTH Body and Base_Bralette!
  2. Twelve finely-segmented (16-step PCHIP) almond-ribbon sculpted locks with active
     BVH surface-draping & vertex clearance guard:
     - Side-swept bangs & forehead feather wisp (framing the pretty bare face without hiding it!)
     - Left & Right shoulder-draping front locks curving gracefully OVER the trapezius,
       collarbones & bralette straps onto her upper chest (ZERO shoulder or strap clipping!)
     - Left & Right over-shoulder transition waves & 3 lush layered back wave locks!
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .head_mesh import head_surface_point
from .math_utils import smoothstep, gauss, pchip, safe_face, bridge_rings, taubin_smooth_bm, mesh_stats

H = P.HEAD


def _build_collider_bvh(body_obj, extra_colliders=None):
    """Build combined BVHTree from Body + optional wardrobe meshes (e.g. Base_Bralette)."""
    objs = [body_obj] + [o for o in (extra_colliders or []) if o is not None]
    all_verts = []
    all_tris = []
    offset = 0
    for obj in objs:
        me = obj.data
        me.calc_loop_triangles()
        mw = obj.matrix_world
        for v in me.vertices:
            all_verts.append(mw @ v.co)
        for t in me.loop_triangles:
            all_tris.append((t.vertices[0] + offset, t.vertices[1] + offset, t.vertices[2] + offset))
        offset += len(me.vertices)
    return BVHTree.FromPolygons(all_verts, all_tris, all_triangles=True)


def _eval_spline_pts(ctrl_pts, n_steps):
    """Evaluate a C1-smooth monotone PCHIP 3D curve through control points."""
    m = len(ctrl_pts)
    ts_ctrl = [i / (m - 1) for i in range(m)]
    xs = [p[0] for p in ctrl_pts]
    ys = [p[1] for p in ctrl_pts]
    zs = [p[2] for p in ctrl_pts]
    pts = []
    for k in range(n_steps):
        t = k / (n_steps - 1)
        pts.append(Vector((
            pchip(ts_ctrl, xs, t),
            pchip(ts_ctrl, ys, t),
            pchip(ts_ctrl, zs, t),
        )))
    return pts


def _drape_spline_over_surface(pts, bvh_coll, radius_clear=0.009, start_frac=0.20, front_shoulder_bias=False):
    """Iteratively drape a 3D hair-lock spline smoothly over shoulders/clavicles/chest with zero clipping."""
    n = len(pts)
    draped = [p.copy() for p in pts]
    for _ in range(5):
        for i in range(n):
            t = i / float(n - 1)
            if t < start_frac:
                continue
            p = draped[i]
            loc, nor, _, _ = bvh_coll.find_nearest(p)
            if loc is not None:
                nn = nor.normalized()
                signed = (p - loc).dot(nn)
                if signed < radius_clear:
                    # Push smoothly outside body/bralette surface along outward normal!
                    p_out = loc + nn * radius_clear
                    if front_shoulder_bias and 1.32 <= p.z <= 1.44:
                        # Gently glide front locks forward & slightly upward over shoulder/clavicle
                        p_out.y = min(p_out.y, p.y - 0.002)
                        p_out.z = max(p_out.z, loc.z + 0.004)
                    draped[i] = p_out
        # Smooth 1D curve fairing (preserving anchored scalp roots i <= 2 and flowing tips)
        smoothed = [draped[0].copy()]
        for i in range(1, n - 1):
            t = i / float(n - 1)
            if t < start_frac:
                smoothed.append(draped[i].copy())
            else:
                avg = (draped[i - 1] + draped[i + 1]) * 0.5
                smoothed.append(draped[i].lerp(avg, 0.34))
        smoothed.append(draped[-1].copy())
        draped = smoothed

    # Final strict clearance pass so centerline NEVER grazes or penetrates surface!
    for i in range(n):
        t = i / float(n - 1)
        if t < start_frac:
            continue
        loc, nor, _, _ = bvh_coll.find_nearest(draped[i])
        if loc is not None:
            nn = nor.normalized()
            if (draped[i] - loc).dot(nn) < radius_clear:
                draped[i] = loc + nn * radius_clear
    return draped


def _add_continuous_crown_and_cascade(bm, uv_layer, bvh_coll):
    """Build ONE unbroken 40-col crown dome -> flowing shoulder & back hair cascade (zero shelf!)."""
    n_u = 40
    part_th = math.radians(17.0)  # natural left-of-center side part (+X ~ 0.022 m)
    skull_top = H["crown_z"]
    skull_center = Vector((0.0, 0.008, 1.592))

    # 8 smooth radial rings from crown top out to hairline / temple / occiput equator
    s_rings = [0.14, 0.28, 0.43, 0.58, 0.72, 0.84, 0.93, 1.00]
    dome_rings = []

    for r_i, s in enumerate(s_rings):
        ring = []
        for k in range(n_u):
            th = 2.0 * math.pi * k / n_u
            ang_front = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
            d_part = abs(((th - part_th + math.pi) % (2.0 * math.pi)) - math.pi)

            front_w = smoothstep(math.radians(78.0), math.radians(18.0), ang_front)
            side_w = smoothstep(math.radians(135.0), math.radians(70.0), ang_front) * (1.0 - front_w)
            z_edge = 1.548 + 0.038 * side_w + 0.074 * front_w
            z_edge += 0.006 * gauss(d_part, 0.0, 0.28) * front_w

            z_skull = skull_top - (skull_top - z_edge) * (s ** 1.95)
            z_skull_clamped = min(skull_top - 0.0025, max(1.48, z_skull))
            p_head = head_surface_point(z_skull_clamped, th, include_nose=False)

            rad_3d = p_head - skull_center
            rad_3d = rad_3d.normalized() if rad_3d.length > 1e-5 else Vector((0.0, 0.0, 1.0))

            vol_base = 0.0135 + 0.0024 * math.sin(math.pi * s) - 0.0028 * smoothstep(0.60, 1.0, s) * (1.0 - front_w)
            part_dip = -0.0036 * gauss(d_part, 0.0, 0.20) * smoothstep(0.08, 0.72, s) * (1.0 - 0.5 * smoothstep(0.75, 1.0, s))
            hairline_tuck = 1.0 - 0.90 * front_w * smoothstep(0.74, 1.0, s)
            offset = (vol_base + part_dip) * hairline_tuck

            wave_u = 0.0022 * math.sin(th * 5.0 + 0.4) * smoothstep(0.65, 1.0, s) * (1.0 - front_w)
            p = p_head + rad_3d * (offset + wave_u)
            ring.append(bm.verts.new(p))
        dome_rings.append(ring)

    # Bridge radial dome rings
    for r in range(len(dome_rings) - 1):
        v0 = 0.02 + 0.36 * (r / (len(dome_rings) - 1))
        v1 = 0.02 + 0.36 * ((r + 1) / (len(dome_rings) - 1))
        for k in range(n_u):
            kn = (k + 1) % n_u
            f = safe_face(bm, (dome_rings[r][k], dome_rings[r][kn], dome_rings[r + 1][kn], dome_rings[r + 1][k]))
            if f:
                u0 = (k / n_u) * 3.0
                u1 = ((k + 1) / n_u) * 3.0
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_layer].uv = uv

    # Close inner crown ring (n_u=40 -> 20 mid_cap verts) cleanly as flush rounded dome!
    r0 = dome_rings[0]
    half_u = n_u // 2
    mid_cap = []
    for k in range(half_u):
        p_a = r0[k].co
        p_b = r0[n_u - 1 - k].co
        p_m = p_a.lerp(p_b, 0.5)
        t_c = math.sin(math.pi * (k / float(half_u - 1)))
        p_m.z = max(p_a.z, p_b.z) + 0.0018 * t_c
        mid_cap.append(bm.verts.new(p_m))
    for k in range(half_u - 1):
        f1 = safe_face(bm, (r0[k], r0[k + 1], mid_cap[k + 1], mid_cap[k]))
        f2 = safe_face(bm, (mid_cap[k], mid_cap[k + 1], r0[n_u - 1 - (k + 1)], r0[n_u - 1 - k]))
        for f in (f1, f2):
            if f:
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.01)

    # === SEAMLESS FLOWING BACK & SHOULDER CASCADE (CONTINUES DIRECTLY FROM DOME EQUATOR BEHIND EARS!) ===
    # Columns k = 8..32 (25 cols starting cleanly behind L/R ears -> ZERO deltoid/armpit corner snag!)
    casc_cols = list(range(8, 33))
    n_c = len(casc_cols)
    n_drop = 14

    eq_ring = [dome_rings[-1][k] for k in casc_cols]
    casc_rings = [eq_ring]

    for d_i in range(1, n_drop + 1):
        t = d_i / float(n_drop)
        ring_d = []
        for idx_c, k in enumerate(casc_cols):
            u_arc = idx_c / float(n_c - 1)  # 0 behind left ear -> 0.5 back center -> 1 behind right ear
            th = 2.0 * math.pi * k / n_u
            p_eq = eq_ring[idx_c].co

            # Lush layered V-cut hemline: longest at center back (z=1.225), layered higher behind shoulders (z=1.345)!
            center_w = math.sin(math.pi * u_arc) ** 0.76
            scallop = 0.020 * (math.sin(u_arc * math.pi * 5.0) ** 2) * center_w
            z_bottom = 1.348 - 0.120 * center_w - scallop
            z = p_eq.z + (z_bottom - p_eq.z) * (t ** 1.04)

            # Soft organic shoulder drape & flowing S-wave over rear trapezius & scapulae
            shoulder_flare = 0.026 * math.sin(math.pi * min(1.0, t * 0.90)) * (0.45 + 0.55 * center_w)
            s_wave = 0.0095 * math.sin(t * math.pi * 1.90 - 0.35 + u_arc * 2.0) * smoothstep(0.10, 0.88, t)
            lobe_wave = 0.0062 * math.sin(th * 5.0 + 0.4 + t * 1.0) * (0.35 + 0.65 * math.sin(math.pi * t))

            # Sweep side cascade borders smoothly BEHIND shoulders (y >= +0.068) so they never poke forward over deltoids!
            temple_pull_back = (1.0 - center_w) * 0.064 * smoothstep(0.0, 0.60, t)
            tip_taper = 1.0 - 0.22 * smoothstep(0.50, 1.0, t)

            x_base = p_eq.x * (1.0 + 0.10 * math.sin(math.pi * t)) * tip_taper
            y_base = p_eq.y + temple_pull_back + shoulder_flare + s_wave + lobe_wave
            if z < 1.46:
                y_base = max(y_base, 0.068)

            cand = Vector((x_base, y_base, z))
            loc, nor, _, _ = bvh_coll.find_nearest(cand)
            if loc is not None:
                nn = nor.normalized()
                min_clear = 0.011 + 0.004 * (1.0 - t)
                if (cand - loc).dot(nn) < min_clear:
                    cand = loc + nn * min_clear
                    if cand.y < 0.065 and z < 1.45:
                        cand.y = max(cand.y, loc.y + min_clear)

            ring_d.append(bm.verts.new(cand))
        casc_rings.append(ring_d)

    # Bridge outer cascade faces
    for d_i in range(n_drop):
        v0 = 0.38 + 0.60 * (d_i / float(n_drop))
        v1 = 0.38 + 0.60 * ((d_i + 1) / float(n_drop))
        for j in range(n_c - 1):
            f = safe_face(bm, (casc_rings[d_i][j], casc_rings[d_i][j + 1],
                               casc_rings[d_i + 1][j + 1], casc_rings[d_i + 1][j]))
            if f:
                u0 = (casc_cols[j] / float(n_u)) * 3.0
                u1 = (casc_cols[j + 1] / float(n_u)) * 3.0
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_layer].uv = uv

    # Clean inner lining shell tucked behind cascade (0 non-manifold edges, zero shoulder clipping!)
    inner_rings = []
    for d_i in range(0, n_drop):
        t = d_i / float(n_drop)
        thick = 0.0072 * (1.0 - 0.55 * (t ** 1.4))
        in_r = []
        for j in range(n_c):
            p_out = casc_rings[d_i][j].co
            in_dir = Vector((-p_out.x, 0.02 - p_out.y, 0.0))
            if in_dir.length > 1e-5:
                in_dir.normalize()
            p_in = p_out + in_dir * thick
            if d_i > 0:
                loc, nor, _, _ = bvh_coll.find_nearest(p_in)
                if loc is not None:
                    nn = nor.normalized()
                    if (p_in - loc).dot(nn) < 0.0045:
                        p_in = loc + nn * 0.0045
            in_r.append(bm.verts.new(p_in))
        inner_rings.append(in_r)
    inner_rings.append(casc_rings[-1])

    for d_i in range(n_drop):
        v0 = 0.38 + 0.60 * (d_i / float(n_drop))
        v1 = 0.38 + 0.60 * ((d_i + 1) / float(n_drop))
        for j in range(n_c - 1):
            f = safe_face(bm, (inner_rings[d_i][j + 1], inner_rings[d_i][j],
                               inner_rings[d_i + 1][j], inner_rings[d_i + 1][j + 1]))
            if f:
                u0 = (casc_cols[j] / float(n_u)) * 3.0
                u1 = (casc_cols[j + 1] / float(n_u)) * 3.0
                for lp, uv in zip(f.loops, [(u1, v0), (u0, v0), (u0, v1), (u1, v1)]):
                    lp[uv_layer].uv = uv

    for d_i in range(0, n_drop - 1):
        safe_face(bm, (casc_rings[d_i][0], casc_rings[d_i + 1][0],
                       inner_rings[d_i + 1][0], inner_rings[d_i][0]))
        safe_face(bm, (casc_rings[d_i + 1][-1], casc_rings[d_i][-1],
                       inner_rings[d_i][-1], inner_rings[d_i + 1][-1]))


def _add_sculpted_framing_lock(bm, uv_layer, ctrl_pts, w_base, t_base, bvh_coll,
                               n_steps=18, twist_deg=0.0, u_offset=0.0,
                               drape=True, front_shoulder_bias=False):
    """Add a silky, kink-free almond-cross-section sculpted hair lock draped smoothly over Body + Bralette!"""
    pts = _eval_spline_pts(ctrl_pts, n_steps)
    if drape and bvh_coll is not None:
        pts = _drape_spline_over_surface(
            pts, bvh_coll,
            radius_clear=max(0.0100, t_base + 0.0068),
            start_frac=0.22,
            front_shoulder_bias=front_shoulder_bias,
        )

    prof_uv = [
        ( 0.00, +1.00),  # 0: outer crest ridge
        (+0.62, +0.58),  # 1: outer right bevel
        (+1.00, -0.10),  # 2: right tapered edge
        ( 0.00, -0.65),  # 3: tucked inner back face
        (-1.00, -0.10),  # 4: left tapered edge
        (-0.62, +0.58),  # 5: outer left bevel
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

        # Smooth continuous radial outward reference (NEVER switches discontinuously at z=1.46 -> ZERO bowtie kinks!)
        axis_y = 0.005 if p.z > 1.48 else 0.014
        out_rad = Vector((p.x, p.y - axis_y, (p.z - 1.58) * 0.25))
        if out_rad.length < 1e-5:
            out_rad = Vector((0.0, -1.0, 0.0))
        out_rad.normalize()

        # Gently blend toward nearest chest/shoulder surface normal ONLY smoothly over z=1.48..1.34!
        w_surf = smoothstep(1.48, 1.34, p.z) if (bvh_coll is not None and t >= 0.35) else 0.0
        if w_surf > 0.01:
            loc, nor, _, dist = bvh_coll.find_nearest(p)
            if loc is not None and dist < 0.06:
                nn = nor.normalized()
                if nn.dot(out_rad) > -0.2:
                    out_rad = out_rad.lerp(nn, w_surf * 0.65).normalized()

        # Gram-Schmidt parallel transport from previous ring -> guarantees ZERO sudden ribbon twist or pinch!
        if prev_out is not None:
            out_raw = prev_out.lerp(out_rad, 0.35)
        else:
            out_raw = out_rad
        out_n = out_raw - tan * out_raw.dot(tan)
        if out_n.length < 1e-5:
            out_n = Vector((0.0, -1.0, 0.0))
        out_n.normalize()
        prev_out = out_n
        binorm = tan.cross(out_n).normalized()

        tw = math.radians(twist_deg * t)
        ct, st = math.cos(tw), math.sin(tw)
        bn = binorm * ct + out_n * st
        on = -binorm * st + out_n * ct

        root_ramp = smoothstep(0.0, 0.44, t)
        tip_taper = (1.0 - smoothstep(0.46, 1.0, t)) ** 1.25
        w_cur = w_base * (0.04 + 0.96 * root_ramp) * (0.03 + 0.97 * tip_taper)
        th_cur = t_base * (0.06 + 0.94 * root_ramp) * (0.06 + 0.94 * tip_taper)
        in_tuck = -0.0150 * (1.0 - root_ramp)

        # Ring-level uniform collision clearance (shifts whole ring intact -> ZERO crumpled/zig-zag edges!)
        ring_pts = [p + bn * (su * w_cur) + on * (sv * th_cur + in_tuck) for su, sv in prof_uv]
        if drape and bvh_coll is not None and t >= 0.30:
            max_push = Vector((0.0, 0.0, 0.0))
            min_v = 0.0040 if p.z < 1.46 else 0.0022
            for rp in ring_pts:
                loc, nor, _, _ = bvh_coll.find_nearest(rp)
                if loc is not None:
                    nn = nor.normalized()
                    pen = min_v - (rp - loc).dot(nn)
                    if pen > 0.0:
                        d = nn * pen
                        if d.length > max_push.length:
                            max_push = d
            if max_push.length > 1e-5:
                ring_pts = [rp + max_push for rp in ring_pts]

        rings.append([bm.verts.new(rp) for rp in ring_pts])

    for i in range(n_steps - 1):
        v0 = 0.05 + 0.92 * (i / float(n_steps - 1))
        v1 = 0.05 + 0.92 * ((i + 1) / float(n_steps - 1))
        for k in range(6):
            kn = (k + 1) % 6
            f = safe_face(bm, (rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
            if f:
                u0 = u_offset + (k / 6.0) * 0.45
                u1 = u_offset + ((k + 1) / 6.0) * 0.45
                for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    lp[uv_layer].uv = uv

    r_root = rings[0]
    safe_face(bm, (r_root[0], r_root[5], r_root[4], r_root[3]))
    safe_face(bm, (r_root[0], r_root[3], r_root[2], r_root[1]))
    r_tip = rings[-1]
    safe_face(bm, (r_tip[0], r_tip[1], r_tip[2], r_tip[3]))
    safe_face(bm, (r_tip[0], r_tip[3], r_tip[4], r_tip[5]))


def build_hair_mesh(body_obj, name="Hair", extra_colliders=None):
    """Build lush silky shoulder-flowing stylized hair (~4,600 tris, 100% pure quads, ZERO root bumps or shoulder kinks!)."""
    bvh_coll = _build_collider_bvh(body_obj, extra_colliders=extra_colliders)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Seamless Continuous 40-Col Sculpted Crown-to-Back Cascade
    _add_continuous_crown_and_cascade(bm, uv_layer, bvh_coll)

    # 2. Twelve Silky Sculpted Framing, Shoulder-Draping & Layered Back Wave Locks
    # (ctrl_pts, half_width, half_thick, twist_deg, u_offset, front_shoulder_bias)
    locks = [
        # --- A. SOFT FLATTERING FACE-FRAMING BANGS (roots deeply inside part -> arches ABOVE brows, zero blunt caps!) ---
        # 1. Hero Side-Swept Bang (emerges seamlessly inside side-part, arches gracefully above right brow -> right collarbone!)
        ([
            (+0.020, -0.018, 1.650),
            (-0.008, -0.082, 1.630),
            (-0.048, -0.076, 1.610),
            (-0.074, -0.050, 1.568),
            (-0.085, -0.038, 1.510),
            (-0.086, -0.056, 1.444),
            (-0.078, -0.082, 1.388),
            (-0.068, -0.104, 1.335),
        ], 0.025, 0.0044, -5.0, 0.10, True),

        # 2. Delicate Forehead Feather Wisp (softly frames upper right temple without covering eye/brow!)
        ([
            (+0.014, -0.022, 1.646),
            (-0.018, -0.084, 1.622),
            (-0.054, -0.072, 1.600),
            (-0.072, -0.048, 1.560),
            (-0.078, -0.042, 1.518),
        ], 0.014, 0.0030, -3.0, 0.45, False),

        # 3. Left Side-Part Framing Sweep (emerges seamlessly inside part -> glides gracefully beside left cheek & collarbone!)
        ([
            (+0.022, -0.018, 1.650),
            (+0.048, -0.078, 1.628),
            (+0.072, -0.054, 1.588),
            (+0.084, -0.036, 1.530),
            (+0.086, -0.054, 1.458),
            (+0.080, -0.082, 1.394),
            (+0.070, -0.106, 1.334),
        ], 0.024, 0.0044, +5.0, 0.72, True),

        # --- B. SILKY OVER-SHOULDER FRONT CHEST LOCKS (Sweep smoothly OVER clavicles onto upper chest with tapered ends!) ---
        # 4. Left Hero Shoulder-Draping Lock
        ([
            (+0.042, -0.018, 1.630),
            (+0.080, -0.020, 1.568),
            (+0.092, -0.022, 1.498),
            (+0.094, -0.044, 1.430),
            (+0.088, -0.078, 1.374),
            (+0.076, -0.112, 1.322),
            (+0.066, -0.132, 1.275),
        ], 0.018, 0.0044, +5.0, 0.24, True),

        # 5. Right Hero Shoulder-Draping Lock
        ([
            (-0.042, -0.018, 1.630),
            (-0.080, -0.020, 1.568),
            (-0.092, -0.022, 1.498),
            (-0.094, -0.044, 1.430),
            (-0.088, -0.078, 1.374),
            (-0.076, -0.112, 1.322),
            (-0.066, -0.132, 1.275),
        ], 0.018, 0.0044, -5.0, 0.58, True),

        # 6. Left Collarbone Inner Wisp
        ([
            (+0.038, -0.024, 1.624),
            (+0.076, -0.032, 1.562),
            (+0.084, -0.034, 1.494),
            (+0.080, -0.058, 1.428),
            (+0.070, -0.090, 1.372),
            (+0.060, -0.112, 1.322),
        ], 0.012, 0.0034, +4.0, 0.35, True),

        # 7. Right Collarbone Inner Wisp
        ([
            (-0.038, -0.024, 1.624),
            (-0.076, -0.032, 1.562),
            (-0.084, -0.034, 1.494),
            (-0.080, -0.058, 1.428),
            (-0.070, -0.090, 1.372),
            (-0.060, -0.112, 1.322),
        ], 0.012, 0.0034, -4.0, 0.68, True),

        # --- C. SIDE-TO-BACK OVER-SHOULDER TRANSITION WAVES (deep crown roots -> silky side profile!) ---
        # 8. Left Rear-Shoulder Wave Lock
        ([
            (+0.040, +0.012, 1.622),
            (+0.084, +0.030, 1.554),
            (+0.096, +0.046, 1.478),
            (+0.104, +0.064, 1.406),
            (+0.098, +0.080, 1.335),
            (+0.086, +0.092, 1.268),
        ], 0.018, 0.0046, +4.0, 0.16, False),

        # 9. Right Rear-Shoulder Wave Lock
        ([
            (-0.040, +0.012, 1.622),
            (-0.084, +0.030, 1.554),
            (-0.096, +0.046, 1.478),
            (-0.104, +0.064, 1.406),
            (-0.098, +0.080, 1.335),
            (-0.086, +0.092, 1.268),
        ], 0.018, 0.0046, -4.0, 0.82, False),

        # --- D. SEAMLESS LAYERED BACK CASCADE WAVE LOCKS (Roots deeply buried inside crown -> ZERO protruding caps!) ---
        # 10. Back-Left Flowing Layered Wave
        ([
            (+0.020, +0.022, 1.630),
            (+0.044, +0.088, 1.578),
            (+0.058, +0.118, 1.490),
            (+0.064, +0.130, 1.395),
            (+0.054, +0.130, 1.300),
            (+0.044, +0.122, 1.222),
        ], 0.023, 0.0048, +3.0, 0.22, False),

        # 11. Back-Center Hero V-Wave Lock
        ([
            ( 0.000, +0.024, 1.632),
            (+0.004, +0.094, 1.578),
            (-0.003, +0.124, 1.488),
            (-0.004, +0.136, 1.390),
            (+0.003, +0.134, 1.295),
            ( 0.000, +0.120, 1.202),
        ], 0.025, 0.0050, 0.0, 0.50, False),

        # 12. Back-Right Flowing Layered Wave
        ([
            (-0.020, +0.022, 1.630),
            (-0.044, +0.088, 1.578),
            (-0.058, +0.118, 1.490),
            (-0.064, +0.130, 1.395),
            (-0.054, +0.130, 1.300),
            (-0.044, +0.122, 1.222),
        ], 0.023, 0.0048, -3.0, 0.78, False),
    ]

    for ctrl, w_b, t_b, tw, u_off, sh_bias in locks:
        _add_sculpted_framing_lock(
            bm, uv_layer, ctrl, w_b, t_b, bvh_coll,
            n_steps=18, twist_deg=tw, u_offset=u_off,
            drape=True, front_shoulder_bias=sh_bias,
        )

    # Gentle volume-preserving fairing for silky stylized highlights!
    taubin_smooth_bm(bm, iterations=2, lam=0.25, mu=-0.26, pin_boundary=True)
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
