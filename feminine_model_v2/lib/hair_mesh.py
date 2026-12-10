"""Natural, scalp-blended stylized layered hair + feathered hairline wisps (v2.2).

Eliminates the "hat/helmet sitting on the head" silhouette via:
  1. Low-profile fitted crown dome hugging the skull closely (4-8.5 mm volume, NOT a
     15 mm puffy dome!) with a real sunken side-part and a curved organic hairline
     tucked flush into the scalp (ZERO overhanging forehead ledge!).
  2. Multi-wave sculpted hair lock ridges built directly into the continuous 40-col
     crown-to-back cascade (eliminating chunky separate tubes sticking out of the back!).
  3. 8 sleek, thin Gram-Schmidt parallel-transport framing & shoulder-draping locks
     colliding cleanly against combined Body + Base_Bralette BVH.
  4. Lightweight (~360 tris) alpha-feathered `Hair_Wisps` layer hugging the forehead
     hairline, temples, and delicate framing tendrils so hair melts organically out of
     her forehead skin.
"""

import math
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .head_mesh import head_surface_point
from .math_utils import smoothstep, gauss, safe_face, taubin_smooth_bm, mesh_stats

H = P.HEAD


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


def _build_collider_bvh(body_obj, extra_colliders=None):
    """Build combined BVHTree from Body + optional wardrobe meshes (e.g. Base_Bralette)."""
    verts = []
    tris = []
    objs = [body_obj] + ([o for o in (extra_colliders or []) if o is not None])
    for obj in objs:
        me = obj.data
        me.calc_loop_triangles()
        v_off = len(verts)
        verts.extend(v.co.copy() for v in me.vertices)
        tris.extend(
            (t.vertices[0] + v_off, t.vertices[1] + v_off, t.vertices[2] + v_off)
            for t in me.loop_triangles
        )
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def _drape_spline_over_surface(pts, bvh, radius_clear=0.0095, start_frac=0.22,
                               front_shoulder_bias=False):
    """Smoothly drape a hair lock centerline over Body + Wardrobe without kinks or clipping."""
    n = len(pts)
    draped = [p.copy() for p in pts]
    for _pass in range(5):
        for i in range(1, n):
            t = i / float(n - 1)
            if t < start_frac:
                continue
            p = draped[i]
            loc, nor, _, _ = bvh.find_nearest(p)
            if loc is not None:
                nn = nor.normalized()
                signed = (p - loc).dot(nn)
                if signed < radius_clear:
                    push = nn * (radius_clear - signed + 0.0012)
                    if front_shoulder_bias and p.z < 1.44 and push.y > 0.0:
                        push.y *= 0.25
                        push.z = max(push.z, 0.0025)
                    draped[i] = p + push
        for i in range(1, n - 1):
            t = i / float(n - 1)
            if t < start_frac * 0.7:
                continue
            avg = (draped[i - 1] + draped[i + 1]) * 0.5
            draped[i] = draped[i].lerp(avg, 0.44)
    for i in range(1, n):
        t = i / float(n - 1)
        if t < start_frac:
            continue
        loc, nor, _, _ = bvh.find_nearest(draped[i])
        if loc is not None:
            nn = nor.normalized()
            if (draped[i] - loc).dot(nn) < radius_clear:
                draped[i] = loc + nn * radius_clear
    return draped


def _hairline_z_at_theta(th, part_th):
    """Organic side-parted feminine curved hairline (soft rounded oval forehead arch, part notch, curved temples)."""
    ang_front = abs(((th + math.pi) % (2.0 * math.pi)) - math.pi)
    d_part = abs(((th - part_th + math.pi) % (2.0 * math.pi)) - math.pi)
    front_w = smoothstep(math.radians(72.0), math.radians(14.0), ang_front)
    side_w = smoothstep(math.radians(125.0), math.radians(62.0), ang_front) * (1.0 - front_w)
    # Soft rounded oval forehead arch (never flat-horizontal!) peaking gently at side-part (+18 deg)
    arch_oval = 0.006 * math.cos(min(math.pi * 0.5, ang_front * 1.6)) * front_w
    z_edge = 1.536 + 0.036 * side_w + 0.079 * front_w + arch_oval
    z_edge += 0.005 * gauss(d_part, 0.0, 0.20) * front_w
    z_edge -= 0.010 * gauss(ang_front, math.radians(48.0), 0.28) * smoothstep(math.radians(82.0), math.radians(24.0), ang_front)
    return z_edge, front_w, side_w, d_part, ang_front


def _add_continuous_crown_and_cascade(bm, uv_layer, bvh_coll):
    """Build ONE unbroken low-profile 40-col crown dome -> sculpted wavy back cascade (ZERO hat look!)."""
    n_u = 40
    part_th = math.radians(18.0)  # natural left-of-center side part (+X ~ 0.022 m)
    skull_top = H["crown_z"]
    skull_center = Vector((0.0, 0.008, 1.590))

    # 9 smooth radial rings from crown top out to flush-tucked hairline / temple / occiput equator
    s_rings = [0.12, 0.24, 0.37, 0.50, 0.63, 0.75, 0.85, 0.93, 1.00]
    dome_rings = []

    for r_i, s in enumerate(s_rings):
        ring = []
        for k in range(n_u):
            th = 2.0 * math.pi * k / n_u
            z_edge, front_w, side_w, d_part, ang_front = _hairline_z_at_theta(th, part_th)

            z_skull = skull_top - (skull_top - z_edge) * (s ** 1.88)
            z_skull_clamped = min(skull_top - 0.0020, max(1.48, z_skull))
            p_head = head_surface_point(z_skull_clamped, th, include_nose=False)

            rad_3d = p_head - skull_center
            rad_3d = rad_3d.normalized() if rad_3d.length > 1e-5 else Vector((0.0, 0.0, 1.0))

            vol_base = (0.0052 + 0.0026 * (1.0 - front_w)) + 0.0012 * math.sin(math.pi * s)
            part_dip = -0.0032 * gauss(d_part, 0.0, 0.13) * smoothstep(0.06, 0.72, s) * (1.0 - 0.65 * smoothstep(0.78, 1.0, s))
            part_flank_lift = +0.0016 * gauss(abs(d_part - 0.28), 0.0, 0.16) * smoothstep(0.18, 0.72, s) * (1.0 - smoothstep(0.82, 1.0, s))
            temple_drape = +0.0032 * gauss(ang_front, math.radians(78.0), 0.36) * smoothstep(0.50, 1.0, s)

            tuck_zone = front_w * (1.0 - 0.55 * gauss(ang_front, math.radians(64.0), 0.22))
            tuck_curve = smoothstep(0.66, 1.0, s)
            offset = (vol_base + part_dip + part_flank_lift) * (1.0 - 0.98 * tuck_zone * tuck_curve) - 0.0011 * front_w * smoothstep(0.88, 1.0, s) + temple_drape

            wave_u = (0.0018 * math.sin(th * 7.0 + 0.4) + 0.0010 * math.cos(th * 13.0 - 0.6)) * smoothstep(0.55, 1.0, s) * (1.0 - front_w)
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
        p_m.z = max(p_a.z, p_b.z) + 0.0012 * t_c
        mid_cap.append(bm.verts.new(p_m))
    for k in range(half_u - 1):
        f1 = safe_face(bm, (r0[k], r0[k + 1], mid_cap[k + 1], mid_cap[k]))
        f2 = safe_face(bm, (mid_cap[k], mid_cap[k + 1], r0[n_u - 1 - (k + 1)], r0[n_u - 1 - k]))
        for f in (f1, f2):
            if f:
                for lp in f.loops:
                    lp[uv_layer].uv = (0.5, 0.01)

    # === SEAMLESS SCULPTED WAVY BACK CASCADE (CONTINUES DIRECTLY FROM TEMPLES/EARS AROUND BACK!) ===
    casc_cols = list(range(7, 34))
    n_c = len(casc_cols)
    n_drop = 15

    eq_ring = [dome_rings[-1][k] for k in casc_cols]
    casc_rings = [eq_ring]

    for d_i in range(1, n_drop + 1):
        t = d_i / float(n_drop)
        ring_d = []
        for idx_c, k in enumerate(casc_cols):
            u_arc = idx_c / float(n_c - 1)
            th = 2.0 * math.pi * k / n_u
            p_eq = eq_ring[idx_c].co

            center_w = math.sin(math.pi * u_arc) ** 0.78
            scallop = 0.020 * (math.sin(u_arc * math.pi * 6.0) ** 2) * center_w
            z_bottom = 1.352 - 0.128 * center_w - scallop
            z = p_eq.z + (z_bottom - p_eq.z) * (t ** 1.04)

            shoulder_flare = 0.022 * math.sin(math.pi * min(1.0, t * 0.90)) * (0.45 + 0.55 * center_w)
            s_wave = 0.0090 * math.sin(t * math.pi * 1.90 - 0.35 + u_arc * 2.4) * smoothstep(0.08, 0.88, t)
            lobe_wave = (
                0.0064 * math.sin(th * 7.0 + 0.4 + t * 1.1)
                + 0.0030 * math.cos(th * 13.0 - 0.6 - t * 0.9)
            ) * (0.30 + 0.70 * math.sin(math.pi * t))

            # Smooth gentle behind-ear drape sweep (eliminates sharp diagonal crease behind ear in Side view!)
            temple_pull_back = (1.0 - center_w) * 0.072 * smoothstep(0.05, 0.72, t)
            tip_taper = 1.0 - 0.24 * smoothstep(0.46, 1.0, t)

            x_base = p_eq.x * (1.0 + 0.05 * math.sin(math.pi * t)) * tip_taper
            y_base = p_eq.y + temple_pull_back + shoulder_flare + s_wave + lobe_wave
            if z < 1.52:
                y_base = max(y_base, 0.022 + 0.044 * smoothstep(1.52, 1.43, z))

            cand = Vector((x_base, y_base, z))
            loc, nor, _, _ = bvh_coll.find_nearest(cand)
            if loc is not None:
                nn = nor.normalized()
                min_clear = 0.0095 + 0.0035 * (1.0 - t)
                if (cand - loc).dot(nn) < min_clear:
                    cand = loc + nn * min_clear
                    if cand.y < 0.064 and z < 1.45:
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

    # Clean inner lining shell tucked behind cascade
    inner_rings = []
    for d_i in range(0, n_drop):
        t = d_i / float(n_drop)
        thick = 0.0064 * (1.0 - 0.55 * (t ** 1.4))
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
                    if (p_in - loc).dot(nn) < 0.0040:
                        p_in = loc + nn * 0.0040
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
    """Add a sleek, thin, silky almond-ribbon framing lock emerging smoothly from inside the part/crown."""
    pts = _eval_spline_pts(ctrl_pts, n_steps)
    if drape and bvh_coll is not None:
        pts = _drape_spline_over_surface(
            pts, bvh_coll,
            radius_clear=max(0.0072, t_base + 0.0044),
            start_frac=0.22,
            front_shoulder_bias=front_shoulder_bias,
        )

    prof_uv = [
        ( 0.00, +1.00),  # 0: outer crest ridge
        (+0.64, +0.52),  # 1: outer right bevel
        (+1.00, -0.15),  # 2: right thin tapered edge
        ( 0.00, -0.55),  # 3: tucked inner face
        (-1.00, -0.15),  # 4: left thin tapered edge
        (-0.64, +0.52),  # 5: outer left bevel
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

        axis_y = 0.005 if p.z > 1.48 else 0.014
        out_rad = Vector((p.x, p.y - axis_y, (p.z - 1.58) * 0.25))
        if out_rad.length < 1e-5:
            out_rad = Vector((0.0, -1.0, 0.0))
        out_rad.normalize()

        w_surf = smoothstep(1.48, 1.34, p.z) if (bvh_coll is not None and t >= 0.35) else 0.0
        if w_surf > 0.01:
            loc, nor, _, dist = bvh_coll.find_nearest(p)
            if loc is not None and dist < 0.06:
                nn = nor.normalized()
                if nn.dot(out_rad) > -0.2:
                    out_rad = out_rad.lerp(nn, w_surf * 0.65).normalized()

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

        root_ramp = smoothstep(0.0, 0.54, t)
        tip_taper = (1.0 - smoothstep(0.46, 1.0, t)) ** 1.25
        w_cur = w_base * (0.04 + 0.96 * root_ramp) * (0.03 + 0.97 * tip_taper)
        th_cur = t_base * (0.06 + 0.94 * root_ramp) * (0.06 + 0.94 * tip_taper)
        in_tuck = -0.0030 * (1.0 - root_ramp)

        ring_pts = [p + bn * (su * w_cur) + on * (sv * th_cur + in_tuck) for su, sv in prof_uv]
        if drape and bvh_coll is not None and t >= 0.18:
            max_push = Vector((0.0, 0.0, 0.0))
            min_v = 0.0036 if p.z < 1.46 else 0.0022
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
    """Build sleek, natural scalp-blended shoulder-flowing stylized hair (~4,100 tris, ZERO hat look!)."""
    bvh_coll = _build_collider_bvh(body_obj, extra_colliders=extra_colliders)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Seamless Low-Profile 40-Col Crown-to-Back Wavy Cascade (hugs skull, covers behind ears, zero hat rim!)
    _add_continuous_crown_and_cascade(bm, uv_layer, bvh_coll)

    # 2. Eight Sleek, Scalp-Hugging Layered Curtain & Shoulder-Draping Locks
    locks = [
        # 1. Right Side-Part Curtain Sweep (feathers smoothly out of part crown -> hugs temple -> R collarbone!)
        ([
            (+0.018, -0.032, 1.656),
            (-0.014, -0.068, 1.630),
            (-0.056, -0.062, 1.602),
            (-0.075, -0.040, 1.556),
            (-0.080, -0.036, 1.500),
            (-0.080, -0.056, 1.438),
            (-0.074, -0.086, 1.382),
            (-0.064, -0.108, 1.330),
        ], 0.020, 0.0028, -3.0, 0.10, True),

        # 2. Left Side-Part Curtain Sweep (feathers smoothly out of part crown -> hugs temple -> L collarbone!)
        ([
            (+0.024, -0.032, 1.656),
            (+0.048, -0.062, 1.624),
            (+0.068, -0.044, 1.584),
            (+0.075, -0.030, 1.530),
            (+0.080, -0.052, 1.456),
            (+0.074, -0.086, 1.388),
            (+0.064, -0.108, 1.332),
        ], 0.020, 0.0028, +3.0, 0.72, True),

        # 3. Left Temple-to-Chest Layered Over-Shoulder Lock (bridges temple smoothly over collarbone!)
        ([
            (+0.036, -0.014, 1.634),
            (+0.068, -0.018, 1.572),
            (+0.080, -0.020, 1.498),
            (+0.084, -0.046, 1.430),
            (+0.080, -0.082, 1.370),
            (+0.072, -0.114, 1.318),
            (+0.062, -0.130, 1.276),
        ], 0.017, 0.0032, +4.0, 0.24, True),

        # 4. Right Temple-to-Chest Layered Over-Shoulder Lock
        ([
            (-0.036, -0.014, 1.634),
            (-0.068, -0.018, 1.572),
            (-0.080, -0.020, 1.498),
            (-0.084, -0.046, 1.430),
            (-0.080, -0.082, 1.370),
            (-0.072, -0.114, 1.318),
            (-0.062, -0.130, 1.276),
        ], 0.017, 0.0032, -4.0, 0.58, True),

        # 5. Left Soft Inner Cheekbone / Collarbone Layered Strand
        ([
            (+0.034, -0.026, 1.628),
            (+0.066, -0.032, 1.564),
            (+0.074, -0.034, 1.494),
            (+0.072, -0.060, 1.428),
            (+0.066, -0.092, 1.370),
            (+0.056, -0.112, 1.320),
        ], 0.012, 0.0024, +3.0, 0.35, True),

        # 6. Right Soft Inner Cheekbone / Collarbone Layered Strand
        ([
            (-0.034, -0.026, 1.628),
            (-0.066, -0.032, 1.564),
            (-0.074, -0.034, 1.494),
            (-0.072, -0.060, 1.428),
            (-0.066, -0.092, 1.370),
            (-0.056, -0.112, 1.320),
        ], 0.012, 0.0024, -3.0, 0.68, True),

        # 7. Left Side-to-Back Flush Shoulder Blend Wave (tucked snugly along back cascade -> ZERO back antenna!)
        ([
            (+0.036, +0.018, 1.622),
            (+0.072, +0.034, 1.552),
            (+0.078, +0.052, 1.476),
            (+0.080, +0.072, 1.406),
            (+0.076, +0.090, 1.335),
            (+0.066, +0.102, 1.268),
        ], 0.016, 0.0032, +2.0, 0.16, False),

        # 8. Right Side-to-Back Flush Shoulder Blend Wave (tucked snugly along back cascade -> ZERO back antenna!)
        ([
            (-0.036, +0.018, 1.622),
            (-0.072, +0.034, 1.552),
            (-0.078, +0.052, 1.476),
            (-0.080, +0.072, 1.406),
            (-0.076, +0.090, 1.335),
            (-0.066, +0.102, 1.268),
        ], 0.016, 0.0032, -2.0, 0.82, False),
    ]

    for ctrl, w_b, t_b, tw, u_off, sh_bias in locks:
        _add_sculpted_framing_lock(
            bm, uv_layer, ctrl, w_b, t_b, bvh_coll,
            n_steps=18, twist_deg=tw, u_offset=u_off,
            drape=True, front_shoulder_bias=sh_bias,
        )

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


def build_hair_wisps(body_obj, name="Hair_Wisps"):
    """Build whisper-soft (~168 tris) feathered forehead & temple baby-hair hairline blend!

    Hugs the organic curved hairline 0.6-1.4 mm off skin with delicate diagonal swept strands
    (ZERO vertical comb stripes, ZERO floating forehead patches!) so sculpted hair melts
    organically into bare forehead & temple skin.
    """
    bvh = _build_collider_bvh(body_obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    part_th = math.radians(18.0)

    def snap_head(th, z, offset):
        ray_d = Vector((math.sin(th), -math.cos(th), 0.0)).normalized()
        origin = Vector((0.0, 0.005, z))
        loc, nor, _, _ = bvh.ray_cast(origin + ray_d * 0.20, -ray_d, 0.25)
        if loc is not None:
            if nor.dot(ray_d) < 0.0:
                nor = -nor
            return loc + nor.normalized() * offset
        p = head_surface_point(z, th, include_nose=False)
        return p + ray_d * offset

    # Continuous delicate hairline feather band (-76 deg R temple -> 0 deg forehead -> +76 deg L temple)
    # Row 0 tucked softly INSIDE crown rim; Row 1 sits flush over hairline seam; Row 2 feathers gently 7-11 mm onto forehead!
    n_fr = 28
    th_vals = [math.radians(-76.0 + 152.0 * i / float(n_fr - 1)) for i in range(n_fr)]
    rows_fr = [[], [], []]
    for i, th in enumerate(th_vals):
        th_pos = th if th >= 0 else th + 2.0 * math.pi
        z_hl, front_w, side_w, d_part, ang_front = _hairline_z_at_theta(th_pos, part_th)
        # Compact organic baby-hair feather reach (7 mm center forehead, 11 mm delicate temple/sideburn wisps!)
        drop_len = 0.0072 + 0.0042 * smoothstep(math.radians(32.0), math.radians(74.0), ang_front)
        # Sweep gently away from side-part (+18 deg) so baby hairs follow natural hair growth direction!
        sweep = math.radians(-8.0 if th < part_th else +8.0) * smoothstep(0.0, 0.30, d_part)
        rows_fr[0].append(bm.verts.new(snap_head(th, z_hl + 0.0085, 0.0004)))
        rows_fr[1].append(bm.verts.new(snap_head(th + sweep * 0.45, z_hl - drop_len * 0.35, 0.0010)))
        rows_fr[2].append(bm.verts.new(snap_head(th + sweep, z_hl - drop_len, 0.0006)))

    for r_s, (v0, v1) in enumerate(((0.0, 0.5), (0.5, 1.0))):
        ra, rb = rows_fr[r_s], rows_fr[r_s + 1]
        for i in range(n_fr - 1):
            # Single clean 1.8x UV span (fine delicate organic wisps, ZERO repeating barcode comb!)
            u0 = (i / float(n_fr - 1)) * 1.8
            u1 = ((i + 1) / float(n_fr - 1)) * 1.8
            f = safe_face(bm, (ra[i], ra[i + 1], rb[i + 1], rb[i]))
            if f:
                for lp, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    lp[uv_layer].uv = uv

    # Two whisper-fine temple/sideburn wispy tendrils hugging skin cleanly beside L/R framing locks
    wisp_cards = [
        ([(+0.056, -0.054, 1.594), (+0.068, -0.036, 1.558), (+0.068, -0.028, 1.522)], 0.0065),
        ([(-0.056, -0.054, 1.594), (-0.068, -0.036, 1.558), (-0.068, -0.028, 1.522)], 0.0065),
    ]
    for ctrl, hw in wisp_cards:
        n_s = 6
        pts = _eval_spline_pts(ctrl, n_s)
        for idx_p in range(n_s):
            loc, nor, _, _ = bvh.find_nearest(pts[idx_p])
            if loc is not None:
                nn = nor.normalized()
                target_off = 0.0010 + 0.0006 * math.sin(math.pi * idx_p / float(n_s - 1))
                if (pts[idx_p] - loc).dot(nn) < target_off:
                    pts[idx_p] = loc + nn * target_off
        r_l, r_m, r_r = [], [], []
        for idx_p, p in enumerate(pts):
            t = idx_p / float(n_s - 1)
            tan = (pts[min(n_s - 1, idx_p + 1)] - pts[max(0, idx_p - 1)]).normalized()
            out_n = Vector((p.x, p.y - 0.005, (p.z - 1.58) * 0.2)).normalized()
            bn = tan.cross(out_n).normalized()
            w_t = hw * (0.40 + 0.60 * math.sin(math.pi * (0.15 + 0.70 * t)))
            r_l.append(bm.verts.new(p - bn * w_t))
            r_m.append(bm.verts.new(p + out_n * 0.0005))
            r_r.append(bm.verts.new(p + bn * w_t))
        for idx_p in range(n_s - 1):
            v0, v1 = idx_p / float(n_s - 1), (idx_p + 1) / float(n_s - 1)
            for (a, b, u0, u1) in ((r_l, r_m, 0.0, 0.5), (r_m, r_r, 0.5, 1.0)):
                f = safe_face(bm, (a[idx_p], b[idx_p], b[idx_p + 1], a[idx_p + 1]))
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
