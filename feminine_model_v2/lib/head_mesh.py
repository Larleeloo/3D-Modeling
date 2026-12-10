"""Expressive stylized (non-Pixar) all-quad head & facial feature generator.

Classical + stylized feminine proportions:
  - Eyes at exact 50% vertical midpoint of head (Z = 1.584 m between chin 1.476 & crown 1.698)
  - Full rounded cranium & graceful forehead (no elongation)
  - Deeply nestled orbital sockets (cornea sits cleanly behind brow bone)
  - Smooth continuous heart-oval cheekbones -> refined tapering jawline -> delicate chin
  - Expressive stylized almond eyes with upper eyelid fold & relaxed upper lid covering top of iris
  - Graceful slightly-upturned slender nose with softly rounded tip & recessed nostrils
  - Full, soft stylized lips with Cupid's bow, openable slit, and closed oral cavity pocket
  - Organic 3D ears with helix, antihelix, concha, tragus, and rounded earlobe
"""

import math
import bpy
import bmesh
from mathutils import Vector

from . import proportions as P
from .math_utils import (
    smoothstep, smootherstep, gauss, pchip, superellipse_pt,
    safe_face, bridge_rings, taubin_smooth_bm, mesh_stats,
)

H = P.HEAD

# Non-uniform angular spacing for the 24 head columns (degrees, k=0 front -> k=12 back)
HEAD_THETA_DEG_LEFT = [
    0.0,    # 0: front midline
    8.5,    # 1: nose bridge edge / medial eye corner / cupid peak
    18.0,   # 2: inner-mid eye / alar wing
    29.0,   # 3: eye center / mouth corner outer
    41.5,   # 4: outer-mid eye / cheek
    55.0,   # 5: outer eye corner / cheekbone prominence
    71.5,   # 6: temple / front of ear
    88.0,   # 7: mid ear
    104.5,  # 8: rear ear / mastoid
    123.5,  # 9: lateral occiput
    142.5,  # 10: rear-lateral occiput
    161.5,  # 11: para-midline occiput
    180.0,  # 12: back midline
]


def head_theta(k):
    k = k % 24
    if k <= 12:
        return math.radians(HEAD_THETA_DEG_LEFT[k])
    return 2.0 * math.pi - math.radians(HEAD_THETA_DEG_LEFT[24 - k])


# Row heights aligned to youthful stylized feminine landmarks (eyes at ~48% vertical midpoint!)
HEAD_ROW_ZS = [
    1.460,  # 0:  neck stitch boundary (exact match to body_mesh!)
    1.474,  # 1:  upper neck / crisp submental throat floor
    1.488,  # 2:  chin underside / sleek horizontal jawline shelf!
    1.498,  # 3:  chin front (mouth patch bottom!)
    1.509,  # 4:  mentolabial dimple
    1.522,  # 5:  mouth slit
    1.530,  # 6:  upper lip / philtrum
    1.539,  # 7:  subnasale / nose base (mouth patch top!)
    1.547,  # 8:  nose tip / alar wings (ear bottom!)
    1.556,  # 9:  supratip / soft rounded cheek
    1.566,  # 10: mid nose bridge / high cheekbone peak!
    1.573,  # 11: lower orbital rim (eye patch bottom!)
    1.579,  # 12: lower eyelid level
    1.587,  # 13: upper eyelid level (ear top!)
    1.596,  # 14: supratarsal crease / brow underside
    1.605,  # 15: brow arch / glabella (eye patch top!)
    1.621,  # 16: lower forehead
    1.637,  # 17: mid forehead / hairline
    1.653,  # 18: upper frontal / full parietal
    1.666,  # 19: rounded upper skull
    1.676,  # 20: crown perimeter ring (6x6 dome closes 1.676 -> 1.686)
]


# =====================================================================
# SMOOTH SCULPTED STYLIZED HEAD SURFACE EVALUATOR
# =====================================================================
# Graceful heart-oval face: full rounded forehead, soft high cheekbones (0.074m),
# smooth tapering jawline (NO square corner!), poised forward chin & crisp under-chin shelf!
HEAD_PROFILE = [
    #  z,      hw,      front,   back,    cy,      exp
    (1.460,  0.0420,  0.0420,  0.0450,  +0.0020,  2.00),  # slender neck join
    (1.474,  0.0400,  0.0425,  0.0460,  +0.0015,  2.00),  # crisp recessed throat under chin!
    (1.484,  0.0350,  0.0560,  0.0480,  +0.0005,  1.96),  # sharp concave submental angle!
    (1.491,  0.0335,  0.0755,  0.0495,  +0.0005,  1.96),  # delicate narrow rounded chin base!
    (1.499,  0.0395,  0.0790,  0.0535,  +0.0005,  1.98),  # poised feminine chin front!
    (1.512,  0.0490,  0.0795,  0.0595,  +0.0010,  2.00),  # sleek V-tapered jaw curve!
    (1.526,  0.0585,  0.0800,  0.0680,  +0.0020,  2.03),  # mouth / smooth lower cheek
    (1.544,  0.0675,  0.0805,  0.0785,  +0.0030,  2.06),  # mid cheek
    (1.564,  0.0740,  0.0805,  0.0885,  +0.0040,  2.08),  # appealing high cheekbones!
    (1.584,  0.0748,  0.0800,  0.0950,  +0.0045,  2.08),  # eye / temple level
    (1.606,  0.0752,  0.0840,  0.0990,  +0.0045,  2.10),  # brow / rounded forward forehead!
    (1.632,  0.0748,  0.0825,  0.0990,  +0.0050,  2.08),  # mid forehead (vertical, NOT sloping!)
    (1.654,  0.0695,  0.0735,  0.0915,  +0.0060,  2.05),  # full rounded upper frontal
    (1.670,  0.0575,  0.0595,  0.0770,  +0.0065,  2.02),  # crown shoulder
    (1.680,  0.0390,  0.0400,  0.0530,  +0.0065,  2.00),  # upper dome
    (1.686,  0.0001,  0.0001,  0.0001,  +0.0065,  2.00),  # apex
]


def sample_head_profile(z):
    zs = [p[0] for p in HEAD_PROFILE]
    return tuple(pchip(zs, [p[k] for p in HEAD_PROFILE], z) for k in range(1, 6))


def head_surface_point(z, theta, include_nose=True):
    """Evaluate 3D point on the refined, youthful stylized feminine head & face surface."""
    hw, f, b, cy, exp = sample_head_profile(z)

    ang_front = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
    front_c = max(0.0, math.cos(theta))
    back_c = max(0.0, -math.cos(theta))

    # Smooth continuous heart-oval taper from cheekbones down to delicate chin (ZERO boxy jaw!)
    v_taper = 1.0 - 0.13 * smoothstep(1.560, 1.492, z) * smoothstep(0.10, 0.90, front_c)
    hw_eff = hw * v_taper

    # Narrow the lateral/rear neck softly below the jawline without ANY hard horizontal notch!
    if z < 1.508:
        neck_blend = 1.0 - smoothstep(1.460, 1.504, z)
        side_w = smoothstep(0.25, 1.05, ang_front)
        hw_eff *= (1.0 - 0.18 * neck_blend * side_w)

    x, y_loc = superellipse_pt(theta, hw_eff, f, b, exp)
    y = y_loc + cy

    # === SCULPTED STYLIZED FACIAL PLANES ===
    # 1. Poised forward rounded chin & delicate mentolabial dip below lower lip
    chin_bump = 0.0048 * gauss(z, 1.495, 0.0080) * gauss(ang_front, 0.0, 0.25)
    mento_dip = -0.0036 * gauss(z, 1.508, 0.0052) * gauss(ang_front, 0.0, 0.26)

    # 2. Clean smooth submental floor under the chin (NO double-chin slope, NO sharp lateral step!)
    jaw_z_line = 1.488 + 0.032 * smoothstep(0.20, 1.15, ang_front)
    sub_jaw_y = +0.014 * smoothstep(jaw_z_line + 0.004, jaw_z_line - 0.012, z) * smoothstep(1.458, 1.470, z) * front_c

    # 3. Youthful soft-sculpted high cheekbones (catching warm light in front & 3/4!)
    cheekbone = 0.0056 * gauss(z, 1.561, 0.018) * gauss(abs(ang_front - 0.78), 0.0, 0.36)
    apple_cheek = 0.0046 * gauss(z, 1.559, 0.015) * gauss(abs(ang_front - 0.50), 0.0, 0.26) * front_c

    # 4. Graceful brow bone & softly nestled orbital socket (tight below eye so cheek is flush!)
    brow_arch_z = 1.603 + 0.004 * gauss(abs(ang_front - 0.58), 0.0, 0.28)
    brow_ridge = 0.0048 * gauss(z, brow_arch_z, 0.011) * smoothstep(1.05, 0.15, ang_front)

    eye_dx = (abs(x) - H["eye_x"]) / 0.022
    # Tighter below eye_z (0.0105) so cheek rises smoothly right up to lower lid with ZERO eye-bag dip!
    eye_dz_div = 0.0155 if z >= H["eye_z"] else 0.0105
    eye_dz = (z - H["eye_z"]) / eye_dz_div
    eye_r2 = eye_dx * eye_dx + eye_dz * eye_dz
    orbit_dip = -0.0095 * max(0.0, 1.0 - eye_r2) ** 1.45 * smoothstep(0.0, 0.55, front_c)

    # 5. Soft plush dental muzzle support
    muzzle = 0.0058 * gauss(z, 1.523, 0.016) * gauss(ang_front, 0.0, 0.44)

    # 6. Delicate, slender, softly upturned stylized Nose (narrow bridge, soft rounded tip!)
    nose_h = 0.0
    if include_nose and 1.536 <= z <= 1.592 and front_c > 0.35:
        nz_pts = [1.536, 1.539, 1.543, 1.548, 1.552, 1.558, 1.567, 1.577, 1.585, 1.592]
        nh_pts = [0.000, 0.0080, 0.0148, 0.0178, 0.0172, 0.0134, 0.0092, 0.0055, 0.0030, 0.000]
        nw_pts = [0.0104, 0.0108, 0.0100, 0.0090, 0.0080, 0.0068, 0.0062, 0.0060, 0.0074, 0.0090]
        hm = pchip(nz_pts, nh_pts, z)
        w_n = pchip(nz_pts, nw_pts, z)
        tx = min(1.0, abs(x) / max(w_n, 1e-4))
        nose_h = hm * ((1.0 - tx * tx) ** 1.65)
        q_ala = ((abs(x) - 0.0098) / 0.0060) ** 2 + ((z - 1.544) / 0.0048) ** 2
        if q_ala < 1.0:
            nose_h = max(nose_h, 0.0076 * ((1.0 - q_ala) ** 1.35))

    # 7. Subtle philtrum dimple
    philtrum = -0.0014 * gauss(z, 1.532, 0.0040) * gauss(abs(x), 0.0, 0.0030) * smoothstep(0.4, 0.9, front_c)

    # 8. Soft nape hollow behind skull base
    nape_hollow = -0.0050 * gauss(z, 1.490, 0.015) * gauss(math.pi - ang_front, 0.0, 0.35)

    dy_front = -(chin_bump + mento_dip + apple_cheek + brow_ridge + orbit_dip + muzzle + nose_h + philtrum)
    y += dy_front * smoothstep(0.0, 0.35, front_c) + sub_jaw_y
    y += nape_hollow * smoothstep(0.0, 0.4, back_c)

    if abs(x) > 1e-6:
        x += math.copysign(cheekbone * 0.85, x)
        y -= cheekbone * 0.35 * front_c

    return Vector((x, y, z))


# =====================================================================
# EXPRESSIVE ALMOND EYE CURVE & CONCENTRIC EYELID BUILDER
# =====================================================================
def almond_eye_point(side, u_angle, ring_t, eye_center):
    """Evaluate concentric eyelid rings tightly conformed over the expressive stylized eyeball."""
    R_eye = H["eye_r"]
    cx, cy, cz = eye_center.x, eye_center.y, eye_center.z

    cu = -math.cos(u_angle)   # -1 inner (medial), +1 outer (lateral)
    sv = math.sin(u_angle)    # +1 top, -1 bottom
    t_01 = 0.5 * (cu + 1.0)

    half_in = 0.0150
    half_out = 0.0158

    if sv >= 0.0:
        arch = math.sin(math.pi * (t_01 ** 0.84)) ** 0.78
        v_open = +H["eye_top_h"] * arch
    else:
        arch = math.sin(math.pi * (t_01 ** 1.12)) ** 0.84
        v_open = -H["eye_bot_h"] * arch

    tilt = H["eye_tilt"] * (t_01 - 0.35)
    tear_dip = -0.0009 * ((1.0 - t_01) ** 4.0)

    if ring_t < 0.0:
        u_lat = (half_out if cu >= 0 else half_in) * cu * 0.94
        v_up = v_open * 0.86 + tilt + tear_dip
        clearance = 0.0002
    else:
        exp_in = 0.0038 * ring_t
        exp_out = 0.0090 * ring_t
        exp_up = 0.0105 * ring_t
        exp_dn = 0.0095 * ring_t  # smooth lower cheek blend

        u_lat = (half_out if cu >= 0 else half_in) * cu + (exp_out if cu >= 0 else -exp_in) * abs(cu) ** 0.75
        if sv >= 0.0:
            v_up = v_open + exp_up * (0.45 + 0.55 * abs(sv)) + tilt * (1.0 - 0.3 * ring_t) + tear_dip * (1.0 - ring_t)
        else:
            v_up = v_open - exp_dn * (0.45 + 0.55 * abs(sv)) + tilt * (1.0 - 0.3 * ring_t) + tear_dip * (1.0 - ring_t)

        if ring_t < 0.05:
            clearance = 0.0009
        elif ring_t < 0.35:
            clearance = 0.0020 if sv >= 0 else 0.0019
        elif ring_t < 0.65:
            if sv >= 0.0:
                crease_in = -0.0018 * (sv ** 0.85) * smoothstep(0.05, 0.25, t_01) * smoothstep(0.98, 0.75, t_01)
                clearance = 0.0021 + crease_in
            else:
                clearance = 0.0025  # smooth youthful under-eye (zero bag crease!)
        else:
            brow_push = 0.0036 * max(0.0, sv) + 0.0028 * max(0.0, -sv)
            clearance = 0.0026 + brow_push

    x_world = cx + side * u_lat
    z_world = cz + v_up

    r_proj = math.hypot(u_lat, v_up)
    r_sphere = R_eye + clearance
    if r_proj < r_sphere * 0.88:
        y_sphere = cy - math.sqrt(max(1e-8, r_sphere * r_sphere - r_proj * r_proj))
    else:
        excess = r_proj - r_sphere * 0.88
        y_edge = cy - math.sqrt(max(1e-8, r_sphere * r_sphere - (r_sphere * 0.88) ** 2))
        y_sphere = y_edge + excess * 0.42 + 2.5 * excess * excess

    # Flush-blend lower outer rings straight onto cheek surface -> ZERO recessed horizontal line under eye!
    if ring_t > 0.70 or (sv < -0.05 and ring_t > 0.35):
        th_approx = math.atan2(x_world, max(0.01, -(y_sphere - 0.005)))
        if th_approx < 0:
            th_approx += 2.0 * math.pi
        p_face = head_surface_point(z_world, th_approx, include_nose=False)
        if sv < -0.05:
            blend_w = 1.00 if ring_t > 0.70 else 0.68
        else:
            blend_w = 0.80
        y_sphere = y_sphere * (1.0 - blend_w) + p_face.y * blend_w

    if 0.0 <= ring_t <= 0.05:
        y_sphere -= 0.0007 * max(0.0, sv)

    return Vector((x_world, y_sphere, z_world))


# =====================================================================
# EXPRESSIVE SCULPTED LIPS & ORAL CAVITY BUILDER (PLUSH 3D VOLUME!)
# =====================================================================
def mouth_ring_point(idx, n_seg, ring_id):
    """Evaluate concentric lip/mouth rings with plush stylized 3D lip volume."""
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]

    if idx <= 5:
        side, is_up, t = +1.0, True, idx / 5.0
    elif idx <= 10:
        side, is_up, t = +1.0, False, (10 - idx) / 5.0
    elif idx <= 15:
        side, is_up, t = -1.0, False, (idx - 10) / 5.0
    else:
        side, is_up, t = -1.0, True, (20 - idx) / 5.0

    # Warm softly-upturned expressive lip seam!
    slit_z = mz - 0.0006 * gauss(t, 0.0, 0.22) + 0.0018 * (t ** 2.1)
    cyl_curve_y = 0.0140 * (t ** 1.85)

    # Lush sculpted Cupid's bow upper lip & full rounded lower lip!
    cupid_up = pchip([0.0, 0.22, 0.48, 0.78, 1.0], [0.0058, 0.0074, 0.0058, 0.0024, 0.0002], t)
    full_lo = pchip([0.0, 0.25, 0.55, 0.82, 1.0], [0.0088, 0.0084, 0.0065, 0.0028, 0.0002], t)

    if ring_id == "outer":
        x = side * mw * (1.28 * t if t > 0 else 0.0)
        if is_up:
            z = slit_z + cupid_up + 0.0060 * (1.0 - 0.40 * t * t)
        else:
            z = slit_z - full_lo - 0.0062 * (1.0 - 0.40 * t * t)
        th = math.atan2(x, 0.078)
        if th < 0:
            th += 2.0 * math.pi
        p_surf = head_surface_point(z, th, include_nose=False)
        y = p_surf.y + (0.0024 * (1.0 - t * t) if not is_up else 0.0)
        return Vector((x, y, z))

    elif ring_id == "vermilion":
        x = side * mw * (1.04 * t)
        if is_up:
            z = slit_z + cupid_up
            # Distinct forward-poised Cupid's bow vermilion ridge!
            protrude = -0.0062 * (1.0 - t * t) ** 1.0
        else:
            z = slit_z - full_lo
            protrude = -0.0036 * (1.0 - t * t) ** 1.0
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "midlip":
        x = side * mw * (1.01 * t)
        if is_up:
            z = slit_z + cupid_up * 0.44
            protrude = -0.0082 * (1.0 - t * t) ** 0.88 - 0.0012 * gauss(t, 0.0, 0.20)
        else:
            z = slit_z - full_lo * 0.44
            protrude = -0.0074 * (1.0 - t * t) ** 0.86
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "slit":
        x = side * mw * t
        eps_z = +0.00018 if is_up else -0.00018
        if idx in (5, 15):
            eps_z = 0.0
        z = slit_z + eps_z
        y = my - 0.0030 * (1.0 - t * t) + 0.0018 + cyl_curve_y
        return Vector((x, y, z))

    else:
        pocket_params = {
            "in1": (0.0065, 0.0015, 0.96),
            "in2": (0.0160, 0.0055, 0.92),
            "in3": (0.0290, 0.0085, 0.86),
            "in4": (0.0420, 0.0065, 0.72),
        }
        depth, half_h, x_scale = pocket_params[ring_id]
        x = side * mw * x_scale * t
        z = slit_z + (+half_h if is_up else -half_h) * (1.0 - 0.65 * t * t)
        if idx in (5, 15):
            z = slit_z
        y = my + 0.0032 + depth + cyl_curve_y * 0.55
        return Vector((x, y, z))


# =====================================================================
# ORGANIC SCULPTED 3D EAR BUILDER (12-vert socket -> refined pinna)
# =====================================================================
def build_ear_on_socket(bm, socket12, side=1.0):
    """Build a delicate, organic stylized 3D ear onto a 12-vert ear socket (100% pure quads)."""
    flip_side = (side < 0)
    cx = sum(v.co.x for v in socket12) / 12.0
    cy = sum(v.co.y for v in socket12) / 12.0
    cz = sum(v.co.z for v in socket12) / 12.0
    ear_angles = [math.atan2(v.co.z - cz, -(v.co.y - cy)) for v in socket12]

    def ear_outline(ang):
        cf = math.cos(ang)  # +1 front, -1 back
        su = math.sin(ang)  # +1 top, -1 bottom
        ry = 0.0135 if cf < 0 else 0.0095
        rz = 0.0255 if su > 0 else 0.0220
        flare = 1.0 + 0.14 * max(0.0, -cf) * max(0.0, su) - 0.16 * max(0.0, -cf) * max(0.0, -su)
        dy_local = -cf * ry * flare
        dz_local = su * rz * flare
        tilt = math.radians(15.0)
        dy = dy_local * math.cos(tilt) + dz_local * math.sin(tilt)
        dz = -dy_local * math.sin(tilt) + dz_local * math.cos(tilt)
        return dy, dz

    # Refined delicate projection (tucked neatly flat against the head!)
    ear_rings_spec = [
        (1.02, 0.0058, 0.0012, +0.0028),  # 0: outer rear base
        (1.08, 0.0082, 0.0024, +0.0046),  # 1: helix rim peak
        (0.84, 0.0060, 0.0020, +0.0028),  # 2: scapha trough
        (0.60, 0.0068, 0.0032, +0.0018),  # 3: antihelix + tragus
        (0.30, 0.0016, 0.0004, +0.0004),  # 4: deep concha bowl floor
    ]

    ear_verts = []
    prev_e = socket12
    for step_idx, (sc, out_b, out_f, back_sweep) in enumerate(ear_rings_spec):
        ring_e = []
        for k, ang in enumerate(ear_angles):
            dy, dz = ear_outline(ang)
            cf = math.cos(ang)
            su = math.sin(ang)
            back_w = smoothstep(+0.65, -0.75, cf)
            lobe_w = smoothstep(-0.25, -0.90, su)
            out_x = out_f + (out_b - out_f) * back_w
            if step_idx == 3 and cf > 0.5 and -0.45 < su < 0.25:
                out_x += 0.0020
            if lobe_w > 0.05:
                # Tuck earlobe neatly toward cheek/jaw (zero triangular flare!)
                out_x *= (1.0 - 0.58 * lobe_w)
            base_x = 0.78 * socket12[k].co.x + 0.22 * cx
            p = Vector((
                base_x + side * out_x,
                cy + dy * sc + back_sweep * back_w,
                cz + dz * sc,
            ))
            v_new = bm.verts.new(p)
            ring_e.append(v_new)
            ear_verts.append(v_new)
        if not flip_side:
            bridge_rings(bm, prev_e, ring_e, closed=True)
        else:
            bridge_rings(bm, ring_e, prev_e, closed=True)
        prev_e = ring_e

    v = list(reversed(prev_e)) if flip_side else list(prev_e)
    for a, b, c, d in [(0, 1, 10, 11), (1, 2, 9, 10), (2, 3, 8, 9), (3, 4, 7, 8), (4, 5, 6, 7)]:
        safe_face(bm, (v[a], v[b], v[c], v[d]))

    return set(ear_verts)


# =====================================================================
# MAIN SEAMLESS HEAD STITCHER
# =====================================================================
def attach_head_to_body(body_obj, neck_ring_indices):
    """Build the refined all-quad stylized expressive head onto Body's 24-vert neck ring."""
    me = body_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()

    N_HEAD = 24
    assert len(neck_ring_indices) == N_HEAD
    neck_ring = [bm.verts[idx] for idx in neck_ring_indices]

    # --- 1. Build 20 head shell rings (r=1..20) above the neck ring (r=0) ---
    head_rings = [neck_ring]
    for r in range(1, len(HEAD_ROW_ZS)):
        z = HEAD_ROW_ZS[r]
        t_ang = smoothstep(0.0, 3.0, float(r))
        ring = []
        for k in range(N_HEAD):
            th_unif = 2.0 * math.pi * k / N_HEAD
            th_face = head_theta(k)
            th = th_unif * (1.0 - t_ang) + th_face * t_ang
            co = head_surface_point(z, th)
            ring.append(bm.verts.new(co))
        head_rings.append(ring)

    # Feature cutouts on the 24×21 head grid:
    # 1. Mouth cutout: cols {21, 22, 23, 0, 1, 2} (6 cols) × rows {3, 4, 5, 6} (4 rows -> 20-vert loop!)
    mouth_cols = {21, 22, 23, 0, 1, 2}
    mouth_rows = {3, 4, 5, 6}
    # 2. Left & Right Eye cutouts: cols {1..4} & {19..22} (4 cols) × rows {11, 12, 13, 14} (4 rows -> 16-vert loop!)
    leye_cols = {1, 2, 3, 4}
    reye_cols = {19, 20, 21, 22}
    eye_rows = {11, 12, 13, 14}
    # 3. Left & Right Ear cutouts: cols {6, 7} & {16, 17} (2 cols) × rows {8, 9, 10, 11} (4 rows -> 12-vert loop!)
    lear_cols = {6, 7}
    rear_cols = {16, 17}
    ear_rows = {8, 9, 10, 11}

    for r in range(len(head_rings) - 1):
        ra = head_rings[r]
        rb = head_rings[r + 1]
        for k in range(N_HEAD):
            if r in mouth_rows and k in mouth_cols:
                continue
            if r in eye_rows and (k in leye_cols or k in reye_cols):
                continue
            if r in ear_rows and (k in lear_cols or k in rear_cols):
                continue
            kn = (k + 1) % N_HEAD
            safe_face(bm, (ra[k], ra[kn], rb[kn], rb[k]))

    used_verts = set(v for f in bm.faces for v in f.verts)
    for r in range(1, len(head_rings)):
        for v in head_rings[r]:
            if v not in used_verts:
                bm.verts.remove(v)

    # --- 2. Close the 24-vert Crown Ring (r=20) with a Smooth Full 6×6 Pure-Quad Cranial Dome! ---
    r_top = head_rings[-1]
    grid7 = [[None] * 7 for _ in range(7)]
    for u in range(7):
        grid7[0][u] = r_top[(21 + u) % 24]
        grid7[6][6 - u] = r_top[(9 + u) % 24]
    for v_i in range(7):
        grid7[v_i][6] = r_top[(3 + v_i) % 24]
        grid7[6 - v_i][0] = r_top[(15 + v_i) % 24]

    for v_i in range(1, 6):
        for u_i in range(1, 6):
            s = u_i / 6.0
            t = v_i / 6.0
            p_lr = grid7[v_i][0].co.lerp(grid7[v_i][6].co, s)
            p_fb = grid7[0][u_i].co.lerp(grid7[6][u_i].co, t)
            c00, c10, c01, c11 = grid7[0][0].co, grid7[0][6].co, grid7[6][0].co, grid7[6][6].co
            p = p_lr + p_fb - (c00 * (1 - s) * (1 - t) + c10 * s * (1 - t) + c01 * (1 - s) * t + c11 * s * t)
            du = (s - 0.5) * 2.0
            dv = (t - 0.5) * 2.0
            r2 = min(1.0, du * du + dv * dv)
            # Broad, smoothly rounded feminine cranium dome (no pointy apex!)
            p.z = HEAD_ROW_ZS[-1] + (H["crown_z"] - HEAD_ROW_ZS[-1]) * ((1.0 - 0.85 * r2) ** 0.55)
            if u_i == 3:
                p.x = 0.0
            grid7[v_i][u_i] = bm.verts.new(p)

    for v_i in range(6):
        for u_i in range(6):
            safe_face(bm, (grid7[v_i][u_i], grid7[v_i][u_i + 1],
                           grid7[v_i + 1][u_i + 1], grid7[v_i + 1][u_i]))

    # --- 3. Build 16-Vert Concentric Stylized Almond Eyelids + Closed Eye Sockets! ---
    eye_centers = {
        +1.0: Vector((+H["eye_x"], H["eye_y"], H["eye_z"])),
        -1.0: Vector((-H["eye_x"], H["eye_y"], H["eye_z"])),
    }
    lash_loops = {}
    protected_verts = set()

    for side in (+1.0, -1.0):
        ec = eye_centers[side]
        c0, c1, c2, c3, c4 = (1, 2, 3, 4, 5) if side > 0 else (23, 22, 21, 20, 19)

        eye_outer16 = [
            head_rings[13][c0], head_rings[14][c0], head_rings[15][c0],
            head_rings[15][c1], head_rings[15][c2], head_rings[15][c3], head_rings[15][c4],
            head_rings[14][c4], head_rings[13][c4], head_rings[12][c4], head_rings[11][c4],
            head_rings[11][c3], head_rings[11][c2], head_rings[11][c1], head_rings[11][c0],
            head_rings[12][c0],
        ]
        ring_ts = [0.84, 0.56, 0.26, 0.00, -0.12]
        prev_e = eye_outer16
        for r_idx, rt in enumerate(ring_ts):
            new_e = []
            for k in range(16):
                u_ang = 2.0 * math.pi * k / 16.0
                pt = almond_eye_point(side, u_ang, rt, ec)
                if r_idx == 0:
                    pt = pt.lerp(eye_outer16[k].co, 0.45)
                v_new = bm.verts.new(pt)
                new_e.append(v_new)
                # Protect upper eyelid crease + tarsal + lash margin, while letting lower-lid outer/mid ring smooth cleanly into cheek!
                if r_idx >= 2 or (r_idx == 1 and math.sin(u_ang) > 0.05):
                    protected_verts.add(v_new)
            if side > 0:
                bridge_rings(bm, new_e, prev_e, closed=True)
            else:
                bridge_rings(bm, prev_e, new_e, closed=True)
            if rt == 0.00:
                lash_loops[side] = [v.co.copy() for v in new_e]
            prev_e = new_e

        # Close eye socket behind eyeball with pure quads
        back_ring = [
            bm.verts.new(Vector((
                ec.x + (v.co.x - ec.x) * 0.65,
                ec.y + H["eye_r"] * 0.55,
                ec.z + (v.co.z - ec.z) * 0.65,
            )))
            for v in prev_e
        ]
        protected_verts.update(back_ring)
        if side > 0:
            bridge_rings(bm, back_ring, prev_e, closed=True)
        else:
            bridge_rings(bm, prev_e, back_ring, closed=True)
        br = back_ring if side > 0 else list(reversed(back_ring))
        for a, b, c, d in [(0, 1, 14, 15), (1, 2, 13, 14), (2, 3, 12, 13), (3, 4, 11, 12),
                           (4, 5, 10, 11), (5, 6, 9, 10), (6, 7, 8, 9)]:
            safe_face(bm, (br[a], br[b], br[c], br[d]))

    # --- 4. Build 20-Vert Concentric Sculpted Lips + Real Oral Cavity Pocket! ---
    mouth_outer20 = [
        head_rings[7][0], head_rings[7][1], head_rings[7][2], head_rings[7][3],
        head_rings[6][3], head_rings[5][3], head_rings[4][3], head_rings[3][3],
        head_rings[3][2], head_rings[3][1], head_rings[3][0],
        head_rings[3][23], head_rings[3][22], head_rings[3][21],
        head_rings[4][21], head_rings[5][21], head_rings[6][21], head_rings[7][21],
        head_rings[7][22], head_rings[7][23],
    ]
    prev_m = mouth_outer20
    for r_id in ("outer", "vermilion", "midlip", "slit", "in1", "in2", "in3", "in4"):
        new_m = []
        for idx in range(20):
            pt = mouth_ring_point(idx, 20, r_id)
            if r_id == "outer":
                pt = pt.lerp(mouth_outer20[idx].co, 0.45)
            v_new = bm.verts.new(pt)
            new_m.append(v_new)
            if r_id != "outer":  # keep lip vermilion/slit/pocket crisp; allow outer seam to blend seamlessly!
                protected_verts.add(v_new)
        bridge_rings(bm, new_m, prev_m, closed=True)
        prev_m = new_m

    for i_q in range(9):
        a, b = i_q, i_q + 1
        c, d = 18 - i_q, 19 - i_q
        safe_face(bm, (prev_m[a], prev_m[b], prev_m[c], prev_m[d]))

    # --- 5. Subtle Sculpted Recessed Nostrils on Nose Underside! ---
    nostril_quads = []
    for k_l, k_r in ((0, 1), (23, 0)):
        v_set = {head_rings[7][k_l], head_rings[7][k_r], head_rings[8][k_r], head_rings[8][k_l]}
        for f in bm.faces:
            if set(f.verts) == v_set:
                nostril_quads.append((f, 1.0 if k_l == 0 else -1.0))
                break

    for nf, sx in nostril_quads:
        bmesh.ops.inset_region(bm, faces=[nf], thickness=0.0020, depth=0.0, use_boundary=True)
        for v in nf.verts:
            v.co.x = sx * (0.0038 + abs(v.co.x) * 0.55)
            v.co.z = (H["nose_base_z"] + 0.0012) + (v.co.z - (H["nose_base_z"] + 0.0035)) * 0.35
            protected_verts.add(v)
        bmesh.ops.inset_region(bm, faces=[nf], thickness=0.0010, depth=-0.0022, use_boundary=True)
        for v in nf.verts:
            v.co.z += 0.0018
            v.co.y += 0.0020
            protected_verts.add(v)

    # --- 6. Build Sculpted Organic 3D Ears onto Left & Right 12-Vert Sockets! ---
    left_ear12 = [
        head_rings[8][6], head_rings[9][6], head_rings[10][6], head_rings[11][6], head_rings[12][6],
        head_rings[12][7], head_rings[12][8],
        head_rings[11][8], head_rings[10][8], head_rings[9][8], head_rings[8][8],
        head_rings[8][7],
    ]
    right_ear12 = [
        head_rings[8][18], head_rings[9][18], head_rings[10][18], head_rings[11][18], head_rings[12][18],
        head_rings[12][17], head_rings[12][16],
        head_rings[11][16], head_rings[10][16], head_rings[9][16], head_rings[8][16],
        head_rings[8][17],
    ]
    ear_l_verts = build_ear_on_socket(bm, left_ear12, side=+1.0)
    ear_r_verts = build_ear_on_socket(bm, right_ear12, side=-1.0)
    ear_all = ear_l_verts | ear_r_verts

    # Gently smooth the outer ear helix slightly so it's organic and rounded (not angular!)
    taubin_smooth_bm(bm, iterations=3, lam=0.32, mu=-0.34,
                     mask_fn=lambda v: 0.55 if v in ear_all else 0.0, pin_boundary=True)

    # --- 7. Silky Volume-Preserving Taubin Fairing across Cheeks, Jaw, Nose Bridge & Forehead! ---
    # Notice: we allow `mouth_outer20` and `eye_outer16` seam rings to fair smoothly with the cheeks,
    # completely eliminating any vertical crease or step lines!
    def head_smooth_weight(v):
        if v.co.z < 1.448:
            return 0.0
        if v in protected_verts or v in ear_all:
            return 0.0
        # Keep nose bridge/tip silhouette crisp (light 0.20 smooth to soften triangle facets only)
        if abs(v.co.x) < 0.015 and 1.532 < v.co.z < 1.568 and v.co.y < -0.070:
            return 0.22
        return 0.72

    taubin_smooth_bm(bm, iterations=8, lam=0.42, mu=-0.43, mask_fn=head_smooth_weight, pin_boundary=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    stats = mesh_stats(body_obj)
    print(f"[head_mesh] Combined Body+Head: {stats}")
    return dict(eye_centers=eye_centers, lash_loops=lash_loops)


# =====================================================================
# SEPARATE FACIAL FEATURES (EYES, LASHES, BROWS, TEETH, TONGUE)
# =====================================================================
def build_eyeball(name, center, radius=None):
    """Build a smooth UV-mapped eyeball facing -Y with subtle corneal dome bulge (~256 tris)."""
    if radius is None:
        radius = H["eye_r"]
    bm = bmesh.new()
    n_seg = 16
    ring_thetas = [0.0, 0.14, 0.28, 0.43, 0.62, 0.90, 1.35, 1.95, 2.55, math.pi]
    rings = []
    cornea_bulge = 0.055 * radius
    v_front = bm.verts.new(Vector((0.0, -(radius + cornea_bulge), 0.0)))
    for th in ring_thetas[1:-1]:
        bulge = cornea_bulge * (max(0.0, math.cos(th * (math.pi / 1.12))) ** 2.0) if th < 0.56 else 0.0
        r_eff = radius + bulge
        ring = []
        for k in range(n_seg):
            phi = 2.0 * math.pi * k / n_seg
            x = r_eff * math.sin(th) * math.cos(phi)
            z = r_eff * math.sin(th) * math.sin(phi)
            y = -r_eff * math.cos(th)
            ring.append(bm.verts.new(Vector((x, y, z))))
        rings.append(ring)
    v_back = bm.verts.new(Vector((0.0, +radius, 0.0)))

    for k in range(n_seg):
        kn = (k + 1) % n_seg
        safe_face(bm, (v_front, rings[0][k], rings[0][kn]))
    for r in range(len(rings) - 1):
        bridge_rings(bm, rings[r], rings[r + 1], closed=True)
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        safe_face(bm, (rings[-1][kn], rings[-1][k], v_back))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Planar front-projected UV map: front 32 deg maps to UV radius 0.36
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            th = math.acos(max(-1.0, min(1.0, -co.y / max(co.length, 1e-6))))
            phi = math.atan2(co.z, co.x)
            if th <= 0.56:
                r_uv = (th / 0.56) * 0.36
            else:
                r_uv = 0.36 + ((th - 0.56) / (math.pi - 0.56)) * 0.13
            lp[uv_layer].uv = (0.5 + r_uv * math.cos(phi), 0.5 + r_uv * math.sin(phi))

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    obj.location = center
    bpy.context.scene.collection.objects.link(obj)
    print(f"[head_mesh] {name}: {mesh_stats(obj)}")
    return obj


def build_eyelashes(lash_loops, name="Eyelashes"):
    """Build expressive stylized curved upper lash wing + fine lower lash line (~120 tris)."""
    bm = bmesh.new()
    for side in (+1.0, -1.0):
        pts = lash_loops[side]
        up_pts = pts[0:9]
        row_liner, row_root, row_mid, row_tip = [], [], [], []
        for j, p in enumerate(up_pts):
            t = j / 8.0
            # Sleek fine inner liner fanning into delicate curved feline outer wing!
            l_len = 0.0010 + 0.0042 * (smoothstep(0.10, 0.85, t) ** 1.1)
            dir_v = Vector((side * (0.34 * t), -0.82, 0.36 + 0.28 * t)).normalized()
            p_root = p + Vector((0.0, +0.0003, -0.0002))
            p_mid = p_root + dir_v * (l_len * 0.55) + Vector((0.0, 0.0, -0.0002))
            p_tip = p_root + dir_v * l_len + Vector((0.0, 0.0, +0.0011 * smoothstep(0.35, 1.0, t)))
            row_liner.append(bm.verts.new(p + Vector((0.0, -0.0002, +0.0006 * smoothstep(0.0, 0.7, t)))))
            row_root.append(bm.verts.new(p_root))
            row_mid.append(bm.verts.new(p_mid))
            row_tip.append(bm.verts.new(p_tip))
        bridge_rings(bm, row_liner, row_root, closed=False)
        bridge_rings(bm, row_root, row_mid, closed=False)
        bridge_rings(bm, row_mid, row_tip, closed=False)

        lo_pts = pts[8:15]
        lo_root, lo_tip = [], []
        for j, p in enumerate(lo_pts):
            t = 1.0 - j / 6.0
            l_len = 0.0005 + 0.0011 * smoothstep(0.20, 0.92, t)
            dir_v = Vector((side * 0.14, -0.86, -0.46)).normalized()
            lo_root.append(bm.verts.new(p + Vector((0.0, +0.0002, 0.0))))
            lo_tip.append(bm.verts.new(p + dir_v * l_len))
        bridge_rings(bm, lo_root, lo_tip, closed=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for i, lp in enumerate(f.loops):
            lp[uv_layer].uv = ((0, 0), (1, 0), (1, 1), (0, 1))[i % 4]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[head_mesh] {name}: {mesh_stats(obj)}")
    return obj


def build_eyebrows(name="Eyebrows"):
    """Build expressive, gracefully arched stylized 3D eyebrows (~56 tris)."""
    bm = bmesh.new()
    n_u = 8
    bz_base = H["brow_z"] - 0.0040
    for side in (+1.0, -1.0):
        rows = [[], [], []]
        for j in range(n_u):
            t = j / (n_u - 1)
            x = side * (0.0120 + 0.0395 * t)
            # Expressive stylized brow arch: clean lift to arch peak at t=0.68, sleek tapered tail!
            z_center = bz_base + 0.0062 * math.sin(math.pi * (t ** 0.78)) - 0.0020 * smoothstep(0.68, 1.0, t)
            half_h = pchip([0.0, 0.25, 0.65, 0.88, 1.0], [0.0023, 0.0024, 0.0017, 0.0009, 0.0003], t)
            ang = math.atan2(abs(x), 0.080)
            p_skin = head_surface_point(z_center, ang if side > 0 else (2 * math.pi - ang), include_nose=False)
            n_fwd = Vector((math.sin(ang) * side, -math.cos(ang), 0.0)).normalized()
            p_base = Vector((x, p_skin.y, z_center)) + n_fwd * 0.0009
            rows[0].append(bm.verts.new(p_base + Vector((0.0, +0.0004, -half_h))))
            rows[1].append(bm.verts.new(p_base + n_fwd * 0.0010))
            rows[2].append(bm.verts.new(p_base + Vector((0.0, +0.0004, +half_h))))
        if side > 0:
            bridge_rings(bm, rows[0], rows[1], closed=False)
            bridge_rings(bm, rows[1], rows[2], closed=False)
        else:
            bridge_rings(bm, rows[1], rows[0], closed=False)
            bridge_rings(bm, rows[2], rows[1], closed=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for i, lp in enumerate(f.loops):
            lp[uv_layer].uv = ((0, 0), (1, 0), (1, 1), (0, 1))[i % 4]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[head_mesh] {name}: {mesh_stats(obj)}")
    return obj


def build_teeth_and_tongue():
    """Build sculpted upper/lower teeth arches + anatomical tongue inside oral pocket."""
    mz = H["mouth_z"]
    my = H["mouth_y"]
    objs = {}

    for label, is_upper in (("Teeth_Upper", True), ("Teeth_Lower", False)):
        bm = bmesh.new()
        n_seg = 12
        rx = 0.0200 if is_upper else 0.0186
        ry = 0.0215 if is_upper else 0.0195
        y_center = my + 0.0275
        z_gum = mz + (0.0066 if is_upper else -0.0066)
        z_edge = mz + (0.0003 if is_upper else -0.0008)
        thick = 0.0035

        ring_gum_f, ring_edge_f, ring_edge_b, ring_gum_b = [], [], [], []
        for k in range(n_seg + 1):
            ang = math.radians(-78.0 + 156.0 * k / n_seg)
            sx, cy_a = math.sin(ang), -math.cos(ang)
            scallop = 0.0004 * abs(math.cos(ang * 6.0)) * (1.0 if is_upper else -1.0)
            ring_gum_f.append(bm.verts.new(Vector((rx * sx, y_center + ry * cy_a, z_gum))))
            ring_edge_f.append(bm.verts.new(Vector((rx * 0.98 * sx, y_center + (ry - 0.0008) * cy_a, z_edge - scallop))))
            ring_edge_b.append(bm.verts.new(Vector(((rx - thick) * sx, y_center + (ry - thick) * cy_a, z_edge - scallop))))
            ring_gum_b.append(bm.verts.new(Vector(((rx - thick) * sx, y_center + (ry - thick) * cy_a, z_gum))))

        bridge_rings(bm, ring_gum_f, ring_edge_f, closed=False)
        bridge_rings(bm, ring_edge_f, ring_edge_b, closed=False)
        bridge_rings(bm, ring_edge_b, ring_gum_b, closed=False)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for i, lp in enumerate(f.loops):
                lp[uv_layer].uv = ((0, 0), (1, 0), (1, 1), (0, 1))[i % 4]

        me = bpy.data.meshes.new(label)
        bm.to_mesh(me)
        bm.free()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        me.update()
        o = bpy.data.objects.new(label, me)
        bpy.context.scene.collection.objects.link(o)
        objs[label] = o

    bm = bmesh.new()
    t_stations = [
        (my + 0.035, mz - 0.005, 0.0130, 0.0048),
        (my + 0.027, mz - 0.004, 0.0125, 0.0046),
        (my + 0.019, mz - 0.004, 0.0110, 0.0040),
        (my + 0.013, mz - 0.004, 0.0080, 0.0030),
        (my + 0.009, mz - 0.004, 0.0042, 0.0018),
    ]
    t_rings = []
    for yt, zt, wt, ht in t_stations:
        ring = []
        for k in range(8):
            a = 2.0 * math.pi * k / 8.0
            groove = -0.0007 * max(0.0, math.sin(a)) * (1.0 - abs(math.cos(a)))
            ring.append(bm.verts.new(Vector((wt * math.cos(a), yt, zt + ht * math.sin(a) + groove))))
        t_rings.append(ring)
    for r in range(len(t_rings) - 1):
        bridge_rings(bm, t_rings[r], t_rings[r + 1], closed=True)
    for ring, rev in ((t_rings[-1], False), (t_rings[0], True)):
        v = list(reversed(ring)) if rev else ring
        safe_face(bm, (v[0], v[1], v[6], v[7]))
        safe_face(bm, (v[1], v[2], v[5], v[6]))
        safe_face(bm, (v[2], v[3], v[4], v[5]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for i, lp in enumerate(f.loops):
            lp[uv_layer].uv = ((0, 0), (1, 0), (1, 1), (0, 1))[i % 4]

    me = bpy.data.meshes.new("Tongue")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    o = bpy.data.objects.new("Tongue", me)
    bpy.context.scene.collection.objects.link(o)
    objs["Tongue"] = o
    return objs


def build_all_head_features(body_obj, neck_ring_indices):
    info = attach_head_to_body(body_obj, neck_ring_indices)
    eye_l = build_eyeball("Eye_L", info["eye_centers"][+1.0])
    eye_r = build_eyeball("Eye_R", info["eye_centers"][-1.0])
    lashes = build_eyelashes(info["lash_loops"], "Eyelashes")
    brows = build_eyebrows("Eyebrows")
    mouth_parts = build_teeth_and_tongue()
    return dict(
        eye_l=eye_l, eye_r=eye_r, lashes=lashes, brows=brows,
        teeth_upper=mouth_parts["Teeth_Upper"],
        teeth_lower=mouth_parts["Teeth_Lower"],
        tongue=mouth_parts["Tongue"],
        info=info,
    )
