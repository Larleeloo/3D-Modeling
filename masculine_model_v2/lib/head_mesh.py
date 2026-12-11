"""Handsome, natural clean-shaven stylized (non-Pixar) all-quad masculine head & facial
feature generator (v2), matching feminine_model_v2's exact art style & topology standard.

32-column pure-quad facial topology (< 25k total character budget):
  - Stitches vertex-for-vertex onto Body's 32-vert upper neck ring at Z = 1.530 m
  - Deeply nestled masculine orbital sockets beneath a sculpted supraorbital brow ridge
  - 20-vert concentric eyelids wrapping cylindrically onto natural 25.2 mm eyeballs with
    real inner waterline thickness rim and zero sclera clipping
  - Handsome masculine facial planes: strong chiseled gonial jawline & chin, straight
    sculpted nose bridge, firm balanced lips, fuller straighter eyebrows, subtle natural
    eyelashes, and fully visible sculpted 3D ears
"""

import math
import bpy
import bmesh
from mathutils import Vector

from . import proportions as P
from .math_utils import (
    smoothstep, gauss, pchip, superellipse_pt,
    safe_face, bridge_rings, taubin_smooth_bm, mesh_stats,
)

H = P.HEAD

# Non-uniform angular spacing for the 32 head columns (degrees, k=0 front -> k=16 back)
HEAD_THETA_DEG_LEFT = [
    0.0,    # 0:  front midline (nose ridge / philtrum / chin center)
    5.6,    # 1:  nose flank / upper lip peak
    10.8,   # 2:  inner eye border / alar wing (strictly medial of outer_blend -> zero inner crease)
    18.8,   # 3:  inner-mid eye / lip flank
    27.6,   # 4:  eye center / mouth corner border
    36.8,   # 5:  outer-mid eye
    47.0,   # 6:  outer eye canthus / malar highlight
    58.2,   # 7:  lateral orbital rim / cheekbone ridge
    70.2,   # 8:  temple / zygomatic arch
    83.0,   # 9:  front of ear
    96.0,   # 10: mid ear
    109.5,  # 11: rear of ear / mastoid
    123.5,  # 12: lateral occiput
    137.5,  # 13: rear-lateral occiput
    152.0,  # 14: back-lateral occiput
    166.0,  # 15: para-midline occiput
    180.0,  # 16: back midline
]


def head_theta(k):
    k = k % 32
    if k <= 16:
        return math.radians(HEAD_THETA_DEG_LEFT[k])
    return 2.0 * math.pi - math.radians(HEAD_THETA_DEG_LEFT[32 - k])


# 23 smooth row heights aligned to balanced masculine facial thirds (1.530 -> 1.786 m)
HEAD_ROW_ZS = [
    1.530,  # 0:  neck stitch boundary (exact 32-vert match to body_mesh!)
    1.544,  # 1:  sturdy upper neck / clean throat transition
    1.555,  # 2:  crisp taut submental floor / jawline underside
    1.564,  # 3:  sculpted masculine chin apex
    1.575,  # 4:  mentolabial hollow (mouth cutout bottom!)
    1.585,  # 5:  lower lip zone
    1.594,  # 6:  mouth slit level
    1.604,  # 7:  upper lip / philtrum
    1.614,  # 8:  subnasale / nose base (mouth cutout top!)
    1.623,  # 9:  straight sculpted nose tip / alar wings (ear cutout bottom!)
    1.632,  # 10: mid-nose / malar cheek plane
    1.640,  # 11: lower orbital rim / zygomatic ridge (eye cutout bottom!)
    1.647,  # 12: lower eyelid transition
    1.654,  # 13: eye center level (ear cutout top!)
    1.662,  # 14: upper eyelid crease
    1.671,  # 15: strong masculine brow line
    1.682,  # 16: brow top / glabella (eye cutout top!)
    1.699,  # 17: lower forehead
    1.718,  # 18: mid forehead / masculine hairline
    1.737,  # 19: upper frontal plane
    1.754,  # 20: upper skull round
    1.769,  # 21: upper dome shoulder
    1.781,  # 22: crown perimeter ring (8x8 pure-quad dome closes 1.781 -> 1.786!)
]


# =====================================================================
# SMOOTH SCULPTED NATURAL MASCULINE HEAD SURFACE EVALUATOR
# =====================================================================
# Strong balanced masculine silhouette: sturdy athletic neck (108 mm), crisp
# chiseled jawline & broader chin, straight sculpted cheekbones (158 mm),
# prominent brow ridge over deeply set eyes, and natural rounded cranium.
HEAD_PROFILE = [
    #  z,      hw,      front,   back,    cy,      exp
    (1.530,  0.0540,  0.0490,  0.0550,  +0.0080,  2.02),  # sturdy athletic neck join
    (1.544,  0.0528,  0.0510,  0.0562,  +0.0075,  2.02),  # clean upper throat
    (1.555,  0.0535,  0.0685,  0.0580,  +0.0050,  2.08),  # crisp submental jaw underside
    (1.564,  0.0540,  0.0858,  0.0602,  +0.0020,  2.14),  # sculpted square-rounded chin base
    (1.573,  0.0585,  0.0875,  0.0640,  +0.0015,  2.16),  # chin front / lower mandible
    (1.588,  0.0648,  0.0878,  0.0705,  +0.0020,  2.18),  # strong gonial jaw sweep!
    (1.602,  0.0702,  0.0882,  0.0782,  +0.0026,  2.16),  # sculpted lower cheek
    (1.618,  0.0750,  0.0886,  0.0870,  +0.0032,  2.14),  # mid cheek plane
    (1.636,  0.0786,  0.0888,  0.0955,  +0.0038,  2.12),  # crisp masculine cheekbones!
    (1.654,  0.0790,  0.0872,  0.1012,  +0.0042,  2.10),  # eye / temple plane
    (1.674,  0.0788,  0.0928,  0.1040,  +0.0046,  2.12),  # strong masculine supraorbital brow ridge!
    (1.698,  0.0772,  0.0894,  0.1038,  +0.0052,  2.08),  # clean masculine forehead plane
    (1.722,  0.0728,  0.0825,  0.0990,  +0.0058,  2.05),  # upper forehead slope
    (1.744,  0.0636,  0.0705,  0.0875,  +0.0062,  2.02),  # parietal curve
    (1.764,  0.0485,  0.0525,  0.0680,  +0.0066,  2.00),  # crown shoulder
    (1.778,  0.0285,  0.0310,  0.0410,  +0.0066,  2.00),  # upper dome
    (1.786,  0.0001,  0.0001,  0.0001,  +0.0066,  2.00),  # crown apex
]


def sample_head_profile(z):
    zs = [p[0] for p in HEAD_PROFILE]
    return tuple(pchip(zs, [p[k] for p in HEAD_PROFILE], z) for k in range(1, 6))


def head_surface_point(z, theta, include_nose=True):
    """Evaluate 3D point on the handsome, clean-shaven stylized masculine head surface."""
    hw, f, b, cy, exp = sample_head_profile(z)

    ang_front = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
    front_c = max(0.0, math.cos(theta))
    back_c = max(0.0, -math.cos(theta))

    # Balanced angular masculine taper (keeps strong square jaw & chin width — never dainty V!)
    v_taper = 1.0 - 0.045 * smoothstep(1.630, 1.564, z) * smoothstep(0.10, 0.90, front_c)
    hw_eff = hw * v_taper

    # Crisp gonial jaw corner breadth around z=1.586 (ang_front ~ 50..80 deg)
    gonial_flare = 0.0042 * gauss(z, 1.588, 0.018) * gauss(ang_front, 1.08, 0.34)
    hw_eff += gonial_flare

    # Clean lateral/rear neck transition below jawline
    if z < 1.576:
        neck_blend = 1.0 - smoothstep(1.530, 1.572, z)
        side_w = smoothstep(0.32, 1.08, ang_front)
        hw_eff *= (1.0 - 0.12 * neck_blend * side_w)

    x, y_loc = superellipse_pt(theta, hw_eff, f, b, exp)
    y = y_loc + cy

    # === SCULPTED HANDSOME MASCULINE FACIAL PLANES ===
    # 1. Strong sculpted masculine chin (broad subtly squared mental eminence) & crisp mentolabial fold
    chin_bump = 0.0068 * gauss(z, 1.566, 0.0092) * gauss(ang_front, 0.0, 0.32)
    mento_dip = -0.0044 * gauss(z, 1.578, 0.0055) * gauss(ang_front, 0.0, 0.28)

    # 2. Taut crisp submental hollow between jawline underside & throat
    sub_jaw_y = +0.0085 * gauss(z, 1.549, 0.0068) * smoothstep(1.532, 1.542, z) * front_c

    # 3. Sculpted masculine zygomatic cheekbones & clean subtle buccal hollow (chiseled, never gaunt!)
    cheekbone = 0.0044 * gauss(z, 1.636, 0.020) * gauss(abs(ang_front - 0.82), 0.0, 0.36)
    malar_plane = 0.0036 * gauss(z, 1.632, 0.018) * gauss(abs(ang_front - 0.50), 0.0, 0.32) * front_c
    buccal_sculpt = -0.0022 * gauss(z, 1.604, 0.016) * gauss(abs(ang_front - 0.62), 0.0, 0.28) * front_c

    # 4. Prominent straight-angled masculine brow ridge & deep orbital socket recess!
    brow_arch_z = 1.673 + 0.0018 * gauss(abs(ang_front - 0.45), 0.0, 0.32)
    brow_ridge = 0.0068 * gauss(z, brow_arch_z, 0.013) * smoothstep(1.12, 0.08, ang_front)

    eye_dx = (abs(x) - H["eye_x"]) / 0.026
    eye_dz_div = 0.0165 if z >= H["eye_z"] else 0.0115
    eye_dz = (z - H["eye_z"]) / eye_dz_div
    eye_r2 = eye_dx * eye_dx + eye_dz * eye_dz
    orbit_dip = -0.0064 * (max(0.0, 1.0 - eye_r2) ** 1.60) * smoothstep(0.0, 0.45, front_c)

    # 5. Balanced masculine dental muzzle support
    muzzle = 0.0046 * gauss(z, 1.594, 0.015) * gauss(ang_front, 0.0, 0.42)

    # 6. Straight, sculpted masculine Nose (crisp straight dorsum, well-defined tip, clean alar wings!)
    nose_h = 0.0
    if include_nose and 1.610 <= z <= 1.672 and front_c > 0.35:
        nz_pts = [1.610, 1.614, 1.618, 1.623, 1.628, 1.636, 1.646, 1.656, 1.664, 1.672]
        nh_pts = [0.000, 0.0086, 0.0142, 0.0162, 0.0152, 0.0124, 0.0094, 0.0066, 0.0042, 0.000]
        nw_pts = [0.0108, 0.0116, 0.0112, 0.0100, 0.0090, 0.0076, 0.0066, 0.0068, 0.0084, 0.0102]
        hm = pchip(nz_pts, nh_pts, z)
        w_n = pchip(nz_pts, nw_pts, z)
        tx = min(1.0, abs(x) / max(w_n, 1e-4))
        nose_h = hm * ((1.0 - tx * tx) ** 1.40)
        q_ala = ((abs(x) - 0.0112) / 0.0062) ** 2 + ((z - 1.6185) / 0.0048) ** 2
        if q_ala < 1.0:
            nose_h = max(nose_h, 0.0082 * ((1.0 - q_ala) ** 1.32))
        q_nos = ((abs(x) - 0.0068) / 0.0036) ** 2 + ((z - 1.6152) / 0.0024) ** 2
        if q_nos < 1.0:
            nose_h -= 0.0028 * ((1.0 - q_nos) ** 1.4)

    # 7. Crisp masculine philtrum
    philtrum = -0.0016 * gauss(z, 1.605, 0.0044) * gauss(abs(x), 0.0, 0.0032) * smoothstep(0.4, 0.9, front_c)

    # 8. Subtle nape hollow behind occiput
    nape_hollow = -0.0054 * gauss(z, 1.560, 0.016) * gauss(math.pi - ang_front, 0.0, 0.35)

    dy_front = -(chin_bump + mento_dip + malar_plane + buccal_sculpt + brow_ridge + orbit_dip + muzzle + nose_h + philtrum)
    y += dy_front * smoothstep(0.0, 0.35, front_c) + sub_jaw_y
    y += nape_hollow * smoothstep(0.0, 0.4, back_c)

    if abs(x) > 1e-6:
        x += math.copysign(cheekbone * 0.85, x)
        y -= cheekbone * 0.30 * front_c

    return Vector((x, y, z))


# =====================================================================
# DEEPLY SET FOCUSED MASCULINE ALMOND EYE & ZERO-CLIP SPHERICAL LID BUILDER
# =====================================================================
def almond_eye_point(side, u_angle, ring_id, eye_center):
    """Evaluate concentric eyelid rings hugging the 25.2 mm eyeball with hard spherical clearance."""
    R_eye = H["eye_r"]
    cx, cy, cz = eye_center.x, eye_center.y, eye_center.z

    cu = -math.cos(u_angle)   # -1 inner (medial), +1 outer (lateral)
    sv = math.sin(u_angle)    # +1 top, -1 bottom
    t_01 = 0.5 * (cu + 1.0)

    half_in = 0.0121
    half_out = 0.0125

    if sv >= 0.0:
        arch = math.sin(math.pi * (t_01 ** 0.90)) ** 0.78
        v_open = +H["eye_top_h"] * arch
    else:
        arch = math.sin(math.pi * (t_01 ** 1.12)) ** 0.86
        v_open = -H["eye_bot_h"] * arch

    tilt = H["eye_tilt"] * (t_01 - 0.45)
    tear_dip = -0.0005 * ((1.0 - t_01) ** 4.0)

    min_sph_clear = None
    if ring_id == "socket_tuck":
        u_loc = (half_out if cu >= 0 else half_in) * cu * 0.90
        v_loc = v_open * 0.76 + tilt + tear_dip
        clearance = 0.00025
        y_tuck = +0.0020
        face_blend = 0.0
        min_sph_clear = 0.00020
    elif ring_id == "waterline_inner":
        u_loc = (half_out if cu >= 0 else half_in) * cu * 0.99
        v_loc = v_open * 0.98 + tilt + tear_dip
        clearance = 0.00060
        y_tuck = 0.0
        face_blend = 0.0
        min_sph_clear = 0.00060
    elif ring_id == "lash_outer":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0008 if cu >= 0 else -0.0004) * abs(cu)
        if sv >= 0.0:
            v_loc = v_open + 0.00085 * (0.25 + 0.75 * abs(sv)) + tilt + tear_dip * 0.85
            clearance = 0.00148
        else:
            v_loc = v_open - 0.00085 * (0.25 + 0.75 * abs(sv)) + tilt + tear_dip * 0.85
            clearance = 0.00132
        y_tuck = -0.00020 * max(0.0, sv)
        face_blend = 0.0
        min_sph_clear = 0.00132
    elif ring_id == "tarsal_dome":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0029 if cu >= 0 else -0.0010) * (abs(cu) ** 0.8)
        if sv >= 0.0:
            v_loc = v_open + 0.0031 * (0.38 + 0.62 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00240
            face_blend = 0.0
        else:
            v_loc = v_open - 0.0026 * (0.40 + 0.60 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00210
            face_blend = 0.28 * abs(sv)
        y_tuck = 0.0
        min_sph_clear = 0.00182
    elif ring_id == "orbital_crease":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0056 if cu >= 0 else -0.0018) * (abs(cu) ** 0.78)
        medial_soft = smoothstep(-0.35, -0.95, cu)
        if sv >= 0.0:
            v_loc = v_open + 0.0058 * (0.40 + 0.60 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            crease_in = -0.0022 * (sv ** 0.85) * smoothstep(0.08, 0.28, t_01) * smoothstep(0.98, 0.72, t_01)
            clearance = 0.00255 + crease_in
            face_blend = 0.28 + 0.42 * medial_soft
        else:
            v_loc = v_open - 0.0054 * (0.45 + 0.55 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            clearance = 0.00245
            face_blend = 0.82
        y_tuck = 0.0
        min_sph_clear = 0.00198
    else:  # "outer_blend"
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0090 if cu >= 0 else -0.0025) * (abs(cu) ** 0.75)
        if sv >= 0.0:
            v_loc = v_open + 0.0096 * (0.45 + 0.55 * abs(sv)) + tilt * 0.65
            clearance = 0.0046
            face_blend = 0.92
        else:
            v_loc = v_open - 0.0086 * (0.45 + 0.55 * abs(sv)) + tilt * 0.65
            clearance = 0.0040
            face_blend = 0.97
        y_tuck = 0.0
        min_sph_clear = 0.00205

    r_sph = R_eye + clearance
    r_proj = math.hypot(u_loc, v_loc)
    max_r = r_sph * 0.92
    if r_proj <= max_r:
        y_rel = -math.sqrt(max(1e-8, r_sph * r_sph - r_proj * r_proj))
    else:
        excess = r_proj - max_r
        y_edge = -math.sqrt(max(1e-8, r_sph * r_sph - max_r * max_r))
        y_rel = y_edge + excess * 0.50 + 2.2 * excess * excess

    x_world = cx + side * u_loc
    outer_wrap = (0.0012 if ring_id in ("outer_blend", "orbital_crease") else 0.0002) * (max(0.0, cu) ** 1.5)
    y_world = cy + y_rel + y_tuck + outer_wrap
    z_world = cz + v_loc

    if face_blend > 0.0:
        th_approx = math.atan2(x_world, max(0.01, -(y_world - 0.005)))
        if th_approx < 0:
            th_approx += 2.0 * math.pi
        p_face = head_surface_point(z_world, th_approx, include_nose=False)
        y_world = y_world * (1.0 - face_blend) + p_face.y * face_blend

    pt = Vector((x_world, y_world, z_world))
    if min_sph_clear is not None and ring_id != "socket_tuck":
        r_min = R_eye * 1.048 + min_sph_clear
        d_vec = pt - eye_center
        if d_vec.length < r_min and d_vec.length > 1e-6:
            pt = eye_center + d_vec.normalized() * r_min

    return pt


# =====================================================================
# FIRM NATURAL MASCULINE LIPS & ORAL CAVITY BUILDER (24-VERT LOOP)
# =====================================================================
def mouth_ring_point(idx, n_seg, ring_id):
    """Evaluate 24-vert concentric lip/mouth rings with natural masculine proportions."""
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"]

    if idx <= 6:
        side, is_up, t = +1.0, True, idx / 6.0
    elif idx <= 12:
        side, is_up, t = +1.0, False, (12 - idx) / 6.0
    elif idx <= 18:
        side, is_up, t = -1.0, False, (idx - 12) / 6.0
    else:
        side, is_up, t = -1.0, True, (24 - idx) / 6.0

    # Confident poised horizontal masculine mouth line
    slit_z = mz - 0.0003 * gauss(t, 0.0, 0.24) + 0.0006 * (t ** 2.2)
    cyl_curve_y = 0.0135 * (t ** 1.85)

    # Trimmer, firmer masculine lip profile (balanced, defined, zero feminine pout!)
    cupid_up = pchip([0.0, 0.22, 0.50, 0.78, 1.0], [0.0050, 0.0059, 0.0048, 0.0021, 0.0002], t)
    full_lo  = pchip([0.0, 0.25, 0.55, 0.82, 1.0], [0.0073, 0.0071, 0.0055, 0.0023, 0.0002], t)

    if ring_id == "outer":
        x = side * mw * (1.28 * t if t > 0 else 0.0)
        if idx in (6, 18):
            z = slit_z
        elif is_up:
            z = slit_z + cupid_up + 0.0058 * (1.0 - 0.35 * t * t)
        else:
            z = slit_z - full_lo - 0.0058 * (1.0 - 0.35 * t * t)
        th = math.atan2(x, 0.086)
        if th < 0:
            th += 2.0 * math.pi
        p_surf = head_surface_point(z, th, include_nose=False)
        y = p_surf.y + (0.0020 * (1.0 - t * t) if (not is_up and idx not in (6, 18)) else 0.0)
        return Vector((x, y, z))

    elif ring_id == "vermilion":
        x = side * mw * (1.03 * t)
        if is_up:
            z = slit_z + cupid_up
            protrude = -0.0055 * ((1.0 - t * t) ** 1.05)
        else:
            z = slit_z - full_lo
            protrude = -0.0037 * ((1.0 - t * t) ** 1.05)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "midlip":
        x = side * mw * (1.00 * t)
        if is_up:
            z = slit_z + cupid_up * 0.45
            protrude = -0.0075 * ((1.0 - t * t) ** 0.90) - 0.0008 * gauss(t, 0.0, 0.22)
        else:
            z = slit_z - full_lo * 0.45
            protrude = -0.0067 * ((1.0 - t * t) ** 0.88)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "slit":
        x = side * mw * t
        eps_z = +0.00008 if is_up else -0.00008
        if idx in (6, 18):
            eps_z = 0.0
        z = slit_z + eps_z
        y = my - 0.0030 * (1.0 - t * t) + 0.0016 + cyl_curve_y
        return Vector((x, y, z))

    else:
        pocket_params = {
            "in1": (0.0068, 0.0016, 0.96),
            "in2": (0.0170, 0.0058, 0.92),
            "in3": (0.0310, 0.0090, 0.86),
            "in4": (0.0450, 0.0068, 0.72),
        }
        depth, half_h, x_scale = pocket_params[ring_id]
        x = side * mw * x_scale * t
        z = slit_z + (+half_h if is_up else -half_h) * (1.0 - 0.65 * t * t)
        if idx in (6, 18):
            z = slit_z
        y = my + 0.0032 + depth + cyl_curve_y * 0.55
        return Vector((x, y, z))


# =====================================================================
# ORGANIC SCULPTED 3D MASCULINE EAR BUILDER (12-vert socket)
# =====================================================================
def build_ear_on_socket(bm, socket12, side=1.0):
    """Build a smoothly sculpted natural human 3D masculine ear onto a 12-vert socket (100% pure quads)."""
    flip_side = (side < 0)
    cx = sum(v.co.x for v in socket12) / 12.0
    cy = sum(v.co.y for v in socket12) / 12.0
    cz = sum(v.co.z for v in socket12) / 12.0
    ear_angles = [math.atan2(v.co.z - cz, -(v.co.y - cy)) for v in socket12]

    def ear_outline(ang):
        cf = math.cos(ang)  # +1 front, -1 back
        su = math.sin(ang)  # +1 top, -1 bottom
        ry = 0.0132 if cf < 0 else 0.0096
        rz = 0.0242 if su > 0 else 0.0216
        flare = 1.0 - 0.08 * max(0.0, -cf) * max(0.0, -su)
        dy_local = -cf * ry * flare
        dz_local = su * rz * flare
        tilt = math.radians(11.0)
        dy = dy_local * math.cos(tilt) + dz_local * math.sin(tilt)
        dz = -dy_local * math.sin(tilt) + dz_local * math.cos(tilt)
        return dy, dz

    ear_rings_spec = [
        (1.00, 0.0058, 0.0016, +0.0026),  # 0: outer rear base
        (1.05, 0.0082, 0.0024, +0.0042),  # 1: helix rim peak
        (0.84, 0.0060, 0.0020, +0.0024),  # 2: scapha trough
        (0.60, 0.0066, 0.0030, +0.0015),  # 3: antihelix + tragus
        (0.30, 0.0020, 0.0007, +0.0004),  # 4: concha bowl floor
    ]

    ear_verts = []
    prev_e = socket12
    for step_idx, (sc, out_b, out_f, back_sweep) in enumerate(ear_rings_spec):
        ring_pts = []
        for k, ang in enumerate(ear_angles):
            dy, dz = ear_outline(ang)
            cf = math.cos(ang)
            su = math.sin(ang)
            back_w = smoothstep(+0.65, -0.75, cf)
            lobe_w = smoothstep(-0.30, -0.92, su)
            out_x = out_f + (out_b - out_f) * back_w
            if step_idx == 3 and cf > 0.5 and -0.45 < su < 0.25:
                out_x += 0.0020
            if lobe_w > 0.05:
                out_x *= (1.0 - 0.40 * lobe_w)
            base_x = 0.78 * socket12[k].co.x + 0.22 * cx
            ring_pts.append(Vector((
                base_x + side * out_x,
                cy + dy * sc + back_sweep * back_w,
                cz + dz * sc,
            )))
        for _ in range(3):
            ring_pts = [
                ring_pts[k] * 0.50 + (ring_pts[(k - 1) % 12] + ring_pts[(k + 1) % 12]) * 0.25
                for k in range(12)
            ]
        ring_e = []
        for p in ring_pts:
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
# MAIN SEAMLESS 32-COLUMN HEAD STITCHER
# =====================================================================
def attach_head_to_body(body_obj, neck_ring_indices):
    """Build the 32-column all-quad handsome masculine head onto Body's 32-vert neck ring."""
    me = body_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()

    N_HEAD = 32
    assert len(neck_ring_indices) == N_HEAD, f"Expected 32 neck verts, got {len(neck_ring_indices)}"
    neck_ring = [bm.verts[idx] for idx in neck_ring_indices]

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

    mouth_cols = {28, 29, 30, 31, 0, 1, 2, 3}
    mouth_rows = {4, 5, 6, 7}
    leye_cols = {2, 3, 4, 5, 6}
    reye_cols = {25, 26, 27, 28, 29}
    eye_rows = {11, 12, 13, 14, 15}
    lear_cols = {9, 10}
    rear_cols = {21, 22}
    ear_rows = {9, 10, 11, 12}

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

    # Close 32-vert Crown Ring (r=22) with smooth 8x8 Pure-Quad Cranial Dome
    r_top = head_rings[-1]
    grid9 = [[None] * 9 for _ in range(9)]
    for u in range(9):
        grid9[0][u] = r_top[(28 + u) % 32]
        grid9[8][8 - u] = r_top[(12 + u) % 32]
    for v_i in range(9):
        grid9[v_i][8] = r_top[(4 + v_i) % 32]
        grid9[8 - v_i][0] = r_top[(20 + v_i) % 32]

    for v_i in range(1, 8):
        for u_i in range(1, 8):
            s = u_i / 8.0
            t = v_i / 8.0
            p_lr = grid9[v_i][0].co.lerp(grid9[v_i][8].co, s)
            p_fb = grid9[0][u_i].co.lerp(grid9[8][u_i].co, t)
            c00, c10, c01, c11 = grid9[0][0].co, grid9[0][8].co, grid9[8][0].co, grid9[8][8].co
            p = p_lr + p_fb - (c00 * (1 - s) * (1 - t) + c10 * s * (1 - t) + c01 * (1 - s) * t + c11 * s * t)
            du = (s - 0.5) * 2.0
            dv = (t - 0.5) * 2.0
            r2 = min(1.0, du * du + dv * dv)
            p.z = HEAD_ROW_ZS[-1] + (H["crown_z"] - HEAD_ROW_ZS[-1]) * ((1.0 - 0.85 * r2) ** 0.55)
            if u_i == 4:
                p.x = 0.0
            grid9[v_i][u_i] = bm.verts.new(p)

    for v_i in range(8):
        for u_i in range(8):
            safe_face(bm, (grid9[v_i][u_i], grid9[v_i][u_i + 1],
                           grid9[v_i + 1][u_i + 1], grid9[v_i + 1][u_i]))

    # Build 20-Vert Deeply-Set Masculine Eyelids + Waterline Rim
    eye_centers = {
        +1.0: Vector((+H["eye_x"], H["eye_y"], H["eye_z"])),
        -1.0: Vector((-H["eye_x"], H["eye_y"], H["eye_z"])),
    }
    lash_loops = {}
    eye_ring_bm = {+1.0: {}, -1.0: {}}
    protected_verts = set()

    for side in (+1.0, -1.0):
        ec = eye_centers[side]
        c0, c1, c2, c3, c4, c5 = (2, 3, 4, 5, 6, 7) if side > 0 else (30, 29, 28, 27, 26, 25)

        eye_outer20 = [
            head_rings[13][c0], head_rings[14][c0], head_rings[15][c0], head_rings[16][c0],
            head_rings[16][c1], head_rings[16][c2], head_rings[16][c3], head_rings[16][c4], head_rings[16][c5],
            head_rings[15][c5], head_rings[14][c5], head_rings[13][c5], head_rings[12][c5], head_rings[11][c5],
            head_rings[11][c4], head_rings[11][c3], head_rings[11][c2], head_rings[11][c1], head_rings[11][c0],
            head_rings[12][c0],
        ]
        eye_ring_bm[side]["eye_outer20"] = list(eye_outer20)
        ring_ids = ("outer_blend", "orbital_crease", "tarsal_dome", "lash_outer", "waterline_inner", "socket_tuck")
        prev_e = eye_outer20
        lash_outer_pts = None
        for rid in ring_ids:
            new_e = []
            for k in range(20):
                u_ang = 2.0 * math.pi * k / 20.0
                pt = almond_eye_point(side, u_ang, rid, ec)
                if rid == "outer_blend":
                    pt = pt.lerp(eye_outer20[k].co, 0.45)
                v_new = bm.verts.new(pt)
                new_e.append(v_new)
                if rid in ("tarsal_dome", "lash_outer", "waterline_inner", "socket_tuck") or (
                    rid == "orbital_crease" and math.sin(u_ang) > 0.08
                ):
                    protected_verts.add(v_new)
            eye_ring_bm[side][rid] = list(new_e)
            if side > 0:
                bridge_rings(bm, new_e, prev_e, closed=True)
            else:
                bridge_rings(bm, prev_e, new_e, closed=True)
            if rid == "lash_outer":
                lash_outer_pts = [v.co.copy() for v in new_e]
            elif rid == "waterline_inner":
                lash_loops[side] = [
                    new_e[k].co.lerp(lash_outer_pts[k], 0.15) for k in range(20)
                ]
            prev_e = new_e

        back_ring = [
            bm.verts.new(Vector((
                ec.x + (v.co.x - ec.x) * 0.65,
                ec.y + H["eye_r"] * 0.60,
                ec.z + (v.co.z - ec.z) * 0.65,
            )))
            for v in prev_e
        ]
        eye_ring_bm[side]["back_ring"] = list(back_ring)
        protected_verts.update(back_ring)
        if side > 0:
            bridge_rings(bm, back_ring, prev_e, closed=True)
        else:
            bridge_rings(bm, prev_e, back_ring, closed=True)
        br = back_ring if side > 0 else list(reversed(back_ring))
        for i_q in range(9):
            safe_face(bm, (br[i_q], br[i_q + 1], br[18 - i_q], br[19 - i_q]))

    # Build 24-Vert Concentric Natural Masculine Lips + Oral Cavity Pocket
    mouth_outer24 = [
        head_rings[8][0],  head_rings[8][1],  head_rings[8][2],  head_rings[8][3],  head_rings[8][4],
        head_rings[7][4],  head_rings[6][4],  head_rings[5][4],  head_rings[4][4],
        head_rings[4][3],  head_rings[4][2],  head_rings[4][1],  head_rings[4][0],
        head_rings[4][31], head_rings[4][30], head_rings[4][29], head_rings[4][28],
        head_rings[5][28], head_rings[6][28], head_rings[7][28], head_rings[8][28],
        head_rings[8][29], head_rings[8][30], head_rings[8][31],
    ]
    mouth_ring_bm = {"mouth_outer24": list(mouth_outer24)}
    prev_m = mouth_outer24
    for r_id in ("outer", "vermilion", "midlip", "slit", "in1", "in2", "in3", "in4"):
        new_m = []
        for idx in range(24):
            pt = mouth_ring_point(idx, 24, r_id)
            if r_id == "outer":
                pt = pt.lerp(mouth_outer24[idx].co, 0.45)
            v_new = bm.verts.new(pt)
            new_m.append(v_new)
            if r_id != "outer" and not (r_id == "vermilion" and idx in (6, 18)):
                protected_verts.add(v_new)
        mouth_ring_bm[r_id] = list(new_m)
        bridge_rings(bm, new_m, prev_m, closed=True)
        prev_m = new_m

    for i_q in range(11):
        safe_face(bm, (prev_m[i_q], prev_m[i_q + 1], prev_m[22 - i_q], prev_m[23 - i_q]))

    # Build Sculpted Organic 3D Ears onto Left & Right 12-Vert Sockets
    left_ear12 = [
        head_rings[9][9],  head_rings[10][9],  head_rings[11][9],  head_rings[12][9],  head_rings[13][9],
        head_rings[13][10], head_rings[13][11],
        head_rings[12][11], head_rings[11][11], head_rings[10][11], head_rings[9][11],
        head_rings[9][10],
    ]
    right_ear12 = [
        head_rings[9][23], head_rings[10][23], head_rings[11][23], head_rings[12][23], head_rings[13][23],
        head_rings[13][22], head_rings[13][21],
        head_rings[12][21], head_rings[11][21], head_rings[10][21], head_rings[9][21],
        head_rings[9][22],
    ]
    ear_l_verts = build_ear_on_socket(bm, left_ear12, side=+1.0)
    ear_r_verts = build_ear_on_socket(bm, right_ear12, side=-1.0)
    ear_sockets = set(left_ear12) | set(right_ear12)
    ear_all = ear_l_verts | ear_r_verts

    taubin_smooth_bm(bm, iterations=4, lam=0.34, mu=-0.35,
                     mask_fn=lambda v: 0.65 if v in ear_all else (0.35 if v in ear_sockets else 0.0),
                     pin_boundary=True)

    # Volume-Preserving Taubin Fairing across Cheeks, Jaw, Nose & Forehead
    def head_smooth_weight(v):
        if v.co.z < 1.518:
            return 0.0
        if v in protected_verts or v in ear_all or v in ear_sockets:
            return 0.0
        if abs(v.co.x) < 0.017 and 1.608 < v.co.z < 1.648 and v.co.y < -0.075:
            return 0.22  # keep crisp straight masculine nose bridge & tip
        return 0.72

    taubin_smooth_bm(bm, iterations=7, lam=0.36, mu=-0.37, mask_fn=head_smooth_weight, pin_boundary=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()

    eye_ring_indices = {
        s: {rid: [v.index for v in vlist] for rid, vlist in rmap.items()}
        for s, rmap in eye_ring_bm.items()
    }
    mouth_ring_indices = {
        rid: [v.index for v in vlist] for rid, vlist in mouth_ring_bm.items()
    }
    ear_l_indices = sorted(v.index for v in ear_l_verts)
    ear_r_indices = sorted(v.index for v in ear_r_verts)
    ear_l_socket_indices = [v.index for v in left_ear12]
    ear_r_socket_indices = [v.index for v in right_ear12]

    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    stats = mesh_stats(body_obj)
    print(f"[head_mesh] Combined Body+Head: {stats}")
    return dict(
        eye_centers=eye_centers,
        lash_loops=lash_loops,
        eye_ring_indices=eye_ring_indices,
        mouth_ring_indices=mouth_ring_indices,
        ear_l_indices=ear_l_indices,
        ear_r_indices=ear_r_indices,
        ear_l_socket_indices=ear_l_socket_indices,
        ear_r_socket_indices=ear_r_socket_indices,
    )


# =====================================================================
# SEPARATE FACIAL FEATURES (EYES, SUBTLE LASHES, MASCULINE BROWS, TEETH, TONGUE)
# =====================================================================
def build_eyeball(name, center, radius=None):
    """Build a smooth UV-mapped 25.2 mm eyeball facing -Y with subtle corneal dome bulge (~320 tris)."""
    if radius is None:
        radius = H["eye_r"]
    bm = bmesh.new()
    n_seg = 20
    ring_thetas = [0.0, 0.14, 0.28, 0.435, 0.58, 0.88, 1.35, 1.95, 2.55, math.pi]
    rings = []
    cornea_bulge = 0.042 * radius
    v_front = bm.verts.new(Vector((0.0, -(radius + cornea_bulge), 0.0)))
    for th in ring_thetas[1:-1]:
        bulge = cornea_bulge * (max(0.0, math.cos(th * (math.pi / 0.92))) ** 2.0) if th < 0.46 else 0.0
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

    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            th = math.acos(max(-1.0, min(1.0, -co.y / max(co.length, 1e-6))))
            phi = math.atan2(co.z, co.x)
            if th <= 0.435:
                r_uv = (th / 0.435) * 0.365
            else:
                r_uv = 0.365 + ((th - 0.435) / (math.pi - 0.435)) * 0.125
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
    """Build a short, subtle, natural masculine eyelash rim anchored flush on upper eyelid (zero mascara wing!)."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for side in (+1.0, -1.0):
        pts = lash_loops[side]
        up_pts = pts[0:11]
        ts = [j / 10.0 for j in range(11)]
        row_root, row_mid, row_tip = [], [], []
        for p, t in zip(up_pts, ts):
            env = math.sin(math.pi * (t ** 0.78)) ** 0.80
            # Shorter, subtler natural male lash length (1.5-2.0 mm vs feminine's 3.6 mm)
            l_len = 0.0005 + 0.0017 * env
            fwd_dir = Vector((side * (0.16 * t - 0.03), -0.97, 0.02 + 0.06 * t)).normalized()
            tip_dir = Vector((side * (0.20 * t - 0.03), -0.88, 0.24 + 0.14 * t)).normalized()
            p_root = p + Vector((0.0, +0.0007, -0.00038))
            p_mid  = p + fwd_dir * (l_len * 0.48) + Vector((0.0, 0.0, -0.00018))
            p_tip  = p + tip_dir * l_len + Vector((0.0, 0.0, +0.00022 * env))
            row_root.append(bm.verts.new(p_root))
            row_mid.append(bm.verts.new(p_mid))
            row_tip.append(bm.verts.new(p_tip))

        for (ra, rb), (v0, v1) in (((row_root, row_mid), (0.0, 0.5)), ((row_mid, row_tip), (0.5, 1.0))):
            for j in range(10):
                u0, u1 = ts[j], ts[j + 1]
                if side > 0:
                    f = safe_face(bm, (ra[j], ra[j + 1], rb[j + 1], rb[j]))
                    uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
                else:
                    f = safe_face(bm, (rb[j], rb[j + 1], ra[j + 1], ra[j]))
                    uvs = ((u0, v1), (u1, v1), (u1, v0), (u0, v0))
                if f:
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    print(f"[head_mesh] {name}: {mesh_stats(obj)}")
    return obj


def build_eyebrows(body_obj, name="Eyebrows"):
    """Build fuller, strong, straight-angled natural masculine 3D eyebrows with continuous feathered UVs."""
    from mathutils.bvhtree import BVHTree
    bme = body_obj.data
    bme.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(
        [v.co.copy() for v in bme.vertices],
        [tuple(t.vertices) for t in bme.loop_triangles],
        all_triangles=True,
    )

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    n_u = 14
    bz_base = H["brow_z"] - 0.0010

    def snap_skin(x_t, z_t, offset):
        ang = math.atan2(abs(x_t), 0.086)
        ray_d = Vector((math.copysign(math.sin(ang), x_t), -math.cos(ang), 0.0)).normalized()
        origin = Vector((0.0, 0.004, z_t))
        loc, nor, _, _ = bvh.ray_cast(origin + ray_d * 0.24, -ray_d, 0.30)
        if loc is not None:
            if nor.dot(ray_d) < 0.0:
                nor = -nor
            return loc + nor.normalized() * offset
        loc, nor, _, _ = bvh.find_nearest(Vector((x_t, -0.086, z_t)))
        if loc is not None:
            return loc + nor.normalized() * offset
        return Vector((x_t, -0.086, z_t))

    for side in (+1.0, -1.0):
        raw_rows = [[], [], []]
        ts = [j / float(n_u - 1) for j in range(n_u)]
        for t in ts:
            # Strong masculine brow span (12.0 mm inner -> 52.2 mm outer tail)
            x = side * (0.0120 + 0.0402 * t)
            # Straight-angled confident masculine brow arch (lower, straighter than feminine!)
            z_center = bz_base + 0.0020 * math.sin(math.pi * (t ** 0.78)) - 0.0014 * smoothstep(0.72, 1.0, t)
            # Fuller natural masculine brow thickness (3.4 mm peak vs feminine's 2.45 mm!)
            half_h = pchip([0.0, 0.14, 0.48, 0.80, 1.0], [0.0018, 0.00345, 0.00325, 0.00195, 0.00050], t)
            end_env = math.sin(math.pi * max(0.04, min(0.96, t))) ** 0.45
            off_edge = 0.00084 + 0.00024 * end_env
            off_mid  = 0.00110 + 0.00088 * end_env
            raw_rows[0].append(snap_skin(x, z_center - half_h, off_edge))
            raw_rows[1].append(snap_skin(x, z_center,          off_mid))
            raw_rows[2].append(snap_skin(x, z_center + half_h, off_edge))

        rows = [[], [], []]
        for r_i, min_base in ((0, 0.00084), (1, 0.00126), (2, 0.00084)):
            pts = raw_rows[r_i]
            for _ in range(2):
                sm = [pts[0]]
                for j in range(1, n_u - 1):
                    sm.append(pts[j].lerp((pts[j - 1] + pts[j + 1]) * 0.5, 0.35))
                sm.append(pts[-1])
                pts = sm
            for p in pts:
                loc, nor, _, _ = bvh.find_nearest(p)
                if loc is not None:
                    nn = nor.normalized()
                    if (p - loc).dot(nn) < min_base:
                        p = loc + nn * min_base
                rows[r_i].append(bm.verts.new(p))

        for r_strip, (v0, v1) in enumerate(((0.0, 0.5), (0.5, 1.0))):
            ra, rb = rows[r_strip], rows[r_strip + 1]
            for j in range(n_u - 1):
                u0, u1 = ts[j], ts[j + 1]
                if side > 0:
                    f = safe_face(bm, (ra[j], ra[j + 1], rb[j + 1], rb[j]))
                    uvs = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
                else:
                    f = safe_face(bm, (rb[j], rb[j + 1], ra[j + 1], ra[j]))
                    uvs = ((u0, v1), (u1, v1), (u1, v0), (u0, v0))
                if f:
                    for lp, uv in zip(f.loops, uvs):
                        lp[uv_layer].uv = uv

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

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
        rx = 0.0222 if is_upper else 0.0206
        ry = 0.0230 if is_upper else 0.0208
        y_center = my + 0.0300
        z_gum = mz + (0.0072 if is_upper else -0.0072)
        z_edge = mz + (0.0003 if is_upper else -0.0008)
        thick = 0.0038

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
        (my + 0.038, mz - 0.005, 0.0146, 0.0052),
        (my + 0.029, mz - 0.004, 0.0140, 0.0050),
        (my + 0.020, mz - 0.004, 0.0124, 0.0044),
        (my + 0.014, mz - 0.004, 0.0090, 0.0033),
        (my + 0.009, mz - 0.004, 0.0048, 0.0020),
    ]
    t_rings = []
    for yt, zt, wt, ht in t_stations:
        ring = []
        for k in range(8):
            a = 2.0 * math.pi * k / 8.0
            groove = -0.0008 * max(0.0, math.sin(a)) * (1.0 - abs(math.cos(a)))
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
    brows = build_eyebrows(body_obj, "Eyebrows")
    mouth_parts = build_teeth_and_tongue()
    return dict(
        eye_l=eye_l, eye_r=eye_r, lashes=lashes, brows=brows,
        teeth_upper=mouth_parts["Teeth_Upper"],
        teeth_lower=mouth_parts["Teeth_Lower"],
        tongue=mouth_parts["Tongue"],
        info=info,
    )
