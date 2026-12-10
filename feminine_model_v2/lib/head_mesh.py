"""Pretty, natural bare-faced stylized (non-Pixar) all-quad head & facial feature generator (v2.1).

Upgraded 32-column pure-quad facial topology (< 25k total character budget):
  - Stitches vertex-for-vertex onto Body's 32-vert upper neck ring at Z = 1.460 m
  - Deeply nestled bony orbital sockets (cornea sits 10+ mm behind brow & nose bridge!)
  - 20-vert concentric eyelids wrapping cylindrically onto natural 24.8 mm eyeballs with
    a real 1.5 mm inner waterline thickness rim, natural supratarsal fold, and 100% flush
    youthful cheek transition (ZERO bulging, ZERO eye-bag crease, ZERO startled stare!)
  - Soft, pretty bare-face harmony: smooth heart-oval cheeks (no gaunt hollow), delicate
    petite nose with softly rounded tip, plush natural lips with soft corner pads, crisp
    submental shelf, and tucked organic 3D ears
  - Airy, feathery natural bare-face eyelashes (NO heavy dark eyeliner slab!) & natural brows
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

# Non-uniform angular spacing for the 32 head columns (degrees, k=0 front -> k=16 back)
HEAD_THETA_DEG_LEFT = [
    0.0,    # 0:  front midline (nose ridge / philtrum / chin center)
    5.5,    # 1:  nose flank / Cupid's bow peak
    10.5,   # 2:  inner eye border / alar wing (x ~ 0.0140 -> strictly medial of outer_blend -> ZERO inner crease!)
    18.5,   # 3:  inner-mid eye / lip flank
    27.5,   # 4:  eye center / mouth corner border
    36.8,   # 5:  outer-mid eye
    47.0,   # 6:  outer eye canthus / soft apple cheek
    58.0,   # 7:  lateral orbital rim / cheekbone highlight
    70.0,   # 8:  temple / zygomatic arch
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


# 23 smooth row heights aligned to youthful classic-beauty feminine facial thirds
HEAD_ROW_ZS = [
    1.460,  # 0:  neck stitch boundary (exact 32-vert match to body_mesh!)
    1.473,  # 1:  slender upper neck / smooth concave throat
    1.486,  # 2:  submental floor / crisp delicate jawline underside
    1.496,  # 3:  delicate rounded chin apex
    1.505,  # 4:  mentolabial hollow (mouth cutout bottom!)
    1.514,  # 5:  lower lip zone
    1.522,  # 6:  mouth slit level
    1.531,  # 7:  upper lip / philtrum
    1.539,  # 8:  subnasale / nose base (mouth cutout top!)
    1.547,  # 9:  petite rounded nose tip / alar wings (ear cutout bottom!)
    1.555,  # 10: supratip / soft full youthful apple cheek
    1.561,  # 11: lower orbital rim / high cheekbone highlight! (eye cutout bottom!)
    1.568,  # 12: lower eyelid cheek rise
    1.574,  # 13: eye center level (ear cutout top!)
    1.582,  # 14: upper eyelid supratarsal crease
    1.591,  # 15: graceful brow arch line
    1.601,  # 16: brow top / glabella (eye cutout top!)
    1.616,  # 17: lower forehead
    1.630,  # 18: mid forehead / hairline
    1.645,  # 19: upper frontal / soft oval taper
    1.657,  # 20: upper skull round
    1.666,  # 21: upper dome shoulder
    1.672,  # 22: crown perimeter ring (8x8 pure-quad dome closes 1.672 -> 1.676!)
]


# =====================================================================
# SMOOTH SCULPTED NATURAL FEMININE HEAD SURFACE EVALUATOR
# =====================================================================
# Graceful youthful heart-oval silhouette: sleek soft cheekbones (145 mm),
# smooth delicate jawline (ZERO throat bulge!), softly projecting brow over
# deeply nestled soulful eyes, and compact rounded feminine cranium!
HEAD_PROFILE = [
    #  z,      hw,      front,   back,    cy,      exp
    (1.460,  0.0390,  0.0350,  0.0440,  +0.0080,  2.00),  # slender neck join (front y=-0.027!)
    (1.473,  0.0378,  0.0375,  0.0455,  +0.0075,  2.00),  # silky concave upper throat (front y=-0.030!)
    (1.484,  0.0370,  0.0565,  0.0478,  +0.0045,  1.96),  # crisp taut submental jaw underside
    (1.494,  0.0362,  0.0748,  0.0505,  +0.0015,  1.95),  # delicate poised feminine chin base
    (1.501,  0.0425,  0.0772,  0.0545,  +0.0010,  1.97),  # soft chin front
    (1.513,  0.0520,  0.0784,  0.0608,  +0.0015,  2.01),  # graceful heart-oval jaw sweep
    (1.526,  0.0606,  0.0794,  0.0695,  +0.0022,  2.04),  # warm soft lower cheek
    (1.542,  0.0676,  0.0802,  0.0792,  +0.0030,  2.06),  # smooth youthful mid-cheek
    (1.558,  0.0722,  0.0804,  0.0880,  +0.0038,  2.07),  # sleek appealing high cheekbones!
    (1.574,  0.0726,  0.0794,  0.0938,  +0.0042,  2.06),  # eye / temple plane
    (1.594,  0.0724,  0.0832,  0.0965,  +0.0045,  2.07),  # softly projecting feminine brow ridge!
    (1.615,  0.0710,  0.0810,  0.0962,  +0.0050,  2.05),  # gentle rounded forehead
    (1.634,  0.0666,  0.0745,  0.0912,  +0.0055,  2.03),  # graceful oval upper forehead taper
    (1.651,  0.0575,  0.0630,  0.0800,  +0.0060,  2.01),  # soft rounded parietal
    (1.664,  0.0435,  0.0465,  0.0615,  +0.0065,  2.00),  # crown shoulder
    (1.673,  0.0250,  0.0270,  0.0360,  +0.0065,  2.00),  # upper dome
    (1.676,  0.0001,  0.0001,  0.0001,  +0.0065,  2.00),  # apex
]


def sample_head_profile(z):
    zs = [p[0] for p in HEAD_PROFILE]
    return tuple(pchip(zs, [p[k] for p in HEAD_PROFILE], z) for k in range(1, 6))


def head_surface_point(z, theta, include_nose=True):
    """Evaluate 3D point on the pretty, natural bare-faced stylized feminine head surface."""
    hw, f, b, cy, exp = sample_head_profile(z)

    ang_front = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)
    front_c = max(0.0, math.cos(theta))
    back_c = max(0.0, -math.cos(theta))

    # Smooth graceful heart-oval taper from high cheekbones down to delicate rounded chin
    v_taper = 1.0 - 0.10 * smoothstep(1.552, 1.494, z) * smoothstep(0.10, 0.90, front_c)
    hw_eff = hw * v_taper

    # Clean lateral/rear neck transition below jawline (smooth concave jawline, zero double-chin step!)
    if z < 1.508:
        neck_blend = 1.0 - smoothstep(1.460, 1.504, z)
        side_w = smoothstep(0.25, 1.05, ang_front)
        hw_eff *= (1.0 - 0.14 * neck_blend * side_w)

    x, y_loc = superellipse_pt(theta, hw_eff, f, b, exp)
    y = y_loc + cy

    # === SCULPTED NATURAL FEMININE FACIAL PLANES ===
    # 1. Delicate poised feminine chin & soft mentolabial dip below lower lip
    chin_bump = 0.0042 * gauss(z, 1.496, 0.0080) * gauss(ang_front, 0.0, 0.26)
    mento_dip = -0.0036 * gauss(z, 1.507, 0.0052) * gauss(ang_front, 0.0, 0.25)

    # 2. Gentle smooth submental hollow strictly between chin underside & throat (never pushes behind r=0!)
    sub_jaw_y = +0.0050 * gauss(z, 1.479, 0.0065) * smoothstep(1.462, 1.472, z) * front_c

    # 3. Warm, sleekly sculpted youthful cheekbones & apple cheeks (lively pretty heart-oval curve!)
    cheekbone = 0.0028 * gauss(z, 1.555, 0.022) * gauss(abs(ang_front - 0.80), 0.0, 0.40)
    apple_cheek = 0.0046 * gauss(z, 1.552, 0.018) * gauss(abs(ang_front - 0.48), 0.0, 0.34) * front_c
    buccal_soft = 0.0024 * gauss(z, 1.529, 0.018) * gauss(abs(ang_front - 0.56), 0.0, 0.34) * front_c

    # 4. Softly projecting feminine brow arch & smooth broad orbital recess (cornea sits ~8 mm behind brow!)
    brow_arch_z = 1.593 + 0.0032 * gauss(abs(ang_front - 0.52), 0.0, 0.30)
    brow_ridge = 0.0042 * gauss(z, brow_arch_z, 0.013) * smoothstep(1.10, 0.12, ang_front)

    # Gentle natural orbital socket concavity centered on eye_x/eye_z (smooth medial slope -> ZERO vertical crease!)
    eye_dx = (abs(x) - H["eye_x"]) / 0.025
    eye_dz_div = 0.0165 if z >= H["eye_z"] else 0.0115
    eye_dz = (z - H["eye_z"]) / eye_dz_div
    eye_r2 = eye_dx * eye_dx + eye_dz * eye_dz
    orbit_dip = -0.0052 * (max(0.0, 1.0 - eye_r2) ** 1.65) * smoothstep(0.0, 0.45, front_c)

    # 5. Soft natural dental muzzle support
    muzzle = 0.0056 * gauss(z, 1.522, 0.015) * gauss(ang_front, 0.0, 0.40)

    # 6. Petite, sculpted pretty feminine Nose (gentle graceful concave dorsum, cute soft rounded tip, dainty alae!)
    nose_h = 0.0
    if include_nose and 1.535 <= z <= 1.588 and front_c > 0.35:
        nz_pts = [1.535, 1.538, 1.542, 1.546, 1.550, 1.556, 1.564, 1.573, 1.580, 1.588]
        nh_pts = [0.000, 0.0070, 0.0114, 0.0128, 0.0122, 0.0086, 0.0058, 0.0040, 0.0028, 0.000]
        nw_pts = [0.0092, 0.0098, 0.0094, 0.0086, 0.0078, 0.0064, 0.0054, 0.0056, 0.0072, 0.0090]
        hm = pchip(nz_pts, nh_pts, z)
        w_n = pchip(nz_pts, nw_pts, z)
        tx = min(1.0, abs(x) / max(w_n, 1e-4))
        nose_h = hm * ((1.0 - tx * tx) ** 1.45)
        q_ala = ((abs(x) - 0.0094) / 0.0054) ** 2 + ((z - 1.5425) / 0.0044) ** 2
        if q_ala < 1.0:
            nose_h = max(nose_h, 0.0068 * ((1.0 - q_ala) ** 1.32))
        q_nos = ((abs(x) - 0.0058) / 0.0032) ** 2 + ((z - 1.5395) / 0.0022) ** 2
        if q_nos < 1.0:
            nose_h -= 0.0024 * ((1.0 - q_nos) ** 1.4)

    # 7. Subtle natural philtrum
    philtrum = -0.0014 * gauss(z, 1.531, 0.0040) * gauss(abs(x), 0.0, 0.0028) * smoothstep(0.4, 0.9, front_c)

    # 8. Soft nape hollow behind skull base
    nape_hollow = -0.0048 * gauss(z, 1.488, 0.015) * gauss(math.pi - ang_front, 0.0, 0.35)

    dy_front = -(chin_bump + mento_dip + apple_cheek + buccal_soft + brow_ridge + orbit_dip + muzzle + nose_h + philtrum)
    y += dy_front * smoothstep(0.0, 0.35, front_c) + sub_jaw_y
    y += nape_hollow * smoothstep(0.0, 0.4, back_c)

    if abs(x) > 1e-6:
        x += math.copysign(cheekbone * 0.85, x)
        y -= cheekbone * 0.30 * front_c

    return Vector((x, y, z))


# =====================================================================
# DEEPLY NESTLED NATURAL ALMOND EYE & ZERO-CLIP SPHERICAL LID BUILDER
# =====================================================================
def almond_eye_point(side, u_angle, ring_id, eye_center):
    """Evaluate concentric eyelid rings hugging the 25.6 mm eyeball with hard spherical clearance (ZERO clip!)."""
    R_eye = H["eye_r"]
    cx, cy, cz = eye_center.x, eye_center.y, eye_center.z

    # u_angle: 0 = inner canthus, pi/2 = upper lid peak, pi = outer canthus, 3pi/2 = lower lid bottom
    cu = -math.cos(u_angle)   # -1 inner (medial), +1 outer (lateral)
    sv = math.sin(u_angle)    # +1 top, -1 bottom
    t_01 = 0.5 * (cu + 1.0)   # 0 at inner corner -> 1 at outer corner

    # Crisp pretty almond opening (24.2 mm wide inside 24.8 mm eyeball -> bright white sclera frames realistic 10.7 mm iris!)
    half_in = 0.0119
    half_out = 0.0123

    if sv >= 0.0:
        arch = math.sin(math.pi * (t_01 ** 0.86)) ** 0.76
        v_open = +H["eye_top_h"] * arch
    else:
        arch = math.sin(math.pi * (t_01 ** 1.14)) ** 0.84
        v_open = -H["eye_bot_h"] * arch

    tilt = H["eye_tilt"] * (t_01 - 0.42)
    tear_dip = -0.0006 * ((1.0 - t_01) ** 4.0)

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
            clearance = 0.00145
        else:
            v_loc = v_open - 0.00085 * (0.25 + 0.75 * abs(sv)) + tilt + tear_dip * 0.85
            clearance = 0.00130
        y_tuck = -0.00020 * max(0.0, sv)
        face_blend = 0.0
        min_sph_clear = 0.00130
    elif ring_id == "tarsal_dome":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0028 if cu >= 0 else -0.0010) * (abs(cu) ** 0.8)
        if sv >= 0.0:
            v_loc = v_open + 0.0032 * (0.38 + 0.62 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00235
            face_blend = 0.0
        else:
            v_loc = v_open - 0.0026 * (0.40 + 0.60 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00205
            # Smooth youthful under-eye cheek melt (eliminates under-eye bag line!)
            face_blend = 0.28 * abs(sv)
        y_tuck = 0.0
        min_sph_clear = 0.00180
    elif ring_id == "orbital_crease":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0054 if cu >= 0 else -0.0018) * (abs(cu) ** 0.78)
        medial_soft = smoothstep(-0.35, -0.95, cu)
        if sv >= 0.0:
            v_loc = v_open + 0.0062 * (0.40 + 0.60 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            # Natural pretty upper double-eyelid supratarsal fold!
            crease_in = -0.0024 * (sv ** 0.85) * smoothstep(0.08, 0.28, t_01) * smoothstep(0.98, 0.72, t_01)
            clearance = 0.00245 + crease_in
            face_blend = 0.26 + 0.42 * medial_soft
        else:
            v_loc = v_open - 0.0054 * (0.45 + 0.55 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            clearance = 0.00240
            face_blend = 0.82
        y_tuck = 0.0
        min_sph_clear = 0.00195
    else:  # "outer_blend" — smooth gentle bridge to surrounding face (zero inner vertical trench!)
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0086 if cu >= 0 else -0.0024) * (abs(cu) ** 0.75)
        if sv >= 0.0:
            v_loc = v_open + 0.0098 * (0.45 + 0.55 * abs(sv)) + tilt * 0.65
            clearance = 0.0044
            face_blend = 0.92
        else:
            v_loc = v_open - 0.0084 * (0.45 + 0.55 * abs(sv)) + tilt * 0.65
            clearance = 0.0038
            face_blend = 0.97
        y_tuck = 0.0
        min_sph_clear = 0.0020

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

    # HARD SPHERICAL CLEARANCE GUARANTEE against the eyeball -> 100% ZERO white sclera poke-through!
    if min_sph_clear is not None and ring_id != "socket_tuck":
        r_min = R_eye * 1.048 + min_sph_clear
        d_vec = pt - eye_center
        if d_vec.length < r_min and d_vec.length > 1e-6:
            pt = eye_center + d_vec.normalized() * r_min

    return pt


# =====================================================================
# PLUSH NATURAL BARE-FACE LIPS & ORAL CAVITY BUILDER (24-VERT LOOP!)
# =====================================================================
def mouth_ring_point(idx, n_seg, ring_id):
    """Evaluate 24-vert concentric lip/mouth rings with plush feminine volume & zero corner pinch."""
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

    slit_z = mz - 0.0004 * gauss(t, 0.0, 0.24) + 0.0012 * (t ** 2.1)
    cyl_curve_y = 0.0120 * (t ** 1.85)

    cupid_up = pchip([0.0, 0.22, 0.50, 0.78, 1.0], [0.0062, 0.0076, 0.0059, 0.0023, 0.0002], t)
    full_lo  = pchip([0.0, 0.25, 0.55, 0.82, 1.0], [0.0088, 0.0085, 0.0065, 0.0026, 0.0002], t)

    if ring_id == "outer":
        x = side * mw * (1.30 * t if t > 0 else 0.0)
        if is_up:
            z = slit_z + cupid_up + 0.0056 * (1.0 - 0.35 * t * t)
        else:
            z = slit_z - full_lo - 0.0056 * (1.0 - 0.35 * t * t)
        th = math.atan2(x, 0.078)
        if th < 0:
            th += 2.0 * math.pi
        p_surf = head_surface_point(z, th, include_nose=False)
        y = p_surf.y + (0.0018 * (1.0 - t * t) if not is_up else 0.0)
        return Vector((x, y, z))

    elif ring_id == "vermilion":
        x = side * mw * (1.03 * t)
        if is_up:
            z = slit_z + cupid_up
            protrude = -0.0064 * ((1.0 - t * t) ** 1.05)
        else:
            z = slit_z - full_lo
            protrude = -0.0038 * ((1.0 - t * t) ** 1.05)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "midlip":
        x = side * mw * (1.00 * t)
        if is_up:
            z = slit_z + cupid_up * 0.45
            protrude = -0.0086 * ((1.0 - t * t) ** 0.90) - 0.0011 * gauss(t, 0.0, 0.22)
        else:
            z = slit_z - full_lo * 0.45
            protrude = -0.0076 * ((1.0 - t * t) ** 0.88)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "slit":
        x = side * mw * t
        eps_z = +0.00008 if is_up else -0.00008
        if idx in (6, 18):
            eps_z = 0.0
        z = slit_z + eps_z
        y = my - 0.0036 * (1.0 - t * t) + 0.0016 + cyl_curve_y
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
        if idx in (6, 18):
            z = slit_z
        y = my + 0.0032 + depth + cyl_curve_y * 0.55
        return Vector((x, y, z))


# =====================================================================
# ORGANIC SCULPTED 3D EAR BUILDER (12-vert socket -> smooth rounded human ear)
# =====================================================================
def build_ear_on_socket(bm, socket12, side=1.0):
    """Build a delicate, smoothly rounded human 3D ear onto a 12-vert ear socket (100% pure quads)."""
    flip_side = (side < 0)
    cx = sum(v.co.x for v in socket12) / 12.0
    cy = sum(v.co.y for v in socket12) / 12.0
    cz = sum(v.co.z for v in socket12) / 12.0
    ear_angles = [math.atan2(v.co.z - cz, -(v.co.y - cy)) for v in socket12]

    def ear_outline(ang):
        cf = math.cos(ang)  # +1 front, -1 back
        su = math.sin(ang)  # +1 top, -1 bottom
        ry = 0.0118 if cf < 0 else 0.0088
        rz = 0.0218 if su > 0 else 0.0195
        # Smooth organic rounded oval human ear (ZERO elf-point spike at top!)
        flare = 1.0 - 0.08 * max(0.0, -cf) * max(0.0, -su)
        dy_local = -cf * ry * flare
        dz_local = su * rz * flare
        tilt = math.radians(10.0)
        dy = dy_local * math.cos(tilt) + dz_local * math.sin(tilt)
        dz = -dy_local * math.sin(tilt) + dz_local * math.cos(tilt)
        return dy, dz

    ear_rings_spec = [
        (1.00, 0.0052, 0.0014, +0.0024),  # 0: outer rear base
        (1.04, 0.0074, 0.0022, +0.0038),  # 1: helix rim peak
        (0.84, 0.0054, 0.0018, +0.0022),  # 2: scapha trough
        (0.60, 0.0060, 0.0028, +0.0014),  # 3: antihelix + tragus
        (0.30, 0.0018, 0.0006, +0.0004),  # 4: concha bowl floor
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
                out_x += 0.0018
            if lobe_w > 0.05:
                out_x *= (1.0 - 0.40 * lobe_w)
            base_x = 0.78 * socket12[k].co.x + 0.22 * cx
            ring_pts.append(Vector((
                base_x + side * out_x,
                cy + dy * sc + back_sweep * back_w,
                cz + dz * sc,
            )))
        # Cyclic perimeter fairing removes any socket-corner peak -> silky round human ear helix!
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
    """Build the upgraded 32-column all-quad pretty natural head onto Body's 32-vert neck ring."""
    me = body_obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()

    N_HEAD = 32
    assert len(neck_ring_indices) == N_HEAD, f"Expected 32 neck verts, got {len(neck_ring_indices)}"
    neck_ring = [bm.verts[idx] for idx in neck_ring_indices]

    # --- 1. Build 22 head shell rings (r=1..22) above neck ring (r=0) ---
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

    # Feature cutouts on the 32×23 head grid (ZERO overlap, 100% pure quads!):
    # 1. Mouth cutout: cols {28..31, 0..3} (8 cols) × rows {4, 5, 6, 7} (4 rows -> 24-vert loop!)
    mouth_cols = {28, 29, 30, 31, 0, 1, 2, 3}
    mouth_rows = {4, 5, 6, 7}
    # 2. Left & Right Eye cutouts: cols {2..6} & {25..29} (5 cols) × rows {11..15} (5 rows -> 20-vert loop!)
    leye_cols = {2, 3, 4, 5, 6}
    reye_cols = {25, 26, 27, 28, 29}
    eye_rows = {11, 12, 13, 14, 15}
    # 3. Left & Right Ear cutouts: cols {9, 10} & {21, 22} (2 cols) × rows {9..12} (4 rows -> 12-vert loop!)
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

    # --- 2. Close the 32-vert Crown Ring (r=22) with a Smooth Full 8×8 Pure-Quad Cranial Dome! ---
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

    # --- 3. Build 20-Vert Deeply-Set Natural Almond Eyelids + Real 1.3 mm Waterline Rim! ---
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
        for r_idx, rid in enumerate(ring_ids):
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
                # Anchor lashes 100% FLUSH on the lower edge of the upper eyelid margin (ZERO floating pale gap!)
                lash_loops[side] = [
                    new_e[k].co.lerp(lash_outer_pts[k], 0.15) for k in range(20)
                ]
            prev_e = new_e

        # Close eye socket behind eyeball with 9 pure quads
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

    # --- 4. Build 24-Vert Concentric Sculpted Natural Lips + Real Oral Cavity Pocket! ---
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
            # Allow outer corner vermilion (idx 6, 18) to blend gently into soft cheek pads (zero corner pinch!)
            if r_id != "outer" and not (r_id == "vermilion" and idx in (6, 18)):
                protected_verts.add(v_new)
        mouth_ring_bm[r_id] = list(new_m)
        bridge_rings(bm, new_m, prev_m, closed=True)
        prev_m = new_m

    for i_q in range(11):
        safe_face(bm, (prev_m[i_q], prev_m[i_q + 1], prev_m[22 - i_q], prev_m[23 - i_q]))

    # --- 5. Build Sculpted Organic 3D Ears onto Left & Right 12-Vert Sockets! ---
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

    # Smooth ear + ear socket gently together so top of helix is silky round (ZERO elf-point pull-away!)
    taubin_smooth_bm(bm, iterations=4, lam=0.34, mu=-0.35,
                     mask_fn=lambda v: 0.65 if v in ear_all else (0.35 if v in ear_sockets else 0.0),
                     pin_boundary=True)

    # --- 6. Silky Volume-Preserving Taubin Fairing across Cheeks, Jaw, Nose & Forehead! ---
    def head_smooth_weight(v):
        if v.co.z < 1.448:
            return 0.0
        if v in protected_verts or v in ear_all or v in ear_sockets:
            return 0.0
        if abs(v.co.x) < 0.015 and 1.532 < v.co.z < 1.564 and v.co.y < -0.070:
            return 0.25
        return 0.78

    taubin_smooth_bm(bm, iterations=8, lam=0.38, mu=-0.39, mask_fn=head_smooth_weight, pin_boundary=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.index_update()

    # Export exact vertex-index maps for surgical facial variant morph targets!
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
# SEPARATE FACIAL FEATURES (EYES, NATURAL LASHES, BROWS, TEETH, TONGUE)
# =====================================================================
def build_eyeball(name, center, radius=None):
    """Build a smooth UV-mapped 26.0 mm eyeball facing -Y with subtle corneal dome bulge (~320 tris)."""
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

    # Planar front-projected UV map: realistic ~10.6 mm iris (~44% of 24.2 mm eye slot -> clean bright sclera!)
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
    """Build a soft, flush, feathery bare-face eyelash fringe anchored right on the eyelid rim with continuous UVs."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for side in (+1.0, -1.0):
        pts = lash_loops[side]  # 20-vert true inner eyelid margin loop: 0=inner -> 10=outer!
        up_pts = pts[0:11]
        ts = [j / 10.0 for j in range(11)]
        row_root, row_mid, row_tip = [], [], []
        for j, (p, t) in enumerate(zip(up_pts, ts)):
            env = math.sin(math.pi * (t ** 0.72)) ** 0.78
            l_len = 0.0008 + 0.0028 * env + 0.0007 * smoothstep(0.48, 0.88, t) * (1.0 - smoothstep(0.92, 1.0, t))
            fwd_dir = Vector((side * (0.24 * t - 0.04), -0.96, 0.02 + 0.14 * t)).normalized()
            tip_dir = Vector((side * (0.34 * t - 0.04), -0.80, 0.40 + 0.26 * t)).normalized()
            # Tuck root cleanly flush inside bottom of upper eyelid margin (ZERO visible pale gap!)
            p_root = p + Vector((0.0, +0.0007, -0.00042))
            p_mid  = p + fwd_dir * (l_len * 0.48) + Vector((0.0, 0.0, -0.00022))
            p_tip  = p + tip_dir * l_len + Vector((0.0, 0.0, +0.00045 * env))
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
    """Build soft, gracefully arched, naturally tapered feminine 3D eyebrows with continuous UVs for feathered hair shading."""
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
    bz_base = H["brow_z"] - 0.0014

    def snap_skin(x_t, z_t, offset):
        ang = math.atan2(abs(x_t), 0.078)
        ray_d = Vector((math.copysign(math.sin(ang), x_t), -math.cos(ang), 0.0)).normalized()
        origin = Vector((0.0, 0.004, z_t))
        loc, nor, _, _ = bvh.ray_cast(origin + ray_d * 0.22, -ray_d, 0.28)
        if loc is not None:
            if nor.dot(ray_d) < 0.0:
                nor = -nor
            return loc + nor.normalized() * offset
        loc, nor, _, _ = bvh.find_nearest(Vector((x_t, -0.078, z_t)))
        if loc is not None:
            return loc + nor.normalized() * offset
        return Vector((x_t, -0.078, z_t))

    for side in (+1.0, -1.0):
        raw_rows = [[], [], []]
        ts = [j / float(n_u - 1) for j in range(n_u)]
        for j, t in enumerate(ts):
            # Graceful feminine brow span aligned to Rule-of-Fifths eyes: 12.8 mm inner -> 49.8 mm delicate outer tail!
            x = side * (0.0128 + 0.0370 * t)
            # Soft, classic pretty feminine arch peaking gently at ~64% across brow
            z_center = bz_base + 0.0034 * math.sin(math.pi * (t ** 0.74)) - 0.0012 * smoothstep(0.68, 1.0, t)
            # Softly lush natural brow profile (reads warmly at portrait distance while feathered softly at edges!)
            half_h = pchip([0.0, 0.16, 0.48, 0.80, 1.0], [0.00105, 0.00245, 0.00225, 0.00125, 0.00030], t)
            end_env = math.sin(math.pi * max(0.04, min(0.96, t))) ** 0.45
            off_edge = 0.00052 + 0.00022 * end_env
            off_mid  = 0.00072 + 0.00080 * end_env
            raw_rows[0].append(snap_skin(x, z_center - half_h, off_edge))
            raw_rows[1].append(snap_skin(x, z_center,          off_mid))
            raw_rows[2].append(snap_skin(x, z_center + half_h, off_edge))

        # Smooth 1D fairing along brow length + strict outward skin clearance guarantee (zero Blink poke-through!)
        rows = [[], [], []]
        for r_i, min_base in ((0, 0.00052), (1, 0.00090), (2, 0.00052)):
            pts = raw_rows[r_i]
            for _ in range(2):
                sm = [pts[0]]
                for j in range(1, n_u - 1):
                    sm.append(pts[j].lerp((pts[j - 1] + pts[j + 1]) * 0.5, 0.35))
                sm.append(pts[-1])
                pts = sm
            for j, p in enumerate(pts):
                loc, nor, _, _ = bvh.find_nearest(p)
                if loc is not None:
                    nn = nor.normalized()
                    if (p - loc).dot(nn) < min_base:
                        p = loc + nn * min_base
                rows[r_i].append(bm.verts.new(p))

        # Build faces with continuous structured UV (u = t from inner head to outer tail, v = 0 bottom -> 1 top!)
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
        rx = 0.0195 if is_upper else 0.0182
        ry = 0.0210 if is_upper else 0.0190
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
    brows = build_eyebrows(body_obj, "Eyebrows")
    mouth_parts = build_teeth_and_tongue()
    return dict(
        eye_l=eye_l, eye_r=eye_r, lashes=lashes, brows=brows,
        teeth_upper=mouth_parts["Teeth_Upper"],
        teeth_lower=mouth_parts["Teeth_Lower"],
        tongue=mouth_parts["Tongue"],
        info=info,
    )
