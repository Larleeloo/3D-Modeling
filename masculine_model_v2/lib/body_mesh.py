"""Pure all-quad seamless anatomical masculine body mesh (torso, sculpted pectorals,
athletic legs, 5-toe feet, muscular arms, 5-finger hands, sturdy neck) built from
scratch in Blender bmesh.

Topological guarantees:
  - 100% pure quads (0 triangles, 0 N-gons)
  - 100% manifold (0 non-manifold edges)
  - Exact mirror symmetry across X = 0
  - Only ONE open boundary: the 32-vertex upper neck ring at Z = 1.530 m,
    ready for vertex-exact stitching to head_mesh.py.
"""

import math
import bpy
import bmesh
from mathutils import Vector

from . import proportions as P
from .math_utils import (
    smoothstep, gauss, superellipse_pt,
    safe_face, bridge_rings, cap_6gon_quads,
    expand_1_to_3_quads, reduce_3_to_1_quads, taubin_smooth_bm, mesh_stats,
)


# =====================================================================
# ANATOMICAL MASCULINE TORSO SURFACE EVALUATOR
# =====================================================================
def torso_point(z, theta):
    """Return 3D point on the sculpted athletic masculine torso core (before pectoral plate sculpt)."""
    ax = abs(math.sin(theta))
    front_c = max(0.0, math.cos(theta))       # 1 at front midline (-Y)
    back_c = max(0.0, -math.cos(theta))       # 1 at back midline (+Y)
    ang_back = abs(((theta - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
    ang_front = abs(((theta + math.pi) % (2.0 * math.pi)) - math.pi)

    # Gentle anatomical diagonal pelvic/groin slant so profile & glutes evaluate cleanly at z_eff
    z_eff = z
    if z < 0.948:
        w_pelv = 1.0 - smoothstep(0.854, 0.948, z)
        lat_lift = 0.036 * (ax ** 1.35)
        pub_dip = -0.009 * (front_c ** 2.0)
        z_eff = z + w_pelv * (lat_lift + pub_dip)

    hw, f, b, cy, exp = P.sample_torso(z_eff)
    x, y_local = superellipse_pt(theta, hw, f, b, exp)

    # 1. Athletic Back: deep spinal furrow, strong erector spinae, V-taper lats, scapulae, upper traps
    spine_z = smoothstep(0.97, 1.05, z_eff) * (1.0 - smoothstep(1.39, 1.47, z_eff))
    spine_groove = -0.0145 * spine_z * gauss(ang_back, 0.0, 0.14)
    erector = +0.0095 * spine_z * gauss(abs(ang_back - 0.34), 0.0, 0.20)
    scapula = +0.0105 * gauss(z_eff, 1.356, 0.050) * gauss(abs(ang_back - 0.50), 0.0, 0.24)
    lat_flare = +0.0090 * gauss(z_eff, 1.315, 0.062) * gauss(abs(ang_back - 1.15), 0.0, 0.32)
    trap_back = +0.0070 * gauss(z_eff, 1.430, 0.038) * gauss(ang_back, 0.0, 0.42)
    sacral_dimp = -0.0036 * gauss(z_eff, 1.022, 0.015) * gauss(abs(ang_back - 0.34), 0.0, 0.11)

    # 2. Compact Athletic Masculine Glutes (firm, muscular, never overly wide!)
    glute_z = gauss(z_eff, 0.928, 0.056) * smoothstep(0.838, 0.880, z_eff)
    glute_cheeks = +0.023 * glute_z * gauss(abs(ang_back - 0.48), 0.0, 0.38)
    glute_cleft = -0.030 * smoothstep(0.848, 0.888, z_eff) * (1.0 - smoothstep(0.985, 1.045, z_eff)) * gauss(ang_back, 0.0, 0.13)
    # Slight lateral trochanteric dimple typical of lean athletic male hips
    hip_dimple = -0.0035 * gauss(z_eff, 0.935, 0.042) * gauss(ax, 1.0, 0.24)

    # 3. Athletic Abdomen: sculpted rectus abdominis hints, linea alba, obliques, Apollo's belt (iliac V)!
    linea_alba = -0.0046 * smoothstep(1.04, 1.09, z_eff) * (1.0 - smoothstep(1.25, 1.30, z_eff)) * gauss(ang_front, 0.0, 0.10)
    # Subtle 3-tier athletic rectus abdominis fullness flanking linea alba
    ab_col = gauss(abs(ang_front - 0.24), 0.0, 0.15)
    ab_pads = (
        0.0042 * gauss(z_eff, 1.212, 0.022)
        + 0.0044 * gauss(z_eff, 1.158, 0.022)
        + 0.0038 * gauss(z_eff, 1.096, 0.026)
    ) * ab_col
    oblique_pad = +0.0052 * gauss(z_eff, 1.068, 0.045) * gauss(abs(ang_front - 0.86), 0.0, 0.28)
    navel = -0.0092 * gauss(z_eff, 1.118, 0.011) * gauss(ang_front, 0.0, 0.075)
    # Modest, smooth anatomical masculine pubic/pelvic mound
    pubis = +0.0110 * gauss(z_eff, 0.886, 0.036) * gauss(ang_front, 0.0, 0.26)
    # Crisp athletic iliac V-line (inguinal ligament furrow)
    ing_z = 0.862 + 0.135 * smoothstep(0.20, 1.02, ang_front)
    inguinal = -0.0044 * gauss(z_eff, ing_z, 0.015) * smoothstep(0.18, 0.36, ang_front) * (1.0 - smoothstep(0.92, 1.18, ang_front)) * front_c

    # 4. Sternum cleft, prominent masculine clavicles, SCM neck V & subtle Adam's apple!
    sternum_dip = -0.0085 * gauss(z_eff, 1.335, 0.056) * gauss(ang_front, 0.0, 0.12)
    sternal_notch = -0.0085 * gauss(z_eff, 1.442, 0.014) * gauss(ang_front, 0.0, 0.14)
    clav_z_target = 1.440 + 0.015 * smoothstep(0.018, 0.160, abs(x))
    clavicle = (+0.0076 * gauss(z_eff, clav_z_target, 0.010)
                * smoothstep(0.015, 0.034, abs(x)) * (1.0 - smoothstep(0.148, 0.180, abs(x)))
                * smoothstep(0.2, 0.6, front_c))
    supraclav = (-0.0058 * gauss(z_eff, clav_z_target + 0.017, 0.011)
                 * smoothstep(0.030, 0.064, abs(x)) * (1.0 - smoothstep(0.122, 0.155, abs(x)))
                 * smoothstep(0.15, 0.55, front_c))
    scm_angle = 0.24 + 0.62 * smoothstep(1.454, 1.530, z_eff)
    scm = +0.0045 * smoothstep(1.450, 1.472, z_eff) * (1.0 - smoothstep(1.522, 1.536, z_eff)) * gauss(abs(ang_front - scm_angle), 0.0, 0.18)
    adams_apple = +0.0032 * gauss(z_eff, 1.514, 0.0085) * gauss(ang_front, 0.0, 0.15)

    dy_back = spine_groove + erector + scapula + trap_back + sacral_dimp + glute_cheeks + glute_cleft
    dy_front = -(linea_alba + ab_pads + navel + pubis + inguinal + sternum_dip + sternal_notch + clavicle + supraclav + scm + adams_apple)

    y = y_local + cy + dy_back * smoothstep(0.0, 0.35, back_c) + dy_front * smoothstep(0.0, 0.35, front_c)
    dx_lat = lat_flare + oblique_pad + hip_dimple
    x = x + math.copysign(dx_lat, x) if abs(x) > 1e-6 else 0.0

    return Vector((x, y, z_eff))


def pectoral_displacement(co):
    """Sculpted athletic masculine pectoral plates (squared-off lower border, smooth clavicular head)."""
    ax = abs(co.x)
    if co.y > 0.025 or co.z < 1.245 or co.z > 1.440 or ax < 0.004 or ax > 0.205:
        return Vector((0.0, 0.0, 0.0))

    sx = 1.0 if co.x >= 0.0 else -1.0
    front_w = smoothstep(0.020, -0.048, co.y)

    # Anatomical pec plate tilts gently upward toward anterior deltoid/armpit laterally
    z_lift_lat = 0.024 * smoothstep(0.090, 0.185, ax)
    dx = ax - P.PEC_X
    dz = (co.z - z_lift_lat) - P.PEC_Z

    rx = P.PEC_RX_IN if dx < 0.0 else P.PEC_RX_OUT
    rz = P.PEC_RZ_DOWN if dz < 0.0 else P.PEC_RZ_UP

    # Superelliptical (squared-athletic) pectoral footprint (power 2.65 -> crisp squared lower pec corners!)
    u = abs(dx / rx)
    v = abs(dz / rz)
    r_p = (u ** 2.65 + v ** 2.65) ** (2.0 / 2.65)

    if r_p >= 1.0:
        # Subtle infrapectoral furrow right under the squared lower pectoral edge for clean athletic shadow!
        if dz < -0.015 and 1.0 <= r_p < 1.32:
            fold = math.sin(math.pi * (r_p - 1.0) / 0.32) * smoothstep(-0.20, -0.78, dz / rz) * smoothstep(0.012, 0.040, ax) * front_w
            return Vector((0.0, +0.0022 * fold, 0.0))
        return Vector((0.0, 0.0, 0.0))

    t = 1.0 - r_p
    if dz >= 0.0:
        # Smooth muscular clavicular slope ascending seamlessly toward collarbones
        prof = (t ** 1.15)
    else:
        # Crisp, fuller squared-off lower pectoral shelf
        prof = (t ** 0.62)

    sternum_cleft = smoothstep(0.006, 0.028, ax)
    amp = P.PEC_PROJECTION * prof * sternum_cleft * front_w

    dy = -amp
    # Slight outward lateral flow wrapping cleanly into anterior deltoid
    dx_splay = sx * 0.06 * amp * smoothstep(0.0, 0.85, dx / P.PEC_RX_OUT)

    # Discreet anatomical male areola & small nipple relief on bare mesh
    r_nip = math.hypot((ax - P.NIPPLE_X) / 0.0115, (co.z - P.NIPPLE_Z) / 0.0105)
    if r_nip < 1.0:
        dy -= 0.0012 * (1.0 - r_nip * r_nip) ** 1.6 * front_w
    r_tip = math.hypot((ax - P.NIPPLE_X) / 0.0038, (co.z - P.NIPPLE_Z) / 0.0038)
    if r_tip < 1.0:
        dy -= 0.0016 * (1.0 - r_tip * r_tip) ** 1.5 * front_w

    return Vector((dx_splay, dy, 0.0))


# =====================================================================
# ATHLETIC LEG & 5-TOE FOOT BUILDER (20-vert leg -> 16-vert ankle -> 5 toes)
# =====================================================================
def leg_ring_point(z, k, n_seg=20, side=1.0, theta_override=None):
    """Evaluate point k in [0..n_seg-1] on a sculpted athletic masculine leg cross-section at height z."""
    cx, cy, rx_in, rx_out, ry_f, ry_b, exp = P.sample_leg(z)
    theta = (2.0 * math.pi * k / n_seg) if theta_override is None else theta_override
    sx = math.sin(theta)       # +1 outer (+X on left), -1 inner (-X on left)
    cy_dir = -math.cos(theta)  # -1 front (-Y), +1 back (+Y)

    rx = rx_out if sx >= 0.0 else rx_in
    ry = ry_f if cy_dir < 0.0 else ry_b
    p = 2.0 / exp
    lx = math.copysign(abs(sx) ** p, sx) * rx
    ly = math.copysign(abs(cy_dir) ** p, cy_dir) * ry

    # Muscular athletic masculine leg sculpting:
    # 1. Vastus lateralis outer quad sweep (z=0.62..0.82)
    lat_quad = 0.0055 * gauss(z, 0.725, 0.078) * max(0.0, sx) ** 1.3
    # 2. Rectus femoris anterior thigh fullness (z=0.60..0.78)
    quad_arch = 0.0072 * gauss(z, 0.705, 0.078) * max(0.0, -cy_dir) ** 1.4 * gauss(sx, 0.08, 0.55)
    # 3. Inner upper adductor strength
    add_full = 0.0042 * gauss(z, 0.790, 0.052) * max(0.0, -sx) ** 1.2
    # 4. Crisp infragluteal / hamstring contour
    ham_tuck = -0.0038 * gauss(z, 0.822, 0.036) * max(0.0, cy_dir) ** 1.4
    ham_belly = +0.0045 * gauss(z, 0.690, 0.072) * max(0.0, cy_dir) ** 1.3 * gauss(sx, 0.0, 0.60)
    # 5. Crisp athletic patella (kneecap) at z=0.520
    patella = 0.0080 * gauss(z, 0.520, 0.018) * gauss(sx, 0.0, 0.35) * max(0.0, -cy_dir)
    # 6. Popliteal hollow behind knee (z=0.512)
    popliteal = -0.0082 * gauss(z, 0.512, 0.023) * gauss(sx, 0.0, 0.45) * max(0.0, cy_dir)
    # 7. Prominent vastus medialis teardrop above inner knee (z=0.582)
    vm = 0.0072 * gauss(z, 0.582, 0.036) * gauss(sx, -0.52, 0.36) * smoothstep(-0.2, 0.6, -cy_dir)
    # 8. Muscular dual-head gastrocnemius calf (medial slightly lower z=0.358, lateral higher z=0.392)
    gastroc_in = 0.0092 * gauss(z, 0.358, 0.048) * gauss(sx, -0.45, 0.40) * max(0.0, cy_dir)
    gastroc_out = 0.0078 * gauss(z, 0.392, 0.048) * gauss(sx, +0.45, 0.40) * max(0.0, cy_dir)
    # 9. Crisp anterior tibia shin ridge (z=0.14..0.46)
    shin = 0.0034 * smoothstep(0.13, 0.19, z) * (1.0 - smoothstep(0.43, 0.48, z)) * gauss(sx, -0.10, 0.22) * max(0.0, -cy_dir)
    # 10. Crisp Achilles tendon pinch above heel (z=0.10..0.24)
    achilles_pinch = -0.0062 * gauss(z, 0.142, 0.046) * gauss(abs(sx) - 0.55, 0.0, 0.25) * max(0.0, cy_dir)
    # 11. Sturdy ankle malleoli (medial z=0.105, lateral z=0.093)
    mal_in = 0.0050 * gauss(z, 0.105, 0.012) * max(0.0, -sx) * gauss(cy_dir, 0.05, 0.45)
    mal_out = 0.0050 * gauss(z, 0.093, 0.012) * max(0.0, sx) * gauss(cy_dir, 0.15, 0.45)

    ly = ly - (quad_arch + patella + shin + vm * 0.5) + (ham_tuck + ham_belly + popliteal + gastroc_in + gastroc_out + achilles_pinch)
    lx = lx + (lat_quad - add_full) + (mal_out - mal_in) + (gastroc_out * 0.26 - gastroc_in * 0.26) - vm * 0.36

    return Vector((side * (cx + lx), cy + ly, z))


def build_foot(bm, ankle_ring, side=1.0):
    """Turn a 16-vert ankle ring forward into a sturdy sculpted 5-toe masculine foot (100% pure quads)."""
    cx_foot = 0.075
    toe_out = math.radians(4.5)

    def foot_pt(lx, ly, z):
        dy = ly - 0.032
        rx = lx * math.cos(toe_out) - dy * math.sin(toe_out)
        ry = lx * math.sin(toe_out) + dy * math.cos(toe_out) + 0.032
        return Vector((side * (cx_foot + rx), ry, max(0.0, z)))

    order_16 = [12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    prev_ring = [ankle_ring[k] for k in order_16]

    foot_stations = [
        # (y_d, z_d, y_p, z_p, w_in, w_out, arch_lift, dome_h, heel_round)
        (-0.006, 0.079, +0.074, 0.057, 0.034, 0.035, 0.000, 0.012, 0.011),  # 0: lower ankle / Achilles curve
        (-0.018, 0.068, +0.088, 0.029, 0.035, 0.036, 0.000, 0.014, 0.014),  # 1: upper heel curve
        (-0.036, 0.058, +0.090, 0.006, 0.034, 0.037, 0.002, 0.015, 0.013),  # 2: heel pad / high instep
        (-0.058, 0.048, +0.050, 0.000, 0.032, 0.039, 0.007, 0.014, 0.003),  # 3: rear arch / mid instep
        (-0.078, 0.040, -0.002, 0.000, 0.032, 0.041, 0.011, 0.013, 0.000),  # 4: medial plantar arch peak
        (-0.096, 0.032, -0.056, 0.000, 0.038, 0.044, 0.005, 0.011, 0.000),  # 5: anterior arch / metatarsal
        (-0.105, 0.027, -0.098, 0.000, 0.043, 0.046, 0.000, 0.009, 0.000),  # 6: broad masculine ball of foot
    ]

    def make_foot_ring16(st):
        y_d, z_d, y_p, z_p, w_in, w_out, arch_lift, dome_h, heel_r = st
        verts = []
        for j in range(8):
            u = -1.0 + 2.0 * j / 7.0
            lx = u * (w_out if u >= 0 else w_in)
            arch_d = math.cos(u * math.pi * 0.5)
            z = z_d + dome_h * (arch_d ** 0.85) - 0.004 * max(0.0, u)
            y = y_d + 0.009 * (u * u) + 0.015 * smoothstep(0.25, 1.0, u)
            if j == 0 or j == 7:
                z = 0.55 * z + 0.45 * (z_p + (arch_lift if j == 0 else 0.0))
                y = 0.65 * y + 0.35 * y_p
            verts.append(bm.verts.new(foot_pt(lx, y, z)))
        for j in range(8):
            u = +1.0 - 2.0 * j / 7.0
            lx = u * (w_out if u >= 0 else w_in)
            med_w = smoothstep(0.35, -0.85, u)
            z = z_p + arch_lift * med_w
            y = y_p + heel_r * math.cos(u * math.pi * 0.5) + 0.013 * smoothstep(0.25, 1.0, u) * (1.0 if heel_r == 0 else 0.0)
            if j == 0 or j == 7:
                z += 0.0065
                lx *= 0.96
            else:
                z += 0.0015 * (u * u)
            verts.append(bm.verts.new(foot_pt(lx, y, z)))
        return verts

    for st in foot_stations:
        r16 = make_foot_ring16(st)
        if side > 0:
            bridge_rings(bm, prev_ring, r16, closed=True)
        else:
            bridge_rings(bm, r16, prev_ring, closed=True)
        prev_ring = r16

    y_ball = -0.118
    w_in_b, w_out_b = 0.045, 0.047
    u_dorsal = [-1.00, -0.82, -0.63, -0.44, -0.36, -0.21, -0.06, +0.02,
                +0.16, +0.30, +0.38, +0.51, +0.64, +0.72, +0.86, +0.97]

    def toe_root_y(u):
        return y_ball + 0.018 * smoothstep(-0.25, 1.00, u) ** 1.35 + 0.003 * smoothstep(-0.25, -1.00, u)

    d_toe = []
    for j, u in enumerate(u_dorsal):
        lx = u * (w_out_b if u >= 0 else w_in_b)
        ry = toe_root_y(u)
        z = 0.024 - 0.006 * smoothstep(-0.8, 1.0, u)
        if j == 0 or j == 15:
            z *= 0.65
        d_toe.append(bm.verts.new(foot_pt(lx, ry, z)))

    p_toe = []
    for j, u in enumerate(reversed(u_dorsal)):
        lx = u * (w_out_b if u >= 0 else w_in_b)
        ry = toe_root_y(u) + 0.004
        z = 0.0015 if (0 < j < 15) else 0.0055
        p_toe.append(bm.verts.new(foot_pt(lx, ry, z)))

    def bridge_expand_7_to_15(old8, new16, flip=False):
        mapping = [
            (0, 0, 3), (1, 3, 4), (2, 4, 7), (3, 7, 8),
            (4, 8, 11), (5, 11, 12), (6, 12, 15),
        ]
        for e, n0, n1 in mapping:
            v0, v1 = old8[e], old8[e + 1]
            if n1 - n0 == 3:
                u0, u1, u2, u3 = new16[n0], new16[n0 + 1], new16[n0 + 2], new16[n0 + 3]
                if not flip:
                    expand_1_to_3_quads(bm, v0, v1, u0, u1, u2, u3)
                else:
                    expand_1_to_3_quads(bm, v1, v0, u3, u2, u1, u0)
            else:
                u0, u1 = new16[n0], new16[n1]
                if not flip:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (v1, v0, u0, u1))

    flip_side = (side < 0)
    bridge_expand_7_to_15(prev_ring[0:8], d_toe, flip=flip_side)
    bridge_expand_7_to_15(prev_ring[8:16], p_toe, flip=flip_side)
    if not flip_side:
        safe_face(bm, (prev_ring[7], prev_ring[8], p_toe[0], d_toe[15]))
        safe_face(bm, (prev_ring[15], prev_ring[0], d_toe[0], p_toe[15]))
    else:
        safe_face(bm, (prev_ring[8], prev_ring[7], d_toe[15], p_toe[0]))
        safe_face(bm, (prev_ring[0], prev_ring[15], p_toe[15], d_toe[0]))

    pm = list(reversed(p_toe))
    for w_idx in (3, 6, 9, 12):
        if not flip_side:
            safe_face(bm, (d_toe[w_idx], d_toe[w_idx + 1], pm[w_idx + 1], pm[w_idx]))
        else:
            safe_face(bm, (d_toe[w_idx + 1], d_toe[w_idx], pm[w_idx], pm[w_idx + 1]))

    toe_specs = [
        (0,  3, 0.049, 1.00, 0.022, +0.002),  # Big toe (8-vert)
        (4,  6, 0.044, 0.92, 0.019, +0.001),  # 2nd toe
        (7,  9, 0.039, 0.90, 0.018,  0.000),  # 3rd toe
        (10, 12, 0.032, 0.88, 0.016, -0.001), # 4th toe
        (13, 15, 0.025, 0.84, 0.015, -0.003), # Pinky toe
    ]

    for i0, i1, tlen, wsc, z_pk, x_curve in toe_specs:
        root_ring = [d_toe[k] for k in range(i0, i1 + 1)] + [pm[k] for k in range(i1, i0 - 1, -1)]
        n_t = len(root_ring)
        c0 = sum((v.co for v in root_ring), Vector((0, 0, 0))) / n_t
        prev_t = root_ring
        fwd = foot_pt(0.0, -1.0, 0.0) - foot_pt(0.0, 0.0, 0.0)
        fwd.z = 0.0
        fwd.normalize()
        lat = Vector((side * math.cos(toe_out), side * math.sin(toe_out), 0.0))

        for step, (frac, rad_sc, z_drop) in enumerate([(0.36, 0.86, 0.001), (0.72, 0.82, 0.002), (0.94, 0.72, 0.003)]):
            new_t = []
            for idx_v, v_root in enumerate(root_ring):
                rel = v_root.co - c0
                is_top = idx_v < (i1 - i0 + 1)
                rz = rel.z * (0.88 if (step == 2 and is_top) else rad_sc)
                p_new = c0 + Vector((rel.x * rad_sc, rel.y * rad_sc, rz)) + fwd * (tlen * frac) + lat * (x_curve * frac)
                if not is_top:
                    p_new.z = max(0.001, p_new.z - z_drop * 0.5)
                else:
                    p_new.z = max(0.0055, p_new.z - z_drop)
                new_t.append(bm.verts.new(p_new))
            if not flip_side:
                bridge_rings(bm, prev_t, new_t, closed=True)
            else:
                bridge_rings(bm, new_t, prev_t, closed=True)
            prev_t = new_t

        tip_off = fwd * (tlen * 0.12) + Vector((0, 0, -0.0015))
        if n_t == 6:
            cap_6gon_quads(bm, prev_t, tip_offset=tip_off, flip=flip_side)
        else:
            v = list(reversed(prev_t)) if flip_side else list(prev_t)
            ctr = sum((p.co for p in v), Vector((0, 0, 0))) / 8.0 + tip_off
            inn = [bm.verts.new(p.co.lerp(ctr, 0.55) + tip_off * 0.45) for p in v]
            bridge_rings(bm, v, inn, closed=True)
            safe_face(bm, (inn[0], inn[1], inn[6], inn[7]))
            safe_face(bm, (inn[1], inn[2], inn[5], inn[6]))
            safe_face(bm, (inn[2], inn[3], inn[4], inn[5]))


# =====================================================================
# MUSCULAR ARM & 5-FINGER HAND BUILDER (16-vert arm -> 12-vert wrist -> 5 fingers)
# =====================================================================
def arm_ring_point(x, k, n_seg=12, side=1.0):
    """Evaluate point k on an athletic masculine arm cross-section at horizontal distance x (T-pose)."""
    cy, cz, ry_f, ry_b, rz_u, rz_d, exp = P.sample_arm(x)
    phi = (k + 0.5) * (2.0 * math.pi / n_seg)
    dy_dir = -math.cos(phi)  # -1 front (-Y), +1 back (+Y)
    dz_dir = math.sin(phi)   # +1 top (+Z), -1 bottom (-Z)

    ry = ry_f if dy_dir < 0.0 else ry_b
    rz = rz_u if dz_dir >= 0.0 else rz_d
    p = 2.0 / exp
    ly = math.copysign(abs(dy_dir) ** p, dy_dir) * ry
    lz = math.copysign(abs(dz_dir) ** p, dz_dir) * rz

    # Sculpted masculine arm musculature:
    # 1. Smooth rounded deltoid cap blending seamlessly from shoulder top (x=0.200..0.265)
    deltoid = 0.0040 * gauss(x, 0.218, 0.030) * max(0.0, dz_dir)
    # 2. Defined biceps peak (anterior-top mid upper arm x=0.330)
    biceps = 0.0062 * gauss(x, 0.330, 0.042) * max(0.0, -dy_dir) * smoothstep(-0.3, 0.5, dz_dir)
    # 3. Sculpted triceps contour (posterior-bottom upper arm x=0.315)
    triceps = 0.0065 * gauss(x, 0.315, 0.046) * max(0.0, dy_dir) * smoothstep(0.3, -0.5, dz_dir)
    # 4. Crisp elbow olecranon (x=0.418)
    olecranon = 0.0048 * gauss(x, 0.418, 0.015) * max(0.0, dy_dir) ** 2
    # 5. Muscular brachioradialis ridge (front-top proximal forearm x=0.478)
    brachio = 0.0058 * gauss(x, 0.478, 0.044) * max(0.0, -dy_dir) * max(0.0, dz_dir)
    # 6. Forearm extensor bulk
    extensor = 0.0036 * gauss(x, 0.485, 0.046) * max(0.0, dy_dir) * max(0.0, dz_dir)
    # 7. Crisp ulnar styloid bump at back-top of wrist (x=0.622)
    styloid = 0.0026 * gauss(x, 0.622, 0.011) * max(0.0, dy_dir) * max(0.0, dz_dir)

    lz += deltoid + biceps * 0.45 - triceps * 0.45 + brachio * 0.55 + extensor * 0.45 + styloid * 0.5
    ly += -biceps * 0.85 + triceps * 0.75 + olecranon - brachio * 0.65 + extensor * 0.50 + styloid * 0.5

    return Vector((side * x, cy + ly, cz + lz))


def build_hand(bm, wrist_ring, side=1.0):
    """Build a strong, detailed masculine 5-finger hand from a 12-vert wrist ring (100% pure quads)."""
    flip_side = (side < 0)
    wx = 0.626
    wy = 0.006
    wz = 1.404

    def hpt(dx, dy, dz):
        return Vector((side * (wx + dx), wy + dy, wz + dz))

    def make_palm12(dx, half_y_rad, half_y_uln, z_dors, z_palm, thenar=0.0, arch_z=0.0035):
        verts = []
        for j in range(6):
            u = -1.0 + 2.0 * j / 5.0
            dy = u * (half_y_uln if u >= 0 else half_y_rad)
            dz = z_dors + arch_z * math.cos(u * math.pi * 0.5)
            if j == 0 or j == 5:
                dz *= 0.60
            verts.append(bm.verts.new(hpt(dx, dy, dz)))
        for j in range(6):
            u = +1.0 - 2.0 * j / 5.0
            dy = u * (half_y_uln if u >= 0 else half_y_rad)
            pad_thenar = thenar * gauss(u, -0.65, 0.35)
            pad_hypo = 0.0040 * gauss(u, +0.65, 0.32)
            palm_hollow = -0.0030 * gauss(u, 0.0, 0.35)
            dz = -z_palm - pad_thenar - pad_hypo - palm_hollow
            if j == 0 or j == 5:
                dz *= 0.60
            verts.append(bm.verts.new(hpt(dx, dy, dz)))
        return verts

    p1 = make_palm12(0.028, half_y_rad=0.038, half_y_uln=0.033, z_dors=0.018, z_palm=0.016, thenar=0.0095)
    p2 = make_palm12(0.058, half_y_rad=0.045, half_y_uln=0.039, z_dors=0.0155, z_palm=0.014, thenar=0.006)

    def bridge_skip_radial(r_a, r_b):
        for i in range(11):
            j = i + 1
            if not flip_side:
                safe_face(bm, (r_a[i], r_a[j], r_b[j], r_b[i]))
            else:
                safe_face(bm, (r_a[j], r_a[i], r_b[i], r_b[j]))

    bridge_skip_radial(wrist_ring, p1)
    bridge_skip_radial(p1, p2)

    u_kn = [-1.00, -0.77, -0.54, -0.44, -0.21, +0.02, +0.12, +0.33, +0.54, +0.63, +0.815, +1.00]
    w_rad_k, w_uln_k = 0.045, 0.040

    def kn_dx(u):
        return 0.090 - 0.009 * smoothstep(-0.20, 1.00, u) ** 1.4 - 0.0035 * smoothstep(-0.20, -1.00, u)

    d_kn = []
    for j, u in enumerate(u_kn):
        dy = u * (w_uln_k if u >= 0 else w_rad_k)
        dx = kn_dx(u)
        kn_bump = 0.0028 if j in (1, 4, 7, 10) else 0.0
        dz = 0.0125 + 0.0030 * math.cos(u * math.pi * 0.5) + kn_bump
        if j == 0 or j == 11:
            dz *= 0.45
        d_kn.append(bm.verts.new(hpt(dx, dy, dz)))

    p_kn = []
    for j, u in enumerate(reversed(u_kn)):
        dy = u * (w_uln_k if u >= 0 else w_rad_k)
        dx = kn_dx(u) - 0.0045
        dz = -0.0112 - 0.0018 * math.cos(u * math.pi * 0.5)
        if j == 0 or j == 11:
            dz *= 0.45
        p_kn.append(bm.verts.new(hpt(dx, dy, dz)))

    def bridge_expand_5_to_11(old6, new12):
        mapping = [(0, 0, 3), (1, 3, 4), (2, 4, 7), (3, 7, 8), (4, 8, 11)]
        for e, n0, n1 in mapping:
            v0, v1 = old6[e], old6[e + 1]
            if n1 - n0 == 3:
                u0, u1, u2, u3 = new12[n0], new12[n0 + 1], new12[n0 + 2], new12[n0 + 3]
                if not flip_side:
                    expand_1_to_3_quads(bm, v0, v1, u0, u1, u2, u3)
                else:
                    expand_1_to_3_quads(bm, v1, v0, u3, u2, u1, u0)
            else:
                u0, u1 = new12[n0], new12[n1]
                if not flip_side:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (v1, v0, u0, u1))

    bridge_expand_5_to_11(p2[0:6], d_kn)
    bridge_expand_5_to_11(p2[6:12], p_kn)
    if not flip_side:
        safe_face(bm, (p2[5], p2[6], p_kn[0], d_kn[11]))
        safe_face(bm, (p2[11], p2[0], d_kn[0], p_kn[11]))
    else:
        safe_face(bm, (p2[6], p2[5], d_kn[11], p_kn[0]))
        safe_face(bm, (p2[0], p2[11], p_kn[11], d_kn[0]))

    pk_rad = list(reversed(p_kn))
    for w_idx in (2, 5, 8):
        if not flip_side:
            safe_face(bm, (d_kn[w_idx], d_kn[w_idx + 1], pk_rad[w_idx + 1], pk_rad[w_idx]))
        else:
            safe_face(bm, (d_kn[w_idx + 1], d_kn[w_idx], pk_rad[w_idx], pk_rad[w_idx + 1]))

    # 4 stronger sculpted masculine fingers (middle fingertip at x = 0.626 + 0.090 + 0.083 = 0.799 m!)
    finger_specs = [
        (0,  2, 0.075, -0.006, 0.010),  # Index
        (3,  5, 0.083, -0.001, 0.012),  # Middle
        (6,  8, 0.076, +0.003, 0.013),  # Ring
        (9, 11, 0.061, +0.008, 0.012),  # Pinky
    ]
    phalanx_steps = [
        (0.24, 0.91, 0.90, 0.06, 0.0000),
        (0.46, 0.88, 0.86, 0.18, 0.0014),  # slightly crisper PIP knuckle
        (0.68, 0.80, 0.78, 0.42, 0.0000),
        (0.80, 0.76, 0.74, 0.62, 0.0009),  # DIP knuckle
        (0.95, 0.67, 0.65, 0.95, 0.0000),
    ]

    for i0, i1, flen, splay_y, drop_z in finger_specs:
        root_f = [d_kn[i0], d_kn[i0 + 1], d_kn[i1], pk_rad[i1], pk_rad[i0 + 1], pk_rad[i0]]
        c0 = sum((v.co for v in root_f), Vector((0, 0, 0))) / 6.0
        prev_f = root_f
        for step_idx, (frac, wsc, tsc, cfrac, kbump) in enumerate(phalanx_steps):
            new_f = []
            for k, vr in enumerate(root_f):
                rel = vr.co - c0
                is_top = k < 3
                nail_flat = 0.85 if (step_idx == 4 and is_top) else 1.0
                p = Vector((
                    c0.x + side * (flen * frac) + rel.x * 0.25,
                    c0.y + rel.y * wsc + splay_y * frac,
                    c0.z + rel.z * tsc * nail_flat - drop_z * cfrac + (kbump if is_top else 0.0),
                ))
                new_f.append(bm.verts.new(p))
            if not flip_side:
                bridge_rings(bm, prev_f, new_f, closed=True)
            else:
                bridge_rings(bm, new_f, prev_f, closed=True)
            prev_f = new_f

        tip_off = Vector((side * flen * 0.075, splay_y * 0.06, -drop_z * 0.12))
        cap_6gon_quads(bm, prev_f, tip_offset=tip_off, flip=flip_side)

    # Sculpted sturdy masculine Thumb from 6-vert radial palm opening
    thumb_root = [wrist_ring[0], p1[0], p2[0], p2[11], p1[11], wrist_ring[11]]
    c_th = sum((v.co for v in thumb_root), Vector((0, 0, 0))) / 6.0
    th_axis = Vector((side * 0.62, -0.74, -0.26)).normalized()
    th_up = Vector((side * 0.18, -0.18, 0.96)).normalized()
    th_lat = th_axis.cross(th_up).normalized()
    th_up = th_lat.cross(th_axis).normalized()
    if (p2[0].co - wrist_ring[0].co).dot(th_lat) < 0:
        th_lat = -th_lat

    th_len = 0.065
    th_steps = [
        (0.18, 0.0145, 0.0128, 0.000),
        (0.42, 0.0114, 0.0106, 0.001),
        (0.64, 0.0102, 0.0096, 0.001),
        (0.80, 0.0095, 0.0088, 0.002),
        (0.95, 0.0084, 0.0072, 0.002),
    ]
    th_uv = [
        (-0.82, +0.62), (0.00, +1.00), (+0.82, +0.62),
        (+0.82, -0.62), (0.00, -1.00), (-0.82, -0.62),
    ]
    prev_th = thumb_root
    for frac, r_lat, r_up, curl in th_steps:
        center = c_th + th_axis * (th_len * frac) - th_up * curl
        new_th = [
            bm.verts.new(center + th_lat * (u * r_lat) + th_up * (v * r_up))
            for u, v in th_uv
        ]
        if not flip_side:
            bridge_rings(bm, new_th, prev_th, closed=True)
        else:
            bridge_rings(bm, prev_th, new_th, closed=True)
        prev_th = new_th

    cap_6gon_quads(bm, prev_th, tip_offset=th_axis * 0.0055, flip=not flip_side)


# =====================================================================
# MAIN SEAMLESS MASCULINE BODY BUILDER
# =====================================================================
def build_body_mesh(name="Body"):
    """Build the complete seamless all-quad masculine body mesh (neck down to toes & fingertips).

    Returns:
      (obj, neck_ring_indices) where neck_ring_indices are the 32 vertex indices of the
      top neck ring at Z = 1.530 m (ordered CCW from front center i=0 -> left -> back -> right).
    """
    bm = bmesh.new()
    N_TORSO = 40

    # --- 1. Build 20 torso rings (r=0..19) of 40 verts each ---
    torso_rings = []
    for r_idx in range(20):
        z = P.TORSO_RING_ZS[r_idx]
        ring = []
        for i in range(N_TORSO):
            theta = 2.0 * math.pi * i / N_TORSO
            co = torso_point(z, theta)
            ring.append(bm.verts.new(co))
        torso_rings.append(ring)

    # Bridge torso rings r=0..18 -> r+1, skipping the 6x2 left & right shoulder openings (16-vert arm sockets!)
    left_arm_cols = {7, 8, 9, 10, 11, 12}
    right_arm_cols = {27, 28, 29, 30, 31, 32}
    arm_rows = {15, 16}

    for r in range(19):
        ra = torso_rings[r]
        rb = torso_rings[r + 1]
        for i in range(N_TORSO):
            if r in arm_rows and (i in left_arm_cols or i in right_arm_cols):
                continue
            j = (i + 1) % N_TORSO
            safe_face(bm, (ra[i], ra[j], rb[j], rb[i]))

    # --- 2. Reduce torso top ring 19 (40 verts) -> neck ring 20 (32 verts) via 4 symmetric 3-to-1 transitions ---
    N_NECK = 32
    neck_zs = [1.500, 1.515, 1.530]
    neck_rings = []
    for z in neck_zs:
        ring = []
        for k in range(N_NECK):
            theta = 2.0 * math.pi * k / N_NECK
            ring.append(bm.verts.new(torso_point(z, theta)))
        neck_rings.append(ring)

    r19 = torso_rings[19]
    n0 = neck_rings[0]
    red_starts = {4, 13, 24, 33}
    oi, nk = 0, 0
    while oi < N_TORSO:
        if oi in red_starts:
            v0, v1, v2, v3 = r19[oi], r19[oi + 1], r19[oi + 2], r19[(oi + 3) % N_TORSO]
            u0, u1 = n0[nk], n0[(nk + 1) % N_NECK]
            reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
            oi += 3
            nk += 1
        else:
            v0, v1 = r19[oi], r19[(oi + 1) % N_TORSO]
            u0, u1 = n0[nk], n0[(nk + 1) % N_NECK]
            safe_face(bm, (v0, v1, u1, u0))
            oi += 1
            nk += 1
    assert nk == N_NECK, f"Expected nk={N_NECK}, got {nk}"

    bridge_rings(bm, neck_rings[0], neck_rings[1], closed=True)
    bridge_rings(bm, neck_rings[1], neck_rings[2], closed=True)

    # --- 3. Sculpt 100% Mirror-Symmetric Athletic Pectorals Directly on Clean 40-Col Pure-Quad Grid ---
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()

    pec_protected = set()
    for r in range(11, 16):
        for i in (1, 2, 3, 4, 5, 6, 34, 35, 36, 37, 38, 39):
            pec_protected.add(torso_rings[r][i])

    for v in bm.verts:
        v.co = v.co + pectoral_displacement(v.co)

    # Crisp bilateral gluteal cleft along back midline (i=20, r=0..3)
    for r_g, depth_g in ((0, -0.020), (1, -0.025), (2, -0.021), (3, -0.011)):
        torso_rings[r_g][20].co.y += depth_g

    # --- 4. Athletic Pelvis -> Clean Anatomical Crotch Bridge -> Two 20-Vert Muscular Legs + 5-Toe Feet ---
    r0 = torso_rings[0]
    r0[0].co.z = 0.842
    r0[1].co.z = 0.846
    r0[39].co.z = 0.846
    r0[20].co.z = 0.848
    r0[19].co.z = 0.852
    r0[21].co.z = 0.852

    c_mid_y = +0.012
    c_mid_z = 0.834
    c_center = bm.verts.new(Vector((0.0, c_mid_y, c_mid_z)))
    c_left = bm.verts.new(Vector((+0.010, c_mid_y, c_mid_z + 0.002)))
    c_right = bm.verts.new(Vector((-0.010, c_mid_y, c_mid_z + 0.002)))

    safe_face(bm, (r0[0], r0[1], c_left, c_center))
    safe_face(bm, (c_center, c_left, r0[19], r0[20]))
    safe_face(bm, (r0[39], r0[0], c_center, c_right))
    safe_face(bm, (c_right, c_center, r0[20], r0[21]))

    left_leg_root = [r0[i] for i in range(5, 20)] + [c_left, r0[1], r0[2], r0[3], r0[4]]
    right_leg_root = [r0[i] for i in range(35, 20, -1)] + [c_right, r0[39], r0[38], r0[37], r0[36]]

    leg_zs_20 = P.LEG_RING_ZS[:-2]   # down to z=0.158 (20 verts)
    leg_zs_16 = P.LEG_RING_ZS[-2:]   # z=0.124, 0.092 (16 verts -> build_foot!)

    for side, root_leg in ((+1.0, left_leg_root), (-1.0, right_leg_root)):
        root_zs = [v.co.z for v in root_leg]
        root_thetas = []
        for k, v in enumerate(root_leg):
            lx = side * v.co.x - 0.080
            ly = v.co.y - 0.010
            th = math.atan2(lx, -ly)
            th_unif = 2.0 * math.pi * k / 20.0
            while th - th_unif > math.pi:
                th -= 2.0 * math.pi
            while th - th_unif < -math.pi:
                th += 2.0 * math.pi
            root_thetas.append(th)

        prev_l = root_leg
        for step_idx, z_leg in enumerate(leg_zs_20):
            slant_decay = (0.65, 0.38, 0.18, 0.06)[step_idx] if step_idx < 4 else 0.0
            ang_relax = smoothstep(0.0, 5.5, float(step_idx + 0.5))
            ring_l = []
            for k in range(20):
                th_unif = 2.0 * math.pi * k / 20.0
                th_k = root_thetas[k] * (1.0 - ang_relax) + th_unif * ang_relax
                z_k = z_leg + slant_decay * (root_zs[k] - 0.840)
                p_k = leg_ring_point(z_k, k, 20, side=side, theta_override=th_k)
                if step_idx == 0:
                    p_blend = root_leg[k].co.lerp(p_k, 0.62)
                    p_k = Vector((p_blend.x, p_blend.y, p_k.z))
                ring_l.append(bm.verts.new(p_k))
            if side > 0:
                bridge_rings(bm, ring_l, prev_l, closed=True)
            else:
                bridge_rings(bm, prev_l, ring_l, closed=True)
            prev_l = ring_l

        # Reduce 20 -> 16 cleanly above ankle
        ring_16_a = [bm.verts.new(leg_ring_point(leg_zs_16[0], k, 16, side=side)) for k in range(16)]
        red_leg = {3, 14}
        oi, nk = 0, 0
        while oi < 20:
            if oi in red_leg:
                v0, v1, v2, v3 = prev_l[oi], prev_l[oi + 1], prev_l[oi + 2], prev_l[(oi + 3) % 20]
                u0, u1 = ring_16_a[nk], ring_16_a[(nk + 1) % 16]
                if side > 0:
                    reduce_3_to_1_quads(bm, v3, v2, v1, v0, u1, u0)
                else:
                    reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
                oi += 3
                nk += 1
            else:
                v0, v1 = prev_l[oi], prev_l[(oi + 1) % 20]
                u0, u1 = ring_16_a[nk], ring_16_a[(nk + 1) % 16]
                if side > 0:
                    safe_face(bm, (u0, u1, v1, v0))
                else:
                    safe_face(bm, (v0, v1, u1, u0))
                oi += 1
                nk += 1
        assert nk == 16, f"Expected ankle nk=16, got {nk}"

        ring_16_b = [bm.verts.new(leg_ring_point(leg_zs_16[1], k, 16, side=side)) for k in range(16)]
        if side > 0:
            bridge_rings(bm, ring_16_b, ring_16_a, closed=True)
        else:
            bridge_rings(bm, ring_16_a, ring_16_b, closed=True)

        build_foot(bm, ring_16_b, side=side)

    # --- 5. Left & Right 16-Vert Shoulder Openings -> 16-Vert Muscular Arms -> 12-Vert Wrist -> 5-Finger Hands ---
    left_sh_ring = [
        torso_rings[17][7], torso_rings[17][8], torso_rings[17][9], torso_rings[17][10],
        torso_rings[17][11], torso_rings[17][12], torso_rings[17][13],
        torso_rings[16][13],
        torso_rings[15][13], torso_rings[15][12], torso_rings[15][11], torso_rings[15][10],
        torso_rings[15][9], torso_rings[15][8], torso_rings[15][7],
        torso_rings[16][7],
    ]
    right_sh_ring = [
        torso_rings[17][33], torso_rings[17][32], torso_rings[17][31], torso_rings[17][30],
        torso_rings[17][29], torso_rings[17][28], torso_rings[17][27],
        torso_rings[16][27],
        torso_rings[15][27], torso_rings[15][28], torso_rings[15][29], torso_rings[15][30],
        torso_rings[15][31], torso_rings[15][32], torso_rings[15][33],
        torso_rings[16][33],
    ]

    arm_xs_16 = P.ARM_RING_XS[:-1]  # up to x=0.600 (16 verts)
    x_wrist = P.ARM_RING_XS[-1]     # x=0.626 (12 verts -> build_hand!)

    for side, sh_ring in ((+1.0, left_sh_ring), (-1.0, right_sh_ring)):
        sh_ring[3].co.z += 0.005
        sh_ring[11].co.z -= 0.005
        prev_a = sh_ring
        for x_arm in arm_xs_16:
            ring_a = [bm.verts.new(arm_ring_point(x_arm, k, 16, side=side)) for k in range(16)]
            if side > 0:
                bridge_rings(bm, prev_a, ring_a, closed=True)
            else:
                bridge_rings(bm, ring_a, prev_a, closed=True)
            prev_a = ring_a

        wrist_12 = [bm.verts.new(arm_ring_point(x_wrist, k, 12, side=side)) for k in range(12)]
        red_arm = {2, 10}
        oi, nk = 0, 0
        while oi < 16:
            if oi in red_arm:
                v0, v1, v2, v3 = prev_a[oi], prev_a[oi + 1], prev_a[oi + 2], prev_a[(oi + 3) % 16]
                u0, u1 = wrist_12[nk], wrist_12[(nk + 1) % 12]
                if side > 0:
                    reduce_3_to_1_quads(bm, v0, v1, v2, v3, u0, u1)
                else:
                    reduce_3_to_1_quads(bm, v3, v2, v1, v0, u1, u0)
                oi += 3
                nk += 1
            else:
                v0, v1 = prev_a[oi], prev_a[(oi + 1) % 16]
                u0, u1 = wrist_12[nk], wrist_12[(nk + 1) % 12]
                if side > 0:
                    safe_face(bm, (v0, v1, u1, u0))
                else:
                    safe_face(bm, (u0, u1, v1, v0))
                oi += 1
                nk += 1
        assert nk == 12, f"Expected wrist nk=12, got {nk}"

        build_hand(bm, wrist_12, side=side)

    # --- 6. Volume-Preserving Taubin Smoothing on Junction Zones (Preserving Sculpted Pectoral Definition!) ---
    def junction_smooth_weight(v):
        if v in pec_protected:
            return 0.0
        co = v.co
        if co.z > 1.518:
            return 0.0  # Pin top neck ring for exact 32-vert head stitch
        if abs(co.x) > 0.56 or co.z < 0.15:
            return 0.0  # Keep hands and feet crisp
        w_sh = gauss(co.z, 1.410, 0.055) * smoothstep(0.11, 0.18, abs(co.x)) * (1.0 - smoothstep(0.24, 0.31, abs(co.x)))
        w_hip = gauss(co.z, 0.858, 0.060)
        w_trap = gauss(co.z, 1.478, 0.026)
        return min(1.0, max(0.12, w_sh * 0.90, w_hip * 0.88, w_trap * 0.84))

    taubin_smooth_bm(bm, iterations=6, lam=0.40, mu=-0.42, mask_fn=junction_smooth_weight, pin_boundary=True)
    # 2 gentle passes across pectoral plate for smooth muscular transitions without losing crisp lower border
    taubin_smooth_bm(bm, iterations=2, lam=0.22, mu=-0.23, mask_fn=lambda v: 0.65 if v in pec_protected else 0.0, pin_boundary=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    neck_ring_indices = [v.index for v in neck_rings[-1]]

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    stats = mesh_stats(obj)
    print(f"[body_mesh] {name}: {stats}")
    return obj, neck_ring_indices
