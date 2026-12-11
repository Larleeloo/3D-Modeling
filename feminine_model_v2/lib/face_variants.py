"""35 In-Game Toggleable Seamless Facial Feature Variations for feminine_model_v2.

Implements all 7 facial feature categories × 5 natural alternatives = 35 variants:
  1. Eye Shapes / Positions (5) : Synchronized Morph Targets across Body, Eye_L, Eye_R, Eyelashes, Eyebrows
  2. Eye Colors (5 + default)   : Native glTF 2.0 KHR_materials_variants on Eye_L & Eye_R (in uv_and_sculpt.py)
  3. Mouth Shapes (5)           : Slit-preserving Morph Targets on Body (100% Smile/Surprise jaw-safe!)
  4. Eyebrows (5)               : BVH-snapped Morph Targets on Eyebrows (zero skin clipping!)
  5. Noses (5)                  : Seamless Morph Targets on Body (zero bleed into eyes or lips!)
  6. Jawlines (5)               : Seamless Morph Targets on Body (mouth-slit & neck-seam safe!)
  7. Ears (5)                   : Exact ear-pinna Morph Targets on Body (zero temple/skull bleed!)

All morph targets evaluate cleanly BEFORE skeletal armature skinning in Blender, glTF 2.0,
Unity, Unreal, Godot, and Three.js, add 0 extra triangles to the <25k budget, and combine
freely in any permutation (6^7 = 279,936 natural looks) with full facial expression support!
"""

import math
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import proportions as P
from .math_utils import smoothstep, gauss, pchip
from .head_mesh import head_surface_point
from .uv_and_sculpt import EYE_COLOR_SPECS

H = P.HEAD


# =====================================================================
# CANONICAL VARIANT DEFINITIONS (7 CATEGORIES x 5 ALTERNATIVES = 35!)
# =====================================================================
EYE_SHAPE_SPECS = [
    # (name, label, params_dict)
    ("EyeShape_01_AlmondUpturned", "Almond Upturned", dict(
        dx=-0.0008, dy=+0.0005, dz=+0.0006, eye_scale=1.00,
        top_scale=0.86, bot_scale=0.86, w_in=1.02, w_out=1.10,
        tilt_d=+0.0028, inner_dz=-0.0007, hood_drop=0.0, brow_dz=+0.0004,
    )),
    ("EyeShape_02_DoeRound", "Doe Round", dict(
        dx=-0.0005, dy=-0.0007, dz=-0.0004, eye_scale=1.03,
        top_scale=1.24, bot_scale=1.22, w_in=0.96, w_out=0.96,
        tilt_d=-0.0006, inner_dz=+0.0002, hood_drop=0.0, brow_dz=+0.0010,
    )),
    ("EyeShape_03_HoodedSultry", "Hooded Sultry", dict(
        dx=+0.0002, dy=+0.0006, dz=+0.0002, eye_scale=1.00,
        top_scale=0.72, bot_scale=0.90, w_in=1.03, w_out=1.06,
        tilt_d=+0.0012, inner_dz=-0.0002, hood_drop=-0.0024, brow_dz=-0.0014,
    )),
    ("EyeShape_04_WideBright", "Wide-Set Bright", dict(
        dx=+0.0018, dy=-0.0004, dz=+0.0014, eye_scale=1.01,
        top_scale=1.12, bot_scale=1.08, w_in=1.01, w_out=1.03,
        tilt_d=+0.0008, inner_dz=0.0, hood_drop=0.0, brow_dz=+0.0008,
    )),
    ("EyeShape_05_SoftDownturned", "Soft Downturned", dict(
        dx=-0.0014, dy=-0.0003, dz=-0.0012, eye_scale=1.01,
        top_scale=1.04, bot_scale=1.14, w_in=0.98, w_out=1.02,
        tilt_d=-0.0030, inner_dz=+0.0006, hood_drop=0.0, brow_dz=-0.0006,
    )),
]

BASE_EYE_SPEC = dict(
    dx=0.0, dy=0.0, dz=0.0, eye_scale=1.0,
    top_scale=1.0, bot_scale=1.0, w_in=1.0, w_out=1.0,
    tilt_d=0.0, inner_dz=0.0, hood_drop=0.0, brow_dz=0.0,
)

MOUTH_SHAPE_SPECS = [
    ("Mouth_01_FullPlush", "Full Plush", dict(
        w_scale=1.05, up_scale=1.30, lo_scale=1.28,
        dy_up=-0.0022, dy_lo=-0.0024, corner_lift=+0.0004,
        cupid_peak=0.0004, cupid_dip=0.0, lo_center=1.08,
    )),
    ("Mouth_02_HeartCupid", "Heart Cupid", dict(
        w_scale=0.88, up_scale=1.08, lo_scale=1.14,
        dy_up=-0.0016, dy_lo=-0.0018, corner_lift=+0.0014,
        cupid_peak=0.0020, cupid_dip=-0.0011, lo_center=1.20,
    )),
    ("Mouth_03_WideWarm", "Wide Warm", dict(
        w_scale=1.18, up_scale=0.94, lo_scale=0.98,
        dy_up=-0.0004, dy_lo=-0.0004, corner_lift=+0.0018,
        cupid_peak=0.0, cupid_dip=0.0, lo_center=1.00,
    )),
    ("Mouth_04_DelicateThin", "Delicate Thin", dict(
        w_scale=0.98, up_scale=0.70, lo_scale=0.74,
        dy_up=+0.0014, dy_lo=+0.0012, corner_lift=+0.0002,
        cupid_peak=0.0, cupid_dip=0.0, lo_center=0.95,
    )),
    ("Mouth_05_SoftPout", "Soft Pout", dict(
        w_scale=0.94, up_scale=0.88, lo_scale=1.36,
        dy_up=-0.0006, dy_lo=-0.0026, corner_lift=-0.0010,
        cupid_peak=0.0006, cupid_dip=-0.0004, lo_center=1.16,
    )),
]

BASE_MOUTH_SPEC = dict(
    w_scale=1.0, up_scale=1.0, lo_scale=1.0,
    dy_up=0.0, dy_lo=0.0, corner_lift=0.0,
    cupid_peak=0.0, cupid_dip=0.0, lo_center=1.0,
)

BROW_SHAPE_SPECS = [
    ("Brow_01_StraightNatural", "Straight Natural", dict(
        x_in=0.0118, x_out=0.0492, z_shift=-0.0002,
        arch_h=0.0010, arch_pow=0.90, tail_drop=-0.0002,
        h_scale=1.14, in_mul=1.08, out_mul=1.05,
    )),
    ("Brow_02_HighDefinedArch", "High Arch", dict(
        x_in=0.0126, x_out=0.0518, z_shift=+0.0008,
        arch_h=0.0066, arch_pow=0.68, tail_drop=-0.0028,
        h_scale=0.92, in_mul=0.96, out_mul=0.85,
    )),
    ("Brow_03_FullFeathered", "Full Feathered", dict(
        x_in=0.0110, x_out=0.0506, z_shift=-0.0007,
        arch_h=0.0028, arch_pow=0.76, tail_drop=-0.0010,
        h_scale=1.52, in_mul=1.18, out_mul=1.16,
    )),
    ("Brow_04_SlenderDelicate", "Slender Delicate", dict(
        x_in=0.0138, x_out=0.0494, z_shift=+0.0013,
        arch_h=0.0042, arch_pow=0.72, tail_drop=-0.0016,
        h_scale=0.62, in_mul=0.88, out_mul=0.82,
    )),
    ("Brow_05_SoftRounded", "Soft Rounded", dict(
        x_in=0.0132, x_out=0.0486, z_shift=+0.0002,
        arch_h=0.0052, arch_pow=0.96, tail_drop=-0.0024,
        h_scale=1.04, in_mul=1.00, out_mul=0.96,
    )),
]

NOSE_SHAPE_SPECS = [
    ("Nose_01_ButtonUpturned", "Button Upturned", dict(
        radix_dy=+0.0010, bridge_dy=+0.0024, bridge_dx=-0.0008,
        tip_dy=-0.0016, tip_dz=+0.0028, tip_dx=-0.0006, ala_dx=-0.0018, base_dz=+0.0012,
    )),
    ("Nose_02_ClassicStraight", "Classic Straight", dict(
        radix_dy=-0.0026, bridge_dy=-0.0020, bridge_dx=-0.0010,
        tip_dy=-0.0022, tip_dz=-0.0010, tip_dx=-0.0008, ala_dx=-0.0008, base_dz=-0.0004,
    )),
    ("Nose_03_SoftRounded", "Soft Rounded", dict(
        radix_dy=+0.0012, bridge_dy=+0.0016, bridge_dx=+0.0014,
        tip_dy=-0.0006, tip_dz=-0.0004, tip_dx=+0.0024, ala_dx=+0.0028, base_dz=-0.0004,
    )),
    ("Nose_04_SlenderSculpted", "Slender Sculpted", dict(
        radix_dy=-0.0012, bridge_dy=-0.0010, bridge_dx=-0.0020,
        tip_dy=-0.0028, tip_dz=+0.0006, tip_dx=-0.0018, ala_dx=-0.0024, base_dz=+0.0004,
    )),
    ("Nose_05_SubtleAquiline", "Subtle Aquiline", dict(
        radix_dy=-0.0010, bridge_dy=-0.0032, bridge_dx=-0.0006,
        tip_dy=-0.0022, tip_dz=-0.0024, tip_dx=-0.0006, ala_dx=-0.0010, base_dz=-0.0012,
    )),
]

JAW_SHAPE_SPECS = [
    ("Jaw_01_DelicateVHeart", "Delicate V-Heart", dict(
        gonial_dx=-0.0044, jaw_z_drop=+0.0010, chin_dx=-0.0040,
        chin_dz=-0.0020, chin_dy=-0.0018, buccal_dx=-0.0012, cheek_dx=+0.0012,
    )),
    ("Jaw_02_SoftRoundOval", "Soft Round Oval", dict(
        gonial_dx=+0.0034, jaw_z_drop=+0.0004, chin_dx=+0.0034,
        chin_dz=+0.0026, chin_dy=+0.0015, buccal_dx=+0.0018, cheek_dx=+0.0008,
    )),
    ("Jaw_03_SculptedAngular", "Sculpted Angular", dict(
        gonial_dx=+0.0046, jaw_z_drop=-0.0020, chin_dx=-0.0010,
        chin_dz=-0.0014, chin_dy=-0.0028, buccal_dx=-0.0030, cheek_dx=+0.0030,
    )),
    ("Jaw_04_ClassicSquareSoft", "Classic Soft-Square", dict(
        gonial_dx=+0.0068, jaw_z_drop=-0.0030, chin_dx=+0.0052,
        chin_dz=+0.0004, chin_dy=-0.0016, buccal_dx=+0.0014, cheek_dx=+0.0008,
    )),
    ("Jaw_05_ElongatedGraceful", "Elongated Oval", dict(
        gonial_dx=-0.0034, jaw_z_drop=-0.0010, chin_dx=-0.0016,
        chin_dz=-0.0052, chin_dy=-0.0014, buccal_dx=-0.0012, cheek_dx=+0.0006,
    )),
]

EAR_SHAPE_SPECS = [
    ("Ear_01_PetiteTucked", "Petite Tucked", dict(
        scale_z=0.74, scale_y=0.76, flare_x=0.84, dx_rear=-0.0004,
        lobe_dz=+0.0042, lobe_dy=+0.0012, lobe_dx=-0.0005,
        top_dz=-0.0012, top_dx=0.0, elven_len=0.0,
    )),
    ("Ear_02_FullSoftLobe", "Full Drop Lobe", dict(
        scale_z=1.12, scale_y=1.20, flare_x=1.36, dx_rear=+0.0036,
        lobe_dz=-0.0125, lobe_dy=-0.0038, lobe_dx=+0.0046,
        top_dz=+0.0012, top_dx=+0.0010, elven_len=0.0,
    )),
    ("Ear_03_SlenderHigh", "Tall Slender Oval", dict(
        scale_z=1.28, scale_y=0.86, flare_x=1.14, dx_rear=+0.0014,
        lobe_dz=+0.0015, lobe_dy=+0.0008, lobe_dx=0.0,
        top_dz=+0.0082, top_dx=+0.0042, elven_len=0.0,
    )),
    ("Ear_04_SubtleFlared", "Flared Out-Turned", dict(
        scale_z=1.08, scale_y=1.12, flare_x=1.72, dx_rear=+0.0064,
        lobe_dz=-0.0012, lobe_dy=-0.0006, lobe_dx=+0.0024,
        top_dz=+0.0020, top_dx=+0.0026, elven_len=0.0,
    )),
    ("Ear_05_ElvenPointed", "Elven Pointed", dict(
        scale_z=1.04, scale_y=0.96, flare_x=1.18, dx_rear=+0.0020,
        lobe_dz=+0.0048, lobe_dy=-0.0014, lobe_dx=-0.0004,
        top_dz=+0.0016, top_dx=+0.0018, elven_len=1.0,
    )),
]

from .facial_hair_mesh import FACIAL_HAIR_SPECS, FACIAL_HAIR_NAMES

EYE_SHAPE_NAMES = [s[0] for s in EYE_SHAPE_SPECS]
EYE_COLOR_NAMES = [s[0] for s in EYE_COLOR_SPECS]
MOUTH_SHAPE_NAMES = [s[0] for s in MOUTH_SHAPE_SPECS]
BROW_SHAPE_NAMES = [s[0] for s in BROW_SHAPE_SPECS]
NOSE_SHAPE_NAMES = [s[0] for s in NOSE_SHAPE_SPECS]
JAW_SHAPE_NAMES = [s[0] for s in JAW_SHAPE_SPECS]
EAR_SHAPE_NAMES = [s[0] for s in EAR_SHAPE_SPECS]

ALL_BODY_MORPHS = (
    EYE_SHAPE_NAMES + MOUTH_SHAPE_NAMES + NOSE_SHAPE_NAMES + JAW_SHAPE_NAMES + EAR_SHAPE_NAMES
)
ALL_EYE_MORPHS = list(EYE_SHAPE_NAMES)
ALL_BROW_MORPHS = EYE_SHAPE_NAMES + BROW_SHAPE_NAMES
ALL_FACIAL_HAIR_MORPHS = JAW_SHAPE_NAMES + MOUTH_SHAPE_NAMES


# =====================================================================
# SHAPE KEY HELPERS
# =====================================================================
def _ensure_basis(obj):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    return obj.data.shape_keys.key_blocks["Basis"]


def _add_shape_key(obj, name, coords):
    _ensure_basis(obj)
    kb = obj.data.shape_keys.key_blocks.get(name)
    if kb is None:
        kb = obj.shape_key_add(name=name, from_mix=False)
    kb.value = 0.0
    kb.slider_min = 0.0
    kb.slider_max = 1.0
    for i, co in enumerate(coords):
        kb.data[i].co = co
    return kb


def _build_bvh_from_coords(mesh, coords):
    mesh.calc_loop_triangles()
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    return BVHTree.FromPolygons(coords, tris, all_triangles=True)


# =====================================================================
# 1. PARAMETRIC EYE SHAPE EVALUATOR (SYNCHRONIZED ACROSS 5 MESHES!)
# =====================================================================
def _almond_eye_point_var(side, u_angle, ring_id, eye_center, spec):
    """Parametric variant of head_mesh.almond_eye_point (returns exact base when spec == BASE_EYE_SPEC)."""
    R_eye = H["eye_r"] * spec["eye_scale"]
    cx, cy, cz = eye_center.x, eye_center.y, eye_center.z

    cu = -math.cos(u_angle)   # -1 inner, +1 outer
    sv = math.sin(u_angle)    # +1 top, -1 bottom
    t_01 = 0.5 * (cu + 1.0)

    half_in = 0.0119 * spec["w_in"]
    half_out = 0.0123 * spec["w_out"]

    if sv >= 0.0:
        arch = math.sin(math.pi * (t_01 ** 0.86)) ** 0.76
        v_open = +(H["eye_top_h"] * spec["top_scale"]) * arch
    else:
        arch = math.sin(math.pi * (t_01 ** 1.14)) ** 0.84
        v_open = -(H["eye_bot_h"] * spec["bot_scale"]) * arch

    tilt = (H["eye_tilt"] + spec["tilt_d"]) * (t_01 - 0.42)
    tear_dip = (-0.0006 + spec["inner_dz"]) * ((1.0 - t_01) ** 3.2)
    hood = spec["hood_drop"]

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
            v_loc = v_open + (0.0032 + hood * 0.45) * (0.38 + 0.62 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00235 - hood * 0.35 * max(0.0, sv)
            face_blend = 0.0
        else:
            v_loc = v_open - 0.0026 * (0.40 + 0.60 * abs(sv)) + tilt * 0.92 + tear_dip * 0.55
            clearance = 0.00205
            face_blend = 0.28 * abs(sv)
        y_tuck = 0.0
        min_sph_clear = 0.00180
    elif ring_id == "orbital_crease":
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0054 if cu >= 0 else -0.0018) * (abs(cu) ** 0.78)
        medial_soft = smoothstep(-0.35, -0.95, cu)
        if sv >= 0.0:
            v_loc = v_open + (0.0062 + hood * 0.85) * (0.40 + 0.60 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            crease_in = -0.0024 * (sv ** 0.85) * smoothstep(0.08, 0.28, t_01) * smoothstep(0.98, 0.72, t_01)
            # Hooded eyes drape supratarsal fold slightly forward and downward over upper lid!
            clearance = 0.00245 + crease_in - hood * 0.85 * max(0.0, sv)
            face_blend = 0.26 + 0.42 * medial_soft
        else:
            v_loc = v_open - 0.0054 * (0.45 + 0.55 * abs(sv)) + tilt * 0.80 + tear_dip * 0.25
            clearance = 0.00240
            face_blend = 0.82
        y_tuck = 0.0
        min_sph_clear = 0.00195
    else:  # "outer_blend"
        u_loc = (half_out if cu >= 0 else half_in) * cu + (0.0086 if cu >= 0 else -0.0024) * (abs(cu) ** 0.75)
        if sv >= 0.0:
            v_loc = v_open + (0.0098 + hood * 0.40) * (0.45 + 0.55 * abs(sv)) + tilt * 0.65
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
    if min_sph_clear is not None and ring_id != "socket_tuck":
        r_min = R_eye * 1.048 + min_sph_clear
        d_vec = pt - eye_center
        if d_vec.length < r_min and d_vec.length > 1e-6:
            pt = eye_center + d_vec.normalized() * r_min
    return pt


def _build_eye_shape_variants(body_obj, feat, basis_body):
    """Build synchronized EyeShape_01..05 morph targets on Body, Eye_L, Eye_R, Eyelashes, and Eyebrows."""
    info = feat["info"]
    eye_ring_indices = info["eye_ring_indices"]
    eye_centers = info["eye_centers"]

    eye_l = feat["eye_l"]
    eye_r = feat["eye_r"]
    lashes = feat["lashes"]
    brows = feat["brows"]

    basis_el = [v.co.copy() for v in eye_l.data.vertices]
    basis_er = [v.co.copy() for v in eye_r.data.vertices]
    basis_la = [v.co.copy() for v in lashes.data.vertices]
    basis_br = [v.co.copy() for v in brows.data.vertices]

    # Collect exact eye-ring vertex lookup: v_idx -> (side, ring_id, k)
    eye_v_map = {}
    for side in (+1.0, -1.0):
        for rid, idx_list in eye_ring_indices[side].items():
            for k, v_idx in enumerate(idx_list):
                if v_idx not in eye_v_map:
                    eye_v_map[v_idx] = (side, rid, k)

    # Precompute base eye ring points once
    base_ring_pts = {}
    for side in (+1.0, -1.0):
        ec = eye_centers[side]
        for rid in ("outer_blend", "orbital_crease", "tarsal_dome", "lash_outer", "waterline_inner", "socket_tuck"):
            base_ring_pts[(side, rid)] = [
                _almond_eye_point_var(side, 2.0 * math.pi * k / 20.0, rid, ec, BASE_EYE_SPEC)
                for k in range(20)
            ]

    for vname, _lbl, spec in EYE_SHAPE_SPECS:
        dx, dy, dz = spec["dx"], spec["dy"], spec["dz"]
        sc_e = spec["eye_scale"]
        R_new = H["eye_r"] * sc_e

        ec_new_map = {
            +1.0: eye_centers[+1.0] + Vector((+dx, dy, dz)),
            -1.0: eye_centers[-1.0] + Vector((-dx, dy, dz)),
        }

        # 1. Body morph target (exact delta on eye rings + smooth orbital skin surround + hard spherical clearance!)
        body_co = [p.copy() for p in basis_body]
        new_ring_pts = {}
        for side in (+1.0, -1.0):
            ec_n = ec_new_map[side]
            for rid in ("outer_blend", "orbital_crease", "tarsal_dome", "lash_outer", "waterline_inner", "socket_tuck"):
                new_ring_pts[(side, rid)] = [
                    _almond_eye_point_var(side, 2.0 * math.pi * k / 20.0, rid, ec_n, spec)
                    for k in range(20)
                ]

        for v_idx, p0 in enumerate(basis_body):
            if v_idx in eye_v_map:
                side, rid, k = eye_v_map[v_idx]
                ec_n = ec_new_map[side]
                if rid in ("waterline_inner", "lash_outer", "tarsal_dome", "orbital_crease", "socket_tuck"):
                    delta = new_ring_pts[(side, rid)][k] - base_ring_pts[(side, rid)][k]
                    p1 = p0 + delta
                elif rid == "outer_blend":
                    delta = (new_ring_pts[(side, "outer_blend")][k] - base_ring_pts[(side, "outer_blend")][k]) * 0.88
                    p1 = p0 + delta
                elif rid == "back_ring":
                    p1 = p0 + Vector((side * dx, dy, dz))
                else:  # eye_outer20 — smooth outer orbital boundary
                    p1 = p0 + Vector((side * dx * 0.78, dy * 0.72, dz * 0.75 + spec["hood_drop"] * 0.18 * (1.0 if p0.z > H["eye_z"] else 0.0)))

                # Hard spherical clearance guard against morphed eyeball ec_new -> ZERO sclera clipping!
                clear_map = {
                    "waterline_inner": 0.00062,
                    "lash_outer": 0.00132,
                    "tarsal_dome": 0.00180,
                    "orbital_crease": 0.00195,
                    "outer_blend": 0.00200,
                }
                mc = clear_map.get(rid)
                if mc is not None:
                    r_min = R_new * 1.050 + mc
                    dv = p1 - ec_n
                    if dv.length < r_min and dv.length > 1e-6:
                        p1 = ec_n + dv.normalized() * r_min
                body_co[v_idx] = p1
            elif p0.y < -0.036 and 1.542 < p0.z < 1.616 and abs(p0.x) > 0.008:
                # Smooth surrounding orbital cheek/temple/brow-bone follow
                side = 1.0 if p0.x >= 0.0 else -1.0
                u = (side * p0.x - H["eye_x"]) / 0.028
                v = (p0.z - H["eye_z"]) / 0.022
                d_orb = math.hypot(u, v)
                if d_orb < 1.35:
                    env = (1.0 - smoothstep(0.55, 1.35, d_orb)) * smoothstep(-0.036, -0.056, p0.y) * smoothstep(0.008, 0.016, abs(p0.x))
                    body_co[v_idx] = p0 + Vector((side * dx * 0.45 * env, dy * 0.45 * env, dz * 0.45 * env))

        _add_shape_key(body_obj, vname, body_co)

        # 2. Eye_L & Eye_R morph targets (exact matching local eyeball translation & scale!)
        _add_shape_key(eye_l, vname, [p * sc_e + Vector((+dx, dy, dz)) for p in basis_el])
        _add_shape_key(eye_r, vname, [p * sc_e + Vector((-dx, dy, dz)) for p in basis_er])

        # 3. Eyelashes morph target (1:1 glued to morphed Body upper eyelid margin -> ZERO floating gap!)
        la_co = [p.copy() for p in basis_la]
        for s_i, side in ((0, +1.0), (1, -1.0)):
            ec_n = ec_new_map[side]
            wl_ids = eye_ring_indices[side]["waterline_inner"]
            lo_ids = eye_ring_indices[side]["lash_outer"]
            for j in range(11):
                # Exact anchor movement on Body's upper eyelid rim (k = 0..10)!
                p_anc_base = basis_body[wl_ids[j]].lerp(basis_body[lo_ids[j]], 0.15)
                p_anc_new = body_co[wl_ids[j]].lerp(body_co[lo_ids[j]], 0.15)
                d_anc = p_anc_new - p_anc_base
                for row_off in range(3):
                    vi = s_i * 33 + j * 3 + row_off
                    if vi < len(la_co):
                        p_l = basis_la[vi] + d_anc
                        # Ensure lash mid/tip clears the morphed eyeball cleanly!
                        if row_off > 0:
                            r_min_l = R_new * 1.052 + 0.0009
                            dv = p_l - ec_n
                            if dv.length < r_min_l and dv.length > 1e-6:
                                p_l = ec_n + dv.normalized() * r_min_l
                        la_co[vi] = p_l
        _add_shape_key(lashes, vname, la_co)

        # 4. Eyebrows morph target (gently follows orbital position/height & snaps cleanly to morphed forehead BVH!)
        bvh_body_var = _build_bvh_from_coords(body_obj.data, body_co)
        br_co = []
        for vi, p0 in enumerate(basis_br):
            side = 1.0 if p0.x >= 0.0 else -1.0
            row_i = (vi % 42) // 14  # 0=bot, 1=mid, 2=top
            min_base = 0.00145 if row_i == 1 else 0.00105
            p_cand = p0 + Vector((side * dx * 0.58, min(0.0, dy * 0.50), dz * 0.82 + spec["brow_dz"]))
            loc, nor, _, _ = bvh_body_var.find_nearest(p_cand)
            if loc is not None:
                nn = nor.normalized()
                p_cand = loc + nn * min_base
            # Never pull Eyebrows backward (+Y) relative to Basis when stacked additively with Brow_01..05!
            if p_cand.y > p0.y - 0.00025:
                p_cand.y = p0.y - 0.00025
            br_co.append(p_cand)
        _add_shape_key(brows, vname, br_co)


# =====================================================================
# 2. SLIT-PRESERVING MOUTH SHAPE VARIANTS (5 ON BODY)
# =====================================================================
def _mouth_ring_point_var(idx, ring_id, spec):
    """Parametric variant of head_mesh.mouth_ring_point (strictly preserves upper/lower slit lock!)."""
    mz = H["mouth_z"]
    my = H["mouth_y"]
    mw = H["mouth_hw"] * spec["w_scale"]

    if idx <= 6:
        side, is_up, t = +1.0, True, idx / 6.0
    elif idx <= 12:
        side, is_up, t = +1.0, False, (12 - idx) / 6.0
    elif idx <= 18:
        side, is_up, t = -1.0, False, (idx - 12) / 6.0
    else:
        side, is_up, t = -1.0, True, (24 - idx) / 6.0

    # Slit curve moves identically for both upper & lower slit vertices -> 100% Smile/Surprise jaw-safe!
    slit_z = mz - 0.0004 * gauss(t, 0.0, 0.24) + (0.0012 + spec["corner_lift"]) * (t ** 2.0)
    cyl_curve_y = 0.0120 * ((mw / H["mouth_hw"]) ** 1.35) * (t ** 1.85)

    cupid_up = pchip([0.0, 0.22, 0.50, 0.78, 1.0], [0.0062, 0.0076, 0.0059, 0.0023, 0.0002], t) * spec["up_scale"]
    cupid_up += spec["cupid_peak"] * gauss(t, 0.24, 0.14) + spec["cupid_dip"] * gauss(t, 0.0, 0.12)
    cupid_up = max(0.0002, cupid_up)

    lo_c_boost = 1.0 + (spec["lo_center"] - 1.0) * gauss(t, 0.0, 0.36)
    full_lo = pchip([0.0, 0.25, 0.55, 0.82, 1.0], [0.0088, 0.0085, 0.0065, 0.0026, 0.0002], t) * spec["lo_scale"] * lo_c_boost
    full_lo = max(0.0002, full_lo)

    if ring_id == "outer":
        x = side * mw * (1.30 * t if t > 0 else 0.0)
        z = (slit_z + cupid_up + 0.0056 * (1.0 - 0.35 * t * t)) if is_up else (slit_z - full_lo - 0.0056 * (1.0 - 0.35 * t * t))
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
            protrude = (-0.0064 + spec["dy_up"] * 0.72) * ((1.0 - t * t) ** 1.05)
        else:
            z = slit_z - full_lo
            protrude = (-0.0038 + spec["dy_lo"] * 0.72) * ((1.0 - t * t) ** 1.05)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "midlip":
        x = side * mw * (1.00 * t)
        if is_up:
            z = slit_z + cupid_up * 0.45
            protrude = (-0.0086 + spec["dy_up"]) * ((1.0 - t * t) ** 0.90) - 0.0011 * gauss(t, 0.0, 0.22)
        else:
            z = slit_z - full_lo * 0.45
            protrude = (-0.0076 + spec["dy_lo"]) * ((1.0 - t * t) ** 0.88)
        y = my + 0.0004 + cyl_curve_y + protrude
        return Vector((x, y, z))

    elif ring_id == "slit":
        x = side * mw * t
        eps_z = +0.00008 if is_up else -0.00008
        if idx in (6, 18):
            eps_z = 0.0
        z = slit_z + eps_z
        dy_slit = 0.30 * (spec["dy_up"] if is_up else spec["dy_lo"]) * (1.0 - t * t)
        # Never retract lip slit backward toward teeth!
        dy_slit = min(dy_slit, +0.0008)
        y = my - 0.0036 * (1.0 - t * t) + 0.0016 + cyl_curve_y + dy_slit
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


def _build_mouth_shape_variants(body_obj, feat, basis_body):
    """Build 5 slit-preserving Mouth Shape Morph Targets on Body."""
    mouth_rings = feat["info"]["mouth_ring_indices"]
    mouth_v_map = {}
    for rid, idx_list in mouth_rings.items():
        for k, v_idx in enumerate(idx_list):
            if v_idx not in mouth_v_map:
                mouth_v_map[v_idx] = (rid, k)

    ring_keys = ("outer", "vermilion", "midlip", "slit", "in1", "in2", "in3", "in4")
    base_pts = {rid: [_mouth_ring_point_var(k, rid, BASE_MOUTH_SPEC) for k in range(24)] for rid in ring_keys}

    for vname, _lbl, spec in MOUTH_SHAPE_SPECS:
        new_pts = {rid: [_mouth_ring_point_var(k, rid, spec) for k in range(24)] for rid in ring_keys}
        body_co = [p.copy() for p in basis_body]
        for v_idx, p0 in enumerate(basis_body):
            if v_idx in mouth_v_map:
                rid, k = mouth_v_map[v_idx]
                if rid in ring_keys:
                    scale_d = 0.70 if rid == "outer" else 1.0
                    body_co[v_idx] = p0 + (new_pts[rid][k] - base_pts[rid][k]) * scale_d
                else:  # mouth_outer24
                    body_co[v_idx] = p0 + (new_pts["outer"][k] - base_pts["outer"][k]) * 0.34
            elif p0.y < -0.045 and 1.500 < p0.z < 1.540 and abs(p0.x) < 0.044:
                # Subtle soft cheek-corner follow when widening or narrowing mouth
                d_c = math.hypot((abs(p0.x) - H["mouth_hw"]) / 0.022, (p0.z - H["mouth_z"]) / 0.018)
                if d_c < 1.0:
                    env = (1.0 - d_c * d_c) ** 1.8 * smoothstep(-0.045, -0.065, p0.y)
                    dx_w = math.copysign((spec["w_scale"] - 1.0) * H["mouth_hw"] * 0.35 * env, p0.x)
                    dz_c = spec["corner_lift"] * 0.35 * env
                    body_co[v_idx] = p0 + Vector((dx_w, 0.0, dz_c))
        _add_shape_key(body_obj, vname, body_co)


# =====================================================================
# 3. BVH-SNAPPED EYEBROW SHAPE VARIANTS (5 ON EYEBROWS)
# =====================================================================
def _build_eyebrow_variants(body_obj, feat, basis_body):
    """Build 5 distinct, BVH-snapped natural Eyebrow Morph Targets on Eyebrows."""
    brows = feat["brows"]
    bvh = _build_bvh_from_coords(body_obj.data, basis_body)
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

    for vname, _lbl, spec in BROW_SHAPE_SPECS:
        coords = []
        ts = [j / float(n_u - 1) for j in range(n_u)]
        for side in (+1.0, -1.0):
            raw_rows = [[], [], []]
            for t in ts:
                x = side * (spec["x_in"] + (spec["x_out"] - spec["x_in"]) * t)
                z_c = (
                    bz_base + spec["z_shift"]
                    + spec["arch_h"] * math.sin(math.pi * (t ** spec["arch_pow"]))
                    + spec["tail_drop"] * smoothstep(0.65, 1.0, t)
                )
                base_hh = pchip([0.0, 0.16, 0.48, 0.80, 1.0], [0.00105, 0.00245, 0.00225, 0.00125, 0.00030], t)
                taper_mul = spec["in_mul"] * (1.0 - t) + spec["out_mul"] * t
                half_h = base_hh * spec["h_scale"] * taper_mul

                end_env = math.sin(math.pi * max(0.04, min(0.96, t))) ** 0.45
                off_edge = 0.00084 + 0.00024 * end_env
                off_mid = 0.00105 + 0.00082 * end_env
                raw_rows[0].append(snap_skin(x, z_c - half_h, off_edge))
                raw_rows[1].append(snap_skin(x, z_c, off_mid))
                raw_rows[2].append(snap_skin(x, z_c + half_h, off_edge))

            for r_i, min_base in ((0, 0.00082), (1, 0.00124), (2, 0.00082)):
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
                    coords.append(p)

        assert len(coords) == len(brows.data.vertices), f"Eyebrows vert count mismatch: {len(coords)}"
        _add_shape_key(brows, vname, coords)


# =====================================================================
# 4. SEAMLESS NOSE SHAPE VARIANTS (5 ON BODY)
# =====================================================================
def _build_nose_variants(body_obj, feat, basis_body):
    """Build 5 natural Nose Shape Morph Targets on Body (strictly isolated from eyelids & lip slit!)."""
    info = feat["info"]
    protected = set()
    for s in (+1.0, -1.0):
        for rid, ilist in info["eye_ring_indices"][s].items():
            if rid != "eye_outer20":
                protected.update(ilist)
    for rid in ("vermilion", "midlip", "slit", "in1", "in2", "in3", "in4"):
        protected.update(info["mouth_ring_indices"][rid])

    for vname, _lbl, spec in NOSE_SHAPE_SPECS:
        body_co = [p.copy() for p in basis_body]
        for i, p0 in enumerate(basis_body):
            if i in protected:
                continue
            x, y, z = p0.x, p0.y, p0.z
            ax = abs(x)
            if y > -0.062 or z < 1.531 or z > 1.588 or ax > 0.028:
                continue

            front_m = smoothstep(-0.062, -0.075, y)
            sx = 1.0 if x >= 0.0 else -1.0

            # 1. Radix / upper nose bridge (z ~ 1.574)
            w_rad = gauss(z, 1.574, 0.0075) * gauss(ax, 0.0, 0.0085) * front_m
            # 2. Mid dorsum / nasal bone (z ~ 1.563)
            w_brg = gauss(z, 1.563, 0.0085) * gauss(ax, 0.0, 0.0090) * front_m
            w_brg_x = gauss(z, 1.564, 0.0110) * gauss(ax, 0.0065, 0.0050) * smoothstep(0.001, 0.004, ax) * front_m
            # 3. Nasal tip (z ~ 1.547)
            w_tip = gauss(z, 1.5475, 0.0068) * gauss(ax, 0.0, 0.0092) * smoothstep(-0.072, -0.083, y)
            w_tip_x = gauss(z, 1.5475, 0.0068) * gauss(ax, 0.0055, 0.0048) * smoothstep(0.001, 0.004, ax) * smoothstep(-0.072, -0.083, y)
            # 4. Alar wings / nostrils (z ~ 1.5425, ax ~ 0.010)
            w_ala = gauss(z, 1.5425, 0.0058) * gauss(ax, 0.0105, 0.0062) * smoothstep(0.002, 0.006, ax) * front_m
            # 5. Subnasale / columella base (z ~ 1.539)
            w_base = gauss(z, 1.5405, 0.0042) * gauss(ax, 0.0, 0.0085) * smoothstep(1.533, 1.537, z) * front_m

            dx_v = sx * (spec["bridge_dx"] * w_brg_x + spec["tip_dx"] * w_tip_x + spec["ala_dx"] * w_ala)
            dy_v = spec["radix_dy"] * w_rad + spec["bridge_dy"] * w_brg + spec["tip_dy"] * w_tip
            dz_v = spec["tip_dz"] * w_tip + spec["base_dz"] * w_base

            body_co[i] = p0 + Vector((dx_v, dy_v, dz_v))

        _add_shape_key(body_obj, vname, body_co)


# =====================================================================
# 5. SEAMLESS JAWLINE & CHIN VARIANTS (5 ON BODY)
# =====================================================================
def _build_jaw_variants(body_obj, feat, basis_body):
    """Build 5 natural Jawline & Chin Morph Targets on Body (mouth-slit & neck-seam safe!)."""
    info = feat["info"]
    protected = set(info["ear_l_indices"]) | set(info["ear_r_indices"])
    for s in (+1.0, -1.0):
        for ilist in info["eye_ring_indices"][s].values():
            protected.update(ilist)
    for rid in ("vermilion", "midlip", "slit", "in1", "in2", "in3", "in4"):
        protected.update(info["mouth_ring_indices"][rid])

    for vname, _lbl, spec in JAW_SHAPE_SPECS:
        body_co = [p.copy() for p in basis_body]
        for i, p0 in enumerate(basis_body):
            if i in protected:
                continue
            x, y, z = p0.x, p0.y, p0.z
            ax = abs(x)
            if z < 1.468 or z > 1.576 or y > 0.036:
                continue

            sx = 1.0 if x >= 0.0 else -1.0
            neck_fade = smoothstep(1.468, 1.484, z)
            # Protect mouth region cleanly so lips never distort when changing jaw/chin
            mouth_guard = 1.0 - smoothstep(0.030, 0.018, ax) * gauss(z, H["mouth_z"], 0.0088) * smoothstep(-0.045, -0.072, y)

            # 1. Mandibular / gonial jaw angle (lateral jaw z ~ 1.500..1.538)
            w_gon = (
                gauss(z, 1.515, 0.018)
                * smoothstep(0.016, 0.038, ax)
                * smoothstep(0.036, 0.004, y)
                * smoothstep(-0.078, -0.042, y)
                * neck_fade
            )
            # 2. Chin apex & anterior mandible (z ~ 1.478..1.512, front)
            w_chin = (
                gauss(z, 1.495, 0.0125)
                * smoothstep(0.046, 0.010, ax)
                * smoothstep(-0.030, -0.062, y)
                * neck_fade
                * mouth_guard
            )
            w_chin_x = (
                gauss(z, 1.498, 0.012)
                * smoothstep(0.003, 0.014, ax)
                * smoothstep(0.046, 0.022, ax)
                * smoothstep(-0.034, -0.064, y)
                * neck_fade
            )
            # 3. Lower buccal / cheek contour (z ~ 1.532)
            w_buc = (
                gauss(z, 1.534, 0.020)
                * smoothstep(0.028, 0.056, ax)
                * smoothstep(0.024, -0.022, y)
                * mouth_guard
            )
            # 4. High cheekbone harmony (z ~ 1.556)
            w_chk = (
                gauss(z, 1.556, 0.012)
                * smoothstep(0.044, 0.066, ax)
                * smoothstep(0.018, -0.020, y)
            )

            dx_v = sx * (spec["gonial_dx"] * w_gon + spec["chin_dx"] * w_chin_x + spec["buccal_dx"] * w_buc + spec["cheek_dx"] * w_chk)
            dy_v = spec["chin_dy"] * w_chin
            dz_v = spec["chin_dz"] * w_chin + spec["jaw_z_drop"] * w_gon

            body_co[i] = p0 + Vector((dx_v, dy_v, dz_v))

        _add_shape_key(body_obj, vname, body_co)


# =====================================================================
# 6. EXACT EAR PINNA SHAPE VARIANTS (5 ON BODY, INCLUDING ELVEN EARS!)
# =====================================================================
def _build_ear_variants(body_obj, feat, basis_body):
    """Build 5 bold, clearly noticeable 3D Ear Shape Morph Targets strictly on exact ear pinna vertices!"""
    info = feat["info"]
    ear_sets = [
        (+1.0, info["ear_l_indices"], info["ear_l_socket_indices"]),
        (-1.0, info["ear_r_indices"], info["ear_r_socket_indices"]),
    ]

    ear_centroids = {}
    for side, _e_idx, sock_idx in ear_sets:
        cx = sum(basis_body[i].x for i in sock_idx) / len(sock_idx)
        cy = sum(basis_body[i].y for i in sock_idx) / len(sock_idx)
        cz = sum(basis_body[i].z for i in sock_idx) / len(sock_idx)
        ear_centroids[side] = Vector((cx, cy, cz))

    # Ring weights for the 5 concentric ear rings created in build_ear_on_socket:
    # 0=outer rear base, 1=helix rim peak, 2=scapha trough, 3=antihelix/tragus, 4=concha floor
    ring_base_w = (0.64, 1.00, 0.92, 0.78, 0.56)
    ring_helix_w = (0.58, 1.00, 0.84, 0.56, 0.28)
    # Tightly converged ring weights for the tapering Elven blade tip (eliminates blunt square tip!)
    ring_elven_w = (0.86, 1.00, 0.88, 0.62, 0.30)
    elven_tip_ang = math.radians(126.0)  # upper-rear classic graceful High-Elven tip axis

    for vname, _lbl, spec in EAR_SHAPE_SPECS:
        body_co = [p.copy() for p in basis_body]
        elven = spec["elven_len"]
        for side, e_idx, _sock_idx in ear_sets:
            c = ear_centroids[side]
            # Target graceful High-Elven pointed tip apex for smooth multi-ring convergence
            elven_apex = Vector((c.x + side * 0.0255, c.y + 0.0445, c.z + 0.0365))
            for local_i, vi in enumerate(e_idx):
                p0 = basis_body[vi]
                rx = side * (p0.x - c.x)  # outward lateral protrusion from skull socket
                ry = p0.y - c.y           # +rear / -front
                rz = p0.z - c.z           # +upper helix / -lower earlobe

                ring_idx = min(4, local_i // 12)
                w_ring = ring_base_w[ring_idx]
                w_helix = ring_helix_w[ring_idx]

                # Exact polar angle around ear (0=front, +pi/2=top, +pi=rear, -pi/2=bottom)
                ang = math.atan2(rz, -ry)
                lobe_w = smoothstep(-0.002, -0.017, rz)
                top_w = smoothstep(+0.004, +0.019, rz)
                rear_w = smoothstep(-0.005, +0.010, ry)

                dx_out = (
                    (rx * (spec["flare_x"] - 1.0) + spec["dx_rear"] * w_helix) * (0.30 + 0.70 * rear_w)
                    + spec["lobe_dx"] * lobe_w
                    + spec["top_dx"] * top_w
                )
                dy_ear = ry * (spec["scale_y"] - 1.0) + spec["lobe_dy"] * lobe_w
                dz_ear = rz * (spec["scale_z"] - 1.0) + spec["lobe_dz"] * lobe_w + spec["top_dz"] * top_w

                p_new = Vector((p0.x + side * dx_out * w_ring, p0.y + dy_ear * w_ring, p0.z + dz_ear * w_ring))

                if elven > 0.0:
                    # Graceful, finely pointed High-Elven ear (smooth curved edges converging to a dainty apex!)
                    d_ang = ((ang - elven_tip_ang + math.pi) % (2.0 * math.pi)) - math.pi
                    ad = abs(d_ang)
                    # Smooth lotus-leaf / elf-blade curve peaking sharply at upper-rear apex (k=6)
                    tip_sharp = math.exp(-0.5 * (ad / 0.24) ** 2)
                    tip_mid = math.exp(-0.5 * (ad / 0.50) ** 2)
                    w_elv = ring_elven_w[ring_idx]

                    # Sweep outer contour smoothly into elven_apex so rings 0/1/2 taper cleanly to a point (ZERO blunt tab!)
                    t_converge = (0.72 * (tip_sharp ** 1.35) + 0.28 * tip_mid) * w_elv * elven
                    # Keep subtle natural blade thickness (ring0 slightly behind, ring2 slightly recessed in scapha)
                    ring_offset = (
                        Vector((-side * 0.0014, -0.0020, -0.0016)),  # ring 0: sleek tapered rear edge
                        Vector((0.0, 0.0, 0.0)),                     # ring 1: exact outer pointed apex!
                        Vector((-side * 0.0018, -0.0024, -0.0018)),  # ring 2: sculpted inner scapha groove
                        Vector((-side * 0.0022, -0.0038, -0.0028)),  # ring 3: antihelix ridge
                        Vector((-side * 0.0020, -0.0040, -0.0030)),  # ring 4: concha floor
                    )[ring_idx]
                    p_target = elven_apex + ring_offset * (0.45 + 0.55 * (1.0 - tip_sharp))
                    p_new = p_new.lerp(p_target, min(0.95, t_converge))

                # Ensure every ear ring stays cleanly outside the curving temporal skull (ZERO skull sink or crease!)
                min_x_off = (0.0026, 0.0042, 0.0034, 0.0028, 0.0018)[ring_idx]
                if side * (p_new.x - c.x) < min_x_off:
                    p_new.x = c.x + side * min_x_off

                body_co[vi] = p_new

        _add_shape_key(body_obj, vname, body_co)


def _build_facial_hair_sync_morphs(body_obj, basis_body, facial_hair):
    """Build 10 synchronized Jaw_* + Mouth_* Morph Targets on every FacialHair_* mesh (zero skin clip!)."""
    if facial_hair is None:
        return
    fh_objs = facial_hair["meshes"]
    if not fh_objs:
        return

    bme = body_obj.data
    bme.calc_loop_triangles()
    b_tris_all = [tuple(t.vertices) for t in bme.loop_triangles]

    z_min = H["neck_join_z"] - 0.04
    mz = H["mouth_z"]
    mw = H["mouth_hw"]
    cz = H["chin_z"]

    tris_up, tris_lo, tris_head = [], [], []
    for tri in b_tris_all:
        p0, p1, p2 = basis_body[tri[0]], basis_body[tri[1]], basis_body[tri[2]]
        if max(p0.z, p1.z, p2.z) < z_min:
            continue
        tris_head.append(tri)
        cx = (p0.x + p1.x + p2.x) / 3.0
        cz_t = (p0.z + p1.z + p2.z) / 3.0
        if abs(cx) > mw + 0.008:
            tris_up.append(tri)
            tris_lo.append(tri)
        else:
            if cz_t >= mz + 0.0004:
                tris_up.append(tri)
            if cz_t <= mz - 0.0004:
                tris_lo.append(tri)

    bvh_up = BVHTree.FromPolygons(basis_body, tris_up, all_triangles=True)
    bvh_lo = BVHTree.FromPolygons(basis_body, tris_lo, all_triangles=True)
    bvh_basis_head = BVHTree.FromPolygons(basis_body, tris_head, all_triangles=True)

    chin_target = Vector((0.0, H["chin_y"], cz))
    chin_ref_vi = min(range(len(basis_body)), key=lambda i: (basis_body[i] - chin_target).length)

    fh_bindings = {}
    for fh_obj in fh_objs:
        me = fh_obj.data
        basis_fh = [v.co.copy() for v in me.vertices]
        reg_attr = me.attributes.get("fh_region")
        if reg_attr is not None:
            reg_vals = [0.0] * len(basis_fh)
            reg_attr.data.foreach_get("value", reg_vals)
        else:
            reg_vals = [1.0 if p.z >= mz else -1.0 for p in basis_fh]

        binds = []
        for idx, p0 in enumerate(basis_fh):
            reg = reg_vals[idx]
            loc_h, nor_h, _, _ = bvh_basis_head.find_nearest(p0)
            base_clear = (p0 - loc_h).dot(nor_h.normalized()) if loc_h is not None else 0.005
            bvh_use, tris_use = (bvh_up, tris_up) if reg > 0.0 else (bvh_lo, tris_lo)
            _, _, tri_idx, _ = bvh_use.find_nearest(p0)
            if tri_idx is not None:
                i0, i1, i2 = tris_use[tri_idx]
                d0 = 1.0 / ((p0 - basis_body[i0]).length + 1e-5)
                d1 = 1.0 / ((p0 - basis_body[i1]).length + 1e-5)
                d2 = 1.0 / ((p0 - basis_body[i2]).length + 1e-5)
                ds = d0 + d1 + d2
                w3 = ((i0, d0 / ds), (i1, d1 / ds), (i2, d2 / ds))
            else:
                w3 = ((chin_ref_vi, 1.0),)
            binds.append((reg, base_clear, w3))
        fh_bindings[fh_obj] = (basis_fh, binds)

    sk_body = body_obj.data.shape_keys.key_blocks
    for mname in ALL_FACIAL_HAIR_MORPHS:
        kb_b = sk_body[mname]
        morph_body = [kb_b.data[i].co.copy() for i in range(len(basis_body))]
        deltas = [morph_body[i] - basis_body[i] for i in range(len(basis_body))]
        chin_delta = deltas[chin_ref_vi]
        bvh_morph_head = BVHTree.FromPolygons(morph_body, tris_head, all_triangles=True)

        for fh_obj in fh_objs:
            basis_fh, binds = fh_bindings[fh_obj]
            new_co = []
            for p0, (reg, base_clear, w3) in zip(basis_fh, binds):
                dv = Vector((0.0, 0.0, 0.0))
                for vi, fac in w3:
                    dv += deltas[vi] * fac
                if reg <= -1.5:
                    t_hang = smoothstep(cz - 0.012, cz - 0.060, p0.z)
                    dv = dv.lerp(chin_delta, t_hang)
                p1 = p0 + dv
                if reg > -1.5 and base_clear > 0.00055:
                    min_c = min(base_clear * 0.92, 0.0010)
                    loc_m, nor_m, _, _ = bvh_morph_head.find_nearest(p1)
                    if loc_m is not None:
                        nn_m = nor_m.normalized()
                        if (p1 - loc_m).dot(nn_m) < min_c:
                            p1 = loc_m + nn_m * min_c
                new_co.append(p1)
            _add_shape_key(fh_obj, mname, new_co)


# =====================================================================
# MASTER BUILDER & RUNTIME TOGGLE API
# =====================================================================
def build_all_facial_variants(body_obj, feat, facial_hair=None):
    """Build all 40 toggleable facial variations (30 morphs + 5 KHR Eye Colors + 5 Facial Hair styles!)."""
    basis_body = [v.co.copy() for v in body_obj.data.vertices]

    _build_eye_shape_variants(body_obj, feat, basis_body)
    _build_mouth_shape_variants(body_obj, feat, basis_body)
    _build_eyebrow_variants(body_obj, feat, basis_body)
    _build_nose_variants(body_obj, feat, basis_body)
    _build_jaw_variants(body_obj, feat, basis_body)
    _build_ear_variants(body_obj, feat, basis_body)
    _build_facial_hair_sync_morphs(body_obj, basis_body, facial_hair)

    reset_facial_variants(body_obj, feat, facial_hair=facial_hair)
    fh_n = len(facial_hair["meshes"]) if facial_hair is not None else 0
    fh_m = len(ALL_FACIAL_HAIR_MORPHS) if facial_hair is not None else 0
    print(
        f"[variants] Built {35 + fh_n} toggleable facial variations: "
        f"Body={len(body_obj.data.shape_keys.key_blocks) - 1} morphs, "
        f"Eyes={len(feat['eye_l'].data.shape_keys.key_blocks) - 1} morphs + {len(EYE_COLOR_SPECS)} KHR eye colors, "
        f"Lashes={len(feat['lashes'].data.shape_keys.key_blocks) - 1} morphs, "
        f"Brows={len(feat['brows'].data.shape_keys.key_blocks) - 1} morphs, "
        f"FacialHair={fh_n} styles ({fh_m} Jaw/Mouth sync morphs each)!"
    )


def reset_facial_variants(body_obj, feat, eye_mats=None, facial_hair=None):
    """Reset all facial Morph Targets to 0.0, restore Chestnut-Hazel eyes, and hide all Facial Hair."""
    objs = [body_obj, feat["eye_l"], feat["eye_r"], feat["lashes"], feat["brows"]]
    if facial_hair is not None:
        objs.extend(facial_hair["meshes"])
    for obj in objs:
        sk = obj.data.shape_keys
        if sk:
            for kb in sk.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
    if eye_mats:
        default_mat = eye_mats[EYE_COLOR_SPECS[0][0]]
        feat["eye_l"].data.materials[0] = default_mat
        feat["eye_r"].data.materials[0] = default_mat
    if facial_hair is not None:
        for fh_obj in facial_hair["meshes"]:
            fh_obj.hide_viewport = True
            fh_obj.hide_render = True


def apply_facial_variant(body_obj, feat, variant_name, value=1.0, eye_mats=None, facial_hair=None):
    """Toggle a single facial variation by name (works for Morph Targets, Eye Colors & Facial Hair!)."""
    if eye_mats and variant_name in eye_mats:
        mat = eye_mats[variant_name]
        feat["eye_l"].data.materials[0] = mat
        feat["eye_r"].data.materials[0] = mat
        return True

    if facial_hair is not None and variant_name in facial_hair["by_name"]:
        show = float(value) > 0.5
        for nm, fh_obj in facial_hair["by_name"].items():
            vis = show and (nm == variant_name)
            fh_obj.hide_viewport = not vis
            fh_obj.hide_render = not vis
        return True

    objs = [body_obj, feat["eye_l"], feat["eye_r"], feat["lashes"], feat["brows"]]
    if facial_hair is not None:
        objs.extend(facial_hair["meshes"])
    applied = False
    for obj in objs:
        sk = obj.data.shape_keys
        if sk and variant_name in sk.key_blocks:
            sk.key_blocks[variant_name].value = float(value)
            applied = True
    return applied
