"""Exact anatomical proportions and joint landmarks for Feminine Model v2.1 (<25k tris).

Matched to the current feminine model in the repository (~1.70 m height,
slender hourglass torso, full naturally rounded bust, curvy sculpted hips/glutes,
organic pelvis-to-thigh transition, long graceful legs, delicate arms, and a
pretty bare-faced stylized head with deeply nestled natural eyes), centered
symmetrically on X = 0, standing upright in +Z (soles at Z = 0.000), facing -Y.
"""

import math
import numpy as np
from .math_utils import pchip, smoothstep, gauss

HEIGHT = 1.700

# =====================================================================
# TORSO PROFILE TABLE (z -> hw, front, back, cy, superellipse_exp)
# Coordinate convention: -Y is front, +Y is back, +Z is up.
# =====================================================================
TORSO_PROFILE = [
    #  z,      hw,     front,  back,   cy,      exp
    (0.810,  0.162,  0.076,  0.095,  +0.011,  2.10),  # lower pelvis / pubic arch
    (0.850,  0.171,  0.084,  0.120,  +0.011,  2.14),  # trochanter / rounded lower glute swell
    (0.895,  0.174,  0.086,  0.125,  +0.010,  2.16),  # max hip & glute peak (W=0.348m)
    (0.945,  0.163,  0.085,  0.116,  +0.007,  2.14),  # rounded upper glute curve
    (0.995,  0.141,  0.082,  0.088,  +0.004,  2.10),  # iliac crest
    (1.042,  0.116,  0.079,  0.071,  +0.002,  2.06),  # lower abdomen
    (1.078,  0.101,  0.077,  0.064,  +0.002,  2.05),  # navel
    (1.115,  0.095,  0.076,  0.063,  +0.003,  2.05),  # narrowest waist (W=0.190m)
    (1.155,  0.101,  0.079,  0.072,  +0.007,  2.08),  # lower ribcage
    (1.196,  0.111,  0.084,  0.085,  +0.012,  2.14),  # underbust / inframammary anchor
    (1.238,  0.118,  0.087,  0.095,  +0.016,  2.18),  # lower bust ribcage
    (1.278,  0.125,  0.087,  0.100,  +0.018,  2.20),  # bust core / scapula
    (1.320,  0.132,  0.083,  0.098,  +0.017,  2.22),  # axilla lower
    (1.356,  0.143,  0.075,  0.089,  +0.014,  2.22),  # shoulder mid
    (1.388,  0.145,  0.063,  0.076,  +0.011,  2.18),  # shoulder top / clavicle
    (1.406,  0.110,  0.052,  0.064,  +0.008,  2.10),  # trapezius slope
    (1.420,  0.066,  0.044,  0.054,  +0.007,  2.02),  # neck root
    (1.440,  0.042,  0.038,  0.046,  +0.008,  2.00),  # slender lower neck
    (1.460,  0.039,  0.035,  0.044,  +0.008,  2.00),  # slender mid-upper neck (head join)
]

# Vertical Z placement of the 23 torso rings (bottom -> top, smooth even spacing across hips & bust!)
TORSO_RING_ZS = [
    0.816,  # 0:  pelvis/groin arch (gentle anatomical diagonal slant in torso_point!)
    0.856,  # 1:  low glute / inguinal curve
    0.896,  # 2:  max glute / trochanter
    0.934,  # 3:  upper hip
    0.970,  # 4:  upper glute / pelvic flare
    1.004,  # 5:  iliac crest
    1.040,  # 6:  lower abdomen
    1.076,  # 7:  navel ring
    1.114,  # 8:  narrowest waist
    1.146,  # 9:  lower ribs
    1.174,  # 10: underbust lower
    1.198,  # 11: inframammary crease (breast patch bottom!)
    1.226,  # 12: lower breast swell
    1.258,  # 13: breast apex row
    1.290,  # 14: upper breast slope
    1.322,  # 15: axilla bottom (shoulder opening bottom!)
    1.358,  # 16: axilla mid
    1.394,  # 17: shoulder top / clavicle (shoulder opening top!)
    1.408,  # 18: trapezius shelf lower
    1.422,  # 19: trapezius shelf upper (40 -> 32 quad reduction above!)
    1.436,  # 20: neck base (32 verts)
    1.448,  # 21: lower-mid neck
    1.460,  # 22: upper neck (head stitch boundary!)
]

SHOULDER_RING_START = 15
SHOULDER_RING_END = 17

# =====================================================================
# BREAST PARAMETERS (soft, natural anatomical teardrop bust — zero push-up sphere!)
# =====================================================================
BREAST_X = 0.069          # natural anatomical lateral spacing
BREAST_Z = 1.252          # natural soft gravity-settled apex height
BREAST_PROJECTION = 0.065 # graceful natural B+/C cup projection matching slender frame
BREAST_RX_IN = 0.074      # soft rounded medial slope into natural sternum valley
BREAST_RX_OUT = 0.095     # smooth natural lateral wrap into ribcage
BREAST_RZ_DOWN = 0.060    # soft full rounded teardrop lower pole (zero crease pinch!)
BREAST_RZ_UP = 0.112      # long, silky gradual upper-chest slope (zero bolted-on top shelf!)

# =====================================================================
# LEG PROFILE (strictly ascending Z -> seamless organic hip-to-thigh sweep!)
# z -> (cx, cy, rx_in, rx_out, ry_front, ry_back, exp)
# =====================================================================
LEG_PROFILE = [
    #  z,      cx,     cy,      rx_in,  rx_out, ry_f,   ry_b,   exp
    (0.084,  0.068,  +0.032,  0.028,  0.029,  0.038,  0.040,  2.02),  # malleoli
    (0.112,  0.068,  +0.031,  0.026,  0.027,  0.034,  0.036,  2.00),  # delicate ankle
    (0.175,  0.068,  +0.029,  0.028,  0.030,  0.034,  0.037,  2.00),  # slender lower shin
    (0.255,  0.068,  +0.027,  0.035,  0.039,  0.039,  0.047,  2.00),  # lower calf taper
    (0.335,  0.069,  +0.026,  0.046,  0.051,  0.044,  0.061,  2.02),  # sculpted gastrocnemius peak
    (0.390,  0.070,  +0.022,  0.044,  0.050,  0.046,  0.057,  2.02),  # upper calf curve
    (0.445,  0.071,  +0.015,  0.039,  0.044,  0.047,  0.048,  2.00),  # below knee narrow
    (0.488,  0.072,  +0.012,  0.041,  0.045,  0.050,  0.046,  2.02),  # sculpted feminine knee
    (0.545,  0.074,  +0.010,  0.045,  0.051,  0.055,  0.052,  2.00),  # suprapatellar taper
    (0.620,  0.077,  +0.007,  0.054,  0.063,  0.065,  0.063,  2.00),  # sleek tapered mid-thigh
    (0.700,  0.080,  +0.007,  0.066,  0.075,  0.075,  0.075,  2.02),  # mid-upper thigh (continuous outer sweep!)
    (0.765,  0.082,  +0.009,  0.075,  0.083,  0.081,  0.085,  2.04),  # upper thigh (flows seamlessly into hip!)
    (0.810,  0.084,  +0.011,  0.079,  0.087,  0.083,  0.097,  2.08),  # upper hip-thigh root (x_out=0.171!)
    (0.865,  0.085,  +0.011,  0.081,  0.090,  0.085,  0.115,  2.14),  # trochanter / lower glute blend (x_out=0.175!)
]

# Smooth upper-thigh transition rings so pelvis flows continuously into sculpted thighs!
LEG_RING_ZS = [
    0.794, 0.766, 0.734, 0.696, 0.652, 0.602, 0.550,
    0.510, 0.488, 0.460,  # 3 crisp knee deformation loops
    0.422, 0.382, 0.340, 0.292, 0.238, 0.184, 0.145, 0.112, 0.084,
]

# =====================================================================
# ARM PROFILE (left arm in T-pose along +X, mirrored for right)
# x -> (cy, cz, ry_front, ry_back, rz_up, rz_down, exp)
# =====================================================================
ARM_PROFILE = [
    #  x,      cy,      cz,     ry_f,   ry_b,   rz_u,   rz_d,   exp
    (0.145,  +0.014,  1.362,  0.044,  0.048,  0.044,  0.042,  2.08),  # deltoid root
    (0.178,  +0.015,  1.362,  0.041,  0.045,  0.041,  0.039,  2.06),  # deltoid cap
    (0.220,  +0.017,  1.360,  0.036,  0.040,  0.036,  0.036,  2.02),  # deltoid insertion
    (0.275,  +0.018,  1.358,  0.036,  0.039,  0.035,  0.037,  2.00),  # bicep / tricep mid
    (0.325,  +0.020,  1.356,  0.032,  0.035,  0.031,  0.033,  2.00),  # above elbow
    (0.352,  +0.022,  1.355,  0.031,  0.035,  0.030,  0.031,  2.02),  # elbow joint
    (0.380,  +0.019,  1.355,  0.034,  0.035,  0.033,  0.032,  2.02),  # proximal forearm
    (0.415,  +0.015,  1.355,  0.034,  0.034,  0.032,  0.031,  2.02),  # brachioradialis peak
    (0.465,  +0.011,  1.354,  0.028,  0.028,  0.026,  0.025,  2.00),  # mid-distal forearm
    (0.512,  +0.008,  1.353,  0.024,  0.024,  0.020,  0.020,  2.00),  # pre-wrist (16->12 transition!)
    (0.542,  +0.006,  1.352,  0.023,  0.023,  0.017,  0.017,  2.04),  # wrist joint
]

ARM_RING_XS = [
    0.160, 0.185, 0.215, 0.250, 0.285, 0.318,
    0.338, 0.352, 0.368,  # 3 crisp elbow deformation loops
    0.395, 0.425, 0.460, 0.492, 0.516, 0.542,
]

# =====================================================================
# HEAD & FACE LANDMARKS (pretty, natural, bare-faced feminine beauty!)
# =====================================================================
HEAD = dict(
    neck_join_z=1.460,
    chin_z=1.496,          # delicate soft feminine oval-heart chin
    chin_y=-0.0755,        # poised soft chin in classic E-line harmony beneath plush lips
    mouth_z=1.522,         # balanced 2.6 cm youthful chin height
    mouth_y=-0.0806,       # graceful forward lip fullness in side & 3/4 profile!
    mouth_hw=0.0210,       # 42.0 mm soft, pretty natural feminine mouth
    nose_base_z=1.539,     # delicate short 1.7 cm philtrum
    nose_tip_z=1.547,      # softly rounded cute petite feminine nose tip
    nose_tip_y=-0.0906,    # refined rounded projection (~12.8 mm from bridge)
    nose_bridge_z=1.576,
    nose_bridge_y=-0.0785,
    eye_z=1.5740,          # youthful classic beauty eye line (~43% from chin -> zero long midface!)
    eye_x=0.0300,          # 60.0 mm classic Rule-of-Fifths feminine IPD
    eye_y=-0.0626,         # deeply nestled inside brow & orbital rim (cornea ~8 mm behind brow!)
    eye_r=0.0124,          # natural 24.8 mm anatomical eyeball with realistic ~10.7 mm iris!
    eye_in_x=0.0181,       # inner canthus X (strictly lateral of c0=2 at 10.5 deg -> ZERO inner crease!)
    eye_out_x=0.0423,      # outer canthus X (24.2 mm pretty almond width -> crisp white sclera on both sides!)
    eye_tilt=0.0020,       # subtle pretty feminine outer lift
    eye_top_h=0.0058,      # natural upper lid gently kissing top ~15% of realistic iris!
    eye_bot_h=0.0046,      # gentle lower lid kissing bottom of iris
    brow_z=1.5910,         # graceful open brow arch framing larger soulful eyes!
    forehead_z=1.628,
    crown_z=1.676,         # compact, naturally rounded feminine cranium
    head_hw=0.0725,        # 145.0 mm sleek soft heart-oval cheekbone width
    head_back_y=0.095,     # full rounded occiput
    jaw_angle_x=0.045,
    jaw_angle_y=-0.006,
    jaw_angle_z=1.520,
    ear_x=0.069,
    ear_y=0.010,
    ear_z_mid=1.563,
    ear_h=0.044,
)

# =====================================================================
# MIXAMO-COMPATIBLE SKELETON JOINT POSITIONS (T-Pose, meters)
# =====================================================================
BONE_JOINTS = {
    "Hips":          (0.000, +0.010, 0.915),
    "Spine":         (0.000, +0.005, 1.035),
    "Spine1":        (0.000, +0.008, 1.155),
    "Spine2":        (0.000, +0.015, 1.275),
    "Neck":          (0.000, +0.006, 1.412),
    "Head":          (0.000, +0.004, 1.482),
    "HeadTop_End":   (0.000, +0.005, 1.695),

    "LeftShoulder":  (+0.052, +0.012, 1.368),
    "LeftArm":       (+0.150, +0.014, 1.362),
    "LeftForeArm":   (+0.352, +0.022, 1.355),
    "LeftHand":      (+0.542, +0.006, 1.352),

    "LeftUpLeg":     (+0.080, +0.011, 0.875),
    "LeftLeg":       (+0.072, +0.012, 0.488),
    "LeftFoot":      (+0.068, +0.032, 0.084),
    "LeftToeBase":   (+0.069, -0.092, 0.016),
    "LeftToe_End":   (+0.070, -0.148, 0.010),

    "jaw":           (0.000, -0.006, 1.542),
    "eye.L":         (HEAD["eye_x"], HEAD["eye_y"], HEAD["eye_z"]),
}


def sample_torso(z):
    zs = [p[0] for p in TORSO_PROFILE]
    return tuple(pchip(zs, [p[k] for p in TORSO_PROFILE], z) for k in range(1, 6))


def sample_leg(z):
    zs = [p[0] for p in LEG_PROFILE]
    return tuple(pchip(zs, [p[k] for p in LEG_PROFILE], z) for k in range(1, 8))


def sample_arm(x):
    xs = [p[0] for p in ARM_PROFILE]
    return tuple(pchip(xs, [p[k] for p in ARM_PROFILE], x) for k in range(1, 8))
