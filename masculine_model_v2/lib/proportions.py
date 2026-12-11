"""Exact anatomical proportions and joint landmarks for Masculine Model v2 (<25k tris).

Matched to the current masculine model in the repository (`lobby_masculine.glb`,
~1.79-1.80 m height, ~1.60 m wingspan, broad athletic V-taper shoulders & sculpted
pectoral chest, trim athletic waist, narrow compact hips & glutes, strong straight
masculine legs, muscular arms & sturdy hands, thick athletic neck, and a handsome
clean-shaven stylized head matching `feminine_model_v2`'s exact artistic style).

Coordinate convention: centered symmetrically on X = 0, standing upright in +Z
(soles at Z = 0.000), facing -Y (+X is character's Left, -X is Right).
"""

import math
import numpy as np
from .math_utils import pchip, smoothstep, gauss

HEIGHT = 1.800

# =====================================================================
# TORSO PROFILE TABLE (z -> hw, front, back, cy, superellipse_exp)
# Broad athletic V-taper shoulders/chest -> trim waist -> compact male hips!
# =====================================================================
TORSO_PROFILE = [
    #  z,      hw,     front,  back,   cy,      exp
    (0.848,  0.149,  0.088,  0.098,  +0.010,  2.14),  # lower pelvis / pubic arch
    (0.892,  0.155,  0.094,  0.114,  +0.011,  2.18),  # trochanter / compact athletic lower glute
    (0.935,  0.156,  0.096,  0.118,  +0.011,  2.20),  # max hip & athletic glute peak (W=0.312m)
    (0.985,  0.150,  0.095,  0.110,  +0.010,  2.18),  # upper glute / pelvic rim
    (1.035,  0.141,  0.093,  0.094,  +0.008,  2.16),  # iliac crest / boxer waistband
    (1.080,  0.133,  0.092,  0.084,  +0.006,  2.14),  # lower abdomen / oblique line
    (1.118,  0.128,  0.092,  0.080,  +0.006,  2.14),  # navel
    (1.162,  0.124,  0.092,  0.080,  +0.007,  2.15),  # narrowest athletic waist (W=0.248m)
    (1.208,  0.134,  0.096,  0.088,  +0.010,  2.20),  # lower ribcage / serratus flare
    (1.252,  0.150,  0.103,  0.099,  +0.014,  2.25),  # lower lat & infrapectoral ribcage
    (1.295,  0.170,  0.108,  0.109,  +0.017,  2.30),  # mid chest / broadening lats
    (1.338,  0.186,  0.111,  0.114,  +0.019,  2.34),  # pectoral core / lat peak (W=0.372m)
    (1.372,  0.194,  0.105,  0.111,  +0.018,  2.34),  # axilla lower / upper pec
    (1.410,  0.198,  0.095,  0.102,  +0.015,  2.32),  # broad shoulder mid (deltoid root!)
    (1.448,  0.192,  0.080,  0.088,  +0.012,  2.26),  # shoulder top / clavicle shelf
    (1.468,  0.144,  0.066,  0.075,  +0.010,  2.16),  # muscular trapezius slope
    (1.486,  0.086,  0.056,  0.064,  +0.009,  2.06),  # strong neck root
    (1.508,  0.057,  0.052,  0.057,  +0.009,  2.02),  # sturdy lower neck
    (1.530,  0.054,  0.049,  0.055,  +0.008,  2.02),  # athletic mid-upper neck (head join!)
]

# Vertical Z placement of the 23 torso rings (bottom -> top, clean spacing across hips, abs & pecs)
TORSO_RING_ZS = [
    0.854,  # 0:  pelvis/groin arch
    0.896,  # 1:  low glute / inguinal curve
    0.938,  # 2:  max glute / trochanter
    0.980,  # 3:  upper hip
    1.022,  # 4:  iliac crest / waistband
    1.064,  # 5:  lower abdomen / obliques
    1.104,  # 6:  sub-navel
    1.142,  # 7:  navel / mid-abs
    1.178,  # 8:  narrowest athletic waist
    1.216,  # 9:  lower ribcage / serratus
    1.254,  # 10: infrapectoral anchor
    1.284,  # 11: pectoral inferior border (crisp lower pec edge!)
    1.314,  # 12: pectoral lower-mid plate
    1.340,  # 13: pectoral core / nipple row
    1.362,  # 14: upper pectoral / anterior axilla
    1.374,  # 15: axilla bottom (shoulder opening bottom!)
    1.410,  # 16: axilla mid (arm centerline Z = 1.408!)
    1.452,  # 17: shoulder top / clavicle (shoulder opening top!)
    1.468,  # 18: muscular trapezius shelf lower
    1.486,  # 19: trapezius shelf upper (40 -> 32 quad reduction above!)
    1.500,  # 20: neck base (32 verts)
    1.515,  # 21: mid neck (subtle Adam's apple!)
    1.530,  # 22: upper neck (head stitch boundary!)
]

SHOULDER_RING_START = 15
SHOULDER_RING_END = 17

# =====================================================================
# PECTORAL PARAMETERS (sculpted athletic male chest plates — crisp & natural!)
# =====================================================================
PEC_X = 0.090            # lateral center of left/right pectoral plate
PEC_Z = 1.334            # mid-chest height
PEC_PROJECTION = 0.032   # sculpted athletic pectoral fullness (cleanly defined, symmetric!)
PEC_RX_IN = 0.080        # medial reach toward sternum cleft
PEC_RX_OUT = 0.102       # lateral wrap cleanly into anterior deltoid / axilla
PEC_RZ_DOWN = 0.056      # crisp squared-off inferior pectoral border (~z=1.278)
PEC_RZ_UP = 0.090        # smooth clavicular head slope toward collarbone
NIPPLE_X = 0.106         # anatomical male nipple lateral position
NIPPLE_Z = 1.304         # anatomical male nipple height

# =====================================================================
# LEG PROFILE (strictly ascending Z -> strong straight athletic male legs!)
# z -> (cx, cy, rx_in, rx_out, ry_front, ry_back, exp)
# =====================================================================
LEG_PROFILE = [
    #  z,      cx,     cy,      rx_in,  rx_out, ry_f,   ry_b,   exp
    (0.092,  0.074,  +0.032,  0.033,  0.034,  0.044,  0.046,  2.04),  # sturdy malleoli
    (0.124,  0.074,  +0.031,  0.031,  0.032,  0.040,  0.043,  2.02),  # strong athletic ankle
    (0.192,  0.074,  +0.029,  0.034,  0.036,  0.041,  0.046,  2.02),  # lower shin / soleus
    (0.280,  0.074,  +0.027,  0.044,  0.048,  0.047,  0.058,  2.04),  # lower calf taper
    (0.370,  0.075,  +0.025,  0.054,  0.059,  0.053,  0.072,  2.06),  # muscular gastrocnemius peak
    (0.428,  0.076,  +0.021,  0.051,  0.056,  0.055,  0.066,  2.04),  # upper calf curve
    (0.476,  0.077,  +0.015,  0.047,  0.051,  0.056,  0.057,  2.04),  # below knee
    (0.518,  0.078,  +0.012,  0.050,  0.054,  0.060,  0.055,  2.06),  # sculpted athletic male knee
    (0.578,  0.079,  +0.010,  0.056,  0.061,  0.066,  0.061,  2.06),  # vastus medialis / lower quad
    (0.655,  0.080,  +0.008,  0.066,  0.071,  0.076,  0.072,  2.08),  # muscular mid-thigh
    (0.735,  0.081,  +0.008,  0.074,  0.077,  0.084,  0.082,  2.10),  # upper-mid thigh (straight athletic line!)
    (0.802,  0.081,  +0.009,  0.078,  0.078,  0.089,  0.091,  2.12),  # upper thigh (flows cleanly into compact hip)
    (0.850,  0.080,  +0.010,  0.078,  0.078,  0.091,  0.100,  2.14),  # hip-thigh root (x_out=0.158!)
    (0.905,  0.079,  +0.011,  0.077,  0.078,  0.093,  0.112,  2.18),  # trochanter / glute blend (x_out=0.157!)
]

LEG_RING_ZS = [
    0.832, 0.802, 0.768, 0.728, 0.682, 0.630, 0.578,
    0.540, 0.518, 0.488,  # 3 crisp knee deformation loops
    0.448, 0.408, 0.365, 0.314, 0.258, 0.200, 0.158, 0.124, 0.092,
]

# =====================================================================
# ARM PROFILE (left arm in T-pose along +X, mirrored for right)
# Smooth monotonic shoulder-to-deltoid flow (zero upper-arm bump!)
# x -> (cy, cz, ry_front, ry_back, rz_up, rz_down, exp)
# =====================================================================
ARM_PROFILE = [
    #  x,      cy,      cz,     ry_f,   ry_b,   rz_u,   rz_d,   exp
    (0.192,  +0.015,  1.409,  0.056,  0.060,  0.048,  0.050,  2.12),  # deltoid root (top=1.457)
    (0.232,  +0.016,  1.408,  0.054,  0.058,  0.047,  0.048,  2.10),  # smooth rounded deltoid cap
    (0.280,  +0.017,  1.407,  0.048,  0.052,  0.045,  0.046,  2.06),  # deltoid insertion
    (0.335,  +0.019,  1.406,  0.049,  0.052,  0.046,  0.048,  2.04),  # biceps / triceps peak
    (0.388,  +0.021,  1.405,  0.043,  0.045,  0.041,  0.042,  2.04),  # above elbow
    (0.418,  +0.022,  1.405,  0.041,  0.044,  0.039,  0.040,  2.06),  # elbow joint
    (0.452,  +0.019,  1.405,  0.044,  0.045,  0.042,  0.041,  2.06),  # proximal forearm
    (0.492,  +0.015,  1.404,  0.043,  0.043,  0.041,  0.040,  2.06),  # brachioradialis peak
    (0.548,  +0.011,  1.404,  0.035,  0.035,  0.033,  0.032,  2.04),  # mid-distal forearm
    (0.594,  +0.008,  1.404,  0.030,  0.030,  0.026,  0.026,  2.04),  # pre-wrist (16->12 transition!)
    (0.626,  +0.006,  1.404,  0.029,  0.029,  0.022,  0.022,  2.08),  # sturdy male wrist joint
]

ARM_RING_XS = [
    0.204, 0.232, 0.266, 0.304, 0.344, 0.382,
    0.402, 0.418, 0.436,  # 3 crisp elbow deformation loops
    0.466, 0.502, 0.542, 0.576, 0.600, 0.626,
]

# =====================================================================
# HEAD & FACE LANDMARKS (handsome, clean-shaven stylized masculine head!)
# Matches feminine_model_v2 artistic style & lobby_masculine.glb ~1.79 m height!
# =====================================================================
HEAD = dict(
    neck_join_z=1.530,
    chin_z=1.564,          # strong sculpted masculine chin
    chin_y=-0.0865,        # confident projecting chin aligned with masculine E-line
    mouth_z=1.594,         # strong 3.0 cm masculine chin height
    mouth_y=-0.0875,       # firm natural masculine lip plane
    mouth_hw=0.0242,       # 48.4 mm confident masculine mouth
    nose_base_z=1.614,     # balanced 2.0 cm philtrum
    nose_tip_z=1.623,      # straight, crisp defined masculine nose tip
    nose_tip_y=-0.1025,    # sculpted masculine nasal projection (~16.5 mm from bridge)
    nose_bridge_z=1.656,
    nose_bridge_y=-0.0862,
    eye_z=1.6540,          # matches lobby_masculine.glb eye.L z=1.6552!
    eye_x=0.0320,          # 64.0 mm classic masculine Rule-of-Fifths IPD
    eye_y=-0.0680,         # deeply set beneath strong masculine brow ridge!
    eye_r=0.0126,          # natural 25.2 mm eyeball with ~10.6 mm crisp iris
    eye_in_x=0.0198,       # inner canthus X (strictly lateral of c0=2 -> zero inner crease!)
    eye_out_x=0.0444,      # outer canthus X (24.6 mm focused almond width -> clear white sclera!)
    eye_tilt=0.0008,       # subtle poised horizontal-masculine eye axis
    eye_top_h=0.0052,      # focused upper lid framing top ~20% of iris (handsome confident gaze!)
    eye_bot_h=0.0041,      # clean firm lower lid kissing bottom of iris
    brow_z=1.6710,         # strong, lower-set masculine brow ridge!
    forehead_z=1.716,
    crown_z=1.786,         # matches lobby_masculine.glb 1.787 m cranium top!
    head_hw=0.0790,        # 158.0 mm sculptural masculine cheekbone/cranium width
    head_back_y=0.103,     # full balanced masculine occiput
    jaw_angle_x=0.058,     # strong defined masculine gonial jaw angle
    jaw_angle_y=-0.004,
    jaw_angle_z=1.590,
    ear_x=0.076,
    ear_y=0.011,
    ear_z_mid=1.642,
    ear_h=0.048,
)

# =====================================================================
# MIXAMO-COMPATIBLE SKELETON JOINT POSITIONS (T-Pose, meters)
# =====================================================================
BONE_JOINTS = {
    "Hips":          (0.000, +0.010, 0.955),
    "Spine":         (0.000, +0.006, 1.078),
    "Spine1":        (0.000, +0.010, 1.202),
    "Spine2":        (0.000, +0.017, 1.328),
    "Neck":          (0.000, +0.008, 1.472),
    "Head":          (0.000, +0.004, 1.552),
    "HeadTop_End":   (0.000, +0.005, 1.800),

    "LeftShoulder":  (+0.062, +0.014, 1.422),
    "LeftArm":       (+0.188, +0.015, 1.410),
    "LeftForeArm":   (+0.418, +0.022, 1.406),
    "LeftHand":      (+0.626, +0.006, 1.404),

    "LeftUpLeg":     (+0.080, +0.010, 0.916),
    "LeftLeg":       (+0.078, +0.012, 0.518),
    "LeftFoot":      (+0.074, +0.032, 0.092),
    "LeftToeBase":   (+0.075, -0.102, 0.018),
    "LeftToe_End":   (+0.076, -0.162, 0.011),

    "jaw":           (0.000, -0.006, 1.616),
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
