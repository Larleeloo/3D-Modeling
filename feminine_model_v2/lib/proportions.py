"""Exact anatomical proportions and joint landmarks for Feminine Model v2.

Matched to the current feminine model in the repository (~1.70 m height,
slender hourglass torso, full bust, curvy hips/glutes, long graceful legs,
delicate arms, stylized expressive head), centered symmetrically on X = 0,
standing upright in +Z (soles at Z = 0.000), facing -Y (+X = character's left).
"""

import math
import numpy as np
from .math_utils import pchip, smoothstep, gauss

HEIGHT = 1.700

# =====================================================================
# TORSO PROFILE TABLE (z -> hw, front, back, cy, superellipse_exp)
# Coordinate convention: -Y is front, +Y is back, +Z is up.
# cy shifts section center along Y (+Y = backward, -Y = forward) for S-curve!
# =====================================================================
# Landmarks:
#   0.830  pelvis floor / gluteal fold
#   0.905  max hip & glute projection (W=0.340m, D=0.214m)
#   0.995  high hip / iliac crest (W=0.300m)
#   1.070  navel / lower waist (W=0.214m)
#   1.115  narrowest waist (W=0.194m, D=0.144m)
#   1.198  underbust / ribcage (W=0.212m)
#   1.265  bust torso core (breasts sculpted smoothly on top)
#   1.345  axilla / upper chest
#   1.385  clavicle / shoulder cap
#   1.405  trapezius base
#   1.465  upper neck (stitches seamlessly to head base ring)
TORSO_PROFILE = [
    #  z,      hw,     front,  back,   cy,      exp
    (0.820,  0.165,  0.078,  0.095,  +0.011,  2.15),  # matches upper thigh outer edge seamlessly!
    (0.858,  0.170,  0.084,  0.114,  +0.011,  2.18),
    (0.900,  0.172,  0.085,  0.123,  +0.010,  2.18),  # max hip & glute peak (W=0.344m)
    (0.950,  0.162,  0.085,  0.110,  +0.007,  2.15),
    (0.998,  0.143,  0.083,  0.088,  +0.004,  2.12),  # iliac crest
    (1.042,  0.118,  0.080,  0.071,  +0.002,  2.08),
    (1.078,  0.102,  0.078,  0.065,  +0.002,  2.06),  # navel
    (1.115,  0.096,  0.077,  0.064,  +0.003,  2.06),  # narrowest waist (W=0.192m)
    (1.155,  0.102,  0.080,  0.073,  +0.007,  2.10),
    (1.198,  0.111,  0.085,  0.085,  +0.012,  2.16),  # underbust
    (1.240,  0.118,  0.088,  0.095,  +0.016,  2.20),
    (1.280,  0.124,  0.088,  0.100,  +0.018,  2.22),  # bust core / scapula
    (1.320,  0.131,  0.084,  0.098,  +0.017,  2.25),  # axilla lower
    (1.355,  0.143,  0.075,  0.089,  +0.014,  2.26),  # shoulder mid
    (1.385,  0.145,  0.063,  0.077,  +0.011,  2.22),  # shoulder top / clavicle
    (1.404,  0.110,  0.054,  0.065,  +0.008,  2.12),  # trapezius slope
    (1.418,  0.070,  0.048,  0.055,  +0.006,  2.04),  # neck root
    (1.438,  0.045,  0.044,  0.048,  +0.004,  2.00),  # lower neck
    (1.460,  0.042,  0.042,  0.045,  +0.002,  2.00),  # mid-upper neck (head join)
]

# Vertical Z placement of the torso rings (bottom -> top)
TORSO_RING_ZS = [
    0.832,  # 0: pelvis bottom / crotch ring
    0.862,  # 1: low glute
    0.896,  # 2: max glute / hip lower
    0.932,  # 3: max hip upper
    0.970,  # 4: upper glute / pelvic flare
    1.008,  # 5: iliac crest
    1.045,  # 6: lower abdomen
    1.078,  # 7: navel ring
    1.114,  # 8: narrowest waist
    1.148,  # 9: lower ribs
    1.182,  # 10: underbust lower
    1.204,  # 11: inframammary crease (breast bottom row)
    1.234,  # 12: lower breast
    1.264,  # 13: breast apex row
    1.294,  # 14: upper breast slope
    1.322,  # 15: axilla bottom (arm hole bottom edge!)
    1.358,  # 16: axilla mid
    1.394,  # 17: shoulder top / clavicle (arm hole top edge!)
    1.408,  # 18: trapezius shelf lower
    1.420,  # 19: trapezius shelf upper (32 -> 24 quad reduction above!)
    1.434,  # 20: neck base (24 verts)
    1.448,  # 21: lower-mid neck
    1.460,  # 22: upper neck (head stitch boundary!)
]

SHOULDER_RING_START = 15
SHOULDER_RING_END = 17

# =====================================================================
# BREAST PARAMETERS (sculpted analytically + circularized quad loops)
# =====================================================================
BREAST_X = 0.062        # apex lateral offset (symmetrical ±X)
BREAST_Z = 1.258        # apex height
BREAST_PROJECTION = 0.060  # full natural teardrop forward projection
BREAST_RX_IN = 0.056    # medial half-width (full cleavage curve without crossing midline)
BREAST_RX_OUT = 0.066   # lateral half-width
BREAST_RZ_DOWN = 0.056  # lower pole down to inframammary fold (z ~ 1.202)
BREAST_RZ_UP = 0.092    # smooth upper chest slope

# =====================================================================
# LEG PROFILE (left leg, X > 0, mirrored for right)
# z -> (cx, cy, rx_in, rx_out, ry_front, ry_back, exp)
# =====================================================================
LEG_PROFILE = [
    #  z,      cx,     cy,      rx_in,  rx_out, ry_f,   ry_b,   exp
    (0.832,  0.083,  +0.011,  0.072,  0.084,  0.081,  0.095,  2.14),  # seamless hip-thigh join (outer=0.167)
    (0.780,  0.082,  +0.010,  0.068,  0.082,  0.080,  0.086,  2.10),  # upper thigh (outer=0.164)
    (0.700,  0.079,  +0.008,  0.059,  0.074,  0.073,  0.075,  2.06),  # mid-upper thigh
    (0.600,  0.076,  +0.008,  0.050,  0.061,  0.062,  0.062,  2.03),  # mid-lower thigh
    (0.515,  0.074,  +0.011,  0.044,  0.051,  0.053,  0.051,  2.02),  # above knee
    (0.485,  0.073,  +0.012,  0.043,  0.047,  0.051,  0.048,  2.04),  # knee patella
    (0.450,  0.072,  +0.015,  0.041,  0.046,  0.048,  0.049,  2.02),  # below knee
    (0.395,  0.071,  +0.022,  0.045,  0.051,  0.047,  0.056,  2.04),  # upper calf
    (0.340,  0.070,  +0.025,  0.047,  0.052,  0.045,  0.060,  2.04),  # max gastrocnemius
    (0.260,  0.069,  +0.026,  0.037,  0.041,  0.040,  0.048,  2.02),  # lower calf taper
    (0.180,  0.068,  +0.028,  0.029,  0.032,  0.035,  0.039,  2.00),  # supramalleolar
    (0.110,  0.068,  +0.030,  0.027,  0.028,  0.035,  0.037,  2.00),  # slender ankle
    (0.085,  0.068,  +0.032,  0.029,  0.030,  0.039,  0.041,  2.02),  # malleoli
]

LEG_RING_ZS = [
    0.802, 0.765, 0.720, 0.665, 0.605, 0.550,
    0.512, 0.485, 0.460,  # 3 crisp knee deformation loops!
    0.422, 0.382, 0.340, 0.292, 0.238, 0.182, 0.132, 0.102, 0.084,
]

# =====================================================================
# ARM PROFILE (left arm in T-pose along +X, mirrored for right)
# x -> (cy, cz, ry_front, ry_back, rz_up, rz_down, exp)
# =====================================================================
ARM_PROFILE = [
    #  x,      cy,      cz,     ry_f,   ry_b,   rz_u,   rz_d,   exp
    (0.145,  +0.014,  1.362,  0.044,  0.048,  0.044,  0.042,  2.10),  # deltoid root
    (0.178,  +0.015,  1.362,  0.041,  0.045,  0.041,  0.039,  2.08),  # deltoid cap
    (0.220,  +0.017,  1.360,  0.036,  0.040,  0.036,  0.036,  2.04),  # deltoid insertion
    (0.275,  +0.018,  1.358,  0.036,  0.039,  0.035,  0.037,  2.02),  # bicep / tricep mid
    (0.325,  +0.020,  1.356,  0.032,  0.035,  0.031,  0.033,  2.02),  # above elbow
    (0.352,  +0.022,  1.355,  0.031,  0.035,  0.030,  0.031,  2.04),  # elbow joint
    (0.380,  +0.019,  1.355,  0.034,  0.035,  0.033,  0.032,  2.04),  # proximal forearm
    (0.415,  +0.015,  1.355,  0.034,  0.034,  0.032,  0.031,  2.04),  # brachioradialis peak
    (0.465,  +0.011,  1.354,  0.028,  0.028,  0.026,  0.025,  2.02),  # mid-distal forearm
    (0.510,  +0.008,  1.353,  0.024,  0.024,  0.020,  0.020,  2.02),  # pre-wrist
    (0.540,  +0.006,  1.352,  0.023,  0.023,  0.017,  0.017,  2.05),  # wrist joint
]

ARM_RING_XS = [
    0.160, 0.185, 0.215, 0.250, 0.285, 0.318,
    0.338, 0.352, 0.368,  # 3 crisp elbow deformation loops!
    0.395, 0.425, 0.460, 0.495, 0.525, 0.542,
]

# =====================================================================
# HEAD & FACE LANDMARKS (stylized non-Pixar, expressive feminine face)
# =====================================================================
HEAD = dict(
    neck_join_z=1.460,
    chin_z=1.491,          # compact graceful chin (head height = 19.5 cm, width = 15.0 cm -> ratio 1.30!)
    chin_y=-0.077,         # poised forward feminine chin aligned gently under lower lip
    mouth_z=1.522,         # 3.1 cm above chin
    mouth_y=-0.0790,
    mouth_hw=0.0205,       # 41 mm refined plush feminine mouth
    nose_base_z=1.538,     # short delicate 1.6 cm philtrum
    nose_tip_z=1.548,      # delicate softly rounded feminine nose tip
    nose_tip_y=-0.0955,
    nose_bridge_z=1.583,
    nose_bridge_y=-0.079,
    eye_z=1.582,           # classic ~47% youthful midpoint between chin (1.491) & crown (1.686)!
    eye_x=0.0315,          # 63 mm IPD
    eye_y=-0.0620,         # nestled cleanly behind rounded brow & forehead (-0.084)
    eye_r=0.0142,          # expressive stylized eyeball (not Pixar huge, crisp & lively!)
    eye_in_x=0.0165,       # inner canthus X
    eye_out_x=0.0470,      # outer canthus X (30.5 mm expressive almond width!)
    eye_tilt=0.0030,       # graceful almond outer lift
    eye_top_h=0.0074,      # expressive open almond upper arch (overlaps top of iris!)
    eye_bot_h=0.0056,      # graceful curved lower lid
    brow_z=1.602,
    forehead_z=1.638,
    crown_z=1.686,         # compact rounded cranium (with hair crown total height = 1.70 m!)
    head_hw=0.0750,        # 150 mm graceful cranial/cheekbone width
    head_back_y=0.098,     # full rounded occiput
    jaw_angle_x=0.044,
    jaw_angle_y=-0.006,
    jaw_angle_z=1.520,
    ear_x=0.071,
    ear_y=0.010,
    ear_z_mid=1.568,
    ear_h=0.049,
)

# =====================================================================
# MIXAMO-COMPATIBLE SKELETON LANDMARKS (meters, Z-up, facing -Y, +X=left)
# =====================================================================
BONE_JOINTS = {
    "Hips":          (0.000, +0.010, 0.960),
    "Spine":         (0.000, +0.008, 1.045),
    "Spine1":        (0.000, +0.006, 1.145),
    "Spine2":        (0.000, +0.014, 1.255),
    "Neck":          (0.000, +0.008, 1.398),
    "Head":          (0.000, +0.004, 1.474),
    "HeadTop_End":   (0.000, +0.002, 1.698),

    # Left Arm (mirrored for Right)
    "LeftShoulder":  (0.042, +0.012, 1.372),
    "LeftArm":       (0.138, +0.014, 1.362),
    "LeftForeArm":   (0.352, +0.022, 1.355),
    "LeftHand":      (0.542, +0.006, 1.352),

    # Left Leg (mirrored for Right)
    "LeftUpLeg":     (0.088, +0.010, 0.935),
    "LeftLeg":       (0.073, +0.012, 0.485),
    "LeftFoot":      (0.069, +0.030, 0.092),
    "LeftToeBase":   (0.069, -0.082, 0.018),
    "LeftToe_End":   (0.069, -0.148, 0.010),

    # Secondary & Face anchors
    "jig_breast.L":  (BREAST_X, -0.085, BREAST_Z),
    "eye.L":         (HEAD["eye_x"], HEAD["eye_y"], HEAD["eye_z"]),
    "jaw":           (0.000, -0.010, 1.534),
}


def sample_torso(z):
    """Evaluate smooth torso section parameters at height z."""
    arr = np.array(TORSO_PROFILE, dtype=np.float64)
    zs = arr[:, 0]
    hw = pchip(zs, arr[:, 1], z)
    f = pchip(zs, arr[:, 2], z)
    b = pchip(zs, arr[:, 3], z)
    cy = pchip(zs, arr[:, 4], z)
    exp = pchip(zs, arr[:, 5], z)
    return hw, f, b, cy, exp


def sample_leg(z):
    """Evaluate smooth left-leg section parameters at height z."""
    arr = np.array(LEG_PROFILE[::-1], dtype=np.float64)  # ascending z
    zs = arr[:, 0]
    return tuple(pchip(zs, arr[:, k], z) for k in range(1, 8))


def sample_arm(x):
    """Evaluate smooth left-arm section parameters at distance x."""
    arr = np.array(ARM_PROFILE, dtype=np.float64)
    xs = arr[:, 0]
    return tuple(pchip(xs, arr[:, k], x) for k in range(1, 8))
