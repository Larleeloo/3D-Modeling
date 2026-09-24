"""Base body: lofted anatomical parts fused with a voxel remesh.

Each body part (torso, limbs, hands, feet, deltoids ...) is lofted from
measured cross-section tables (head and neck come from skull.py), all parts are
joined into one overlapping mesh and fused with a voxel remesh. Taubin
smoothing then softens the unions, and `sculpt.py` adds anatomical detail.

`build_body` returns the body object and a `rig` dictionary describing the
limb axes/frames; the garment builders use it to wrap cloth around limbs.
"""
import math

import numpy as np

from . import loft as L
from .config import SOLE
from .skull import skull_parts
from .util import crease_fill, get_co, join_arrays, log, new_mesh_object, taubin_smooth, voxel_remesh


# ---------------------------------------------------------------------------
# Part definitions (left side, +X). Right side is mirrored.
# ---------------------------------------------------------------------------
TORSO_Z0, TORSO_Z1 = 0.785, 1.480

# Feminine hourglass: narrow, sloped shoulders, a narrow ribcage, a high, slim
# waist and a wide pelvis (hips wider than the shoulders). The breasts and
# glutes are added by sculpt.py.
# Posture (side view): a natural S-curve - the lower back arches in (deepest
# at the waist), the upper back rounds out over the shoulder blades (fullest
# around the bust line) and curves forward again into a forward-leaning neck,
# and the lower ribs lift slightly forward, so the chest is open. The neck
# stays a slim column down to the collarbones; only there do the trapezius
# slopes flare out into the shoulders.
# proportions.lift_torso later raises the torso by TORSO_LIFT relative to the
# head (shorter neck, longer legs).
# Landmarks: crotch 0.80 | hip (widest) 0.87 | iliac crest 0.975 | navel 1.075
#            waist 1.11 | underbust 1.20 | bust 1.27 | armpit 1.33 | shoulder 1.39
# z, hw, front, back, exponent, cy(front offset)
TORSO_TABLE = [
    (0.785, 0.040, 0.026, 0.030, 2.0, 0.000),
    (0.800, 0.087, 0.048, 0.058, 2.0, -0.002),
    (0.825, 0.134, 0.070, 0.080, 2.1, -0.003),
    (0.850, 0.165, 0.080, 0.090, 2.2, -0.004),
    (0.880, 0.180, 0.084, 0.093, 2.2, -0.004),
    (0.925, 0.173, 0.088, 0.090, 2.2, -0.004),
    (0.975, 0.151, 0.087, 0.078, 2.2, -0.001),
    (1.030, 0.126, 0.083, 0.064, 2.1, 0.001),
    (1.075, 0.110, 0.081, 0.056, 2.1, 0.002),
    (1.110, 0.104, 0.080, 0.057, 2.1, 0.003),
    (1.160, 0.110, 0.084, 0.069, 2.2, 0.005),
    (1.200, 0.118, 0.089, 0.083, 2.2, 0.006),
    (1.250, 0.124, 0.092, 0.095, 2.2, 0.005),
    (1.300, 0.128, 0.090, 0.097, 2.3, 0.003),
    # the shoulders are part of the torso: the sections widen above the armpit
    # into rounded shoulder caps, so chest, shoulder and back are one surface
    (1.325, 0.134, 0.085, 0.093, 2.3, 0.002),
    (1.348, 0.143, 0.076, 0.086, 2.3, 0.000),
    (1.367, 0.151, 0.066, 0.078, 2.3, -0.002),
    (1.385, 0.152, 0.058, 0.070, 2.3, -0.003),
    # shoulder tops only a little below the pit of the neck, a short, gently
    # concave trapezius slope into the neck (low, sloping shoulders make the
    # neck look long)
    (1.400, 0.141, 0.053, 0.063, 2.2, -0.005),
    (1.412, 0.121, 0.049, 0.058, 2.2, -0.006),
    (1.422, 0.097, 0.046, 0.054, 2.1, -0.007),
    (1.431, 0.076, 0.045, 0.050, 2.1, -0.007),
    (1.439, 0.060, 0.0445, 0.046, 2.0, -0.007),
    (1.449, 0.050, 0.044, 0.042, 2.0, -0.006),
    (1.465, 0.045, 0.036, 0.034, 2.0, -0.007),
    (1.480, 0.042, 0.030, 0.029, 2.0, -0.008),
]

# Limb cross-sections along the loft path (s = 0 at the root, 1 at the wrist /
# ankle): hw lateral half width, f / b front / back depth, cx shifts the section
# outwards (+) or inwards (-) so the outer and inner contours peak at different
# heights, as real muscle groups do.
ARM_STATIONS = [  # shoulder 0.03 | elbow 0.55 | wrist 1.0
    dict(s=0.00, hw=0.030, f=0.034, b=0.034),                 # inside the deltoid
    dict(s=0.05, hw=0.039, f=0.042, b=0.042),                 # humeral head
    dict(s=0.13, hw=0.039, f=0.041, b=0.041, cx=0.001),       # under the deltoid
    dict(s=0.22, hw=0.037, f=0.039, b=0.040, cx=0.001),       # deltoid insertion (slight waist)
    dict(s=0.30, hw=0.037, f=0.039, b=0.041, cx=-0.001),      # triceps belly (back)
    dict(s=0.38, hw=0.036, f=0.041, b=0.038, cx=-0.001),      # biceps belly (front)
    dict(s=0.46, hw=0.034, f=0.036, b=0.035, cx=-0.001),
    dict(s=0.51, hw=0.030, f=0.030, b=0.033),                 # above the elbow
    dict(s=0.555, hw=0.026, f=0.027, b=0.032, cx=-0.001),     # elbow (olecranon at the back)
    dict(s=0.61, hw=0.032, f=0.031, b=0.030, cx=0.002),       # forearm muscles start
    dict(s=0.67, hw=0.034, f=0.032, b=0.029, cx=0.003),       # widest forearm (brachioradialis)
    dict(s=0.75, hw=0.030, f=0.029, b=0.027, cx=0.002),
    dict(s=0.84, hw=0.025, f=0.027, b=0.025, cx=0.001),
    dict(s=0.93, hw=0.020, f=0.025, b=0.023),
    dict(s=1.00, hw=0.018, f=0.024, b=0.022),                 # wrist
]

LEG_STATIONS = [  # hip 0.03 | knee 0.52 | ankle 1.0
    dict(s=0.00, hw=0.084, f=0.080, b=0.084, cx=-0.006),
    dict(s=0.05, hw=0.090, f=0.087, b=0.090, cx=-0.007),     # top of the thigh, full inner thigh
    dict(s=0.12, hw=0.087, f=0.088, b=0.088, cx=-0.004),
    dict(s=0.20, hw=0.085, f=0.086, b=0.083, cx=0.002),      # outer sweep (vastus lateralis)
    dict(s=0.28, hw=0.078, f=0.082, b=0.077, cx=0.001),
    dict(s=0.36, hw=0.068, f=0.074, b=0.068, cx=-0.002),
    dict(s=0.43, hw=0.061, f=0.065, b=0.059, cx=-0.005),     # inner bulge above the knee
    dict(s=0.48, hw=0.055, f=0.057, b=0.053, cx=-0.006),
    dict(s=0.52, hw=0.046, f=0.050, b=0.049, cx=-0.002),     # knee
    dict(s=0.56, hw=0.044, f=0.044, b=0.052, cx=0.000),      # below the knee
    dict(s=0.61, hw=0.053, f=0.042, b=0.064, cx=0.004),      # outer calf (lateral head, higher)
    dict(s=0.66, hw=0.057, f=0.040, b=0.071, cx=0.000),      # widest calf
    dict(s=0.72, hw=0.052, f=0.038, b=0.065, cx=-0.004),     # inner calf (medial head, lower)
    dict(s=0.79, hw=0.042, f=0.035, b=0.050, cx=-0.002),
    dict(s=0.86, hw=0.033, f=0.031, b=0.036, cx=-0.001),
    dict(s=0.93, hw=0.026, f=0.028, b=0.029),                # slim above the ankle
    dict(s=1.00, hw=0.029, f=0.030, b=0.032),                # ankle (malleoli)
]

FOOT_STATIONS = [  # f = up, b = down
    dict(s=0.00, hw=0.024, f=0.028, b=0.020),
    dict(s=0.10, hw=0.031, f=0.044, b=0.028),
    dict(s=0.25, hw=0.034, f=0.058, b=0.031),
    dict(s=0.45, hw=0.037, f=0.041, b=0.029, e=2.3),
    dict(s=0.68, hw=0.045, f=0.025, b=0.021, e=2.6),
    dict(s=0.85, hw=0.043, f=0.018, b=0.015, e=2.6),
    dict(s=1.00, hw=0.024, f=0.010, b=0.009),
]

PALM_STATIONS = [  # hw = thickness (lateral), f/b = width (front/back)
    dict(s=0.00, hw=0.017, f=0.026, b=0.024),
    dict(s=0.30, hw=0.016, f=0.035, b=0.033),
    dict(s=0.80, hw=0.013, f=0.040, b=0.037, e=2.4),
    dict(s=1.00, hw=0.011, f=0.039, b=0.035, e=2.4),
]

# Pose ------------------------------------------------------------------------
# Relaxed natural stance: arms hang down beside the body (just clear of the
# ribcage), elbows slightly bent, palms towards the thighs; low, sloped
# shoulders.
SHOULDER = np.array([0.130, 0.028, 1.362])
UPPER_ARM_LEN, FOREARM_LEN, PALM_LEN = 0.285, 0.245, 0.094
ARM_ABDUCTION, FOREARM_ABDUCTION, ELBOW_FLEX = 14.0, 10.0, 12.0
ARM_BACK = 0.0        # (negative: forwards) the arms hang straight down at the side
HIP = np.array([0.088, 0.004, 0.900])
KNEE = np.array([0.097, -0.008, 0.490])
ANKLE = np.array([0.105, 0.016, 0.092])


def _table_to_stations(table, z0, z1):
    return [dict(s=(z - z0) / (z1 - z0), hw=hw, f=f, b=b, e=e, cy=cy) for z, hw, f, b, e, cy in table]


def arm_geometry():
    """Joint positions for the left arm in the A-pose."""
    a, b = math.radians(ARM_ABDUCTION), math.radians(ARM_BACK)
    d_upper = np.array([math.sin(a), math.sin(b), -math.cos(a) * math.cos(b)])
    d_upper /= np.linalg.norm(d_upper)
    elbow = SHOULDER + UPPER_ARM_LEN * d_upper
    fa, fl = math.radians(FOREARM_ABDUCTION), math.radians(ELBOW_FLEX)
    d_fore = np.array([math.sin(fa) * math.cos(fl), -math.sin(fl), -math.cos(fa) * math.cos(fl)])
    wrist = elbow + FOREARM_LEN * d_fore
    return elbow, wrist, d_upper, d_fore


def build_torso(offset=0.0):
    st = _table_to_stations(TORSO_TABLE, TORSO_Z0, TORSO_Z1)
    cps = [(0, 0.000, TORSO_Z0), (0, 0.000, 1.0), (0, 0.004, 1.25), (0, 0.024, TORSO_Z1)]
    return L.loft_stations(cps, st, n_rings=110, ring_n=64, offset=offset)


def build_arm(offset=0.0):
    elbow, wrist, d_up, d_fore = arm_geometry()
    j0 = SHOULDER + np.array([-0.014, 0.0, 0.006])
    mid_up = SHOULDER + 0.5 * UPPER_ARM_LEN * d_up
    mid_fore = elbow + 0.5 * FOREARM_LEN * d_fore
    cps = [j0, SHOULDER, mid_up, elbow, mid_fore, wrist]
    v, f, info = L.loft_stations(cps, ARM_STATIONS, n_rings=60, ring_n=36,
                                 lateral=(1, 0, 0), front=(0, -1, 0), offset=offset)
    info.update(elbow=elbow, wrist=wrist, d_up=d_up, d_fore=d_fore)
    return v, f, info


def hand_frame():
    elbow, wrist, _, d_fore = arm_geometry()
    T = d_fore / np.linalg.norm(d_fore)
    X = np.array([1.0, 0, 0]) - T * T[0]
    X /= np.linalg.norm(X)
    Y = np.cross(T, X)
    if Y[1] > 0:  # keep Y pointing to the front (-y world)
        Y = -Y
    return wrist, T, X, Y


def build_hand():
    """Palm + four fingers + thumb. Palm faces the thigh (-X), thumb to the front."""
    wrist, T, X, Y = hand_frame()
    parts = []
    palm_pts = np.array([wrist + T * t for t in np.linspace(-0.01, PALM_LEN, 12)])
    X_arr = np.repeat(X[None, :], len(palm_pts), axis=0)
    Y_arr = np.repeat(Y[None, :], len(palm_pts), axis=0)
    sec = L.interp_sections(PALM_STATIONS, np.linspace(0, 1, len(palm_pts)))
    parts.append(L.loft(palm_pts, X_arr, Y_arr, sec, ring_n=28))

    fingers = [  # y offset, length, root radius, spread deg
        (0.027, 0.072, 0.0086, 6.0),
        (0.0085, 0.080, 0.0089, 1.5),
        (-0.0095, 0.075, 0.0083, -3.0),
        (-0.0265, 0.061, 0.0073, -8.0),
    ]
    knuckle = wrist + T * (PALM_LEN - 0.006)
    for yoff, length, rad, spread in fingers:
        base = knuckle + Y * yoff - T * 0.004 * (abs(yoff) / 0.027)
        d = _rotate(T, X, -math.radians(spread))
        pts = [base]
        segs = (0.45, 0.30, 0.25)
        curls = (10.0, 16.0, 12.0)
        cur = base.copy()
        for frac, curl in zip(segs, curls):
            d = _rotate(d, Y, -math.radians(curl))  # curl towards the palm (-X)
            cur = cur + d * length * frac
            pts.append(cur)
        dense, _ = L.smooth_path(pts, 14)
        radii = np.linspace(rad, rad * 0.8, len(dense))
        v, f = L.tube(dense, radii, ring_n=12, lateral_hint=Y, flatten=0.88)
        parts.append((v, f))
        parts.append(L.ellipsoid(dense[-1] - d * 0.001, (rad * 0.8, rad * 0.8, rad * 0.8), n_u=10, n_v=6))

    # thumb
    tb = wrist + T * 0.022 + Y * 0.020 - X * 0.009
    d = T * 0.55 + Y * 0.62 - X * 0.40
    d /= np.linalg.norm(d)
    pts = [tb]
    cur = tb.copy()
    for frac, curl in zip((0.42, 0.33, 0.25), (6.0, 12.0, 10.0)):
        d = _rotate(d, np.cross(d, -X) / np.linalg.norm(np.cross(d, -X)), math.radians(curl))
        cur = cur + d * 0.068 * frac
        pts.append(cur)
    dense, _ = L.smooth_path(pts, 14)
    radii = np.linspace(0.0115, 0.0082, len(dense))
    parts.append(L.tube(dense, radii, ring_n=12, lateral_hint=X, flatten=0.85))
    parts.append(L.ellipsoid(dense[-1], (0.0078, 0.0078, 0.0078), n_u=10, n_v=6))
    # thenar pad
    parts.append(L.ellipsoid(wrist + T * 0.035 + Y * 0.018 - X * 0.010, (0.014, 0.022, 0.024),
                             rot=_frame_rot(X, Y, T), n_u=14, n_v=8))
    return parts


def _rotate(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return (v * math.cos(ang) + np.cross(axis, v) * math.sin(ang)
            + axis * np.dot(axis, v) * (1 - math.cos(ang)))


def _frame_rot(X, Y, T):
    return np.column_stack([X, Y, T])


def build_leg(offset=0.0):
    h0 = HIP + np.array([-0.012, 0.0, 0.025])
    cps = [h0, HIP, (HIP + KNEE) / 2 + np.array([0.004, -0.004, 0]), KNEE,
           (KNEE + ANKLE) / 2 + np.array([0.0, 0.004, 0]), ANKLE]
    v, f, info = L.loft_stations(cps, LEG_STATIONS, n_rings=64, ring_n=40,
                                 lateral=(1, 0, 0), front=(0, -1, 0), offset=offset)
    return v, f, info


def build_foot(offset=0.0):
    cps = [(0.105, 0.060, SOLE + 0.020), (0.107, 0.030, SOLE + 0.031), (0.110, -0.020, SOLE + 0.030),
           (0.116, -0.100, SOLE + 0.022), (0.120, -0.150, SOLE + 0.016), (0.122, -0.186, SOLE + 0.010)]
    return L.loft_stations(cps, FOOT_STATIONS, n_rings=36, ring_n=32,
                           lateral=(1, 0, 0), front=(0, 0, 1), offset=offset)


def build_blobs():
    """Deltoid belly (left side) on the outside of the upper arm, below the
    shoulder cap that the torso sections form. Breasts, glutes etc. are
    sculpted as displacements."""
    _, _, d_up, _ = arm_geometry()
    return [
        L.ellipsoid(SHOULDER + d_up * 0.060 + np.array([0.004, 0.0, 0.0]), (0.034, 0.040, 0.050),
                    rot=L.rot_align((0, 0, -1), d_up)),
    ]


def _mirror(parts):
    return [(L.mirror_x(v), L.flip_faces(f)) for v, f in parts]


def body_parts(offset=0.0, with_hands=True, with_head=True):
    """All overlapping part meshes (both sides) and the rig description."""
    tv, tf, tinfo = build_torso(offset)
    left = []
    av, af, ainfo = build_arm(offset)
    lv, lf, linfo = build_leg(offset)
    fv, ff, finfo = build_foot(offset)
    left += [(av, af), (lv, lf), (fv, ff)]
    if with_hands:
        left += build_hand()
    left += build_blobs()
    parts = [(tv, tf)] + left + _mirror(left)
    if with_head:
        parts += skull_parts()
    rig = {
        "torso": tinfo, "arm_L": ainfo, "leg_L": linfo, "foot_L": finfo,
        "hand_L": dict(zip(("wrist", "T", "X", "Y"), hand_frame())),
    }
    return parts, rig


def mirror_info(info):
    """Rig info for the right side (mirror X of points and frame X axes)."""
    out = dict(info)
    for k in ("pts",):
        if k in info:
            p = np.array(info[k])
            p[:, 0] *= -1
            out[k] = p
    for k in ("X", "Y"):
        if k in info:
            a = np.array(info[k])
            a[:, 0] *= -1
            out[k] = a
    return out


def hand_weights(co, rig):
    """1 on the body, fading to 0 past the wrists (protects fingers from filters)."""
    w = np.ones(len(co))
    for side in (1, -1):
        wrist, T, _, _ = rig["hand_L"]["wrist"], rig["hand_L"]["T"], None, None
        wr = wrist * np.array([side, 1, 1])
        t = T * np.array([side, 1, 1])
        d = (co - wr) @ t
        w = np.minimum(w, np.clip(1.0 - (d + 0.02) / 0.03, 0.0, 1.0))
    return w


def build_body(settings, material, col):
    log("body: lofting parts")
    parts, rig = body_parts()
    v, f = join_arrays(parts)
    obj = new_mesh_object("Body", v, f, col, material=material)
    log(f"body: voxel union ({settings.voxel_body * 1000:.1f} mm)")
    voxel_remesh(obj, settings.voxel_body)
    log(f"body: smoothing {len(obj.data.vertices)} verts")
    taubin_smooth(obj.data, iterations=10, lam=0.55, mu=-0.57)
    w = hand_weights(get_co(obj.data), rig)
    crease_fill(obj.data, iterations=110, step=0.6, weights=w)
    taubin_smooth(obj.data, iterations=6, lam=0.5, mu=-0.53)
    rig["arm_R"] = mirror_info(rig["arm_L"])
    rig["leg_R"] = mirror_info(rig["leg_L"])
    return obj, rig
