"""Base body: lofted anatomical parts fused with a voxel remesh.

Each body part (torso, neck, head, limbs, hands, feet, breasts, glutes,
deltoids ...) is lofted from measured cross-section tables, all parts are
joined into one overlapping mesh and fused with a voxel remesh. Taubin
smoothing then softens the unions, and `sculpt.py` adds anatomical detail.

`build_body` returns the body object and a `rig` dictionary describing the
limb axes/frames; the garment builders use it to wrap cloth around limbs.
"""
import math

import numpy as np

from . import loft as L
from .config import SOLE
from .util import crease_fill, get_co, join_arrays, log, new_mesh_object, taubin_smooth, voxel_remesh


# ---------------------------------------------------------------------------
# Part definitions (left side, +X). Right side is mirrored.
# ---------------------------------------------------------------------------
TORSO_Z0, TORSO_Z1 = 0.785, 1.462

# z, hw, front, back, exponent, cy(front offset)
TORSO_TABLE = [
    (0.785, 0.050, 0.028, 0.034, 2.0, 0.000),
    (0.800, 0.105, 0.052, 0.068, 2.0, 0.000),
    (0.825, 0.148, 0.074, 0.090, 2.1, 0.000),
    (0.865, 0.172, 0.086, 0.100, 2.2, 0.000),
    (0.910, 0.170, 0.090, 0.098, 2.2, 0.000),
    (0.960, 0.155, 0.090, 0.088, 2.2, 0.000),
    (1.010, 0.138, 0.089, 0.079, 2.2, 0.000),
    (1.070, 0.124, 0.086, 0.076, 2.2, 0.000),
    (1.130, 0.129, 0.090, 0.086, 2.2, 0.000),
    (1.185, 0.137, 0.095, 0.097, 2.2, 0.000),
    (1.250, 0.145, 0.097, 0.101, 2.2, 0.000),
    (1.310, 0.153, 0.090, 0.100, 2.3, 0.000),
    (1.355, 0.163, 0.080, 0.092, 2.4, 0.000),
    (1.395, 0.160, 0.064, 0.078, 2.5, 0.000),
    (1.422, 0.128, 0.054, 0.066, 2.3, 0.000),
    (1.445, 0.080, 0.049, 0.054, 2.1, 0.000),
    (1.462, 0.050, 0.040, 0.044, 2.0, 0.000),
]

HEAD_TABLE = [
    # z, hw, front, back, e, cy
    (1.478, 0.012, 0.030, 0.006, 2.0, 0.046),
    (1.486, 0.028, 0.040, 0.020, 2.0, 0.041),
    (1.498, 0.042, 0.048, 0.036, 2.1, 0.036),
    (1.512, 0.052, 0.054, 0.050, 2.2, 0.032),
    (1.530, 0.059, 0.062, 0.068, 2.1, 0.026),
    (1.550, 0.065, 0.070, 0.084, 2.1, 0.020),
    (1.572, 0.069, 0.076, 0.095, 2.15, 0.016),
    (1.594, 0.072, 0.080, 0.101, 2.2, 0.013),
    (1.616, 0.073, 0.082, 0.104, 2.25, 0.010),
    (1.640, 0.073, 0.080, 0.104, 2.2, 0.008),
    (1.665, 0.068, 0.073, 0.096, 2.1, 0.006),
    (1.686, 0.056, 0.058, 0.080, 2.0, 0.004),
    (1.700, 0.036, 0.036, 0.052, 2.0, 0.004),
    (1.708, 0.008, 0.008, 0.010, 2.0, 0.004),
]

ARM_STATIONS = [
    dict(s=0.00, hw=0.050, f=0.052, b=0.052),
    dict(s=0.08, hw=0.049, f=0.050, b=0.050),
    dict(s=0.20, hw=0.046, f=0.046, b=0.044),
    dict(s=0.32, hw=0.043, f=0.045, b=0.042),
    dict(s=0.45, hw=0.039, f=0.040, b=0.039),
    dict(s=0.56, hw=0.034, f=0.034, b=0.036),
    dict(s=0.63, hw=0.037, f=0.037, b=0.036),
    dict(s=0.74, hw=0.033, f=0.034, b=0.031),
    dict(s=0.87, hw=0.025, f=0.029, b=0.027),
    dict(s=1.00, hw=0.018, f=0.027, b=0.025),
]

LEG_STATIONS = [
    dict(s=0.00, hw=0.088, f=0.082, b=0.086, cx=-0.004),
    dict(s=0.06, hw=0.100, f=0.092, b=0.094, cx=-0.004),
    dict(s=0.15, hw=0.099, f=0.093, b=0.090, cx=-0.008),
    dict(s=0.26, hw=0.090, f=0.088, b=0.082, cx=-0.007),
    dict(s=0.38, hw=0.078, f=0.078, b=0.070, cx=-0.004),
    dict(s=0.47, hw=0.064, f=0.064, b=0.058, cx=-0.005),
    dict(s=0.535, hw=0.054, f=0.054, b=0.050),
    dict(s=0.58, hw=0.051, f=0.048, b=0.052),
    dict(s=0.64, hw=0.056, f=0.043, b=0.066, cx=0.001),
    dict(s=0.70, hw=0.059, f=0.041, b=0.073),
    dict(s=0.78, hw=0.051, f=0.039, b=0.061),
    dict(s=0.87, hw=0.040, f=0.034, b=0.045),
    dict(s=0.95, hw=0.033, f=0.032, b=0.036),
    dict(s=1.00, hw=0.031, f=0.031, b=0.034),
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
SHOULDER = np.array([0.158, 0.010, 1.372])
UPPER_ARM_LEN, FOREARM_LEN, PALM_LEN = 0.285, 0.245, 0.098
ARM_ABDUCTION, FOREARM_ABDUCTION, ELBOW_FLEX = 22.0, 15.0, 10.0
HIP = np.array([0.088, 0.004, 0.900])
KNEE = np.array([0.097, -0.008, 0.490])
ANKLE = np.array([0.105, 0.016, 0.092])


def _table_to_stations(table, z0, z1):
    return [dict(s=(z - z0) / (z1 - z0), hw=hw, f=f, b=b, e=e, cy=cy) for z, hw, f, b, e, cy in table]


def arm_geometry():
    """Joint positions for the left arm in the A-pose."""
    a = math.radians(ARM_ABDUCTION)
    d_upper = np.array([math.sin(a), 0.0, -math.cos(a)])
    elbow = SHOULDER + UPPER_ARM_LEN * d_upper
    fa, fl = math.radians(FOREARM_ABDUCTION), math.radians(ELBOW_FLEX)
    d_fore = np.array([math.sin(fa) * math.cos(fl), -math.sin(fl), -math.cos(fa) * math.cos(fl)])
    wrist = elbow + FOREARM_LEN * d_fore
    return elbow, wrist, d_upper, d_fore


def build_torso(offset=0.0):
    st = _table_to_stations(TORSO_TABLE, TORSO_Z0, TORSO_Z1)
    cps = [(0, 0.000, TORSO_Z0), (0, 0.000, 1.0), (0, 0.002, 1.25), (0, 0.010, TORSO_Z1)]
    return L.loft_stations(cps, st, n_rings=70, ring_n=64, offset=offset)


def build_neck():
    st = [dict(s=0, hw=0.060, f=0.056, b=0.060), dict(s=0.5, hw=0.056, f=0.053, b=0.057),
          dict(s=1, hw=0.053, f=0.050, b=0.053)]
    return L.loft_stations([(0, 0.010, 1.40), (0, 0.004, 1.48), (0, -0.004, 1.56)], st,
                           n_rings=16, ring_n=40)


def build_head():
    z0, z1 = HEAD_TABLE[0][0], HEAD_TABLE[-1][0]
    st = _table_to_stations(HEAD_TABLE, z0, z1)
    return L.loft_stations([(0, 0.0, z0), (0, 0.0, z1)], st, n_rings=48, ring_n=64)


def build_arm(offset=0.0):
    elbow, wrist, d_up, d_fore = arm_geometry()
    j0 = SHOULDER + np.array([-0.035, 0.0, 0.012])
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
    h0 = HIP + np.array([-0.014, 0.0, 0.05])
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
    """Deltoid cap (left side). Breasts, glutes etc. are sculpted as displacements."""
    _, _, d_up, _ = arm_geometry()
    return [
        L.ellipsoid(SHOULDER + np.array([0.010, 0.0, -0.012]), (0.052, 0.057, 0.078),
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
        nv, nf, ninfo = build_neck()
        hv, hf, hinfo = build_head()
        parts += [(nv, nf), (hv, hf)]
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
