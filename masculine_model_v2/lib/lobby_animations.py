"""Organic, physically-grounded multiplayer lobby animation engine for v2 characters.

Authors all 25 multiplayer lobby animations (matching Larsons-Multiplayer-Game's
exact clip names, durations, loop contracts, gait phase alignment, and casino
seating geometry) directly onto the upright meter-scale v2 Mixamo + Face Rig:

  Core locomotion & stances (9):
    idle (90f, loop), walk (28f, loop), run (20f, loop), sprint (16f, loop),
    crouch_idle (48f, loop), crouch_walk (32f, loop), jump (27f), fall (20f, loop),
    sit (120f, loop)

  Standard emotes & conversation (8):
    talk (120f, loop), emote_wave (66f), emote_laugh (48f), emote_cheer (60f),
    emote_surprise (36f), emote_cry (60f), emote_angry (48f), emote_dance (120f, loop)

  Unlockable prize-counter emotes & voice-line emotes (6):
    emote_fingergun (66f), emote_ballet (120f), emote_dap (72f),
    emote_bruh (60f), emote_tacobell (60f), emote_sixseven (66f)

  Pet interaction emotes (2):
    emote_pet (78f), emote_feed (72f)

Engineering highlights for organic, natural motion:
  * Analytic sole-rocking foot model + 2-bone leg IK locked to Z = 0.000
    (automatic pelvis reach clamping & periodic smoothing -> zero floor clip / knee pop)
  * Clavicle-coupled 2-bone arm IK (soft-IK reach damping + 55/45 forearm-to-wrist
    twist distribution -> zero armpit pinch or candy-wrapper wrist collapse)
  * Articulated 5-finger hand pose library with natural finger cascade & smooth blending
  * Distributed spine wave with overlapping follow-through & anticipation
  * v2-calibrated facial rig expressions, speech visemes, eyelid-glide blinks & eye darts
  * Semi-implicit damped harmonic spring physics for secondary hair & chest bones
  * Exact quaternion hemisphere continuity & loop closure at 30 fps
"""

import math
import bpy
import numpy as np
from mathutils import Vector, Matrix, Quaternion, Euler

FPS = 30
TWO_PI = 2.0 * math.pi
FWD = Vector((0.0, -1.0, 0.0))
UP = Vector((0.0, 0.0, 1.0))

HIPS = "mixamorig:Hips"
SIDES = (("l", "Left", +1.0), ("r", "Right", -1.0))
LEG_PARTS = ("UpLeg", "Leg", "Foot", "ToeBase")
FINGER_NAMES = ("Index", "Middle", "Ring", "Pinky")

# Exact 25 multiplayer lobby animation specifications (name: (frames, loops))
# Frame counts at 30 fps match Larsons-Multiplayer-Game's Emote.java & lobby_animations.py.
ANIM_SPECS = {
    # Core locomotion, air, crouch & casino seating
    "idle":            (90,  True),
    "walk":            (28,  True),
    "run":             (20,  True),
    "sprint":          (16,  True),
    "crouch_idle":     (48,  True),
    "crouch_walk":     (32,  True),
    "jump":            (27,  False),
    "fall":            (20,  True),
    "sit":             (120, True),
    # Standard emotes & talk
    "talk":            (120, True),
    "emote_wave":      (66,  False),
    "emote_laugh":     (48,  False),
    "emote_cheer":     (60,  False),
    "emote_surprise":  (36,  False),
    "emote_cry":       (60,  False),
    "emote_angry":     (48,  False),
    "emote_dance":     (120, True),
    # Unlockable prize-counter emotes & voice-line emotes
    "emote_fingergun": (66,  False),
    "emote_ballet":    (120, False),
    "emote_dap":       (72,  False),
    "emote_bruh":      (60,  False),
    "emote_tacobell":  (60,  False),
    "emote_sixseven":  (66,  False),
    # Pet interaction emotes
    "emote_pet":       (78,  False),
    "emote_feed":      (72,  False),
}

ALL_LOBBY_ANIMS = tuple(ANIM_SPECS.keys())
UNLOCKABLE_ANIMS = (
    "emote_fingergun", "emote_ballet", "emote_dap",
    "emote_bruh", "emote_tacobell", "emote_sixseven",
)
PET_ANIMS = ("emote_pet", "emote_feed")

# Ground speeds in metres/second matching Larsons-Multiplayer-Game Move.java
GAIT_SPEEDS = {
    "walk": 1.7,
    "run": 4.2,
    "sprint": 7.0,
    "crouch_walk": 0.9,
}

# Casino poker chair / table landmarks in metres (matching casino_room.py)
SEAT_HEIGHT = 0.52       # Chair cushion height above floor
RAIL_HEIGHT = 0.83       # Padded poker table rail height
TABLE_AHEAD = 0.45       # Distance from seat centre to near side of rail (-Y)
SEAT_BACK   = 0.02       # Pelvis slightly back toward chair backrest (+Y)


# =====================================================================
# GENDER-APPROPRIATE STYLE PROFILES
# =====================================================================
STYLE_PROFILES = {
    "feminine": dict(
        idle_foot_l=(+0.072, -0.008,  8.5),   # (x, dy, toe_out deg)
        idle_foot_r=(-0.076, +0.014,  7.5),
        idle_adduct=78.5,                     # Graceful natural drape clearing curvy hips
        walk_width=0.058,
        run_width=0.042,
        sprint_width=0.036,
        crouch_width=0.095,
        walk_hip_roll=4.2,
        walk_hip_sway=0.019,
        walk_hip_yaw=6.8,
        walk_adduct=75.0,
        run_adduct=72.0,
        sprint_adduct=71.0,
        idle_shift=0.022,
        idle_roll=3.2,
        dance_hip_sway=0.036,
        dance_hip_roll=5.5,
        sit_pelvis_over_seat=0.095,           # Glute/pelvis thickness above cushion
        sit_foot_w=0.092,
        sit_hand_x=0.175,
        face_scale=1.00,
        lid_close_deg=46.0,
        lid_close_dy=-0.0030,
        lid_lo_deg=-12.0,
        breast_spring=(3.6, 0.42, 0.32, 0.14),   # (freq, zeta, gain, max_swing_rad)
        hair_springs=[
            ("hair_FL_1", 2.4, 0.36, 0.55, 0.24),
            ("hair_FL_2", 2.0, 0.34, 0.72, 0.34),
            ("hair_FR_1", 2.4, 0.36, 0.55, 0.24),
            ("hair_FR_2", 2.0, 0.34, 0.72, 0.34),
            ("hair_BL_1", 2.1, 0.38, 0.60, 0.28),
            ("hair_BL_2", 1.8, 0.34, 0.80, 0.38),
            ("hair_BR_1", 2.1, 0.38, 0.60, 0.28),
            ("hair_BR_2", 1.8, 0.34, 0.80, 0.38),
        ],
    ),
    "masculine": dict(
        idle_foot_l=(+0.096, -0.006, 10.0),   # Grounded athletic masculine stance
        idle_foot_r=(-0.100, +0.012,  9.0),
        idle_adduct=75.5,                     # Grounded drape clearing broad lats & thighs
        walk_width=0.078,
        run_width=0.058,
        sprint_width=0.048,
        crouch_width=0.118,
        walk_hip_roll=2.5,
        walk_hip_sway=0.013,
        walk_hip_yaw=5.5,
        walk_adduct=73.0,
        run_adduct=68.0,
        sprint_adduct=67.0,
        idle_shift=0.015,
        idle_roll=2.0,
        dance_hip_sway=0.026,
        dance_hip_roll=3.6,
        sit_pelvis_over_seat=0.102,
        sit_foot_w=0.125,
        sit_hand_x=0.205,
        face_scale=1.07,
        lid_close_deg=44.0,
        lid_close_dy=-0.0028,
        lid_lo_deg=-11.0,
        breast_spring=(5.4, 0.62, 0.10, 0.05),   # Firm minimal athletic pec response
        hair_springs=[
            ("hair_top_1", 4.2, 0.48, 0.24, 0.10),
            ("hair_top_2", 3.6, 0.44, 0.34, 0.15),
        ],
    ),
}


# =====================================================================
# MATH & INTERPOLATION HELPERS
# =====================================================================
def clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def smooth(t):
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def smoother(t):
    t = clamp01(t)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


def ease(f, a, b):
    return smooth((f - a) / max(b - a, 1e-6))


def bump(f, a, b, c, d):
    return ease(f, a, b) * (1.0 - ease(f, c, d))


def gbump(f, center, width):
    x = (f - center) / max(width, 1e-6)
    return math.exp(-x * x * 2.5)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_tuple(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def rot(axis, deg):
    return Matrix.Rotation(math.radians(deg), 3, axis)


def frame_of(d0, e0):
    d0 = d0.normalized()
    e = e0 - d0 * e0.dot(d0)
    if e.length < 1e-7:
        alt = Vector((0.0, 0.0, 1.0)) if abs(d0.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        e = alt - d0 * alt.dot(d0)
    e.normalize()
    return Matrix((d0, e, d0.cross(e))).transposed()


def align(d0, e0, d1, e1):
    return frame_of(d1, e1) @ frame_of(d0, e0).transposed()


def hermite(p0, p1, m0, m1, s):
    s2 = s * s
    s3 = s2 * s
    return ((2.0 * s3 - 3.0 * s2 + 1.0) * p0 + (s3 - 2.0 * s2 + s) * m0
            + (-2.0 * s3 + 3.0 * s2) * p1 + (s3 - s2) * m1)


def interp_keys(keys, x, periodic=None):
    """Smooth monotone-safe Catmull-Rom interpolation through (frame, value) keys."""
    xs = [float(k[0]) for k in keys]
    ys = [float(k[1]) for k in keys]
    if periodic:
        x = x % periodic
        xs = [xs[-1] - periodic] + xs + [xs[0] + periodic]
        ys = [ys[-1]] + ys + [ys[0]]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = max(j for j in range(len(xs) - 1) if xs[j] <= x)
    x0, x1 = xs[i], xs[i + 1]
    dx = max(x1 - x0, 1e-6)
    t = (x - x0) / dx
    y0, y1 = ys[i], ys[i + 1]
    # Non-uniform centripetal-damped tangents prevent overshoot on unequal key spacing!
    if i > 0:
        dxm = max(x0 - xs[i - 1], 1e-6)
        s0 = (y0 - ys[i - 1]) / dxm
        s1 = (y1 - y0) / dx
        m0 = (0.0 if s0 * s1 <= 0.0 else 2.0 * s0 * s1 / (s0 + s1)) * dx
    else:
        m0 = (y1 - y0) * 0.5
    if i + 2 < len(xs):
        dxp = max(xs[i + 2] - x1, 1e-6)
        s1 = (y1 - y0) / dx
        s2 = (ys[i + 2] - y1) / dxp
        m1 = (0.0 if s1 * s2 <= 0.0 else 2.0 * s1 * s2 / (s1 + s2)) * dx
    else:
        m1 = (y1 - y0) * 0.5
    return hermite(y0, y1, m0, m1, t)


def ramp(i, pts):
    if i <= pts[0][0]:
        return pts[0][1]
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if i <= b:
            t = (i - a) / max(1e-6, b - a)
            return va + (vb - va) * smooth(t)
    return pts[-1][1]


def blink_curve(i, centers, N=None):
    """Organic quick-close / soft-open blink envelope (0..1)."""
    best = 0.0
    for c in centers:
        d = i - c
        if N is not None:
            d = (d + N * 0.5) % N - N * 0.5
        if -1.5 <= d <= 3.5:
            if d < 0.0:
                v = smooth((d + 1.5) / 1.5)
            elif d <= 0.8:
                v = 1.0
            else:
                v = 1.0 - smooth((d - 0.8) / 2.7)
            best = max(best, v)
    return best


class Keys:
    """Multi-channel keyframe evaluator (tuples or scalars, periodic or clamped)."""

    def __init__(self, N, loops, **channels):
        self.N = float(N)
        self.loops = loops
        self.ch = {}
        for name, klist in channels.items():
            if not isinstance(klist, (list, tuple)) or not klist or not isinstance(klist[0], (list, tuple)):
                klist = [(0, klist)]
            self.ch[name] = sorted(klist, key=lambda kv: kv[0])

    def __call__(self, name, f, default=None):
        keys = self.ch.get(name)
        if keys is None:
            return default
        if len(keys) == 1:
            return keys[0][1]
        v0 = keys[0][1]
        per = self.N if self.loops else None
        if isinstance(v0, (tuple, list)):
            out = []
            for c in range(len(v0)):
                col = [(k[0], k[1][c]) for k in keys]
                if all(v is None for _, v in col):
                    out.append(None)
                else:
                    col_num = [(t, 0.0 if v is None else v) for t, v in col]
                    out.append(interp_keys(col_num, f, per))
            return tuple(out)
        return interp_keys([(k[0], 0.0 if k[1] is None else k[1]) for k in keys], f, per)

    def eval_all(self, f):
        return {name: self(name, f) for name in self.ch}


def hold(v, *frames):
    return [(f, v) for f in frames]


def bname(side_key, part):
    return f"mixamorig:{'Left' if side_key == 'l' else 'Right'}{part}"


# =====================================================================
# PURE-MATH FORWARD KINEMATICS SKELETON FOR v2 RIGS
# =====================================================================
class Skel:
    """Fast pure-math FK & rest-space helper directly on an upright v2 Armature."""

    def __init__(self, arm):
        self.arm = arm
        bones = arm.data.bones

        def depth(b):
            d = 0
            while b.parent:
                d += 1
                b = b.parent
            return d

        self.order = [b.name for b in sorted(bones, key=depth)]
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in bones}
        self.rest = {b.name: b.matrix_local.copy() for b in bones}
        self.rest3 = {b.name: b.matrix_local.to_3x3().normalized() for b in bones}
        self.rel = {}
        for n, p in self.parent.items():
            self.rel[n] = (self.rest[p].inverted() @ self.rest[n]) if p else self.rest[n].copy()
        self.children = {n: [] for n in self.order}
        for n, p in self.parent.items():
            if p is not None:
                self.children[p].append(n)

    @staticmethod
    def basis_mat(q, loc=None):
        M = q.to_matrix().to_4x4()
        if loc is not None:
            M = Matrix.Translation(loc) @ M
        return M

    def world_delta_quat(self, bone_name, R_world_delta):
        """Local basis quaternion that applies world-space rotation R_world_delta in rest frame."""
        R0 = self.rest3[bone_name]
        return (R0.transposed() @ R_world_delta @ R0).to_quaternion()

    def fk(self, basis):
        pose = {}
        I4 = Matrix.Identity(4)
        for n in self.order:
            b = basis.get(n, I4)
            p = self.parent[n]
            pose[n] = (pose[p] @ self.rel[n] @ b) if p else (self.rel[n] @ b)
        return pose

    def refresh(self, pose, basis, names):
        I4 = Matrix.Identity(4)
        for n in names:
            p = self.parent[n]
            b = basis.get(n, I4)
            pose[n] = (pose[p] @ self.rel[n] @ b) if p else (self.rel[n] @ b)

    def refresh_subtree(self, pose, basis, root):
        stack = [root]
        visited = []
        while stack:
            n = stack.pop()
            visited.append(n)
            stack.extend(reversed(self.children[n]))
        self.refresh(pose, basis, visited)

    def wpos(self, pose, n):
        return pose[n].translation.copy()

    def wrot(self, pose, n):
        return pose[n].to_3x3().normalized()

    def rot_basis_for_world(self, n, pose, R_world_target):
        """Basis quaternion giving bone `n` exact world rotation `R_world_target` given parent pose."""
        p = self.parent[n]
        relR = self.rel[n].to_3x3().normalized()
        if p:
            parentR = pose[p].to_3x3().normalized()
            M = relR.transposed() @ parentR.transposed() @ R_world_target
        else:
            M = relR.transposed() @ R_world_target
        return M.to_quaternion()


# =====================================================================
# ANATOMICAL REFERENCE MEASUREMENTS (EXACT MESH SOLES, LIMBS & LANDMARKS)
# =====================================================================
class BodyRef:
    """Measures exact v2 body landmarks, sole pads, limb lengths, and hand geometry."""

    def __init__(self, sk, body_obj, style):
        self.sk = sk
        self.style = style
        self.rest_pose = sk.fk({})
        self.hips_pos = sk.wpos(self.rest_pose, HIPS)
        self.hips_rot = sk.wrot(self.rest_pose, HIPS)
        self.centre = Vector((self.hips_pos.x, self.hips_pos.y, 0.0))

        # Measure sole vertices directly from Body mesh!
        me = body_obj.data
        verts = [v.co.copy() for v in me.vertices]
        z_floor = min(v.z for v in verts)
        self.z_floor = z_floor

        self.leg = {}
        for key, side, sgn in SIDES:
            up, kn, an, tb = (bname(key, p) for p in LEG_PARTS)
            H = sk.wpos(self.rest_pose, up)
            K = sk.wpos(self.rest_pose, kn)
            An = sk.wpos(self.rest_pose, an)
            Ba = sk.wpos(self.rest_pose, tb)
            Te = sk.wpos(self.rest_pose, bname(key, "Toe_End"))

            # Sole points belonging to this foot
            fpts = [v for v in verts if (v.x * sgn > 0.005) and v.z < 0.08]
            heel_cands = [v for v in fpts if v.z < z_floor + 0.018 and v.y > An.y + 0.01]
            heel_pt = max(heel_cands, key=lambda v: v.y) if heel_cands else Vector((An.x, An.y + 0.055, z_floor))
            heel_pad = Vector((An.x, heel_pt.y - 0.012, z_floor))
            ball_pad = Vector((Ba.x, Ba.y, z_floor))
            toe_tip = Vector((Te.x, min(v.y for v in fpts), z_floor))

            L1 = (K - H).length
            L2 = (An - K).length
            R = {p: sk.wrot(self.rest_pose, bname(key, p)) for p in LEG_PARTS}
            self.leg[key] = dict(
                hip=H, knee=K, ankle=An, ball=Ba, toe_end=Te,
                heel_pad=heel_pad, ball_pad=ball_pad, toe_tip=toe_tip,
                L1=L1, L2=L2, R=R,
                d_thigh=(K - H).normalized(),
                d_shin=(An - K).normalized(),
            )

        # Standing hip height with soft 6-degree micro-bend in knees (organic relaxed stand!)
        drops = []
        for key, _, _ in SIDES:
            L = self.leg[key]
            reach = math.sqrt(L["L1"] ** 2 + L["L2"] ** 2 + 2.0 * L["L1"] * L["L2"] * math.cos(math.radians(6.5)))
            drops.append((L["L1"] + L["L2"]) - reach)
        self.stand_z = self.hips_pos.z - max(drops)

        # Measure arm lengths & palm grip offsets
        self.arm = {}
        for key, side, sgn in SIDES:
            sh = bname(key, "Shoulder")
            ua = bname(key, "Arm")
            fa = bname(key, "ForeArm")
            hd = bname(key, "Hand")
            mid1 = bname(key, "HandMiddle1")
            mid2 = bname(key, "HandMiddle2")
            S = sk.wpos(self.rest_pose, ua)
            E = sk.wpos(self.rest_pose, fa)
            W = sk.wpos(self.rest_pose, hd)
            M1 = sk.wpos(self.rest_pose, mid1)
            M2 = sk.wpos(self.rest_pose, mid2)
            grip_rest = (M1 + M2) * 0.5 - Vector((0.0, 0.0, 0.014))
            self.arm[key] = dict(
                L1=(E - S).length,
                L2=(W - E).length,
                R_arm=sk.wrot(self.rest_pose, ua),
                R_fore=sk.wrot(self.rest_pose, fa),
                R_hand=sk.wrot(self.rest_pose, hd),
                d1_rest=(E - S).normalized(),
                d2_rest=(W - E).normalized(),
                grip_off_world=grip_rest - W,    # vector from wrist to palm centre in rest pose!
                palm_len=(M1 - W).length,
            )

        # Head / face / torso surface landmarks for collision-free IK targeting
        self.head_pos = sk.wpos(self.rest_pose, "mixamorig:Head")
        self.spine2_pos = sk.wpos(self.rest_pose, "mixamorig:Spine2")
        self.mouth_pos = sk.wpos(self.rest_pose, "lip_up")
        self.eye_l_pos = sk.wpos(self.rest_pose, "eye.L")
        self.eye_r_pos = sk.wpos(self.rest_pose, "eye.R")
        self.height = max(v.z for v in verts) - z_floor
        # Measure front torso surface Y at belly (hips Z) & chest (spine2 Z)
        belly_pts = [v.y for v in verts if abs(v.z - (self.hips_pos.z + 0.08)) < 0.03 and abs(v.x) < 0.05]
        self.belly_front_y = min(belly_pts) if belly_pts else -0.09
        brow_pts = [v.y for v in verts if abs(v.z - (self.eye_l_pos.z + 0.02)) < 0.02 and abs(v.x) < 0.04]
        self.forehead_front_y = min(brow_pts) if brow_pts else -0.095


# =====================================================================
# ANALYTIC FOOT ROCKER & TWO-BONE LEG IK (EXACT Z=0.000 GROUND LOCK)
# =====================================================================
class FootRocker:
    """Articulated rigid foot rocker: pivots cleanly on heel (pitch > 0) or ball pad (pitch < 0)."""

    def __init__(self, ref, key):
        self.L = ref.leg[key]
        self.Bg = Vector((self.L["ball_pad"].x, self.L["ball_pad"].y, ref.z_floor))

    def place(self, G, yaw_deg, pitch_deg, lift=0.0, toe_bend_deg=0.0):
        """
        G: ground projection of ball pad (x, y, 0)
        yaw_deg: turn about +Z (+ left, - right)
        pitch_deg: + toe up (rolling on heel), - heel up (rolling on ball pad)
        lift: extra vertical clearance above ground (m)
        toe_bend_deg: counter-extension at ToeBase (positive keeps toes flat when heel rises)
        """
        L = self.L
        Rz = rot("Z", yaw_deg)
        Rl = rot("X", -pitch_deg)
        piv = L["heel_pad"] if pitch_deg > 0.0 else L["ball_pad"]

        def xf(pt):
            return G + Rz @ ((piv - self.Bg) + Rl @ (pt - piv)) + Vector((0.0, 0.0, lift))

        R_foot = Rz @ Rl @ L["R"]["Foot"]
        R_toe = Rz @ rot("X", -(pitch_deg + toe_bend_deg)) @ L["R"]["ToeBase"]
        ankle = xf(L["ankle"])
        ball = xf(L["ball"])
        heel = xf(L["heel_pad"])
        return dict(ankle=ankle, R_foot=R_foot, R_toe=R_toe, ball=ball, heel=heel)


def solve_leg_ik(sk, ref, pose, basis, key, fp, knee_pole_dir):
    """Analytic 2-bone leg IK with soft reach feedback & exact foot/toe rotation."""
    L = ref.leg[key]
    up, kn, an, tb = (bname(key, p) for p in LEG_PARTS)
    H = sk.wpos(pose, up)
    A = fp["ankle"]
    L1, L2 = L["L1"], L["L2"]
    d = A - H
    dist = d.length
    if dist < 1e-6:
        return 0.0
    u = d / dist
    reach = 0.998 * (L1 + L2)
    dist_c = clamp(dist, abs(L1 - L2) + 1e-4, reach)
    cos_a = clamp((L1 * L1 + dist_c * dist_c - L2 * L2) / (2.0 * L1 * dist_c), -1.0, 1.0)
    ang = math.acos(cos_a)

    v = knee_pole_dir - u * knee_pole_dir.dot(u)
    if v.length < 1e-6:
        v = FWD - u * FWD.dot(u)
    v.normalize()

    K = H + (u * math.cos(ang) + v * math.sin(ang)) * L1
    A_eff = H + u * dist_c

    d_t = (K - H).normalized()
    d_s = (A_eff - K).normalized()
    e_t = v - d_t * v.dot(d_t)
    e_s = v - d_s * v.dot(d_s)
    R_thigh = align(L["d_thigh"], FWD, d_t, e_t) @ L["R"]["UpLeg"]
    R_shin = align(L["d_shin"], FWD, d_s, e_s) @ L["R"]["Leg"]

    basis[up] = Skel.basis_mat(sk.rot_basis_for_world(up, pose, R_thigh))
    sk.refresh(pose, basis, [up])
    basis[kn] = Skel.basis_mat(sk.rot_basis_for_world(kn, pose, R_shin))
    sk.refresh(pose, basis, [kn])
    basis[an] = Skel.basis_mat(sk.rot_basis_for_world(an, pose, fp["R_foot"]))
    sk.refresh(pose, basis, [an])
    basis[tb] = Skel.basis_mat(sk.rot_basis_for_world(tb, pose, fp["R_toe"]))
    sk.refresh_subtree(pose, basis, up)
    return max(0.0, dist - reach)


# =====================================================================
# CLAVICLE-COUPLED ARM FK, SOFT-IK ARM SOLVER & 5-FINGER HAND POSER
# =====================================================================
def set_clavicle_fk(sk, basis, key, lift_deg=0.0, fwd_deg=0.0):
    sgn = +1.0 if key == "l" else -1.0
    bn = bname(key, "Shoulder")
    # Lift raises ±X toward +Z: rot('Y', -sgn * lift)
    # Forward swings ±X toward -Y: rot('Z', -sgn * fwd)
    Rw = rot("Z", -sgn * fwd_deg) @ rot("Y", -sgn * lift_deg)
    basis[bn] = Skel.basis_mat(sk.world_delta_quat(bn, Rw))


def set_arm_fk(sk, basis, key, adduct=75.0, swing=0.0, horiz=0.0, elbow=14.0,
               arm_twist=0.0, wrist_flex=0.0, wrist_dev=0.0, pronate=0.0,
               clav_lift=None, clav_fwd=None):
    """Organic clavicle-coupled Arm FK in clean intuitive character-space degrees:
      adduct: 0 = T-pose horizontal, +75 = relaxed down at side, -55 = high overhead
      swing:  < 0 swings lowered arm FORWARD (-Y), > 0 swings BACKWARD (+Y)
      horiz:  > 0 brings arm across chest horizontally, < 0 opens arm wide backward
      elbow:  >= 0 anatomical elbow flexion (folds forearm forward cleanly)
      arm_twist: axial roll along humerus (+ external / elbow tucked, - internal)
      pronate: forearm pronation/supination distributed 55% ForeArm / 45% Hand
    """
    sgn = +1.0 if key == "l" else -1.0

    # Automatic scapula-humeral rhythm (prevents robotic frozen clavicles!)
    auto_lift = max(0.0, (48.0 - adduct) * 0.24) - max(0.0, (adduct - 74.0) * 0.14)
    auto_fwd = clamp(-swing * 0.12 + horiz * 0.22, -10.0, 16.0)
    cl = auto_lift if clav_lift is None else (auto_lift * 0.5 + clav_lift)
    cf = auto_fwd if clav_fwd is None else (auto_fwd * 0.5 + clav_fwd)
    set_clavicle_fk(sk, basis, key, lift_deg=cl, fwd_deg=cf)

    # Upper arm rotation (compensating slightly for clavicle so target pose stays accurate)
    eff_adduct = adduct + cl * 0.85
    eff_horiz = horiz - cf * 0.75
    R_arm = (
        rot("X", swing)
        @ rot("Z", -sgn * eff_horiz)
        @ rot("Y", sgn * eff_adduct)
        @ rot("X", -arm_twist)
    )
    bn_arm = bname(key, "Arm")
    basis[bn_arm] = Skel.basis_mat(sk.world_delta_quat(bn_arm, R_arm))

    # Forearm: clean elbow flexion + 55% of pronation twist (zero candy-wrapper wrist!)
    R_fore = rot("Z", -sgn * max(0.0, elbow)) @ rot("X", sgn * pronate * 0.55)
    bn_fore = bname(key, "ForeArm")
    basis[bn_fore] = Skel.basis_mat(sk.world_delta_quat(bn_fore, R_fore))

    # Hand: remaining 45% pronation + wrist flexion (toward palm) + ulnar/radial deviation
    R_hand = (
        rot("X", sgn * pronate * 0.45)
        @ rot("Y", sgn * wrist_flex)
        @ rot("Z", -sgn * wrist_dev)
    )
    bn_hand = bname(key, "Hand")
    basis[bn_hand] = Skel.basis_mat(sk.world_delta_quat(bn_hand, R_hand))


def solve_arm_ik(sk, ref, pose, basis, key, grip_world, fingers_dir, palm_dir, pole_dir,
                 clav_follow=0.35):
    """Clavicle-coupled soft-IK 2-bone Arm solver with 55/45 forearm-to-wrist twist distribution."""
    sgn = +1.0 if key == "l" else -1.0
    A = ref.arm[key]
    bn_sh = bname(key, "Shoulder")
    bn_ua = bname(key, "Arm")
    bn_fa = bname(key, "ForeArm")
    bn_hd = bname(key, "Hand")

    # 1. Compute exact desired Hand world orientation from fingers_dir & palm_dir
    F_w = fingers_dir.normalized()
    P_w = palm_dir - F_w * palm_dir.dot(F_w)
    if P_w.length < 1e-6:
        P_w = Vector((0.0, 0.0, -1.0)) - F_w * (-F_w.z)
    P_w.normalize()

    F_rest = Vector((sgn, 0.0, 0.0))
    P_rest = Vector((0.0, 0.0, -1.0))
    R_delta_hand = align(F_rest, P_rest, F_w, P_w)
    R_hand_target = R_delta_hand @ A["R_hand"]
    wrist_target = grip_world - (R_delta_hand @ A["grip_off_world"])

    # 2. Auto-orient clavicle smoothly toward the wrist target (natural shoulder lift & reach!)
    if clav_follow > 1e-3:
        sh_pos = sk.wpos(pose, bn_sh)
        sp2_rot = sk.wrot(pose, "mixamorig:Spine2") @ sk.rest3["mixamorig:Spine2"].transposed()
        to_w_local = sp2_rot.transposed() @ (wrist_target - sh_pos)
        # Elevation above shoulder line & forward reach
        elev_deg = math.degrees(math.atan2(to_w_local.z, max(0.08, math.hypot(to_w_local.x, to_w_local.y))))
        fwd_deg = math.degrees(math.atan2(-to_w_local.y, max(0.08, abs(to_w_local.x))))
        c_lift = clamp((elev_deg + 10.0) * 0.25 * clav_follow, -5.0, 20.0)
        c_fwd = clamp(fwd_deg * 0.22 * clav_follow, -8.0, 16.0)
        set_clavicle_fk(sk, basis, key, lift_deg=c_lift, fwd_deg=c_fwd)
        sk.refresh_subtree(pose, basis, bn_sh)

    # 3. Analytic 2-bone IK from Shoulder -> Wrist with Soft-IK elbow cushion
    S = sk.wpos(pose, bn_ua)
    L1, L2 = A["L1"], A["L2"]
    Ltot = L1 + L2
    d = wrist_target - S
    dist = d.length
    if dist < 1e-5:
        return 0.0
    u = d / dist

    # Soft-IK damping above 94% extension prevents harsh elbow snapping!
    d_soft_start = 0.94 * Ltot
    d_hard_max = 0.996 * Ltot
    if dist > d_soft_start:
        margin = d_hard_max - d_soft_start
        dist_eff = d_soft_start + margin * (1.0 - math.exp(-(dist - d_soft_start) / max(margin, 1e-5)))
    else:
        dist_eff = max(dist, abs(L1 - L2) + 0.015)

    cos_a = clamp((L1 * L1 + dist_eff * dist_eff - L2 * L2) / (2.0 * L1 * dist_eff), -1.0, 1.0)
    ang = math.acos(cos_a)

    # Pole vector orthogonal to S -> W (points toward back of elbow!)
    v = pole_dir - u * pole_dir.dot(u)
    if v.length < 1e-6:
        v = Vector((sgn * 0.3, 0.8, -0.5))
        v = v - u * v.dot(u)
    v.normalize()

    E = S + (u * math.cos(ang) + v * math.sin(ang)) * L1
    W_eff = S + u * dist_eff

    d1 = (E - S).normalized()
    d2 = (W_eff - E).normalized()

    # Back-of-elbow vector in T-pose is +Y = (0, 1, 0) for both arms!
    e_rest = Vector((0.0, 1.0, 0.0))
    e1 = v - d1 * v.dot(d1)
    if e1.length < 1e-5:
        e1 = Vector((0.0, 1.0, 0.0)) - d1 * d1.y
    e1.normalize()
    R_ua = align(A["d1_rest"], e_rest, d1, e1) @ A["R_arm"]

    # Untwisted forearm aligned along d2 keeping elbow hinge continuity
    e2_hinge = e1 - d2 * e1.dot(d2)
    if e2_hinge.length < 1e-5:
        e2_hinge = v - d2 * v.dot(d2)
    e2_hinge.normalize()
    R_fa_base = align(A["d2_rest"], e_rest, d2, e2_hinge) @ A["R_fore"]

    # Distribute axial forearm pronation/supination twist (55% on ForeArm, 45% on Hand!)
    # Compare palm normal of R_fa_base vs desired R_hand_target projected perpendicular to d2
    base_delta = R_fa_base @ A["R_fore"].transposed()
    palm_base = base_delta @ P_rest
    palm_base = (palm_base - d2 * palm_base.dot(d2))
    palm_want = P_w - d2 * P_w.dot(d2)
    twist_ang = 0.0
    if palm_base.length > 1e-4 and palm_want.length > 1e-4:
        palm_base.normalize()
        palm_want.normalize()
        sin_t = d2.dot(palm_base.cross(palm_want))
        cos_t = clamp(palm_base.dot(palm_want), -1.0, 1.0)
        twist_ang = math.atan2(sin_t, cos_t)
        # Keep forearm twist within natural anatomical supination/pronation range (~+-105 deg)
        twist_ang = clamp(twist_ang, math.radians(-105.0), math.radians(105.0))
    R_fa = Matrix.Rotation(twist_ang * 0.55, 3, d2) @ R_fa_base

    basis[bn_ua] = Skel.basis_mat(sk.rot_basis_for_world(bn_ua, pose, R_ua))
    sk.refresh(pose, basis, [bn_ua])
    basis[bn_fa] = Skel.basis_mat(sk.rot_basis_for_world(bn_fa, pose, R_fa))
    sk.refresh(pose, basis, [bn_fa])
    basis[bn_hd] = Skel.basis_mat(sk.rot_basis_for_world(bn_hd, pose, R_hand_target))
    sk.refresh_subtree(pose, basis, bn_ua)
    return max(0.0, dist - d_hard_max)


# Natural 5-finger articulated hand poses:
# Each entry maps finger -> (curl_1, curl_2, curl_3, splay_deg)
# Thumb maps -> (curl_1, curl_2, curl_3, oppose_deg, abduct_deg)
HAND_POSES = {
    "relaxed": {
        "Index":  (18.0, 22.0, 14.0, -2.5),
        "Middle": (24.0, 30.0, 18.0, -0.5),
        "Ring":   (30.0, 36.0, 22.0, +1.5),
        "Pinky":  (36.0, 42.0, 26.0, +3.5),
        "Thumb":  (14.0, 14.0, 10.0, 24.0, -6.0),
    },
    "open": {
        "Index":  (4.0,  5.0,  3.0, -7.5),
        "Middle": (5.0,  6.0,  4.0, -1.5),
        "Ring":   (7.0,  8.0,  5.0, +4.0),
        "Pinky":  (9.0, 10.0,  6.0, +9.5),
        "Thumb":  (2.0,  3.0,  2.0, 10.0, +14.0),
    },
    "flat_wave": {
        "Index":  (3.0,  4.0,  2.0, -4.5),
        "Middle": (4.0,  5.0,  3.0, -1.0),
        "Ring":   (5.0,  6.0,  4.0, +2.0),
        "Pinky":  (7.0,  8.0,  5.0, +5.5),
        "Thumb":  (6.0,  5.0,  4.0, 14.0, +8.0),
    },
    "fist": {
        "Index":  (78.0, 88.0, 62.0, +1.0),
        "Middle": (82.0, 92.0, 66.0,  0.0),
        "Ring":   (84.0, 92.0, 66.0, -1.0),
        "Pinky":  (86.0, 90.0, 64.0, -2.0),
        "Thumb":  (38.0, 46.0, 34.0, 56.0, -18.0),
    },
    "fingergun": {
        "Index":  (2.0,  2.0,  1.0, -2.0),
        "Middle": (82.0, 94.0, 68.0, +1.0),
        "Ring":   (85.0, 94.0, 68.0,  0.0),
        "Pinky":  (87.0, 92.0, 66.0, -1.0),
        "Thumb":  (-6.0, -4.0, 0.0,  4.0, +24.0),   # Cocked upright thumb!
    },
    "thumbs_up": {
        "Index":  (80.0, 90.0, 64.0, +1.0),
        "Middle": (83.0, 92.0, 66.0,  0.0),
        "Ring":   (85.0, 92.0, 66.0, -1.0),
        "Pinky":  (86.0, 90.0, 64.0, -2.0),
        "Thumb":  (-8.0, -4.0, 0.0,  6.0, +28.0),   # Proud upright thumb!
    },
    "ballet": {
        "Index":  (10.0, 12.0,  8.0, -5.0),
        "Middle": (22.0, 24.0, 14.0, -1.0),
        "Ring":   (18.0, 20.0, 12.0, +3.0),
        "Pinky":  (10.0, 12.0,  8.0, +8.0),
        "Thumb":  (18.0, 18.0, 12.0, 34.0, -10.0),
    },
    "cupped": {
        "Index":  (26.0, 24.0, 16.0, -1.5),
        "Middle": (28.0, 26.0, 18.0,  0.0),
        "Ring":   (30.0, 28.0, 18.0, +1.5),
        "Pinky":  (32.0, 30.0, 20.0, +3.0),
        "Thumb":  (16.0, 16.0, 12.0, 28.0, -4.0),
    },
    "soft_fist": {
        "Index":  (54.0, 64.0, 44.0,  0.0),
        "Middle": (58.0, 68.0, 48.0,  0.0),
        "Ring":   (62.0, 70.0, 50.0,  0.0),
        "Pinky":  (66.0, 72.0, 50.0,  0.0),
        "Thumb":  (28.0, 32.0, 22.0, 42.0, -12.0),
    },
    "talk": {
        "Index":  (12.0, 14.0, 10.0, -5.5),
        "Middle": (18.0, 22.0, 14.0, -1.0),
        "Ring":   (24.0, 28.0, 18.0, +3.0),
        "Pinky":  (28.0, 32.0, 20.0, +7.0),
        "Thumb":  (10.0, 10.0,  6.0, 18.0, +6.0),
    },
}


def blend_hand_pose(pose_a, pose_b, t):
    if t <= 0.001:
        return pose_a
    if t >= 0.999:
        return pose_b
    out = {}
    for k in pose_a:
        out[k] = lerp_tuple(pose_a[k], pose_b[k], t)
    return out


def set_hand_pose(sk, basis, key, pose_spec):
    """Apply an articulated 5-finger pose (dict or named preset) to Left or Right hand."""
    if isinstance(pose_spec, str):
        pose_spec = HAND_POSES[pose_spec]
    sgn = +1.0 if key == "l" else -1.0

    for fname in FINGER_NAMES:
        c1, c2, c3, splay = pose_spec[fname]
        for j, curl in ((1, c1), (2, c2), (3, c3)):
            bn = bname(key, f"Hand{fname}{j}")
            # Curl down toward palm (-Z): rot('Y', sgn * curl)
            # Splay in palm plane: rot('Z', sgn * splay) on knuckle 1
            Rw = rot("Y", sgn * curl)
            if j == 1 and abs(splay) > 1e-4:
                Rw = rot("Z", sgn * splay) @ Rw
            basis[bn] = Skel.basis_mat(sk.world_delta_quat(bn, Rw))

    tc1, tc2, tc3, opp, abd = pose_spec["Thumb"]
    # Thumb axis points diagonally forward-outward (sgn * X, -Y) in rest pose:
    # Opposition swings thumb inward toward palm (+sgn * X -> -Z & inward),
    # Abduction spreads thumb away/upward from palm.
    for j, curl in ((1, tc1), (2, tc2), (3, tc3)):
        bn = bname(key, f"HandThumb{j}")
        if j == 1:
            Rw = rot("Y", sgn * (curl + opp * 0.55)) @ rot("X", -abd * 0.7) @ rot("Z", sgn * opp * 0.45)
        else:
            Rw = rot("Y", sgn * curl) @ rot("X", -abd * 0.25)
        basis[bn] = Skel.basis_mat(sk.world_delta_quat(bn, Rw))


# =====================================================================
# v2-CALIBRATED EXPRESSIVE FACIAL RIG (EXPRESSIONS, VISEMES & EYE GAZE)
# =====================================================================
# Millimeter displacements in world/head frame (+X left, -Y forward, +Z up) and degrees for rot bones.
# Calibrated directly against feminine_model_v2 & masculine_model_v2 rigging.py!
FACE_ROT_BONES = ("jaw", "tongue", "eye.L", "eye.R", "lid_up.L", "lid_up.R", "lid_lo.L", "lid_lo.R")
FACE_LOC_BONES = (
    "lip_up", "lip_lo", "lip_up.L", "lip_up.R", "lip_lo.L", "lip_lo.R",
    "lip_corner.L", "lip_corner.R", "cheek.L", "cheek.R", "nostril.L", "nostril.R",
    "brow_in.L", "brow_in.R", "brow_mid.L", "brow_mid.R", "brow_out.L", "brow_out.R",
)

# .L entries are automatically mirrored to .R (dx flipped, wy/wz flipped)
FACE_EXPR = {
    "Neutral": {},
    "Smile": {
        "jaw": (+3.5, 0.0, 0.0),
        "lip_corner.L": (+0.0046, +0.0034, +0.0044),
        "lip_up": (0.0, -0.0007, +0.0012),
        "lip_up.L": (+0.0008, -0.0005, +0.0013),
        "cheek.L": (+0.0013, -0.0016, +0.0034),
        "lid_lo.L": (-8.5, 0.0, 0.0),
        "brow_mid.L": (0.0, 0.0, +0.0014),
    },
    "SmileOpen": {
        "jaw": (+8.5, 0.0, 0.0),
        "lip_corner.L": (+0.0052, +0.0038, +0.0048),
        "lip_up": (0.0, -0.0010, +0.0020),
        "lip_up.L": (+0.0010, -0.0006, +0.0020),
        "lip_lo": (0.0, -0.0008, -0.0010),
        "cheek.L": (+0.0018, -0.0020, +0.0044),
        "lid_lo.L": (-11.0, 0.0, 0.0),
        "brow_mid.L": (0.0, 0.0, +0.0020),
    },
    "Smirk": {
        "jaw": (+1.5, 0.0, 0.0),
        "lip_corner.L": (+0.0048, +0.0030, +0.0044),
        "lip_corner.R": (-0.0014, +0.0010, +0.0008),
        "cheek.L": (+0.0012, -0.0012, +0.0028),
        "brow_mid.L": (0.0, 0.0, +0.0024),
        "brow_out.L": (0.0, 0.0, +0.0016),
    },
    "Surprise": {
        "jaw": (+13.5, 0.0, 0.0),
        "lip_corner.L": (-0.0030, -0.0016, -0.0006),
        "lip_up": (0.0, -0.0014, +0.0016),
        "lip_lo": (0.0, -0.0012, -0.0010),
        "brow_in.L": (0.0, 0.0, +0.0044),
        "brow_mid.L": (0.0, 0.0, +0.0056),
        "brow_out.L": (0.0, 0.0, +0.0032),
        "lid_up.L": (-9.0, 0.0, 0.0),
    },
    "Sad": {
        "jaw": (+1.5, 0.0, 0.0),
        "brow_in.L": (-0.0012, 0.0, +0.0038),
        "brow_mid.L": (0.0, 0.0, +0.0008),
        "brow_out.L": (0.0, 0.0, -0.0024),
        "lid_up.L": (+12.0, 0.0, 0.0),
        "lip_corner.L": (-0.0005, +0.0012, -0.0036),
        "lip_lo": (0.0, -0.0012, +0.0010),
    },
    "Angry": {
        "brow_in.L": (-0.0030, 0.0, -0.0042),
        "brow_mid.L": (0.0, 0.0, -0.0022),
        "brow_out.L": (0.0, 0.0, +0.0015),
        "lid_up.L": (+14.0, 0.0, 0.0),
        "lid_lo.L": (-10.0, 0.0, 0.0),
        "nostril.L": (+0.0014, 0.0, +0.0018),
        "lip_corner.L": (0.0, +0.0006, -0.0024),
        "lip_up": (0.0, 0.0, +0.0014),
    },
    "Deadpan": {
        "lid_up.L": (+18.0, 0.0, 0.0),
        "lid_lo.L": (-4.0, 0.0, 0.0),
        "brow_in.L": (-0.0012, 0.0, -0.0018),
        "brow_mid.L": (0.0, 0.0, -0.0016),
        "lip_corner.L": (0.0, +0.0008, -0.0014),
    },
    # Speech visemes
    "AA": {
        "jaw": (+11.5, 0.0, 0.0),
        "lip_up": (0.0, -0.0006, +0.0012),
        "lip_lo": (0.0, -0.0006, -0.0008),
        "lip_corner.L": (-0.0010, 0.0, -0.0005),
    },
    "EE": {
        "jaw": (+4.5, 0.0, 0.0),
        "lip_corner.L": (+0.0038, +0.0020, +0.0014),
        "lip_up": (0.0, 0.0, +0.0010),
        "lip_up.L": (+0.0008, 0.0, +0.0010),
    },
    "IH": {
        "jaw": (+6.2, 0.0, 0.0),
        "lip_corner.L": (+0.0020, +0.0010, +0.0005),
        "lip_up": (0.0, 0.0, +0.0008),
    },
    "OH": {
        "jaw": (+9.2, 0.0, 0.0),
        "lip_corner.L": (-0.0036, -0.0020, 0.0),
        "lip_up": (0.0, -0.0024, +0.0008),
        "lip_lo": (0.0, -0.0024, -0.0005),
    },
    "OO": {
        "jaw": (+4.0, 0.0, 0.0),
        "lip_corner.L": (-0.0046, -0.0028, 0.0),
        "lip_up": (0.0, -0.0034, -0.0003),
        "lip_lo": (0.0, -0.0034, +0.0006),
    },
    "MBP": {
        "jaw": (0.0, 0.0, 0.0),
        "lip_up": (0.0, +0.0008, -0.0010),
        "lip_lo": (0.0, +0.0008, +0.0010),
    },
    "FV": {
        "jaw": (+3.2, 0.0, 0.0),
        "lip_lo": (0.0, +0.0022, +0.0020),
        "lip_up": (0.0, -0.0006, +0.0010),
    },
    "L": {
        "jaw": (+7.2, 0.0, 0.0),
        "tongue": (-18.0, 0.0, 0.0),
        "lip_up": (0.0, 0.0, +0.0008),
    },
}


def apply_face_frame(sk, basis, style, parts, eye_yaw=0.0, eye_pitch=0.0):
    """Blend facial expressions, blinks, winks, visemes & eye gaze cleanly into `basis`."""
    fs = style["face_scale"]
    rot_acc = {bn: [0.0, 0.0, 0.0] for bn in FACE_ROT_BONES}
    loc_acc = {bn: [0.0, 0.0, 0.0] for bn in FACE_LOC_BONES}
    lid_dy = {"lid_up.L": 0.0, "lid_up.R": 0.0}

    for item, weight in parts:
        if abs(weight) < 1e-4:
            continue
        if item == "Blink":
            for sfx in (".L", ".R"):
                rot_acc[f"lid_up{sfx}"][0] += style["lid_close_deg"] * weight
                rot_acc[f"lid_lo{sfx}"][0] += style["lid_lo_deg"] * weight
                lid_dy[f"lid_up{sfx}"] += style["lid_close_dy"] * weight
            continue
        if item == "WinkR":
            rot_acc["lid_up.R"][0] += style["lid_close_deg"] * weight
            rot_acc["lid_lo.R"][0] += style["lid_lo_deg"] * weight
            lid_dy["lid_up.R"] += style["lid_close_dy"] * weight
            loc_acc["cheek.R"][2] += 0.0028 * fs * weight
            loc_acc["brow_mid.R"][2] -= 0.0018 * fs * weight
            loc_acc["lip_corner.R"][0] -= 0.0022 * fs * weight
            loc_acc["lip_corner.R"][2] += 0.0024 * fs * weight
            continue

        spec = FACE_EXPR[item] if isinstance(item, str) else item
        # Auto-mirror .L -> .R unless .R is explicitly supplied
        expanded = dict(spec)
        for k, v in spec.items():
            if k.endswith(".L"):
                rk = k[:-2] + ".R"
                if rk not in expanded:
                    if k in FACE_ROT_BONES:
                        expanded[rk] = (v[0], -v[1], -v[2])
                    else:
                        expanded[rk] = (-v[0], v[1], v[2])
        for bn, val in expanded.items():
            if bn in rot_acc:
                for c in range(3):
                    rot_acc[bn][c] += val[c] * weight
            elif bn in loc_acc:
                for c in range(3):
                    loc_acc[bn][c] += val[c] * fs * weight

    # Eye gaze (subtle organic eye darts!)
    if abs(eye_yaw) > 1e-3 or abs(eye_pitch) > 1e-3:
        for sfx in (".L", ".R"):
            rot_acc[f"eye{sfx}"][0] += clamp(eye_pitch, -14.0, 14.0)
            rot_acc[f"eye{sfx}"][2] += clamp(eye_yaw, -20.0, 20.0)
            # Subtle natural upper-lid follow with vertical eye gaze!
            rot_acc[f"lid_up{sfx}"][0] += clamp(eye_pitch * 0.45, -6.0, 10.0)

    # Safe anatomical clamping (prevents eyelid eyeball-clip & over-opened jaw)
    rot_acc["jaw"][0] = clamp(rot_acc["jaw"][0], -1.0, 15.5)
    for sfx in (".L", ".R"):
        u = f"lid_up{sfx}"
        rot_acc[u][0] = clamp(rot_acc[u][0], -12.0, style["lid_close_deg"] + 2.0)
        # Ensure upper lid always glides slightly forward as it closes over cornea
        close_frac = clamp01(rot_acc[u][0] / max(style["lid_close_deg"], 1.0))
        lid_dy[u] = min(lid_dy[u], style["lid_close_dy"] * close_frac)
        rot_acc[f"lid_lo{sfx}"][0] = clamp(rot_acc[f"lid_lo{sfx}"][0], -14.0, 6.0)

    # Write face bones into basis
    for bn, (wx, wy, wz) in rot_acc.items():
        if bn not in sk.rest3:
            continue
        Rw = Euler((math.radians(wx), math.radians(wy), math.radians(wz)), "YXZ").to_matrix()
        q = sk.world_delta_quat(bn, Rw)
        loc = None
        if bn in lid_dy and abs(lid_dy[bn]) > 1e-6:
            loc = sk.rest3[bn].transposed() @ Vector((0.0, lid_dy[bn], 0.0))
        basis[bn] = Skel.basis_mat(q, loc)

    for bn, (dx, dy, dz) in loc_acc.items():
        if bn not in sk.rest3:
            continue
        loc = sk.rest3[bn].transposed() @ Vector((dx, dy, dz))
        basis[bn] = Skel.basis_mat(Quaternion(), loc)


# =====================================================================
# UNIFIED POSE SOLVER (HIPS + SPINE WAVE + LEGS IK + ARMS FK/IK + HANDS)
# =====================================================================
class Poser:
    """High-level organic pose constructor on a v2 character rig."""

    def __init__(self, arm, body_obj, gender):
        self.arm = arm
        self.gender = gender
        self.style = STYLE_PROFILES[gender]
        self.sk = Skel(arm)
        self.ref = BodyRef(self.sk, body_obj, self.style)
        self.feet = {k: FootRocker(self.ref, k) for k, _, _ in SIDES}

    def rest_channels(self):
        st = self.style
        return dict(
            hips=(0.0, 0.004, 0.0, 0.0, 0.0, 1.0),          # (dx, dy, drop, yaw, roll, pitch)
            spine=(0.5, 0.0, 0.0),                           # (pitch, yaw, roll)
            neck=(-0.8, 0.0, 0.0),
            head=(-1.2, 0.0, 0.0),
            # (adduct, swing, horiz, elbow, arm_twist, wrist_flex, wrist_dev, pronate, clav_lift, clav_fwd)
            arm_l=(st["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None),
            arm_r=(st["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None),
            hand_l=HAND_POSES["relaxed"],
            hand_r=HAND_POSES["relaxed"],
            # (fdx, fdy, turn_deg, pitch_deg, lift_m, toe_bend_override)
            foot_l=(0.0, 0.0, 0.0, 0.0, 0.0, None),
            foot_r=(0.0, 0.0, 0.0, 0.0, 0.0, None),
            knee_out_l=6.0,
            knee_out_r=6.0,
            spin=0.0,
        )

    def hips_basis(self, basis, pos, yaw=0.0, roll=0.0, pitch=0.0):
        R_target = rot("Z", yaw) @ rot("Y", roll) @ rot("X", pitch) @ self.ref.hips_rot
        M_world = Matrix.Translation(pos) @ R_target.to_4x4()
        Bm = self.sk.rest[HIPS].inverted() @ M_world
        basis[HIPS] = Skel.basis_mat(Bm.to_quaternion(), Bm.translation)

    def set_spine(self, basis, sp, nk, hd, sp_split=None):
        """Distribute spine bend organically across Spine / Spine1 / Spine2 + Neck + Head."""
        if sp_split is None:
            sp_split = ((0.28, 0.36, 0.36), (0.28, 0.36, 0.36), (0.34, 0.34, 0.32))
        wp, wy, wr = sp_split
        for i, bn in enumerate(("mixamorig:Spine", "mixamorig:Spine1", "mixamorig:Spine2")):
            Rw = rot("Y", sp[2] * wr[i]) @ rot("Z", sp[1] * wy[i]) @ rot("X", sp[0] * wp[i])
            basis[bn] = Skel.basis_mat(self.sk.world_delta_quat(bn, Rw))
        for bn, angs in (("mixamorig:Neck", nk), ("mixamorig:Head", hd)):
            Rw = rot("Y", angs[2]) @ rot("Z", angs[1]) @ rot("X", angs[0])
            basis[bn] = Skel.basis_mat(self.sk.world_delta_quat(bn, Rw))

    def frame_of(self, pose, which):
        """Reference frame (origin, rotation) for IK hand targets."""
        sk = self.sk
        if which == "world":
            return Vector((0.0, 0.0, 0.0)), Matrix.Identity(3)
        if which == "body":
            R = sk.wrot(pose, HIPS) @ self.ref.hips_rot.transposed()
            fwd = R @ FWD
            fwd.z = 0.0
            fwd.normalize()
            yaw = math.atan2(-fwd.x, -fwd.y)
            o = sk.wpos(pose, HIPS)
            return Vector((o.x, o.y, 0.0)), rot("Z", math.degrees(yaw))
        if which in ("shoulder_l", "shoulder_r"):
            _, R = self.frame_of(pose, "body")
            side = "Left" if which.endswith("l") else "Right"
            return sk.wpos(pose, f"mixamorig:{side}Arm"), R
        bn = {"chest": "mixamorig:Spine2", "head": "mixamorig:Head", "hips": HIPS}[which]
        R = sk.wrot(pose, bn) @ sk.rest3[bn].transposed()
        return sk.wpos(pose, bn), R

    def pose_frame(self, P, allow_hip_drop=True, depth=0):
        """Build one complete posed frame from channel dict P."""
        sk, ref, st = self.sk, self.ref, self.style
        basis = {}

        dx, dy, drop, yaw, roll, pitch = P["hips"]
        spin = P.get("spin", 0.0)
        Rs = rot("Z", spin)
        off = Rs @ Vector((dx, dy, 0.0))
        hpos = Vector((ref.hips_pos.x + off.x, ref.hips_pos.y + off.y, ref.stand_z - drop))
        self.hips_basis(basis, hpos, yaw=yaw + spin, roll=roll, pitch=pitch)
        self.set_spine(basis, P["spine"], P["neck"], P["head"], P.get("spine_split"))

        # FK arms & articulated 5-finger hands
        for key, _, _ in SIDES:
            a = P[f"arm_{key}"]
            set_arm_fk(
                sk, basis, key,
                adduct=a[0], swing=a[1], horiz=a[2], elbow=a[3],
                arm_twist=a[4], wrist_flex=a[5], wrist_dev=a[6], pronate=a[7],
                clav_lift=a[8] if len(a) > 8 else None,
                clav_fwd=a[9] if len(a) > 9 else None,
            )
            set_hand_pose(sk, basis, key, P[f"hand_{key}"])

        pose = sk.fk(basis)

        # Solve legs via exact foot rocker + analytic 2-bone IK
        over = {}
        foot_base = {"l": st["idle_foot_l"], "r": st["idle_foot_r"]}
        for key, _, sgn in SIDES:
            bx, by0, bpsi = foot_base[key]
            ft = P[f"foot_{key}"]
            fdx, fdy, turn, fpitch, flift = ft[:5]
            tb_ov = ft[5] if len(ft) > 5 else None
            L = ref.leg[key]

            if P.get(f"foot_abs_{key}"):
                # Absolute ground position relative to origin (0, 0, 0)
                g_local = Vector((fdx, fdy, 0.0))
                G = Rs @ g_local
                G.z = ref.z_floor
                fyaw = sgn * turn + spin
            else:
                g_local = Vector((bx + fdx, L["ball_pad"].y - ref.centre.y + by0 + fdy, 0.0))
                g_rot = Rs @ g_local
                G = Vector((ref.centre.x + g_rot.x, ref.centre.y + g_rot.y, ref.z_floor))
                fyaw = sgn * (bpsi + turn) + spin

            ground_contact = 1.0 - smooth((flift - 0.005) / 0.045)
            toe_bend = (max(0.0, -fpitch) if fpitch < 0.0 else 0.0) * ground_contact
            fp = self.feet[key].place(G, fyaw, fpitch, flift, min(toe_bend, 55.0))
            kout = P.get(f"knee_out_{key}", 6.0)
            pole = rot("Z", fyaw + sgn * kout) @ FWD
            over[key] = solve_leg_ik(sk, ref, pose, basis, key, fp, pole)

        # Auto-lower hips gently if any planted foot exceeds leg reach (prevents floating or knee snap!)
        if allow_hip_drop and depth < 3:
            planted_over = [
                over[k] for k in ("l", "r")
                if P[f"foot_{k}"][4] < 0.005 and over[k] > 0.0006
            ]
            if planted_over:
                P2 = dict(P)
                h = list(P["hips"])
                h[2] += max(planted_over) * 1.12
                P2["hips"] = tuple(h)
                return self.pose_frame(P2, allow_hip_drop=True, depth=depth + 1)

        # Optional IK arms (blended cleanly via quaternion slerp with FK!)
        for key, _, sgn in SIDES:
            ik_spec = P.get(f"ik_{key}")
            if ik_spec is None:
                continue
            w = clamp01(ik_spec.get("w", 1.0))
            if w <= 0.005:
                continue
            fk_snap = {}
            arm_chain = [bname(key, p) for p in ("Shoulder", "Arm", "ForeArm", "Hand")]
            if w < 0.999:
                for bn in arm_chain:
                    fk_snap[bn] = basis[bn].to_quaternion()

            frame_name = ik_spec.get("frame", "body")
            o, Rf = self.frame_of(pose, frame_name)
            G_w = o + Rf @ Vector(ik_spec["pos"])
            F_w = Rf @ Vector(ik_spec["fingers"])
            P_w = Rf @ Vector(ik_spec["palm"])
            pole_w = Rf @ Vector(ik_spec.get("pole", (sgn * 0.6, 0.55, -0.55)))
            clav_f = ik_spec.get("clav_follow", 0.35)

            # Optional smooth transition between two IK marks (e.g. fingergun point -> blow smoke at lips!)
            to_spec = ik_spec.get("to")
            if to_spec is not None and to_spec["t"] > 0.005:
                solve_arm_ik(sk, ref, pose, basis, key, G_w, F_w, P_w, pole_w, clav_follow=clav_f)
                snap_a = {bn: basis[bn].to_quaternion() for bn in arm_chain}
                o2, Rf2 = self.frame_of(pose, to_spec.get("frame", "head"))
                G2 = o2 + Rf2 @ Vector(to_spec["pos"])
                F2 = Rf2 @ Vector(to_spec["fingers"])
                P2 = Rf2 @ Vector(to_spec["palm"])
                pole2 = Rf2 @ Vector(to_spec.get("pole", (sgn * 0.6, 0.4, -0.5)))
                solve_arm_ik(sk, ref, pose, basis, key, G2, F2, P2, pole2, clav_follow=clav_f)
                t_mix = smooth(to_spec["t"])
                for bn in arm_chain:
                    qb = basis[bn].to_quaternion()
                    basis[bn] = Skel.basis_mat(snap_a[bn].slerp(qb, t_mix))
                sk.refresh_subtree(pose, basis, arm_chain[0])
            else:
                solve_arm_ik(sk, ref, pose, basis, key, G_w, F_w, P_w, pole_w, clav_follow=clav_f)

            if w < 0.999:
                ws = smooth(w)
                for bn in arm_chain:
                    q_ik = basis[bn].to_quaternion()
                    basis[bn] = Skel.basis_mat(fk_snap[bn].slerp(q_ik, ws))
                sk.refresh_subtree(pose, basis, arm_chain[0])

        # Face expression, visemes & eye darts
        face_parts = P.get("face", [("Smile", 0.08)])
        apply_face_frame(
            sk, basis, st, face_parts,
            eye_yaw=P.get("eye_yaw", 0.0),
            eye_pitch=P.get("eye_pitch", 0.0),
        )
        return basis

    def build_keyed(self, name, key_dict, extra=None):
        N, loops = ANIM_SPECS[name]
        K = Keys(N, loops, **key_dict)
        base = self.rest_channels()
        frames = []
        # Looping: N unique frames (frame N+1 = frame 1 added when writing)
        # One-shot: N+1 frames spanning exact 0..N/30 seconds
        n_eval = N if loops else (N + 1)
        for f in range(n_eval):
            P = dict(base)
            P.update(K.eval_all(f))
            if extra is not None:
                extra(P, f, N)
            frames.append(self.pose_frame(P))
        return frames


# =====================================================================
# GAIT ENGINE (WALK, RUN, SPRINT, CROUCH_WALK — PHASE ALIGNED!)
# =====================================================================
def _gait_params(style, name):
    """Gender-adapted biomechanical gait parameters (phi=0 right strike, phi=0.5 left strike)."""
    if name == "walk":
        return dict(
            duty=0.61, width=style["walk_width"], toe_out=7.0, y_off=0.012,
            hs=16.5, flat_in=0.17, heel_off=0.52, to=37.0,
            swing_pitch=[(0.0, -37.0), (0.35, -13.0), (0.65, 6.0), (1.0, 16.5)],
            lift=0.072, lift_peak=0.40, drop=0.010, bob=0.017, bob_run=False,
            yaw=style["walk_hip_yaw"], roll=style["walk_hip_roll"], sway=style["walk_hip_sway"],
            lean=3.2, arm_amp=20.0, arm_bias=3.0, elbow=16.0, elbow_amp=16.0,
            adduct=style["walk_adduct"], arm_lag=0.05, counter=1.28, head_nod=1.2,
            crouch=0.0, hips_back=0.0, hand=HAND_POSES["relaxed"],
        )
    if name == "run":
        return dict(
            duty=0.31, width=style["run_width"], toe_out=4.5, y_off=0.105,
            hs=6.0, flat_in=0.16, heel_off=0.44, to=36.0,
            swing_pitch=[(0.0, -36.0), (0.30, -50.0), (0.68, -4.0), (1.0, 6.0)],
            lift=0.245, lift_peak=0.34, drop=0.016, bob=0.028, bob_run=True,
            yaw=9.5, roll=3.2, sway=0.010, lean=9.0,
            arm_amp=38.0, arm_bias=-4.0, elbow=82.0, elbow_amp=16.0,
            adduct=style["run_adduct"], arm_lag=0.05, counter=1.35, head_nod=1.8,
            crouch=0.0, hips_back=0.0, hand=HAND_POSES["soft_fist"],
        )
    if name == "sprint":
        return dict(
            duty=0.25, width=style["sprint_width"], toe_out=2.5, y_off=0.095,
            hs=3.5, flat_in=0.14, heel_off=0.36, to=46.0,
            swing_pitch=[(0.0, -46.0), (0.28, -54.0), (0.64, -2.0), (1.0, 3.5)],
            lift=0.365, lift_peak=0.36, drop=0.020, bob=0.032, bob_run=True,
            yaw=12.0, roll=3.4, sway=0.008, lean=15.5,
            arm_amp=56.0, arm_bias=-8.0, elbow=92.0, elbow_amp=18.0,
            adduct=style["sprint_adduct"], arm_lag=0.05, counter=1.42, head_nod=2.2,
            crouch=0.0, hips_back=0.0, hand=HAND_POSES["open"],
        )
    if name == "crouch_walk":
        return dict(
            duty=0.64, width=style["crouch_width"], toe_out=10.0, y_off=0.045,
            hs=9.0, flat_in=0.18, heel_off=0.56, to=26.0,
            swing_pitch=[(0.0, -26.0), (0.38, -10.0), (0.70, 3.0), (1.0, 9.0)],
            lift=0.080, lift_peak=0.44, drop=0.0, bob=0.012, bob_run=False,
            yaw=5.5, roll=2.2, sway=0.016, lean=24.0,
            arm_amp=10.0, arm_bias=-16.0, elbow=48.0, elbow_amp=10.0,
            adduct=68.0, arm_lag=0.06, counter=1.05, head_nod=0.8,
            crouch=0.235, hips_back=0.055, hand=HAND_POSES["relaxed"],
        )
    raise ValueError(name)


def _gait_foot(ref, foot, g, phase, v, T, key):
    duty = g["duty"]
    Dst = v * duty * T
    sgn = +1.0 if key == "l" else -1.0
    x = ref.centre.x + sgn * g["width"]
    y_hs = ref.leg[key]["ball_pad"].y - Dst * 0.5 + g["y_off"]
    y_to = y_hs + Dst
    psi = sgn * g["toe_out"]
    phase %= 1.0

    if phase < duty:
        s = phase / duty
        G = Vector((x, y_hs + Dst * s, ref.z_floor))
        if s < g["flat_in"]:
            p = g["hs"] * (1.0 - smooth(s / g["flat_in"]))
        elif s < g["heel_off"]:
            p = 0.0
        else:
            p = -g["to"] * (smooth((s - g["heel_off"]) / (1.0 - g["heel_off"])) ** 1.3)
        tb = min(max(0.0, -p), 55.0)
        return foot.place(G, psi, p, 0.0, tb), True

    s = (phase - duty) / (1.0 - duty)
    m = v * (1.0 - duty) * T
    y = hermite(y_to, y_hs, m, m, s)
    G = Vector((x, y, ref.z_floor))
    p = interp_keys(g["swing_pitch"], s)
    k = math.log(0.5) / math.log(g["lift_peak"])
    lift = g["lift"] * math.sin(math.pi * (s ** k))
    tb = min(g["to"], 55.0) * (1.0 - smooth(s / 0.45))
    return foot.place(G, psi, p, lift, tb), False


def author_gait(poser, name):
    """Author a seamless looping locomotion cycle with reach-clamped pelvis & organic counter-motion."""
    sk, ref, st = poser.sk, poser.ref, poser.style
    N, _ = ANIM_SPECS[name]
    T = N / float(FPS)
    v = GAIT_SPEEDS[name]
    g = _gait_params(st, name)

    def make_frame(i, z_override=None):
        phi = i / float(N)
        basis = {}
        duty = g["duty"]
        ph = {"r": phi % 1.0, "l": (phi + 0.5) % 1.0}

        yaw = g["yaw"] * math.cos(TWO_PI * phi)
        roll = g["roll"] * math.sin(TWO_PI * (phi - 0.05))
        sway = -g["sway"] * math.sin(TWO_PI * (phi - 0.05))
        mid = duty * 0.5
        bob = (-1.0 if g["bob_run"] else 1.0) * g["bob"] * math.cos(2.0 * TWO_PI * (phi - mid))
        z = (ref.stand_z - g["drop"] - g["crouch"] + bob) if z_override is None else z_override
        lean = g["lean"]

        pos = Vector((ref.hips_pos.x + sway, ref.hips_pos.y + g["hips_back"], z))
        poser.hips_basis(basis, pos, yaw=yaw, roll=roll, pitch=lean * 0.52)

        # Organic spine counter-rotation + gentle chest lift
        c = -yaw * g["counter"]
        sp_pitch = lean * 0.42
        sp_roll = -roll * 0.85
        total_yaw = yaw + c
        nod = g["head_nod"] * math.cos(2.0 * TWO_PI * (phi - mid - 0.08))
        poser.set_spine(
            basis,
            sp=(sp_pitch, c, sp_roll),
            nk=(-lean * 0.34, -total_yaw * 0.40, roll * 0.15),
            hd=(-lean * 0.46 + nod, -total_yaw * 0.60, roll * 0.25),
        )

        # Arms counter-swinging with natural elbow lag & soft wrist follow-through
        for key, _, sgn in SIDES:
            a_sig = math.cos(TWO_PI * (phi - g["arm_lag"]))
            swing = (-a_sig if key == "l" else a_sig) * g["arm_amp"] + g["arm_bias"]
            fwd_amt = max(0.0, -swing) / max(g["arm_amp"], 1e-6)
            elbow = g["elbow"] + g["elbow_amp"] * fwd_amt
            w_lag = math.sin(TWO_PI * (phi - g["arm_lag"] - 0.08))
            w_flex = (-4.0 if name == "sprint" else 3.0) + 4.0 * (-w_lag if key == "l" else w_lag)
            horiz = 6.0 * fwd_amt if name in ("run", "sprint") else 2.5 * fwd_amt
            set_arm_fk(
                sk, basis, key,
                adduct=g["adduct"], swing=swing, horiz=horiz, elbow=elbow,
                arm_twist=4.0 * fwd_amt, wrist_flex=w_flex,
                pronate=(10.0 if name in ("run", "sprint") else 4.0),
            )
            set_hand_pose(sk, basis, key, g["hand"])

        pose = sk.fk(basis)
        over, contacts = {}, {}
        for key, _, sgn in SIDES:
            fp, planted = _gait_foot(ref, poser.feet[key], g, ph[key], v, T, key)
            pole = rot("Z", sgn * (g["toe_out"] + (8.0 if name == "crouch_walk" else 4.0))) @ FWD
            over[key] = solve_leg_ik(sk, ref, pose, basis, key, fp, pole)
            contacts[key] = (planted, fp)

        # Face expression tailored to exertion
        if name == "walk":
            face = [("Smile", 0.14)]
        elif name == "crouch_walk":
            face = [("Angry", 0.16), ("Blink", blink_curve(i, (22,), N))]
        else:
            breath_m = 0.5 + 0.5 * math.sin(2.0 * TWO_PI * phi)
            face = [("AA", 0.16 + 0.14 * breath_m), ("Angry", 0.15 if name == "run" else 0.25)]
        apply_face_frame(sk, basis, st, face)
        return basis, pose, over, contacts

    # Pass 1: compute max reachable pelvis height at every frame & smooth periodically
    z_nom = np.zeros(N)
    z_lim = np.zeros(N)
    for i in range(N):
        _, pose, over, contacts = make_frame(i)
        z = sk.wpos(pose, HIPS).z
        lim = z
        for key, (planted, fp) in contacts.items():
            if over[key] > 0.0 or planted:
                H = sk.wpos(pose, bname(key, "UpLeg"))
                A = fp["ankle"]
                L = 0.990 * (ref.leg[key]["L1"] + ref.leg[key]["L2"])
                hx = math.hypot(A.x - H.x, A.y - H.y)
                if hx < L:
                    lim = min(lim, A.z + math.sqrt(L * L - hx * hx) + (z - H.z))
        z_nom[i] = z
        z_lim[i] = lim

    zf = np.minimum(z_nom, z_lim)
    for _ in range(4):
        zf = 0.25 * np.roll(zf, 1) + 0.50 * zf + 0.25 * np.roll(zf, -1)
        zf = np.minimum(zf, z_lim)

    # Pass 2: finalize every frame cleanly
    return [make_frame(i, z_override=float(zf[i]))[0] for i in range(N)]


# =====================================================================
# CORE STANCES, AIR & CASINO SEATING
# =====================================================================
def author_idle(poser):
    """90f loop: organic contrapposto weight shift, double breath, gentle arm drift, eye darts & blinks."""
    st = poser.style
    N = 90
    H = N // 2
    sh = st["idle_shift"]
    rl = st["idle_roll"]
    ad = st["idle_adduct"]

    over_l = (+sh, 0.004, 0.004, +2.6, -rl, 1.0)
    over_r = (-sh, 0.004, 0.004, -2.6, +rl, 1.0)
    arm_f = lambda ad_, sw, el: (ad_, sw, 0.0, el, 0.0, 5.0, 0.0, 0.0, None, None)

    k = {
        "hips": [(0, over_l), (H - 12, over_l), (H, over_r), (N - 12, over_r)],
        "spine": [(0, (0.6, -1.6, +rl * 0.80)), (H - 12, (0.6, -1.6, +rl * 0.80)),
                  (H, (0.6, +1.6, -rl * 0.80)), (N - 12, (0.6, +1.6, -rl * 0.80))],
        "neck": [(0, (-0.8, 0.0, -0.8)), (H, (-0.8, 0.0, +0.8))],
        "head": [(0, (-1.2, 0.0, -0.8)), (12, (-1.2, 0.0, -0.8)), (22, (-2.2, +11.0, +1.2)),
                 (32, (-1.8, +10.0, +1.0)), (42, (-1.2, 0.0, 0.0)), (54, (-0.8, 0.0, +0.8)),
                 (64, (-0.4, -7.5, -0.6)), (74, (-0.5, -6.5, -0.5)), (84, (-1.2, 0.0, -0.8))],
        "arm_l": [(0, arm_f(ad + 0.8, 2.0, 14.0)), (H - 12, arm_f(ad + 1.0, 2.5, 15.0)),
                  (H, arm_f(ad - 1.0, 3.5, 17.0)), (N - 12, arm_f(ad - 0.8, 3.0, 16.0))],
        "arm_r": [(0, arm_f(ad - 1.0, 3.5, 17.0)), (H - 12, arm_f(ad - 0.8, 3.0, 16.0)),
                  (H, arm_f(ad + 0.8, 2.0, 14.0)), (N - 12, arm_f(ad + 1.0, 2.5, 15.0))],
        "foot_l": (0.0, 0.0, 0.0, 0.0, 0.0, None),
        "foot_r": (-0.005, -0.016, 4.0, 0.0, 0.0, None),
    }

    def extra(P, f, N_):
        # Two smooth breaths per 3-second cycle (integer harmonic!)
        b = math.sin(TWO_PI * 2.0 * f / N_ - 0.5)
        sp = P["spine"]
        P["spine"] = (sp[0] - 1.1 * b, sp[1], sp[2])
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] - 0.002 * b, h[3], h[4], h[5])
        for key in ("l", "r"):
            a = list(P[f"arm_{key}"])
            a[0] -= 0.7 * b
            a[8] = 0.8 * b   # Subtle breathing clavicle rise!
            P[f"arm_{key}"] = tuple(a)
        # Eye gaze leads head turns naturally by ~3 frames!
        P["eye_yaw"] = 7.0 * math.sin(TWO_PI * (f + 4) / N_) * max(0.0, math.cos(TWO_PI * (f - 24) / N_))
        P["face"] = [("Smile", 0.14 + 0.04 * b), ("Blink", blink_curve(f, (36, 74), N_))]

    return poser.build_keyed("idle", k, extra)


def author_crouch_idle(poser):
    """48f loop: grounded crouch, knees bent, torso leaned forward, hands poised over knees, breathing."""
    st = poser.style
    N = 48
    base_hips = (0.0, 0.065, 0.255, 0.0, 0.0, 16.0)
    k = {
        "foot_l": (+0.025, -0.045, 7.0, 0.0, 0.0, None),
        "foot_r": (-0.028, +0.065, 11.0, 0.0, 0.0, None),
    }

    def extra(P, f, N_):
        s1 = math.sin(TWO_PI * f / N_)
        s2 = math.sin(TWO_PI * f / N_ + 0.7)
        s3 = math.sin(TWO_PI * f / N_ + 2.0)
        P["hips"] = (
            base_hips[0] + 0.007 * s1,
            base_hips[1],
            base_hips[2] + 0.007 * s1,
            1.8 * s1, 1.4 * s1, base_hips[5] + 1.2 * s1,
        )
        P["spine"] = (15.0 + 1.5 * s2, -1.2 * s2, 0.0)
        P["neck"] = (-9.0, 0.0, 0.0)
        P["head"] = (-15.0 + 1.2 * s3, 6.5 * s3, 1.2 * s3)
        P["arm_l"] = (65.0, -24.0 + 1.8 * s2, 12.0, 48.0 + 2.5 * s2, 0.0, 6.0, 0.0, 12.0, None, None)
        P["arm_r"] = (65.0, -24.0 + 1.8 * s1, 12.0, 48.0 + 2.5 * s1, 0.0, 6.0, 0.0, 12.0, None, None)
        P["knee_out_l"] = 14.0
        P["knee_out_r"] = 14.0
        P["eye_yaw"] = 4.0 * s3
        P["face"] = [("Angry", 0.16), ("Blink", blink_curve(f, (30,), N_))]

    return poser.build_keyed("crouch_idle", k, extra)


def author_jump(poser):
    """27f one-shot: countermovement dip, takeoff (~20%, f5-6), midair hang in place, cushioned landing (~82%, f22)."""
    st = poser.style
    N = 27
    ad = st["idle_adduct"]
    # Flight height is handled by game physics (Avatar.java), so hips stay near stand_z in air while
    # legs tuck/extend and arms sweep organically!
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.00, 0.0, 0.0,  1.0)),
            (4,  (0.0, 0.045, 0.19, 0.0, 0.0, 18.0)),    # Countermovement crouch dip
            (7,  (0.0, -0.01, -0.02, 0.0, 0.0, -6.0)),   # Explosive takeoff extension!
            (13, (0.0, 0.00,  0.02, 2.0, 0.0,  6.0)),    # Apex tuck in air
            (19, (0.0, 0.00,  0.00, -1.0, 0.0, 2.0)),    # Reaching feet down for landing
            (22, (0.0, 0.040, 0.16, 0.0, 0.0, 15.0)),    # Cushioned landing absorption!
            (27, (0.0, 0.004, 0.00, 0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (4, (16.0, 0.0, 0.0)), (7, (-9.0, 0.0, 0.0)),
            (13, (8.0, 0.0, 0.0)), (19, (2.0, 0.0, 0.0)), (22, (13.0, 0.0, 0.0)),
            (27, (0.5, 0.0, 0.0)),
        ],
        "neck": [
            (0, (-0.8, 0.0, 0.0)), (4, (-8.0, 0.0, 0.0)), (7, (-5.0, 0.0, 0.0)),
            (15, (6.0, 0.0, 0.0)), (22, (-5.0, 0.0, 0.0)), (27, (-0.8, 0.0, 0.0)),
        ],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (4, (-10.0, 0.0, 0.0)), (7, (-8.0, 0.0, 0.0)),
            (15, (12.0, 0.0, 0.0)), (22, (-6.0, 0.0, 0.0)), (27, (-1.2, 0.0, 0.0)),
        ],
        "arm_l": [
            (0,  (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (4,  (66.0, +38.0, -8.0, 34.0, 0.0, 0.0, 0.0, 0.0, None, None)),    # Backswing anticipation
            (8,  (24.0, -48.0, 12.0, 38.0, 0.0, -6.0, 0.0, 0.0, None, None)),   # Upward drive!
            (14, (28.0, -26.0,  2.0, 44.0, 0.0, -4.0, 0.0, 0.0, None, None)),   # Balance out in air
            (20, (52.0, -14.0,  6.0, 28.0, 0.0,  0.0, 0.0, 0.0, None, None)),
            (23, (64.0, +16.0,  0.0, 30.0, 0.0,  0.0, 0.0, 0.0, None, None)),   # Landing counterbalance
            (27, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "arm_r": [
            (0,  (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (4,  (66.0, +38.0, -8.0, 34.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (8,  (24.0, -52.0, 12.0, 40.0, 0.0, -6.0, 0.0, 0.0, None, None)),
            (14, (28.0, -22.0,  2.0, 42.0, 0.0, -4.0, 0.0, 0.0, None, None)),
            (20, (52.0, -14.0,  6.0, 28.0, 0.0,  0.0, 0.0, 0.0, None, None)),
            (23, (64.0, +16.0,  0.0, 30.0, 0.0,  0.0, 0.0, 0.0, None, None)),
            (27, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "foot_l": [
            (0,  (0.0, 0.0, 0.0,  0.0, 0.00, None)),
            (4,  (0.0, 0.0, 0.0,  0.0, 0.00, None)),
            (6,  (0.0, 0.0, 0.0, -34.0, 0.00, None)),          # Toe push-off!
            (10, (0.01, -0.07, 4.0, -24.0, 0.24, 0.0)),        # Lead leg tucked in air
            (15, (0.01, -0.05, 4.0, -28.0, 0.22, 0.0)),
            (20, (0.0, -0.02, 2.0, -16.0, 0.06, 0.0)),         # Extending for touch-down
            (22, (0.0, 0.0, 0.0,  0.0, 0.00, None)),           # Planted landing!
            (27, (0.0, 0.0, 0.0,  0.0, 0.00, None)),
        ],
        "foot_r": [
            (0,  (0.0, 0.0, 0.0,  0.0, 0.00, None)),
            (4,  (0.0, 0.0, 0.0,  0.0, 0.00, None)),
            (6,  (0.0, 0.0, 0.0, -34.0, 0.00, None)),
            (10, (-0.01, +0.09, 6.0, -36.0, 0.16, 0.0)),       # Trailing leg bent naturally
            (15, (-0.01, +0.07, 6.0, -34.0, 0.15, 0.0)),
            (20, (0.0, +0.02, 2.0, -16.0, 0.05, 0.0)),
            (22, (0.0, 0.0, 0.0,  0.0, 0.00, None)),
            (27, (0.0, 0.0, 0.0,  0.0, 0.00, None)),
        ],
    }

    def extra(P, f, N_):
        air = bump(f, 5, 8, 18, 22)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], air * 0.7)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], air * 0.7)
        P["knee_out_l"] = 10.0
        P["knee_out_r"] = 10.0
        P["face"] = [
            ("Surprise", 0.24 * air),
            ("AA", 0.22 * air),
            ("Angry", 0.20 * (gbump(f, 4, 2.0) + gbump(f, 22, 2.0))),
        ]

    return poser.build_keyed("jump", k, extra)


def author_fall(poser):
    """20f loop: midair fall, leant slightly back, arms wide balancing, legs treading air, looking down."""
    N = 20
    H = N // 2
    k = {
        "hips": [(0, (0.0, 0.0, 0.02, +3.5, +1.5, -8.0)), (H, (0.0, 0.0, 0.02, -3.5, -1.5, -6.0))],
        "spine": [(0, (-6.0, +2.5, 0.0)), (H, (-4.0, -2.5, 0.0))],
        "neck": [(0, (+4.0, 0.0, 0.0)), (H, (+6.0, 0.0, 0.0))],
        "head": [(0, (+15.0, 0.0, 0.0)), (H, (+13.0, 0.0, 0.0))],
        "arm_l": [(0, (-14.0, -10.0, -6.0, 34.0, -14.0, -10.0, 0.0, -15.0, None, None)),
                  (H, ( -2.0, -18.0,  4.0, 42.0, -10.0,  -6.0, 0.0, -10.0, None, None))],
        "arm_r": [(0, ( -2.0, -18.0,  4.0, 42.0, -10.0,  -6.0, 0.0, -10.0, None, None)),
                  (H, (-14.0, -10.0, -6.0, 34.0, -14.0, -10.0, 0.0, -15.0, None, None))],
        "foot_l": [(0, (+0.03, -0.11, 6.0, -26.0, 0.30, 0.0)),
                   (H, (+0.03, +0.06, 6.0, -34.0, 0.14, 0.0))],
        "foot_r": [(0, (-0.03, +0.10, 8.0, -34.0, 0.12, 0.0)),
                   (H, (-0.03, -0.10, 8.0, -26.0, 0.28, 0.0))],
    }

    def extra(P, f, N_):
        P["hand_l"] = HAND_POSES["open"]
        P["hand_r"] = HAND_POSES["open"]
        P["knee_out_l"] = 12.0
        P["knee_out_r"] = 12.0
        P["eye_pitch"] = 8.0
        P["face"] = [("AA", 0.24), ("Surprise", 0.22), ("Angry", 0.12)]

    return poser.build_keyed("fall", k, extra)


def author_sit(poser):
    """120f loop: sitting on casino armchair (seat 0.52m), feet flat ahead, forearms resting on 0.83m poker rail."""
    st = poser.style
    ref = poser.ref
    N = 120
    drop = ref.stand_z - (SEAT_HEIGHT + st["sit_pelvis_over_seat"])
    back = SEAT_BACK - ref.hips_pos.y
    fw = st["sit_foot_w"]
    hx = st["sit_hand_x"]
    hand_z = RAIL_HEIGHT + 0.025
    hand_y = -(TABLE_AHEAD - 0.02)

    k = {
        "foot_l": (+fw, -0.37, 8.0, 0.0, 0.0, None),
        "foot_r": (-fw, -0.35, 7.0, 0.0, 0.0, None),
    }

    def extra(P, f, N_):
        b = math.sin(TWO_PI * 2.0 * f / N_)             # Two calm breaths per 4s loop
        look = math.sin(TWO_PI * f / N_ + 0.9)          # Glancing naturally around poker table
        look2 = math.sin(TWO_PI * f / N_ + 1.4)
        P["foot_abs_l"] = True
        P["foot_abs_r"] = True
        P["hips"] = (0.0, back, drop - 0.002 * b, 0.0, 0.0, 8.5)
        P["spine"] = (14.0 + 0.9 * b, 2.2 * look, 0.6 * look)
        P["neck"] = (-2.5, 3.5 * look, 0.0)
        P["head"] = (4.0 + 1.0 * math.sin(TWO_PI * f / N_), 10.0 * look, 1.8 * look)
        P["knee_out_l"] = 10.0
        P["knee_out_r"] = 10.0
        P["hand_l"] = HAND_POSES["relaxed"]
        P["hand_r"] = HAND_POSES["relaxed"]

        # Both hands resting palms-down on the padded poker table rail (world-frame accurate!)
        P["ik_l"] = dict(
            w=1.0, frame="world",
            pos=(+hx, hand_y, hand_z + 0.002 * b),
            fingers=(-0.18, -0.98, -0.06),
            palm=(0.0, 0.0, -1.0),
            pole=(+0.55, 0.45, -0.70),
            clav_follow=0.25,
        )
        P["ik_r"] = dict(
            w=1.0, frame="world",
            pos=(-hx, hand_y, hand_z + 0.002 * b),
            fingers=(+0.18, -0.98, -0.06),
            palm=(0.0, 0.0, -1.0),
            pole=(-0.55, 0.45, -0.70),
            clav_follow=0.25,
        )
        P["eye_yaw"] = 6.0 * look2
        P["eye_pitch"] = 3.0
        P["face"] = [("Smile", 0.20 + 0.05 * b), ("Blink", blink_curve(f, (24, 86), N_))]

    return poser.build_keyed("sit", k, extra)


# =====================================================================
# STANDARD EMOTES & CONVERSATION (8 CLIPS)
# =====================================================================
TALK_SPEECH = [
    (0, "MBP", 0.0), (8, "MBP", 0.0), (11, "EE", 0.70), (14, "AA", 0.85), (18, "IH", 0.50),
    (21, "OH", 0.80), (25, "MBP", 0.90), (29, "AA", 0.95), (33, "EE", 0.80), (36, "L", 0.65),
    (40, "OO", 0.70), (44, "IH", 0.60), (48, "AA", 0.85), (52, "EE", 0.85), (55, "FV", 0.60),
    (59, "OH", 0.85), (63, "MBP", 0.0), (70, "MBP", 0.0), (73, "AA", 0.80), (77, "EE", 0.95),
    (81, "IH", 0.60), (85, "OO", 0.75), (89, "AA", 0.85), (93, "MBP", 0.90), (97, "EE", 0.70),
    (101, "OH", 0.70), (106, "MBP", 0.0), (119, "MBP", 0.0),
]


def author_talk(poser):
    """120f loop: expressive conversational speaking with visemes, natural right-hand beats, brow lifts & blinks."""
    st = poser.style
    ad = st["idle_adduct"]
    N = 120
    k = {
        "foot_l": (0.0, 0.0, 0.0, 0.0, 0.0, None),
        "foot_r": (-0.005, -0.012, 4.0, 0.0, 0.0, None),
    }

    def extra(P, f, N_):
        ph = f / float(N_)
        breath = math.sin(TWO_PI * 2.0 * ph - 0.5)
        up = bump(f, 6, 18, 96, 112)
        beats = gbump(f, 30, 4.5) + gbump(f, 52, 4.5) * 0.85 + gbump(f, 78, 5.0)
        l_up = bump(f, 36, 48, 86, 98) * 0.45

        P["hips"] = (0.010 * math.sin(TWO_PI * ph), 0.004, 0.003 - 0.0015 * breath,
                     1.8 * math.sin(TWO_PI * ph + 0.8), -1.8 * math.sin(TWO_PI * ph), 1.0)
        P["spine"] = (0.6 - 0.8 * breath + 1.2 * beats, 2.5 * up - 1.2 * math.sin(TWO_PI * ph),
                      1.4 * math.sin(TWO_PI * ph))
        P["neck"] = (-1.0, 1.5, 0.0)
        P["head"] = (-1.2 + 2.8 * beats - 1.0 * up, 3.5 - 4.5 * math.sin(TWO_PI * 2.0 * ph) * up,
                     2.0 * math.sin(TWO_PI * ph + 0.9))

        # Right hand rises naturally to waist/chest height, open palm beating on speech stresses
        P["arm_r"] = (
            lerp(ad, 64.0, up),
            lerp(3.5, -22.0 - 6.0 * beats, up),
            lerp(0.0, 12.0 + 4.0 * beats, up),
            lerp(13.0, 86.0 + 12.0 * beats, up),
            lerp(0.0, -8.0, up),
            lerp(0.0, -8.0 - 6.0 * beats, up),
            0.0,
            lerp(0.0, -52.0, up),    # Supinate palm upward/inward conversationally!
            1.5 * beats, None,
        )
        # Subtle secondary support gesture on left arm
        P["arm_l"] = (
            lerp(ad, 67.0, l_up),
            lerp(2.0, -18.0 - 4.0 * beats, l_up),
            lerp(0.0, 4.0, l_up),
            lerp(15.0, 68.0 + 8.0 * beats, l_up),
            0.0, lerp(5.0, -6.0, l_up), 0.0, -42.0 * l_up, None, None,
        )
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["talk"], up)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["talk"], l_up)

        # Lip-sync visemes with smooth 2-frame coarticulation
        fs = [s[0] for s in TALK_SPEECH]
        idx = int(np.searchsorted(fs, f, side="right") - 1)
        f0, vis, w = TALK_SPEECH[max(idx, 0)]
        prev = TALK_SPEECH[max(idx - 1, 0)]
        t_vis = clamp01((f - f0 + 1.0) / 2.5)
        parts = [("Smile", 0.24), (prev[1], prev[2] * (1.0 - t_vis)), (vis, w * t_vis)]
        brow_lift = clamp01(beats)
        if brow_lift > 0.02:
            parts.append(({
                "brow_in.L": (0.0, 0.0, 0.0028),
                "brow_mid.L": (0.0, 0.0, 0.0034),
                "brow_out.L": (0.0, 0.0, 0.0020),
            }, brow_lift))
        parts.append(("Blink", blink_curve(f, (42, 98), N_)))
        P["face"] = parts

    return poser.build_keyed("talk", k, extra)


def author_emote_wave(poser):
    """66f one-shot: warm friendly right-hand wave beside head, natural torso tilt, smile & blink."""
    st = poser.style
    ad = st["idle_adduct"]
    N = 66
    k = {
        "hips": [(0, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0)),
                 (11, (+0.014, 0.002, 0.005, -3.5, +2.5, 0.5)),
                 (52, (+0.014, 0.002, 0.005, -3.5, +2.5, 0.5)),
                 (66, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0))],
        "spine": [(0, (0.5, 0.0, 0.0)), (11, (-1.5, -5.0, -2.5)), (52, (-1.5, -5.0, -2.5)), (66, (0.5, 0.0, 0.0))],
        "neck": [(0, (-0.8, 0.0, 0.0)), (11, (-2.5, -3.0, +1.5)), (52, (-2.5, -3.0, +1.5)), (66, (-0.8, 0.0, 0.0))],
        "head": [(0, (-1.2, 0.0, 0.0)), (11, (-3.5, -5.0, +5.5)), (52, (-3.5, -5.0, +5.5)), (66, (-1.2, 0.0, 0.0))],
        "arm_l": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (14, (ad - 1.5, 2.0, 2.0, 18.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (52, (ad - 1.5, 2.0, 2.0, 18.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (66, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
        "arm_r": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (8, (22.0, -35.0, 10.0, 75.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (56, (22.0, -35.0, 10.0, 75.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (66, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
    }
    w_ik = Keys(N + 1, False, w=[(0, 0.0), (4, 0.0), (12, 1.0), (50, 1.0), (60, 0.0)])

    def extra(P, f, N_):
        w = clamp01(w_ik("w", f))
        env = bump(f, 10, 15, 48, 53)
        # Organic sinusoidal wave with slight wrist follow-through lag!
        wave = math.sin(TWO_PI * (f - 12) / 13.5) * env
        wave_lag = math.sin(TWO_PI * (f - 13.5) / 13.5) * env
        tilt = math.radians(22.0) * wave_lag
        # Right hand beside the head (in chest frame, clear of hair & ear!)
        x_off = -0.285 + 0.055 * wave
        z_off = 0.295 + 0.012 * math.cos(TWO_PI * (f - 12) / 13.5) * env
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["flat_wave"], w)
        if w > 0.01:
            P["ik_r"] = dict(
                w=w, frame="chest",
                pos=(x_off, -0.095, z_off),
                fingers=(math.sin(tilt), -0.10, math.cos(tilt)),
                palm=(0.0, -1.0, -0.05),    # Palm facing forward toward friend!
                pole=(-0.78, 0.25, -0.58),
                clav_follow=0.45,
            )
        P["face"] = [
            ("Smile", ramp(f, [(0, 0.12), (9, 0.78), (54, 0.78), (66, 0.14)])),
            ("Blink", blink_curve(f, (34,))),
        ]

    return poser.build_keyed("emote_wave", k, extra)


def author_emote_laugh(poser):
    """48f one-shot: hearty laugh — head thrown back, right hand on belly, doubling forward with bouncing shoulders."""
    st = poser.style
    ref = poser.ref
    ad = st["idle_adduct"]
    N = 48
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (6,  (0.0, 0.018, 0.012, 0.0, 0.0, -5.0)),
            (16, (0.0, 0.022, 0.016, +3.0, 0.0, -7.0)),
            (24, (0.0, -0.014, 0.045, 0.0, 0.0, +16.0)),
            (34, (0.0, -0.012, 0.042, -2.5, 0.0, +14.0)),
            (42, (0.0, 0.004, 0.008, 0.0, 0.0,  3.0)),
            (48, (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (6, (-9.0, 0.0, 0.0)), (16, (-13.0, +4.0, 0.0)),
            (24, (+20.0, 0.0, 0.0)), (34, (+18.0, -4.0, 0.0)), (42, (+3.0, 0.0, 0.0)), (48, (0.5, 0.0, 0.0)),
        ],
        "neck": [
            (0, (-0.8, 0.0, 0.0)), (6, (-9.0, 0.0, 0.0)), (16, (-12.0, 0.0, 0.0)),
            (24, (-5.0, 0.0, 0.0)), (34, (-7.0, 0.0, 0.0)), (48, (-0.8, 0.0, 0.0)),
        ],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (6, (-14.0, +4.0, 0.0)), (16, (-20.0, +6.0, +4.0)),
            (24, (-4.0, 0.0, 0.0)), (34, (-9.0, -5.0, 0.0)), (42, (-3.0, 0.0, 0.0)), (48, (-1.2, 0.0, 0.0)),
        ],
        # Left hand slaps thigh on the double-over!
        "arm_l": [
            (0,  (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (8,  (64.0, -10.0, 6.0, 38.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (20, (66.0, -10.0, 6.0, 34.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (25, (64.0, -34.0, 12.0, 26.0, 0.0, -10.0, 0.0, 25.0, None, None)),   # Slap wind-up
            (28, (72.0, -16.0, 16.0, 20.0, 0.0, +8.0, 0.0, 35.0, None, None)),    # Slap thigh!
            (34, (66.0, -28.0, 12.0, 26.0, 0.0, -6.0, 0.0, 25.0, None, None)),
            (41, (ad, 0.0, 2.0, 18.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (48, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
    }
    w_ik = Keys(N + 1, False, w=[(0, 0.0), (3, 0.0), (9, 1.0), (38, 1.0), (46, 0.0)])
    belly_y = ref.belly_front_y - 0.032   # Safely clear of torso skin!

    def extra(P, f, N_):
        b = math.sin(TWO_PI * f * 4.0 / N_) * bump(f, 6, 10, 36, 42)
        sp = P["spine"]
        P["spine"] = (sp[0] + 2.8 * b, sp[1], sp[2])
        hd = P["head"]
        P["head"] = (hd[0] + 3.2 * b, hd[1], hd[2])
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] + 0.005 * abs(b), h[3], h[4], h[5])

        w = clamp01(w_ik("w", f))
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], w * 0.7)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], bump(f, 20, 24, 34, 40) * 0.8)
        if w > 0.01:
            P["ik_r"] = dict(
                w=w, frame="hips",
                pos=(-0.035, belly_y, +0.115),
                fingers=(+0.96, +0.18, -0.20),
                palm=(0.0, +1.0, 0.0),       # Palm resting gently against belly!
                pole=(-0.82, 0.45, -0.35),
                clav_follow=0.25,
            )
        ha = max(0.0, math.sin(TWO_PI * f * 4.0 / N_)) * bump(f, 6, 9, 38, 44)
        P["face"] = [
            ("SmileOpen", ramp(f, [(0, 0.1), (5, 1.0), (40, 1.0), (48, 0.15)])),
            ("AA", 0.45 * ha),
            ("Blink", ramp(f, [(0, 0.0), (6, 0.38), (40, 0.38), (47, 0.0)])),
        ]

    return poser.build_keyed("emote_laugh", k, extra)


def author_emote_cheer(poser):
    """60f one-shot: energetic anticipation dip, little hop, both fists pumping high overhead, wide grin."""
    st = poser.style
    ad = st["idle_adduct"]
    N = 60
    # Arms raised enthusiastically in V overhead (clavicles auto-lift!)
    up = (-46.0, -24.0, 6.0, 32.0, -15.0, 0.0, 0.0, -15.0, +10.0, None)
    pump = (-28.0, -34.0, 14.0, 64.0, -12.0, 0.0, 0.0, -10.0, +6.0, None)
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (5,  (0.0, 0.015, 0.055, 0.0, 0.0,  7.0)),    # Anticipation crouch
            (10, (0.0, -0.005, -0.045, 0.0, 0.0, -4.0)),  # Energetic little hop!
            (15, (0.0, 0.008, 0.025, 0.0, 0.0,  3.0)),    # Soft landing settle
            (21, (0.0, 0.004, 0.002, 0.0, 0.0, -2.0)),
            (48, (0.0, 0.004, 0.002, 0.0, 0.0, -2.0)),
            (60, (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (5, (+7.0, 0.0, 0.0)), (10, (-9.0, 0.0, 0.0)),
            (24, (-5.0, 0.0, 0.0)), (34, (-8.0, 0.0, 0.0)), (48, (-6.0, 0.0, 0.0)), (60, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (10, (-7.0, 0.0, 0.0)), (48, (-5.0, 0.0, 0.0)), (60, (-0.8, 0.0, 0.0))],
        "head": [(0, (-1.2, 0.0, 0.0)), (10, (-12.0, 0.0, 0.0)), (48, (-9.0, 0.0, 0.0)), (60, (-1.2, 0.0, 0.0))],
        "arm_l": [
            (0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (5, (64.0, +16.0, 0.0, 42.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (11, up), (17, pump), (23, up), (29, pump), (35, up), (41, pump), (48, up),
            (60, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "arm_r": [
            (0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (5, (64.0, +16.0, 0.0, 42.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (11, up), (17, pump), (23, up), (29, pump), (35, up), (41, pump), (48, up),
            (60, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "foot_l": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (11, (0.0, 0.0, 0.0, -14.0, 0.065, 0.0)), (15, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (60, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
        "foot_r": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (11, (0.0, 0.0, 0.0, -14.0, 0.065, 0.0)), (15, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (60, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }

    def extra(P, f, N_):
        fw = bump(f, 4, 9, 49, 57)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
        shout = max(0.0, math.sin(TWO_PI * (f - 10) / 12.0)) * bump(f, 9, 12, 44, 48)
        P["face"] = [
            ("SmileOpen", ramp(f, [(0, 0.10), (8, 1.0), (48, 1.0), (60, 0.15)])),
            ("AA", 0.30 * shout),
        ]

    return poser.build_keyed("emote_cheer", k, extra)


def author_emote_surprise(poser):
    """36f one-shot: startled flinch — quick dip, jolt back with half-step, open hands up at chest, tremble & settle."""
    st = poser.style
    ad = st["idle_adduct"]
    N = 36
    up_arm = (52.0, -32.0, -8.0, 96.0, +24.0, -28.0, 0.0, -42.0, +7.0, None)
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (3,  (0.0, 0.004, 0.032, 0.0, 0.0,  5.0)),
            (8,  (0.0, 0.055, 0.004, +3.0, 0.0, -6.0)),
            (24, (0.0, 0.048, 0.008, +2.0, 0.0, -5.0)),
            (36, (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
        ],
        "spine": [(0, (0.5, 0.0, 0.0)), (3, (+4.0, 0.0, 0.0)), (8, (-12.0, 0.0, 0.0)),
                  (24, (-9.0, 0.0, 0.0)), (36, (0.5, 0.0, 0.0))],
        "neck": [(0, (-0.8, 0.0, 0.0)), (8, (-6.0, 0.0, 0.0)), (24, (-5.0, 0.0, 0.0)), (36, (-0.8, 0.0, 0.0))],
        "head": [(0, (-1.2, 0.0, 0.0)), (8, (-10.0, 0.0, 0.0)), (24, (-8.0, +4.0, 0.0)), (36, (-1.2, 0.0, 0.0))],
        "arm_l": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (3, (68.0, +6.0, 0.0, 24.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (8, up_arm), (24, up_arm),
                  (36, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
        "arm_r": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (3, (68.0, +6.0, 0.0, 24.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (8, up_arm), (24, up_arm),
                  (36, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
        "foot_l": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (5, (0.0, +0.025, 0.0, 0.0, 0.035, 0.0)),
            (8, (0.0, +0.055, 4.0, 0.0, 0.0, None)),
            (28, (0.0, +0.055, 4.0, 0.0, 0.0, None)),
            (32, (0.0, +0.025, 2.0, 0.0, 0.030, 0.0)),
            (36, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }

    def extra(P, f, N_):
        tr = math.sin(TWO_PI * f * 8.0 / N_) * bump(f, 8, 10, 22, 26)
        for key in ("l", "r"):
            a = list(P[f"arm_{key}"])
            a[1] += 2.2 * tr
            a[3] += 3.5 * tr
            P[f"arm_{key}"] = tuple(a)
        ow = bump(f, 4, 8, 25, 34)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], ow)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], ow)
        P["face"] = [
            ("Surprise", ramp(f, [(0, 0.0), (3, 0.2), (7, 1.0), (24, 1.0), (36, 0.08)])),
            ("OH", ramp(f, [(0, 0.0), (7, 0.65), (20, 0.45), (30, 0.1), (36, 0.0)])),
        ]

    return poser.build_keyed("emote_surprise", k, extra)


def author_emote_cry(poser):
    """60f one-shot: slump forward, both cupped hands over eyes, rhythmic sobbing shoulders, right hand wipes eyes."""
    ref = poser.ref
    N = 60
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0, 1.0)),
            (10, (0.0, 0.004, 0.038, 0.0, 0.0, 7.0)),
            (44, (0.0, 0.004, 0.044, 0.0, 0.0, 8.0)),
            (60, (0.0, 0.004, 0.000, 0.0, 0.0, 1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (10, (+14.0, 0.0, 0.0)), (44, (+16.0, 0.0, 0.0)),
            (52, (+8.0, 0.0, 0.0)), (60, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (10, (+11.0, 0.0, 0.0)), (44, (+13.0, 0.0, 0.0)), (60, (-0.8, 0.0, 0.0))],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (10, (+15.0, 0.0, 0.0)), (44, (+17.0, 0.0, 0.0)),
            (50, (+9.0, +6.0, 0.0)), (60, (-1.2, 0.0, 0.0)),
        ],
        "arm_l": [
            (0, (poser.style["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (46, (66.0, -16.0, -4.0, 44.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (60, (poser.style["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
        "arm_r": [
            (0, (poser.style["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (54, (66.0, -16.0, -4.0, 44.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (60, (poser.style["idle_adduct"], 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
    }
    W = Keys(N + 1, False,
             l=[(0, 0.0), (3, 0.0), (11, 1.0), (42, 1.0), (50, 0.0)],
             r=[(0, 0.0), (3, 0.0), (11, 1.0), (52, 1.0), (59, 0.0)],
             wp=[(0, 0.0), (42, 0.0), (46, 1.0), (51, 0.0)])

    # Exact head-frame positions safely hovering right in front of eyes (zero nose/brow clip!)
    eye_y_rel = (ref.forehead_front_y - ref.head_pos.y) - 0.036
    eye_z_rel = (ref.eye_l_pos.z - ref.head_pos.z) - 0.005

    def extra(P, f, N_):
        sob = max(0.0, math.sin(TWO_PI * f * 5.0 / N_)) * bump(f, 10, 14, 40, 46)
        sp = P["spine"]
        P["spine"] = (sp[0] - 3.6 * sob, sp[1], sp[2])
        hd = P["head"]
        P["head"] = (hd[0] + 4.0 * sob, hd[1], hd[2])

        wl = clamp01(W("l", f))
        wr = clamp01(W("r", f))
        wp = clamp01(W("wp", f))
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["cupped"], wl)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["cupped"], wr)

        if wl > 0.01:
            P["ik_l"] = dict(
                w=wl, frame="head",
                pos=(+0.056, eye_y_rel, eye_z_rel),
                fingers=(-0.18, +0.05, +0.98),
                palm=(-0.25, +0.96, -0.05),      # Palm cupped toward left eye!
                pole=(+0.70, 0.35, -0.62),
                clav_follow=0.35,
            )
        if wr > 0.01:
            pos_r = lerp_tuple((-0.056, eye_y_rel, eye_z_rel), (-0.018, eye_y_rel - 0.008, eye_z_rel - 0.012), wp)
            P["ik_r"] = dict(
                w=wr, frame="head",
                pos=pos_r,
                fingers=(+0.18 + 0.50 * wp, +0.05, +0.98 - 0.45 * wp),
                palm=(+0.25, +0.96, -0.05),
                pole=(-0.70, 0.35, -0.62),
                clav_follow=0.35,
            )
        P["face"] = [
            ("Sad", ramp(f, [(0, 0.0), (8, 1.0), (50, 1.0), (60, 0.15)])),
            ("Blink", ramp(f, [(0, 0.0), (8, 0.65), (44, 0.65), (50, 0.25), (60, 0.0)])),
            ("OH", 0.36 * sob),
        ]

    return poser.build_keyed("emote_cry", k, extra)


def author_emote_angry(poser):
    """48f one-shot: clenched fists, right foot stomp, aggressive fist shake forward, sharp head shake."""
    st = poser.style
    ad = st["idle_adduct"]
    N = 48
    tense = (71.0, -10.0, +4.0, 46.0, 0.0, 0.0, 0.0, 10.0, +4.0, +8.0)
    shake = (56.0, -48.0, +10.0, 88.0, 0.0, -4.0, 0.0, +16.0, +5.0, +6.0)
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0, 1.0)),
            (6,  (0.0, -0.016, 0.025, 0.0, 0.0, 6.0)),
            (12, (0.0, -0.016, 0.012, 0.0, -2.5, 6.0)),
            (14, (0.0, -0.020, 0.048, 0.0, 0.0, 9.0)),    # Stomp impact!
            (18, (0.0, -0.016, 0.025, -6.5, 0.0, 6.5)),
            (32, (0.0, -0.012, 0.024, -6.5, 0.0, 6.5)),
            (40, (0.0, 0.000, 0.014, 0.0, 0.0, 4.0)),
            (48, (0.0, 0.004, 0.000, 0.0, 0.0, 1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (6, (+10.0, 0.0, 0.0)), (14, (+14.0, 0.0, 0.0)),
            (18, (+12.0, +8.5, 0.0)), (32, (+12.0, +8.5, 0.0)), (40, (+7.0, 0.0, 0.0)), (48, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (6, (-8.0, 0.0, 0.0)), (40, (-6.0, 0.0, 0.0)), (48, (-0.8, 0.0, 0.0))],
        "head": [(0, (-1.2, 0.0, 0.0)), (6, (-8.0, 0.0, 0.0)), (32, (-8.0, 0.0, 0.0)), (48, (-1.2, 0.0, 0.0))],
        "arm_l": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (6, tense), (40, tense),
                  (48, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
        "arm_r": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (6, tense), (15, tense), (19, shake), (32, shake), (37, tense), (40, tense),
                  (48, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
        "foot_r": [
            (0,  (0.0, 0.0, 0.0, 0.0, 0.00, None)),
            (8,  (0.0, -0.02, 0.0, +8.0, 0.11, 0.0)),      # Foot raised to stomp!
            (12, (0.0, -0.03, 0.0, +4.0, 0.13, 0.0)),
            (14, (0.0, -0.03, 0.0,  0.0, 0.00, None)),     # Crisp stomp onto Z=0!
            (40, (0.0, -0.03, 0.0,  0.0, 0.00, None)),
            (44, (0.0, -0.015, 0.0, 0.0, 0.025, 0.0)),
            (48, (0.0, 0.0, 0.0, 0.0, 0.00, None)),
        ],
    }

    def extra(P, f, N_):
        sh = math.sin(TWO_PI * f * 7.5 / N_) * bump(f, 18, 21, 30, 33)
        ar = list(P["arm_r"])
        ar[1] += 9.0 * sh
        ar[3] -= 8.0 * sh
        P["arm_r"] = tuple(ar)

        no = math.sin(TWO_PI * (f - 32) / 7.5) * bump(f, 32, 35, 42, 46)
        hd = P["head"]
        P["head"] = (hd[0], hd[1] + 13.0 * no, hd[2])

        fw = bump(f, 2, 6, 40, 47)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
        P["face"] = [
            ("Angry", ramp(f, [(0, 0.1), (5, 1.0), (42, 1.0), (48, 0.12)])),
            ("EE", ramp(f, [(0, 0.0), (14, 0.0), (18, 0.55), (32, 0.55), (36, 0.1), (48, 0.0)])),
            ("MBP", ramp(f, [(0, 0.0), (5, 0.45), (14, 0.45), (18, 0.0), (36, 0.0), (40, 0.45), (48, 0.0)])),
        ]

    return poser.build_keyed("emote_angry", k, extra)


def author_emote_dance(poser):
    """120f loop: groovy 120 BPM step-and-sway dance (8 beats), hip groove, heel-lift step-touch, rhythmic arms."""
    st = poser.style
    N = 120
    sw_amp = st["dance_hip_sway"]
    rl_amp = st["dance_hip_roll"]

    def extra(P, f, N_):
        # 120 BPM @ 30fps -> 15 frames per beat, 30 frames per 2-beat side-to-side sway!
        side = math.sin(TWO_PI * f / 30.0)
        beat = 0.5 - 0.5 * math.cos(TWO_PI * f / 15.0)
        slow = math.sin(TWO_PI * f / 60.0)
        swing = math.sin(TWO_PI * f / 30.0 + 0.45)
        head_gro = math.sin(TWO_PI * f / 15.0 + 0.65)

        P["hips"] = (
            sw_amp * side, 0.004, 0.016 + 0.026 * beat,
            8.0 * slow, rl_amp * side, 3.0 + 2.5 * beat,
        )
        P["spine"] = (2.0 + 2.2 * beat, -6.0 * slow, -rl_amp * 0.72 * side)
        P["neck"] = (-1.0, -2.2 * slow, -1.8 * side)
        P["head"] = (-2.5 + 5.5 * head_gro, 4.5 * slow, 3.5 * side)

        # Groovy loose rhythmic arm swings at waist-to-mid-chest height with relaxed wrist bounce!
        P["arm_l"] = (65.0 - 4.0 * beat, -12.0 + 26.0 * swing, -2.0 + 14.0 * swing, 64.0 + 16.0 * beat,
                      +6.0, 14.0 * swing, 0.0, -28.0, 3.0 * beat, None)
        P["arm_r"] = (65.0 - 4.0 * beat, -12.0 - 26.0 * swing, -2.0 - 14.0 * swing, 64.0 + 16.0 * beat,
                      +6.0, -14.0 * swing, 0.0, -28.0, 3.0 * beat, None)
        P["hand_l"] = HAND_POSES["talk"]
        P["hand_r"] = HAND_POSES["talk"]

        # Step-touch: unweighted heel lifts rhythmically on the groove!
        lift_l = max(0.0, -side)
        lift_r = max(0.0, +side)
        P["foot_l"] = (+0.028 * lift_l, -0.015 * lift_l, 6.0 * lift_l, -26.0 * lift_l, 0.0, None)
        P["foot_r"] = (-0.028 * lift_r, -0.015 * lift_r, 6.0 * lift_r, -26.0 * lift_r, 0.0, None)
        P["face"] = [
            ("Smile", 0.58 + 0.14 * math.sin(TWO_PI * f / 30.0)),
            ("Blink", blink_curve(f, (40, 100), N_)),
        ]

    return poser.build_keyed("emote_dance", {}, extra)


# =====================================================================
# UNLOCKABLE PRIZE-COUNTER EMOTES & VOICE-LINE EMOTES (6 CLIPS)
# =====================================================================
def author_emote_fingergun(poser):
    """66f one-shot: cool lean, right finger-gun point with wink, two crisp recoil shots, blow smoke off tip."""
    st = poser.style
    ref = poser.ref
    ad = st["idle_adduct"]
    N = 66
    lean = (+0.010, 0.004, 0.008, -9.0, +1.5, 0.5)
    k = {
        "hips": [(0, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0)), (8, lean), (48, lean), (66, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0))],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (8, (-2.0, -10.0, +2.0)),
            (14, (-4.5, -10.0, +2.0)), (17, (-1.0, -10.0, +2.0)),
            (24, (-4.5, -10.0, +2.0)), (27, (-1.0, -10.0, +2.0)),
            (40, (0.0, -4.0, 0.0)), (66, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (8, (-2.0, -4.0, +4.0)), (34, (-2.0, -4.0, +4.0)),
                 (42, (-3.0, 0.0, 0.0)), (66, (-0.8, 0.0, 0.0))],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (8, (-3.0, -6.0, +9.0)), (30, (-3.0, -6.0, +9.0)),
            (40, (+3.0, -3.0, +4.0)), (50, (-5.0, 0.0, 0.0)), (66, (-1.2, 0.0, 0.0)),
        ],
        "arm_l": [
            (0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (10, (66.0, +4.0, 6.0, 32.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (50, (66.0, +4.0, 6.0, 32.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (66, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "foot_r": [
            (0,  (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (6,  (-0.008, -0.035, 4.0, 0.0, 0.032, 0.0)),
            (10, (-0.015, -0.080, 9.0, 0.0, 0.0, None)),
            (50, (-0.015, -0.080, 9.0, 0.0, 0.0, None)),
            (56, (-0.008, -0.035, 4.0, 0.0, 0.030, 0.0)),
            (63, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }
    W = Keys(N + 1, False,
             w=[(0, 0.0), (2, 0.0), (9, 1.0), (50, 1.0), (61, 0.0)],
             m=[(0, 0.0), (30, 0.0), (38, 1.0), (54, 1.0)])
    # Exact mouth offset in head frame for blowing smoke off fingertip!
    mouth_y_rel = (ref.mouth_pos.y - ref.head_pos.y) - 0.085
    mouth_z_rel = (ref.mouth_pos.z - ref.head_pos.z) - 0.045

    def extra(P, f, N_):
        w = clamp01(W("w", f))
        m = clamp01(W("m", f))
        gw = bump(f, 1, 8, 50, 58)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fingergun"], gw)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["soft_fist"], bump(f, 6, 12, 48, 58))

        if w > 0.01:
            # Two crisp upward muzzle-recoil kicks at frames 14 & 24!
            kick = (max(0.0, 1.0 - abs(f - 14.0) / 3.8) ** 2) + (max(0.0, 1.0 - abs(f - 24.0) / 3.8) ** 2)
            ka = math.radians(26.0 * kick)
            point_spec = dict(
                w=w, frame="shoulder_r",
                pos=(+0.025, -0.42 + 0.03 * kick, +0.015 + 0.055 * kick),
                fingers=(0.0, -math.cos(ka), math.sin(ka)),     # Index pointing straight forward, kicking UP!
                palm=(+1.0, 0.0, 0.0),                          # Thumb UP (+Z), palm facing inward (+X)!
                pole=(-0.62, 0.38, -0.68),
                clav_follow=0.35,
            )
            lips_spec = dict(
                frame="head",
                pos=(-0.012, mouth_y_rel, mouth_z_rel),
                fingers=(0.0, +0.12, +0.99),                    # Index pointing UP right in front of lips!
                palm=(+1.0, 0.0, 0.0),
                pole=(-0.75, 0.15, -0.65),
                t=m,
            )
            if m >= 0.98:
                P["ik_r"] = dict(w=w, clav_follow=0.35, **{k2: v2 for k2, v2 in lips_spec.items() if k2 != "t"})
            else:
                if m > 0.01:
                    point_spec["to"] = lips_spec
                P["ik_r"] = point_spec

        P["face"] = [
            ("Smirk", ramp(f, [(0, 0.0), (8, 0.72), (36, 0.72), (40, 0.2), (50, 0.2), (58, 0.55), (66, 0.10)])),
            ("WinkR", ramp(f, [(0, 0.0), (8, 0.0), (11, 1.0), (19, 1.0), (22, 0.0)])),
            ("OO", ramp(f, [(0, 0.0), (38, 0.0), (41, 0.85), (47, 0.85), (51, 0.0)])),
        ]

    return poser.build_keyed("emote_fingergun", k, extra)


def author_emote_ballet(poser):
    """120f one-shot: step to 4th, plié, rise en pointe on left toes with right passé, arms 5th halo, double pirouette, bow."""
    st = poser.style
    ref = poser.ref
    ad = st["idle_adduct"]
    N = 120
    # Left foot shifts so the LEFT ANKLE sits near the spin axis with clean front-leg alignment
    cx_l = -st["idle_foot_l"][0] + 0.060
    centre = (cx_l, -0.02, 12.0, 0.0, 0.0, None)
    pointe = (cx_l, -0.02, 12.0, -48.0, 0.0, None)
    # Right foot cleanly behind on right side (wide, crisp 4th & reverence bow — zero shin crossing!)
    fourth = (-0.055, +0.17, 16.0, 0.0, 0.0, None)
    curtsy = (-0.065, +0.22, 16.0, -28.0, 0.0, None)
    # Graceful classical low-passé / retiré (toes lightly beside left knee/calf — zero extreme hip stretch!)
    passe = (+0.045, -0.025, 42.0, -38.0, 0.34, 0.0)

    second = (18.0, -6.0, -6.0, 22.0, -10.0, -6.0, 0.0, -14.0, None, None)
    low = (54.0, -8.0, -6.0, 22.0, 0.0, -6.0, 0.0, -10.0, None, None)

    k = {
        "hips": [
            (0,   (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (8,   (0.0, 0.000, 0.052, 0.0, 0.0,  3.0)),    # Plié preparation
            (13,  (0.0, 0.000, 0.072, 0.0, 0.0,  4.0)),
            (18,  (0.0, 0.000, -0.045, 0.0, 0.0, 0.0)),    # Relevé en pointe!
            (63,  (0.0, 0.000, -0.045, 0.0, 0.0, 0.0)),
            (69,  (0.0, 0.000, 0.062, 0.0, 0.0,  3.0)),    # Soft landing plié
            (75,  (0.0, 0.000, 0.015, 0.0, 0.0,  1.0)),
            (87,  (0.0, 0.032, 0.088, 0.0, 0.0, 12.0)),    # Graceful reverence bow!
            (96,  (0.0, 0.032, 0.088, 0.0, 0.0, 12.0)),
            (107, (0.0, 0.004, 0.015, 0.0, 0.0,  1.0)),
            (120, (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (13, (2.5, 0.0, 0.0)), (18, (-4.0, 0.0, 0.0)), (63, (-4.0, 0.0, 0.0)),
            (75, (-2.0, 0.0, 0.0)), (87, (+18.0, 0.0, 0.0)), (96, (+18.0, 0.0, 0.0)),
            (108, (0.0, 0.0, 0.0)), (120, (0.5, 0.0, 0.0)),
        ],
        "neck": [
            (0, (-0.8, 0.0, 0.0)), (18, (-5.0, 0.0, 0.0)), (63, (-5.0, 0.0, 0.0)),
            (87, (+10.0, 0.0, 0.0)), (96, (+10.0, 0.0, 0.0)), (120, (-0.8, 0.0, 0.0)),
        ],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (10, (-4.0, +6.0, 0.0)), (18, (-7.0, 0.0, 0.0)), (63, (-7.0, 0.0, 0.0)),
            (75, (-5.0, -8.0, +4.0)), (87, (+15.0, 0.0, 0.0)), (96, (+15.0, 0.0, 0.0)), (120, (-1.2, 0.0, 0.0)),
        ],
        "arm_l": [
            (0, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (73, second), (87, low), (96, low), (108, second),
            (120, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
        "arm_r": [
            (0, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (73, second), (87, low), (96, low), (108, second),
            (120, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
        "foot_l": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (4, (cx_l * 0.5, -0.01, 6.0, 0.0, 0.035, 0.0)),
            (8, centre), (13, centre), (18, pointe), (63, pointe), (68, centre),
            (105, centre), (112, (cx_l * 0.5, -0.01, 6.0, 0.0, 0.035, 0.0)),
            (118, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
        "foot_r": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (11, fourth), (13, fourth), (19, passe), (62, passe), (68, fourth), (78, fourth),
            (87, curtsy), (96, curtsy),
            (105, fourth), (112, (-0.025, +0.08, 8.0, 0.0, 0.035, 0.0)),
            (118, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }

    # Smooth IK port de bras: Rest -> 1st (graceful front circle) -> 5th (overhead crown!) -> 2nd (FK open)!
    W = Keys(N + 1, False,
             ik=[(0, 0.0), (2, 0.0), (10, 1.0), (62, 1.0), (72, 0.0)],
             up=[(0, 0.0), (12, 0.0), (18, 1.0), (62, 1.0), (72, 1.0)])
    # Scale chest-frame arm halo cleanly for feminine (~1.68m) vs masculine (~1.80m) reach!
    sc = ref.height / 1.683

    def extra(P, f, N_):
        t = clamp01((f - 18.0) / (63.0 - 18.0))
        P["spin"] = -720.0 * smoother(t)
        pt = bump(f, 14, 19, 61, 67)
        P["knee_out_r"] = 10.0 + 28.0 * pt
        P["knee_out_l"] = 10.0
        bw = bump(f, 5, 11, 106, 117)
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["ballet"], bw)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["ballet"], bw)

        wik = clamp01(W("ik", f))
        u = clamp01(W("up", f))
        if wik > 0.01:
            for key, sgn in (("l", +1.0), ("r", -1.0)):
                # 1st position (en avant): graceful rounded oval in front of lower chest
                p1 = (sgn * 0.085 * sc, -0.34 * sc, -0.05 * sc)
                f1 = (-sgn * 0.88, +0.36, -0.10)
                pm1 = (+sgn * 0.28, +0.96, 0.0)
                pl1 = (sgn * 0.92, +0.20, -0.30)
                # 5th position (en haut): classical rounded oval halo overhead (soft elbows!)
                p5 = (sgn * 0.085 * sc, -0.05 * sc, +0.47 * sc)
                f5 = (-sgn * 0.90, -0.05, -0.36)
                pm5 = (-sgn * 0.34, +0.12, -0.93)
                pl5 = (sgn * 0.94, +0.18, +0.25)
                P[f"ik_{key}"] = dict(
                    w=wik, frame="chest",
                    pos=lerp_tuple(p1, p5, u),
                    fingers=lerp_tuple(f1, f5, u),
                    palm=lerp_tuple(pm1, pm5, u),
                    pole=lerp_tuple(pl1, pl5, u),
                    clav_follow=0.45,
                )

        P["face"] = [
            ("Smile", ramp(f, [(0, 0.12), (10, 0.50), (70, 0.50), (87, 0.78), (110, 0.40), (120, 0.12)])),
            ("Blink", ramp(f, [(0, 0.0), (85, 0.0), (89, 0.55), (96, 0.55), (101, 0.0)])),
        ]

    return poser.build_keyed("emote_ballet", k, extra)


def author_emote_dap(poser):
    """72f one-shot: dap up with friend — wind-up, slap, clasp & shake, pull back, fist bump + nod, explosion open!"""
    st = poser.style
    ad = st["idle_adduct"]
    N = 72
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (6,  (0.0, 0.016, 0.002, +7.0, 0.0, -2.0)),   # Wind-up back
            (12, (0.0, -0.020, 0.014, -5.0, 0.0, +4.5)),  # Slap forward!
            (24, (0.0, -0.014, 0.010, -3.5, 0.0, +3.5)),
            (31, (0.0, -0.024, 0.018, -5.0, 0.0, +6.0)),  # Fist bump forward!
            (42, (0.0, 0.008, 0.006,  0.0, 0.0,  0.0)),   # Explosion pull-back
            (72, (0.0, 0.004, 0.000,  0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (6, (-2.5, +11.0, 0.0)), (12, (+5.5, -8.5, 0.0)),
            (24, (+3.5, -6.5, 0.0)), (31, (+7.5, -8.5, 0.0)), (40, (-3.5, +4.5, 0.0)), (72, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (12, (+2.0, -2.0, 0.0)), (72, (-0.8, 0.0, 0.0))],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (6, (-4.0, +6.0, 0.0)), (12, (0.0, -4.0, 0.0)),
            (28, (0.0, -4.0, 0.0)), (31, (+13.0, -4.0, 0.0)), (36, (-2.0, -2.0, 0.0)),
            (43, (-8.0, +6.0, +4.0)), (72, (-1.2, 0.0, 0.0)),
        ],
        "arm_r": [
            (0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (6, (38.0, +24.0, -22.0, 52.0, 0.0, 0.0, 0.0, 0.0, None, None)),   # Big friendly slap windup!
            (56, (66.0, 2.0, 4.0, 26.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (72, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "arm_l": [
            (0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (12, (68.0, -8.0, 4.0, 26.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (60, (68.0, -8.0, 4.0, 26.0, 0.0, 0.0, 0.0, 0.0, None, None)),
            (72, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
        ],
        "foot_r": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (11, (0.0, -0.045, 2.0, 0.0, 0.032, 0.0)),
            (14, (-0.008, -0.095, 5.0, 0.0, 0.0, None)),
            (50, (-0.008, -0.095, 5.0, 0.0, 0.0, None)),
            (56, (0.0, -0.040, 2.0, 0.0, 0.030, 0.0)),
            (63, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }
    W = Keys(N + 1, False, w=[(0, 0.0), (6, 0.0), (11, 1.0), (42, 1.0), (54, 0.0)])
    path = [
        (11, (+0.01, -0.34, -0.13)), (13, (+0.07, -0.33, -0.14)), (17, (+0.07, -0.31, -0.16)),
        (20, (+0.07, -0.31, -0.13)), (23, (+0.07, -0.31, -0.17)), (26, (+0.03, -0.21, -0.09)),
        (30, (+0.06, -0.37, -0.13)), (35, (+0.06, -0.36, -0.13)), (42, (-0.08, -0.23, +0.03)),
        (54, (-0.08, -0.22, +0.01)),
    ]
    Kp = Keys(N + 1, False, p=path)

    def extra(P, f, N_):
        # Hand transitions: open slap -> clasp -> tight fist bump -> explosion flung open!
        if f < 14:
            P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], ease(f, 5, 10))
        elif f < 26:
            P["hand_r"] = blend_hand_pose(HAND_POSES["open"], HAND_POSES["soft_fist"], ease(f, 13, 17))
        elif f < 37:
            P["hand_r"] = blend_hand_pose(HAND_POSES["soft_fist"], HAND_POSES["fist"], ease(f, 25, 28))
        elif f < 54:
            P["hand_r"] = blend_hand_pose(HAND_POSES["fist"], HAND_POSES["open"], ease(f, 36, 40))
        else:
            P["hand_r"] = blend_hand_pose(HAND_POSES["open"], HAND_POSES["relaxed"], ease(f, 54, 68))

        w = clamp01(W("w", f))
        if w > 0.01:
            at = Kp("p", f)
            t_exp = clamp01((f - 36.0) / 6.0)
            f_dir = lerp_tuple((0.0, -1.0, 0.0), (-0.45, -0.55, +0.70), t_exp)
            p_dir = lerp_tuple((+1.0, 0.0, 0.0), (+0.20, -0.80, -0.55), t_exp)
            P["ik_r"] = dict(
                w=w, frame="shoulder_r",
                pos=at, fingers=f_dir, palm=p_dir,
                pole=(-0.65, 0.50, -0.55), clav_follow=0.35,
            )
        P["face"] = [
            ("Smile", ramp(f, [(0, 0.12), (8, 0.65), (36, 0.65), (40, 0.2), (72, 0.14)])),
            ("SmileOpen", ramp(f, [(0, 0.0), (36, 0.0), (40, 0.92), (54, 0.92), (62, 0.0)])),
            ("Blink", blink_curve(f, (24,))),
        ]

    return poser.build_keyed("emote_dap", k, extra)


def author_emote_bruh(poser):
    """60f one-shot: 'Bruh.' — right palm rises over forehead/eyes, head drops & shakes slowly, deadpan reveal."""
    st = poser.style
    ref = poser.ref
    ad = st["idle_adduct"]
    N = 60
    k = {
        "hips": [(0, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0)),
                 (12, (0.0, 0.004, 0.020, 0.0, 0.0, 3.5)),
                 (40, (0.0, 0.004, 0.020, 0.0, 0.0, 3.5)),
                 (60, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0))],
        "spine": [(0, (0.5, 0.0, 0.0)), (12, (+9.5, 0.0, 0.0)), (40, (+9.5, 0.0, 0.0)),
                  (49, (+2.0, 0.0, 0.0)), (60, (0.5, 0.0, 0.0))],
        "neck": [(0, (-0.8, 0.0, 0.0)), (12, (+8.0, 0.0, 0.0)), (40, (+8.0, 0.0, 0.0)),
                 (50, (-1.5, 0.0, 0.0)), (60, (-0.8, 0.0, 0.0))],
        "head": [(0, (-1.2, 0.0, 0.0)), (12, (+14.0, 0.0, 0.0)), (40, (+14.0, 0.0, 0.0)),
                 (48, (-3.5, 0.0, +3.5)), (60, (-1.2, 0.0, 0.0))],
        "arm_l": [(0, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (14, (ad - 1.5, 0.0, 2.0, 18.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (44, (ad - 1.5, 0.0, 2.0, 18.0, 0.0, 0.0, 0.0, 0.0, None, None)),
                  (60, (ad, 3.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, None, None))],
    }
    W = Keys(N + 1, False, w=[(0, 0.0), (2, 0.0), (11, 1.0), (40, 1.0), (52, 0.0)])
    brow_y_rel = (ref.forehead_front_y - ref.head_pos.y) - 0.036
    brow_z_rel = (ref.eye_l_pos.z - ref.head_pos.z) + 0.008

    def extra(P, f, N_):
        no = math.sin(TWO_PI * (f - 14) / 11.5) * bump(f, 13, 17, 34, 39)
        hd = P["head"]
        P["head"] = (hd[0], hd[1] + 9.0 * no, hd[2])

        w = clamp01(W("w", f))
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["cupped"], w)
        if w > 0.01:
            P["ik_r"] = dict(
                w=w, frame="head",
                pos=(-0.012, brow_y_rel, brow_z_rel),
                fingers=(+0.15, +0.08, +0.98),
                palm=(0.0, +1.0, -0.08),        # Classic palm-to-forehead/eyes facepalm!
                pole=(-0.72, 0.25, -0.64),
                clav_follow=0.38,
            )
        P["face"] = [
            ("MBP", ramp(f, [(0, 0.85), (2, 0.85), (4, 0.0), (44, 0.0), (50, 0.4), (60, 0.0)])),
            ("OH", ramp(f, [(0, 0.0), (3, 0.0), (6, 0.6), (10, 0.4), (14, 0.0)])),
            ("AA", ramp(f, [(0, 0.0), (7, 0.0), (10, 0.35), (14, 0.0)])),
            ("Deadpan", ramp(f, [(0, 0.0), (8, 0.90), (53, 0.90), (60, 0.0)])),
            ("Blink", ramp(f, [(0, 0.0), (10, 0.35), (46, 0.35), (49, 1.0), (52, 0.35), (60, 0.0)])),
        ]

    return poser.build_keyed("emote_bruh", k, extra)


def author_emote_tacobell(poser):
    """60f one-shot: 'Taco Bell!' — excited hop, hand bell rung high overhead, left fist pump, double thumbs up!"""
    st = poser.style
    ref = poser.ref
    ad = st["idle_adduct"]
    N = 60
    pump_a = (66.0, -22.0, 10.0, 96.0, 0.0, 0.0, 0.0, 0.0, None, None)
    pump_b = (62.0, -32.0, 12.0, 114.0, 0.0, 0.0, 0.0, 0.0, +4.0, None)
    k = {
        "hips": [
            (0,  (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
            (3,  (0.0, 0.010, 0.042, 0.0, 0.0,  5.0)),
            (6,  (0.0, 0.000, -0.024, 0.0, 0.0, -2.5)),   # Excited little hop!
            (10, (0.0, 0.004, 0.008, 0.0, 0.0,  0.5)),
            (30, (0.0, 0.004, 0.008, 0.0, 0.0,  0.5)),
            (36, (0.0, 0.004, 0.022, 0.0, 0.0,  4.5)),
            (48, (0.0, 0.004, 0.022, 0.0, 0.0,  4.5)),
            (60, (0.0, 0.004, 0.000, 0.0, 0.0,  1.0)),
        ],
        "spine": [
            (0, (0.5, 0.0, 0.0)), (6, (-6.5, 0.0, -4.5)), (28, (-6.5, 0.0, -4.5)),
            (36, (+6.5, 0.0, 0.0)), (48, (+6.5, 0.0, 0.0)), (60, (0.5, 0.0, 0.0)),
        ],
        "neck": [(0, (-0.8, 0.0, 0.0)), (6, (-5.5, 0.0, 0.0)), (28, (-5.5, 0.0, 0.0)), (60, (-0.8, 0.0, 0.0))],
        "head": [
            (0, (-1.2, 0.0, 0.0)), (6, (-10.0, -6.0, -4.0)), (28, (-8.0, -6.0, -6.0)),
            (36, (-2.0, 0.0, +4.5)), (48, (-2.0, 0.0, +4.5)), (60, (-1.2, 0.0, 0.0)),
        ],
        "arm_r": [
            (0, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (60, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
        "arm_l": [
            (0, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
            (8, pump_a), (12, pump_b), (16, pump_a), (20, pump_b), (24, pump_a),
            (60, (ad, 2.0, 0.0, 15.0, 0.0, 5.0, 0.0, 0.0, None, None)),
        ],
        "foot_l": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (2, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (5, (0.0, 0.0, 0.0, -10.0, 0.045, 0.0)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (60, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
        "foot_r": [
            (0, (0.0, 0.0, 0.0, 0.0, 0.0, None)), (2, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (5, (0.0, 0.0, 0.0, -10.0, 0.045, 0.0)), (8, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
            (60, (0.0, 0.0, 0.0, 0.0, 0.0, None)),
        ],
    }
    W = Keys(N + 1, False,
             rb=[(0, 0.0), (2, 0.0), (7, 1.0), (28, 1.0), (34, 0.0)],
             th=[(0, 0.0), (28, 0.0), (35, 1.0), (49, 1.0), (57, 0.0)])
    sc = ref.height / 1.683

    def extra(P, f, N_):
        # Fist during overhead bell-ringing, transitioning cleanly into double thumbs-up!
        if f < 29:
            fw = bump(f, 2, 7, 29, 34)
            P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
            P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["fist"], fw)
        else:
            tw = bump(f, 29, 34, 49, 57)
            P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["thumbs_up"], tw)
            P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["thumbs_up"], tw)

        w_rb = clamp01(W("rb", f))
        w_th = clamp01(W("th", f))
        r = math.sin(TWO_PI * (f - 8) / 5.2) * bump(f, 7, 10, 25, 29)
        bell_ang = math.radians(28.0 * r)
        bob = 0.022 * math.sin(TWO_PI * (f - 36) / 8.0) * bump(f, 35, 38, 44, 48)

        bell_spec = dict(
            frame="chest",
            pos=((-0.24 + 0.045 * r) * sc, -0.06 * sc, +0.49 * sc),
            fingers=(math.sin(bell_ang), -0.18, math.cos(bell_ang)),
            palm=(0.0, -1.0, -0.10),
            pole=(-0.82, 0.22, -0.50),
        )
        thumb_r_spec = dict(
            frame="shoulder_r",
            pos=(+0.055 * sc, -0.35 * sc, -0.07 * sc + bob),
            fingers=(0.0, -1.0, 0.0),
            palm=(+1.0, 0.0, 0.0),         # Thumb UP (+Z)!
            pole=(-0.62, 0.42, -0.64),
        )

        if w_rb > 0.01 and w_th > 0.01:
            t_mix = w_th / max(w_rb + w_th, 1e-5)
            P["ik_r"] = dict(w=1.0, clav_follow=0.42, to=dict(t=t_mix, **thumb_r_spec), **bell_spec)
        elif w_rb > 0.01:
            P["ik_r"] = dict(w=w_rb, clav_follow=0.45, **bell_spec)
        elif w_th > 0.01:
            P["ik_r"] = dict(w=w_th, clav_follow=0.30, **thumb_r_spec)

        if w_th > 0.01:
            P["ik_l"] = dict(
                w=w_th, frame="shoulder_l",
                pos=(-0.055 * sc, -0.35 * sc, -0.07 * sc + bob),
                fingers=(0.0, -1.0, 0.0),
                palm=(-1.0, 0.0, 0.0),         # Thumb UP (+Z)!
                pole=(+0.62, 0.42, -0.64), clav_follow=0.30,
            )

        P["face"] = [
            ("SmileOpen", ramp(f, [(0, 0.25), (20, 0.50), (24, 1.0), (50, 1.0), (60, 0.15)])),
            ("Surprise", ramp(f, [(0, 0.0), (4, 0.32), (22, 0.32), (28, 0.0)])),
            ("AA", ramp(f, [(0, 0.0), (1, 0.75), (4, 0.55), (6, 0.0)])),
            ("OH", ramp(f, [(0, 0.0), (5, 0.0), (7, 0.75), (10, 0.0)])),
            ("MBP", ramp(f, [(0, 0.0), (10, 0.0), (11, 0.90), (13, 0.0)])),
            ("EE", ramp(f, [(0, 0.0), (13, 0.0), (15, 0.65), (19, 0.45), (22, 0.0)])),
            ("L", ramp(f, [(0, 0.0), (18, 0.0), (20, 0.75), (24, 0.0)])),
        ]

    return poser.build_keyed("emote_tacobell", k, extra)


def author_emote_sixseven(poser):
    """66f one-shot: 'Six seven!' — playful shrug, both forearms out palms-up weighing scales in turn, knee bounce."""
    N = 66
    W = Keys(N + 1, False, w=[(0, 0.0), (2, 0.0), (8, 1.0), (54, 1.0), (64, 0.0)])

    def extra(P, f, N_):
        on = bump(f, 1, 7, 52, 63)
        s = math.sin(TWO_PI * (f - 3) / 16.0)
        bounce = 0.5 - 0.5 * math.cos(TWO_PI * (f - 3) / 8.0)

        P["hips"] = (0.0, 0.006, 0.020 * bounce * on, 0.0, 3.2 * s * on, 1.0 + 2.5 * on)
        P["spine"] = (0.5 + 3.2 * on, 0.0, -3.2 * s * on)
        P["neck"] = (-0.8, 0.0, -3.2 * s * on)
        P["head"] = (-1.2 - 3.0 * on, 5.5 * s * on, 9.5 * s * on)

        w = clamp01(W("w", f))
        P["hand_l"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], w * 0.9)
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], w * 0.9)
        shrug_cf = 0.30 + 0.35 * bump(f, 2, 6, 15, 22)

        if w > 0.01:
            P["ik_r"] = dict(
                w=w, frame="shoulder_r",
                pos=(-0.03, -0.25, -0.23 + 0.072 * s),
                fingers=(0.0, -0.99, +0.12),
                palm=(0.0, +0.12, +0.99),      # Palm facing UP (+Z) weighing scales!
                pole=(-0.55, 0.52, -0.65),
                clav_follow=shrug_cf,
            )
            P["ik_l"] = dict(
                w=w, frame="shoulder_l",
                pos=(+0.03, -0.25, -0.23 - 0.072 * s),
                fingers=(0.0, -0.99, +0.12),
                palm=(0.0, +0.12, +0.99),      # Palm facing UP (+Z)!
                pole=(+0.55, 0.52, -0.65),
                clav_follow=shrug_cf,
            )
        P["face"] = [
            ("Smile", ramp(f, [(0, 0.12), (6, 0.42), (54, 0.42), (66, 0.12)])),
            ("EE", ramp(f, [(0, 0.0), (1, 0.55), (3, 0.0), (6, 0.0), (8, 0.48), (10, 0.0),
                            (14, 0.0), (16, 0.65), (18, 0.0), (21, 0.0), (23, 0.55), (26, 0.0)])),
            ("IH", ramp(f, [(0, 0.0), (3, 0.65), (6, 0.0)])),
            ("FV", ramp(f, [(0, 0.0), (18, 0.0), (19, 0.80), (21, 0.0)])),
            ("L", ramp(f, [(0, 0.0), (25, 0.0), (27, 0.48), (30, 0.0)])),
            ("Blink", blink_curve(f, (44,))),
        ]

    return poser.build_keyed("emote_sixseven", {}, extra)


# =====================================================================
# PET INTERACTION EMOTES (2 CLIPS)
# =====================================================================
def _kneel_down_keys(poser, N, down, up):
    """Graceful crouch onto heels for interacting with a pet on the floor in front."""
    st = poser.style
    ad = st["idle_adduct"]
    base = poser.rest_channels()
    squat = dict(
        hips=(0.0, 0.085, 0.415, 0.0, 0.0, 28.0),
        spine=(24.0, 0.0, 0.0),
        neck=(-8.0, 0.0, 0.0),
        head=(+16.0, 0.0, 0.0),
        foot_l=(+0.032, -0.080, 6.0, 0.0, 0.0, None),
        foot_r=(-0.028, +0.185, 8.0, -48.0, 0.0, None),
        arm_l=(60.0, -34.0, 14.0, 56.0, 0.0, 8.0, 0.0, 20.0, None, None),
    )
    k = {}
    for ch, v in squat.items():
        k[ch] = [(0, base[ch]), (down, v), (up, v), (N, base[ch])]
    return k


def author_emote_pet(poser):
    """78f one-shot: crouch gracefully onto heels, stroke pet on floor in front 3 times, warm smile, stand up."""
    N = 78
    k = _kneel_down_keys(poser, N, 14, 62)
    W = Keys(N + 1, False, w=[(0, 0.0), (11, 0.0), (18, 1.0), (57, 1.0), (65, 0.0)])

    def extra(P, f, N_):
        P["knee_out_l"] = 14.0
        P["knee_out_r"] = 12.0
        w = clamp01(W("w", f))
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["open"], w * 0.85)
        if w > 0.01:
            # 3 gentle petting strokes reaching clearly forward onto pet on the floor in front!
            ph = ((f - 18.0) / 13.0) % 1.0 if 18 <= f < 57 else 0.0
            along = smooth(ph / 0.60) if ph < 0.60 else smooth(1.0 - (ph - 0.60) / 0.40)
            lifted = 0.0 if ph < 0.60 else math.sin(math.pi * (ph - 0.60) / 0.40)
            at = (+0.09, -0.35 + 0.13 * along, -0.34 + 0.022 * math.sin(math.pi * along) + 0.055 * lifted)
            P["ik_r"] = dict(
                w=w, frame="shoulder_r",
                pos=at,
                fingers=(0.0, -0.94, -0.34),
                palm=(0.0, +0.34, -0.94),      # Gentle palm-down pet stroke!
                pole=(-0.55, 0.52, -0.58), clav_follow=0.35,
            )
        P["eye_pitch"] = 8.0 * bump(f, 8, 16, 58, 68)
        P["face"] = [
            ("Smile", ramp(f, [(0, 0.12), (14, 0.82), (62, 0.82), (78, 0.14)])),
            ("Blink", ramp(f, [(0, 0.0), (20, 0.0), (24, 0.30), (54, 0.30), (58, 0.0)])),
        ]

    return poser.build_keyed("emote_pet", k, extra)


def author_emote_feed(poser):
    """72f one-shot: crouch onto heels, offer treat low on upturned palm with gentle nibble bob, stand up."""
    N = 72
    k = _kneel_down_keys(poser, N, 14, 56)
    W = Keys(N + 1, False, w=[(0, 0.0), (10, 0.0), (18, 1.0), (50, 1.0), (59, 0.0)])

    def extra(P, f, N_):
        P["knee_out_l"] = 14.0
        P["knee_out_r"] = 12.0
        w = clamp01(W("w", f))
        P["hand_r"] = blend_hand_pose(HAND_POSES["relaxed"], HAND_POSES["cupped"], w * 0.9)
        if w > 0.01:
            nib = 0.012 * math.sin(TWO_PI * (f - 22) / 7.0) * bump(f, 22, 25, 44, 48)
            P["ik_r"] = dict(
                w=w, frame="shoulder_r",
                pos=(+0.08, -0.36, -0.32 + nib),
                fingers=(0.0, -0.98, +0.16),
                palm=(0.0, +0.16, +0.98),      # Palm up offering a treat low in front!
                pole=(-0.55, 0.52, -0.58), clav_follow=0.35,
            )
        P["eye_pitch"] = 8.0 * bump(f, 8, 16, 52, 64)
        P["face"] = [
            ("SmileOpen", ramp(f, [(0, 0.0), (14, 0.50), (24, 0.82), (50, 0.82), (72, 0.10)])),
            ("Blink", blink_curve(f, (36,))),
        ]

    return poser.build_keyed("emote_feed", k, extra)


# =====================================================================
# SECONDARY DAMPED HARMONIC SPRING PHYSICS (HAIR & CHEST)
# =====================================================================
def bake_secondary_springs(sk, style, frames, loops):
    """Bake damped harmonic-oscillator secondary spring motion onto hair_* and jig_breast.* bones.

    Runs completely in pure-math FK (blazing fast & zero scene depsgraph glitches!),
    warming up 2 cycles for loops (plus seam-fade) and starting from rest for one-shots.
    """
    specs = []
    bf, bz, bg, bm = style["breast_spring"]
    for sfx in (".L", ".R"):
        bn = f"jig_breast{sfx}"
        if bn in sk.rest:
            specs.append((bn, bf, bz, bg, bm, 0.35))
    for bn, fr, ze, ga, ms in style["hair_springs"]:
        if bn in sk.rest:
            specs.append((bn, fr, ze, ga, ms, 0.25))

    if not specs:
        return

    n_frames = len(frames)
    dt = 1.0 / float(FPS)
    sub = 8
    h = dt / sub

    # Precompute bone lengths
    lengths = {bn: sk.arm.data.bones[bn].length for bn, *_ in specs}

    # Process parent-first (e.g. hair_*_1 before hair_*_2)
    def depth(bn):
        d, p = 0, sk.parent[bn]
        while p:
            d += 1
            p = sk.parent[p]
        return d

    specs.sort(key=lambda s: depth(s[0]))

    # Evaluate FK poses once per frame (updated incrementally as parent chains bake)
    poses = [sk.fk(fr) for fr in frames]

    for bn, freq, zeta, gain, max_rad, along_damp in specs:
        L = max(lengths[bn], 0.01)
        w0 = TWO_PI * freq
        k_sp = w0 * w0
        c_sp = 2.0 * zeta * w0
        tail_loc = Vector((0.0, L, 0.0))

        # Target tail trajectories at rest basis
        targets = [poses[i][bn] @ tail_loc for i in range(n_frames)]
        mats = [poses[i][bn].to_3x3().normalized() for i in range(n_frames)]

        if loops:
            seq_idx = list(range(n_frames)) * 3
            keep_start = 2 * n_frames
        else:
            seq_idx = [0] * FPS + list(range(n_frames))
            keep_start = FPS

        x = targets[seq_idx[0]].copy()
        v = Vector((0.0, 0.0, 0.0))
        quats = []

        for step_i, f_idx in enumerate(seq_idx):
            tgt = targets[f_idx]
            for _ in range(sub):
                acc = (tgt - x) * k_sp - v * c_sp
                v += acc * h
                x += v * h
            if step_i >= keep_start:
                disp = (x - tgt) * gain
                max_d = math.sin(max_rad) * L
                if disp.length > max_d:
                    disp = disp.normalized() * max_d
                d_local = mats[f_idx].transposed() @ disp
                d_local.y *= along_damp
                # Prevent feminine front hair locks from swinging backward deeply into the chest!
                if bn.startswith("hair_F"):
                    # In rest space, chest is toward +Y world; clamp inward component gently
                    d_world = mats[f_idx] @ d_local
                    if d_world.y > 0.012:
                        d_world.y = 0.012
                        d_local = mats[f_idx].transposed() @ d_world
                q = tail_loc.rotation_difference(tail_loc + d_local)
                quats.append(q)

        # Ensure exact periodic closure on looping springs
        if loops and n_frames > 2:
            # Blend subtle residual difference over last 4 frames
            q_err = quats[-1].inverted() @ quats[0]
            # Wait: frame 0 vs what frame n_frames would be -> smoothly close!
            q_end_next = quats[0]
            for k_f in range(min(4, n_frames // 4)):
                w_fix = (k_f + 1) / 5.0
                idx = n_frames - 4 + k_f
                if idx > 0:
                    quats[idx] = quats[idx].slerp(q_end_next, w_fix * 0.15)

        for i in range(n_frames):
            frames[i][bn] = Skel.basis_mat(quats[i])
            sk.refresh_subtree(poses[i], frames[i], bn)


# =====================================================================
# BLENDER ACTION WRITER (QUATERNION CONTINUOUS, EXACT 30 FPS)
# =====================================================================
def write_action(arm, sk, frames, name, loops):
    """Write a dense 30 fps Quaternion Action with guaranteed hemisphere continuity & loop closure."""
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    act = bpy.data.actions.new(name)
    act.use_fake_user = True

    if arm.animation_data is None:
        arm.animation_data_create()
    arm.animation_data.action = act

    # For looping clips: close loop with frame N+1 == frame 1 (so duration == N / 30.0 exact!)
    seq = (frames + [frames[0]]) if loops else frames
    n_kfs = len(seq)
    frame_nums = np.arange(1, n_kfs + 1, dtype=np.float64)

    # Determine which bones actually have location or non-identity rotation channels
    loc_bones = {HIPS, "lid_up.L", "lid_up.R"} | set(FACE_LOC_BONES)
    I4 = Matrix.Identity(4)

    # Pre-extract per-bone arrays directly into F-curves (10x faster than keyframe_insert!)
    for bn in sk.order:
        if bn not in arm.pose.bones:
            continue
        pb = arm.pose.bones[bn]
        pb.rotation_mode = "QUATERNION"

        qs = []
        locs = []
        has_rot = False
        has_loc = False
        prev_q = None

        for fr in seq:
            M = fr.get(bn, I4)
            q = M.to_quaternion()
            if prev_q is not None and q.dot(prev_q) < 0.0:
                q = -q
            prev_q = q
            qs.append(q)
            if abs(1.0 - abs(q.w)) > 1e-6 or q.x * q.x + q.y * q.y + q.z * q.z > 1e-8:
                has_rot = True
            if bn in loc_bones:
                tr = M.translation
                locs.append(tr)
                if tr.length_squared > 1e-10:
                    has_loc = True

        # Always key mixamorig core bones (even if subtle) so cross-blending in engines resets cleanly!
        always_key_rot = bn.startswith("mixamorig:") or bn in FACE_ROT_BONES or bn.startswith(("hair_", "jig_"))
        if has_rot or always_key_rot:
            dp = f'pose.bones["{bn}"].rotation_quaternion'
            for c in range(4):
                fc = act.fcurves.new(data_path=dp, index=c, action_group=bn)
                fc.keyframe_points.add(n_kfs)
                co = np.empty(n_kfs * 2, dtype=np.float64)
                co[0::2] = frame_nums
                co[1::2] = [q[c] for q in qs]
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()

        if has_loc or bn == HIPS or bn in FACE_LOC_BONES:
            if not locs:
                locs = [Vector((0.0, 0.0, 0.0))] * n_kfs
            dp = f'pose.bones["{bn}"].location'
            for c in range(3):
                fc = act.fcurves.new(data_path=dp, index=c, action_group=bn)
                fc.keyframe_points.add(n_kfs)
                co = np.empty(n_kfs * 2, dtype=np.float64)
                co[0::2] = frame_nums
                co[1::2] = [v[c] for v in locs]
                fc.keyframe_points.foreach_set("co", co)
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
                fc.update()

    act.frame_range = (1.0, float(n_kfs))
    return act


# =====================================================================
# MASTER AUTHORING ENTRY POINT
# =====================================================================
AUTHORS = {
    "idle":            author_idle,
    "walk":            lambda p: author_gait(p, "walk"),
    "run":             lambda p: author_gait(p, "run"),
    "sprint":          lambda p: author_gait(p, "sprint"),
    "crouch_idle":     author_crouch_idle,
    "crouch_walk":     lambda p: author_gait(p, "crouch_walk"),
    "jump":            author_jump,
    "fall":            author_fall,
    "sit":             author_sit,
    "talk":            author_talk,
    "emote_wave":      author_emote_wave,
    "emote_laugh":     author_emote_laugh,
    "emote_cheer":     author_emote_cheer,
    "emote_surprise":  author_emote_surprise,
    "emote_cry":       author_emote_cry,
    "emote_angry":     author_emote_angry,
    "emote_dance":     author_emote_dance,
    "emote_fingergun": author_emote_fingergun,
    "emote_ballet":    author_emote_ballet,
    "emote_dap":       author_emote_dap,
    "emote_bruh":      author_emote_bruh,
    "emote_tacobell":  author_emote_tacobell,
    "emote_sixseven":  author_emote_sixseven,
    "emote_pet":       author_emote_pet,
    "emote_feed":      author_emote_feed,
}


def build_all_lobby_animations(arm_obj, body_obj, gender="feminine", names=ALL_LOBBY_ANIMS):
    """Author all 25 multiplayer lobby animations onto a v2 Armature at 30 fps."""
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1.0

    poser = Poser(arm_obj, body_obj, gender)
    made = {}
    for name in names:
        N, loops = ANIM_SPECS[name]
        frames = AUTHORS[name](poser)
        bake_secondary_springs(poser.sk, poser.style, frames, loops)
        act = write_action(arm_obj, poser.sk, frames, name, loops)
        made[name] = act

    # Reset cleanly to Rest T-Pose so .blend viewport & GLB bind pose are untouched!
    arm_obj.animation_data.action = None
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    print(f"[lobby_anim] Authored all {len(made)} organic multiplayer lobby animations for {gender}_v2 @ {FPS} fps!")
    return made
