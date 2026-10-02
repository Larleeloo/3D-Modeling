"""
Game-sprite actions for the feminine model: idle, walk, run, sprint, jump and
attack, authored on the existing rig for Larson's Game.

The game (github.com/Larleeloo/Larsons-Game, assets/sprites/README.md) draws a
character as a stack of pre-rendered sprite sheets and moves the picture itself,
so every action here is authored IN PLACE and to the game's clock:

  state    frames  loop  ground speed      notes
  idle        60   yes   -                 breathing, weight shift, a blink
  walk        28   yes   1.7 m/s           heel strike, foot roll, toe-off (a brisk
                                           walk's 129 steps a minute)
  run         20   yes   4.2 m/s           flight phase, midfoot strike
  sprint      16   yes   7.0 m/s           high knees, big arm drive
  jump        27   no    -                 Jump_Feminine retimed to the game's
                                           physics (take-off at 20 %, landing at
                                           82 % of the clip) with the flight
                                           height taken OUT - the game lifts the
                                           sprite itself
  attack      18   no    -                 a right-handed diagonal sword slash,
                                           kept inside the 2.4 m sprite frame

The model is 1.0 unit tall and stands for a 1.70 m woman in the game, so a
ground speed of v m/s is v / 1.70 units per second. A planted foot slides
backwards at exactly that speed, which is what keeps it still on the ground once
the game moves the sprite forwards.

How it is built:
  * legs - an analytic two-bone IK per frame. Each foot is a rigid body that
    rolls: toe up about the heel at heel strike, flat through mid-stance, heel
    up about the ball joint to toe-off (toes kept flat on the ground), then a
    swing path through the air. The pelvis height is solved under the reach of
    every planted leg.
  * upper body - forward kinematics in the rest-pose body frame (+X the
    character's left, -Y forward, +Z up), the convention of
    feminine_model_jump_build.py; the attack's sword arm is IK, aimed by the
    wrist position and the blade direction.
  * the hair chains and the soft-tissue jiggle bones are re-baked for every
    action with the jump build's damped springs (loops run twice so the spring
    lands on its periodic orbit and the cycle closes; one-shots start from rest).
  * the face: a blink in the idle, effort in the attack.

Every action is keyed on every frame (local frames 1..N), kept with a fake user
and laid on the NLA track "Sprite_States" along a master timeline - idle at 1,
walk at 101, run at 201, sprint at 301, jump at 401, attack at 501 - which is
what feminine_model_cloth_bake.py and feminine_model_sprites.py read.

Usage (on the working file, in place; can be rerun):
  blender -b generic_feminine_model.blend --factory-startup \
      --python feminine_model_sprite_actions.py -- [out.blend] [states=walk,run]
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_jump_build as B     # noqa: E402  (rig conventions, springs)

ARM_NAME = B.ARM_NAME
MESH_NAME = B.MESH_NAME
FPS = 30
METRES_PER_UNIT = 1.70     # the 1.0-unit model is a 1.70 m woman in the game
D = math.radians

# name, frames, loops, first frame on the master timeline - every sprite state
# (feminine_model_states.py): the six this script authors, and those
# feminine_model_moves.py does
import feminine_model_states as ST       # noqa: E402
STATES = ST.timeline()
STATE = {s[0]: dict(frames=s[1], loops=s[2], start=s[3]) for s in STATES}
AUTHORED_HERE = ("idle", "walk", "run", "sprint", "jump", "attack")
NLA_TRACK = "Sprite_States"
# the cutscene close-ups' conversation clips (feminine_model_conversation.py):
# looping, authored and rendered on their own (only close up), but a state to
# the cloth bake and the renderers like the six above
CLIPS = [
    ("listen", 90, True, 701),
    ("talk", 120, True, 801),
    ("explain", 120, True, 931),
    ("laugh", 60, True, 1061),
    ("surprise", 60, True, 1131),
]
STATE.update({c[0]: dict(frames=c[1], loops=c[2], start=c[3]) for c in CLIPS})

# Larson's Game player speeds (world/Player.java), metres per second
GAME_SPEED = {"walk": 1.7, "run": 4.2, "sprint": 7.0}

HIPS = "mixamorig:Hips"
SIDES = (("l", "Left", 1.0), ("r", "Right", -1.0))       # key, bone prefix, +X sign
LEG_BONES = ("UpLeg", "Leg", "Foot", "ToeBase")
ARM_BONES = ("Shoulder", "Arm", "ForeArm", "Hand")
FINGERS = ("Index", "Middle", "Ring", "Pinky")
FWD = Vector((0.0, -1.0, 0.0))
UP = Vector((0.0, 0.0, 1.0))

# the grip every action keeps, so a sword or a shield strap always sits in the hand
FIST = {"r": 0.80, "l": 0.62}
GRIP_TILT = 22.0          # degrees the blade leans from the knuckle line towards the fingers
HANDS = None
REF = None


def log(*a):
    print("[actions]", *a, flush=True)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def smoother(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def lerp(a, b, t):
    return a + (b - a) * t


def interp_keys(keys, x, periodic=None):
    """Catmull-Rom through (x, y) keys; `periodic` = the period for looping keys."""
    xs = [k[0] for k in keys]
    ys = [k[1] for k in keys]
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
    t = (x - x0) / (x1 - x0) if x1 > x0 else 0.0
    y0, y1 = ys[i], ys[i + 1]
    ym = ys[i - 1] if i > 0 else y0 - (y1 - y0)
    yp = ys[i + 2] if i + 2 < len(ys) else y1 + (y1 - y0)
    # uniform Catmull-Rom, tangents scaled to this span
    m0 = (y1 - ym) * 0.5
    m1 = (yp - y0) * 0.5
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * m0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * m1)


def frame_of(d0, e0):
    d0 = d0.normalized()
    e0 = (e0 - d0 * e0.dot(d0)).normalized()
    return Matrix((d0, e0, d0.cross(e0))).transposed()


def align(d0, e0, d1, e1):
    """The rotation taking direction d0 to d1 while e0 (made perpendicular) goes to e1."""
    return frame_of(d1, e1) @ frame_of(d0, e0).transposed()


def rot(axis, deg):
    return Matrix.Rotation(D(deg), 3, axis)


# ======================================================================= skeleton
class Skel:
    """Forward kinematics on the rest matrices, so a pose can be built and
    measured without asking Blender to evaluate the scene."""

    def __init__(self, arm):
        self.arm = arm
        self.W = arm.matrix_world.copy()
        self.Wi = self.W.inverted()
        self.Q = self.W.to_3x3().normalized()
        self.Qi = self.Q.transposed()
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
        self.rel = {}
        for n, p in self.parent.items():
            self.rel[n] = self.rest[p].inverted() @ self.rest[n] if p else self.rest[n].copy()
        self.rig = B.Rig(arm)

    @staticmethod
    def basis_matrix(q, loc=None):
        M = q.to_matrix().to_4x4()
        if loc is not None:
            M = Matrix.Translation(loc) @ M
        return M

    def fk(self, basis, upto=None):
        pose = {}
        I4 = Matrix.Identity(4)
        order = self.order
        if upto is not None:
            chain = set()
            n = upto
            while n:
                chain.add(n)
                n = self.parent[n]
            order = [n for n in self.order if n in chain]
        for n in order:
            b = basis.get(n, I4)
            p = self.parent[n]
            pose[n] = (pose[p] @ self.rel[n] @ b) if p else (self.rel[n] @ b)
        return pose

    def refresh(self, pose, basis, names):
        """Recompute `names` (in parent-first order) after their basis changed."""
        I4 = Matrix.Identity(4)
        for n in names:
            p = self.parent[n]
            b = basis.get(n, I4)
            pose[n] = (pose[p] @ self.rel[n] @ b) if p else (self.rel[n] @ b)

    def refresh_below(self, pose, basis, root):
        names = [n for n in self.order if n == root or self.is_below(n, root)]
        self.refresh(pose, basis, names)

    def is_below(self, n, root):
        p = self.parent[n]
        while p:
            if p == root:
                return True
            p = self.parent[p]
        return False

    def wpos(self, pose, n):
        return self.W @ pose[n].translation

    def wtail(self, pose, n):
        L = self.arm.data.bones[n].length
        return self.W @ (pose[n] @ Vector((0.0, L, 0.0)))

    def wrot(self, pose, n):
        return self.Q @ pose[n].to_3x3().normalized()

    def rot_basis(self, n, pose, R_world):
        """Basis quaternion that gives bone `n` the world rotation R_world,
        given its parent's pose as it stands in `pose`."""
        Ra = self.Qi @ R_world
        p = self.parent[n]
        relR = self.rel[n].to_3x3().normalized()
        if p:
            M = relR.inverted() @ pose[p].to_3x3().normalized().inverted() @ Ra
        else:
            M = relR.inverted() @ Ra
        return M.to_quaternion()

    def ops_quat(self, n, ops):
        return self.rig.local_quat(n, ops)


def bname(side_key, part):
    return f"mixamorig:{'Left' if side_key == 'l' else 'Right'}{part}"


# ================================================================ the reference
class Reference:
    """The standing reference: the rig stood up (the Hips correction only),
    straight legs, soles on Z = 0. Everything the IK and the foot model need is
    measured on it."""

    def __init__(self, sk, mesh):
        self.sk = sk
        loc0 = sk.rig.hips_loc_from_world(Vector((0, 0, 0.628)))
        basis = {HIPS: Skel.basis_matrix(B.HIPS_CORR, loc0)}
        pose = sk.fk(basis)

        # sole points off the mesh, carried into the reference pose by their bone
        A = sk.Wi @ mesh.matrix_world
        gidx = {g.index: g.name for g in mesh.vertex_groups}
        pts = {"l": {"Foot": [], "ToeBase": []}, "r": {"Foot": [], "ToeBase": []}}
        for v in mesh.data.vertices:
            if not v.groups:
                continue
            g = max(v.groups, key=lambda g: g.weight)
            nm = gidx.get(g.group, "")
            for sk_, side, _ in SIDES:
                for part in ("Foot", "ToeBase"):
                    if nm == f"mixamorig:{side}{part}":
                        loc = sk.rest[nm].inverted() @ (A @ v.co)
                        pts[sk_][part].append(sk.W @ (pose[nm] @ loc))
        ground = min(p.z for s in pts.values() for part in s.values() for p in part)
        lift = -ground
        basis = {HIPS: Skel.basis_matrix(B.HIPS_CORR,
                                         sk.rig.hips_loc_from_world(Vector((0, 0, 0.628 + lift))))}
        self.basis = basis
        self.pose = pose = sk.fk(basis)
        shift = Vector((0, 0, lift))

        self.hips_pos = sk.wpos(pose, HIPS)
        self.hips_rot = sk.wrot(pose, HIPS)
        self.centre = Vector((self.hips_pos.x, self.hips_pos.y, 0.0))
        self.leg = {}
        for key, side, sgn in SIDES:
            up, kn, an, ba = (bname(key, p) for p in LEG_BONES)
            H = sk.wpos(pose, up)
            K = sk.wpos(pose, kn)
            An = sk.wpos(pose, an)
            Ba = sk.wpos(pose, ba)
            foot_pts = [p + shift for p in pts[key]["Foot"]]
            toe_pts = [p + shift for p in pts[key]["ToeBase"]]
            R = {p: sk.wrot(pose, bname(key, p)) for p in LEG_BONES}
            # The rest foot is a little plantarflexed: stand it flat by turning
            # it about the ball joint until the heel pad and the ball pad are
            # level (the toes are already on the ground and stay put).
            behind = [p for p in foot_pts if p.y > An.y + 0.012]
            heel = min(behind, key=lambda p: (round(p.z, 3), -p.y))
            near_ball = [p for p in foot_pts + toe_pts if abs(p.y - Ba.y) < 0.015]
            ball_pad = min(near_ball, key=lambda p: p.z)
            # the two pads in the foot bone's own space, to find the sole on any pose
            Mf = pose[bname(key, "Foot")].inverted()
            self.pads = getattr(self, "pads", {})
            self.pads[key] = [Mf @ (sk.Wi @ (heel - shift)), Mf @ (sk.Wi @ (ball_pad - shift))]
            fix = math.degrees(math.atan2(heel.z - ball_pad.z, heel.y - ball_pad.y))
            Rf = rot('X', -fix)                     # heel down about the ball joint

            def flat(x):
                return Ba + Rf @ (x - Ba)

            L2 = (An - K).length                    # the shin itself does not change
            An = flat(An)
            heel = flat(heel)
            foot_pts = [flat(p) for p in foot_pts]
            R["Foot"] = Rf @ R["Foot"]
            toe = min(toe_pts, key=lambda p: p.y)
            self.leg[key] = dict(
                hip=H, knee=K, ankle=An, ball=Ba, heel=heel, toe=toe,
                L1=(K - H).length, L2=L2, flatten=fix, ball_pad=ball_pad,
                R=R, d_thigh=(K - H).normalized(), d_shin=(sk.wpos(pose, an) - K).normalized(),
                sole=[p.copy() for p in foot_pts + toe_pts],
            )
            log(f"{side} leg: thigh {self.leg[key]['L1']:.4f} shin {self.leg[key]['L2']:.4f} "
                f"foot flattened {fix:+.1f} deg, ankle z {An.z:.4f} ball {tuple(round(v, 4) for v in Ba)} "
                f"heel {tuple(round(v, 4) for v in heel)} toe {tuple(round(v, 4) for v in toe)}")
        # Standing on the flattened feet with the knees 8 degrees soft: how far
        # the hips come down from the straight-legged reference.
        drops = []
        for key, _, _ in SIDES:
            L = self.leg[key]
            raw_ankle = sk.wpos(pose, bname(key, "Foot"))
            reach = math.sqrt(L["L1"] ** 2 + L["L2"] ** 2
                              + 2 * L["L1"] * L["L2"] * math.cos(D(8)))
            drops.append((raw_ankle.z - L["ankle"].z) + (L["L1"] + L["L2"] - reach))
        self.stand_z = self.hips_pos.z - max(drops)
        log(f"reference hips {tuple(round(v, 4) for v in self.hips_pos)} (soles on the ground); "
            f"standing on flat feet {self.stand_z:.4f}")

    def pads_world(self, pose, key):
        M = self.sk.W @ pose[bname(key, "Foot")]
        return [M @ p for p in self.pads[key]]


# ================================================================ the foot model
class Foot:
    """A rigid foot that rolls on the ground.

    Placement: G is where the ground projection of the ball joint sits, psi
    the yaw (toe-out), p the pitch (+ toe up, rolling on the heel; - heel up,
    rolling on the ball joint with the toes kept flat), lift an extra height
    for the swing."""

    def __init__(self, ref, key):
        L = ref.leg[key]
        self.L = L
        self.Bg = Vector((L["ball"].x, L["ball"].y, 0.0))

    def place(self, G, psi_deg, p_deg, lift=0.0, toe_bend_deg=0.0):
        L = self.L
        Rz = rot('Z', psi_deg)
        Rl = rot('X', -p_deg)
        piv = L["heel"] if p_deg > 0 else L["ball_pad"]

        def xf(x):
            return G + Rz @ ((piv - self.Bg) + Rl @ (x - piv)) + Vector((0, 0, lift))

        R_foot = Rz @ Rl @ L["R"]["Foot"]
        R_toe = Rz @ rot('X', -(p_deg + toe_bend_deg)) @ L["R"]["ToeBase"]
        ankle = xf(L["ankle"])
        ball = xf(L["ball"])
        # the toe tip turns with the toe bone about the ball joint
        toe = ball + Rz @ rot('X', -(p_deg + toe_bend_deg)) @ (L["toe"] - L["ball"])
        heel = xf(L["heel"])
        return dict(ankle=ankle, R_foot=R_foot, R_toe=R_toe, ball=ball, heel=heel, toe=toe)


# ================================================================== leg IK
def solve_leg(sk, ref, pose, basis, key, foot, pole):
    """Two-bone IK to foot['ankle'], then the foot and toe world rotations."""
    L = ref.leg[key]
    up, kn, an, tb = (bname(key, p) for p in LEG_BONES)
    H = sk.wpos(pose, up)
    A = foot["ankle"]
    L1, L2 = L["L1"], L["L2"]
    d = A - H
    dist = d.length
    u = d / dist
    reach = 0.9995 * (L1 + L2)
    dist_c = min(max(dist, abs(L1 - L2) + 1e-4), reach)
    ca = (L1 * L1 + dist_c * dist_c - L2 * L2) / (2 * L1 * dist_c)
    a = math.acos(min(max(ca, -1.0), 1.0))
    v = pole - u * pole.dot(u)
    v.normalize()
    K = H + (u * math.cos(a) + v * math.sin(a)) * L1
    A_eff = H + u * dist_c

    d_t = (K - H).normalized()
    d_s = (A_eff - K).normalized()
    e_t = v - d_t * v.dot(d_t)
    e_s = v - d_s * v.dot(d_s)
    R_thigh = align(L["d_thigh"], FWD, d_t, e_t) @ L["R"]["UpLeg"]
    R_shin = align(L["d_shin"], FWD, d_s, e_s) @ L["R"]["Leg"]

    basis[up] = Skel.basis_matrix(sk.rot_basis(up, pose, R_thigh))
    sk.refresh(pose, basis, [up])
    basis[kn] = Skel.basis_matrix(sk.rot_basis(kn, pose, R_shin))
    sk.refresh(pose, basis, [kn])
    basis[an] = Skel.basis_matrix(sk.rot_basis(an, pose, foot["R_foot"]))
    sk.refresh(pose, basis, [an])
    basis[tb] = Skel.basis_matrix(sk.rot_basis(tb, pose, foot["R_toe"]))
    sk.refresh_below(pose, basis, up)
    return dist - dist_c          # > 0: the ankle was out of reach by this much


def hips_basis(sk, ref, basis, pos, yaw=0.0, roll=0.0, pitch=0.0):
    """Pelvis at world position `pos`, turned by yaw (about Z, + turns the
    right hip forward), roll (about Y, + drops the left hip) and pitch (about X,
    + leans forward) - all in the world frame about the hips joint."""
    R = rot('Z', yaw) @ rot('Y', roll) @ rot('X', pitch) @ ref.hips_rot
    Ra = sk.Qi @ R
    M = Matrix.Translation(sk.Wi @ pos) @ Ra.to_4x4()
    Bm = sk.rest[HIPS].inverted() @ M
    basis[HIPS] = Skel.basis_matrix(Bm.to_quaternion(), Bm.translation)


# ================================================================== upper body
def hand_setup(sk):
    """Grip axes per hand (from the jump build) plus the palm / blade frames."""
    hands = B.hand_axes(sk.arm)
    Bn = sk.arm.data.bones
    for key, side, _ in SIDES:
        idx = Bn[f"mixamorig:{side}HandIndex1"].head_local
        pnk = Bn[f"mixamorig:{side}HandPinky1"].head_local
        hands[key]["grip"] = (idx - pnk).normalized()     # pinky -> index: a blade's way out
        # the palm is the side the fingertips curl towards
        mb = Bn[f"mixamorig:{side}HandMiddle1"]
        tip = mb.tail_local - mb.head_local
        moved = Matrix.Rotation(D(30), 3, hands[key]["curl"]) @ tip - tip
        hd = hands[key]["hdir"]
        hands[key]["palm"] = (moved - hd * moved.dot(hd)).normalized()
        # A hammer grip runs the handle diagonally across the palm, so a blade
        # leaves the fist tilted from the knuckle line towards the fingers.
        g = hands[key]["grip"]
        axis = g.cross(hd).normalized()
        hands[key]["blade"] = (Matrix.Rotation(D(GRIP_TILT), 3, axis) @ g).normalized()
        hands[key]["pronate"] = 0.0
        hands[key]["deviate"] = 0.0
        hands[key]["flex"] = 0.0
    return hands


def arm_ops(sk, hands, key, phi, elbow, adduct, fist, lift=0.0, fwd=0.0):
    """FK for one arm, the jump build's convention: phi + swings the arm back,
    elbow flexes, adduct 90 is straight down at the side; lift raises the
    shoulder, fwd rolls it forward."""
    sgn = 1.0 if key == "l" else -1.0
    side = "Left" if key == "l" else "Right"
    h = hands[key]
    cax = h["curl"]
    q = {}
    q[f"mixamorig:{side}Arm"] = [("Y", adduct * sgn), ("X", phi)]
    q[f"mixamorig:{side}ForeArm"] = [("Z", -elbow * sgn)]
    # extrinsic ops apply in order: wrist flexion and deviation in the hand's
    # own rest frame first, then the twist about the forearm's axis carries them
    q[f"mixamorig:{side}Hand"] = [(cax, h["flex"] + elbow * 0.12 - 4.0), (h["palm_n"], h["deviate"]),
                                  (h["hdir"], h["pronate"])]
    q[f"mixamorig:{side}Shoulder"] = [("Z", -phi * 0.06 * sgn - lift * sgn), ("Y", -phi * 0.05 * sgn),
                                      ("X", fwd)]
    q.update(finger_ops(hands, key, fist))
    return q


def finger_ops(hands, key, fist):
    side = "Left" if key == "l" else "Right"
    h = hands[key]
    cax = h["curl"]
    q = {}
    for f in FINGERS:
        for j, base in B.FINGER_CURL.items():
            ops = [(cax, base * fist)]
            if j == "1":
                ops.insert(0, (h["spread"][f], B.FINGER_SPREAD[f]))
            q[f"mixamorig:{side}Hand{f}{j}"] = ops
    opp = h["thumb_opp"]
    for j, base in B.THUMB_CURL.items():
        ops = [(cax, base * fist * 0.7)]
        if j == "1":
            ops.insert(0, (opp, 34.0 * fist))
        q[f"mixamorig:{side}HandThumb{j}"] = ops
    return q


def spine_ops(pitch=(0, 0, 0), yaw=(0, 0, 0), roll=(0, 0, 0), neck=(0, 0, 0), head=(0, 0, 0)):
    """(spine, spine1, spine2) triples; neck/head = (pitch, yaw, roll)."""
    q = {}
    for n, i in (("Spine", 0), ("Spine1", 1), ("Spine2", 2)):
        q[f"mixamorig:{n}"] = [("Y", roll[i]), ("Z", yaw[i]), ("X", pitch[i])]
    q["mixamorig:Neck"] = [("Y", neck[2]), ("Z", neck[1]), ("X", neck[0])]
    q["mixamorig:Head"] = [("Y", head[2]), ("Z", head[1]), ("X", head[0])]
    return q


def apply_ops(sk, basis, ops):
    for n, o in ops.items():
        basis[n] = Skel.basis_matrix(sk.ops_quat(n, o))


def solve_hand_frames(sk, ref, hands):
    """Wrist flexion, deviation and twist (pronation) for the carry pose: the
    right hand's blade axis - where a sword leaves the fist - points forward
    and 22 degrees down, and the left palm faces the thigh."""
    base = dict(ref.basis)
    targets = {
        "r": (Vector((0.0, -math.cos(D(22)), -math.sin(D(22)))), "blade", range(-24, 25, 8)),
        "l": (Vector((-1.0, 0.25, 0.0)).normalized(), "palm", range(-16, 17, 8)),
    }
    for key, side, sgn in SIDES:
        want, what, flexes = targets[key]
        best = None
        Rrest = sk.rest[f"mixamorig:{side}Hand"].to_3x3().normalized()
        for fx in flexes:
            for pr in range(-180, 180, 6):
                for dv in range(-30, 31, 6):
                    hands[key]["pronate"] = float(pr)
                    hands[key]["deviate"] = float(dv)
                    hands[key]["flex"] = float(fx)
                    basis = dict(base)
                    apply_ops(sk, basis, arm_ops(sk, hands, key, 2.0, 14.0, 80.0, FIST[key]))
                    pose = sk.fk(basis, upto=f"mixamorig:{side}Hand")
                    Rh = pose[f"mixamorig:{side}Hand"].to_3x3().normalized()
                    vec = sk.Q @ (Rh @ Rrest.inverted() @ hands[key][what])
                    score = (vec.normalized().dot(want) - 0.0015 * abs(dv) - 0.0012 * abs(fx)
                             - 0.0003 * abs(pr))
                    if best is None or score > best[0]:
                        best = (score, pr, dv, fx)
        hands[key]["pronate"], hands[key]["deviate"], hands[key]["flex"] = map(float, best[1:])
        log(f"{side} hand carry: flex {best[3]:+d} deviate {best[2]:+d} pronate {best[1]:+d} "
            f"(score {best[0]:.3f})")
    return hands


# ================================================================== locomotion
GAITS = {
    # duty = stance share of the cycle; pitches in degrees; lengths in units
    "walk": dict(duty=0.60, width=0.050, toe_out=7.0, y_off=0.015,
                 hs=16.0, flat_in=0.18, heel_off=0.52, to=38.0,
                 swing_pitch=[(0.0, -38.0), (0.35, -14.0), (0.62, 5.0), (1.0, 16.0)],
                 lift=0.050, lift_peak=0.42, drop=0.008, bob=0.010, bob_run=False,
                 yaw=6.0, roll=3.5, sway=0.012, lean=3.0,
                 arm=17.0, arm_bias=3.0, elbow=16.0, elbow_amp=16.0, adduct=69.0, arm_lag=0.04,
                 counter=1.25, head_nod=1.0),
    "run": dict(duty=0.30, width=0.030, toe_out=4.0, y_off=0.085,
                hs=5.0, flat_in=0.18, heel_off=0.45, to=34.0,
                swing_pitch=[(0.0, -34.0), (0.30, -48.0), (0.66, -6.0), (1.0, 5.0)],
                lift=0.165, lift_peak=0.33, drop=0.012, bob=0.016, bob_run=True,
                yaw=9.0, roll=3.0, sway=0.006, lean=8.0,
                arm=36.0, arm_bias=-2.0, elbow=84.0, elbow_amp=14.0, adduct=68.0, arm_lag=0.05,
                counter=1.35, head_nod=1.5,
                # the sword arm pumps less, so the blade swings between level and
                # 45 degrees up instead of standing up in front of the face
                sword=dict(arm=0.65, elbow=58.0, elbow_amp=10.0, deviate=-24.0)),
    "sprint": dict(duty=0.24, width=0.022, toe_out=2.0, y_off=0.075,
                   hs=3.0, flat_in=0.15, heel_off=0.35, to=46.0,
                   swing_pitch=[(0.0, -46.0), (0.28, -52.0), (0.64, -2.0), (1.0, 3.0)],
                   lift=0.25, lift_peak=0.36, drop=0.015, bob=0.018, bob_run=True,
                   yaw=11.0, roll=3.0, sway=0.004, lean=14.0,
                   arm=54.0, arm_bias=-6.0, elbow=92.0, elbow_amp=18.0, adduct=68.5, arm_lag=0.05,
                   counter=1.4, head_nod=2.0,
                   sword=dict(arm=0.6, elbow=62.0, elbow_amp=12.0, deviate=-28.0)),
}


def hermite(p0, p1, m0, m1, s):
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * p0 + (s3 - 2 * s2 + s) * m0
            + (-2 * s3 + 3 * s2) * p1 + (s3 - s2) * m1)


def gait_foot(g, phase, v, T, key, ref, foot):
    """Foot placement for a foot at `phase` (0 = its heel strike)."""
    duty = g["duty"]
    Dst = v * duty * T                               # ground travelled while planted
    sgn = 1.0 if key == "l" else -1.0
    x = ref.centre.x + sgn * g["width"]
    # the planted stretch is centred on where the ball joint stands at rest
    # (a little ahead of the hips), shifted by y_off (+ backwards)
    y_hs = ref.leg[key]["ball"].y - Dst / 2 + g["y_off"]
    y_to = y_hs + Dst
    psi = sgn * g["toe_out"]
    phase %= 1.0
    if phase < duty:
        s = phase / duty
        G = Vector((x, y_hs + Dst * s, 0.0))
        if s < g["flat_in"]:
            p = g["hs"] * (1 - smooth(s / g["flat_in"]))
        elif s < g["heel_off"]:
            p = 0.0
        else:
            p = -g["to"] * smooth((s - g["heel_off"]) / (1 - g["heel_off"])) ** 1.3
        tb = max(0.0, -p) if p < 0 else 0.0
        return foot.place(G, psi, p, 0.0, min(tb, 55.0)), True, s
    s = (phase - duty) / (1 - duty)
    m = v * (1 - duty) * T
    y = hermite(y_to, y_hs, m, m, s)
    G = Vector((x, y, 0.0))
    p = interp_keys(g["swing_pitch"], s)
    k = math.log(0.5) / math.log(g["lift_peak"])
    lift = g["lift"] * math.sin(math.pi * (s ** k))
    tb0 = min(g["to"], 55.0)
    tb = tb0 * (1 - smooth(s / 0.45))
    return foot.place(G, psi, p, lift, tb), False, s


def locomotion_frame(sk, ref, hands, feet, g, phi, v, T, z_override=None):
    """One frame of a gait at cycle phase phi (0 = right heel strike)."""
    basis = dict()
    two = 2 * math.pi
    duty = g["duty"]
    ph = {"r": phi % 1.0, "l": (phi + 0.5) % 1.0}
    # pelvis
    yaw = g["yaw"] * math.cos(two * phi)
    roll = g["roll"] * math.sin(two * (phi - 0.05))
    sway = -g["sway"] * math.sin(two * (phi - 0.05))
    mid = duty / 2
    if g["bob_run"]:
        bob = -g["bob"] * math.cos(2 * two * (phi - mid))
    else:
        bob = g["bob"] * math.cos(2 * two * (phi - mid))
    z = ref.stand_z - g["drop"] + bob
    if z_override is not None:
        z = z_override
    lean = g["lean"]
    pos = Vector((ref.hips_pos.x + sway, ref.hips_pos.y, z))
    hips_basis(sk, ref, basis, pos, yaw=yaw, roll=roll, pitch=lean * 0.55)

    # spine counter-rotation and the rest of the lean
    c = -yaw * g["counter"]
    sp_yaw = (c * 0.25, c * 0.35, c * 0.40)
    sp_pitch = (lean * 0.15, lean * 0.15, lean * 0.10 - 1.0)
    sp_roll = (-roll * 0.4, -roll * 0.3, -roll * 0.2)
    total_yaw = yaw + sum(sp_yaw)
    nod = g["head_nod"] * math.cos(2 * two * (phi - mid - 0.08))
    ops = spine_ops(sp_pitch, sp_yaw, sp_roll,
                    neck=(-lean * 0.35, -total_yaw * 0.4, 0.0),
                    head=(-lean * 0.45 + nod, -total_yaw * 0.6, roll * 0.3))
    # arms, opposite to the legs and a touch late
    sword = g.get("sword")
    for key, side, sgn in SIDES:
        a = math.cos(two * (phi - g["arm_lag"]))
        amp, el, el_amp = g["arm"], g["elbow"], g["elbow_amp"]
        if key == "r" and sword:
            amp, el, el_amp = amp * sword["arm"], sword["elbow"], sword["elbow_amp"]
        swing = (-a if key == "l" else a) * amp + g["arm_bias"]
        fwd_amt = max(0.0, -swing) / max(amp, 1e-6)
        elbow = el + el_amp * fwd_amt
        dev0 = hands[key]["deviate"]
        if key == "r" and sword:
            hands[key]["deviate"] = dev0 + sword["deviate"]
        ops.update(arm_ops(sk, hands, key, swing, elbow, g["adduct"], FIST[key]))
        hands[key]["deviate"] = dev0
    apply_ops(sk, basis, ops)
    pose = sk.fk(basis)

    over = {}
    contacts = {}
    for key, side, sgn in SIDES:
        fp, planted, s = gait_foot(g, ph[key], v, T, key, ref, feet[key])
        pole = rot('Z', sgn * (g["toe_out"] + 4.0)) @ FWD
        over[key] = solve_leg(sk, ref, pose, basis, key, fp, pole)
        contacts[key] = (planted, fp)
    return basis, pose, over, contacts


def author_locomotion(sk, ref, hands, feet, name):
    g = GAITS[name]
    N = STATE[name]["frames"]
    T = N / FPS
    v = GAME_SPEED[name] / METRES_PER_UNIT
    log(f"{name}: {N} frames, {v:.3f} units/s, stride {v * T:.3f} units per cycle, "
        f"planted travel {v * g['duty'] * T:.3f}")

    # pass 1: pelvis height under the reach of the planted legs
    zs = []
    for i in range(N):
        phi = i / N
        basis, pose, over, contacts = locomotion_frame(sk, ref, hands, feet, g, phi, v, T)
        z = sk.wpos(pose, HIPS).z
        limit = z
        for key, (planted, fp) in contacts.items():
            if over[key] > 0 or planted:
                H = sk.wpos(pose, bname(key, "UpLeg"))
                A = fp["ankle"]
                L = 0.992 * (ref.leg[key]["L1"] + ref.leg[key]["L2"])
                hx = math.hypot(A.x - H.x, A.y - H.y)
                if hx < L:
                    zmax = A.z + math.sqrt(L * L - hx * hx) + (z - H.z)
                    limit = min(limit, zmax)
        zs.append((z, limit))
    z_nom = np.array([a for a, _ in zs])
    lim = np.array([b for _, b in zs])
    zf = np.minimum(z_nom, lim)
    for _ in range(3):                       # periodic smoothing kept under the limit
        zf = 0.25 * np.roll(zf, 1) + 0.5 * zf + 0.25 * np.roll(zf, -1)
        zf = np.minimum(zf, lim)
    log(f"{name}: hips z {zf.min():.4f}..{zf.max():.4f} "
        f"(reach cut up to {np.max(z_nom - zf) * 1000:.1f} mm)")

    frames = []
    for i in range(N):
        phi = i / N
        basis, pose, over, contacts = locomotion_frame(sk, ref, hands, feet, g, phi, v, T,
                                                       z_override=float(zf[i]))
        frames.append((basis, contacts, over))
    return frames


# ================================================================== idle
IDLE_FEET = {"l": (0.068, -0.005, 9.0), "r": (-0.072, 0.012, 7.0)}   # x, y (from rest ball), toe-out
# the arms hang a little away from the thighs, so a sword or a shield in either
# hand clears the leg
IDLE_ADDUCT = 71.5


def author_idle(sk, ref, hands, feet):
    N = STATE["idle"]["frames"]
    two = 2 * math.pi
    frames = []
    for i in range(N):
        phi = i / N
        basis = {}
        shift = 0.011 * math.sin(two * phi)                      # weight from foot to foot
        breath = math.sin(two * phi - 0.6)
        z = ref.stand_z - 0.002 - 0.0025 * abs(math.sin(two * phi)) + 0.0012 * breath
        pos = Vector((ref.hips_pos.x + shift, ref.hips_pos.y + 0.004, z))
        roll = -2.2 * math.sin(two * phi)
        yaw = 1.8 * math.sin(two * phi + 0.9)
        hips_basis(sk, ref, basis, pos, yaw=yaw, roll=roll, pitch=1.0)
        ops = spine_ops(pitch=(0.5 - 0.5 * breath, -0.4 * breath, -0.8 * breath),
                        yaw=(-yaw * 0.3, -yaw * 0.3, -yaw * 0.2),
                        roll=(-roll * 0.45, -roll * 0.35, -roll * 0.2),
                        neck=(-1.0, 1.2 * math.sin(two * phi + 2.0), 0.0),
                        head=(-1.5 + 1.2 * math.sin(2 * two * phi + 0.4),
                              2.5 * math.sin(two * phi + 2.3) - yaw * 0.3,
                              1.2 * math.sin(two * phi + 1.1)))
        for key, side, sgn in SIDES:
            sway = 2.0 * math.sin(two * phi + (0.4 if key == "l" else 1.9))
            ops.update(arm_ops(sk, hands, key, 2.5 + sway, 13.0 + 3.0 * math.sin(two * phi + 1.0),
                               IDLE_ADDUCT - 0.6 * breath, FIST[key], lift=0.8 * breath))
        apply_ops(sk, basis, ops)
        pose = sk.fk(basis)
        contacts = {}
        over = {}
        for key, side, sgn in SIDES:
            x, dy, psi = IDLE_FEET[key]
            L = ref.leg[key]
            G = Vector((ref.centre.x + x, L["ball"].y + dy, 0.0))
            fp = feet[key].place(G, sgn * psi, 0.0)
            pole = rot('Z', sgn * (psi + 6.0)) @ FWD
            over[key] = solve_leg(sk, ref, pose, basis, key, fp, pole)
            contacts[key] = (True, fp)
        frames.append((basis, contacts, over))
    return frames


# ================================================================== attack
# (frame, wrist offset from the reference hips in world units, blade direction,
#  elbow pole, hips yaw, hips drop, spine yaw share, left forearm raise)
ATTACK_KEYS = [
    # f   wrist (x, y, z) rel. hips          blade                 pole              yaw  drop
    (0, (-0.100, -0.045, -0.020), (0.00, -0.82, -0.57), (-0.6, 0.5, -0.6), 0.0, 0.000),
    (3, (-0.140, 0.060, 0.200), (-0.28, 0.82, 0.50), (-0.8, 0.4, -0.4), -20.0, 0.010),
    (5, (-0.150, 0.075, 0.235), (-0.32, 0.88, 0.35), (-0.8, 0.3, -0.3), -24.0, 0.012),
    (7, (-0.120, -0.100, 0.200), (-0.60, -0.45, 0.66), (-0.7, 0.3, -0.5), -6.0, 0.022),
    (9, (-0.030, -0.200, 0.080), (0.35, -0.90, -0.26), (-0.6, 0.4, -0.6), 16.0, 0.030),
    (11, (0.060, -0.140, -0.030), (0.62, -0.30, -0.72), (-0.3, 0.6, -0.6), 24.0, 0.030),
    (13, (0.040, -0.090, -0.050), (0.45, -0.45, -0.77), (-0.4, 0.6, -0.6), 18.0, 0.024),
    (15, (-0.050, -0.070, -0.035), (0.15, -0.75, -0.64), (-0.5, 0.5, -0.6), 7.0, 0.010),
    (17, (-0.100, -0.045, -0.020), (0.00, -0.82, -0.57), (-0.6, 0.5, -0.6), 0.0, 0.000),
]
ATTACK_BLADE = 0.36       # fist centre to blade tip, units (the sword in feminine_model_wardrobe.py)


def arm_ik(sk, pose, basis, key, wrist, blade_dir, edge_dir, pole, hands):
    """Two-bone IK for an arm to `wrist`, the hand turned so its grip axis lies
    along blade_dir with the knuckles toward edge_dir."""
    side = "Left" if key == "l" else "Right"
    up, lo, hd = (f"mixamorig:{side}{p}" for p in ("Arm", "ForeArm", "Hand"))
    S = sk.wpos(pose, up)
    L1 = (sk.wpos(pose, lo) - S).length
    L2 = (sk.wpos(pose, hd) - sk.wpos(pose, lo)).length
    d = wrist - S
    dist = d.length
    u = d / dist
    dist_c = min(max(dist, abs(L1 - L2) + 1e-4), 0.999 * (L1 + L2))
    ca = (L1 * L1 + dist_c * dist_c - L2 * L2) / (2 * L1 * dist_c)
    a = math.acos(min(max(ca, -1.0), 1.0))
    w = pole - u * pole.dot(u)
    w.normalize()
    E = S + (u * math.cos(a) + w * math.sin(a)) * L1
    Wc = S + u * dist_c
    # the reference (stood-up T-pose) arm: bone directions, and the way the
    # forearm folds from it - forwards
    ref_pose = sk._ref_pose
    R_up_ref = sk.wrot(ref_pose, up)
    R_lo_ref = sk.wrot(ref_pose, lo)
    d_up_ref = (sk.wpos(ref_pose, lo) - sk.wpos(ref_pose, up)).normalized()
    d_lo_ref = (sk.wpos(ref_pose, hd) - sk.wpos(ref_pose, lo)).normalized()
    fold_ref = FWD
    d1 = (E - S).normalized()
    d2 = (Wc - E).normalized()
    fold = -w                                   # the wrist lies away from the elbow's pole
    e1 = fold - d1 * fold.dot(d1)
    e2 = fold - d2 * fold.dot(d2)
    R_up = align(d_up_ref, fold_ref, d1, e1) @ R_up_ref
    R_lo = align(d_lo_ref, fold_ref, d2, e2) @ R_lo_ref
    basis[up] = Skel.basis_matrix(sk.rot_basis(up, pose, R_up))
    sk.refresh(pose, basis, [up])
    basis[lo] = Skel.basis_matrix(sk.rot_basis(lo, pose, R_lo))
    sk.refresh(pose, basis, [lo])
    # the hand: grip axis -> blade, knuckle line -> edge
    R_hd_ref = sk.wrot(ref_pose, hd)
    Rrest = sk.rest[hd].to_3x3().normalized()
    grip_ref = (R_hd_ref @ Rrest.inverted() @ hands[key]["blade"]).normalized()
    knuck_ref = (R_hd_ref @ Rrest.inverted() @ hands[key]["hdir"]).normalized()
    R_hd = align(grip_ref, knuck_ref, blade_dir.normalized(), edge_dir) @ R_hd_ref
    basis[hd] = Skel.basis_matrix(sk.rot_basis(hd, pose, R_hd))
    sk.refresh_below(pose, basis, up)
    return dist - dist_c


def author_attack(sk, ref, hands, feet):
    N = STATE["attack"]["frames"]
    keys = ATTACK_KEYS
    fr = [k[0] for k in keys]

    def at(i, j):
        vals = [k[j] for k in keys]
        if isinstance(vals[0], tuple):
            return Vector(tuple(interp_keys(list(zip(fr, [v[c] for v in vals])), i)
                                for c in range(len(vals[0]))))
        return interp_keys(list(zip(fr, vals)), i)

    frames = []
    tips = []
    for i in range(N):
        basis = {}
        yaw = at(i, 4)
        drop = at(i, 5)
        fwd_shift = 0.02 * smooth((i - 5) / 4) * (1 - smooth((i - 13) / 4))
        pos = Vector((ref.hips_pos.x - 0.004 * yaw / 20, ref.hips_pos.y - fwd_shift,
                      ref.stand_z - 0.004 - drop))
        lean = 2.0 + 6.0 * smooth((i - 5) / 4) * (1 - smooth((i - 13) / 4))
        hips_basis(sk, ref, basis, pos, yaw=yaw * 0.55, roll=yaw * 0.05, pitch=lean * 0.5)
        sy = yaw * 0.45
        ops = spine_ops(pitch=(lean * 0.2, lean * 0.2, lean * 0.1),
                        yaw=(sy * 0.3, sy * 0.35, sy * 0.35),
                        roll=(0, 0, -yaw * 0.08),
                        neck=(-lean * 0.3, -yaw * 0.35, 0.0),
                        head=(-lean * 0.4, -yaw * 0.45, 0.0))
        # the shield arm comes up across the body for the swing
        guard = smooth((i - 1) / 4) * (1 - smooth((i - 13) / 4))
        ops.update(arm_ops(sk, hands, "l", 2.0 - 38.0 * guard, 14.0 + 78.0 * guard,
                           80.0 - 22.0 * guard, FIST["l"]))
        ops.update(arm_ops(sk, hands, "r", 2.0, 14.0, 80.0, FIST["r"]))
        apply_ops(sk, basis, ops)
        pose = sk.fk(basis)
        # the sword arm, by IK
        wrist = ref.hips_pos + at(i, 1)
        blade = at(i, 2).normalized()
        # the edge leads along the swing: the tip's direction of travel
        tip_prev = ref.hips_pos + at(i - 0.5, 1) + at(i - 0.5, 2).normalized() * ATTACK_BLADE
        tip_next = ref.hips_pos + at(i + 0.5, 1) + at(i + 0.5, 2).normalized() * ATTACK_BLADE
        mv = tip_next - tip_prev
        edge = mv - blade * mv.dot(blade)
        if edge.length < 0.02:
            edge = Vector((0, 0, -1.0)) - blade * (-blade.z)
        pole = Vector(at(i, 3)).normalized()
        arm_ik(sk, pose, basis, "r", wrist, blade, edge.normalized(), pole, hands)
        contacts = {}
        over = {}
        for key, side, sgn in SIDES:
            x, dy, psi = IDLE_FEET[key]
            L = ref.leg[key]
            G = Vector((ref.centre.x + x, L["ball"].y + dy, 0.0))
            fp = feet[key].place(G, sgn * psi, 0.0)
            pole = rot('Z', sgn * (psi + 8.0)) @ FWD
            over[key] = solve_leg(sk, ref, pose, basis, key, fp, pole)
            contacts[key] = (True, fp)
        frames.append((basis, contacts, over))
        tips.append(wrist + blade * ATTACK_BLADE)
    return frames, tips


# ================================================================== the sword's reach
# The sprite frame is 2.4 m wide, aimed 0.9 m up: its top edge is 2.1 m above the
# feet. Keep the blade's tip a little below it (and within reach sideways).
FRAME_TOP = 2.1 / METRES_PER_UNIT - 0.035
FRAME_HALF = 1.2 / METRES_PER_UNIT - 0.035


def sword_tip_rest(sk, ref, hands):
    """The sword's tip in the right hand bone's REST frame (armature space):
    the fist's grip centre plus the blade axis times the blade's reach."""
    basis = dict(ref.basis)
    apply_ops(sk, basis, finger_ops(hands, "r", FIST["r"]))
    pose = sk.fk(basis)
    hn = "mixamorig:RightHand"
    joints = [pose[f"mixamorig:RightHand{f}{j}"].translation for f in FINGERS for j in (1, 3)]
    centre = sk.rest[hn] @ pose[hn].inverted() @ (sum(joints, Vector()) / len(joints))
    return centre + hands["r"]["blade"] * (ATTACK_BLADE * 100.0)


def keep_blade_in_frame(sk, ref, frames):
    """Where a borrowed pose swings the sword over the top of the frame (the
    jump throws both arms overhead), tilt the right wrist - radial/ulnar
    deviation, then flexion - just enough to bring the tip back in, eased in
    and out over the neighbouring frames."""
    hands = HANDS
    hn = "mixamorig:RightHand"
    tip_rest = sword_tip_rest(sk, ref, hands)
    Rrest_inv = sk.rest[hn].inverted()

    def tip(basis):
        pose = sk.fk(basis, upto=hn)
        return sk.W @ (pose[hn] @ (Rrest_inv @ tip_rest))

    def fits(p):
        r = math.hypot(p.x - ref.centre.x, p.y - ref.centre.y)
        return p.z <= FRAME_TOP and r <= FRAME_HALF

    need = []
    for basis, _, _ in frames:
        if fits(tip(basis)):
            need.append((0.0, 0.0))
            continue
        best = None
        for dv in range(-90, 91, 5):
            for fx in range(-60, 61, 10):
                b = dict(basis)
                q = sk.ops_quat(hn, [(hands["r"]["curl"], fx), (hands["r"]["palm_n"], dv)])
                b[hn] = basis[hn] @ q.to_matrix().to_4x4()
                if fits(tip(b)):
                    cost = abs(dv) + 1.5 * abs(fx)
                    if best is None or cost < best[0]:
                        best = (cost, dv, fx)
        need.append((best[1], best[2]) if best else (0.0, 0.0))
    if not any(n != (0.0, 0.0) for n in need):
        return
    # ease: every correction spreads to its neighbours, never below what a frame needs
    eased = []
    for i in range(len(need)):
        dv = max((need[j][0] * max(0.0, 1 - abs(i - j) / 3.0) for j in range(len(need))), key=abs,
                 default=0.0)
        fx = max((need[j][1] * max(0.0, 1 - abs(i - j) / 3.0) for j in range(len(need))), key=abs,
                 default=0.0)
        eased.append((dv, fx))
    fixed = 0
    for (basis, _, _), (dv, fx) in zip(frames, eased):
        if dv or fx:
            q = sk.ops_quat(hn, [(hands["r"]["curl"], fx), (hands["r"]["palm_n"], dv)])
            basis[hn] = basis[hn] @ q.to_matrix().to_4x4()
            fixed += 1
    worst = max(tip(b).z for b, _, _ in frames)
    log(f"sword kept in frame: wrist turned on {fixed} frames (tip now peaks at "
        f"{worst * METRES_PER_UNIT:.2f} m)")


# ================================================================== jump
JUMP_SRC = "Jump_Feminine"
JUMP_ARM_OUT = 7.0         # degrees the arms are turned out from the source's
# where a blade in either fist points in the jump: forearm, forward, out, down
JUMP_BLADE = (0.35, 0.85, 0.40, -0.35)


def hand_blade(sk, pose, basis, key, mix):
    """Turn the fist so the blade (the grip axis of feminine_model_wardrobe.py's
    sword) points along mix = (forearm, forward, outward, up) weights, the
    knuckles kept up; the fingers ride along."""
    side = "Left" if key == "l" else "Right"
    sgn = 1.0 if key == "l" else -1.0
    lo, hd = f"mixamorig:{side}ForeArm", f"mixamorig:{side}Hand"
    f = (sk.wpos(pose, hd) - sk.wpos(pose, lo)).normalized()
    blade = (f * mix[0] + FWD * mix[1] + Vector((sgn, 0, 0)) * mix[2] + UP * mix[3]).normalized()
    edge = UP - blade * UP.dot(blade)
    edge = edge.normalized() if edge.length > 1e-4 else FWD
    ref_pose = sk._ref_pose
    R_hd_ref = sk.wrot(ref_pose, hd)
    Rrest = sk.rest[hd].to_3x3().normalized()
    grip_ref = (R_hd_ref @ Rrest.inverted() @ HANDS[key]["blade"]).normalized()
    knuck_ref = (R_hd_ref @ Rrest.inverted() @ HANDS[key]["hdir"]).normalized()
    R_hd = align(grip_ref, knuck_ref, blade, edge) @ R_hd_ref
    basis[hd] = Skel.basis_matrix(sk.rot_basis(hd, pose, R_hd))
    sk.refresh_below(pose, basis, hd)
JUMP_WARP = [(0.0, 1.0), (1.0, 8.0), (2.5, 14.0), (4.0, 18.0), (5.4, 23.0),
             (22.1, 39.0), (23.3, 43.0), (24.3, 46.0), (25.4, 52.0), (26.0, 56.0)]
SRC_TAKEOFF, SRC_LAND = B.F_TAKEOFF, B.F_LAND


def warp(j):
    xs = [a for a, _ in JUMP_WARP]
    ys = [b for _, b in JUMP_WARP]
    return float(np.interp(j, xs, ys))


def author_jump(sk, ref):
    """Resample Jump_Feminine on the game's clock and take the flight arc out;
    while the feet are on the ground, re-plant them (the resampling runs
    between the source's keys)."""
    src = bpy.data.actions.get(JUMP_SRC)
    fcs = {}
    for fc in B.iter_fcurves(src):
        if '"' not in fc.data_path:
            continue
        bn = fc.data_path.split('"')[1]
        if not bn.startswith("mixamorig:"):
            continue
        prop = fc.data_path.rsplit(".", 1)[1]
        fcs[(bn, prop, fc.array_index)] = fc
    N = STATE["jump"]["frames"]
    hloc = lambda t: Vector(tuple(fcs[(HIPS, "location", c)].evaluate(t) for c in range(3)))
    loc_take, loc_land = hloc(SRC_TAKEOFF), hloc(SRC_LAND)
    frames = []
    for j in range(N):
        t = warp(j)
        basis = {}
        bones = sorted({k[0] for k in fcs})
        for bn in bones:
            if (bn, "rotation_quaternion", 0) in fcs:
                q = Quaternion(tuple(fcs[(bn, "rotation_quaternion", c)].evaluate(t) for c in range(4)))
                q.normalize()
            else:
                q = Quaternion()
            loc = None
            if bn == HIPS:
                loc = hloc(t)
                if SRC_TAKEOFF < t < SRC_LAND:
                    s = (t - SRC_TAKEOFF) / (SRC_LAND - SRC_TAKEOFF)
                    base = loc_take.lerp(loc_land, smooth(s))
                    loc = Vector((loc.x, loc.y, base.z))      # the game does the rising
            basis[bn] = Skel.basis_matrix(q, loc)
        # the same grip as every other action, so the sword stays in the hand
        for key, _, _ in SIDES:
            for n, o in finger_ops(HANDS, key, FIST[key]).items():
                basis[n] = Skel.basis_matrix(sk.ops_quat(n, o))
        # and the arms carried a little away from the thighs, so a sword or a
        # shield in either hand clears the leg
        pose = sk.fk(basis)
        for key, side, sgn in SIDES:
            n = f"mixamorig:{side}Arm"
            R = Matrix.Rotation(D(JUMP_ARM_OUT) * -sgn, 3, 'Y') @ sk.wrot(pose, n)
            basis[n] = Skel.basis_matrix(sk.rot_basis(n, pose, R))
        # the source's wrists would run a blade in the fist through the legs:
        # turn each fist so a blade leaves it forwards, down and out
        pose = sk.fk(basis)
        for key, side, sgn in SIDES:
            hand_blade(sk, pose, basis, key, JUMP_BLADE)
        frames.append((basis, {}, {}))

    def feet_now(basis):
        pose = sk.fk(basis)
        pads = [p for key, _, _ in SIDES for p in ref.pads_world(pose, key)]
        balls = [sk.wpos(pose, bname(key, "ToeBase")) for key, _, _ in SIDES]
        xy = sum((Vector((b.x, b.y, 0)) for b in balls), Vector()) / len(balls)
        return xy, min(p.z for p in pads)

    keep_blade_in_frame(sk, ref, frames)

    anchor, _ = feet_now(frames[0][0])
    fixed = 0
    for j, (basis, _, _) in enumerate(frames):
        t = warp(j)
        if SRC_TAKEOFF < t < SRC_LAND:
            continue
        for _ in range(2):
            xy, low = feet_now(basis)
            delta = Vector((anchor.x - xy.x, anchor.y - xy.y, -low))
            M = basis[HIPS]
            loc = M.translation + sk.rig.hips_loc_from_world(delta)
            basis[HIPS] = Skel.basis_matrix(M.to_quaternion(), loc)
        fixed += 1
    log(f"jump: feet re-planted on {fixed} ground frames")
    log(f"jump: {N} frames from {JUMP_SRC} frames {JUMP_WARP[0][1]:.0f}..{JUMP_WARP[-1][1]:.0f}; "
        f"take-off at {JUMP_WARP[4][0]} ({JUMP_WARP[4][0] / N:.0%}), landing at "
        f"{JUMP_WARP[5][0]} ({JUMP_WARP[5][0] / N:.0%})")
    return frames


# ================================================================== keys
BODY_PREFIX = "mixamorig:"


def new_action(arm, name):
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    arm.animation_data.action = act
    return act


def write_keys(arm, sk, frames, name):
    """Key every body bone on every frame (local frames 1..N)."""
    act = new_action(arm, name)
    N = len(frames)
    body = [n for n in sk.order if n.startswith(BODY_PREFIX)]
    for pb in arm.pose.bones:
        if pb.name.startswith(BODY_PREFIX):
            pb.rotation_mode = 'QUATERNION'
    for i, (basis, _, _) in enumerate(frames):
        f = i + 1
        for n in body:
            pb = arm.pose.bones[n]
            M = basis.get(n, Matrix.Identity(4))
            q = M.to_quaternion()
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f, group=n)
            if n == HIPS:
                pb.location = M.translation
                pb.keyframe_insert("location", frame=f, group=n)
    # quaternion continuity: no sign flips between neighbouring keys
    for fcg in _quat_groups(act):
        prev = None
        for k in range(len(fcg[0].keyframe_points)):
            q = Quaternion(tuple(fcg[c].keyframe_points[k].co.y for c in range(4)))
            if prev is not None and q.dot(prev) < 0:
                for c in range(4):
                    fcg[c].keyframe_points[k].co.y *= -1
                q = -q
            prev = q
    for fc in B.iter_fcurves(act):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'
        fc.update()
    log(f"{name}: keyed {len(body)} bones x {N} frames")
    return act


def _quat_groups(act):
    groups = {}
    for fc in B.iter_fcurves(act):
        if fc.data_path.endswith("rotation_quaternion"):
            groups.setdefault(fc.data_path, [None] * 4)[fc.array_index] = fc
    return [g for g in groups.values() if all(g)]


# ================================================================== face
def face_keys(arm, act, name, N):
    try:
        import feminine_model_face_rig as FR
    except Exception as e:                  # the face rig is optional for the body motion
        log("face rig module unavailable:", e)
        return
    arm.animation_data.action = act

    def key(f, parts):
        FR.apply_pose(arm, FR.blend(parts))
        FR.key_pose(arm, f)

    if name == "idle":
        blink = {37: 0.0, 39: 1.0, 40: 1.0, 42: 0.0}
        for f in range(1, N + 1):
            w = float(np.interp(f, list(blink), list(blink.values()))) if 37 <= f <= 42 else 0.0
            key(f, [("Smile", 0.12), ("Blink", w)])
    elif name in ("walk",):
        for f in range(1, N + 1):
            key(f, [("Smile", 0.1)])
    elif name in ("run", "sprint"):
        for f in range(1, N + 1):
            b = 0.5 + 0.5 * math.sin(2 * math.pi * 2 * (f - 1) / N)
            key(f, [("AA", 0.18 + 0.12 * b), ("Angry", 0.12)])
    elif name == "jump":
        for f in range(1, N + 1):
            air = smooth((f - 5) / 4) * (1 - smooth((f - 21) / 4))
            key(f, [("Surprise", 0.25 * air), ("AA", 0.2 * air), ("Blink", 0.0)])
    elif name == "attack":
        for f in range(1, N + 1):
            e = smooth((f - 2) / 4) * (1 - smooth((f - 14) / 4))
            key(f, [("Angry", 0.75 * e), ("AA", 0.25 * smooth((f - 7) / 3) * (1 - smooth((f - 11) / 3)))])
    for fc in B.iter_fcurves(act):
        if '"' in fc.data_path and not fc.data_path.split('"')[1].startswith(BODY_PREFIX):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()


# ================================================================== the cape
# The cape (feminine_model_wardrobe.py) hangs from the bone cape_swing below its
# collar. The sprites run in place, so no air rushes past it: the bone swings
# it back as a run would (degrees from hanging straight: a base, a swing with
# the steps, and how many swings a cycle), and the cloth solver follows it.
CAPE_BONE = "cape_swing"
CAPE_SWING = {"idle": (3.0, 1.5, 1), "walk": (14.0, 3.0, 2), "run": (30.0, 5.0, 2),
              "sprint": (42.0, 6.0, 2), "attack": (9.0, 0.0, 0)}


def cape_angle(name, f, N):
    if name == "jump":
        # hanging at the crouch, streaming up behind in the air, dropping at the landing
        air = smooth((f - 5) / 4) * (1 - smooth((f - 21) / 5))
        return 5.0 + 24.0 * air
    base, amp, k = CAPE_SWING[name]
    if name == "attack":
        return base + 12.0 * smooth((f - 4) / 4) * (1 - smooth((f - 13) / 4))
    return base + amp * math.sin(2 * math.pi * k * (f - 1) / N)


def cape_keys(arm, act, name, N):
    if CAPE_BONE not in arm.data.bones:
        return
    pb = arm.pose.bones[CAPE_BONE]
    pb.rotation_mode = 'QUATERNION'
    rest = arm.data.bones[CAPE_BONE].matrix_local.to_3x3()
    axis = rest.inverted() @ Vector((1.0, 0.0, 0.0))            # the body's left-right, in the bone
    arm.animation_data.action = act
    for f in range(1, N + 1):
        pb.rotation_quaternion = Quaternion(axis, math.radians(cape_angle(name, f, N)))
        pb.keyframe_insert("rotation_quaternion", frame=f, group=CAPE_BONE)


# ================================================================== springs
def spring_specs(arm):
    specs = []
    for name, parent, region, radius, cap, freq, zeta, along, gain in B.JIGGLE:
        if name in arm.data.bones:
            specs.append(dict(name=name, freq=freq, zeta=zeta, gain=gain, along=along))
    for chain, _, _ in B.HAIR_CLUSTERS:
        for li in range(B.HAIR_LINKS):
            bn = f"hair_{chain}_{li + 1}"
            if bn in arm.data.bones:
                fr, ze, ga = B.HAIR_SPRING[li]
                specs.append(dict(name=bn, freq=fr, zeta=ze, gain=ga, along=0.30,
                                  max_swing=0.50, squash=0.0))
    return specs


def bake_springs(arm, specs, sc, act, N, loops):
    """B.bake_springs for one action: loops run twice (the second pass is kept),
    one-shots start from rest by holding their first frame for a second."""
    arm.animation_data.action = act
    dt = 1.0 / FPS
    SUB = 8
    h = dt / SUB

    def depth(name):
        d, b = 0, arm.data.bones[name]
        while b.parent:
            d += 1
            b = b.parent
        return d

    warm = list(range(1, N + 1)) if loops else [1] * FPS
    for s in sorted(specs, key=lambda s: depth(s["name"])):
        name = s["name"]
        pb = arm.pose.bones[name]
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
        L = arm.data.bones[name].length
        w0 = 2 * math.pi * s["freq"]
        k = w0 * w0
        c = 2 * s["zeta"] * w0
        maxd = s.get("max_swing", B.MAX_SWING) * L
        squash = s.get("squash", B.MAX_SQUASH)
        st = None
        out = []
        for rep, seq in ((0, warm), (1, list(range(1, N + 1)))):
            for f in seq:
                sc.frame_set(f)
                M = pb.matrix.copy()
                target = M @ Vector((0, L, 0))
                if st is None:
                    st = {"x": target.copy(), "v": Vector((0, 0, 0))}
                for _ in range(SUB):
                    acc = (target - st["x"]) * k - st["v"] * c
                    st["v"] += acc * h
                    st["x"] += st["v"] * h
                if rep == 0:
                    continue
                d = (st["x"] - target) * s["gain"]
                if d.length > maxd:
                    d = d.normalized() * maxd
                d_local = M.to_3x3().inverted() @ d
                d_local.y *= s["along"]
                tail_rest = Vector((0, L, 0))
                q = tail_rest.rotation_difference(tail_rest + d_local)
                stretch = 1.0
                if squash > 0:
                    stretch = min(max(1.0 + (d_local.y / L) * 0.6, 1 - squash), 1 + squash)
                out.append((f, q, stretch))
        for f, q, stretch in out:
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f, group=name)
            if squash > 0:
                inv = 1.0 / math.sqrt(stretch)
                pb.scale = (inv, stretch, inv)
                pb.keyframe_insert("scale", frame=f, group=name)
    names = {s["name"] for s in specs}
    for fc in B.iter_fcurves(act):
        if '"' in fc.data_path and fc.data_path.split('"')[1] in names:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
    log(f"springs baked on {len(specs)} bones ({'looping' if loops else 'from rest'})")


def close_loop(act, N):
    """A looping action gets a key at N+1 equal to frame 1, so an NLA strip
    running 1..N+1 repeats with a period of exactly N frames (the cloth bake
    plays several cycles back to back); the sprites use frames 1..N."""
    for fc in B.iter_fcurves(act):
        v = fc.evaluate(1)
        fc.keyframe_points.insert(N + 1, v, options={'FAST'})
        fc.keyframe_points[-1].interpolation = 'LINEAR'
        fc.update()
    act.use_frame_range = True
    act.frame_start, act.frame_end = 1, N + 1
    act.use_cyclic = True


# ================================================================== checks
def check_action(arm, sc, act, name, N):
    """Planted feet: height above the ground and slide per frame against the
    game's ground speed. Extents: nothing past the sprite frame."""
    arm.animation_data.action = act
    W = arm.matrix_world
    v = (GAME_SPEED.get(name) or ST.STATE.get(name, {}).get("speed", 0.0)) / METRES_PER_UNIT
    ref = REF
    prev = {}
    worst_slide = 0.0
    lows = []
    for f in range(1, N + 1):
        sc.frame_set(f)
        for k, side, _ in SIDES:
            M = W @ arm.pose.bones[bname(k, "Foot")].matrix
            pads = [M @ p for p in ref.pads[k]]
            lows.append(min(p.z for p in pads))
            for i, p in enumerate(pads):
                q = prev.get((k, i))
                if q is not None and p.z < 0.004 and q.z < 0.004:
                    # a pad on the ground moves backwards at the ground speed
                    err = ((p - q) - Vector((0, v / FPS, 0))).length
                    worst_slide = max(worst_slide, err)
                prev[(k, i)] = p
    log(f"CHECK {name}: soles z {min(lows) * 1000:+.1f}..{max(lows) * 1000:+.1f} mm, "
        f"worst planted-pad slide against the ground {worst_slide * 1000:.2f} mm/frame")


# ================================================================== NLA
def build_timeline(arm, sc, acts):
    ad = arm.animation_data
    ad.action = None
    for t in list(ad.nla_tracks):
        if t.name == NLA_TRACK:
            ad.nla_tracks.remove(t)
        else:
            t.mute = True               # the face demo tracks stay in the file, muted
    tr = ad.nla_tracks.new()
    tr.name = NLA_TRACK
    for name, frames, loops, start in STATES:
        act = acts.get(name) or bpy.data.actions.get(f"Sprite_{name.capitalize()}")
        if act is None:
            continue
        st = tr.strips.new(f"Sprite_{name.capitalize()}", start, act)
        st.action_frame_start = 1
        st.action_frame_end = frames + (1 if loops else 0)
        st.extrapolation = 'NOTHING' if name != "idle" else 'HOLD_FORWARD'
        st.blend_type = 'REPLACE'
    sc.frame_start = 1
    sc.frame_end = max(s[3] + s[1] - 1 for s in STATES)
    sc.render.fps = FPS
    log(f"NLA track {NLA_TRACK}: {', '.join(f'{s[0]}@{s[3]}' for s in STATES)}; "
        f"scene {sc.frame_start}..{sc.frame_end} at {FPS} fps")


# ================================================================== main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = None
    out = None
    for a in argv:
        if a.startswith("states="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    sc = bpy.context.scene
    sc.render.fps = FPS
    arm = bpy.data.objects[ARM_NAME]
    mesh = bpy.data.objects[MESH_NAME]
    if arm.animation_data is None:
        arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    for a in bpy.data.actions:
        a.use_fake_user = True

    # nothing but the armature needs evaluating while the springs bake
    hidden = []
    for ob in bpy.data.objects:
        if ob is not arm and not ob.hide_viewport:
            ob.hide_viewport = True
            hidden.append(ob)

    global REF
    sk = Skel(arm)
    ref = REF = Reference(sk, mesh)
    sk._ref_pose = ref.pose
    global HANDS
    hands = HANDS = solve_hand_frames(sk, ref, hand_setup(sk))
    feet = {k: Foot(ref, k) for k, _, _ in SIDES}
    specs = spring_specs(arm)

    acts = {}
    for name, N, loops, start in STATES:
        if only and name not in only or name not in AUTHORED_HERE:
            continue
        if name == "idle":
            frames = author_idle(sk, ref, hands, feet)
        elif name in GAITS:
            frames = author_locomotion(sk, ref, hands, feet, name)
        elif name == "jump":
            frames = author_jump(sk, ref)
        elif name == "attack":
            frames, tips = author_attack(sk, ref, hands, feet)
            log("attack blade tips: " + " ".join(
                f"({t.x:+.2f},{t.y:+.2f},{t.z:.2f})" for t in tips[::3]))
        overs = [max(o.values()) for _, _, o in frames if o]
        if overs:
            log(f"{name}: worst out-of-reach {max(overs) * 1000:.1f} mm")
        act = write_keys(arm, sk, frames, f"Sprite_{name.capitalize()}")
        face_keys(arm, act, name, N)
        cape_keys(arm, act, name, N)
        bake_springs(arm, specs, sc, act, N, loops)
        if loops:
            close_loop(act, N)
        check_action(arm, sc, act, name, N)
        acts[name] = act

    build_timeline(arm, sc, acts)
    for ob in hidden:
        ob.hide_viewport = False
    sc.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
