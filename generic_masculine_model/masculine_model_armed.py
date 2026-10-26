"""
The second version of every game-sprite state with something in the hands
(masculine_model_states.REDONE: the sword and shield's - the first six among
them - and the battle axe's, the bow's and the crossbow's, all but the bow's
and the crossbow's parries), re-authored to move the way people who are good
with these weapons move. The first versions are kept in the file as
Sprite_<State>_v1 (masculine_model_keep_v1.py) for A/B comparisons.

What the references say, and what it means here
-------------------------------------------------
Sword and round shield (Viking-age reconstructions and experimental
archaeology with round shields; HEMA cutting mechanics):
  * the shield is used actively, held out in front and turned to meet the
    blow, not hugged to the chest; the sword waits behind or beside it;
  * a cut is the whole body: the hips start it, the shoulders and arm follow,
    the sword arrives last - and it lands as the stepping foot lands ("move the
    sword first, the foot catches up");
  * the blade travels in arcs, the wrist cocked at the top and the blade in
    line with the arm at the moment of the hit.
Two-handed axe (wood-chopping and two-handed axe technique):
  * one hand at the butt, the other higher up the haft; the axe swings from
    over the dominant shoulder, the hands draw down and the body drops into the
    blow, knees bending; the off hand brakes it so the weapon stays in front;
  * carried at the port, diagonally across the body, the head above the
    shoulder - never hugged against the face.
Bow (the archery shot cycle - stance, set-up, draw, anchor, aim, release,
follow-through; and the English "lay the body in the bow"):
  * side-on to the target, feet shoulder-width; the head turned to the target
    and upright, the bow shoulder down, the bow arm straight with the elbow
    turned out of the string's way;
  * the string is drawn with the back - the drawing elbow swings back and up
    into line behind the arrow - to an anchor at the corner of the jaw;
  * at the release the drawing hand slides straight back along the jaw and
    neck, the bow arm stays up, and the archer holds the follow-through before
    lowering the bow.
Crossbow (crossbow shooting positions; the low ready of a long gun):
  * carried at the low ready - stock along the forearm, the bow end pointing
    down in front - so it comes up to the shoulder in one movement;
  * aimed bladed to the target, the butt in the shoulder, the cheek down on the
    stock, the support elbow under it; a short kick, held, then lowered.
Walking, running and jumping with a weapon:
  * the free arm swings, the arms that hold something carry it close and let
    it ride - it bounces a little late with the steps;
  * a run keeps a long weapon still across the body (the port), a sword's
    point low and behind, a shield tucked in.

How it is built (on masculine_model_moves's machinery, the same rig, foot model
and leg IK, springs, face and cloth):
  * keyed channels between keys are monotone cubics (no overshoot, so a held
    pose holds and a strike accelerates into its key);
  * a strike is an arc: the hands go round a pivot (the shoulders) in a swing
    plane, the weapon cocked back behind the arms and coming into line at the
    hit (Swing);
  * the arms that hold something are IK'd with a natural elbow: of all the
    elbow positions that reach, the one that least twists and bends the wrist
    and keeps the elbow down and out (NaturalArms); the collar bone lifts as an
    arm goes up;
  * the feet step, pivot on the ball and push off; the head keeps looking where
    the character is going (look).

Usage (on the working file, after masculine_model_keep_v1.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_armed.py -- [out.blend] [states=axe_idle,axe_walk]
"""

import bpy
import bisect
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_moves as MV              # noqa: E402
import masculine_model_states as ST             # noqa: E402

D = math.radians
two = 2 * math.pi
FWD, UP = SA.FWD, SA.UP
SIDES = SA.SIDES
HIPS = SA.HIPS
rot = SA.rot
smooth = SA.smooth
U = 1.0 / SA.METRES_PER_UNIT          # model units per metre


def log(*a):
    print("[armed]", *a, flush=True)


def m(x):
    """metres -> model units"""
    return x * U


def vlerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def vadd(*vs):
    return tuple(sum(c) for c in zip(*vs))


# ================================================================== interpolation
def _pchip_slopes(xs, ys):
    """Fritsch-Carlson slopes: monotone between keys, flat at a turning point
    and at both ends."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] if h[i] else 0.0 for i in range(n - 1)]
    ms = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            ms[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            ms[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    return ms


def _hermite(x0, x1, y0, y1, m0, m1, x):
    hh = x1 - x0
    t = (x - x0) / hh if hh else 0.0
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * hh * m0
            + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * hh * m1)


def pchip(keys, x, period=None):
    """Monotone cubic through (x, y) keys; `period` for looping keys."""
    xs = [k[0] for k in keys]
    ys = [k[1] for k in keys]
    if period:
        x = x % period
        xs = [a - period for a in xs] + xs + [a + period for a in xs]
        ys = ys * 3
    if len(xs) == 1:
        return ys[0]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    ms = _pchip_slopes(xs, ys)
    i = bisect.bisect_right(xs, x) - 1
    i = min(max(i, 0), len(xs) - 2)
    return _hermite(xs[i], xs[i + 1], ys[i], ys[i + 1], ms[i], ms[i + 1], x)


class Track:
    """Keyed channels (0-based frames, may be fractional): numbers and tuples
    of numbers are monotone cubics between keys - round the loop for a looping
    state; anything else (a frame name) steps."""

    def __init__(self, N, loops, **channels):
        self.N, self.loops = N, loops
        self.ch = {}
        for name, keys in channels.items():
            self.set(name, keys)

    def set(self, name, keys):
        if not isinstance(keys, list):
            keys = [(0, keys)]
        self.ch[name] = sorted(keys, key=lambda k: k[0])

    def __call__(self, name, f, default=None):
        keys = self.ch.get(name)
        if keys is None:
            return default
        v0 = keys[0][1]
        if len(keys) == 1:
            return v0
        per = self.N if self.loops else None
        if isinstance(v0, (int, float)):
            return pchip([(k[0], float(k[1])) for k in keys], f, per)
        if isinstance(v0, (tuple, list)):
            return tuple(pchip([(k[0], k[1][c]) for k in keys], f, per) for c in range(len(v0)))
        # step
        ff = f % self.N if self.loops else f
        out = v0
        for k in keys:
            if k[0] <= ff:
                out = k[1]
        return out

    def all(self, f):
        return {name: self(name, f) for name in self.ch}


def held(v, *frames):
    return [(f, v) for f in frames]


# ================================================================== the swing
def swing_dir(theta, tilt=0.0, yaw=0.0, pitch=0.0):
    """A direction in the reference body frame (+X the character's left, -Y
    forward, +Z up): theta degrees from straight up (0) through straight ahead
    (90) to straight down (180) in the body's middle plane; that plane rolled
    by `tilt` about the forward axis (+: its top towards the character's
    right, so a +45 plane is a diagonal cut from high right to low left, +90
    the level plane - theta 90 straight ahead, 180 to the left, 0 to the right),
    dipped by `pitch` about the left-right axis (+: its front down) and turned
    by `yaw` about the vertical (+: to the left)."""
    t = D(theta)
    v = Vector((0.0, -math.sin(t), math.cos(t)))
    return rot('Z', yaw) @ (rot('X', pitch) @ (rot('Y', -tilt) @ v))


class Swing:
    """A weapon on an arc: the hands' midpoint round `pivot` (chest frame) at
    radius r, at angle theta in the plane (tilt, yaw); the weapon's axis
    `cock` degrees behind the arms' direction (the wrists cocked: + lags the
    swing, 0 in line with the arms - the hit -, - ahead of them); its edge
    facing the way it travels (`lead` +1 as theta grows, -1 as it falls) and
    rolled `roll` degrees about the axis. The carrying hand sits `carry` along
    the axis from the midpoint. Returns w_grip, w_axis, w_face (chest frame)."""

    @staticmethod
    def channels(theta, cock, r, tilt=0.0, yaw=0.0, pivot=(0.0, 0.008, 0.037), carry=0.0,
                 lead=1.0, roll=0.0, lift=0.0, pitch=0.0, cone=None):
        if cone is not None:
            # a sweep round the body at `cone` degrees below level: theta 0 to
            # the right, 90 ahead, 180 to the left, 270 behind
            def cdir(t, e=cone):
                h = Vector((-math.cos(D(t)), -math.sin(D(t)), 0.0))
                return (h * math.cos(D(e)) + Vector((0, 0, -math.sin(D(e))))).normalized()
            arm = cdir(theta)
            axis = cdir(theta - cock)
            face = Vector((math.sin(D(theta - cock)), -math.cos(D(theta - cock)), 0.0)) * (1.0 if lead >= 0 else -1.0)
            face = (face - axis * face.dot(axis)).normalized()
        else:
            arm = swing_dir(theta, tilt, yaw, pitch)
            axis = swing_dir(theta - cock, tilt, yaw, pitch)
            face = swing_dir(theta - cock + 90.0, tilt, yaw, pitch) * (1.0 if lead >= 0 else -1.0)
        if roll:
            face = Matrix.Rotation(D(roll), 3, axis) @ face
        mid = Vector(pivot) + arm * r + Vector((0.0, 0.0, lift))
        grip = mid + axis * carry
        return tuple(grip), tuple(axis), tuple(face)


def apply_swing(P):
    """If P keys a swing (sw_theta ...), turn it into the weapon channels."""
    if "sw_theta" not in P:
        return
    g, a, fc = Swing.channels(P["sw_theta"], P.get("sw_cock", 0.0), P.get("sw_r", m(0.40)),
                              P.get("sw_tilt", 0.0), P.get("sw_yaw", 0.0),
                              P.get("sw_pivot", (0.0, 0.008, 0.037)), P.get("sw_carry", 0.0),
                              P.get("sw_lead", 1.0), P.get("sw_roll", 0.0), P.get("sw_lift", 0.0),
                              P.get("sw_pitch", 0.0), P.get("sw_cone"))
    P["w_frame"] = P.get("sw_frame", "chest_level")
    P["w_grip"], P["w_axis"], P["w_face"] = g, a, fc


def mix_weapon(P, a, b, t):
    """Blend two weapon placements (dicts of w_grip, w_axis, w_face) into P."""
    for k in ("w_grip", "w_axis", "w_face"):
        va, vb = Vector(a[k]), Vector(b[k])
        v = va.lerp(vb, t)
        if k != "w_grip":
            if v.length < 1e-4:
                v = vb
            v.normalize()
        P[k] = tuple(v)


# ================================================================== natural arms
class NaturalArms:
    """Arm IK with a natural elbow. For a hand that must hold a grip (centre,
    axis, knuckles), every elbow position on the circle that reaches it is
    tried; the one kept least twists the forearm (pronation / supination, a
    T-pose's palm-down being neutral) and bends the wrist, keeps the elbow down
    and out from the body, stays near the keyed pole and near the last frame's
    choice. The collar bone lifts with the arm (raised overhead the shoulder
    comes up) and rolls forward as the hand reaches across."""

    LIM_TWIST = 75.0
    LIM_SWING = 60.0

    def __init__(self, ctx):
        self.ctx = ctx
        self.prev = {}
        self.stats = {}

    def reset(self):
        self.prev = {}

    def _sol(self, pose, key, wrist, R_hd, pole):
        sk = self.ctx.sk
        side = "Left" if key == "l" else "Right"
        up, lo, hd = (f"mixamorig:{side}{p}" for p in ("Arm", "ForeArm", "Hand"))
        S = sk.wpos(pose, up)
        L1 = (sk.wpos(pose, lo) - S).length
        L2 = (sk.wpos(pose, hd) - sk.wpos(pose, lo)).length
        d = wrist - S
        dist = d.length
        u = d / max(dist, 1e-9)
        dist_c = min(max(dist, abs(L1 - L2) + 1e-4), 0.999 * (L1 + L2))
        ca = (L1 * L1 + dist_c * dist_c - L2 * L2) / (2 * L1 * dist_c)
        a = math.acos(min(max(ca, -1.0), 1.0))
        w = pole - u * pole.dot(u)
        if w.length < 1e-6:
            w = Vector((0, 0, -1)) - u * (-u.z)
        w.normalize()
        E = S + (u * math.cos(a) + w * math.sin(a)) * L1
        Wc = S + u * dist_c
        rp = sk._ref_pose
        R_up_ref, R_lo_ref = sk.wrot(rp, up), sk.wrot(rp, lo)
        d_up_ref = (sk.wpos(rp, lo) - sk.wpos(rp, up)).normalized()
        d_lo_ref = (sk.wpos(rp, hd) - sk.wpos(rp, lo)).normalized()
        d1 = (E - S).normalized()
        d2 = (Wc - E).normalized()
        fold = -w
        e1 = fold - d1 * fold.dot(d1)
        e2 = fold - d2 * fold.dot(d2)
        R_up = SA.align(d_up_ref, FWD, d1, e1) @ R_up_ref
        R_lo = SA.align(d_lo_ref, FWD, d2, e2) @ R_lo_ref
        # the hand against the forearm, against the T-pose's (neutral)
        R_hd_ref = sk.wrot(rp, hd)
        M = R_lo.transposed() @ R_hd
        M0 = R_lo_ref.transposed() @ R_hd_ref
        Dl = (M @ M0.transposed()).to_quaternion()
        ax = (R_lo_ref.transposed() @ d_lo_ref).normalized()
        tw = 2.0 * math.degrees(math.atan2(Vector(Dl[1:]).dot(ax), Dl[0]))
        tw = (tw + 180.0) % 360.0 - 180.0
        twist_q = Quaternion(ax, D(tw))
        swing_q = Dl @ twist_q.inverted()
        sw = math.degrees(swing_q.angle)
        sw = min(sw, 360.0 - sw)
        return dict(R_up=R_up, R_lo=R_lo, R_hd=R_hd, E=E, S=S, W=Wc, twist=tw, swing=sw,
                    over=dist - dist_c, w=w, u=u)

    def shoulder(self, pose, basis, key, wrist, body_R):
        """The collar bone for a hand going to `wrist`: up as the arm rises above
        level, forward as it reaches across or ahead."""
        sk = self.ctx.sk
        side = "Left" if key == "l" else "Right"
        sgn = 1.0 if key == "l" else -1.0
        S = sk.wpos(pose, f"mixamorig:{side}Arm")
        d = body_R.transposed() @ (wrist - S)
        if d.length < 1e-6:
            return
        d.normalize()
        elev = math.degrees(math.asin(max(-1.0, min(1.0, d.z))))
        lift = max(0.0, min(24.0, (elev - 15.0) * 0.32))
        across = max(0.0, -d.x * sgn)            # towards the other side
        ahead = max(0.0, -d.y)
        fwd = min(14.0, across * 12.0 + ahead * 5.0)
        n = f"mixamorig:{side}Shoulder"
        q = sk.ops_quat(n, [("Z", -lift * sgn), ("X", fwd)])
        basis[n] = SA.Skel.basis_matrix(q)
        sk.refresh_below(pose, basis, n)

    def place(self, pose, basis, key, G, A, K, pole_hint, body_R, roll_free=False, pole_weight=0.25,
              tag=None, k_pref=None, k_weight=1.5):
        """Put fist `key`'s grip centre on G (world), its grip axis along A and
        knuckles towards K; pole_hint the elbow's rough way (world). With
        roll_free the fist may take the grip from any side (a round haft): K
        is only where the search starts. Returns the miss (units)."""
        ctx = self.ctx
        sk = ctx.sk
        side = "Left" if key == "l" else "Right"
        up, lo, hd = (f"mixamorig:{side}{p}" for p in ("Arm", "ForeArm", "Hand"))
        A = A.normalized()
        K = (K - A * K.dot(A))
        K = K.normalized() if K.length > 1e-6 else (Vector((0, 0, 1)) - A * A.z).normalized()
        rp = sk._ref_pose
        R_hd_ref = sk.wrot(rp, hd)
        Rrest = sk.rest[hd].to_3x3().normalized()
        grip_ref = (R_hd_ref @ Rrest.inverted() @ ctx.hands[key]["blade"]).normalized()
        knuck_ref = (R_hd_ref @ Rrest.inverted() @ ctx.hands[key]["hdir"]).normalized()

        def hand_rot(Kx):
            return SA.align(grip_ref, knuck_ref, A, Kx) @ R_hd_ref

        R_hd = hand_rot(K)
        wrist0 = G - (R_hd @ ctx.grips[key]) * ctx.scale
        self.shoulder(pose, basis, key, wrist0, body_R)
        sgn = 1.0 if key == "l" else -1.0
        S = sk.wpos(pose, up)
        pref = body_R @ Vector((sgn * 0.45, 0.2, -0.87)).normalized()
        prev = self.prev.get(key)
        prevK = self.prev.get(key + "K")

        def evaluate(Kx, phis):
            Rh = hand_rot(Kx)
            wrist = G - (Rh @ ctx.grips[key]) * ctx.scale
            u = (wrist - S).normalized()
            hint = pole_hint - u * pole_hint.dot(u)
            if hint.length < 1e-6:
                hint = Vector((0, 0, -1)) - u * (-u.z)
            hint.normalize()
            best = None
            for phi in phis:
                pole = Matrix.Rotation(D(phi), 3, u) @ hint
                s = self._sol(pose, key, wrist, Rh, pole)
                e = (s["E"] - (s["S"] + s["W"]) * 0.5)
                e = e.normalized() if e.length > 1e-6 else pole
                cost = ((s["twist"] / self.LIM_TWIST) ** 2 + (s["swing"] / self.LIM_SWING) ** 2
                        + 4.0 * (max(0.0, abs(s["twist"]) - 85.0) / 30.0) ** 2
                        + 4.0 * (max(0.0, s["swing"] - 70.0) / 30.0) ** 2
                        + 1.2 * (1.0 - e.dot(pref)) + pole_weight * (phi / 90.0) ** 2)
                if prev is not None:
                    cost += 0.8 * ((1.0 - e.dot(prev)) * 4.0) ** 2
                if roll_free and prevK is not None:
                    cost += 0.5 * ((1.0 - Kx.dot(prevK)) * 3.0) ** 2
                if k_pref is not None:
                    cost += k_weight * (1.0 - Kx.dot(k_pref))
                if best is None or cost < best[0]:
                    best = (cost, phi, s, e, Rh, Kx)
            return best

        coarse = [i * 15.0 for i in range(-10, 11)]
        if roll_free:
            cands = []
            for j in range(12):
                Kx = Matrix.Rotation(D(j * 30.0), 3, A) @ K
                cands.append(evaluate(Kx, coarse))
            b = min(cands, key=lambda c: c[0])
            for j in (-15.0, -7.5, 7.5, 15.0):
                Kx = Matrix.Rotation(D(j), 3, A) @ b[5]
                c = evaluate(Kx, [b[1] + i * 5.0 for i in range(-3, 4)])
                if c[0] < b[0]:
                    b = c
        else:
            b = evaluate(K, coarse)
        b2 = evaluate(b[5], [b[1] + i * 2.5 for i in range(-5, 6)])
        if b2[0] <= b[0]:
            b = b2
        cost, phi, s, e, R_hd, Kx = b
        self.prev[key] = e
        self.prev[key + "K"] = Kx
        basis[up] = SA.Skel.basis_matrix(sk.rot_basis(up, pose, s["R_up"]))
        sk.refresh(pose, basis, [up])
        basis[lo] = SA.Skel.basis_matrix(sk.rot_basis(lo, pose, s["R_lo"]))
        sk.refresh(pose, basis, [lo])
        basis[hd] = SA.Skel.basis_matrix(sk.rot_basis(hd, pose, R_hd))
        sk.refresh_below(pose, basis, up)
        st = self.stats.setdefault(tag or key, [0.0, 0.0])
        st[0] = max(st[0], abs(s["twist"]))
        st[1] = max(st[1], s["swing"])
        c, _, _ = MV.grip_world(ctx, pose, key)
        return (c - G).length


# ================================================================== the axe's own bone
# The axe was skinned to the right fist 36 cm up its haft. A two-handed axe is
# held with the left hand at the knob - it never leaves it - and the right hand
# up near the head, sliding down to meet the left in the swing; so the axe now
# rides a bone of its own, axe_haft (head at the butt, along the haft, its Z
# towards the edge), keyed by every axe state: the axe sits in the left fist
# and the right fist is put wherever on the haft the state wants it. The first
# versions (Sprite_Axe_*_v1) get the bone keyed where the right fist carried it,
# so they look as they did.
AXE_BONE = "axe_haft"
AXE_OBJECT = "BattleAxe"
KNOB = m(0.045)              # the left fist's grip centre this far up from the butt
AXE_HAND = "mixamorig:RightHand"
# the crossbow likewise rides xbow_stock (its bolt with it), so the hands can
# take the stock where a shooter does: the butt in the shoulder pocket, the
# right hand on the wrist of the stock, the left under the fore-stock
XB_BONE = "xbow_stock"
XB_OBJECT = "Crossbow"
XB_PULL = m(0.25)            # the right fist on the wrist of the stock, this far from the butt
XB_FORE = m(0.35)            # the left hand under the fore-stock
# the crystal staff (masculine_model_staff.py) rides staff_shaft: head at the
# butt, along the shaft to the crystal; one fist (staff_hand, the right unless
# a state says otherwise) is put on it `grip` from the butt, the other hand
# `slide` further up (+) or down (-) the shaft
STAFF_BONE = "staff_shaft"
STAFF_OBJECT = "CrystalStaff"
STAFF_GRIP = m(1.00)         # the carrying fist this far up the shaft from the butt
STAFF_LENGTH = m(1.50)
# the one-handed weapons (masculine_model_one_handed.py) are skinned to the right
# fist, as the sword is: (length, the fist's grip centre up from the butt), metres
ONE_HANDED = {"wand": (0.30, 0.065), "mace": (0.63, 0.10), "dagger": (0.40, 0.07)}


def weapon_rest_frame(ctx, length_from_butt_to_grip, length):
    """A weapon carried by the right fist (masculine_model_weapons.py): its frame
    in armature rest space (bone units) - butt, axis (the fist's grip axis) and
    the fist's knuckle line made square to it."""
    import masculine_model_weapons as WP
    arm = ctx.arm
    Rr = arm.data.bones[AXE_HAND].matrix_local
    grip = Rr @ ctx.grips["r"]
    blade = ctx.hands["r"]["blade"].normalized()
    hdir = ctx.hands["r"]["hdir"]
    face = (hdir - blade * hdir.dot(blade)).normalized()
    butt = grip - blade * (length_from_butt_to_grip * WP.U_PER_M)
    return butt, blade, face, length * WP.U_PER_M


def axe_rest_frame(ctx):
    import masculine_model_weapons as WP
    return weapon_rest_frame(ctx, WP.AXE_GRIP, WP.AXE_LENGTH)


def xbow_rest_frame(ctx):
    """The crossbow's frame: butt, stock forward, its top (opposite the knuckles)."""
    import masculine_model_weapons as WP
    butt, blade, face, L = weapon_rest_frame(ctx, WP.XBOW_GRIP, WP.XBOW_LENGTH)
    return butt, blade, -face, L


def ensure_weapon_bone(ctx, bone, obj, rest_frame, children=()):
    """Give a weapon carried rigidly by the right fist a bone of its own (once):
    head at its butt, along its axis, Z to its face; the weapon's mesh moved
    onto it and `children` (bones riding it) parented to it."""
    arm = ctx.arm
    if bone in arm.data.bones:
        check_weapon_bone(arm, bone, obj, children)
        return False
    butt, axis, face, L = rest_frame(ctx)
    vl = bpy.context.view_layer
    prev = vl.objects.active
    hidden = arm.hide_viewport
    arm.hide_viewport = False
    arm.hide_set(False)
    vl.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.data.edit_bones.new(bone)
    eb.head = butt
    eb.tail = butt + axis * L
    eb.align_roll(face)
    eb.parent = None
    eb.use_deform = True
    for c in children:
        if c in arm.data.edit_bones:
            arm.data.edit_bones[c].parent = eb
            arm.data.edit_bones[c].use_connect = False
    bpy.ops.object.mode_set(mode='OBJECT')
    vl.objects.active = prev
    arm.hide_viewport = hidden
    arm.pose.bones[bone].rotation_mode = 'QUATERNION'
    ob = bpy.data.objects[obj]
    old = ob.vertex_groups.get(AXE_HAND)
    if old is not None:
        ob.vertex_groups.remove(old)
    g = ob.vertex_groups.new(name=bone)
    g.add(list(range(len(ob.data.vertices))), 1.0, 'REPLACE')
    ctx.sk = SA.Skel(arm)
    ctx.sk._ref_pose = ctx.ref.pose
    ctx.ref.sk = ctx.sk
    log(f"{obj} rides its own bone {bone} now (was {AXE_HAND})")
    return True


def check_weapon_bone(arm, bone, obj, children=()):
    """The weapon bone was made by an earlier run: make sure the weapon still
    rides it. Running the weapons script again (step 3) re-skins the weapon to
    the right fist and re-parents its children to it, and the bone made then
    cannot simply be made again - every action's keys are in its frame - so
    stop and say so rather than animate a bone that moves nothing."""
    ob = bpy.data.objects[obj]
    names = {g.name for g in ob.vertex_groups}
    wrong = []
    if bone not in names or AXE_HAND in names:
        wrong.append(f"{obj} is skinned to {sorted(names)}, not to {bone} alone")
    for c in children:
        b = arm.data.bones.get(c)
        if b is not None and (b.parent is None or b.parent.name != bone):
            wrong.append(f"{c} is parented to {b.parent.name if b.parent else None}, not {bone}")
    if wrong:
        raise RuntimeError(
            "the weapon bones of an earlier run no longer carry the weapons (" + "; ".join(wrong) + "). "
            "Was the weapons script run again after this one? To undo that, restore the working file from "
            "before it; to keep the weapons as fitted now, take the working file from before this script "
            "(git history), run the weapons script on it and then this script")


def ensure_axe_haft(ctx):
    """The axe's and the crossbow's own bones (once), keyed into their first
    versions where the right fist held them."""
    ensure_weapon_bone(ctx, AXE_BONE, AXE_OBJECT, axe_rest_frame)
    ensure_weapon_bone(ctx, XB_BONE, XB_OBJECT, xbow_rest_frame, children=("xbow_bolt",))
    bake_weapon_v1(ctx, AXE_BONE, "axe")
    bake_weapon_v1(ctx, XB_BONE, "crossbow")


def bake_weapon_v1(ctx, bone_name, stance):
    arm = ctx.arm
    sc = bpy.context.scene
    ad = arm.animation_data
    keep = ad.action
    bone = arm.data.bones[bone_name]
    hand = arm.data.bones[AXE_HAND]
    rel = hand.matrix_local.inverted() @ bone.matrix_local
    pb = arm.pose.bones[bone_name]
    done = []
    for row in ST.TABLE:
        name = row[0]
        if ST.STATE[name]["stance"] != stance:
            continue
        act = bpy.data.actions.get(f"Sprite_{name.capitalize()}_v1")
        if act is None and name not in ST.REDONE:
            act = bpy.data.actions.get(f"Sprite_{name.capitalize()}")      # kept as it was (the parries)
        if act is None or any(bone_name in fc.data_path for fc in SA.B.iter_fcurves(act)):
            continue
        ad.action = act
        N = ST.frames(name) + (1 if ST.STATE[name]["loops"] else 0)
        mats = []
        for f in range(1, N + 1):
            sc.frame_set(f)
            mats.append(arm.pose.bones[AXE_HAND].matrix @ rel)
        for f, M in enumerate(mats, 1):
            B = bone.matrix_local.inverted() @ M
            pb.location = B.translation
            pb.rotation_quaternion = B.to_quaternion()
            pb.keyframe_insert("location", frame=f, group=bone_name)
            pb.keyframe_insert("rotation_quaternion", frame=f, group=bone_name)
        done.append(act.name)
    ad.action = keep
    if done:
        log(f"{bone_name} keyed where the right fist held it in: {', '.join(done)}")


def axe_bone_basis(ctx, butt_w, axis_w, face_w, bone=AXE_BONE):
    """A weapon bone's basis for the weapon's butt at butt_w, its axis along
    axis_w and its face towards face_w (world)."""
    sk = ctx.sk
    Wi = sk.Wi
    Qi = sk.Qi
    y = (Qi @ axis_w).normalized()
    z = Qi @ face_w
    z = (z - y * z.dot(y)).normalized()
    x = y.cross(z)
    R = Matrix((x, y, z)).transposed()
    M = Matrix.Translation(Wi @ butt_w) @ R.to_4x4()
    return sk.rest[bone].inverted() @ M


# ================================================================== the shield
SHIELD_FOREARM = "mixamorig:LeftForeArm"


def shield_local(ctx):
    """The shield's outward face and centre in the left forearm's own frame."""
    if getattr(ctx, "_shield", None) is None:
        arm = ctx.arm
        ob = bpy.data.objects["RoundShield"]
        Mo = arm.matrix_world.inverted() @ ob.matrix_world
        P = np.array([tuple(Mo @ v.co) for v in ob.data.vertices])
        c = P.mean(0)
        _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
        Ri = arm.data.bones[SHIELD_FOREARM].matrix_local.inverted()
        cl = Ri @ Vector(c)
        n = (Ri.to_3x3() @ Vector(Vt[2])).normalized()
        # outward: away from the bone
        off = cl - Vector((0.0, cl.y, 0.0))
        if n.dot(off) < 0:
            n = -n
        ctx._shield = (n, cl)
    return ctx._shield


# ================================================================== a pose
def body_frame(ctx, pose):
    """The hips on the ground, turned with them: (origin, rotation). (The
    turn of masculine_model_moves's Ctx.body_frame is the wrong way round; its
    first-version states were tuned on it, so it is left as it is there.)"""
    sk = ctx.sk
    R = sk.wrot(pose, HIPS) @ ctx.ref.hips_rot.inverted()
    f = R @ FWD
    yaw = math.degrees(math.atan2(-f.x, -f.y))
    o = sk.wpos(pose, HIPS)
    return Vector((o.x, o.y, 0.0)), rot('Z', -yaw)


class Poser:
    """Builds frames: the body from keyed channels (masculine_model_moves's
    pose_frame: hips, spine, head, FK arms, the feet and leg IK), then what is
    in the hands, by stance:

      sword     w_grip/w_axis/w_face: the sword fist's grip, blade and edge (in
                w_frame); sh_hand, sh_face: the left fist and the way the shield
                faces (in sh_frame) - the shield is on the forearm, so the elbow
                goes where the shield faces that way
      axe       w_grip: the left fist at the knob, w_axis the haft towards the
                head, w_face the edge; slide: the right fist this far up the haft
                from the left (units); hand2 0..1 how much the right holds on
      bow       w_grip/w_axis/w_face: the bow fist, the limbs (up) and the bow's
                back (where it shoots); nock 0..1 the right hand on the string,
                draw 0..1 of the full draw, anchor (head frame) where it comes to;
                rh_grip... the right hand somewhere else (IK), hand2 its weight
      crossbow  w_grip/w_axis/w_face: the right fist at the wrist of the stock,
                the stock forward, its top; fore: the left hand this far along
                the stock (units); hand2 its weight
      staff     see Poser.staff
      wand, mace, dagger (ONE_HANDED)  w_grip/w_axis/w_face: the right fist's
                grip, the weapon from the butt to its head or point, the way its
                edge faces; edge how much the fist keeps it that way (else the
                least bent wrist); slide, hand2: the left hand on the haft
    Frames: body, chest, head, hips, shoulder_l, shoulder_r (masculine_model_moves.frame_of).
    look 0..1: the head turned back to look where the body faces."""

    def __init__(self, ctx, stance):
        self.ctx = ctx
        self.stance = stance
        self.arms = NaturalArms(ctx)
        self.worst = {}

    def frame(self, P):
        P = dict(P)
        apply_swing(P)
        look = P.get("look", 0.0)
        if look:
            h = P.get("hips", (0, 0, 0, 0, 0, 0))
            sp = P.get("spine", (0, 0, 0))
            yaw = (h[3] + sp[1]) * look
            pit = (h[5] + sp[0]) * P.get("look_pitch", 0.6)
            nk = P.get("neck", (0, 0, 0))
            hd = P.get("head", (0, 0, 0))
            P["neck"] = (nk[0] - pit * 0.4, nk[1] - yaw * 0.45, nk[2])
            P["head"] = (hd[0] - pit * 0.6, hd[1] - yaw * 0.55, hd[2])
        box = {}

        def hands(pose, basis):
            box.update(self.hands(pose, basis, P))
        basis, contacts, over = pose_frame(self.ctx, P, hands)
        for k, v in box.get("miss", {}).items():
            if box.get("weight", {}).get(k, 1.0) > 0.99:
                self.worst[k] = max(self.worst.get(k, 0.0), v)
        return (basis, contacts, over), box

    # ---- by stance
    def hands(self, pose, basis, P):
        st = self.stance
        out = {"miss": {}, "weight": {}}
        if st == "sword":
            self.sword(pose, basis, P, out)
        elif st == "axe":
            self.axe(pose, basis, P, out)
        elif st == "bow":
            self.bow(pose, basis, P, out)
        elif st == "crossbow":
            self.crossbow(pose, basis, P, out)
        elif st == "staff":
            self.staff(pose, basis, P, out)
        elif st in ONE_HANDED:
            self.one_hand(pose, basis, P, out)
        return out

    def _frame(self, pose, which):
        """masculine_model_moves.frame_of's frames, and chest_level: at the chest,
        turned with it but kept upright (a weapon's arc stays in front of the
        body however far it leans into the blow)."""
        if which == "chest_level":
            o, R = MV.frame_of(self.ctx, pose, "chest")
            f = R @ FWD
            yaw = math.degrees(math.atan2(-f.x, -f.y))
            return o, rot('Z', -yaw)
        if which == "level":
            return Vector((self.ctx.ref.centre.x, self.ctx.ref.centre.y, 0.0)), Matrix.Identity(3)
        if which in ("shoulder_l_level", "shoulder_r_level"):
            side = "Left" if which[9] == "l" else "Right"
            return self.ctx.sk.wpos(pose, f"mixamorig:{side}Arm"), Matrix.Identity(3)
        if which == "body":
            return body_frame(self.ctx, pose)
        if which in ("shoulder_l", "shoulder_r"):
            side = "Left" if which.endswith("l") else "Right"
            return self.ctx.sk.wpos(pose, f"mixamorig:{side}Arm"), body_frame(self.ctx, pose)[1]
        return MV.frame_of(self.ctx, pose, which)

    def _body_R(self, pose):
        return body_frame(self.ctx, pose)[1]

    def weapon_world(self, pose, P):
        """The weapon's grip, axis and face in the world from w_* (in w_frame),
        blended towards w2_* (in w2_frame) by w2_mix."""
        o, R = self._frame(pose, P.get("w_frame", "chest"))
        G = o + R @ Vector(P["w_grip"])
        A = (R @ Vector(P["w_axis"])).normalized()
        F = R @ Vector(P["w_face"])
        t = P.get("w2_mix", 0.0)
        if t > 0.0 and "w2_grip" in P:
            o2, R2 = self._frame(pose, P.get("w2_frame", "chest"))
            G2 = o2 + R2 @ Vector(P["w2_grip"])
            A2 = (R2 @ Vector(P["w2_axis"])).normalized()
            F2 = R2 @ Vector(P["w2_face"])
            t = smooth(t)
            G = G.lerp(G2, t)
            A = A.lerp(A2, t).normalized()
            F = F.lerp(F2, t)
        F = (F - A * F.dot(A)).normalized()
        return G, A, F, R

    def _pole(self, P, key, R, default):
        return R @ Vector(P.get(f"pole_{key}", default))

    def _blend_fk(self, pose, basis, key, before, w):
        """Mix arm `key`'s IK pose (in basis) back towards its FK pose `before` by 1-w."""
        if w >= 0.999:
            return
        side = "Left" if key == "l" else "Right"
        for part in ("Shoulder", "Arm", "ForeArm", "Hand"):
            n = f"mixamorig:{side}{part}"
            if n in before:
                qa, qb = before[n].to_quaternion(), basis[n].to_quaternion()
                basis[n] = SA.Skel.basis_matrix(qa.slerp(qb, smooth(max(0.0, w))))
        pose.update(self.ctx.sk.fk(basis))

    def _arm_copy(self, basis, key):
        side = "Left" if key == "l" else "Right"
        return {f"mixamorig:{side}{p}": basis[f"mixamorig:{side}{p}"].copy()
                for p in ("Shoulder", "Arm", "ForeArm", "Hand") if f"mixamorig:{side}{p}" in basis}

    def sword(self, pose, basis, P, out):
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        if "w_grip" in P:
            G, A, K, R = self.weapon_world(pose, P)
            before = self._arm_copy(basis, "r")
            out["miss"]["r"] = self.arms.place(pose, basis, "r", G, A, K,
                                               self._pole(P, "r", R, (-0.7, 0.4, -0.6)), bR)
            out["weight"]["r"] = P.get("w_weight", 1.0)
            self._blend_fk(pose, basis, "r", before, out["weight"]["r"])
        if "sh_hand" in P:
            o, R = self._frame(pose, P.get("sh_frame", "chest"))
            W = o + R @ Vector(P["sh_hand"])
            n = (R @ Vector(P["sh_face"])).normalized()
            self.shield_arm(pose, basis, W, n, P.get("sh_twist", 0.0))

    def shield_arm(self, pose, basis, W, n, twist=0.0):
        """The left arm so its fist is at W and the shield on its forearm faces n
        as nearly as the arm allows: of the elbow positions that reach W and a
        turn of the forearm on its own axis (pronation, up to 40 degrees), the
        one that turns the shield most towards n and keeps the elbow off the
        body; the fist rides in line with the forearm."""
        ctx, sk = self.ctx, self.ctx.sk
        n_loc, c_loc = shield_local(ctx)
        hd = "mixamorig:LeftHand"
        bR = self._body_R(pose)
        rp = sk._ref_pose
        M0 = sk.wrot(rp, "mixamorig:LeftForeArm").transposed() @ sk.wrot(rp, hd)
        self.arms.shoulder(pose, basis, "l", W, bR)
        S = sk.wpos(pose, "mixamorig:LeftArm")
        u = (W - S).normalized()
        base = Vector((0, 0, -1)) - u * (-u.z)
        base.normalize()
        pref = bR @ Vector((0.6, -0.1, -0.8)).normalized()
        inward = bR @ Vector((-1, 0, 0))
        prev = self.arms.prev.get("shield")
        best = None
        for i in range(-36, 36):
            phi = i * 5.0
            pole = Matrix.Rotation(D(phi), 3, u) @ base
            s = self.arms._sol(pose, "l", W, Matrix.Identity(3), pole)
            d2 = (s["W"] - s["E"]).normalized()
            e = (s["E"] - (s["S"] + s["W"]) * 0.5)
            e = e.normalized() if e.length > 1e-6 else pole
            body = 0.5 * (1.0 - e.dot(pref)) + 0.6 * max(0.0, e.dot(inward))
            if prev is not None:
                body += 0.6 * ((1.0 - e.dot(prev)) * 4.0) ** 2
            face0 = (s["R_lo"] @ n_loc).normalized()
            for tw in range(-40, 41, 5):
                face = Matrix.Rotation(D(tw), 3, d2) @ face0
                cost = -face.dot(n) * 2.0 + body + 0.35 * (tw / 40.0) ** 2
                if best is None or cost < best[0]:
                    best = (cost, s, tw, d2, e)
        _, s, tw, d2, e = best
        self.arms.prev["shield"] = e
        R_lo = Matrix.Rotation(D(tw), 3, d2) @ s["R_lo"]
        R_hd = R_lo @ M0
        if twist:
            R_hd = Matrix.Rotation(D(twist), 3, d2) @ R_hd
        for nme, R in (("mixamorig:LeftArm", s["R_up"]), ("mixamorig:LeftForeArm", R_lo)):
            basis[nme] = SA.Skel.basis_matrix(sk.rot_basis(nme, pose, R))
            sk.refresh(pose, basis, [nme])
        basis[hd] = SA.Skel.basis_matrix(sk.rot_basis(hd, pose, R_hd))
        sk.refresh_below(pose, basis, "mixamorig:LeftArm")
        self.shield_err = max(getattr(self, "shield_err", 0.0),
                              math.degrees(math.acos(max(-1.0, min(1.0, (R_lo @ n_loc).normalized().dot(n))))))

    def axe(self, pose, basis, P, out):
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        G, A, F, R = self.weapon_world(pose, P)
        # the left fist at the knob; its roll round the haft is the hand's own
        K = self._free_knuckles(pose, "l", G, A, bR)
        out["miss"]["l"] = self.arms.place(pose, basis, "l", G, A, K,
                                           self._pole(P, "l", R, (0.7, 0.4, -0.6)), bR, roll_free=True)
        c, _, _ = MV.grip_world(ctx, pose, "l")
        # the axe in the left fist as it is
        butt = c - A * KNOB
        head = butt + A * m(0.86)
        self.low = min(getattr(self, "low", 9.0), head.z)
        basis[AXE_BONE] = axe_bone_basis(ctx, butt, A, F)
        sk.refresh(pose, basis, [AXE_BONE])
        out["axe"] = basis[AXE_BONE].copy()
        w = P.get("hand2", 1.0)
        if w > 0.0:
            G2 = c + A * P.get("slide", m(0.30))
            K2 = self._free_knuckles(pose, "r", G2, A, bR)
            before = self._arm_copy(basis, "r")
            out["miss"]["r"] = self.arms.place(pose, basis, "r", G2, A, K2,
                                               self._pole(P, "r", R, (-0.7, 0.4, -0.6)), bR, roll_free=True)
            out["weight"]["r"] = w
            self._blend_fk(pose, basis, "r", before, w)

    def staff(self, pose, basis, P, out):
        """The crystal staff: w_grip is where the carrying fist (staff_hand,
        "r" by default) holds the shaft, `grip` (units) up from the butt;
        w_axis the shaft from the butt to the crystal; w_face the way the
        crystal's broad side faces. The other hand takes the shaft `slide`
        further along it (+ towards the crystal), hand2 its weight. A round
        shaft: either fist takes it from whichever side bends the wrist least."""
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        G, A, F, R = self.weapon_world(pose, P)
        key = P.get("staff_hand", "r")
        other = "l" if key == "r" else "r"
        pR = Matrix.Identity(3) if P.get("pole_frame") == "level" else R
        poles = {"l": (0.7, 0.4, -0.6), "r": (-0.7, 0.4, -0.6)}
        K = self._free_knuckles(pose, key, G, A, bR)
        out["miss"][key] = self.arms.place(pose, basis, key, G, A, K,
                                           self._pole(P, key, pR, poles[key]), bR, roll_free=True,
                                           pole_weight=P.get("polew_" + key, 0.25))
        c, _, _ = MV.grip_world(ctx, pose, key)
        butt = c - A * P.get("grip", STAFF_GRIP)
        top = butt + A * STAFF_LENGTH
        self.low = min(getattr(self, "low", 9.0), butt.z, top.z)
        self.high = max(getattr(self, "high", -9.0), top.z)
        basis[STAFF_BONE] = axe_bone_basis(ctx, butt, A, F, bone=STAFF_BONE)
        sk.refresh(pose, basis, [STAFF_BONE])
        out["staff"] = basis[STAFF_BONE].copy()
        w = P.get("hand2", 0.0)
        if w > 0.0:
            t = self._reachable(pose, other, c, A, P.get("slide", m(-0.35)),
                                -P.get("grip", STAFF_GRIP) + m(0.05),
                                STAFF_LENGTH - P.get("grip", STAFF_GRIP) - m(0.30))
            out["slide"] = t
            G2 = c + A * t
            K2 = self._free_knuckles(pose, other, G2, A, bR)
            before = self._arm_copy(basis, other)
            out["miss"][other] = self.arms.place(pose, basis, other, G2, A, K2,
                                                 self._pole(P, other, pR, poles[other]), bR, roll_free=True,
                                                 pole_weight=P.get("polew_" + other, 0.25))
            out["weight"][other] = w
            self._blend_fk(pose, basis, other, before, w)

    def one_hand(self, pose, basis, P, out):
        """A one-handed weapon skinned to the right fist (the wand, the mace, the
        dagger): w_grip is the fist's grip centre, w_axis the weapon from the
        butt to its head or point, w_face the way its edge faces. A round grip,
        so the fist takes it from whichever side bends the wrist least - but
        for an edge (edge > 0, its weight) it keeps the edge facing w_face or
        straight away from it (a double edge: whichever is nearer). The left
        hand takes the haft `slide` (units) further along it, + towards the
        head, hand2 its weight."""
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        G, A, F, R = self.weapon_world(pose, P)
        pR = Matrix.Identity(3) if P.get("pole_frame") == "level" else R
        K = self._free_knuckles(pose, "r", G, A, bR)
        e = P.get("edge", 0.0)
        kp = (F if F.dot(K) >= 0.0 else -F) if e > 0.0 else None
        out["miss"]["r"] = self.arms.place(pose, basis, "r", G, A, kp if kp is not None else K,
                                           self._pole(P, "r", pR, (-0.7, 0.4, -0.6)), bR, roll_free=True,
                                           pole_weight=P.get("polew_r", 0.25), k_pref=kp, k_weight=e)
        c, A1, _ = MV.grip_world(ctx, pose, "r")
        length, grip = ONE_HANDED[self.stance]
        butt, tip = c - A1 * m(grip), c + A1 * m(length - grip)
        self.tip_low = min(getattr(self, "tip_low", 9.0), butt.z, tip.z)
        self.tip_high = max(getattr(self, "tip_high", -9.0), tip.z)
        w = P.get("hand2", 0.0)
        if w > 0.0:
            G2 = c + A1 * P.get("slide", m(0.10))
            K2 = self._free_knuckles(pose, "l", G2, A1, bR)
            before = self._arm_copy(basis, "l")
            out["miss"]["l"] = self.arms.place(pose, basis, "l", G2, A1, K2,
                                               self._pole(P, "l", pR, (0.7, 0.4, -0.6)), bR, roll_free=True,
                                               pole_weight=P.get("polew_l", 0.25))
            out["weight"]["l"] = w
            self._blend_fk(pose, basis, "l", before, w)

    def _reachable(self, pose, key, c, A, want, lo, hi):
        """Where along a shaft (from c along A, between lo and hi) hand `key`
        takes it: at `want`, or - out of the arm's reach there - as near to it
        as the arm reaches (the hand slides along the shaft towards the
        shoulder rather than reaching past it)."""
        sk = self.ctx.sk
        side = "Left" if key == "l" else "Right"
        S = sk.wpos(pose, f"mixamorig:{side}Arm")
        L = ((sk.wpos(pose, f"mixamorig:{side}ForeArm") - S).length
             + (sk.wpos(pose, f"mixamorig:{side}Hand") - sk.wpos(pose, f"mixamorig:{side}ForeArm")).length
             + self.ctx.grips[key].length * self.ctx.scale * 0.8) * 0.90
        want = min(max(want, lo), hi)
        near = min(max((S - c).dot(A), lo), hi)
        for i in range(21):
            t = want + (near - want) * i / 20.0
            if (c + A * t - S).length <= L:
                return t
        return near

    def _free_knuckles(self, pose, key, G, A, bR):
        """For a round haft the fist can take it from any side: the knuckles the
        way the forearm carries on through the fist (the least bent wrist)."""
        side = "Left" if key == "l" else "Right"
        sh = self.ctx.sk.wpos(pose, f"mixamorig:{side}Arm")
        d = G - sh
        d = d - A * d.dot(A)
        if d.length < 1e-5:
            d = bR @ Vector((0, -1, 0))
            d = d - A * d.dot(A)
        return d.normalized()

    def bow(self, pose, basis, P, out):
        """The bow in the left fist. Aiming (aim > 0), the bow is set so that the
        arrow, nocked, lies level along the line from the anchor (a point by the
        mouth, in the head's frame) to the target ahead: the string then comes
        straight back to the anchor as it is drawn."""
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        G, A, F, R = self.weapon_world(pose, P)
        hn = "mixamorig:LeftHand"
        ho, hR = self._frame(pose, "head")
        anchor = ho + hR @ Vector(P.get("anchor", BOW_ANCHOR))
        pR = Matrix.Identity(3) if P.get("pole_frame") == "level" else bR
        pole_l = self._pole(P, "l", pR, (0.7, 0.1, -0.7))
        out["miss"]["l"] = self.arms.place(pose, basis, "l", G, A, F, pole_l, bR, pole_weight=P.get("polew_l", 0.25))
        aim = P.get("aim", 0.0)
        if aim > 0.0:
            for _ in range(2):
                M = sk.W @ pose[hn]
                nock0 = M @ ctx.weapons["bow_nock"]
                back = (M.to_3x3() @ ctx.weapons["bow_back"]).normalized()
                # move the bow so the arrow's line passes through the anchor
                d = anchor - nock0
                d = d - back * d.dot(back)
                G = G + d * aim
                out["miss"]["l"] = self.arms.place(pose, basis, "l", G, A, F, pole_l, bR,
                                                   pole_weight=P.get("polew_l", 0.25))
        slide = 0.0
        M = sk.W @ pose[hn]
        nock0 = M @ ctx.weapons["bow_nock"]
        back = (M.to_3x3() @ ctx.weapons["bow_back"]).normalized()
        G1, A1, _ = MV.grip_world(ctx, pose, "l")
        nk = P.get("nock", 0.0)
        before = self._arm_copy(basis, "r")
        pole_r = self._pole(P, "r", pR, (-0.35, 0.85, 0.35))
        if nk > 0.0:
            full = max(0.0, (anchor - nock0).dot(back))
            dw = P.get("draw", 0.0) * full
            slide = dw / ctx.scale
            nock = nock0 + back * dw
            Gr = nock + back * 0.010
            # the drawing hand: three fingers hooked on the string, the back of
            # the hand out, the knuckles along the string
            out["miss"]["r"] = self.arms.place(pose, basis, "r", Gr, A1, -back, pole_r, bR,
                                               pole_weight=P.get("polew_r", 1.5))
            out["weight"]["r"] = nk
            self._blend_fk(pose, basis, "r", before, nk)
        elif "rh_grip" in P and P.get("hand2", 0.0) > 0.0:
            if P.get("rh_frame") == "anchor":
                o2, R2 = anchor, Matrix.Identity(3)
            else:
                o2, R2 = self._frame(pose, P.get("rh_frame", "chest"))
            Gr = o2 + R2 @ Vector(P["rh_grip"])
            Ar = R2 @ Vector(P["rh_axis"])
            Kr = R2 @ Vector(P["rh_face"])
            out["miss"]["r"] = self.arms.place(pose, basis, "r", Gr, Ar, Kr, pole_r, bR,
                                               pole_weight=P.get("polew_r", 0.25))
            out["weight"]["r"] = P["hand2"]
            self._blend_fk(pose, basis, "r", before, P["hand2"])
        elif P.get("limb", 0.0) > 0.0:
            # the right hand on the upper limb (holding the bow across, to block)
            Gr = G1 + A1 * P.get("limb_at", m(0.30))
            Kr = self._free_knuckles(pose, "r", Gr, A1, bR)
            out["miss"]["r"] = self.arms.place(pose, basis, "r", Gr, A1, Kr, pole_r, bR, roll_free=True)
            out["weight"]["r"] = P["limb"]
            self._blend_fk(pose, basis, "r", before, P["limb"])
        out["slide"] = slide

    def crossbow(self, pose, basis, P, out):
        """The crossbow: w_grip is where the right fist holds the wrist of the
        stock (pull, units, from the butt), w_axis the stock forward, w_face its
        top; the bow rides its own bone set from the right fist as it lands;
        the left hand under the fore-stock (fore, units from the butt), palm up,
        fingers below the rail; hand2 its weight."""
        ctx, sk = self.ctx, self.ctx.sk
        bR = self._body_R(pose)
        G, A, F, R = self.weapon_world(pose, P)
        pR = Matrix.Identity(3) if P.get("pole_frame") == "level" else R
        out["miss"]["r"] = self.arms.place(pose, basis, "r", G, A, -F,
                                           self._pole(P, "r", pR, (-0.7, 0.4, -0.6)), bR,
                                           pole_weight=P.get("polew_r", 0.25))
        c, _, _ = MV.grip_world(ctx, pose, "r")
        pull = P.get("pull", XB_PULL)
        butt = c - A * pull
        basis[XB_BONE] = axe_bone_basis(ctx, butt, A, F, bone=XB_BONE)
        sk.refresh_below(pose, basis, XB_BONE)
        w = P.get("hand2", 1.0)
        if w > 0.0:
            G2 = butt + A * P.get("fore", XB_FORE) - F * m(0.035) + R @ Vector(P.get("fore_side", (0, 0, 0)))
            side = bR @ Vector((1, 0, 0))
            K2 = (-F * 0.8 + side * 0.4)
            K2 = (K2 - A * K2.dot(A)).normalized()
            before = self._arm_copy(basis, "l")
            out["miss"]["l"] = self.arms.place(pose, basis, "l", G2, A, K2,
                                               self._pole(P, "l", pR, (0.5, 0.2, -0.8)), bR,
                                               pole_weight=P.get("polew_l", 0.25), roll_free=True,
                                               k_pref=K2, k_weight=2.0)
            out["weight"]["l"] = w
            self._blend_fk(pose, basis, "l", before, w)
        out["xb"] = basis[XB_BONE].copy()


# ================================================================== the body
def pose_frame(ctx, P, arms_after=None):
    """masculine_model_moves.pose_frame, but `spin` (degrees the body turns about
    the hips) may leave the feet where they are on the ground: with
    feet_world (the spins) foot_l/foot_r are absolute - placed and turned in the
    standing frame, not turned with the body - and so is the hips' offset."""
    sk, ref, hands = ctx.sk, ctx.ref, ctx.hands
    basis = {}
    dx, dy, drop, yaw, roll, pitch = P.get("hips", (0, 0, 0, 0, 0, 0))
    spin = P.get("spin", 0.0)
    fw = P.get("feet_world", False)
    Rs = rot('Z', spin)
    off = Vector((dx, dy, 0.0)) if fw else Rs @ Vector((dx, dy, 0.0))
    pos = Vector((ref.hips_pos.x + off.x, ref.hips_pos.y + off.y, ref.stand_z - 0.002 - drop))
    SA.hips_basis(sk, ref, basis, pos, yaw=yaw + spin, roll=roll, pitch=pitch)
    sp = P.get("spine", (0, 0, 0))
    ops = SA.spine_ops(pitch=(sp[0] * 0.3, sp[0] * 0.35, sp[0] * 0.35),
                       yaw=(sp[1] * 0.3, sp[1] * 0.35, sp[1] * 0.35),
                       roll=(sp[2] * 0.3, sp[2] * 0.35, sp[2] * 0.35),
                       neck=tuple(P.get("neck", (0, 0, 0))), head=tuple(P.get("head", (0, 0, 0))))
    for key, side, sgn in SIDES:
        a = P.get(f"arm_{key}", (2.5, 13.0, SA.IDLE_ADDUCT, 0.0, 0.0))
        w = P.get(f"wrist_{key}", (0.0, 0.0, 0.0))
        fist = P.get(f"fist_{key}", 1.0) * SA.FIST[key]
        h = hands[key]
        saved = (h["flex"], h["deviate"], h["pronate"])
        h["flex"], h["deviate"], h["pronate"] = saved[0] + w[0], saved[1] + w[1], saved[2] + w[2]
        ops.update(SA.arm_ops(sk, hands, key, a[0], a[1], a[2], fist, lift=a[3], fwd=a[4]))
        h["flex"], h["deviate"], h["pronate"] = saved
    SA.apply_ops(sk, basis, ops)
    pose = sk.fk(basis)
    contacts, over = {}, {}
    for key, side, sgn in SIDES:
        x, y0, psi = SA.IDLE_FEET[key]
        fdx, fdy, turn, fpitch, lift = P.get(f"foot_{key}", (0, 0, 0, 0, 0))[:5]
        L = ref.leg[key]
        g = Vector((x + fdx, L["ball"].y - ref.centre.y + y0 + fdy, 0.0))
        yaw_f = sgn * (psi + turn)
        if not fw:
            g = Rs @ g
            yaw_f += spin
        G = Vector((ref.centre.x + g.x, ref.centre.y + g.y, 0.0))
        toe = max(0.0, -fpitch) if fpitch < 0 else 0.0
        fp = ctx.feet[key].place(G, yaw_f, fpitch, lift, min(toe, 55.0))
        knee = P.get(f"knee_{key}", 6.0)
        pole = rot('Z', yaw_f + sgn * knee) @ FWD
        over[key] = SA.solve_leg(sk, ref, pose, basis, key, fp, pole)
        contacts[key] = (lift < 1e-4, fp)
    pose = sk.fk(basis)
    if arms_after is not None:
        arms_after(pose, basis)
        pose = sk.fk(basis)
    if max(over.values()) > 0.0005:
        P2 = dict(P)
        h = list(P.get("hips", (0, 0, 0, 0, 0, 0)))
        h[2] += max(over.values()) * 1.15
        P2["hips"] = tuple(h)
        return pose_frame(ctx, P2, arms_after)
    return basis, contacts, over


MV_POSE_FRAME = MV.pose_frame


def foot(ctx, key, x, y, yaw, pitch=0.0, lift=0.0):
    """A foot channel from where its ball stands (x, y from the standing centre,
    units; +x the character's left, -y forward) and which way its toes point
    (degrees, 0 straight ahead, + to the left)."""
    X, y0, psi = SA.IDLE_FEET[key]
    sgn = 1.0 if key == "l" else -1.0
    L = ctx.ref.leg[key]
    by = L["ball"].y - ctx.ref.centre.y + y0
    return (x - X, y - by, sgn * yaw - psi, pitch, lift)


def pivot_foot(ctx, key, x, y, yaw0, yaw, pitch, lift=0.0):
    """A foot turning on the ball of the foot from yaw0 to yaw (its heel up by
    pitch < 0): placed so the ball pad stays where it was on the ground (the
    foot model turns about the ball joint, a little behind the pad)."""
    L = ctx.ref.leg[key]
    d = Vector((L["ball_pad"].x - L["ball"].x, L["ball_pad"].y - L["ball"].y, 0.0))
    off = rot('Z', yaw0) @ d - rot('Z', yaw) @ d
    return foot(ctx, key, x + off.x, y + off.y, yaw, pitch=pitch, lift=lift)


def spin_feet(ctx, P, f, sp, L0, R0, f_end, heel=-16.0):
    """The feet of a full turn to the left on the ball of the left foot (sp:
    the body's turn, degrees; wound up below 0 first, round to 360): the left
    foot planted, turning with her on its ball once the turn passes 0; the
    right foot planted through the wind-up, off the ground from the moment the
    turn passes 0, carried round the left at the same distance and put down
    where it started as the turn reaches 360."""
    turning = 0.0 < sp < 360.0
    lp = heel * min(1.0, sp / 25.0, (360.0 - sp) / 25.0) if turning else 0.0
    P["foot_l"] = pivot_foot(ctx, "l", L0[0], L0[1], L0[2], L0[2] + min(max(sp, 0.0), 360.0), lp)
    if sp <= 0.0:
        P["foot_r"] = pivot_foot(ctx, "r", R0[0], R0[1], R0[2], R0[2] + 0.35 * sp, -12.0 * min(1.0, -sp / 30.0))
        return
    ang = min(sp, 360.0)
    rel = rot('Z', ang) @ Vector((R0[0] - L0[0], R0[1] - L0[1], 0.0))
    up = min(1.0, ang / 30.0, (360.0 - ang) / 25.0)
    tuck = 0.8 + 0.2 * (1.0 - up)
    P["foot_r"] = foot(ctx, "r", L0[0] + rel.x * tuck, L0[1] + rel.y * tuck, R0[2] + ang,
                       pitch=-12.0 * (1.0 - up) + 6.0 * up, lift=0.075 * min(1.0, 2.0 * up) ** 0.7)


def stance(ctx, lx, ly, lyaw, rx, ry, ryaw, lpitch=0.0, rpitch=0.0):
    return dict(foot_l=foot(ctx, "l", lx, ly, lyaw, lpitch), foot_r=foot(ctx, "r", rx, ry, ryaw, rpitch))


def step(ctx, key, a, b, f0, f1, height=0.03, pitch_a=0.0, pitch_b=0.0, toe_off=-18.0, heel=8.0):
    """Foot keys for a step of foot `key` from a = (x, y, yaw) to b over frames
    f0..f1: heel up and off, lifted at the middle, heel first down."""
    fa = foot(ctx, key, *a, pitch=pitch_a)
    fb = foot(ctx, key, *b, pitch=pitch_b)
    mid = vlerp(fa, fb, 0.5)
    t = f1 - f0
    return [(f0, fa), (f0 + 0.25 * t, vlerp(fa, fb, 0.12)[:3] + (toe_off, height * 0.6)),
            (f0 + 0.55 * t, mid[:3] + (0.0, height)),
            (f0 + 0.85 * t, vlerp(fa, fb, 0.93)[:3] + (heel, height * 0.35)), (f1, fb)]


# ================================================================== a state
def weapon_basis(box):
    """The basis of the bone a weapon of a stance rides (the axe's, the
    crossbow's, the staff's), None for the others."""
    for k in ("axe", "xb", "staff"):
        if box.get(k) is not None:
            return box[k]
    return None


class State:
    """One state: keyed channels and a function of the frame on top of them
    (extra(P, f)), built frame by frame through a Poser."""

    def __init__(self, ctx, name, base=None, keys=None, extra=None):
        self.ctx, self.name = ctx, name
        self.N = ST.frames(name)
        self.loops = ST.STATE[name]["loops"]
        self.stance = ST.STATE[name]["stance"]
        self.base = dict(base or {})
        self.T = Track(self.N, self.loops, **(keys or {}))
        self.extra = extra
        self.poser = Poser(ctx, self.stance)

    def build(self, passes=None):
        """frames [(basis, contacts, over)], extras {bone: [(loc y, scale)]}, axe bases"""
        frames, slides, axes = [], [], []
        # a loop is built twice so the elbow choices settle round it
        for rep in range(2 if self.loops else 1):
            frames, slides, axes = [], [], []
            for f in range(self.N):
                P = dict(self.base)
                P.update(self.T.all(f))
                if self.extra:
                    self.extra(P, f)
                res, box = self.poser.frame(P)
                frames.append(res)
                slides.append(box.get("slide", 0.0))
                axes.append(weapon_basis(box))
        w = self.poser.worst
        if w:
            log(f"{self.name}: hands miss their grips by up to " +
                ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(w.items())))
        st = self.poser.arms.stats
        if st:
            log(f"{self.name}: wrists at most " + ", ".join(
                f"{k} twist {v[0]:.0f} bend {v[1]:.0f} deg" for k, v in sorted(st.items())))
        if hasattr(self.poser, "shield_err"):
            log(f"{self.name}: the shield faces up to {self.poser.shield_err:.0f} deg off where it is aimed")
        if hasattr(self.poser, "high"):
            log(f"{self.name}: the staff's ends come down to {self.poser.low * SA.METRES_PER_UNIT:.2f} m, "
                f"its crystal up to {self.poser.high * SA.METRES_PER_UNIT:.2f} m")
        elif hasattr(self.poser, "low"):
            log(f"{self.name}: the axe head's centre comes down to {self.poser.low * SA.METRES_PER_UNIT:.2f} m")
        if hasattr(self.poser, "tip_low"):
            log(f"{self.name}: the weapon's ends come down to {self.poser.tip_low * SA.METRES_PER_UNIT:.2f} m, "
                f"its head or point up to {self.poser.tip_high * SA.METRES_PER_UNIT:.2f} m")
        return frames, slides, axes


# ================================================================== walking, running
def gait(base, **kw):
    g = dict(base)
    g.update(kw)
    return g


def armed_gait(ctx, name, g, carry, sword=False):
    """A stance's walk, run or sprint: the first six's gait model
    (masculine_model_moves.author_gait - the legs, the hips' bob and sway, the
    spine's counter-turn, the free arms' swing) with what the hands hold put in
    them every frame: carry(phi) gives the stance's hand channels at cycle phase
    phi (0 = the right heel strikes)."""
    poser = Poser(ctx, ST.STATE[name]["stance"])

    def arms(phi, pose, basis, ops):
        if pose is None:
            P = carry(phi)
            for key, side, sgn in SIDES:
                if f"arm_{key}" in P:
                    a = P[f"arm_{key}"]
                    ops.update(SA.arm_ops(ctx.sk, ctx.hands, key, a[0], a[1], a[2],
                                          P.get(f"fist_{key}", 1.0) * SA.FIST[key], lift=a[3], fwd=a[4]))
            return
        box = poser.hands(pose, basis, carry(phi))
        arms.boxes[round(phi * 1000)] = box
    arms.boxes = {}
    frames = MV.author_gait(ctx, name, g, ST.STATE[name]["speed"], arms=arms, sword=sword)
    N = ST.frames(name)
    boxes = [arms.boxes.get(round(i / N * 1000), {}) for i in range(N)]
    for b in boxes:
        for k, v in b.get("miss", {}).items():
            if b.get("weight", {}).get(k, 1.0) > 0.99:
                poser.worst[k] = max(poser.worst.get(k, 0.0), v)
    if poser.worst:
        log(f"{name}: hands miss their grips by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    st = poser.arms.stats
    if st:
        log(f"{name}: wrists at most " + ", ".join(
            f"{k} twist {v[0]:.0f} bend {v[1]:.0f} deg" for k, v in sorted(st.items())))
    return frames, [b.get("slide", 0.0) for b in boxes], [weapon_basis(b)
                                                           for b in boxes]


def bounce(phi, amp, lag=0.08, k=2):
    """A carried thing riding the steps a little late: amp * cos at k beats a cycle."""
    return amp * math.cos(two * k * (phi - lag))


# ================================================================== keys
def axe_keys(arm, act, N, axes, bone=AXE_BONE):
    if bone not in arm.pose.bones:
        return
    arm.animation_data.action = act
    pb = arm.pose.bones[bone]
    pb.rotation_mode = 'QUATERNION'
    prev = None
    for f in range(1, N + 1):
        B = axes[f - 1] if axes and axes[f - 1] is not None else Matrix.Identity(4)
        q = B.to_quaternion()
        if prev is not None and q.dot(prev) < 0:
            q = -q
        prev = q
        pb.location = B.translation
        pb.rotation_quaternion = q
        pb.keyframe_insert("location", frame=f, group=bone)
        pb.keyframe_insert("rotation_quaternion", frame=f, group=bone)
    for fc in SA.B.iter_fcurves(act):
        if bone in fc.data_path:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()


def extras_for(name, N, slides, arrow=None, bolt=None):
    return MV.stance_extras(name, N, slides, arrow=arrow, bolt=bolt)


FACE = {}
CAPE = {}


def write(ctx, name, frames, extras, axes, specs):
    arm = ctx.arm
    sc = bpy.context.scene
    N = ST.frames(name)
    loops = ST.STATE[name]["loops"]
    overs = [max(o.values()) for _, _, o in frames if o]
    if overs and max(overs) > 0.001:
        log(f"{name}: worst foot out of reach {max(overs) * 1000:.1f} mm")
    act = SA.write_keys(arm, ctx.sk, frames, f"Sprite_{name.capitalize()}")
    face = FACE.get(name)
    if face is not None:
        _face_keys(arm, act, N, face)
    elif name in SA.AUTHORED_HERE:
        SA.face_keys(arm, act, name, N)
    else:
        MV.face_keys(arm, act, name, N)
    cape = CAPE.get(name)
    if cape is not None:
        _cape_keys(arm, act, N, cape)
    elif name in SA.AUTHORED_HERE:
        SA.cape_keys(arm, act, name, N)
    else:
        MV.cape_keys(arm, act, name, N)
    MV.bone_keys(arm, act, name, N, extras)
    if ST.STATE[name]["stance"] == "axe":
        axe_keys(arm, act, N, axes)
    if ST.STATE[name]["stance"] == "crossbow":
        axe_keys(arm, act, N, axes, bone=XB_BONE)
    if ST.STATE[name]["stance"] == "staff":
        axe_keys(arm, act, N, axes, bone=STAFF_BONE)
    SA.bake_springs(arm, specs, sc, act, N, loops)
    if loops:
        SA.close_loop(act, N)
    SA.check_action(arm, sc, act, name, N)
    return act


def _face_keys(arm, act, N, fn):
    from masculine_model_rig import FR
    arm.animation_data.action = act
    for f in range(1, N + 1):
        FR.apply_pose(arm, FR.blend(fn(f, N)))
        FR.key_pose(arm, f)
    for fc in SA.B.iter_fcurves(act):
        if '"' in fc.data_path and not fc.data_path.split('"')[1].startswith(SA.BODY_PREFIX):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()


def _cape_keys(arm, act, N, fn):
    if SA.CAPE_BONE not in arm.data.bones:
        return
    pb = arm.pose.bones[SA.CAPE_BONE]
    pb.rotation_mode = 'QUATERNION'
    rest = arm.data.bones[SA.CAPE_BONE].matrix_local.to_3x3()
    axis = rest.inverted() @ Vector((1.0, 0.0, 0.0))
    arm.animation_data.action = act
    for f in range(1, N + 1):
        pb.rotation_quaternion = Quaternion(axis, math.radians(fn(f, N)))
        pb.keyframe_insert("rotation_quaternion", frame=f, group=SA.CAPE_BONE)


AUTHORS = {}


def author(ctx, name):
    """(frames, extras, axes) of a state."""
    return AUTHORS[name](ctx)


# ================================================================== main
def setup(arm, mesh):
    """The authoring context, everything but the armature out of evaluation."""
    sc = bpy.context.scene
    sc.render.fps = ST.FPS
    if arm.animation_data is None:
        arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    for a in bpy.data.actions:
        a.use_fake_user = True
    hidden = []
    for ob in bpy.data.objects:
        if ob is not arm and not ob.hide_viewport:
            ob.hide_viewport = True
            hidden.append(ob)
    ctx = MV.Ctx(arm, mesh)
    ensure_axe_haft(ctx)
    return ctx, hidden


def run(states=None, out=None):
    import masculine_model_keep_v1 as KV
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    KV.keep()
    ctx, hidden = setup(arm, mesh)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in ST.REDONE:
        if states and name not in states:
            continue
        if name not in AUTHORS:
            log(f"{name}: not authored yet")
            continue
        frames, extras, axes = author(ctx, name)
        acts[name] = write(ctx, name, frames, extras, axes, specs)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for ob in hidden:
        ob.hide_viewport = False
    bpy.context.scene.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    states, out = None, None
    for a in argv:
        if a.startswith("states="):
            states = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    run(states, out)


# ================================================================== the battle axe
# Held as an axe is: the left fist at the knob, never leaving it, the right
# fist up the haft towards the head - and in every blow the right hand slides
# down the haft to meet the left (slide, units from the left fist), the
# off hand braking the head so it stays in front. At the ready it is held low:
# the knob in front of the belly, the haft pointing forward and down past the
# right hip, the head ahead of the right leg at hip height, the edge down -
# clear of the face from every side, and a blow lifts it up over the right
# shoulder first.
AXE_SLIDE = m(0.15)              # the right fist this far above the left at the ready
AXE_MEET = m(0.06)               # ... and where it slides down to in a blow
AXE_PORT = dict(w_frame="chest_level", w_grip=(0.03, -0.08, -0.08), w_axis=(-0.45, -0.75, -0.30),
                w_face=(0.0, 0.0, -1.0), slide=AXE_SLIDE)
# running, the head is carried out beside the right leg, clear of the knees
AXE_RUN_PORT = dict(AXE_PORT, w_grip=(0.035, -0.07, -0.075), w_axis=(-0.75, -0.35, -0.55),
                    w_face=(0.0, -1.0, 0.0))


def axe_stance(ctx, crouch=False):
    """The axe fighter's stance: left foot ahead, the right back and turned
    out, knees soft (crouched: hips 15 cm lower, the stance wider), left side a
    little forward."""
    if crouch:
        S = stance(ctx, 0.075, -0.10, 6.0, -0.085, 0.10, -30.0)
        return dict(S, hips=(0.0, 0.035, 0.150, -12.0, 0.0, 16.0), spine=(12.0, -4.0, 0.0),
                    neck=(-6.0, 0.0, 0.0), head=(-12.0, 0.0, 0.0), look=1.0)
    S = stance(ctx, 0.065, -0.075, 5.0, -0.075, 0.075, -32.0)
    return dict(S, hips=(0.0, 0.01, 0.028, -12.0, 0.0, 4.0), spine=(4.0, -6.0, 0.0),
                neck=(-1.0, 0.0, 0.0), head=(-2.0, 0.0, 0.0), look=1.0)


def breathing(P, f, N, amp=1.0, sway=1.0, grip="w_grip"):
    b = math.sin(two * f / N)
    h = P["hips"]
    P["hips"] = (h[0] + 0.004 * sway * math.sin(two * f / N + 0.5), h[1], h[2] + 0.003 * amp * b,
                 h[3] + 1.2 * sway * math.sin(two * f / N + 1.3), h[4], h[5])
    sp = P.get("spine", (0, 0, 0))
    P["spine"] = (sp[0] - 1.0 * amp * b, sp[1], sp[2])
    hd = P.get("head", (0, 0, 0))
    P["head"] = (hd[0] + 0.8 * math.sin(2 * two * f / N), hd[1] + 3.0 * math.sin(two * f / N + 2.0), hd[2])
    if grip in P:
        g = P[grip]
        P[grip] = (g[0], g[1], g[2] + 0.005 * amp * math.sin(two * f / N + 1.0))


def author_axe_idle(ctx, name="axe_idle", crouch=False):
    N = ST.frames(name)
    base = dict(axe_stance(ctx, crouch), **AXE_PORT)
    if crouch:
        base.update(w_grip=(0.035, -0.085, -0.07), w_axis=(-0.45, -0.80, -0.20))

    def extra(P, f):
        breathing(P, f, N)
        # a settling of the grip now and then: the right hand eases up the haft and back
        P["slide"] = AXE_SLIDE + m(0.015) * math.sin(two * f / N + 2.4) ** 3
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides), axes


def axe_carry(port, bob, lag=0.10):
    def carry(phi):
        P = dict(port)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] + 0.25 * bob * math.sin(two * 2 * (phi - lag)), g[2] + bounce(phi, bob, lag))
        return P
    return carry


AXE_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.040, arm=4.0, yaw=5.0, counter=0.5, lean=4.0),
    "run": gait(SA.GAITS["run"], width=0.026, arm=6.0, yaw=6.0, counter=0.5, lean=11.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=8.0, yaw=7.0, counter=0.5, lean=16.0),
}


def author_axe_gait(ctx, name, g, port, bob):
    frames, slides, axes = armed_gait(ctx, name, g, axe_carry(port, bob))
    return frames, extras_for(name, ST.frames(name), slides), axes


def axe_swing_state(ctx, name, base, keys, sw_keys):
    """A blow: body keys plus the swing (sw_* keys, the left fist on the arc),
    blended in from the port and out again by sw_w."""
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def extra(P, f):
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            apply_swing(Q)
            mix_weapon(P, port, Q, smooth(w))
            P["w_frame"] = "chest_level"
        for k in [k for k in P if k.startswith("sw_")]:
            del P[k]
    keys = dict(keys)
    keys.update(sw_keys)
    st = State(ctx, name, base, keys, extra)
    frames, slides, axes = st.build()
    return frames, extras_for(name, ST.frames(name), slides), axes


def author_axe_attack(ctx):
    """A diagonal chop, as a woodsman or a Dane-axe fighter makes it: the axe
    lifted back over the right shoulder, the body coiling right onto the back
    foot; then the hips drive round, the left foot steps in and the axe comes
    down from high right to low left, the right hand sliding down the haft to
    meet the left as it lands; knees bent, the body over it, the off hand
    braking so the head stays in front; and back up to the port."""
    name = "axe_attack"
    base = dict(axe_stance(ctx), **AXE_PORT)
    S0 = axe_stance(ctx)
    L0 = (0.065, -0.075, 5.0)
    L1 = (0.075, -0.16, 2.0)
    R0 = (-0.075, 0.075, -32.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.012, 0.025, 0.018, -28.0, 1.0, -3.0)),
                 (9, (0.0, -0.02, 0.05, -2.0, 0.0, 6.0)), (11, (0.012, -0.045, 0.075, 10.0, -1.5, 10.0)),
                 (14, (0.015, -0.05, 0.085, 14.0, -2.0, 12.0)), (17, (0.014, -0.048, 0.08, 12.0, -1.5, 11.0)),
                 (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (-6.0, -20.0, 0.0)), (9, (6.0, -2.0, 0.0)), (11, (12.0, 8.0, -2.0)),
                  (14, (16.0, 10.0, -3.0)), (17, (15.0, 9.0, -2.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (6, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 6, 10)[1:] + [(18, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 18, 22)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (8, foot(ctx, "r", *R0)),
                   (12, foot(ctx, "r", -0.075, 0.075, -20.0, pitch=-20.0)),
                   (17, foot(ctx, "r", -0.075, 0.075, -20.0, pitch=-16.0)), (21, foot(ctx, "r", *R0))],
        "slide": [(0, AXE_SLIDE), (5, m(0.33)), (8, m(0.24)), (12, AXE_MEET), (17, AXE_MEET), (22, AXE_SLIDE)],
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (17, 1.0), (22, 0.0)],
        "sw_theta": [(0, 30.0), (5, 0.0), (8, 55.0), (10, 100.0), (12, 128.0), (14, 145.0), (17, 150.0),
                     (22, 110.0)],
        "sw_cock": [(0, 70.0), (5, 118.0), (8, 95.0), (10, 45.0), (12, 0.0), (14, -10.0), (17, -10.0),
                    (22, 30.0)],
        "sw_r": [(0, m(0.30)), (5, m(0.24)), (8, m(0.28)), (11, m(0.30)), (14, m(0.30)), (17, m(0.30)),
                 (22, m(0.30))],
        "sw_tilt": 38.0,
    }
    return axe_swing_state(ctx, name, base, keys, sw)


AUTHORS.update({
    "axe_idle": author_axe_idle,
    "axe_crouch_idle": lambda ctx: author_axe_idle(ctx, "axe_crouch_idle", crouch=True),
    "axe_walk": lambda ctx: author_axe_gait(ctx, "axe_walk", AXE_GAITS["walk"], AXE_PORT, 0.006),
    "axe_run": lambda ctx: author_axe_gait(ctx, "axe_run", AXE_GAITS["run"], AXE_RUN_PORT, 0.010),
    "axe_sprint": lambda ctx: author_axe_gait(ctx, "axe_sprint", AXE_GAITS["sprint"], AXE_RUN_PORT, 0.012),
    "axe_attack": author_axe_attack,
})



def author_axe_heavy_attack(ctx):
    """The heavy blow, a full overhead chop: the axe heaved up and over the
    head, its head hanging down the back, the body rising and arching onto the
    back foot; then a step in and everything drops into it - knees bend, the
    body folds at the hips, the right hand slides down to the knob and the axe
    comes straight down in front, head into the ground; a beat with it stuck,
    a wrench, and back to the ready."""
    name = "axe_heavy_attack"
    S0 = axe_stance(ctx)
    base = dict(S0, **AXE_PORT)
    L0 = (0.065, -0.075, 5.0)
    L1 = (0.07, -0.17, 0.0)
    R0 = (-0.075, 0.075, -32.0)
    keys = {
        "hips": [(0, S0["hips"]), (6, (-0.01, 0.02, 0.01, -14.0, 1.0, -2.0)),
                 (11, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)), (13, (-0.012, 0.03, -0.004, -10.0, 1.0, -6.0)),
                 (15, (0.0, -0.02, 0.04, -5.0, 0.0, 4.0)), (17, (0.005, -0.055, 0.115, -1.0, 0.0, 18.0)),
                 (18, (0.006, -0.06, 0.125, 0.0, 0.0, 20.0)),
                 (24, (0.006, -0.06, 0.12, 0.0, 0.0, 19.0)), (27, (0.0, -0.04, 0.09, -4.0, 0.0, 12.0)),
                 (31, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-6.0, -6.0, 0.0)), (11, (-12.0, -4.0, 0.0)), (13, (-12.0, -4.0, 0.0)),
                  (15, (2.0, -2.0, 0.0)), (17, (24.0, 0.0, 0.0)), (18, (28.0, 0.0, 0.0)), (24, (27.0, 0.0, 0.0)), (27, (16.0, -2.0, 0.0)),
                  (31, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (11, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 11, 16, height=0.035)[1:] + [(25, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 25, 30)[1:] + [(31, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (9, foot(ctx, "r", -0.075, 0.075, -32.0, pitch=-8.0)),
                   (13, foot(ctx, "r", -0.075, 0.075, -32.0, pitch=-8.0)),
                   (18, foot(ctx, "r", -0.075, 0.075, -24.0, pitch=-24.0)),
                   (24, foot(ctx, "r", -0.075, 0.075, -24.0, pitch=-22.0)), (29, foot(ctx, "r", *R0))],
        "slide": [(0, AXE_SLIDE), (8, m(0.32)), (13, m(0.32)), (16, m(0.14)), (18, AXE_MEET), (25, AXE_MEET),
                  (30, AXE_SLIDE)],
    }
    sw = {
        "sw_w": [(0, 0.0), (4, 1.0), (27, 1.0), (31, 0.0)],
        "sw_theta": [(0, 120.0), (4, 50.0), (8, 0.0), (11, -18.0), (13, -18.0), (15, 60.0), (16, 105.0),
                     (17, 126.0), (18, 130.0), (24, 132.0), (27, 118.0), (31, 120.0)],
        "sw_cock": [(0, 0.0), (4, 60.0), (8, 125.0), (11, 140.0), (13, 140.0), (15, 95.0), (16, 35.0),
                    (17, 0.0), (18, -2.0), (24, -6.0), (27, 10.0), (31, 0.0)],
        "sw_r": [(0, m(0.27)), (8, m(0.30)), (13, m(0.30)), (16, m(0.32)), (18, m(0.32)), (24, m(0.31)),
                 (31, m(0.27))],
        "sw_tilt": [(0, 20.0), (8, 8.0), (24, 8.0), (31, 20.0)],
    }
    return axe_swing_state(ctx, name, base, keys, sw)


def author_axe_spin_attack(ctx):
    """The spin: wound up to the right, the weight goes onto the left foot and
    she turns a full circle on its ball, the right foot carried round off the
    ground, the axe out at arm's length in both hands at waist height - the
    hands slid together at the knob for reach, the body leaning back against
    its pull; the turn ends with the axe sweeping on across to the left, the
    right foot down, and back to the ready."""
    name = "axe_spin_attack"
    S0 = axe_stance(ctx)
    base = dict(S0, **AXE_PORT)
    base["feet_world"] = True
    base["look"] = 0.0
    L0 = (0.065, -0.075, 5.0)
    R0 = (-0.075, 0.075, -32.0)
    N = ST.frames(name)
    spin_k = [(0, 0.0), (6, -50.0), (8, -35.0), (11, 30.0), (14, 120.0), (17, 215.0), (20, 305.0), (22, 352.0),
              (23, 360.0), (29, 360.0)]
    keys = {
        "spin": spin_k,
        "hips": [(0, S0["hips"]), (6, (-0.02, 0.012, 0.035, -12.0, 2.0, 3.0)), (9, (0.04, -0.05, 0.05, -12.0, -3.0, -2.0)),
                 (21, (0.045, -0.055, 0.05, -12.0, -3.0, -3.0)), (25, (0.01, 0.0, 0.045, -12.0, 0.0, 2.0)),
                 (29, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (2.0, -24.0, 0.0)), (9, (-4.0, 6.0, 0.0)), (20, (-6.0, 10.0, 0.0)),
                  (24, (6.0, 28.0, 0.0)), (29, S0["spine"])],
        "head": [(0, (-2.0, 0.0, 0.0)), (6, (-2.0, 18.0, 0.0)), (10, (-4.0, 22.0, 0.0)), (20, (-4.0, 22.0, 0.0)),
                 (25, (-2.0, -10.0, 0.0)), (29, (-2.0, 0.0, 0.0))],
        "slide": [(0, AXE_SLIDE), (5, m(0.20)), (9, AXE_MEET), (24, AXE_MEET), (29, AXE_SLIDE)],
    }
    T = Track(N, False, spin=spin_k)

    def extra(P, f):
        spin_feet(ctx, P, f, T("spin", f), L0, R0, 23)
    sw = {
        "sw_w": [(0, 0.0), (4, 1.0), (25, 1.0), (29, 0.0)],
        "sw_theta": [(0, 100.0), (6, 15.0), (9, 55.0), (20, 70.0), (23, 120.0), (25, 165.0), (29, 140.0)],
        "sw_cock": [(0, 0.0), (6, 45.0), (9, 5.0), (20, -5.0), (23, -10.0), (25, -15.0), (29, 0.0)],
        "sw_r": [(0, m(0.27)), (6, m(0.28)), (9, m(0.31)), (22, m(0.31)), (25, m(0.29)), (29, m(0.27))],
        "sw_cone": [(0, 35.0), (6, 28.0), (9, 22.0), (22, 22.0), (25, 28.0), (29, 35.0)],
    }
    keys.update(sw)
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def extra2(P, f):
        extra(P, f)
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            apply_swing(Q)
            mix_weapon(P, port, Q, smooth(w))
            P["w_frame"] = "chest_level"
        for k in [k for k in P if k.startswith("sw_")]:
            del P[k]
    st = State(ctx, name, base, keys, extra2)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides), axes


def author_axe_crouch_attack(ctx):
    """From the crouch, a low sweep at the shins: the axe drawn back low on the
    right, the body coiled; the hips unwind, the left foot steps out and the
    axe sweeps flat across in front - and on, the whole body turning after it
    until it is round past the left side, the right heel up and the weight on
    the bent left leg; then gathered back into the crouch."""
    name = "axe_crouch_attack"
    S0 = axe_stance(ctx, crouch=True)
    base = dict(S0, **AXE_PORT)
    base.update(w_grip=(0.035, -0.085, -0.07), w_axis=(-0.45, -0.80, -0.20))
    L0 = (0.075, -0.10, 6.0)
    L1 = (0.12, -0.14, 30.0)
    R0 = (-0.085, 0.10, -30.0)
    keys = {
        "hips": [(0, S0["hips"]), (5, (-0.015, 0.04, 0.16, -38.0, 1.5, 14.0)), (9, (0.01, 0.0, 0.17, 5.0, -1.0, 18.0)),
                 (12, (0.03, -0.02, 0.175, 30.0, -2.5, 20.0)), (16, (0.035, -0.02, 0.175, 42.0, -3.0, 20.0)),
                 (18, (0.033, -0.02, 0.172, 40.0, -3.0, 19.0)), (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (5, (10.0, -26.0, 0.0)), (9, (16.0, 4.0, 0.0)), (12, (18.0, 24.0, -3.0)),
                  (16, (20.0, 34.0, -4.0)), (18, (19.0, 32.0, -4.0)), (23, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (5, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 5, 9, height=0.025)[1:] + [(18, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 18, 22, height=0.02)[1:] + [(23, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (8, foot(ctx, "r", *R0)),
                   (12, foot(ctx, "r", -0.085, 0.10, -10.0, pitch=-26.0)),
                   (18, foot(ctx, "r", -0.085, 0.10, -6.0, pitch=-28.0)), (22, foot(ctx, "r", *R0))],
        "look": [(0, 1.0), (9, 0.85), (16, 0.55), (23, 1.0)],
        "slide": [(0, AXE_SLIDE), (5, m(0.22)), (9, AXE_MEET), (19, AXE_MEET), (23, AXE_SLIDE)],
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (19, 1.0), (23, 0.0)],
        "sw_theta": [(0, 100.0), (5, 15.0), (8, 65.0), (10, 105.0), (13, 160.0), (16, 205.0), (18, 212.0),
                     (23, 140.0)],
        "sw_cock": [(0, 0.0), (5, 35.0), (8, 25.0), (10, 0.0), (13, -12.0), (16, -16.0), (18, -16.0), (23, 0.0)],
        "sw_r": [(0, m(0.27)), (5, m(0.28)), (10, m(0.31)), (16, m(0.30)), (23, m(0.27))],
        "sw_cone": [(0, 40.0), (5, 38.0), (10, 50.0), (16, 46.0), (23, 40.0)],
    }
    return axe_swing_state(ctx, name, base, keys, sw)


AXE_HIGH = dict(w_frame="chest_level", w_grip=(0.10, -0.12, 0.14), w_axis=(-1.0, -0.05, 0.06),
                w_face=(0.0, -0.4, 1.0), slide=m(0.31))


def author_axe_parry(ctx):
    """The haft thrown up level above the head, the hands wide on it, to take
    a blow coming down; the knees give with it and the right foot goes back
    half a step; a shove up and forward, and down to the ready."""
    name = "axe_parry"
    S0 = axe_stance(ctx)
    base = dict(S0, **AXE_PORT)
    R0 = (-0.075, 0.075, -32.0)
    R1 = (-0.08, 0.12, -34.0)
    hi = AXE_HIGH
    hit = dict(hi, w_grip=(0.10, -0.11, 0.115))
    shove = dict(hi, w_grip=(0.10, -0.15, 0.15))
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.03, -10.0, 0.0, 1.0)), (5, (0.0, 0.03, 0.06, -10.0, 0.0, 3.0)),
                 (9, (0.0, 0.0, 0.04, -12.0, 0.0, 6.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (-4.0, -4.0, 0.0)), (5, (2.0, -4.0, 0.0)), (9, (6.0, -6.0, 0.0)),
                  (17, S0["spine"])],
        "head": [(0, (-2.0, 0.0, 0.0)), (3, (-12.0, 0.0, 0.0)), (9, (-8.0, 0.0, 0.0)), (17, (-2.0, 0.0, 0.0))],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 5, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, AXE_PORT["w_grip"]), (3, hi["w_grip"]), (5, hit["w_grip"]), (6, hit["w_grip"]),
                   (9, shove["w_grip"]), (11, hi["w_grip"]), (17, AXE_PORT["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (2, (-0.8, -0.5, 0.3)), (3, hi["w_axis"]), (11, hi["w_axis"]),
                   (14, (-0.7, -0.6, 0.2)), (17, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (3, hi["w_face"]), (11, hi["w_face"]), (17, AXE_PORT["w_face"])],
        "slide": [(0, AXE_SLIDE), (3, hi["slide"]), (11, hi["slide"]), (17, AXE_SLIDE)],
    }
    st = State(ctx, name, base, keys)
    frames, slides, axes = st.build()
    return frames, extras_for(name, ST.frames(name), slides), axes


def author_axe_block(ctx):
    """Braced behind the haft: held out across the body, the knob low on the
    left and the head high on the right, the hands wide, a wide low stance with
    the left foot forward; breathing, the weight settling."""
    name = "axe_block"
    N = ST.frames(name)
    S = stance(ctx, 0.075, -0.10, 6.0, -0.09, 0.09, -35.0)
    base = dict(S, hips=(0.0, 0.015, 0.06, -14.0, 0.0, 7.0), spine=(6.0, -4.0, 0.0), neck=(-2.0, 0.0, 0.0),
                head=(-6.0, 0.0, 0.0), look=1.0, w_frame="chest_level", w_grip=(0.085, -0.13, -0.075),
                w_axis=(-0.82, -0.12, 0.56), w_face=(0.0, -1.0, 0.0), slide=m(0.30))

    def extra(P, f):
        breathing(P, f, N, amp=1.2, sway=0.6)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides), axes


def author_axe_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.06, arm=4.0, counter=0.5)
    port = dict(AXE_PORT, w_grip=(0.035, -0.085, -0.07), w_axis=(-0.45, -0.80, -0.20))
    frames, slides, axes = armed_gait(ctx, "axe_crouch_walk", g, axe_carry(port, 0.005))
    return frames, extras_for("axe_crouch_walk", ST.frames("axe_crouch_walk"), slides), axes


# ================================================================== the jumps
# The first six's jump, frame for frame (the crouch, take-off at 20 %, landing
# at 82 %, so the game's jump physics fit every stance's), its legs tucked up
# a little in the air (a jump, not a hang), with what the hands hold carried
# through it: it dips with the crouch, comes up as she leaves the ground,
# rides high in the air and drops into the landing.
JUMP_RISE = [(0, 0.0), (3, -0.025), (5, -0.03), (7, 0.02), (11, 0.04), (17, 0.035), (21, 0.0), (23, -0.035),
             (25, -0.015), (26, 0.0)]
TUCK = [(0, 0.0), (6, 0.0), (9, 0.6), (13, 1.0), (17, 0.8), (20, 0.25), (22, 0.0), (26, 0.0)]


def jump_body(ctx):
    """Sprite_Jump's body bones per frame, as bases."""
    arm, sc = ctx.arm, bpy.context.scene
    ad = arm.animation_data
    keep = ad.action
    ad.action = bpy.data.actions.get("Sprite_Jump_v1") or bpy.data.actions["Sprite_Jump"]
    N = ST.frames("jump")
    out = []
    for f in range(1, N + 1):
        sc.frame_set(f)
        out.append({n: arm.pose.bones[n].matrix_basis.copy() for n in ctx.sk.order
                    if n.startswith(SA.BODY_PREFIX)})
    ad.action = keep
    return out


def tuck_legs(ctx, basis, amount):
    """Draw both feet up and a little forward under the body (the knees bend,
    the thighs lift) by `amount` 0..1, the feet keeping their angle."""
    if amount <= 1e-3:
        return
    sk, ref = ctx.sk, ctx.ref
    pose = sk.fk(basis)
    for key, side, sgn in SIDES:
        an = SA.bname(key, "Foot")
        A = sk.wpos(pose, an)
        Rf = sk.wrot(pose, an)
        Rt = sk.wrot(pose, SA.bname(key, "ToeBase"))
        target = A + Vector((0.0, -0.025, 0.11)) * amount
        R_f = rot('X', -18.0 * amount) @ Rf
        R_t = rot('X', -18.0 * amount) @ Rt
        fp = dict(ankle=target, R_foot=R_f, R_toe=R_t)
        _, Rb = body_frame(ctx, pose)
        pole = Rb @ (rot('Z', sgn * 8.0) @ FWD)
        SA.solve_leg(sk, ref, pose, basis, key, fp, pole)
        pose = sk.fk(basis)


def stance_jump(ctx, name, hold):
    """A weapon stance's jump: the first six's jump body, the legs tucked in
    the air, the arms put on the weapon (hold(f) -> the hand channels)."""
    N = ST.frames(name)
    body = jump_body(ctx)
    poser = Poser(ctx, ST.STATE[name]["stance"])
    T = Track(N, False, tuck=TUCK)
    frames, slides, axes = [], [], []
    for f in range(N):
        basis = {k: v.copy() for k, v in body[f].items()}
        tuck_legs(ctx, basis, T("tuck", f))
        pose = ctx.sk.fk(basis)
        P = hold(f)
        if "arm_r" in P:
            a = P["arm_r"]
            SA.apply_ops(ctx.sk, basis, SA.arm_ops(ctx.sk, ctx.hands, "r", a[0], a[1], a[2],
                                                   P.get("fist_r", 0.4) * SA.FIST["r"], lift=a[3], fwd=a[4]))
            pose = ctx.sk.fk(basis)
        box = poser.hands(pose, basis, P)
        frames.append((basis, {}, {}))
        slides.append(box.get("slide", 0.0))
        axes.append(weapon_basis(box))
        for k, v in box.get("miss", {}).items():
            poser.worst[k] = max(poser.worst.get(k, 0.0), v)
    if poser.worst:
        log(f"{name}: hands miss their grips by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    return frames, extras_for(name, N, slides), axes


def jump_rise(f):
    return Track(ST.frames("jump"), False, z=JUMP_RISE)("z", f) / SA.METRES_PER_UNIT


def author_axe_jump(ctx):
    def hold(f):
        P = dict(AXE_PORT)
        g = P["w_grip"]
        dz = jump_rise(f)
        P["w_grip"] = (g[0], g[1] + 0.3 * dz, g[2] + dz)
        return P
    return stance_jump(ctx, "axe_jump", hold)


AUTHORS.update({
    "axe_heavy_attack": author_axe_heavy_attack,
    "axe_spin_attack": author_axe_spin_attack,
    "axe_crouch_attack": author_axe_crouch_attack,
    "axe_parry": author_axe_parry,
    "axe_block": author_axe_block,
    "axe_crouch_walk": author_axe_crouch_walk,
    "axe_jump": author_axe_jump,
})


# ================================================================== the sword and the shield
# A relaxed guard: the left foot a little ahead, the shield on the left
# forearm held out in front of the left side and turned to the front, the
# sword low at the right side, its point forward and down at an opponent's
# knee, its edge down. Positions are in the level chest frame (units).
R_SHOULDER = (-0.068, 0.008, 0.037)
SW_GUARD = dict(w_frame="chest_level", w_grip=(-0.105, -0.10, -0.13), w_axis=(0.10, -0.80, -0.58),
                w_face=(0.0, 0.58, -0.80))
SH_GUARD = dict(sh_frame="chest_level", sh_hand=(0.07, -0.14, -0.06), sh_face=(0.40, -0.92, 0.05))
# crouched, and crouch-walking: the sword upright before the face as a guard
SW_UPRIGHT = dict(w_frame="chest_level", w_grip=(-0.065, -0.15, -0.02), w_axis=(0.06, -0.20, 0.98),
                  w_face=(0.0, -1.0, 0.0))
SH_CROUCH = dict(sh_frame="chest_level", sh_hand=(0.06, -0.15, -0.075), sh_face=(0.25, -0.96, 0.15))


def sword_stance(ctx, crouch=False):
    if crouch:
        S = stance(ctx, 0.075, -0.09, 8.0, -0.085, 0.085, -28.0)
        return dict(S, hips=(0.0, 0.035, 0.150, -8.0, 0.0, 14.0), spine=(12.0, -2.0, 0.0),
                    neck=(-6.0, 0.0, 0.0), head=(-12.0, 0.0, 0.0), look=1.0)
    S = stance(ctx, 0.062, -0.06, 8.0, -0.07, 0.05, -24.0)
    return dict(S, hips=(0.0, 0.006, 0.012, -9.0, 0.0, 2.0), spine=(2.0, -3.0, 0.0),
                neck=(-1.0, 0.0, 0.0), head=(-1.5, 0.0, 0.0), look=1.0)


def author_idle(ctx):
    """At ease with a sword and shield: the weight drifting from foot to foot,
    breathing, the shield arm resting across the front, the sword's point
    making a slow small circle as the wrist turns, a glance round and back."""
    name = "idle"
    N = ST.frames(name)
    base = dict(sword_stance(ctx), **SW_GUARD, **SH_GUARD)

    def extra(P, f):
        t = two * f / N
        h = P["hips"]
        shift = 0.010 * math.sin(t)
        P["hips"] = (h[0] + shift, h[1], h[2] + 0.002 * abs(math.sin(t)) + 0.0015 * math.sin(t - 0.6),
                     h[3] + 1.6 * math.sin(t + 0.9), h[4] - 2.0 * math.sin(t), h[5])
        b = math.sin(t - 0.6)
        sp = P["spine"]
        P["spine"] = (sp[0] - 0.8 * b, sp[1], sp[2] + 1.2 * math.sin(t))
        hd = P["head"]
        glance = math.sin(t + 2.3)
        P["head"] = (hd[0] + 1.0 * math.sin(2 * t + 0.4), hd[1] + 6.0 * glance ** 3, hd[2] + 1.2 * math.sin(t + 1.1))
        g = P["w_grip"]
        P["w_grip"] = (g[0] + 0.004 * math.sin(t + 1.0), g[1] + 0.006 * math.sin(t + 0.3), g[2] + 0.004 * b)
        a = Vector(P["w_axis"])
        a = rot('Z', 6.0 * math.sin(2 * t)) @ (rot('X', 5.0 * math.cos(2 * t)) @ a)
        P["w_axis"] = tuple(a)
        sh = P["sh_hand"]
        P["sh_hand"] = (sh[0], sh[1] + 0.004 * math.sin(t + 1.6), sh[2] + 0.004 * b)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, None, None


def sword_carry(g, run=False):
    """The sword and shield on the move: the sword arm swinging with the
    steps (a run pumps it, the point carried low and trailing), the shield
    held across the front, riding the steps a little late."""
    amp = g.get("sw_amp", 0.05)

    def carry(phi):
        a = math.cos(two * (phi - 0.06))           # + the right arm back
        P = {}
        y = -0.10 + amp * a
        z = -0.13 + (0.035 if run else 0.012) * max(0.0, -a) + bounce(phi, 0.004 if not run else 0.008)
        x = -0.105 + (0.015 if run else 0.0)
        if run:
            y = -0.075 + amp * a
            z = -0.08 + 0.05 * max(0.0, -a) - 0.02 * max(0.0, a) + bounce(phi, 0.006)
        P.update(w_frame="chest_level", w_grip=(x, y, z))
        if run:
            axis = Vector((0.08, -0.15 + 0.55 * a, -0.95))
        else:
            axis = Vector((0.10, -0.80 + 0.25 * a, -0.58 - 0.12 * a))
        P["w_axis"] = tuple(axis.normalized())
        P["w_face"] = (0.0, 0.58, -0.80) if not run else (0.0, -1.0, 0.0)
        if run:
            P.update(sh_frame="chest_level", sh_hand=(0.065, -0.12, -0.045 + bounce(phi, 0.008, 0.12)),
                     sh_face=(0.30, -0.95, 0.10))
        else:
            P.update(sh_frame="chest_level", sh_hand=(0.075, -0.13, -0.085 + bounce(phi, 0.004, 0.12)),
                     sh_face=(0.40, -0.92, 0.05))
        return P
    return carry


SWORD_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.040, sw_amp=0.045),
    "run": gait(SA.GAITS["run"], width=0.026, sw_amp=0.07),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, sw_amp=0.085),
}


def author_sword_gait(ctx, name):
    g = SWORD_GAITS[name]
    frames, _, _ = armed_gait(ctx, name, g, sword_carry(g, run=name != "walk"))
    return frames, None, None


def sword_swing_state(ctx, name, base, keys, sw_keys):
    """A sword move: body keys, the sword on an arc (sw_* keys round the right
    shoulder) blended in from the guard and out again by sw_w."""
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def extra(P, f):
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            Q.setdefault("sw_pivot", R_SHOULDER)
            apply_swing(Q)
            mix_weapon(P, port, Q, smooth(w))
            P["w_frame"] = "chest_level"
        for k in [k for k in P if k.startswith("sw_")]:
            del P[k]
    keys = dict(keys)
    keys.update(sw_keys)
    st = State(ctx, name, base, keys, extra)
    frames, _, _ = st.build()
    return frames, None, None


def author_attack(ctx):
    """A forehand slash, short and fast: the sword comes up to the right
    shoulder - not over the head - the point back, the body coiling right and
    the shield coming forward; then the hips drive round, the left foot steps
    in and the blade cuts down across the front from high right to low left,
    the arm straightening as it lands with the step and the shield opening
    out of its way; the follow-through carries it past the left hip, and it
    comes back to the guard."""
    name = "attack"
    S0 = sword_stance(ctx)
    base = dict(S0, **SW_GUARD, **SH_GUARD)
    L0 = (0.062, -0.06, 8.0)
    L1 = (0.068, -0.13, 6.0)
    R0 = (-0.07, 0.05, -24.0)
    keys = {
        "hips": [(0, S0["hips"]), (4, (-0.008, 0.015, 0.02, -24.0, 1.0, 0.0)), (6, (0.0, -0.015, 0.04, -4.0, 0.0, 5.0)),
                 (7, (0.008, -0.03, 0.05, 8.0, -1.0, 7.0)), (10, (0.012, -0.035, 0.055, 16.0, -1.5, 8.0)),
                 (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (-2.0, -22.0, 0.0)), (6, (4.0, -2.0, 0.0)), (7, (7.0, 10.0, -1.0)),
                  (10, (9.0, 18.0, -2.0)), (17, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0)), (3, foot(ctx, "l", *L0))]
                  + step(ctx, "l", L0, L1, 3, 7, height=0.025)[1:] + [(11, foot(ctx, "l", *L1))]
                  + step(ctx, "l", L1, L0, 11, 16, height=0.02)[1:] + [(17, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (5, foot(ctx, "r", *R0)),
                   (8, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-14.0)),
                   (11, foot(ctx, "r", -0.07, 0.05, -12.0, pitch=-12.0)), (15, foot(ctx, "r", *R0))],
        "sh_hand": [(0, SH_GUARD["sh_hand"]), (4, (0.06, -0.16, -0.04)), (6, (0.07, -0.15, -0.05)),
                    (8, (0.11, -0.10, -0.07)), (11, (0.10, -0.10, -0.08)), (17, SH_GUARD["sh_hand"])],
        "sh_face": [(0, SH_GUARD["sh_face"]), (4, (0.15, -0.98, 0.1)), (8, (0.75, -0.65, 0.05)),
                    (11, (0.7, -0.7, 0.05)), (17, SH_GUARD["sh_face"])],
    }
    sw = {
        "sw_w": [(0, 0.0), (2, 1.0), (12, 1.0), (16, 0.0)],
        "sw_theta": [(0, 120.0), (3, 35.0), (4, 30.0), (6, 70.0), (7, 100.0), (9, 140.0), (11, 152.0), (16, 135.0)],
        "sw_cock": [(0, 0.0), (3, 90.0), (4, 96.0), (6, 55.0), (7, 0.0), (9, -18.0), (11, -22.0), (16, 0.0)],
        "sw_r": [(0, m(0.32)), (3, m(0.17)), (4, m(0.16)), (6, m(0.27)), (7, m(0.36)), (9, m(0.34)), (11, m(0.32)),
                 (16, m(0.32))],
        "sw_tilt": 55.0,
    }
    return sword_swing_state(ctx, name, base, keys, sw)


AUTHORS.update({
    "idle": author_idle,
    "walk": lambda ctx: author_sword_gait(ctx, "walk"),
    "run": lambda ctx: author_sword_gait(ctx, "run"),
    "sprint": lambda ctx: author_sword_gait(ctx, "sprint"),
    "attack": author_attack,
})


def author_crouch_idle(ctx):
    """Crouched behind the shield, the sword upright before the face; breathing,
    the weight easing from foot to foot, the eyes over the shield's rim."""
    name = "crouch_idle"
    N = ST.frames(name)
    base = dict(sword_stance(ctx, crouch=True), **SW_UPRIGHT, **SH_CROUCH)

    def extra(P, f):
        breathing(P, f, N, amp=1.0, sway=0.8)
        t = two * f / N
        sh = P["sh_hand"]
        P["sh_hand"] = (sh[0], sh[1], sh[2] + 0.004 * math.sin(t + 0.7))
        a = Vector(P["w_axis"])
        P["w_axis"] = tuple(rot('Y', 3.0 * math.sin(t + 1.2)) @ a)
    st = State(ctx, name, base, {}, extra)
    frames, _, _ = st.build()
    return frames, None, None


def crouch_carry(phi):
    P = dict(SW_UPRIGHT, **SH_CROUCH)
    g = P["w_grip"]
    P["w_grip"] = (g[0], g[1], g[2] + bounce(phi, 0.004))
    sh = P["sh_hand"]
    P["sh_hand"] = (sh[0], sh[1], sh[2] + bounce(phi, 0.004, 0.14))
    return P


def author_crouch_walk(ctx, name):
    g = gait(MV.CROUCH_GAITS[name], width=0.058 if name == "crouch_walk" else 0.054)
    frames, _, _ = armed_gait(ctx, name, g, crouch_carry)
    return frames, None, None


def author_spin_attack(ctx):
    """A spinning cut: turned away to the right with the sword drawn back low,
    the weight onto the left foot, a full turn on its ball with the right foot
    carried round and the sword out flat at arm's length at chest height, the
    shield tucked in; the turn finishes in a cut across to the left, and back to
    the guard."""
    name = "spin_attack"
    N = ST.frames(name)
    S0 = sword_stance(ctx)
    base = dict(S0, **SW_GUARD, **SH_GUARD)
    base["feet_world"] = True
    base["look"] = 0.0
    L0 = (0.062, -0.06, 8.0)
    R0 = (-0.07, 0.05, -24.0)
    spin_k = [(0, 0.0), (4, -45.0), (6, -30.0), (9, 40.0), (12, 150.0), (15, 260.0), (17, 330.0), (18.5, 356.0),
              (19, 360.0), (23, 360.0)]
    keys = {
        "spin": spin_k,
        "hips": [(0, S0["hips"]), (4, (-0.02, 0.012, 0.03, -9.0, 2.0, 3.0)), (7, (0.035, -0.04, 0.045, -9.0, -3.0, 0.0)),
                 (17, (0.04, -0.045, 0.045, -9.0, -3.0, 0.0)), (20, (0.01, 0.0, 0.035, -9.0, 0.0, 3.0)),
                 (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (4.0, -22.0, 0.0)), (7, (0.0, 6.0, 0.0)), (17, (-2.0, 8.0, 0.0)),
                  (20, (6.0, 24.0, 0.0)), (23, S0["spine"])],
        "head": [(0, (-1.5, 0.0, 0.0)), (4, (-2.0, 18.0, 0.0)), (8, (-3.0, 20.0, 0.0)), (17, (-3.0, 20.0, 0.0)),
                 (20, (-2.0, -10.0, 0.0)), (23, (-1.5, 0.0, 0.0))],
        "sh_hand": [(0, SH_GUARD["sh_hand"]), (5, (0.04, -0.12, -0.02)), (17, (0.04, -0.12, -0.02)),
                    (23, SH_GUARD["sh_hand"])],
        "sh_face": [(0, SH_GUARD["sh_face"]), (5, (0.6, -0.8, 0.1)), (17, (0.6, -0.8, 0.1)), (23, SH_GUARD["sh_face"])],
    }
    T = Track(N, False, spin=spin_k)

    def feet(P, f):
        spin_feet(ctx, P, f, T("spin", f), L0, R0, 19)
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (20, 1.0), (23, 0.0)],
        "sw_theta": [(0, 130.0), (4, 5.0), (7, 40.0), (16, 55.0), (18, 110.0), (20, 165.0), (23, 150.0)],
        "sw_cock": [(0, 0.0), (4, 60.0), (7, 0.0), (16, -5.0), (18, -10.0), (20, -20.0), (23, 0.0)],
        "sw_r": [(0, m(0.32)), (4, m(0.24)), (7, m(0.36)), (17, m(0.36)), (20, m(0.32)), (23, m(0.32))],
        "sw_cone": [(0, 30.0), (4, 30.0), (7, 8.0), (17, 8.0), (20, 18.0), (23, 30.0)],
    }
    keys.update(sw)
    port = {k: base[k] for k in ("w_grip", "w_axis", "w_face")}

    def extra(P, f):
        feet(P, f)
        w = P.get("sw_w", 0.0)
        if w > 0.0:
            Q = dict(P)
            Q["sw_pivot"] = R_SHOULDER
            apply_swing(Q)
            mix_weapon(P, port, Q, smooth(w))
            P["w_frame"] = "chest_level"
        for k in [k for k in P if k.startswith("sw_")]:
            del P[k]
    st = State(ctx, name, base, keys, extra)
    frames, _, _ = st.build()
    return frames, None, None


def author_parry(ctx):
    """A hanging parry: the sword hand snaps up above the right temple, the
    blade slanting down across in front of the head with the edge turned up to
    meet a blow from above; the right foot gives half a step back and the knees
    take the weight; the blow is turned off to the left, and back to the guard."""
    name = "parry"
    S0 = sword_stance(ctx)
    base = dict(S0, **SW_GUARD, **SH_GUARD)
    R0 = (-0.07, 0.05, -24.0)
    R1 = (-0.075, 0.10, -26.0)
    hang = dict(w_grip=(-0.10, -0.12, 0.15), w_axis=(0.75, -0.35, -0.56), w_face=(0.2, -0.5, 0.84))
    turn = dict(w_grip=(-0.06, -0.14, 0.12), w_axis=(0.85, -0.45, -0.28), w_face=(0.25, -0.55, 0.8))
    G = SW_GUARD
    keys = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.03, -12.0, 0.0, 0.0)), (5, (0.0, 0.03, 0.05, -12.0, 0.0, 2.0)),
                 (9, (0.0, 0.015, 0.04, -4.0, 0.0, 3.0)), (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (-4.0, -8.0, 0.0)), (5, (0.0, -8.0, 0.0)), (9, (3.0, 6.0, 0.0)),
                  (17, S0["spine"])],
        "head": [(0, (-1.5, 0.0, 0.0)), (3, (-10.0, 0.0, 0.0)), (9, (-5.0, 0.0, 0.0)), (17, (-1.5, 0.0, 0.0))],
        "foot_r": [(0, foot(ctx, "r", *R0))] + step(ctx, "r", R0, R1, 1, 4, height=0.02)[1:]
                  + [(11, foot(ctx, "r", *R1))] + step(ctx, "r", R1, R0, 11, 16, height=0.02)[1:]
                  + [(17, foot(ctx, "r", *R0))],
        "w_grip": [(0, G["w_grip"]), (2, (-0.12, -0.08, 0.02)), (3, hang["w_grip"]), (5, (-0.10, -0.115, 0.14)),
                   (8, turn["w_grip"]), (10, turn["w_grip"]), (13, (-0.11, -0.12, -0.04)), (17, G["w_grip"])],
        "w_axis": [(0, G["w_axis"]), (2, (0.5, -0.5, 0.7)), (3, hang["w_axis"]), (5, hang["w_axis"]),
                   (8, turn["w_axis"]), (10, turn["w_axis"]), (13, (0.3, -0.8, -0.5)), (17, G["w_axis"])],
        "w_face": [(0, G["w_face"]), (2, (0.0, -0.6, 0.8)), (3, hang["w_face"]), (10, turn["w_face"]),
                   (13, (0.0, 0.4, -0.9)), (17, G["w_face"])],
        "sh_hand": [(0, SH_GUARD["sh_hand"]), (3, (0.07, -0.15, -0.02)), (10, (0.07, -0.15, -0.03)),
                    (17, SH_GUARD["sh_hand"])],
    }
    st = State(ctx, name, base, keys)
    frames, _, _ = st.build()
    return frames, None, None


# the shield up: a step forward onto the left foot, knees bent, the left side
# turned to the front; the shield's rim at the chin, its face forward; the
# sword cocked high on the right, its point forward over the shield
SH_UP = dict(sh_frame="chest_level", sh_hand=(-0.015, -0.16, 0.0), sh_face=(0.10, -0.99, 0.08))
SW_HIGH = dict(w_frame="chest_level", w_grip=(-0.12, -0.04, 0.06), w_axis=(0.20, -0.95, -0.22),
               w_face=(0.0, 0.0, -1.0))


def shield_stance(ctx):
    S = stance(ctx, 0.07, -0.10, 6.0, -0.08, 0.08, -32.0)
    return dict(S, hips=(0.0, 0.012, 0.05, -20.0, 0.0, 5.0), spine=(5.0, -6.0, 0.0), neck=(-2.0, 0.0, 0.0),
                head=(-5.0, 0.0, 0.0), look=1.0, **SH_UP, **SW_HIGH)


def author_shield_ready(ctx):
    """Behind the shield (the Viking-age guard): the shield out in front, rim at
    the chin, the sword cocked high on the right with its point over the shield;
    knees bent, the left foot forward; breathing, the shield riding a little."""
    name = "shield_ready"
    N = ST.frames(name)
    base = shield_stance(ctx)

    def extra(P, f):
        breathing(P, f, N, amp=1.1, sway=0.6)
        t = two * f / N
        sh = P["sh_hand"]
        P["sh_hand"] = (sh[0], sh[1] + 0.004 * math.sin(t + 1.0), sh[2] + 0.005 * math.sin(t + 0.4))
    st = State(ctx, name, base, {}, extra)
    frames, _, _ = st.build()
    return frames, None, None


def author_shield_bash(ctx):
    """From behind the shield: the left foot steps in and the hips and shoulder
    drive the shield forward in a short punch - the body behind it, not just the
    arm - a beat on contact, and back behind it."""
    name = "shield_bash"
    S0 = shield_stance(ctx)
    L0 = (0.07, -0.10, 6.0)
    L1 = (0.075, -0.20, 4.0)
    R0 = (-0.08, 0.08, -32.0)
    keys = {
        "hips": [(0, S0["hips"]), (2, (0.0, 0.025, 0.055, -16.0, 0.0, 3.0)), (6, (0.006, -0.06, 0.065, -28.0, -1.0, 10.0)),
                 (9, (0.006, -0.065, 0.065, -28.0, -1.0, 10.0)), (19, S0["hips"])],
        "spine": [(0, S0["spine"]), (2, (2.0, -2.0, 0.0)), (6, (10.0, -12.0, 0.0)), (9, (10.0, -12.0, 0.0)),
                  (19, S0["spine"])],
        "foot_l": [(0, foot(ctx, "l", *L0))] + step(ctx, "l", L0, L1, 1, 5, height=0.03)[1:]
                  + [(11, foot(ctx, "l", *L1))] + step(ctx, "l", L1, L0, 11, 17, height=0.025)[1:]
                  + [(19, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (4, foot(ctx, "r", *R0)),
                   (6, foot(ctx, "r", -0.08, 0.08, -26.0, pitch=-20.0)),
                   (10, foot(ctx, "r", -0.08, 0.08, -26.0, pitch=-16.0)), (15, foot(ctx, "r", *R0))],
        "sh_hand": [(0, SH_UP["sh_hand"]), (2, (-0.01, -0.145, 0.005)), (6, (-0.02, -0.215, 0.0)),
                    (9, (-0.02, -0.21, 0.0)), (19, SH_UP["sh_hand"])],
        "sh_face": [(0, SH_UP["sh_face"]), (6, (0.05, -0.99, 0.05)), (19, SH_UP["sh_face"])],
    }
    st = State(ctx, name, S0, keys)
    frames, _, _ = st.build()
    return frames, None, None


def author_jump(ctx):
    """The jump with sword and shield: the shield kept in front, lifted in the
    air; the sword arm draws back in the crouch, drives forward and up for the
    take-off and is held out for balance in the air, the point forward and
    down, and comes down with the landing."""
    T = Track(ST.frames("jump"), False,
              sw=[(0, (-0.105, -0.10, -0.13)), (4, (-0.11, -0.02, -0.12)), (7, (-0.12, -0.16, -0.02)),
                  (12, (-0.14, -0.13, 0.0)), (19, (-0.14, -0.13, -0.01)), (22, (-0.12, -0.12, -0.09)),
                  (24, (-0.11, -0.11, -0.12)), (26, (-0.105, -0.10, -0.13))],
              ax=[(0, (0.10, -0.80, -0.58)), (4, (0.10, -0.55, -0.83)), (8, (0.15, -0.85, -0.50)),
                  (20, (0.2, -0.85, -0.48)), (26, (0.10, -0.80, -0.58))])

    def hold(f):
        dz = jump_rise(f)
        P = dict(SW_GUARD, **SH_GUARD)
        P["w_grip"] = T("sw", f)
        a = Vector(T("ax", f)).normalized()
        P["w_axis"] = tuple(a)
        k = Vector((0.0, 0.58, -0.80))
        P["w_face"] = tuple((k - a * k.dot(a)).normalized())
        sh = SH_GUARD["sh_hand"]
        P["sh_hand"] = (sh[0], sh[1] - 0.6 * max(0.0, dz), sh[2] + 1.4 * dz)
        return P
    frames, _, _ = stance_jump(ctx, "jump", hold)
    return frames, None, None


AUTHORS.update({
    "jump": author_jump,
    "crouch_idle": author_crouch_idle,
    "crouch_walk": lambda ctx: author_crouch_walk(ctx, "crouch_walk"),
    "crouch_walk_fast": lambda ctx: author_crouch_walk(ctx, "crouch_walk_fast"),
    "spin_attack": author_spin_attack,
    "parry": author_parry,
    "shield_ready": author_shield_ready,
    "shield_bash": author_shield_bash,
})


# ================================================================== the bow
# Carried in the hand: the left fist in front of the left hip, the bow
# upright (the upper limb a little forward), its back to the front - the way an
# archer stands waiting - never slung back over the shoulder. Drawing, she
# turns side-on into a wide power stance, the feet well apart and turned out,
# the bow arm straight at the target, and the string comes back to the corner
# of the mouth.
BOW_ANCHOR = (-0.022, -0.072, 0.012)           # the right corner of the mouth, in the head's frame
BOW_REST = dict(w_frame="chest_level", w_grip=(0.095, -0.10, -0.14), w_axis=(0.08, -0.25, 0.96),
                w_face=(0.25, -0.97, 0.0))
BOW_RUN = dict(BOW_REST, w_grip=(0.10, -0.09, -0.14), w_axis=(0.10, -0.70, 0.71), w_face=(0.15, -0.7, -0.7))
BOW_CROUCH = dict(BOW_REST, w_grip=(0.10, -0.12, -0.13), w_axis=(0.10, -0.55, 0.83), w_face=(0.2, -0.8, -0.55))
# at full draw: from the left shoulder, straight at the target, the bow upright
# with a slight cant, its back to the target
BOW_AIM = dict(w2_frame="shoulder_l_level", w2_grip=(-0.02, -0.215, 0.05), w2_axis=(-0.12, -0.03, 0.99),
               w2_face=(0.0, -1.0, 0.0), pole_frame="level", pole_r=(0.7, 0.6, 0.5), polew_r=4.0,
               pole_l=(0.55, 0.0, -0.83), polew_l=0.6)
REST_ARM = (2.5, 13.0, SA.IDLE_ADDUCT, 0.0, 0.0)


def bow_stance(ctx, crouch=False):
    S = stance(ctx, 0.06, -0.04, 10.0, -0.07, 0.03, -14.0)
    d = dict(S, hips=(0.0, 0.004, 0.006, -5.0, 0.0, 1.5), spine=(1.0, -2.0, 0.0), neck=(-1.0, 0.0, 0.0),
             head=(-1.5, 0.0, 0.0), look=1.0, arm_r=REST_ARM, fist_r=0.4, fist_l=1.0, **BOW_REST)
    if crouch:
        d.update(stance(ctx, 0.075, -0.09, 8.0, -0.085, 0.085, -28.0))
        d.update(hips=(0.0, 0.035, 0.150, -6.0, 0.0, 14.0), spine=(12.0, -2.0, 0.0), neck=(-6.0, 0.0, 0.0),
                 head=(-12.0, 0.0, 0.0), arm_r=(-12.0, 30.0, 70.0, 0.0, 0.0), **BOW_CROUCH)
    return d


def power_stance(ctx, crouch=False):
    """Side-on to the target, the feet wide and turned out."""
    if crouch:
        S = stance(ctx, 0.04, -0.19, -48.0, -0.04, 0.17, -116.0)
        return dict(S, hips=(0.0, 0.004, 0.15, -74.0, 0.0, 10.0), spine=(6.0, -14.0, -2.0))
    S = stance(ctx, 0.035, -0.17, -50.0, -0.035, 0.155, -112.0)
    return dict(S, hips=(0.0, 0.004, 0.04, -76.0, 0.0, 1.0), spine=(1.0, -12.0, -3.0))


def author_bow_idle(ctx, name="bow_idle", crouch=False):
    N = ST.frames(name)
    base = bow_stance(ctx, crouch)

    def extra(P, f):
        breathing(P, f, N, sway=1.0)
        t = two * f / N
        a = P["arm_r"]
        P["arm_r"] = (a[0] + 2.0 * math.sin(t + 1.9), a[1] + 2.0 * math.sin(t + 0.8), a[2], a[3], a[4])
        ax = Vector(P["w_axis"])
        P["w_axis"] = tuple(rot('X', 3.0 * math.sin(t + 0.5)) @ ax)
    st = State(ctx, name, base, {}, extra)
    frames, slides, _ = st.build()
    return frames, extras_for(name, N, slides), None


def bow_carry(rest, run=False):
    def carry(phi):
        P = dict(rest)
        a = math.cos(two * (phi - 0.06))           # + the left arm forward
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] - (0.03 if run else 0.015) * a, g[2] + bounce(phi, 0.006 if run else 0.004))
        ax = Vector(P["w_axis"])
        P["w_axis"] = tuple(rot('X', (6.0 if run else 3.0) * a) @ ax)
        P["fist_l"] = 1.0
        return P
    return carry


BOW_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.040),
    "run": gait(SA.GAITS["run"], width=0.026),
    "sprint": gait(SA.GAITS["sprint"], width=0.020),
}


def author_bow_gait(ctx, name, g, rest, run=False):
    frames, slides, _ = armed_gait(ctx, name, g, bow_carry(rest, run))
    return frames, extras_for(name, ST.frames(name), slides), None


def draw_keys(ctx, N, crouch):
    """The draw: an arrow from the hip, nocked as she turns side-on into the
    power stance and the bow comes up; set, drawn with the back to the anchor
    at the mouth, held."""
    B = bow_stance(ctx, crouch)
    S = power_stance(ctx, crouch)
    L0, R0 = B["foot_l"], B["foot_r"]
    L1, R1 = S["foot_l"], S["foot_r"]
    lift = 0.022
    k = {
        "foot_l": [(0, L0), (2, L0), (3.5, vlerp(L0, L1, 0.25)[:4] + (lift,)), (5, vlerp(L0, L1, 0.8)[:4] + (lift * 0.4,)),
                   (6, L1), (N - 1, L1)],
        "foot_r": [(0, R0), (4, R0), (5.5, vlerp(R0, R1, 0.3)[:3] + (-12.0, lift)), (7, vlerp(R0, R1, 0.85)[:4] + (lift * 0.4,)),
                   (8, R1), (N - 1, R1)],
        "hips": [(0, B["hips"]), (3, vlerp(B["hips"], S["hips"], 0.2)), (8, S["hips"]), (N - 1, S["hips"])],
        "spine": [(0, B["spine"]), (8, S["spine"]), (N - 1, S["spine"])],
        "head": [(0, B["head"]), (8, (1.0, 0.0, 2.0)), (N - 1, (2.0, 0.0, 3.0))],
        "w2_mix": [(0, 0.0), (6, 0.0), (11, 1.0), (N - 1, 1.0)],
        "aim": [(0, 0.0), (8, 0.0), (11, 1.0), (N - 1, 1.0)],
        "arm_r": [(0, B["arm_r"]), (3, (24.0, 34.0, 76.0, 0.0, 0.0)), (5, (8.0, 60.0, 74.0, 2.0, 0.0)),
                  (8, (-40.0, 96.0, 62.0, 4.0, 4.0)), (N - 1, (-40.0, 96.0, 62.0, 4.0, 4.0))],
        "fist_r": [(0, 0.4), (3, 0.4), (4, 0.9), (8, 0.8), (10, 0.65), (N - 1, 0.65)],
        "nock": [(0, 0.0), (7, 0.0), (9, 1.0), (N - 1, 1.0)],
        "draw": [(0, 0.0), (9, 0.0), (11, 0.12), (17, 0.92), (19, 1.0), (N - 1, 1.0)],
    }
    arrow = [1.0 if f >= 8 else 0.0 for f in range(N)]
    return k, arrow


def author_bow_draw(ctx, name="bow_draw", crouch=False):
    N = ST.frames(name)
    base = dict(bow_stance(ctx, crouch), **BOW_AIM)
    k, arrow = draw_keys(ctx, N, crouch)

    def extra(P, f):
        # aiming: a slow, small settling of the bow arm
        if f >= 19:
            g = P["w2_grip"]
            P["w2_grip"] = (g[0] + 0.002 * math.sin(f * 0.9), g[1], g[2] + 0.002 * math.sin(f * 0.7 + 1.0))
    st = State(ctx, name, base, k, extra)
    frames, slides, _ = st.build()
    return frames, extras_for(name, N, slides, arrow=arrow), None


def author_bow_fire(ctx, name="bow_fire", crouch=False):
    """The loose: the string snaps forward and the arrow is gone; the drawing
    hand, its fingers relaxing open, slides straight back past the jaw to the
    neck, the bow arm stays up while the bow tips forward in the hand - a held
    follow-through - then the bow comes down and she turns back to the front."""
    N = ST.frames(name)
    B = bow_stance(ctx, crouch)
    S = power_stance(ctx, crouch)
    base = dict(B, **BOW_AIM)
    k = {
        "foot_l": [(0, S["foot_l"]), (10, S["foot_l"]), (12, vlerp(S["foot_l"], B["foot_l"], 0.5)[:4] + (0.02,)),
                   (14, B["foot_l"]), (N - 1, B["foot_l"])],
        "foot_r": [(0, S["foot_r"]), (11, S["foot_r"]), (13, vlerp(S["foot_r"], B["foot_r"], 0.5)[:4] + (0.02,)),
                   (15, B["foot_r"]), (N - 1, B["foot_r"])],
        "hips": [(0, S["hips"]), (2, vadd(S["hips"], (0.0, 0.004, 0.0, -2.0, 0.0, -1.0))), (9, S["hips"]),
                 (15, B["hips"]), (N - 1, B["hips"])],
        "spine": [(0, S["spine"]), (9, S["spine"]), (15, B["spine"]), (N - 1, B["spine"])],
        "head": [(0, (2.0, 0.0, 3.0)), (9, (2.0, 0.0, 3.0)), (15, B["head"]), (N - 1, B["head"])],
        "w2_mix": [(0, 1.0), (9, 1.0), (15, 0.0), (N - 1, 0.0)],
        "w2_axis": [(0, BOW_AIM["w2_axis"]), (1, BOW_AIM["w2_axis"]), (3, (-0.10, -0.30, 0.95)),
                    (9, (-0.10, -0.30, 0.95)), (N - 1, (-0.10, -0.30, 0.95))],
        "aim": [(0, 1.0), (1, 1.0), (3, 0.0), (N - 1, 0.0)],
        "nock": [(0, 1.0), (0.6, 0.0), (N - 1, 0.0)],
        "draw": [(0, 1.0), (0.6, 0.0), (N - 1, 0.0)],
        "rh_frame": "anchor",
        "rh_grip": [(0, (0.0, 0.008, 0.0)), (1, (-0.012, 0.045, -0.004)), (3, (-0.025, 0.075, -0.012)),
                    (9, (-0.026, 0.08, -0.014)), (N - 1, (-0.026, 0.08, -0.014))],
        "rh_axis": (0.0, 0.0, 1.0),
        "rh_face": [(0, (0.0, -1.0, 0.0)), (3, (-0.3, -0.9, -0.3)), (N - 1, (-0.3, -0.9, -0.3))],
        "hand2": [(0, 1.0), (9, 1.0), (14, 0.0), (N - 1, 0.0)],
        "arm_r": [(0, (-40.0, 96.0, 62.0, 4.0, 4.0)), (10, (-30.0, 100.0, 60.0, 4.0, 4.0)), (14, (0.0, 30.0, 72.0, 0.0, 0.0)),
                  (N - 1, B["arm_r"])],
        "fist_r": [(0, 0.65), (2, 0.15), (10, 0.2), (N - 1, 0.4)],
    }
    st = State(ctx, name, base, k)
    frames, slides, _ = st.build()
    return frames, extras_for(name, N, slides, arrow=[0.0] * N), None


def author_bow_block(ctx):
    """The bow held across in front in both hands, the left at the grip and the
    right up on the upper limb, braced in a low stance to fend off; breathing."""
    name = "bow_block"
    N = ST.frames(name)
    S = stance(ctx, 0.07, -0.09, 6.0, -0.08, 0.08, -30.0)
    base = dict(bow_stance(ctx), **S)
    base.update(hips=(0.0, 0.015, 0.05, -16.0, 0.0, 5.0), spine=(5.0, -4.0, 0.0), head=(-5.0, 0.0, 0.0),
                w_frame="chest_level", w_grip=(0.07, -0.16, -0.05), w_axis=(-0.55, -0.15, 0.82),
                w_face=(0.0, -1.0, 0.0), limb=1.0, limb_at=m(0.30), fist_r=1.0)

    def extra(P, f):
        breathing(P, f, N, amp=1.1, sway=0.5)
    st = State(ctx, name, base, {}, extra)
    frames, slides, _ = st.build()
    return frames, extras_for(name, N, slides), None


def author_bow_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.058, arm=8.0, arm_bias=-8.0)
    frames, slides, _ = armed_gait(ctx, "bow_crouch_walk", g, bow_carry(BOW_CROUCH))
    return frames, extras_for("bow_crouch_walk", ST.frames("bow_crouch_walk"), slides), None


def author_bow_jump(ctx):
    T = Track(ST.frames("jump"), False, arm=MV.JUMP_FREE_ARM)

    def hold(f):
        dz = jump_rise(f)
        P = dict(BOW_REST)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] - 0.3 * max(0.0, dz), g[2] + dz)
        P["arm_r"] = T("arm", f)
        return P
    return stance_jump(ctx, "bow_jump", hold)


AUTHORS.update({
    "bow_idle": author_bow_idle,
    "bow_crouch_idle": lambda ctx: author_bow_idle(ctx, "bow_crouch_idle", crouch=True),
    "bow_walk": lambda ctx: author_bow_gait(ctx, "bow_walk", BOW_GAITS["walk"], BOW_REST),
    "bow_run": lambda ctx: author_bow_gait(ctx, "bow_run", BOW_GAITS["run"], BOW_RUN, run=True),
    "bow_sprint": lambda ctx: author_bow_gait(ctx, "bow_sprint", BOW_GAITS["sprint"], BOW_RUN, run=True),
    "bow_crouch_walk": author_bow_crouch_walk,
    "bow_draw": author_bow_draw,
    "bow_fire": author_bow_fire,
    "bow_crouch_draw": lambda ctx: author_bow_draw(ctx, "bow_crouch_draw", crouch=True),
    "bow_crouch_fire": lambda ctx: author_bow_fire(ctx, "bow_crouch_fire", crouch=True),
    "bow_block": author_bow_block,
    "bow_jump": author_bow_jump,
})


# ================================================================== the crossbow
# Carried at the low ready - the butt tucked under the right arm, the bow end
# down in front and to the left (where the arms reach it), the right hand on
# the wrist of the stock and the left under the fore-stock - so it comes up to
# the shoulder in one movement. Aimed as a shooter aims: bladed to the target,
# the left foot leading, the butt in the shoulder pocket and the cheek down on
# the stock, the support hand pressing it back into the shoulder, the right
# elbow in close; a short kick at the shot, held, then lowered.
XB_READY = dict(w_frame="chest_level", w_grip=(-0.04, -0.11, -0.06), w_axis=(0.55, -0.60, -0.58),
                w_face=(0.0, 0.0, 1.0), pull=XB_PULL, fore=m(0.32))
XB_RUN = dict(XB_READY, w_grip=(-0.035, -0.10, -0.05), w_axis=(0.55, -0.50, -0.67))
XB_SHOULDER = dict(w2_frame="shoulder_r_level", w2_grip=(0.012, -0.182, 0.02), w2_axis=(0.0, -1.0, 0.0),
                   w2_face=(0.0, 0.0, 1.0))


def xbow_stance(ctx, crouch=False):
    S = stance(ctx, 0.06, -0.06, 6.0, -0.07, 0.05, -24.0)
    d = dict(S, hips=(0.0, 0.006, 0.018, -10.0, 0.0, 3.0), spine=(3.0, -3.0, 0.0), neck=(-1.0, 0.0, 0.0),
             head=(-2.0, 0.0, 0.0), look=1.0, **XB_READY)
    if crouch:
        d.update(stance(ctx, 0.075, -0.09, 8.0, -0.085, 0.085, -28.0))
        d.update(hips=(0.0, 0.035, 0.150, -10.0, 0.0, 14.0), spine=(12.0, -3.0, 0.0), neck=(-6.0, 0.0, 0.0),
                 head=(-12.0, 0.0, 0.0), w_grip=(-0.04, -0.12, -0.05), w_axis=(0.55, -0.65, -0.52))
    return d


def aim_stance(ctx, crouch=False):
    """Bladed to the target, the left foot leading and pointing at it, the feet
    shoulder-width apart, the weight a little forward."""
    if crouch:
        S = stance(ctx, 0.05, -0.12, -8.0, -0.075, 0.10, -62.0)
        return dict(S, hips=(0.0, 0.03, 0.15, -30.0, 0.0, 12.0), spine=(6.0, -10.0, 0.0))
    S = stance(ctx, 0.045, -0.10, -10.0, -0.065, 0.08, -60.0)
    return dict(S, hips=(0.0, -0.004, 0.03, -30.0, 0.0, 5.0), spine=(4.0, -10.0, 0.0))


def author_crossbow_idle(ctx, name="crossbow_idle", crouch=False):
    N = ST.frames(name)
    base = xbow_stance(ctx, crouch)

    def extra(P, f):
        breathing(P, f, N, sway=0.8)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides), axes


def xbow_carry(ready):
    def carry(phi):
        P = dict(ready)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + bounce(phi, 0.006, 0.1))
        return P
    return carry


XB_GAITS = {
    "walk": gait(SA.GAITS["walk"], width=0.040, arm=4.0, yaw=5.0, counter=0.5, lean=4.0),
    "run": gait(SA.GAITS["run"], width=0.026, arm=6.0, yaw=6.0, counter=0.5, lean=11.0),
    "sprint": gait(SA.GAITS["sprint"], width=0.020, arm=8.0, yaw=7.0, counter=0.5, lean=16.0),
}


def author_crossbow_gait(ctx, name, g, ready):
    frames, slides, axes = armed_gait(ctx, name, g, xbow_carry(ready))
    return frames, extras_for(name, ST.frames(name), slides), axes


def author_crossbow_fire(ctx, name="crossbow_fire", crouch=False):
    """Up into the shoulder in one movement as she blades to the target, the
    cheek down on the stock; a breath held, the shot - the bolt gone, a short
    kick up and back that the stance soaks up - held a moment; lowered to the
    ready, and the left hand fetches a bolt from the hip and lays it in."""
    N = ST.frames(name)
    B = xbow_stance(ctx, crouch)
    S = aim_stance(ctx, crouch)
    base = dict(B, **XB_SHOULDER, pole_frame="level", pole_r=(-0.35, 0.3, -0.89), polew_r=1.0,
                pole_l=(0.15, 0.0, -1.0), polew_l=1.0)
    lift = 0.02
    L0, R0, L1, R1 = B["foot_l"], B["foot_r"], S["foot_l"], S["foot_r"]
    k = {
        "foot_l": [(0, L0), (1, L0), (2.5, vlerp(L0, L1, 0.3)[:4] + (lift,)), (4, L1), (16, L1),
                   (18, vlerp(L1, L0, 0.5)[:4] + (lift,)), (20, L0), (N - 1, L0)],
        "foot_r": [(0, R0), (2, R0), (3.5, vlerp(R0, R1, 0.5)[:3] + (-10.0, lift * 0.7)), (5, R1), (16, R1),
                   (17.5, vlerp(R1, R0, 0.5)[:3] + (-10.0, lift * 0.7)), (19, R0), (N - 1, R0)],
        "hips": [(0, B["hips"]), (6, S["hips"]), (10, S["hips"]), (11, vadd(S["hips"], (0.0, 0.004, 0.0, 0.0, 0.0, -1.5))),
                 (14, S["hips"]), (16, S["hips"]), (21, B["hips"]), (N - 1, B["hips"])],
        "spine": [(0, B["spine"]), (6, S["spine"]), (10, S["spine"]), (11, vadd(S["spine"], (-2.0, 0.0, 0.0))),
                  (14, S["spine"]), (16, S["spine"]), (21, B["spine"]), (N - 1, B["spine"])],
        "head": [(0, B["head"]), (6, (12.0, 0.0, -9.0)), (16, (12.0, 0.0, -9.0)), (21, B["head"]), (N - 1, B["head"])],
        "neck": [(0, B["neck"]), (6, (4.0, 0.0, -4.0)), (16, (4.0, 0.0, -4.0)), (21, B["neck"]), (N - 1, B["neck"])],
        "w2_mix": [(0, 0.0), (6, 1.0), (16, 1.0), (21, 0.0), (N - 1, 0.0)],
        "w2_axis": [(0, XB_SHOULDER["w2_axis"]), (10, XB_SHOULDER["w2_axis"]), (11, (0.0, -0.99, 0.08)),
                    (14, XB_SHOULDER["w2_axis"]), (N - 1, XB_SHOULDER["w2_axis"])],
        "w2_grip": [(0, XB_SHOULDER["w2_grip"]), (10, XB_SHOULDER["w2_grip"]), (11, (0.012, -0.176, 0.024)),
                    (14, XB_SHOULDER["w2_grip"]), (N - 1, XB_SHOULDER["w2_grip"])],
        # the reload: the left hand off the stock to the hip for a bolt, and back
        "hand2": [(0, 1.0), (21, 1.0), (22.5, 0.0), (25.5, 0.0), (27.5, 1.0), (N - 1, 1.0)],
        "arm_l": [(0, REST_ARM), (21, (-10.0, 60.0, 62.0, 0.0, 4.0)), (23, (6.0, 40.0, 58.0, 0.0, 8.0)),
                  (25, (-24.0, 80.0, 56.0, 0.0, 8.0)), (N - 1, (-24.0, 80.0, 56.0, 0.0, 8.0))],
        "fist_l": [(0, 1.0), (21, 1.0), (22.5, 0.5), (23.5, 0.9), (N - 1, 1.0)],
    }
    bolt = [0.0 if 10 <= f < 26 else 1.0 for f in range(N)]
    st = State(ctx, name, base, k)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides, bolt=bolt), axes


def author_crossbow_block(ctx):
    """The crossbow held up across the chest at the high port, both hands on
    it, to fend off; a low stance, breathing."""
    name = "crossbow_block"
    N = ST.frames(name)
    S = stance(ctx, 0.07, -0.09, 6.0, -0.08, 0.08, -30.0)
    base = dict(xbow_stance(ctx), **S)
    base.update(hips=(0.0, 0.015, 0.05, -14.0, 0.0, 5.0), spine=(5.0, -4.0, 0.0), head=(-4.0, 0.0, 0.0),
                w_frame="chest_level", w_grip=(-0.07, -0.13, -0.03), w_axis=(0.62, -0.12, 0.78),
                w_face=(0.0, -1.0, 0.0), fore=m(0.33))

    def extra(P, f):
        breathing(P, f, N, amp=1.1, sway=0.5)
    st = State(ctx, name, base, {}, extra)
    frames, slides, axes = st.build()
    return frames, extras_for(name, N, slides), axes


def author_crossbow_crouch_walk(ctx):
    g = gait(MV.CROUCH_GAITS["crouch_walk"], width=0.058, arm=4.0, counter=0.5)
    ready = dict(XB_READY, w_grip=(-0.04, -0.12, -0.05), w_axis=(0.55, -0.65, -0.52))
    frames, slides, axes = armed_gait(ctx, "crossbow_crouch_walk", g, xbow_carry(ready))
    return frames, extras_for("crossbow_crouch_walk", ST.frames("crossbow_crouch_walk"), slides), axes


def author_crossbow_jump(ctx):
    def hold(f):
        dz = jump_rise(f)
        P = dict(XB_READY)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] - 0.3 * max(0.0, dz), g[2] + dz)
        return P
    return stance_jump(ctx, "crossbow_jump", hold)


AUTHORS.update({
    "crossbow_idle": author_crossbow_idle,
    "crossbow_crouch_idle": lambda ctx: author_crossbow_idle(ctx, "crossbow_crouch_idle", crouch=True),
    "crossbow_walk": lambda ctx: author_crossbow_gait(ctx, "crossbow_walk", XB_GAITS["walk"], XB_READY),
    "crossbow_run": lambda ctx: author_crossbow_gait(ctx, "crossbow_run", XB_GAITS["run"], XB_RUN),
    "crossbow_sprint": lambda ctx: author_crossbow_gait(ctx, "crossbow_sprint", XB_GAITS["sprint"], XB_RUN),
    "crossbow_crouch_walk": author_crossbow_crouch_walk,
    "crossbow_fire": author_crossbow_fire,
    "crossbow_crouch_fire": lambda ctx: author_crossbow_fire(ctx, "crossbow_crouch_fire", crouch=True),
    "crossbow_block": author_crossbow_block,
    "crossbow_jump": author_crossbow_jump,
})
