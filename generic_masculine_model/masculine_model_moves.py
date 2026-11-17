"""
The feminine model's new game-sprite states (masculine_model_states.py NEW):
crouching, picking things up, emotes, the sword-and-shield moves, and the
battle axe, bow and crossbow stances - authored on the same rig, in place and
to the game's clock like masculine_model_sprite_actions.py's first six, and
with its machinery (the foot model and leg IK, the arms' FK, the hair and
soft-tissue springs, the face rig).

How a state is built:
  * a pose is keyed channels - the hips (offset, drop, yaw, roll, pitch), the
    spine, neck and head, each arm (FK, the jump build's convention), each
    fist, each foot (where it stands, its turn, heel or toe up, lifted) -
    interpolated through the keys (Catmull-Rom; round the loop for loops);
  * the legs are IK to the feet; where a foot could not reach, the hips come
    down until it does;
  * a weapon is animated, not the hands that hold it: its grip, the way its
    haft (or stock, or the bow's limbs) points and which way its edge (or top)
    faces, in the frame of the chest or of the hips; the hand that carries it
    (it is skinned to that hand) is put on its grip by IK, the other hand on
    its second grip - the axe's haft, the crossbow's fore-stock, the string;
  * the locomotion of the stances and the crouch is the first six's gait model
    (masculine_model_sprite_actions.GAITS) with the hips lowered, the body
    leaning, and the arms holding what the stance holds;
  * the bow's string and arrow and the crossbow's bolt are bones of their own
    (masculine_model_weapons.py): the string and the arrow slide back as the bow
    is drawn, the arrow and the bolt are scaled to nothing while there is none.

Every state is keyed on every frame, kept with a fake user, laid on the NLA
master timeline (masculine_model_states.timeline) and has its springs baked,
like the first six.

Usage (on the working file, after masculine_model_weapons.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_moves.py -- [out.blend] [states=crouch_idle,axe_walk]
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402

D = math.radians
two = 2 * math.pi
FWD, UP = SA.FWD, SA.UP
SIDES = SA.SIDES
HIPS = SA.HIPS
smooth = SA.smooth
rot = SA.rot


def log(*a):
    print("[moves]", *a, flush=True)


def ease(f, a, b):
    """0 before frame a, 1 after b, smooth between."""
    return smooth((f - a) / max(b - a, 1e-6))


def bump(f, a, b, c, d):
    """Up from a to b, held, down from c to d."""
    return ease(f, a, b) * (1 - ease(f, c, d))


# ================================================================== keys
class Keys:
    """Channels keyed at frames (0-based, may be fractional), interpolated
    Catmull-Rom - round the loop for a looping state."""

    def __init__(self, N, loops, **channels):
        self.N, self.loops = N, loops
        self.ch = {}
        for name, keys in channels.items():
            self.set(name, keys)

    def set(self, name, keys):
        if not isinstance(keys, (list, tuple)) or not keys or not isinstance(keys[0], (list, tuple)):
            keys = [(0, keys)]
        self.ch[name] = sorted(keys, key=lambda k: k[0])

    def __contains__(self, name):
        return name in self.ch

    def __call__(self, name, f, default=None):
        keys = self.ch.get(name)
        if keys is None:
            return default
        v0 = keys[0][1]
        per = self.N if self.loops else None
        if len(keys) == 1:
            return v0
        if isinstance(v0, (tuple, list)):
            return tuple(SA.interp_keys([(k[0], k[1][c]) for k in keys], f, per) for c in range(len(v0)))
        return SA.interp_keys([(k[0], k[1]) for k in keys], f, per)


def vec(t):
    return Vector(tuple(t))


# ================================================================== the context
class Ctx:
    def __init__(self, arm, mesh):
        self.arm = arm
        self.sk = sk = SA.Skel(arm)
        self.ref = ref = SA.REF = SA.Reference(sk, mesh)
        sk._ref_pose = ref.pose
        self.hands = SA.HANDS = SA.solve_hand_frames(sk, ref, SA.hand_setup(sk))
        self.feet = {k: SA.Foot(ref, k) for k, _, _ in SIDES}
        self.scale = arm.matrix_world.to_scale()[0]
        self.grips = self._grips()
        self.weapons = self._weapons()

    def _grips(self):
        """Each fist's grip centre in its hand bone's own (bone-local) frame -
        the closed fist of the carry pose, as feminine_model_wardrobe.posed_grip."""
        sk, ref = self.sk, self.ref
        basis = dict(ref.basis)
        for key, _, _ in SIDES:
            SA.apply_ops(sk, basis, SA.finger_ops(self.hands, key, SA.FIST[key]))
        pose = sk.fk(basis)
        out = {}
        for key, side, _ in SIDES:
            hn = f"mixamorig:{side}Hand"
            mcp = [pose[f"mixamorig:{side}Hand{f}1"].translation for f in SA.FINGERS]
            dip = [pose[f"mixamorig:{side}Hand{f}3"].translation for f in SA.FINGERS]
            pip = [pose[f"mixamorig:{side}Hand{f}2"].translation for f in SA.FINGERS]
            c = (sum(mcp, Vector()) + sum(dip, Vector()) + sum(pip, Vector()) * 0.5) / (
                len(mcp) + len(dip) + 0.5 * len(pip))
            out[key] = pose[hn].inverted() @ c            # bone-local
        return out

    def _weapons(self):
        """Where the weapons' second grips and moving parts are, in the frame of
        the fist that carries them (bone-local), from masculine_model_weapons."""
        import masculine_model_weapons as WP
        arm = self.arm
        sk = self.sk
        out = {}
        U = WP.U_PER_M
        # the axe: its haft along the right grip axis; the left hand further down it
        out["axe_grip_gap"] = (WP.AXE_GRIP - 0.15) * U          # right fist to left fist, armature units
        out["axe_length"] = WP.AXE_LENGTH * U
        out["axe_grip"] = WP.AXE_GRIP * U
        out["xbow_fore"] = 0.26 * U                               # right fist to the left hand under the stock
        out["bow_string"] = None
        b = arm.data.bones.get("bow_string")
        if b is not None:
            hn = "mixamorig:LeftHand"
            # the nocking point at brace, in the left hand's bone-local frame
            out["bow_nock"] = sk.rest[hn].inverted() @ b.head_local
            out["bow_back"] = (sk.rest[hn].inverted().to_3x3() @ (b.tail_local - b.head_local)).normalized()
        return out

    # ---- frames of the body
    def wmat(self, pose, bone):
        return self.sk.W @ pose[bone]

    def body_frame(self, pose):
        """The hips' position on the ground, turned with the hips' yaw: (origin, R)."""
        sk = self.sk
        R = sk.wrot(pose, HIPS) @ self.ref.hips_rot.inverted()
        fwd = R @ FWD
        fwd.z = 0
        fwd.normalize()
        yaw = math.atan2(-fwd.x, -fwd.y)
        o = sk.wpos(pose, HIPS)
        return Vector((o.x, o.y, 0.0)), rot('Z', math.degrees(yaw))

    def chest_frame(self, pose):
        """Spine2's world position, and its rotation relative to its rest."""
        sk = self.sk
        n = "mixamorig:Spine2"
        R = sk.wrot(pose, n) @ sk.wrot(self.ref.pose, n).inverted()
        return sk.wpos(pose, n), R


# ================================================================== the hands
def grip_world(ctx, pose, key):
    """(grip centre, grip axis, knuckle direction) of a fist in the world."""
    sk = ctx.sk
    side = "Left" if key == "l" else "Right"
    hn = f"mixamorig:{side}Hand"
    M = sk.W @ pose[hn]
    c = M @ ctx.grips[key]
    Rrest = sk.rest[hn].to_3x3().normalized()
    R = sk.wrot(pose, hn)
    a = (R @ Rrest.inverted() @ ctx.hands[key]["blade"]).normalized()
    k = (R @ Rrest.inverted() @ ctx.hands[key]["hdir"]).normalized()
    return c, a, k


def place_hand(ctx, pose, basis, key, G, A, K, pole):
    """IK the arm so the fist's grip centre lands on G, its grip axis along A,
    its knuckles towards K (made square to A). Returns the miss (units)."""
    sk = ctx.sk
    side = "Left" if key == "l" else "Right"
    hd = f"mixamorig:{side}Hand"
    A = A.normalized()
    K = (K - A * K.dot(A)).normalized()
    ref_pose = sk._ref_pose
    R_hd_ref = sk.wrot(ref_pose, hd)
    Rrest = sk.rest[hd].to_3x3().normalized()
    grip_ref = (R_hd_ref @ Rrest.inverted() @ ctx.hands[key]["blade"]).normalized()
    knuck_ref = (R_hd_ref @ Rrest.inverted() @ ctx.hands[key]["hdir"]).normalized()
    R_hd = SA.align(grip_ref, knuck_ref, A, K) @ R_hd_ref
    wrist = G - (R_hd @ ctx.grips[key]) * ctx.scale
    SA.arm_ik(sk, pose, basis, key, wrist, A, K, pole.normalized(), ctx.hands)
    c, _, _ = grip_world(ctx, pose, key)
    return (c - G).length


# ================================================================== a pose
def idle_feet():
    return {k: (0.0, 0.0, 0.0, 0.0, 0.0) for k, _, _ in SIDES}


def pose_frame(ctx, P, arms_after=None):
    """One frame from evaluated channels P (see Keys):
       hips  (dx, dy, drop, yaw, roll, pitch)       relative to the idle's stand
       spine (pitch, yaw, roll)                       spread over the three spine bones
       neck, head (pitch, yaw, roll)
       arm_l, arm_r (phi, elbow, adduct, lift, fwd)  FK, as SA.arm_ops
       wrist_l, wrist_r (flex, deviate, pronate)      added to the carry wrist
       fist_l, fist_r                                 0 open .. 1 the carry fist's closing
       foot_l, foot_r (dx, dy, turn, pitch, lift)    from the idle's stance
       spin                                           degrees the whole pose turns about the hips
    arms_after(pose, basis) puts hands where they go by IK once the body stands.
    Returns (basis, contacts, over)."""
    sk, ref, hands = ctx.sk, ctx.ref, ctx.hands
    basis = {}
    dx, dy, drop, yaw, roll, pitch = P.get("hips", (0, 0, 0, 0, 0, 0))
    spin = P.get("spin", 0.0)
    Rs = rot('Z', spin)
    off = Rs @ Vector((dx, dy, 0.0))
    pos = Vector((ref.hips_pos.x + off.x, ref.hips_pos.y + off.y, ref.stand_z - 0.002 - drop))
    SA.hips_basis(sk, ref, basis, pos, yaw=yaw + spin, roll=roll, pitch=pitch)
    sp = P.get("spine", (0, 0, 0))
    nk = P.get("neck", (0, 0, 0))
    hd = P.get("head", (0, 0, 0))
    ops = SA.spine_ops(pitch=(sp[0] * 0.3, sp[0] * 0.35, sp[0] * 0.35),
                       yaw=(sp[1] * 0.3, sp[1] * 0.35, sp[1] * 0.35),
                       roll=(sp[2] * 0.3, sp[2] * 0.35, sp[2] * 0.35),
                       neck=tuple(nk), head=tuple(hd))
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
    contacts, over = legs(ctx, pose, basis, P, Rs)
    pose = sk.fk(basis)
    ik_hands(ctx, pose, basis, P)
    if arms_after is not None:
        arms_after(pose, basis)
        pose = sk.fk(basis)
    if max(over.values()) > 0.0005:
        # a foot out of reach: bring the hips down until both stand
        drop2 = max(over.values()) * 1.15
        P2 = dict(P)
        h = list(P.get("hips", (0, 0, 0, 0, 0, 0)))
        h[2] += drop2
        P2["hips"] = tuple(h)
        return pose_frame(ctx, P2, arms_after)
    return basis, contacts, over


def frame_of(ctx, pose, which):
    """(origin, rotation) of a frame keyed hand targets are given in: the body
    (on the ground under the hips, turned with them), the chest or the head."""
    sk = ctx.sk
    if which == "body":
        return ctx.body_frame(pose)
    if which in ("shoulder_l", "shoulder_r"):
        # at the shoulder joint, turned with the body
        _, R = ctx.body_frame(pose)
        side = "Left" if which.endswith("l") else "Right"
        return sk.wpos(pose, f"mixamorig:{side}Arm"), R
    n = {"chest": "mixamorig:Spine2", "head": "mixamorig:Head", "hips": HIPS}[which]
    R = sk.wrot(pose, n) @ sk.wrot(ctx.ref.pose, n).inverted()
    return sk.wpos(pose, n), R


def ik_hands(ctx, pose, basis, P):
    """grip_l / grip_r = (x, y, z, axis x, y, z, knuckles x, y, z) in the frame
    P['grip_frame_<k>'] (body by default): the fist's grip centre there, its
    grip axis and knuckles that way; pole_<k> the elbow's way (same frame)."""
    misses = {}
    for key, _, sgn in SIDES:
        g = P.get(f"grip_{key}")
        if g is None:
            continue
        o, R = frame_of(ctx, pose, P.get(f"grip_frame_{key}", "body"))
        G = o + R @ Vector(g[0:3])
        A = R @ Vector(g[3:6])
        K = R @ Vector(g[6:9])
        pole = R @ Vector(P.get(f"pole_{key}", (sgn * 0.6, 0.5, -0.6)))
        misses[key] = place_hand(ctx, pose, basis, key, G, A, K, pole)
        pose.update(ctx.sk.fk(basis))
    P["_miss"] = misses


def legs(ctx, pose, basis, P, Rs):
    sk, ref = ctx.sk, ctx.ref
    contacts, over = {}, {}
    for key, side, sgn in SIDES:
        x, y0, psi = SA.IDLE_FEET[key]
        fdx, fdy, turn, pitch, lift = P.get(f"foot_{key}", (0, 0, 0, 0, 0))[:5]
        L = ref.leg[key]
        g = Vector((x + fdx, L["ball"].y - ref.centre.y + y0 + fdy, 0.0))
        g = Rs @ g
        G = Vector((ref.centre.x + g.x, ref.centre.y + g.y, 0.0))
        spin = math.degrees(math.atan2(Rs[1][0], Rs[0][0]))
        toe = max(0.0, -pitch) if pitch < 0 else 0.0
        fp = ctx.feet[key].place(G, sgn * (psi + turn) + spin, pitch, lift, min(toe, 55.0))
        pole = rot('Z', sgn * (psi + turn + 6.0) + spin) @ FWD
        over[key] = SA.solve_leg(sk, ref, pose, basis, key, fp, pole)
        contacts[key] = (lift < 1e-4, fp)
    return contacts, over


def evaluate(K, f):
    """Every channel of Keys K at frame f."""
    return {name: K(name, f) for name in K.ch}


# ================================================================== the gaits
CROUCH_GAITS = {
    # the walk's model, lowered and leant: crouch = how far the hips come down
    "crouch_walk": dict(SA.GAITS["walk"], duty=0.64, width=0.068, toe_out=9.0, y_off=0.03,
                        hs=9.0, heel_off=0.56, to=26.0, lift=0.055, lift_peak=0.45,
                        drop=0.0, bob=0.006, yaw=5.0, roll=2.0, sway=0.010, lean=24.0,
                        arm=7.0, arm_bias=-14.0, elbow=48.0, elbow_amp=8.0, adduct=70.0,
                        counter=1.0, head_nod=0.6, crouch=0.150,
                        sword=dict(arm=0.5, elbow=40.0, elbow_amp=6.0, deviate=-40.0),
                        shield=dict(phi=-20.0, elbow=80.0, adduct=68.0, amp=3.0)),
    "crouch_walk_fast": dict(SA.GAITS["walk"], duty=0.56, width=0.062, toe_out=7.0, y_off=0.04,
                             hs=8.0, heel_off=0.5, to=32.0, lift=0.085, lift_peak=0.42,
                             drop=0.0, bob=0.012, yaw=7.0, roll=2.5, sway=0.008, lean=28.0,
                             arm=14.0, arm_bias=-12.0, elbow=58.0, elbow_amp=10.0, adduct=70.0,
                             counter=1.1, head_nod=1.0, crouch=0.135,
                             sword=dict(arm=0.5, elbow=46.0, elbow_amp=8.0, deviate=-40.0),
                             shield=dict(phi=-18.0, elbow=78.0, adduct=68.0, amp=5.0)),
}


def gait_frame(ctx, g, phi, v, T, z_override=None, arms=None, sword=True):
    """SA.locomotion_frame with a crouch (g['crouch']: the hips that much
    lower), and the arms optionally taken over: arms(phi, pose, basis, ops)
    adds FK ops before the body stands and/or IK after it does."""
    sk, ref, hands = ctx.sk, ctx.ref, ctx.hands
    basis = {}
    duty = g["duty"]
    ph = {"r": phi % 1.0, "l": (phi + 0.5) % 1.0}
    yaw = g["yaw"] * math.cos(two * phi)
    roll = g["roll"] * math.sin(two * (phi - 0.05))
    sway = -g["sway"] * math.sin(two * (phi - 0.05))
    mid = duty / 2
    bob = (-1 if g["bob_run"] else 1) * g["bob"] * math.cos(2 * two * (phi - mid))
    z = ref.stand_z - g["drop"] - g.get("crouch", 0.0) + bob
    if z_override is not None:
        z = z_override
    lean = g["lean"]
    pos = Vector((ref.hips_pos.x + sway, ref.hips_pos.y + g.get("hips_back", 0.0), z))
    SA.hips_basis(sk, ref, basis, pos, yaw=yaw, roll=roll, pitch=lean * 0.55)
    c = -yaw * g["counter"]
    sp_yaw = (c * 0.25, c * 0.35, c * 0.40)
    sp_pitch = (lean * 0.15, lean * 0.15, lean * 0.10 - 1.0)
    sp_roll = (-roll * 0.4, -roll * 0.3, -roll * 0.2)
    total_yaw = yaw + sum(sp_yaw)
    nod = g["head_nod"] * math.cos(2 * two * (phi - mid - 0.08))
    ops = SA.spine_ops(sp_pitch, sp_yaw, sp_roll,
                       neck=(-lean * 0.35, -total_yaw * 0.4, 0.0),
                       head=(-lean * 0.45 + nod, -total_yaw * 0.6, roll * 0.3))
    for key, side, sgn in SIDES:
        a = math.cos(two * (phi - g["arm_lag"]))
        amp, el, el_amp = g["arm"], g["elbow"], g["elbow_amp"]
        sw = g.get("sword") if sword else None
        if key == "r" and sw:
            amp, el, el_amp = amp * sw["arm"], sw["elbow"], sw["elbow_amp"]
        swing = (-a if key == "l" else a) * amp + g["arm_bias"]
        fwd_amt = max(0.0, -swing) / max(amp, 1e-6)
        elbow = el + el_amp * fwd_amt
        sh = g.get("shield") if sword else None
        if key == "l" and sh:
            # the shield arm held across the body, swaying a little with the steps
            ops.update(SA.arm_ops(sk, hands, key, sh["phi"] - a * sh["amp"], sh["elbow"], sh["adduct"],
                                  SA.FIST[key], fwd=4.0))
            continue
        dev0 = hands[key]["deviate"]
        if key == "r" and sw:
            hands[key]["deviate"] = dev0 + sw["deviate"]
        ops.update(SA.arm_ops(sk, hands, key, swing, elbow, g["adduct"], SA.FIST[key]))
        hands[key]["deviate"] = dev0
    if arms is not None:
        arms(phi, None, basis, ops)
    SA.apply_ops(sk, basis, ops)
    pose = sk.fk(basis)
    if arms is not None:
        arms(phi, pose, basis, None)
        pose = sk.fk(basis)
    over, contacts = {}, {}
    for key, side, sgn in SIDES:
        fp, planted, s = SA.gait_foot(g, ph[key], v, T, key, ref, ctx.feet[key])
        pole = rot('Z', sgn * (g["toe_out"] + 4.0)) @ FWD
        over[key] = SA.solve_leg(sk, ref, pose, basis, key, fp, pole)
        contacts[key] = (planted, fp)
    return basis, pose, over, contacts


def author_gait(ctx, name, g, speed, arms=None, sword=True):
    """SA.author_locomotion for gait g at `speed` m/s (the hips kept under the
    reach of the planted legs, smoothed round the loop)."""
    N = ST.frames(name)
    T = N / ST.FPS
    v = speed / SA.METRES_PER_UNIT
    zs = []
    for i in range(N):
        basis, pose, over, contacts = gait_frame(ctx, g, i / N, v, T, arms=arms, sword=sword)
        z = ctx.sk.wpos(pose, HIPS).z
        limit = z
        for key, (planted, fp) in contacts.items():
            if over[key] > 0 or planted:
                H = ctx.sk.wpos(pose, SA.bname(key, "UpLeg"))
                A = fp["ankle"]
                L = 0.992 * (ctx.ref.leg[key]["L1"] + ctx.ref.leg[key]["L2"])
                hx = math.hypot(A.x - H.x, A.y - H.y)
                if hx < L:
                    limit = min(limit, A.z + math.sqrt(L * L - hx * hx) + (z - H.z))
        zs.append((z, limit))
    z_nom = np.array([a for a, _ in zs])
    lim = np.array([b for _, b in zs])
    zf = np.minimum(z_nom, lim)
    for _ in range(3):
        zf = 0.25 * np.roll(zf, 1) + 0.5 * zf + 0.25 * np.roll(zf, -1)
        zf = np.minimum(zf, lim)
    frames = []
    for i in range(N):
        basis, pose, over, contacts = gait_frame(ctx, g, i / N, v, T, z_override=float(zf[i]),
                                                 arms=arms, sword=sword)
        frames.append((basis, contacts, over))
    log(f"{name}: {N} frames at {speed} m/s, hips {zf.min():.3f}..{zf.max():.3f} "
        f"(reach cut up to {np.max(z_nom - zf) * 1000:.0f} mm)")
    return frames


# ================================================================== crouching (sword and shield)
# the crouch every stance shares: hips down and back, the body leant over its knees
CROUCH = dict(hips=(0.0, 0.035, 0.150, 0.0, 0.0, 14.0), spine=(12.0, 0.0, 0.0),
              neck=(-8.0, 0.0, 0.0), head=(-14.0, 0.0, 0.0),
              foot_l=(0.012, -0.030, 6.0, 0.0, 0.0), foot_r=(-0.016, 0.045, 10.0, 0.0, 0.0))
# the sword out in front, low; the shield arm across the body
CROUCH_ARMS = dict(arm_r=(-14.0, 40.0, 72.0, 0.0, 0.0), wrist_r=(0.0, -40.0, 0.0),
                   arm_l=(-22.0, 80.0, 67.0, 0.0, 4.0), wrist_l=(0.0, 0.0, 0.0))


def breathe(base, f, N, amp, k=1, phase=0.0):
    """base (a tuple) with each component plus amp[i] * sin over the loop."""
    s = math.sin(two * k * f / N + phase)
    return tuple(b + a * s for b, a in zip(base, amp))


def author_crouch_idle(ctx, name="crouch_idle", arms=None, extra=None):
    N = ST.frames(name)
    frames = []
    for f in range(N):
        P = dict(CROUCH)
        P.update(CROUCH_ARMS)
        P["hips"] = breathe(CROUCH["hips"], f, N, (0.004, 0.0, 0.004, 1.5, 1.2, 1.0))
        P["spine"] = breathe(CROUCH["spine"], f, N, (1.2, -1.0, 0.0), phase=0.6)
        P["head"] = breathe(CROUCH["head"], f, N, (1.0, 6.0, 1.0), phase=2.0)
        if arms is None:
            P["arm_r"] = breathe(CROUCH_ARMS["arm_r"], f, N, (1.5, 2.0, 0.0, 0.0, 0.0), phase=1.0)
            P["arm_l"] = breathe(CROUCH_ARMS["arm_l"], f, N, (1.5, 2.0, 0.0, 0.0, 0.0), phase=1.6)
        if extra:
            extra(P, f, N)
        frames.append(pose_frame(ctx, P, None if arms is None else (lambda pose, basis, f=f: arms(f, pose, basis))))
    return frames


def crouch_walk_arms_sword(phi, pose, basis, ops):
    """While crouch-walking with the sword and shield: the sword low in front,
    the shield across the body, both barely swinging (set in the gait)."""
    return


# ================================================================== keyed states
# The idle's stance as channels, the hands open - what the hands-free states
# start from and come back to.
REST = dict(hips=(0.0, 0.004, 0.0, 0.0, 0.0, 1.0), spine=(0.5, 0.0, 0.0), neck=(-1.0, 0.0, 0.0),
            head=(-1.5, 0.0, 0.0), arm_l=(2.5, 13.0, SA.IDLE_ADDUCT, 0.0, 0.0),
            arm_r=(2.5, 13.0, SA.IDLE_ADDUCT, 0.0, 0.0), fist_l=0.35, fist_r=0.35,
            wrist_l=(0.0, 0.0, 0.0), wrist_r=(0.0, 0.0, 0.0),
            foot_l=(0.0, 0.0, 0.0, 0.0, 0.0), foot_r=(0.0, 0.0, 0.0, 0.0, 0.0))
# the crouch, hands open (the crouched pick-up)
CROUCH_REST = dict(REST, hips=CROUCH["hips"], spine=CROUCH["spine"], neck=CROUCH["neck"],
                   head=CROUCH["head"], foot_l=CROUCH["foot_l"],
                   foot_r=CROUCH["foot_r"], arm_l=(-12.0, 30.0, 70.0, 0.0, 0.0),
                   arm_r=(-12.0, 30.0, 70.0, 0.0, 0.0))


def keyed(ctx, name, base, keys, extra=None):
    """A state from keyed channels over a base pose: keys = {channel: [(frame,
    value), ...]}; a channel not keyed holds the base. extra(P, f) may change
    the evaluated channels of a frame (shakes, sobs)."""
    N = ST.frames(name)
    K = Keys(N, ST.STATE[name]["loops"], **keys)
    frames, worst = [], {}
    for f in range(N):
        P = dict(base)
        P.update(evaluate(K, f))
        if extra:
            extra(P, f)
        frames.append(pose_frame(ctx, P))
        for k, m in P.get("_miss", {}).items():
            worst[k] = max(worst.get(k, 0.0), m)
    if worst:
        log(f"{name}: hands miss their marks by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in worst.items()))
    return frames


def hold(v, *frames_):
    """The same value keyed at several frames."""
    return [(f, v) for f in frames_]


# ------------------------------------------------------------------ picking up
def author_pickup(ctx):
    """Standing: a step in with the right foot, a bend at the hips and knees,
    the left hand bracing on the thigh, the right reaching out and down - open -
    for something hovering about knee high in front; it closes on it, brings
    it up to the chest to look at, and she straightens."""
    N = ST.frames("pickup")
    k = {
        "hips": [(0, REST["hips"]), (6, (0.0, 0.0, 0.03, -6.0, 0.0, 10.0)),
                 (12, (0.0, -0.035, 0.115, -10.0, -2.0, 34.0)), (15, (0.0, -0.035, 0.12, -10.0, -2.0, 36.0)),
                 (21, (0.0, -0.01, 0.05, -4.0, 0.0, 12.0)), (29, REST["hips"])],
        "spine": [(0, REST["spine"]), (12, (22.0, -6.0, 0.0)), (15, (24.0, -6.0, 0.0)),
                  (21, (6.0, 0.0, 0.0)), (29, REST["spine"])],
        "neck": [(0, REST["neck"]), (12, (-14.0, 0.0, 0.0)), (21, (2.0, 0.0, 0.0)), (29, REST["neck"])],
        "head": [(0, REST["head"]), (8, (8.0, -6.0, 0.0)), (13, (-6.0, -8.0, 0.0)), (17, (2.0, 0.0, 0.0)),
                 (22, (14.0, -6.0, 0.0)), (29, REST["head"])],
        "foot_r": [(0, REST["foot_r"]), (3, (0.0, -0.02, 0.0, 0.0, 0.035)), (7, (0.005, -0.11, 4.0, 0.0, 0.0)),
                   (21, (0.005, -0.11, 4.0, 0.0, 0.0)), (24, (0.0, -0.05, 0.0, 0.0, 0.03)), (28, REST["foot_r"])],
        "foot_l": hold(REST["foot_l"], 0, 29),
        "fist_r": [(0, 0.35), (8, 0.05), (13, 0.05), (16, 1.0), (29, 1.0)],
        "fist_l": [(0, 0.35), (10, 0.3), (29, 0.35)],
        "arm_l": [(0, REST["arm_l"]), (10, (-20.0, 20.0, 72.0, 0.0, 6.0)), (20, (-10.0, 18.0, 72.0, 0.0, 0.0)),
                  (29, REST["arm_l"])],
    }
    # (in the right shoulder's frame: the arm's reach is short, about 0.25 units)
    reach = (0.02, -0.15, -0.15, 1.0, 0.0, 0.0, 0.0, -0.6, -1.0)       # palm down, out in front
    chest = (0.07, -0.10, -0.14, 0.6, 0.0, 0.8, 0.2, -0.2, 0.8)        # brought up to look at
    w = {"r": [(0, 0.0), (5, 0.0), (11, 1.0), (16, 1.0), (21, 1.0), (27, 0.0)]}
    K = Keys(N, False, **k)
    Kw = Keys(N, False, w_r=w["r"], c=[(0, 0.0), (15, 0.0), (21, 1.0), (24, 1.0), (28, 0.0)])

    def extra(P, f):
        wr, c = Kw("w_r", f), Kw("c", f)
        if wr > 0.02:
            g = tuple(a + (b - a) * c for a, b in zip(reach, chest))
            P["grip_r"] = g
            P["grip_frame_r"] = "shoulder_r"
            P["pole_r"] = (-0.6, 0.6, -0.6)
            P["_blend_r"] = wr
    return keyed_blend(ctx, "pickup", REST, k, extra)


def keyed_blend(ctx, name, base, keys, extra):
    """keyed(), where extra may set grip_<k> with a weight _blend_<k>: the hand's
    IK pose is mixed with its FK pose by that weight (rotations slerped)."""
    N = ST.frames(name)
    K = Keys(N, ST.STATE[name]["loops"], **keys)
    frames, worst = [], {}
    for f in range(N):
        P = dict(base)
        P.update(evaluate(K, f))
        extra(P, f)
        ik = pose_frame(ctx, P)
        blends = {k: P.get(f"_blend_{k}", 1.0) for k, _, _ in SIDES if P.get(f"grip_{k}") is not None}
        for k, m in P.get("_miss", {}).items():
            worst[k] = max(worst.get(k, 0.0), m * (blends.get(k, 1.0) > 0.99))
        if any(b < 0.999 for b in blends.values()):
            Pf = {kk: v for kk, v in P.items() if not kk.startswith(("grip_", "pole_"))}
            fk = pose_frame(ctx, Pf)
            basis = dict(ik[0])
            for key, b in blends.items():
                if b >= 0.999:
                    continue
                side = "Left" if key == "l" else "Right"
                for part in ("Arm", "ForeArm", "Hand"):
                    n = f"mixamorig:{side}{part}"
                    qa, qb = fk[0][n].to_quaternion(), ik[0][n].to_quaternion()
                    basis[n] = SA.Skel.basis_matrix(qa.slerp(qb, smooth(b)))
            ik = (basis, ik[1], ik[2])
        frames.append(ik)
    if worst:
        log(f"{name}: hands miss their marks by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in worst.items()))
    return frames


def author_crouch_pickup(ctx):
    """From the crouch: a lean out over the knees, the right hand reaching
    forward and low, closing, and back to the crouch."""
    N = ST.frames("crouch_pickup")
    C = CROUCH_REST
    k = {
        "hips": [(0, C["hips"]), (10, (0.0, -0.02, 0.17, -8.0, 0.0, 26.0)), (15, (0.0, -0.025, 0.175, -8.0, 0.0, 28.0)),
                 (22, (0.0, 0.01, 0.155, -3.0, 0.0, 18.0)), (29, C["hips"])],
        "spine": [(0, C["spine"]), (11, (30.0, -6.0, 0.0)), (15, (30.0, -6.0, 0.0)), (22, (16.0, 0.0, 0.0)),
                  (29, C["spine"])],
        "neck": [(0, C["neck"]), (12, (-18.0, 0.0, 0.0)), (29, C["neck"])],
        "head": [(0, C["head"]), (12, (-10.0, -8.0, 0.0)), (20, (6.0, -4.0, 0.0)), (29, C["head"])],
        "foot_r": [(0, C["foot_r"]), (3, (-0.016, 0.0, 10.0, 0.0, 0.03)), (7, (-0.012, -0.06, 8.0, 0.0, 0.0)),
                   (22, (-0.012, -0.06, 8.0, 0.0, 0.0)), (25, (-0.016, 0.02, 10.0, 0.0, 0.03)), (28, C["foot_r"])],
        "fist_r": [(0, 0.35), (8, 0.05), (13, 0.05), (16, 1.0), (29, 1.0)],
        "arm_l": [(0, C["arm_l"]), (10, (-26.0, 26.0, 72.0, 0.0, 6.0)), (29, C["arm_l"])],
    }
    reach = (0.02, -0.16, -0.14, 1.0, 0.0, 0.0, 0.0, -0.6, -1.0)
    chest = (0.07, -0.10, -0.14, 0.6, 0.0, 0.8, 0.2, -0.2, 0.8)
    Kw = Keys(N, False, w=[(0, 0.0), (5, 0.0), (11, 1.0), (16, 1.0), (21, 1.0), (27, 0.0)],
              c=[(0, 0.0), (15, 0.0), (21, 1.0), (24, 1.0), (28, 0.0)])

    def extra(P, f):
        wr, c = Kw("w", f), Kw("c", f)
        if wr > 0.02:
            P["grip_r"] = tuple(a + (b - a) * c for a, b in zip(reach, chest))
            P["grip_frame_r"] = "shoulder_r"
            P["pole_r"] = (-0.6, 0.6, -0.6)
            P["_blend_r"] = wr
    return keyed_blend(ctx, "crouch_pickup", C, k, extra)


# ------------------------------------------------------------------ emotes
def author_laugh(ctx):
    """Head thrown back, a hand on the belly, then doubling over with the
    other slapping the thigh, the shoulders bouncing; and settling."""
    N = ST.frames("emote_laugh")
    k = {
        "hips": [(0, REST["hips"]), (6, (0.0, 0.012, 0.01, 0.0, 0.0, -4.0)), (16, (0.0, 0.015, 0.012, 3.0, 0.0, -6.0)),
                 (24, (0.0, -0.01, 0.03, 0.0, 0.0, 16.0)), (34, (0.0, -0.01, 0.03, -2.0, 0.0, 14.0)),
                 (42, (0.0, 0.004, 0.005, 0.0, 0.0, 3.0)), (47, REST["hips"])],
        "spine": [(0, REST["spine"]), (6, (-8.0, 0.0, 0.0)), (16, (-12.0, 4.0, 0.0)), (24, (20.0, 0.0, 0.0)),
                  (34, (18.0, -4.0, 0.0)), (42, (3.0, 0.0, 0.0)), (47, REST["spine"])],
        "neck": [(0, REST["neck"]), (6, (-10.0, 0.0, 0.0)), (16, (-14.0, 0.0, 0.0)), (24, (-6.0, 0.0, 0.0)),
                 (34, (-8.0, 0.0, 0.0)), (47, REST["neck"])],
        "head": [(0, REST["head"]), (6, (-14.0, 4.0, 0.0)), (16, (-20.0, 6.0, 4.0)), (24, (-4.0, 0.0, 0.0)),
                 (34, (-10.0, -6.0, 0.0)), (42, (-4.0, 0.0, 0.0)), (47, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (8, (-8.0, 34.0, 64.0, 2.0, 0.0)), (20, (-6.0, 30.0, 66.0, 0.0, 0.0)),
                  (25, (-34.0, 16.0, 70.0, 0.0, 6.0)), (27, (-16.0, 10.0, 74.0, 0.0, 4.0)),
                  (33, (-30.0, 14.0, 70.0, 0.0, 6.0)), (40, (-4.0, 20.0, 70.0, 0.0, 0.0)), (47, REST["arm_l"])],
        "fist_r": [(0, 0.35), (8, 0.15), (40, 0.15), (47, 0.35)],
        "fist_l": [(0, 0.35), (8, 0.2), (40, 0.2), (47, 0.35)],
        "foot_l": hold(REST["foot_l"], 0, 47),
        "foot_r": hold(REST["foot_r"], 0, 47),
    }
    belly = (-0.02, -0.10, -0.01, 0.0, 0.0, 1.0, 1.0, 0.0, 0.1)        # in the hips' frame
    Kw = Keys(N, False, w=[(0, 0.0), (3, 0.0), (9, 1.0), (38, 1.0), (45, 0.0)])

    def extra(P, f):
        # the shoulders bounce with each burst of laughter
        b = math.sin(two * f * 4.0 / N) * bump(f, 6, 10, 36, 42)
        sp = P["spine"]
        P["spine"] = (sp[0] + 2.5 * b, sp[1], sp[2])
        P["head"] = (P["head"][0] + 3.0 * b, P["head"][1], P["head"][2])
        P["hips"] = tuple(v + d for v, d in zip(P["hips"], (0, 0, 0.004 * abs(b), 0, 0, 0)))
        w = Kw("w", f)
        if w > 0.02:
            P["grip_r"] = belly
            P["grip_frame_r"] = "hips"
            P["pole_r"] = (-0.8, 0.4, -0.3)
            P["_blend_r"] = w
    return keyed_blend(ctx, "emote_laugh", REST, k, extra)


def author_cry(ctx):
    """The head drops, the hands come up over the face, the shoulders shake
    with sobs; then a hand wipes the eyes and she straightens a little."""
    N = ST.frames("emote_cry")
    k = {
        "hips": [(0, REST["hips"]), (10, (0.0, 0.0, 0.025, 0.0, 0.0, 6.0)), (44, (0.0, 0.0, 0.03, 0.0, 0.0, 7.0)),
                 (59, (0.0, 0.0, 0.012, 0.0, 0.0, 3.0))],
        "spine": [(0, REST["spine"]), (10, (14.0, 0.0, 0.0)), (44, (16.0, 0.0, 0.0)), (52, (10.0, 0.0, 0.0)),
                  (59, (6.0, 0.0, 0.0))],
        "neck": [(0, REST["neck"]), (10, (12.0, 0.0, 0.0)), (44, (14.0, 0.0, 0.0)), (59, (8.0, 0.0, 0.0))],
        "head": [(0, REST["head"]), (10, (16.0, 0.0, 0.0)), (44, (18.0, 0.0, 0.0)), (50, (10.0, 6.0, 0.0)),
                 (59, (12.0, 0.0, 0.0))],
        "arm_l": [(0, REST["arm_l"]), (44, REST["arm_l"]), (50, (4.0, 20.0, 72.0, 0.0, 0.0)), (59, REST["arm_l"])],
        "arm_r": [(0, REST["arm_r"]), (52, REST["arm_r"]), (59, REST["arm_r"])],
        "fist_r": [(0, 0.35), (8, 0.1), (52, 0.1), (59, 0.35)],
        "fist_l": [(0, 0.35), (8, 0.1), (46, 0.1), (52, 0.35)],
        "foot_l": hold(REST["foot_l"], 0, 59),
        "foot_r": hold(REST["foot_r"], 0, 59),
    }
    # palms over the eyes (in the head's frame), fingers up
    eye_r = (-0.032, -0.105, 0.045, -1.0, 0.0, 0.0, 0.25, 0.0, 1.0)
    eye_l = (0.032, -0.105, 0.045, 1.0, 0.0, 0.0, -0.25, 0.0, 1.0)
    wipe = (-0.012, -0.10, 0.03, -0.3, 0.0, 1.0, 1.0, -0.2, 0.2)
    Kw = Keys(N, False, l=[(0, 0.0), (3, 0.0), (10, 1.0), (43, 1.0), (49, 0.0)],
              r=[(0, 0.0), (3, 0.0), (10, 1.0), (52, 1.0), (59, 0.0)],
              wp=[(0, 0.0), (43, 0.0), (47, 1.0), (51, 0.0)])

    def extra(P, f):
        sob = max(0.0, math.sin(two * f * 5.0 / N)) * bump(f, 10, 14, 40, 46)
        sp = P["spine"]
        P["spine"] = (sp[0] - 3.5 * sob, sp[1], sp[2])
        P["head"] = (P["head"][0] + 4.0 * sob, P["head"][1], P["head"][2])
        for key, eye in (("l", eye_l), ("r", eye_r)):
            w = Kw(key, f)
            if w > 0.02:
                g = eye
                if key == "r":
                    wp = Kw("wp", f)
                    g = tuple(a + (b - a) * wp for a, b in zip(eye, wipe))
                P[f"grip_{key}"] = g
                P[f"grip_frame_{key}"] = "head"
                P[f"pole_{key}"] = ((0.7 if key == "l" else -0.7), 0.3, -0.6)
                P[f"_blend_{key}"] = w
    return keyed_blend(ctx, "emote_cry", REST, k, extra)


def author_surprise(ctx):
    """A start: a quick dip, then a jolt back, both hands up open at the
    chest, a hold with a tremble, and back to rest."""
    N = ST.frames("emote_surprise")
    up_l = (-48.0, 112.0, 48.0, 4.0, 4.0)
    up_r = (-48.0, 112.0, 48.0, 4.0, 4.0)
    k = {
        "hips": [(0, REST["hips"]), (3, (0.0, 0.0, 0.02, 0.0, 0.0, 4.0)), (8, (0.0, 0.03, 0.0, 0.0, 0.0, -5.0)),
                 (24, (0.0, 0.026, 0.004, 0.0, 0.0, -4.0)), (35, REST["hips"])],
        "spine": [(0, REST["spine"]), (3, (4.0, 0.0, 0.0)), (8, (-12.0, 0.0, 0.0)), (24, (-9.0, 0.0, 0.0)),
                  (35, REST["spine"])],
        "neck": [(0, REST["neck"]), (8, (-6.0, 0.0, 0.0)), (24, (-5.0, 0.0, 0.0)), (35, REST["neck"])],
        "head": [(0, REST["head"]), (8, (-10.0, 0.0, 0.0)), (24, (-8.0, 4.0, 0.0)), (35, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (3, (6.0, 20.0, 70.0, 0.0, 0.0)), (8, up_l), (24, up_l), (35, REST["arm_l"])],
        "arm_r": [(0, REST["arm_r"]), (3, (6.0, 20.0, 70.0, 0.0, 0.0)), (8, up_r), (24, up_r), (35, REST["arm_r"])],
        "wrist_l": [(0, (0.0, 0.0, 0.0)), (8, (-30.0, 0.0, 40.0)), (24, (-30.0, 0.0, 40.0)), (35, (0.0, 0.0, 0.0))],
        "wrist_r": [(0, (0.0, 0.0, 0.0)), (8, (-30.0, 0.0, -40.0)), (24, (-30.0, 0.0, -40.0)), (35, (0.0, 0.0, 0.0))],
        "fist_l": [(0, 0.35), (6, 0.0), (26, 0.0), (35, 0.35)],
        "fist_r": [(0, 0.35), (6, 0.0), (26, 0.0), (35, 0.35)],
        "foot_l": [(0, REST["foot_l"]), (5, (0.0, 0.0, 0.0, 0.0, 0.02)), (8, (0.0, 0.03, 0.0, 0.0, 0.0)),
                   (35, (0.0, 0.03, 0.0, 0.0, 0.0))],
        "foot_r": hold(REST["foot_r"], 0, 35),
    }

    def extra(P, f):
        t = math.sin(two * f * 9.0 / N) * bump(f, 8, 10, 22, 26)
        for key in ("l", "r"):
            a = P[f"arm_{key}"]
            P[f"arm_{key}"] = (a[0] + 2.0 * t, a[1] + 3.0 * t, a[2], a[3], a[4])
    return keyed(ctx, "emote_surprise", REST, k, extra)


def author_angry(ctx):
    """Fists clench, a stamp of the right foot, a fist shaken in front, then
    the arms stiff at the sides, the head shaking."""
    N = ST.frames("emote_angry")
    tense = (6.0, 28.0, 62.0, 4.0, 0.0)
    shake = (-58.0, 118.0, 56.0, 4.0, 6.0)
    k = {
        "hips": [(0, REST["hips"]), (6, (0.0, -0.01, 0.015, 0.0, 0.0, 6.0)), (12, (0.0, -0.01, 0.006, 0.0, -2.0, 6.0)),
                 (14, (0.0, -0.012, 0.03, 0.0, 0.0, 8.0)), (18, (0.0, -0.01, 0.015, -6.0, 0.0, 6.0)),
                 (32, (0.0, -0.008, 0.015, -6.0, 0.0, 6.0)), (40, (0.0, 0.0, 0.01, 0.0, 0.0, 4.0)), (47, REST["hips"])],
        "spine": [(0, REST["spine"]), (6, (10.0, 0.0, 0.0)), (14, (14.0, 0.0, 0.0)), (18, (12.0, 8.0, 0.0)),
                  (32, (12.0, 8.0, 0.0)), (40, (8.0, 0.0, 0.0)), (47, REST["spine"])],
        "neck": [(0, REST["neck"]), (6, (-8.0, 0.0, 0.0)), (40, (-6.0, 0.0, 0.0)), (47, REST["neck"])],
        "head": [(0, REST["head"]), (6, (-8.0, 0.0, 0.0)), (32, (-8.0, 0.0, 0.0)), (47, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (6, tense), (32, tense), (40, tense), (47, REST["arm_l"])],
        "arm_r": [(0, REST["arm_r"]), (6, tense), (15, tense), (19, shake), (32, shake), (37, tense),
                  (40, tense), (47, REST["arm_r"])],
        "fist_l": [(0, 0.35), (5, 1.2), (42, 1.2), (47, 0.35)],
        "fist_r": [(0, 0.35), (5, 1.2), (42, 1.2), (47, 0.35)],
        "foot_r": [(0, REST["foot_r"]), (8, (0.0, -0.01, 0.0, 6.0, 0.07)), (12, (0.0, -0.015, 0.0, 4.0, 0.08)),
                   (14, (0.0, -0.015, 0.0, 0.0, 0.0)), (47, (0.0, -0.015, 0.0, 0.0, 0.0))],
        "foot_l": hold(REST["foot_l"], 0, 47),
    }

    def extra(P, f):
        sh = math.sin(two * f * 8.0 / N) * bump(f, 19, 21, 30, 33)
        a = P["arm_r"]
        P["arm_r"] = (a[0] + 7.0 * sh, a[1] - 6.0 * sh, a[2], a[3], a[4])
        no = math.sin(two * f * 3.0 / N) * bump(f, 32, 35, 42, 46)
        h = P["head"]
        P["head"] = (h[0], h[1] + 12.0 * no, h[2])
    return keyed(ctx, "emote_angry", REST, k, extra)


# ------------------------------------------------------------------ the sword and shield
SWORD_IDLE = dict(REST, arm_l=(2.0, 14.0, 80.0, 0.0, 0.0), arm_r=(2.0, 14.0, 80.0, 0.0, 0.0),
                  fist_l=1.0, fist_r=1.0)


def sword_grip(ctx, wrist, blade, edge):
    """The sword hand's grip from the wrist-and-blade keys of SA.ATTACK_KEYS'
    convention: a grip target 4 cm along the blade from the wrist."""
    return tuple(wrist) + tuple(blade) + tuple(edge)


def author_spin_attack(ctx):
    """A wind-up turning to the left with the sword back across the body, a
    full turn on the balls of the feet with the blade out flat at the
    right, and back to face the front."""
    N = ST.frames("spin_attack")
    k = {
        "spin": [(0, 0.0), (5, 40.0), (7, 20.0), (10, -90.0), (13, -200.0), (16, -300.0), (18, -350.0),
                 (21, -360.0), (23, -360.0)],
        "hips": [(0, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0)), (5, (0.0, 0.0, 0.06, 0.0, 0.0, 8.0)),
                 (10, (0.0, 0.0, 0.07, 0.0, 0.0, 8.0)), (17, (0.0, 0.0, 0.06, 0.0, 0.0, 6.0)),
                 (23, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0))],
        "spine": [(0, (0.5, 0.0, 0.0)), (5, (8.0, 25.0, 0.0)), (8, (6.0, 0.0, 0.0)), (12, (4.0, -20.0, 0.0)),
                  (18, (4.0, -10.0, 0.0)), (23, (0.5, 0.0, 0.0))],
        "head": [(0, REST["head"]), (5, (-4.0, -20.0, 0.0)), (12, (-4.0, 25.0, 0.0)), (18, (-4.0, 10.0, 0.0)),
                 (23, REST["head"])],
        "arm_l": [(0, SWORD_IDLE["arm_l"]), (5, (-30.0, 100.0, 60.0, 0.0, 6.0)), (18, (-30.0, 100.0, 60.0, 0.0, 6.0)),
                  (23, SWORD_IDLE["arm_l"])],
        "foot_l": [(0, (0.0, 0.0, 0.0, 0.0, 0.0)), (5, (0.02, -0.02, 0.0, -10.0, 0.0)),
                   (18, (0.02, -0.02, 0.0, -10.0, 0.0)), (23, (0.0, 0.0, 0.0, 0.0, 0.0))],
        "foot_r": [(0, (0.0, 0.0, 0.0, 0.0, 0.0)), (5, (-0.02, 0.02, 0.0, -14.0, 0.0)),
                   (18, (-0.02, 0.02, 0.0, -14.0, 0.0)), (23, (0.0, 0.0, 0.0, 0.0, 0.0))],
    }
    # the sword hand from the right shoulder (the arm's reach is about 0.22):
    # grip centre, blade, knuckles - blended in from the idle's arm and out again
    grip = Keys(N, False, g=[(0, (-0.03, -0.06, -0.20, 0.0, -0.82, -0.57, 0.0, -0.57, 0.82)),
                             (5, (0.12, -0.12, -0.10, 0.85, 0.35, 0.20, 0.0, 0.0, 1.0)),
                             (8, (-0.12, -0.15, -0.05, -0.75, -0.62, 0.05, 0.0, 0.0, 1.0)),
                             (17, (-0.15, -0.12, -0.06, -0.85, -0.50, 0.05, 0.0, 0.0, 1.0)),
                             (20, (-0.08, -0.16, -0.10, -0.40, -0.80, -0.30, 0.0, -0.3, 1.0)),
                             (23, (-0.03, -0.06, -0.20, 0.0, -0.82, -0.57, 0.0, -0.57, 0.82))],
                pole=[(0, (-0.6, 0.5, -0.6)), (5, (-0.3, 0.6, -0.7)), (8, (-0.4, 0.6, -0.7)),
                      (23, (-0.6, 0.5, -0.6))],
                w=[(0, 0.0), (4, 1.0), (19, 1.0), (23, 0.0)])

    def extra(P, f):
        if grip("w", f) > 0.01:
            P["grip_r"], P["pole_r"] = grip("g", f), grip("pole", f)
            P["grip_frame_r"] = "shoulder_r"
            P["_blend_r"] = grip("w", f)
    return keyed_blend(ctx, "spin_attack", SWORD_IDLE, k, extra)


def author_parry(ctx):
    """The blade snaps up across the body to meet a blow from above and to
    the right, turns it away to the left, and comes back down."""
    k = {
        "hips": [(0, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0)), (4, (0.0, 0.015, 0.04, -8.0, 0.0, -2.0)),
                 (9, (0.0, 0.0, 0.045, 6.0, 0.0, 2.0)), (17, (0.0, 0.004, 0.0, 0.0, 0.0, 1.0))],
        "spine": [(0, (0.5, 0.0, 0.0)), (4, (-4.0, -10.0, 0.0)), (9, (2.0, 10.0, 0.0)), (17, (0.5, 0.0, 0.0))],
        "head": [(0, REST["head"]), (4, (-8.0, 8.0, 0.0)), (9, (-2.0, -6.0, 0.0)), (17, REST["head"])],
        "arm_l": [(0, SWORD_IDLE["arm_l"]), (4, (-20.0, 70.0, 66.0, 0.0, 4.0)), (12, (-16.0, 60.0, 68.0, 0.0, 4.0)),
                  (17, SWORD_IDLE["arm_l"])],
        "foot_l": [(0, (0.0, 0.0, 0.0, 0.0, 0.0)), (3, (0.0, 0.0, 0.0, 0.0, 0.02)), (5, (0.01, -0.04, 0.0, 0.0, 0.0)),
                   (17, (0.0, 0.0, 0.0, 0.0, 0.0))],
    }
    N = ST.frames("parry")
    grip = Keys(N, False, g=[(0, (-0.03, -0.06, -0.20, 0.0, -0.82, -0.57, 0.0, -0.57, 0.82)),
                             (4, (0.03, -0.15, 0.10, 0.70, -0.10, 0.70, 0.0, -1.0, 0.0)),
                             (6, (0.04, -0.15, 0.11, 0.75, -0.15, 0.62, 0.0, -1.0, 0.0)),
                             (9, (0.10, -0.16, -0.03, 0.40, -0.70, -0.30, 0.3, -0.3, 0.9)),
                             (13, (-0.02, -0.12, -0.15, 0.10, -0.85, -0.45, 0.0, -0.45, 0.85)),
                             (17, (-0.03, -0.06, -0.20, 0.0, -0.82, -0.57, 0.0, -0.57, 0.82))],
                pole=[(0, (-0.6, 0.5, -0.6)), (5, (-0.8, 0.4, -0.3)), (17, (-0.6, 0.5, -0.6))],
                w=[(0, 0.0), (3, 1.0), (13, 1.0), (17, 0.0)])

    def extra(P, f):
        if grip("w", f) > 0.01:
            P["grip_r"], P["pole_r"] = grip("g", f), grip("pole", f)
            P["grip_frame_r"] = "shoulder_r"
            P["_blend_r"] = grip("w", f)
    return keyed_blend(ctx, "parry", SWORD_IDLE, k, extra)


SHIELD_UP = (-62.0, 104.0, 44.0, 2.0, 8.0)
SHIELD_STANCE = dict(SWORD_IDLE, hips=(0.0, 0.01, 0.045, -16.0, 0.0, 4.0), spine=(4.0, 12.0, 0.0),
                     neck=(-2.0, 2.0, 0.0), head=(-4.0, 2.0, 0.0), arm_l=SHIELD_UP,
                     foot_l=(0.01, -0.07, -6.0, 0.0, 0.0), foot_r=(-0.02, 0.05, 14.0, 0.0, 0.0))
SHIELD_SWORD = (-0.05, -0.12, -0.16, 0.15, -0.90, 0.25, 0.0, 0.3, 1.0)     # from the right shoulder


def author_shield_ready(ctx):
    """Behind the shield: the left forearm raised across the chest with the
    shield's face forward, the left side turned to the front, knees bent, the
    sword held back at the right hip, point forward; breathing."""
    N = ST.frames("shield_ready")

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] + 0.004 * b, h[3], h[4], h[5])
        a = P["arm_l"]
        P["arm_l"] = (a[0] + 1.5 * math.sin(two * f / N + 1.0), a[1], a[2], a[3], a[4])
        P["grip_r"] = SHIELD_SWORD
        P["grip_frame_r"] = "shoulder_r"
        P["pole_r"] = (-0.7, 0.5, -0.5)
    return keyed(ctx, "shield_ready", SHIELD_STANCE, {}, extra)


def author_shield_bash(ctx):
    """From behind the shield: a step in with the left foot, the shield driven
    forward with the shoulder behind it, a beat, and back behind it."""
    S0 = SHIELD_STANCE
    k = {
        "hips": [(0, S0["hips"]), (3, (0.0, 0.02, 0.06, -20.0, 0.0, 2.0)), (7, (0.0, -0.06, 0.05, -26.0, 0.0, 10.0)),
                 (11, (0.0, -0.065, 0.05, -26.0, 0.0, 10.0)), (19, S0["hips"])],
        "spine": [(0, S0["spine"]), (3, (2.0, 18.0, 0.0)), (7, (10.0, 20.0, 0.0)), (11, (10.0, 18.0, 0.0)),
                  (19, S0["spine"])],
        "arm_l": [(0, SHIELD_UP), (3, (-56.0, 118.0, 46.0, 0.0, 2.0)), (7, (-80.0, 70.0, 40.0, 2.0, 16.0)),
                  (11, (-78.0, 74.0, 40.0, 2.0, 14.0)), (19, SHIELD_UP)],
        "foot_l": [(0, S0["foot_l"]), (3, (0.01, -0.09, -6.0, 0.0, 0.03)), (6, (0.01, -0.17, -4.0, 0.0, 0.0)),
                   (13, (0.01, -0.17, -4.0, 0.0, 0.0)), (16, (0.01, -0.11, -6.0, 0.0, 0.025)), (19, S0["foot_l"])],
        "foot_r": [(0, S0["foot_r"]), (7, (-0.02, 0.05, 14.0, -12.0, 0.0)), (12, (-0.02, 0.05, 14.0, -10.0, 0.0)),
                   (19, S0["foot_r"])],
    }

    def extra(P, f):
        P["grip_r"] = SHIELD_SWORD
        P["grip_frame_r"] = "shoulder_r"
        P["pole_r"] = (-0.7, 0.5, -0.5)
    return keyed(ctx, "shield_bash", S0, k, extra)


# ================================================================== the weapons
def natural_knuckles(ctx, pose, key, G, A, fallback):
    """For a second hand on a haft or stock: the knuckles the way the forearm
    would carry on through the fist - from the shoulder towards the grip,
    made square to the grip axis."""
    side = "Left" if key == "l" else "Right"
    sh = ctx.sk.wpos(pose, f"mixamorig:{side}Arm")
    d = G - sh
    d = d - A * d.dot(A)
    if d.length < 1e-4:
        return fallback
    return d.normalized()


def weapon_hands(ctx, pose, basis, P, stance):
    """Put the hands on the weapon keyed in P:
       w_frame  the frame the rest is in (default the carrying hand's shoulder)
       w_grip   the carrying fist's grip centre
       w_axis   the axe's haft towards the head / the crossbow's stock towards the
                front / the bow's limbs, up
       w_face   the axe's edge / the crossbow's top / the bow's back (where it shoots)
       w_off    the second hand: this far (units) along the axis from the first
       w_side   ... and this far off it (in the frame)
       hand2    0..1: how much the second hand holds on (blended with its FK)
       draw     0..1 of the bow's full draw (the right hand on the string)
    Returns the misses and, for the bow, the string's slide (armature units)."""
    sk = ctx.sk
    carrier = "l" if stance == "bow" else "r"
    other = "r" if carrier == "l" else "l"
    o, R = frame_of(ctx, pose, P.get("w_frame", f"shoulder_{carrier}"))
    G = o + R @ Vector(P["w_grip"])
    A = (R @ Vector(P["w_axis"])).normalized()
    F = R @ Vector(P["w_face"])
    F = (F - A * F.dot(A)).normalized()
    miss = {}
    K = -F if stance == "crossbow" else F
    pole_c = R @ Vector(P.get(f"pole_{carrier}", ((0.6 if carrier == "l" else -0.6), 0.5, -0.6)))
    miss[carrier] = place_hand(ctx, pose, basis, carrier, G, A, K, pole_c)
    pose.update(sk.fk(basis))
    slide = 0.0
    G1, A1, _ = grip_world(ctx, pose, carrier)          # where the weapon really is now
    pole_o = R @ Vector(P.get(f"pole_{other}", ((0.6 if other == "l" else -0.6), 0.5, -0.6)))
    if stance == "bow":
        d = max(0.0, P.get("draw", 0.0))
        hn = "mixamorig:LeftHand"
        M = sk.W @ pose[hn]
        nock0 = M @ ctx.weapons["bow_nock"]
        back = (M.to_3x3() @ ctx.weapons["bow_back"]).normalized()
        if P.get("nock", 0.0) > 0.0:
            ho, hR = frame_of(ctx, pose, "head")
            anchor = ho + hR @ Vector(P.get("anchor", (-0.03, -0.075, -0.015)))
            full = max(0.0, (anchor - nock0).dot(back))
            dw = d * full
            slide = dw / ctx.scale
            nock = nock0 + back * dw
            Gr = nock + back * 0.012
            miss["r"] = place_hand(ctx, pose, basis, "r", Gr, A1, -back, pole_o)
            pose.update(sk.fk(basis))
        elif P.get("hand2", 0.0) > 0.0:
            # the right hand on the upper limb (a bar to block with)
            Gr = G1 + A1 * P.get("w_off", 0.17)
            Kr = natural_knuckles(ctx, pose, "r", Gr, A1, F)
            miss["r"] = place_hand(ctx, pose, basis, "r", Gr, A1, Kr, pole_o)
            pose.update(sk.fk(basis))
        return miss, slide
    if P.get("hand2", 1.0) > 0.0:
        G2 = G1 + A1 * P.get("w_off", 0.09) + R @ Vector(P.get("w_side", (0.0, 0.0, 0.0)))
        K2 = natural_knuckles(ctx, pose, other, G2, A1, F)
        if P.get("flip2"):
            K2 = -K2
        miss[other] = place_hand(ctx, pose, basis, other, G2, A1, K2, pole_o)
        pose.update(sk.fk(basis))
    return miss, slide


def stance_state(ctx, name, base, keys, stance, extra=None):
    """A keyed state of a weapon stance: the body from the keys, the hands on
    the weapon (weapon_hands); the second hand blended with its FK by hand2.
    Returns (frames, bone extras)."""
    N = ST.frames(name)
    K = Keys(N, ST.STATE[name]["loops"], **keys)
    frames, slides, worst = [], [], {}
    other = "r" if stance == "bow" else "l"
    for f in range(N):
        P = dict(base)
        P.update(evaluate(K, f))
        if extra:
            extra(P, f)
        box = {}

        def hands(pose, basis, P=P, box=box):
            box["miss"], box["slide"] = weapon_hands(ctx, pose, basis, P, stance)
        res = pose_frame(ctx, P, hands)
        if stance == "bow":
            h2 = P["nock"] if P.get("nock", 0.0) > 0.0 else P.get("hand2", 0.0)
        else:
            h2 = P.get("hand2", 1.0)
        if 0.0 < h2 < 0.999 or (h2 <= 0.0 and stance != "bow"):
            # the second hand partly (or not) on the weapon: mix with its FK arm
            Pf = dict(P)
            Pf["hand2"] = 0.0
            Pf["draw"] = 0.0
            Pf["nock"] = 0.0
            fk = pose_frame(ctx, Pf, lambda pose, basis, P=Pf: weapon_hands(ctx, pose, basis, P, stance))
            basis = dict(res[0])
            side = "Left" if other == "l" else "Right"
            for part in ("Arm", "ForeArm", "Hand"):
                n = f"mixamorig:{side}{part}"
                qa, qb = fk[0][n].to_quaternion(), res[0][n].to_quaternion()
                basis[n] = SA.Skel.basis_matrix(qa.slerp(qb, smooth(max(h2, 0.0))))
            res = (basis, res[1], res[2])
        frames.append(res)
        slides.append(box.get("slide", 0.0))
        for k, m in box.get("miss", {}).items():
            if k == other and h2 < 0.999:
                continue
            worst[k] = max(worst.get(k, 0.0), m)
    if worst:
        log(f"{name}: hands miss the weapon by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in worst.items()))
    return frames, slides


def stance_extras(name, N, slides, arrow=None, bolt=None):
    """The weapon bones per frame: (location, scale) for the string, the arrow
    and the bolt. arrow / bolt: per-frame 0/1 (None: the stance's default)."""
    st = ST.STATE[name]["stance"]
    out = {}
    if st == "bow":
        out["bow_string"] = [(slides[f], 1.0) for f in range(N)]
        out["bow_arrow"] = [(slides[f], (arrow[f] if arrow else 0.0)) for f in range(N)]
    if st == "crossbow":
        out["xbow_bolt"] = [(0.0, (bolt[f] if bolt else 1.0)) for f in range(N)]
    return out


# ------------------------------------------------------------------ the axe
GAP = 0.15 / SA.METRES_PER_UNIT          # 15 cm between the fists on the haft, in units
# carried across the body: the right fist low at the right, the head up by the
# left shoulder, the left fist above the right
AXE_PORT = dict(w_grip=(0.03, -0.14, -0.15), w_axis=(0.55, -0.15, 0.82), w_face=(0.15, -0.95, -0.1),
                w_off=GAP, pole_r=(-0.7, 0.4, -0.6), pole_l=(0.7, 0.3, -0.6))
AXE_STANCE = dict(REST, hips=(0.0, 0.01, 0.03, -8.0, 0.0, 4.0), spine=(4.0, 6.0, 0.0), head=(-4.0, 2.0, 0.0),
                  foot_l=(0.012, -0.045, -4.0, 0.0, 0.0), foot_r=(-0.02, 0.035, 12.0, 0.0, 0.0),
                  fist_l=1.0, fist_r=1.0, **AXE_PORT)


def author_axe_idle(ctx, name="axe_idle", crouch=False):
    N = ST.frames(name)
    base = dict(AXE_STANCE)
    if crouch:
        base.update(hips=(0.0, 0.035, 0.15, -8.0, 0.0, 14.0), spine=(12.0, 6.0, 0.0),
                    neck=CROUCH["neck"], head=CROUCH["head"], foot_l=CROUCH["foot_l"], foot_r=CROUCH["foot_r"],
                    w_grip=(0.03, -0.15, -0.13))

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0] + 0.004 * math.sin(two * f / N + 0.5), h[1], h[2] + 0.003 * b, h[3], h[4], h[5])
        P["spine"] = (P["spine"][0] - 1.0 * b, P["spine"][1], P["spine"][2])
        P["head"] = (P["head"][0], P["head"][1] + 4.0 * math.sin(two * f / N + 2.0), P["head"][2])
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.006 * math.sin(two * f / N + 1.0))
    frames, slides = stance_state(ctx, name, base, {}, "axe", extra)
    return frames, stance_extras(name, N, slides)


def stance_gait_arms(ctx, stance, carry):
    """Arms for a stance's gait: the weapon carried (carry(phi) -> the w_* channels)."""
    def arms(phi, pose, basis, ops):
        if pose is None:
            return
        P = carry(phi)
        weapon_hands(ctx, pose, basis, P, stance)
    return arms


def author_stance_gait(ctx, name, stance, gait, carry):
    frames = author_gait(ctx, name, gait, ST.STATE[name]["speed"], arms=stance_gait_arms(ctx, stance, carry),
                         sword=False)
    N = ST.frames(name)
    return frames, stance_extras(name, N, [0.0] * N)


def axe_carry(bob):
    def carry(phi):
        P = dict(AXE_PORT)
        g = P["w_grip"]
        b = math.sin(2 * two * phi)
        P["w_grip"] = (g[0], g[1], g[2] + bob * b)
        return P
    return carry


STANCE_GAITS = {
    "walk": dict(SA.GAITS["walk"], arm=6.0, yaw=4.0, counter=0.6),
    "run": dict(SA.GAITS["run"], arm=8.0, yaw=6.0, counter=0.6, lean=10.0),
    "sprint": dict(SA.GAITS["sprint"], arm=10.0, yaw=7.0, counter=0.6, lean=15.0),
    "crouch_walk": dict(CROUCH_GAITS["crouch_walk"], arm=5.0),
}


def author_axe_attack(ctx):
    """A diagonal chop: the axe swung up over the right shoulder, the body
    turning away; then down across the body to the lower left with a step,
    through, and back to the carry."""
    N = ST.frames("axe_attack")
    S0 = AXE_STANCE
    k = {
        "hips": [(0, S0["hips"]), (6, (0.0, 0.02, 0.04, -26.0, 0.0, 0.0)), (10, (0.0, -0.03, 0.06, 10.0, 0.0, 10.0)),
                 (14, (0.0, -0.04, 0.07, 26.0, 0.0, 14.0)), (17, (0.0, -0.035, 0.065, 22.0, 0.0, 12.0)),
                 (23, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-4.0, -20.0, 0.0)), (10, (8.0, 10.0, 0.0)), (14, (14.0, 22.0, 0.0)),
                  (17, (12.0, 18.0, 0.0)), (23, S0["spine"])],
        "head": [(0, S0["head"]), (6, (-6.0, 18.0, 0.0)), (12, (4.0, -14.0, 0.0)), (17, (4.0, -14.0, 0.0)),
                 (23, S0["head"])],
        "foot_l": [(0, S0["foot_l"]), (7, (0.012, -0.045, -4.0, 0.0, 0.03)), (10, (0.03, -0.11, -6.0, 0.0, 0.0)),
                   (19, (0.03, -0.11, -6.0, 0.0, 0.0)), (23, S0["foot_l"])],
        "foot_r": [(0, S0["foot_r"]), (12, (-0.02, 0.035, 18.0, -14.0, 0.0)), (18, (-0.02, 0.035, 16.0, -10.0, 0.0)),
                   (23, S0["foot_r"])],
        "w_grip": [(0, AXE_PORT["w_grip"]), (6, (0.0, -0.04, 0.12)), (10, (0.08, -0.19, 0.0)),
                   (13, (0.14, -0.14, -0.13)), (17, (0.14, -0.12, -0.15)), (23, AXE_PORT["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (6, (0.30, 0.60, 0.74)), (10, (-0.15, -0.95, -0.25)),
                   (13, (0.55, -0.45, -0.70)), (17, (0.6, -0.3, -0.74)), (23, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (6, (0.0, -0.7, 0.7)), (10, (0.3, 0.2, -0.93)),
                   (13, (0.75, 0.3, 0.6)), (17, (0.7, 0.3, 0.6)), (23, AXE_PORT["w_face"])],
        "w_off": [(0, GAP), (4, -GAP), (19, -GAP), (23, GAP)],
        "hand2": [(0, 1.0), (2, 0.4), (4, 1.0), (19, 1.0), (21, 0.4), (23, 1.0)],
    }
    frames, slides = stance_state(ctx, "axe_attack", S0, k, "axe")
    return frames, stance_extras("axe_attack", N, slides)


def author_axe_heavy_attack(ctx):
    """The heavy blow: the axe heaved up over the head, its head hanging down
    the back, a lean back - then a step and a chop straight down in front to
    the ground, a beat with the head in the dirt, and the axe hauled back up."""
    N = ST.frames("axe_heavy_attack")
    S0 = AXE_STANCE
    k = {
        "hips": [(0, S0["hips"]), (10, (0.0, 0.02, 0.0, -4.0, 0.0, -6.0)), (12, (0.0, 0.02, 0.0, -4.0, 0.0, -6.0)),
                 (16, (0.0, -0.05, 0.10, 0.0, 0.0, 18.0)), (24, (0.0, -0.05, 0.11, 0.0, 0.0, 20.0)),
                 (31, S0["hips"])],
        "spine": [(0, S0["spine"]), (10, (-12.0, 0.0, 0.0)), (12, (-12.0, 0.0, 0.0)), (16, (24.0, 0.0, 0.0)),
                  (24, (26.0, 0.0, 0.0)), (31, S0["spine"])],
        "neck": [(0, S0["neck"]), (10, (-6.0, 0.0, 0.0)), (16, (-16.0, 0.0, 0.0)), (24, (-18.0, 0.0, 0.0)),
                 (31, S0["neck"])],
        "head": [(0, S0["head"]), (10, (-8.0, 0.0, 0.0)), (16, (-10.0, 0.0, 0.0)), (31, S0["head"])],
        "foot_l": [(0, S0["foot_l"]), (12, (0.012, -0.045, -4.0, 0.0, 0.035)), (15, (0.03, -0.14, -2.0, 0.0, 0.0)),
                   (26, (0.03, -0.14, -2.0, 0.0, 0.0)), (29, (0.02, -0.08, -4.0, 0.0, 0.03)), (31, S0["foot_l"])],
        "foot_r": [(0, S0["foot_r"]), (8, (-0.02, 0.035, 12.0, -16.0, 0.0)), (12, (-0.02, 0.035, 12.0, -16.0, 0.0)),
                   (17, (-0.02, 0.035, 12.0, -8.0, 0.0)), (31, S0["foot_r"])],
        "w_frame": "shoulder_r",
        "w_grip": [(0, AXE_PORT["w_grip"]), (5, (0.04, -0.06, 0.06)), (10, (0.06, -0.02, 0.16)),
                   (12, (0.06, -0.02, 0.17)), (15, (0.06, -0.20, 0.02)), (17, (0.06, -0.18, -0.15)),
                   (24, (0.06, -0.17, -0.17)), (31, AXE_PORT["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (5, (0.4, 0.2, 0.9)), (10, (0.05, 0.85, 0.52)), (12, (0.05, 0.86, 0.5)),
                   (15, (0.0, -0.75, 0.66)), (17, (0.0, -0.55, -0.83)), (24, (0.0, -0.5, -0.86)),
                   (31, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (5, (0.0, -0.9, 0.2)), (10, (0.0, -0.5, 0.86)), (12, (0.0, -0.5, 0.86)),
                   (15, (0.0, -0.66, -0.75)), (17, (0.0, -0.83, 0.55)), (24, (0.0, -0.86, 0.5)),
                   (31, AXE_PORT["w_face"])],
        "w_off": [(0, GAP), (3, -GAP), (27, -GAP), (31, GAP)],
        "hand2": [(0, 1.0), (1, 0.4), (3, 1.0), (27, 1.0), (29, 0.4), (31, 1.0)],
    }
    frames, slides = stance_state(ctx, "axe_heavy_attack", S0, k, "axe")
    return frames, stance_extras("axe_heavy_attack", N, slides)




def author_axe_spin_attack(ctx):
    """The axe's spin: turned away with the axe across to the left, then a full
    turn with it held out flat at the right in both hands, and back."""
    N = ST.frames("axe_spin_attack")
    S0 = AXE_STANCE
    out = (-0.12, -0.15, -0.07)
    k = {
        "spin": [(0, 0.0), (6, 45.0), (9, 20.0), (12, -80.0), (16, -200.0), (20, -300.0), (23, -350.0),
                 (26, -360.0), (29, -360.0)],
        "hips": [(0, S0["hips"]), (6, (0.0, 0.0, 0.08, -8.0, 0.0, 8.0)), (22, (0.0, 0.0, 0.08, -8.0, 0.0, 8.0)),
                 (29, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (8.0, 30.0, 0.0)), (10, (6.0, 0.0, 0.0)), (14, (6.0, -24.0, 0.0)),
                  (22, (6.0, -14.0, 0.0)), (29, S0["spine"])],
        "head": [(0, S0["head"]), (6, (-4.0, -24.0, 0.0)), (14, (-4.0, 28.0, 0.0)), (22, (-4.0, 12.0, 0.0)),
                 (29, S0["head"])],
        "foot_l": [(0, S0["foot_l"]), (6, (0.03, -0.03, 0.0, -12.0, 0.0)), (23, (0.03, -0.03, 0.0, -12.0, 0.0)),
                   (29, S0["foot_l"])],
        "foot_r": [(0, S0["foot_r"]), (6, (-0.03, 0.03, 10.0, -14.0, 0.0)), (23, (-0.03, 0.03, 10.0, -14.0, 0.0)),
                   (29, S0["foot_r"])],
        "w_grip": [(0, AXE_PORT["w_grip"]), (6, (0.13, -0.12, -0.08)), (10, (-0.10, -0.15, -0.07)),
                   (12, out), (23, out), (26, (-0.04, -0.16, -0.12)), (29, AXE_PORT["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (6, (0.85, 0.45, 0.25)), (10, (-0.6, -0.8, 0.0)),
                   (12, (-0.8, -0.55, 0.05)), (23, (-0.8, -0.55, 0.05)), (26, (0.0, -0.8, 0.6)),
                   (29, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (6, (0.0, 0.0, 1.0)), (10, (0.8, -0.6, 0.0)), (12, (0.55, -0.8, 0.0)),
                   (23, (0.55, -0.8, 0.0)), (26, (0.0, -0.6, -0.8)), (29, AXE_PORT["w_face"])],
        # the left fist above the right while the axe is across to the left;
        # it lets go as the axe sweeps across and takes it again by the butt,
        # below the right, once it is held out flat
        "w_off": [(0, GAP), (6, GAP), (10, -GAP), (25, -GAP), (29, GAP)],
        "hand2": [(0, 1.0), (4, 1.0), (6, 0.0), (10, 0.0), (12, 1.0), (25, 1.0), (27, 0.4), (29, 1.0)],
    }
    frames, slides = stance_state(ctx, "axe_spin_attack", S0, k, "axe")
    return frames, stance_extras("axe_spin_attack", N, slides)


def author_axe_crouch_attack(ctx):
    """From the crouch: the axe drawn back low at the right, swept flat across
    in front at knee height to the left, and back."""
    N = ST.frames("axe_crouch_attack")
    C = dict(AXE_STANCE, hips=(0.0, 0.035, 0.15, -8.0, 0.0, 14.0), spine=(12.0, 6.0, 0.0),
             neck=CROUCH["neck"], head=CROUCH["head"], foot_l=CROUCH["foot_l"], foot_r=CROUCH["foot_r"],
             w_grip=(0.03, -0.15, -0.13))
    k = {
        "hips": [(0, C["hips"]), (6, (0.0, 0.035, 0.16, -26.0, 0.0, 16.0)), (11, (0.0, 0.0, 0.17, 12.0, 0.0, 20.0)),
                 (15, (0.0, 0.0, 0.17, 28.0, 0.0, 20.0)), (23, C["hips"])],
        "spine": [(0, C["spine"]), (6, (14.0, -24.0, 0.0)), (11, (18.0, 8.0, 0.0)), (15, (18.0, 22.0, 0.0)),
                  (23, C["spine"])],
        "head": [(0, C["head"]), (6, (-14.0, 20.0, 0.0)), (13, (-10.0, -16.0, 0.0)), (23, C["head"])],
        "w_grip": [(0, C["w_grip"]), (6, (-0.10, -0.06, -0.12)), (10, (0.0, -0.20, -0.08)),
                   (14, (0.14, -0.14, -0.12)), (18, (0.14, -0.12, -0.13)), (23, C["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (6, (-0.7, 0.6, -0.1)), (10, (-0.3, -0.95, -0.1)),
                   (14, (0.7, -0.7, -0.1)), (18, (0.75, -0.6, -0.2)), (23, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (6, (-0.6, -0.7, 0.0)), (10, (0.95, -0.3, 0.0)),
                   (14, (0.7, 0.7, 0.0)), (18, (0.6, 0.75, 0.0)), (23, AXE_PORT["w_face"])],
        "w_off": [(0, GAP), (4, -GAP), (19, -GAP), (23, GAP)],
        "hand2": [(0, 1.0), (2, 0.4), (4, 1.0), (19, 1.0), (21, 0.4), (23, 1.0)],
    }
    frames, slides = stance_state(ctx, "axe_crouch_attack", C, k, "axe")
    return frames, stance_extras("axe_crouch_attack", N, slides)


AXE_GUARD = dict(w_grip=(0.0, -0.17, -0.05), w_axis=(0.9, -0.1, 0.42), w_face=(0.0, -0.3, 0.95), w_off=1.4 * GAP)


def author_axe_parry(ctx):
    """The haft thrust up flat in front of the face, both fists wide on it, to
    catch a blow from above; a shove, and back to the carry."""
    N = ST.frames("axe_parry")
    S0 = AXE_STANCE
    up = dict(w_grip=(0.0, -0.15, 0.08), w_axis=(0.97, -0.1, 0.2), w_face=(0.0, -0.2, 0.98))
    k = {
        "hips": [(0, S0["hips"]), (4, (0.0, 0.02, 0.06, -4.0, 0.0, -2.0)), (9, (0.0, -0.01, 0.05, -4.0, 0.0, 4.0)),
                 (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (-6.0, 2.0, 0.0)), (9, (4.0, 2.0, 0.0)), (17, S0["spine"])],
        "head": [(0, S0["head"]), (4, (-12.0, 0.0, 0.0)), (17, S0["head"])],
        "w_grip": [(0, AXE_PORT["w_grip"]), (4, up["w_grip"]), (7, (0.0, -0.17, 0.09)), (10, (0.0, -0.18, 0.05)),
                   (17, AXE_PORT["w_grip"])],
        "w_axis": [(0, AXE_PORT["w_axis"]), (4, up["w_axis"]), (10, (0.95, -0.1, 0.3)), (17, AXE_PORT["w_axis"])],
        "w_face": [(0, AXE_PORT["w_face"]), (4, up["w_face"]), (10, (0.0, -0.4, 0.9)), (17, AXE_PORT["w_face"])],
        "w_off": [(0, GAP), (4, 1.4 * GAP), (12, 1.4 * GAP), (17, GAP)],
    }
    frames, slides = stance_state(ctx, "axe_parry", S0, k, "axe")
    return frames, stance_extras("axe_parry", N, slides)


def author_axe_block(ctx):
    """Braced behind the haft: held across in front of the chest, fists wide,
    knees bent; breathing."""
    N = ST.frames("axe_block")
    base = dict(AXE_STANCE, hips=(0.0, 0.015, 0.06, -10.0, 0.0, 6.0), spine=(6.0, 8.0, 0.0), **AXE_GUARD)

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] + 0.004 * b, h[3], h[4], h[5])
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.004 * math.sin(two * f / N + 0.8))
    frames, slides = stance_state(ctx, "axe_block", base, {}, "axe", extra)
    return frames, stance_extras("axe_block", N, slides)


# ------------------------------------------------------------------ the bow
# carried low in the left hand: limbs along the fist (forward and down), no arrow
BOW_LOW = dict(w_frame="shoulder_l", w_grip=(0.02, -0.06, -0.20), w_axis=(0.0, -0.85, -0.5),
               w_face=(-0.2, 0.3, -0.9), pole_l=(0.7, 0.4, -0.6))
BOW_STANCE = dict(REST, fist_l=1.0, fist_r=0.4, **BOW_LOW)
# aiming: turned side-on, the left arm out at the target, the bow upright
AIM_BODY = dict(hips=(0.0, 0.0, 0.025, -48.0, 0.0, 2.0), spine=(2.0, -30.0, 0.0), neck=(-2.0, 30.0, 0.0),
                head=(-4.0, 44.0, 4.0), foot_l=(0.02, -0.05, -50.0, 0.0, 0.0), foot_r=(-0.03, 0.05, -30.0, 0.0, 0.0))
AIM = dict(w_frame="shoulder_l", w_grip=(0.0, -0.20, 0.0), w_axis=(0.15, 0.0, 0.99), w_face=(0.0, -1.0, 0.0),
           pole_l=(0.5, 0.3, -0.8), pole_r=(-0.7, 0.6, -0.2))


def author_bow_idle(ctx, name="bow_idle", crouch=False):
    N = ST.frames(name)
    base = dict(BOW_STANCE)
    if crouch:
        base.update(CROUCH_REST)
        base.update(BOW_LOW, fist_l=1.0, fist_r=0.4, arm_r=(-10.0, 30.0, 70.0, 0.0, 0.0))

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0] + 0.004 * math.sin(two * f / N + 0.5), h[1], h[2] + 0.003 * b, h[3], h[4], h[5])
        P["head"] = (P["head"][0], P["head"][1] + 4.0 * math.sin(two * f / N + 2.0), P["head"][2])
        a = P["arm_r"]
        P["arm_r"] = (a[0] + 2.0 * math.sin(two * f / N + 1.9), a[1], a[2], a[3], a[4])
    frames, slides = stance_state(ctx, name, base, {}, "bow", extra)
    return frames, stance_extras(name, N, slides)


def bow_carry(bob):
    def carry(phi):
        P = dict(BOW_LOW)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1] - 0.02 * math.cos(two * phi), g[2] + bob * math.sin(2 * two * phi))
        return P
    return carry


def bow_draw_keys(N, body0, crouch):
    """From the carry: the right hand to the hip for an arrow and to the
    string, the bow raised upright as she turns side-on, and drawn to the
    jaw; held there (the game holds the last frame while aiming)."""
    aim_body = dict(AIM_BODY)
    if crouch:
        aim_body = dict(aim_body, hips=(0.0, 0.03, 0.16, -48.0, 0.0, 10.0), spine=(8.0, -30.0, 0.0),
                        foot_l=(0.03, -0.06, -40.0, 0.0, 0.0), foot_r=(-0.03, 0.06, -20.0, 0.0, 0.0))
    k = {}
    for ch in ("hips", "spine", "neck", "head", "foot_l", "foot_r"):
        k[ch] = [(0, body0[ch]), (6, body0[ch]), (13, aim_body[ch]), (N - 1, aim_body[ch])]
    k["w_grip"] = [(0, BOW_LOW["w_grip"]), (8, (0.02, -0.10, -0.12)), (13, AIM["w_grip"]), (N - 1, AIM["w_grip"])]
    k["w_axis"] = [(0, BOW_LOW["w_axis"]), (8, (0.1, -0.5, 0.86)), (13, AIM["w_axis"]), (N - 1, AIM["w_axis"])]
    k["w_face"] = [(0, BOW_LOW["w_face"]), (8, (0.3, -0.9, 0.2)), (13, AIM["w_face"]), (N - 1, AIM["w_face"])]
    k["pole_l"] = [(0, BOW_LOW["pole_l"]), (13, AIM["pole_l"]), (N - 1, AIM["pole_l"])]
    k["arm_r"] = [(0, (2.5, 13.0, 72.0, 0.0, 0.0)), (4, (18.0, 30.0, 74.0, 0.0, 0.0)), (7, (-20.0, 60.0, 70.0, 0.0, 0.0)),
                  (N - 1, (-20.0, 60.0, 70.0, 0.0, 0.0))]
    k["fist_r"] = [(0, 0.4), (4, 1.0), (9, 0.7), (N - 1, 0.6)]
    k["draw"] = [(0, 0.0), (10, 0.0), (14, 0.2), (21, 1.0), (N - 1, 1.0)]
    k["nock"] = [(0, 0.0), (6, 0.0), (10, 1.0), (N - 1, 1.0)]
    arrow = [1.0 if f >= 5 else 0.0 for f in range(N)]
    return k, arrow


def author_bow_draw(ctx, name="bow_draw", crouch=False):
    N = ST.frames(name)
    base = dict(BOW_STANCE)
    if crouch:
        base.update(CROUCH_REST)
        base.update(BOW_LOW, fist_l=1.0, fist_r=0.4)
    k, arrow = bow_draw_keys(N, base, crouch)
    # the hand reaching for the arrow (to the right hip), then onto the string
    frames, slides = stance_state(ctx, name, dict(base, **{"anchor": (-0.03, -0.075, -0.015)}), k, "bow")
    return frames, stance_extras(name, N, slides, arrow=arrow)


def author_bow_fire(ctx, name="bow_fire", crouch=False):
    """Loosed: the string snaps forward and the arrow is gone, the drawing hand
    flies back past the jaw; a beat; the bow comes down and she turns back."""
    N = ST.frames(name)
    base = dict(BOW_STANCE)
    if crouch:
        base.update(CROUCH_REST)
        base.update(BOW_LOW, fist_l=1.0, fist_r=0.4)
    aim_body = dict(AIM_BODY)
    if crouch:
        aim_body = dict(aim_body, hips=(0.0, 0.03, 0.16, -48.0, 0.0, 10.0), spine=(8.0, -30.0, 0.0),
                        foot_l=(0.03, -0.06, -40.0, 0.0, 0.0), foot_r=(-0.03, 0.06, -20.0, 0.0, 0.0))
    k = {}
    for ch in ("hips", "spine", "neck", "head", "foot_l", "foot_r"):
        k[ch] = [(0, aim_body[ch]), (7, aim_body[ch]), (16, base[ch]), (N - 1, base[ch])]
    k["w_grip"] = [(0, AIM["w_grip"]), (2, (0.0, -0.205, 0.01)), (7, AIM["w_grip"]), (14, (0.02, -0.08, -0.15)),
                   (N - 1, BOW_LOW["w_grip"])]
    k["w_axis"] = [(0, AIM["w_axis"]), (7, AIM["w_axis"]), (14, (0.05, -0.6, 0.8)), (N - 1, BOW_LOW["w_axis"])]
    k["w_face"] = [(0, AIM["w_face"]), (7, AIM["w_face"]), (14, (0.2, -0.8, -0.5)), (N - 1, BOW_LOW["w_face"])]
    k["pole_l"] = [(0, AIM["pole_l"]), (7, AIM["pole_l"]), (N - 1, BOW_LOW["pole_l"])]
    k["draw"] = [(0, 1.0), (1, 0.0), (N - 1, 0.0)]
    k["nock"] = [(0, 1.0), (1, 0.6), (3, 0.0), (N - 1, 0.0)]
    # the drawing hand: off the string, back past the jaw, then down
    k["arm_r"] = [(0, (-20.0, 60.0, 70.0, 0.0, 0.0)), (2, (-6.0, 118.0, 30.0, 4.0, 0.0)),
                  (7, (-6.0, 112.0, 34.0, 4.0, 0.0)), (13, (-4.0, 50.0, 64.0, 0.0, 0.0)),
                  (N - 1, (2.5, 13.0, 72.0, 0.0, 0.0))]
    k["fist_r"] = [(0, 0.6), (2, 0.15), (10, 0.3), (N - 1, 0.4)]
    frames, slides = stance_state(ctx, name, base, k, "bow")
    return frames, stance_extras(name, N, slides, arrow=[0.0] * N)


def author_bow_parry(ctx):
    """The bow swept up flat in front of the face in both hands to catch a
    blow, a shove, and back down."""
    N = ST.frames("bow_parry")
    S0 = BOW_STANCE
    up = dict(w_grip=(-0.06, -0.18, 0.06), w_axis=(-0.95, -0.1, 0.3), w_face=(0.0, -0.3, 0.95))
    k = {
        "hips": [(0, S0["hips"]), (4, (0.0, 0.02, 0.05, 0.0, 0.0, -2.0)), (9, (0.0, -0.01, 0.04, 0.0, 0.0, 4.0)),
                 (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (-6.0, 0.0, 0.0)), (9, (4.0, 0.0, 0.0)), (17, S0["spine"])],
        "head": [(0, S0["head"]), (4, (-12.0, 0.0, 0.0)), (17, S0["head"])],
        "w_grip": [(0, BOW_LOW["w_grip"]), (4, up["w_grip"]), (7, (-0.06, -0.20, 0.07)), (10, (-0.06, -0.20, 0.04)),
                   (17, BOW_LOW["w_grip"])],
        "w_axis": [(0, BOW_LOW["w_axis"]), (4, up["w_axis"]), (10, (-0.95, -0.15, 0.25)), (17, BOW_LOW["w_axis"])],
        "w_face": [(0, BOW_LOW["w_face"]), (4, up["w_face"]), (10, (0.0, -0.4, 0.9)), (17, BOW_LOW["w_face"])],
        "w_off": 0.17,
        "hand2": [(0, 0.0), (3, 1.0), (12, 1.0), (16, 0.0), (17, 0.0)],
        "fist_r": [(0, 0.4), (3, 1.0), (13, 1.0), (17, 0.4)],
    }
    frames, slides = stance_state(ctx, "bow_parry", S0, k, "bow")
    return frames, stance_extras("bow_parry", N, slides)


def author_bow_block(ctx):
    """The bow held across in front of the chest in both hands like a staff,
    braced; breathing."""
    N = ST.frames("bow_block")
    base = dict(BOW_STANCE, hips=(0.0, 0.015, 0.05, 0.0, 0.0, 5.0), spine=(5.0, 0.0, 0.0),
                w_grip=(-0.05, -0.17, -0.07), w_axis=(-0.97, -0.05, 0.22), w_face=(0.0, -0.95, 0.3),
                w_off=0.17, hand2=1.0, fist_r=1.0)

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] + 0.004 * b, h[3], h[4], h[5])
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.004 * math.sin(two * f / N + 0.8))
    frames, slides = stance_state(ctx, "bow_block", base, {}, "bow", extra)
    return frames, stance_extras("bow_block", N, slides)


# ------------------------------------------------------------------ the crossbow
XB_FORE = 0.18 / SA.METRES_PER_UNIT
# at the low ready: held across the waist, the stock pointing forward, left and
# down, the left hand under it in front of the trigger
XB_LOW = dict(w_grip=(0.02, -0.07, -0.10), w_axis=(0.6, -0.6, -0.5), w_face=(0.0, 0.0, 1.0),
              w_off=XB_FORE, w_side=(0.0, 0.0, -0.02), pole_r=(-0.7, 0.4, -0.6), pole_l=(0.6, 0.2, -0.8))
XB_STANCE = dict(REST, hips=(0.0, 0.01, 0.02, -6.0, 0.0, 3.0), spine=(3.0, 4.0, 0.0), fist_l=1.0, fist_r=1.0,
                 foot_l=(0.01, -0.035, -4.0, 0.0, 0.0), foot_r=(-0.015, 0.03, 10.0, 0.0, 0.0), **XB_LOW)
# aimed: the butt at the shoulder, level, the cheek down to it
# crouched: the stock lower, clear of the thighs
XB_CROUCH_GRIP = (0.05, -0.10, -0.12)
XB_AIM = dict(w_grip=(0.01, -0.13, 0.04), w_axis=(0.05, -1.0, 0.0), w_face=(0.0, 0.0, 1.0))
XB_AIM_BODY = dict(hips=(0.0, 0.005, 0.03, -14.0, 0.0, 4.0), spine=(4.0, 10.0, 0.0), neck=(4.0, 0.0, 0.0),
                   head=(6.0, 6.0, 8.0))


def author_crossbow_idle(ctx, name="crossbow_idle", crouch=False):
    N = ST.frames(name)
    base = dict(XB_STANCE)
    if crouch:
        base.update(hips=(0.0, 0.035, 0.15, -6.0, 0.0, 14.0), spine=(12.0, 4.0, 0.0), neck=CROUCH["neck"],
                    head=CROUCH["head"], foot_l=CROUCH["foot_l"], foot_r=CROUCH["foot_r"],
                    w_grip=XB_CROUCH_GRIP)

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0] + 0.004 * math.sin(two * f / N + 0.5), h[1], h[2] + 0.003 * b, h[3], h[4], h[5])
        P["head"] = (P["head"][0], P["head"][1] + 4.0 * math.sin(two * f / N + 2.0), P["head"][2])
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.005 * math.sin(two * f / N + 1.0))
    frames, slides = stance_state(ctx, name, base, {}, "crossbow", extra)
    return frames, stance_extras(name, N, slides)


def xbow_carry(bob):
    def carry(phi):
        P = dict(XB_LOW)
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + bob * math.sin(2 * two * phi))
        return P
    return carry


def author_crossbow_fire(ctx, name="crossbow_fire", crouch=False):
    """Up to the shoulder and aimed; the shot - the bolt gone, a kick up and
    back; down to the hip, and a new bolt laid in the groove by the left hand;
    back to the ready."""
    N = ST.frames(name)
    base = dict(XB_STANCE)
    aim_body = dict(XB_AIM_BODY)
    if crouch:
        base.update(hips=(0.0, 0.035, 0.15, -6.0, 0.0, 14.0), spine=(12.0, 4.0, 0.0), neck=CROUCH["neck"],
                    head=CROUCH["head"], foot_l=CROUCH["foot_l"], foot_r=CROUCH["foot_r"], w_grip=XB_CROUCH_GRIP)
        aim_body = dict(hips=(0.0, 0.03, 0.15, -14.0, 0.0, 12.0), spine=(8.0, 10.0, 0.0), neck=(0.0, 0.0, 0.0),
                        head=(0.0, 6.0, 8.0))
    k = {}
    for ch in ("hips", "spine", "neck", "head"):
        k[ch] = [(0, base[ch]), (7, aim_body[ch]), (15, aim_body[ch]), (19, base[ch]), (N - 1, base[ch])]
    kick = (0.012, -0.10, 0.06)
    k["w_grip"] = [(0, base["w_grip"]), (7, XB_AIM["w_grip"]), (10, XB_AIM["w_grip"]), (11, (0.01, -0.12, 0.05)),
                   (14, XB_AIM["w_grip"]), (19, base["w_grip"]), (N - 1, base["w_grip"])]
    k["w_axis"] = [(0, base["w_axis"]), (7, XB_AIM["w_axis"]), (10, XB_AIM["w_axis"]), (11, (0.05, -0.97, 0.22)),
                   (14, XB_AIM["w_axis"]), (19, base["w_axis"]), (N - 1, base["w_axis"])]
    k["w_face"] = hold((0.0, 0.0, 1.0), 0, N - 1)
    # the left hand leaves the stock for a bolt at the hip and lays it in
    k["hand2"] = [(0, 1.0), (19, 1.0), (21, 0.0), (23, 0.0), (26, 1.0), (N - 1, 1.0)]
    k["arm_l"] = [(0, (2.5, 13.0, 72.0, 0.0, 0.0)), (20, (6.0, 30.0, 70.0, 0.0, 0.0)), (22, (14.0, 20.0, 74.0, 0.0, 0.0)),
                  (24, (-16.0, 70.0, 66.0, 0.0, 4.0)), (N - 1, (-16.0, 70.0, 66.0, 0.0, 4.0))]
    k["w_side"] = [(0, (0.0, 0.0, -0.02)), (23, (0.0, 0.0, -0.02)), (25, (0.0, 0.0, 0.03)), (27, (0.0, 0.0, -0.02)),
                   (N - 1, (0.0, 0.0, -0.02))]
    bolt = [0.0 if 10 <= f < 25 else 1.0 for f in range(N)]
    frames, slides = stance_state(ctx, name, base, k, "crossbow")
    return frames, stance_extras(name, N, slides, bolt=bolt)


def author_crossbow_parry(ctx):
    """The crossbow thrust up flat in both hands to catch a blow from above,
    a shove, and back to the ready."""
    N = ST.frames("crossbow_parry")
    S0 = XB_STANCE
    up = dict(w_grip=(0.02, -0.14, 0.06), w_axis=(0.97, -0.15, 0.15), w_face=(0.0, -0.95, 0.3))
    k = {
        "hips": [(0, S0["hips"]), (4, (0.0, 0.02, 0.05, -4.0, 0.0, -2.0)), (9, (0.0, -0.01, 0.04, -4.0, 0.0, 4.0)),
                 (17, S0["hips"])],
        "spine": [(0, S0["spine"]), (4, (-6.0, 2.0, 0.0)), (9, (4.0, 2.0, 0.0)), (17, S0["spine"])],
        "head": [(0, S0["head"]), (4, (-12.0, 0.0, 0.0)), (17, S0["head"])],
        "w_grip": [(0, XB_LOW["w_grip"]), (4, up["w_grip"]), (7, (0.02, -0.16, 0.07)), (10, (0.02, -0.16, 0.04)),
                   (17, XB_LOW["w_grip"])],
        "w_axis": [(0, XB_LOW["w_axis"]), (4, up["w_axis"]), (10, (0.95, -0.2, 0.2)), (17, XB_LOW["w_axis"])],
        "w_face": [(0, XB_LOW["w_face"]), (4, up["w_face"]), (10, (0.0, -0.9, 0.4)), (17, XB_LOW["w_face"])],
        "w_side": [(0, XB_LOW["w_side"]), (4, (0.0, 0.0, 0.0)), (12, (0.0, 0.0, 0.0)), (17, XB_LOW["w_side"])],
    }
    frames, slides = stance_state(ctx, "crossbow_parry", S0, k, "crossbow")
    return frames, stance_extras("crossbow_parry", N, slides)


def author_crossbow_block(ctx):
    """Braced behind the crossbow held across the chest; breathing."""
    N = ST.frames("crossbow_block")
    base = dict(XB_STANCE, hips=(0.0, 0.015, 0.05, -6.0, 0.0, 5.0), spine=(5.0, 4.0, 0.0),
                w_grip=(0.02, -0.16, -0.06), w_axis=(0.95, -0.2, 0.25), w_face=(0.0, -0.9, 0.4),
                w_side=(0.0, 0.0, 0.0))

    def extra(P, f):
        b = math.sin(two * f / N)
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] + 0.004 * b, h[3], h[4], h[5])
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + 0.004 * math.sin(two * f / N + 0.8))
    frames, slides = stance_state(ctx, "crossbow_block", base, {}, "crossbow", extra)
    return frames, stance_extras("crossbow_block", N, slides)


# ------------------------------------------------------------------ the weapons' jumps
# the first six's jump (masculine_model_sprite_actions, 27 frames: the crouch,
# take-off at 20 %, landing at 82 %), with the weapon held through it: it dips
# with the crouch, comes up as she leaves the ground, rides high in the air and
# drops into the landing (metres of the grip's rise in the shoulder's frame)
JUMP_LIFT = [(0, 0.0), (4, -0.025), (7, 0.012), (12, 0.035), (18, 0.03), (22, -0.03), (24, -0.02), (26, 0.0)]
JUMP_STANCE = {"axe": lambda: AXE_STANCE, "bow": lambda: BOW_STANCE, "crossbow": lambda: XB_STANCE}
# the bow's free right arm (FK, as arm_r): back in the crouch, forward and up
# for the lift, held out for balance in the air, down through the landing
JUMP_FREE_ARM = [(0, REST["arm_r"]), (4, (24.0, 26.0, 76.0, 0.0, 0.0)), (8, (-46.0, 48.0, 70.0, 2.0, 4.0)),
                 (14, (-34.0, 44.0, 66.0, 2.0, 2.0)), (20, (-30.0, 40.0, 68.0, 0.0, 0.0)),
                 (23, (-14.0, 30.0, 74.0, 0.0, 0.0)), (26, REST["arm_r"])]


def jump_body(ctx):
    """The first six's jump, frame by frame: every body bone's pose (the
    hips' height, the legs' crouch, kick and landing, the back and head)."""
    arm, sc = ctx.arm, bpy.context.scene
    ad = arm.animation_data
    keep = ad.action
    ad.action = bpy.data.actions["Sprite_Jump"]
    N = ST.frames("jump")
    out = []
    for f in range(1, N + 1):
        sc.frame_set(f)
        out.append({n: arm.pose.bones[n].matrix_basis.copy() for n in ctx.sk.order
                    if n.startswith(SA.BODY_PREFIX)})
    ad.action = keep
    return out


def author_stance_jump(ctx, name, stance):
    """The jump of a weapon stance: the jump's body, the weapon in the hands by
    IK (both hands on the axe and the crossbow; the bow in the left, the free
    right arm swinging as in the sword's jump)."""
    N = ST.frames(name)
    body = jump_body(ctx)
    base = dict(JUMP_STANCE[stance]())
    lift = Keys(N, False, z=[(f, (v / SA.METRES_PER_UNIT,)) for f, v in JUMP_LIFT], arm=JUMP_FREE_ARM)
    frames, slides, worst = [], [], {}
    for f in range(N):
        P = dict(base)
        dz = lift("z", f)[0]
        g = P["w_grip"]
        P["w_grip"] = (g[0], g[1], g[2] + dz)
        if stance == "bow":
            P["hand2"] = 0.0
        basis = {k: v.copy() for k, v in body[f].items()}
        if stance == "bow":
            # the sword's jump flings its arm up high: the free hand swings for balance instead
            a = lift("arm", f)
            SA.apply_ops(ctx.sk, basis, SA.arm_ops(ctx.sk, ctx.hands, "r", a[0], a[1], a[2],
                                                    0.4 * SA.FIST["r"], lift=a[3], fwd=a[4]))
        pose = ctx.sk.fk(basis)
        miss, slide = weapon_hands(ctx, pose, basis, P, stance)
        frames.append((basis, {}, {}))
        slides.append(slide)
        for k, m in miss.items():
            worst[k] = max(worst.get(k, 0.0), m)
    log(f"{name}: hands miss the weapon by up to " +
        ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in worst.items()))
    return frames, stance_extras(name, N, slides)



# ================================================================== at rest
REST_EASY_ADDUCT = 75.5     # (his arms hang over broader lats than hers: nearer the body to look loose)


def author_rest(ctx):
    """Standing easy, empty hands (stance "free"): the weight on the left leg,
    then over to the right and back - the hips going over the leg that bears
    them and dropping on the other side, that knee soft, the shoulders tilting
    against the hips; the arms hanging loose near the body, the fingers half
    curled, swinging a little with the hips; two slow breaths; a look off to
    the left and back, a smaller one to the right. Loops."""
    N = ST.frames("rest")
    H = N // 2
    # (dx, dy, drop, yaw, roll, pitch): over the left leg, then the right
    over_l = (0.022, 0.004, 0.003, 3.0, -3.2, 1.0)
    over_r = (-0.022, 0.004, 0.003, -3.0, 3.2, 1.0)
    # the free foot a little ahead and turned out, its knee soft
    easy_r = (-0.004, -0.018, 6.0, 0.0, 0.0)
    planted = (0.0, 0.0, 0.0, 0.0, 0.0)
    arm = lambda phi, elbow, ad: (phi, elbow, ad, 0.0, 0.0)
    k = {
        "hips": [(0, over_l), (H - 12, over_l), (H, over_r), (N - 12, over_r)],
        # the shoulders tilt against the hips (spine roll), the chest turns back a little
        "spine": [(0, (0.6, -1.5, 2.6)), (H - 12, (0.6, -1.5, 2.6)), (H, (0.6, 1.5, -2.6)),
                  (N - 12, (0.6, 1.5, -2.6))],
        "neck": [(0, (-1.0, 0.0, -1.0)), (H, (-1.0, 0.0, 1.0))],
        # a look off to the left and back, then a smaller one to the right
        "head": [(0, (-1.5, 0.0, -1.0)), (10, (-1.5, 0.0, -1.0)), (20, (-2.5, 14.0, 1.0)), (30, (-2.0, 13.0, 1.0)),
                 (40, (-1.5, 0.0, 0.0)), (H + 8, (-1.0, 0.0, 1.0)), (H + 18, (-0.5, -7.0, 0.0)),
                 (H + 26, (-0.5, -6.0, 0.0)), (N - 6, (-1.5, 0.0, -1.0))],
        "arm_l": [(0, arm(7.0, 9.0, REST_EASY_ADDUCT + 1.0)), (H - 12, arm(7.5, 9.0, REST_EASY_ADDUCT + 1.0)),
                  (H, arm(9.0, 12.0, REST_EASY_ADDUCT - 1.0)), (N - 12, arm(8.5, 12.0, REST_EASY_ADDUCT - 1.0))],
        "arm_r": [(0, arm(9.0, 12.0, REST_EASY_ADDUCT - 1.0)), (H - 12, arm(8.5, 12.0, REST_EASY_ADDUCT - 1.0)),
                  (H, arm(7.0, 9.0, REST_EASY_ADDUCT + 1.0)), (N - 12, arm(7.5, 9.0, REST_EASY_ADDUCT + 1.0))],
        "fist_l": [(0, 0.30), (H, 0.38)],
        "fist_r": [(0, 0.38), (H, 0.30)],
        # the feet stay where they stand (no foot slides): the right a little
        # ahead and turned out; the hips going over one leg and off the other
        # bend the free knee
        "foot_l": planted,
        "foot_r": easy_r,
    }

    def extra(P, f):
        # two slow breaths: the chest lifts, the shoulders with it
        b = math.sin(two * 2.0 * f / N - 0.5)
        sp = P["spine"]
        P["spine"] = (sp[0] - 0.9 * b, sp[1], sp[2])
        for key in ("l", "r"):
            a = P[f"arm_{key}"]
            P[f"arm_{key}"] = (a[0], a[1], a[2] - 0.6 * b, a[3] + 0.9 * b, a[4])
        h = P["hips"]
        P["hips"] = (h[0], h[1], h[2] - 0.0012 * b, h[3], h[4], h[5])
    return keyed(ctx, "rest", REST, k, extra)


# ================================================================== the state table
AUTHORS = {
    "axe_jump": lambda ctx: author_stance_jump(ctx, "axe_jump", "axe"),
    "bow_jump": lambda ctx: author_stance_jump(ctx, "bow_jump", "bow"),
    "crossbow_jump": lambda ctx: author_stance_jump(ctx, "crossbow_jump", "crossbow"),
    "crouch_idle": author_crouch_idle,
    "pickup": author_pickup,
    "crouch_pickup": author_crouch_pickup,
    "emote_laugh": author_laugh,
    "emote_cry": author_cry,
    "emote_surprise": author_surprise,
    "emote_angry": author_angry,
    "spin_attack": author_spin_attack,
    "parry": author_parry,
    "shield_ready": author_shield_ready,
    "shield_bash": author_shield_bash,
    "axe_idle": author_axe_idle,
    "axe_crouch_idle": lambda ctx: author_axe_idle(ctx, "axe_crouch_idle", crouch=True),
    "axe_walk": lambda ctx: author_stance_gait(ctx, "axe_walk", "axe", STANCE_GAITS["walk"], axe_carry(0.006)),
    "axe_run": lambda ctx: author_stance_gait(ctx, "axe_run", "axe", STANCE_GAITS["run"], axe_carry(0.010)),
    "axe_sprint": lambda ctx: author_stance_gait(ctx, "axe_sprint", "axe", STANCE_GAITS["sprint"], axe_carry(0.012)),
    "axe_crouch_walk": lambda ctx: author_stance_gait(ctx, "axe_crouch_walk", "axe", STANCE_GAITS["crouch_walk"],
                                                      axe_carry(0.005)),
    "axe_attack": author_axe_attack,
    "axe_heavy_attack": author_axe_heavy_attack,
    "axe_spin_attack": author_axe_spin_attack,
    "axe_crouch_attack": author_axe_crouch_attack,
    "axe_parry": author_axe_parry,
    "axe_block": author_axe_block,
    "bow_idle": author_bow_idle,
    "bow_crouch_idle": lambda ctx: author_bow_idle(ctx, "bow_crouch_idle", crouch=True),
    "bow_walk": lambda ctx: author_stance_gait(ctx, "bow_walk", "bow", STANCE_GAITS["walk"], bow_carry(0.006)),
    "bow_run": lambda ctx: author_stance_gait(ctx, "bow_run", "bow", STANCE_GAITS["run"], bow_carry(0.010)),
    "bow_sprint": lambda ctx: author_stance_gait(ctx, "bow_sprint", "bow", STANCE_GAITS["sprint"], bow_carry(0.012)),
    "bow_crouch_walk": lambda ctx: author_stance_gait(ctx, "bow_crouch_walk", "bow", STANCE_GAITS["crouch_walk"],
                                                      bow_carry(0.005)),
    "bow_draw": author_bow_draw,
    "bow_fire": author_bow_fire,
    "bow_crouch_draw": lambda ctx: author_bow_draw(ctx, "bow_crouch_draw", crouch=True),
    "bow_crouch_fire": lambda ctx: author_bow_fire(ctx, "bow_crouch_fire", crouch=True),
    "bow_parry": author_bow_parry,
    "bow_block": author_bow_block,
    "crossbow_idle": author_crossbow_idle,
    "crossbow_crouch_idle": lambda ctx: author_crossbow_idle(ctx, "crossbow_crouch_idle", crouch=True),
    "crossbow_walk": lambda ctx: author_stance_gait(ctx, "crossbow_walk", "crossbow", STANCE_GAITS["walk"],
                                                    xbow_carry(0.006)),
    "crossbow_run": lambda ctx: author_stance_gait(ctx, "crossbow_run", "crossbow", STANCE_GAITS["run"],
                                                   xbow_carry(0.010)),
    "crossbow_sprint": lambda ctx: author_stance_gait(ctx, "crossbow_sprint", "crossbow", STANCE_GAITS["sprint"],
                                                      xbow_carry(0.012)),
    "crossbow_crouch_walk": lambda ctx: author_stance_gait(ctx, "crossbow_crouch_walk", "crossbow",
                                                           STANCE_GAITS["crouch_walk"], xbow_carry(0.005)),
    "crossbow_fire": author_crossbow_fire,
    "crossbow_crouch_fire": lambda ctx: author_crossbow_fire(ctx, "crossbow_crouch_fire", crouch=True),
    "crossbow_parry": author_crossbow_parry,
    "crossbow_block": author_crossbow_block,
    "rest": author_rest,
}


def author(ctx, name):
    """frames for one state, by its name (or (frames, bone extras))."""
    if name in AUTHORS:
        return AUTHORS[name](ctx)
    if name in CROUCH_GAITS:
        return author_gait(ctx, name, CROUCH_GAITS[name], ST.STATE[name]["speed"])
    return None


# ================================================================== face, cape, bones
def face_keys(arm, act, name, N):
    try:
        from masculine_model_rig import FR
    except Exception as e:
        log("face rig module unavailable:", e)
        return
    arm.animation_data.action = act

    def key(f, parts):
        FR.apply_pose(arm, FR.blend(parts))
        FR.key_pose(arm, f)

    for f in range(1, N + 1):
        key(f, FACE.get(name, face_default)(f, N))
    for fc in SA.B.iter_fcurves(act):
        if '"' in fc.data_path and not fc.data_path.split('"')[1].startswith(SA.BODY_PREFIX):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()


def face_default(f, N):
    return [("Smile", 0.05)]


def face_crouch(f, N):
    blink = 1.0 if (f % 48) in (31, 32) else 0.5 if (f % 48) in (30, 33) else 0.0
    return [("Angry", 0.18), ("Blink", blink)]


def ramp(i, pts):
    """Straight lines through (frame, value) points (frames from 0), held at the ends."""
    if i <= pts[0][0]:
        return pts[0][1]
    for (a, va), (b, vb) in zip(pts, pts[1:]):
        if i <= b:
            return va + (vb - va) * (i - a) / max(1, b - a)
    return pts[-1][1]


def blink(i, at):
    """Shut for two frames at each frame in at, half shut either side."""
    for a in at:
        if i in (a, a + 1):
            return 1.0
        if i in (a - 1, a + 2):
            return 0.5
    return 0.0


def pulses(i, N, n, a, b):
    """n bursts over the state, only between frames a and b (0..1)."""
    if not a <= i <= b:
        return 0.0
    edge = min(1.0, (i - a) / 3.0, (b - i) / 3.0)
    return max(0.0, math.sin(2 * math.pi * i * n / N)) * edge


def face_laugh(f, N):
    i = f - 1
    return [("SmileOpen", ramp(i, [(0, 0.1), (5, 1.0), (40, 1.0), (47, 0.25)])),
            ("AA", 0.55 * pulses(i, N, 4.0, 6, 42)),
            ("Blink", ramp(i, [(0, 0.0), (6, 0.4), (40, 0.4), (46, 0.0)]))]


def face_cry(f, N):
    i = f - 1
    return [("Sad", ramp(i, [(0, 0.0), (8, 1.0), (52, 1.0), (59, 0.75)])),
            ("Blink", ramp(i, [(0, 0.0), (8, 0.7), (44, 0.7), (50, 0.3), (59, 0.3)])),
            ("OH", 0.45 * pulses(i, N, 5.0, 10, 46))]


def face_surprise(f, N):
    i = f - 1
    return [("Surprise", ramp(i, [(0, 0.0), (3, 0.2), (7, 1.0), (24, 1.0), (35, 0.15)])),
            ("OH", ramp(i, [(0, 0.0), (7, 0.9), (20, 0.6), (30, 0.1), (35, 0.0)]))]


def face_angry(f, N):
    i = f - 1
    return [("Angry", ramp(i, [(0, 0.1), (5, 1.0), (42, 1.0), (47, 0.3)])),
            ("EE", ramp(i, [(0, 0.0), (14, 0.0), (18, 0.6), (32, 0.6), (36, 0.1), (47, 0.0)])),
            ("MBP", ramp(i, [(0, 0.0), (5, 0.4), (14, 0.4), (18, 0.0), (36, 0.0), (40, 0.4), (47, 0.0)]))]


def face_reach(f, N):
    """Reaching for something: a little frown of attention, a blink as she straightens."""
    i = f - 1
    return [("Angry", ramp(i, [(0, 0.0), (8, 0.15), (20, 0.15), (29, 0.0)])), ("Blink", blink(i, (22,)))]


def face_strike(shout_at, shout=0.5):
    """An attack: set jaw, a shout at the blow (a fraction of the state)."""
    def face(f, N):
        i = f - 1
        c = shout_at * (N - 1)
        return [("Angry", ramp(i, [(0, 0.2), (3, 0.6), (N - 3, 0.6), (N - 1, 0.3)])),
                ("AA", shout * max(0.0, 1.0 - abs(i - c) / 4.0))]
    return face


def face_guard(f, N):
    """Braced: a frown, the lips pressed."""
    return [("Angry", 0.4), ("MBP", 0.3)]


def face_aim(f, N):
    """Aiming: a squint and a frown of attention."""
    return [("Angry", 0.25), ("Blink", 0.3)]


def face_jump(f, N):
    """The effort of the take-off and the landing, a breath in the air."""
    i = f - 1
    return [("Angry", ramp(i, [(0, 0.1), (4, 0.35), (8, 0.12), (20, 0.12), (22, 0.35), (26, 0.1)])),
            ("AA", 0.25 * max(0.0, 1.0 - abs(i - 6) / 3.0))]


def face_ready(f, N):
    """Weapon in hand: alert, a blink now and then."""
    i = f - 1
    return [("Angry", 0.12), ("Blink", blink(i, (N // 2,)) if N >= 40 else 0.0)]


FACE = {"crouch_idle": face_crouch, "crouch_walk": face_crouch, "crouch_walk_fast": face_crouch,
        "pickup": face_reach, "crouch_pickup": face_reach,
        "emote_laugh": face_laugh, "emote_cry": face_cry, "emote_surprise": face_surprise,
        "emote_angry": face_angry,
        "spin_attack": face_strike(0.5), "parry": face_guard, "shield_ready": face_guard,
        "shield_bash": face_strike(0.45, 0.6),
        "axe_attack": face_strike(0.55), "axe_heavy_attack": face_strike(0.6, 0.8),
        "axe_spin_attack": face_strike(0.5, 0.6), "axe_crouch_attack": face_strike(0.5),
        "axe_parry": face_guard, "axe_block": face_guard,
        "bow_draw": face_aim, "bow_crouch_draw": face_aim, "bow_fire": face_aim, "bow_crouch_fire": face_aim,
        "bow_parry": face_guard, "bow_block": face_guard,
        "crossbow_fire": face_aim, "crossbow_crouch_fire": face_aim,
        "crossbow_parry": face_guard, "crossbow_block": face_guard,
        "axe_jump": face_jump, "bow_jump": face_jump, "crossbow_jump": face_jump}
def face_rest(f, N):
    i = (f - 1) % N
    blink = 1.0 if i in (33, 34, 71, 72) else 0.5 if i in (32, 35, 70, 73) else 0.0
    return [("Smile", 0.08), ("Blink", blink)]


FACE["rest"] = face_rest

for _n in ST.NEW:
    if _n not in FACE:
        FACE[_n] = face_crouch if "crouch" in _n else face_ready


def cape_angle(name, f, N):
    st = ST.STATE[name]
    if st["speed"] > 0:
        base = 10.0 + 6.0 * st["speed"]
        return base + 3.0 * math.sin(2 * math.pi * 2 * (f - 1) / N)
    if name.endswith("_jump"):
        # as the first six's jump: streaming up behind in the air
        air = smooth((f - 5) / 4) * (1 - smooth((f - 21) / 5))
        return 5.0 + 24.0 * air
    if "spin" in name:
        # flung out as she turns
        return 5.0 + 40.0 * math.sin(math.pi * (f - 1) / (N - 1)) ** 2
    return 5.0 + 1.5 * math.sin(2 * math.pi * (f - 1) / N)


def cape_keys(arm, act, name, N):
    if SA.CAPE_BONE not in arm.data.bones:
        return
    pb = arm.pose.bones[SA.CAPE_BONE]
    pb.rotation_mode = 'QUATERNION'
    rest = arm.data.bones[SA.CAPE_BONE].matrix_local.to_3x3()
    axis = rest.inverted() @ Vector((1.0, 0.0, 0.0))
    arm.animation_data.action = act
    for f in range(1, N + 1):
        pb.rotation_quaternion = Quaternion(axis, math.radians(cape_angle(name, f, N)))
        pb.keyframe_insert("rotation_quaternion", frame=f, group=SA.CAPE_BONE)


def bone_keys(arm, act, name, N, extras):
    """The weapon bones: extras = {bone: [(frame, location y, scale), ...]} or none -
    then the arrow and the bolt are where they rest, the arrow hidden."""
    arm.animation_data.action = act
    for bn in ("bow_string", "bow_arrow", "xbow_bolt"):
        if bn not in arm.pose.bones:
            continue
        pb = arm.pose.bones[bn]
        keys = (extras or {}).get(bn)
        for f in range(1, N + 1):
            if keys:
                y, s = keys[f - 1]
            else:
                y, s = 0.0, (0.0 if bn == "bow_arrow" else 1.0)
            pb.location = (0.0, y, 0.0)
            pb.scale = (s, s, s) if s > 0 else (1e-4, 1e-4, 1e-4)
            pb.keyframe_insert("location", frame=f, group=bn)
            pb.keyframe_insert("scale", frame=f, group=bn)
    for fc in SA.B.iter_fcurves(act):
        if '"' in fc.data_path and fc.data_path.split('"')[1] in ("bow_string", "bow_arrow", "xbow_bolt"):
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT' if fc.data_path.endswith("scale") else 'LINEAR'
            fc.update()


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
    sc.render.fps = ST.FPS
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    for a in bpy.data.actions:
        a.use_fake_user = True
    hidden = []
    for ob in bpy.data.objects:
        if ob is not arm and not ob.hide_viewport:
            ob.hide_viewport = True
            hidden.append(ob)
    ctx = Ctx(arm, mesh)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in ST.NEW:
        if only and name not in only:
            continue
        res = author(ctx, name)
        if res is None:
            log(f"{name}: not authored yet")
            continue
        frames, extras = res if isinstance(res, tuple) else (res, None)
        N = ST.frames(name)
        loops = ST.STATE[name]["loops"]
        overs = [max(o.values()) for _, _, o in frames if o]
        if overs:
            log(f"{name}: worst out-of-reach {max(overs) * 1000:.1f} mm")
        act = SA.write_keys(arm, ctx.sk, frames, f"Sprite_{name.capitalize()}")
        face_keys(arm, act, name, N)
        cape_keys(arm, act, name, N)
        bone_keys(arm, act, name, N, extras)
        SA.bake_springs(arm, specs, sc, act, N, loops)
        if loops:
            SA.close_loop(act, N)
        SA.check_action(arm, sc, act, name, N)
        acts[name] = act
    SA.build_timeline(arm, sc, acts)
    for ob in hidden:
        ob.hide_viewport = False
    sc.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
