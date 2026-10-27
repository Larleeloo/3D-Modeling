"""
The dash and the combat roll for Larson's Game: two states played in every
stance with whatever is in his hands (masculine_model_states.DODGE, stance
"all" - every carried item is drawn in them, the weapon kept in the fist):

  dash   12 frames: he drops his weight and drives off the back foot - the
         body low and leant into it, the back leg straight behind, both arms
         swept back with the weapon trailing - glides, then brakes on the back
         foot coming through and comes up ready. The game carries him ~3.5 m.
  roll   22 frames: the dash's first DODGE_SHARED frames (the push-off: while
         the dodge key is held the game turns the dash into a roll there,
         carrying on from the same frame), a dive into a tucked forward roll -
         chin down, knees to the chest, the weapon held across in front of the
         shins in both hands - once round onto his feet in a crouch, and up
         ready. The game carries him ~4.5 m.

Both play in place, as every state does (the game moves the sprite).

How it is built: on masculine_model_armed's machinery - its pose_frame (the
body from keyed channels, the feet and the leg IK), NaturalArms for both fists
(each fist's grip centre and grip axis keyed in the body frame, blended with
the FK arm channels by ik_l / ik_r), the springs, the face and the cape. The
roll's turn is a rigid turn of the whole posed body: each frame the pose is
built upright, then turned about its middle (the mean of points sampled off
the body mesh, each carried by the bone that weighs on it most) and set down
so that its lowest point touches the ground - so the dive falls into the roll
and the body rolls over the ground rather than through it. From the turn's end
the frames are pose_frame's own again (the feet planted).

The weapons: the sword, the shields, the wand, the mace, the dagger and the bow
are skinned to his hands and go with them; the axe, the crossbow and the staff
ride bones of their own (masculine_model_armed), keyed here from the right fist
- the staff taken at its balance (HOLD).

Usage (on the working file, after masculine_model_one_handed.py; can be rerun -
the states are authored again):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_dodge.py -- [out.blend] [states=dash,roll]
then the cloth (masculine_model_cloth_bake.py ... states=dash,roll) and the
pixel art (tools/restart.sh states=dash,roll).
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_moves as MV              # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402

m = AR.m
smooth = SA.smooth
Track = AR.Track
HIPS = SA.HIPS
SHARED = ST.DODGE_SHARED

# the weapons on bones of their own: where along them the right fist takes
# them in the dodges (metres from the butt; their rest grip if not named)
HOLD = {AR.STAFF_BONE: 0.75}
RIDERS = (AR.AXE_BONE, AR.XB_BONE, AR.STAFF_BONE)


def log(*a):
    print("[dodge]", *a, flush=True)


def ft(ctx, key, x, y, yaw, pitch=0.0, lift=0.0):
    """A foot channel (AR.foot) from metres: x from the standing centre (+ his
    left), y (- forward), the lift above the ground."""
    return AR.foot(ctx, key, m(x), m(y), yaw, pitch=pitch, lift=m(lift))


# ================================================================== the hands
class DodgePoser(AR.Poser):
    """AR.Poser with both fists IK'd: grip_<k> the grip centre (metres, in
    frame_<k>, chest_level by default), axis_<k> the grip axis (the way a
    blade leaves the fist) - blended towards grip2_<k> / axis2_<k> in
    frame2_<k> by mix_<k> -, ik_<k> 0..1 how much the IK has the arm over its
    FK channels. A round grip: the fist takes it from whichever side bends the
    wrist least."""

    POLES = {"r": (-0.7, 0.4, -0.6), "l": (0.7, 0.4, -0.6)}

    def __init__(self, ctx):
        super().__init__(ctx, "free")

    def hands(self, pose, basis, P):
        out = {"miss": {}, "weight": {}}
        bR = self._body_R(pose)
        for key in ("r", "l"):
            w = P.get(f"ik_{key}", 0.0)
            if w <= 1e-3:
                continue
            o, R = self._frame(pose, P.get(f"frame_{key}", "chest_level"))
            G = o + R @ Vector(tuple(m(c) for c in P[f"grip_{key}"]))
            A = (R @ Vector(P[f"axis_{key}"])).normalized()
            t = P.get(f"mix_{key}", 0.0)
            if t > 1e-3:
                o2, R2 = self._frame(pose, P.get(f"frame2_{key}", "chest"))
                t = smooth(min(t, 1.0))
                G = G.lerp(o2 + R2 @ Vector(tuple(m(c) for c in P[f"grip2_{key}"])), t)
                A = A.lerp((R2 @ Vector(P[f"axis2_{key}"])).normalized(), t).normalized()
                R = R2 if t > 0.5 else R
            K = self._free_knuckles(pose, key, G, A, bR)
            before = self._arm_copy(basis, key)
            out["miss"][key] = self.arms.place(pose, basis, key, G, A, K,
                                               self._pole(P, key, R, self.POLES[key]), bR, roll_free=True,
                                               pole_weight=P.get(f"polew_{key}", 0.25))
            out["weight"][key] = w
            self._blend_fk(pose, basis, key, before, w)
        return out


# ================================================================== the body's points
class BodyPoints:
    """Points of the body mesh (every `every`-th vertex), each carried rigidly
    by the bone that weighs on it most: the body's lowest point and its middle
    in any pose, without asking Blender to evaluate it."""

    def __init__(self, ctx, every=5):
        sk = ctx.sk
        mesh = bpy.data.objects[SA.MESH_NAME]
        A = sk.Wi @ mesh.matrix_world
        gidx = {g.index: g.name for g in mesh.vertex_groups}
        by = {}
        for i, v in enumerate(mesh.data.vertices):
            if i % every or not v.groups:
                continue
            g = max(v.groups, key=lambda g: g.weight)
            n = gidx.get(g.group)
            if n not in sk.rest:
                continue
            by.setdefault(n, []).append(tuple(sk.rest[n].inverted() @ (A @ v.co)) + (1.0,))
        self.sk = sk
        self.pts = {n: np.array(p) for n, p in by.items()}
        log(f"body points: {sum(len(p) for p in by.values())} on {len(by)} bones")

    def world(self, pose):
        W = np.array(self.sk.W)
        return np.concatenate([P @ (W @ np.array(pose[n])).T for n, P in self.pts.items()])[:, :3]


def turn_whole(ctx, basis, M):
    """Move the whole posed body by the world rigid motion M (through the hips,
    which everything hangs from)."""
    sk = ctx.sk
    Ma = sk.Wi @ M @ sk.W
    rest = sk.rest[HIPS]
    Bn = rest.inverted() @ Ma @ rest @ basis[HIPS]
    basis[HIPS] = SA.Skel.basis_matrix(Bn.to_quaternion(), Bn.translation)


def about(c, R):
    """The rigid motion turning by R (3x3) about the point c."""
    return Matrix.Translation(c) @ R.to_4x4() @ Matrix.Translation(-c)


# ================================================================== the dash
# metres and degrees; frames 0-based. hips = (dx, dy, drop, yaw, roll, pitch)
READY = dict(MV.REST, fist_l=1.0, fist_r=1.0)
# where both end, ready for whatever comes next: the fists low in front, the
# weapon forward and down (grip, axis in chest_level)
GUARD = {"r": ((-0.19, -0.16, -0.34), (-0.30, -0.62, -0.72)),
         "l": ((0.19, -0.16, -0.34), (0.30, -0.62, -0.72))}


def dash_keys(ctx):
    N = ST.frames("dash")
    # the feet: the left ahead, the right driving off behind, heel up
    L0 = ft(ctx, "l", 0.075, -0.02, 6.0)
    R0 = ft(ctx, "r", -0.08, 0.04, 8.0)
    L_push = ft(ctx, "l", 0.08, -0.22, 4.0)
    L_glide = ft(ctx, "l", 0.085, -0.36, 2.0, pitch=4.0)
    R_drive = ft(ctx, "r", -0.07, 0.30, 10.0, pitch=-38.0)
    R_glide = ft(ctx, "r", -0.065, 0.44, 12.0, pitch=-48.0, lift=0.02)
    R_through = ft(ctx, "r", -0.07, -0.05, 6.0, pitch=-10.0, lift=0.10)
    R_plant = ft(ctx, "r", -0.085, -0.12, 10.0, pitch=6.0)
    L_end = ft(ctx, "l", 0.08, 0.02, 8.0)
    R_end = ft(ctx, "r", -0.085, -0.06, 12.0)
    # the fists swept back past the hips, the weapon trailing level behind
    # (grip, axis in chest_level: + his left, - forward, + up; metres)
    back_r = (-0.20, 0.27, -0.26)
    back_l = (0.20, 0.26, -0.25)
    keys = dict(
        hips=[(0, (0.0, 0.0, m(0.10), -4.0, 0.0, 16.0)), (2, (0.0, 0.0, m(0.19), -8.0, 1.5, 33.0)),
              (6, (0.0, 0.0, m(0.22), -8.0, 1.5, 35.0)), (9, (0.0, 0.0, m(0.12), -4.0, 0.0, 14.0)),
              (11, (0.0, 0.004, m(0.035), 0.0, 0.0, 4.0))],
        spine=[(0, (6.0, 4.0, 0.0)), (2, (17.0, 7.0, 0.0)), (6, (19.0, 7.0, 0.0)), (9, (8.0, 2.0, 0.0)),
               (11, (2.0, 0.0, 0.0))],
        neck=[(0, (-6.0, 0.0, 0.0)), (2, (-14.0, -3.0, 0.0)), (6, (-15.0, -3.0, 0.0)), (9, (-6.0, 0.0, 0.0)),
              (11, (-1.0, 0.0, 0.0))],
        head=[(0, (-8.0, 0.0, 0.0)), (2, (-20.0, -4.0, 0.0)), (6, (-22.0, -4.0, 0.0)), (9, (-9.0, 0.0, 0.0)),
              (11, (-2.0, 0.0, 0.0))],
        foot_l=[(0, L_push), (2, L_glide), (7, L_glide), (9, L_end), (11, L_end)],
        foot_r=[(0, R_drive), (2, R_glide), (5, R_glide), (8, R_through), (9, R_plant), (11, R_end)],
        knee_l=[(0, 8.0), (2, 10.0), (11, 6.0)],
        # the FK arms the IK starts from and hands back to
        arm_r=[(0, (40.0, 20.0, 78.0, 0.0, 0.0)), (9, (-6.0, 30.0, 74.0, 0.0, 0.0)),
               (11, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        arm_l=[(0, (40.0, 20.0, 78.0, 0.0, 0.0)), (9, (-6.0, 30.0, 74.0, 0.0, 0.0)),
               (11, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        ik_r=[(0, 0.8), (1, 1.0)],
        ik_l=[(0, 0.8), (1, 1.0)],
        grip_r=[(0, (-0.20, 0.18, -0.32)), (2, back_r), (7, back_r), (10, GUARD["r"][0])],
        axis_r=[(0, (-0.25, 0.92, 0.10)), (2, (-0.28, 0.96, 0.04)), (7, (-0.28, 0.96, 0.04)),
                (10, GUARD["r"][1])],
        grip_l=[(0, (0.20, 0.17, -0.31)), (2, back_l), (7, back_l), (10, GUARD["l"][0])],
        axis_l=[(0, (0.25, 0.92, 0.10)), (2, (0.30, 0.95, 0.05)), (7, (0.30, 0.95, 0.05)),
                (10, GUARD["l"][1])],
    )
    return N, keys, (L0, R0)


def dash_channels(ctx):
    """P(f) for the dash's frames."""
    N, keys, _ = dash_keys(ctx)
    T = Track(N, False, **keys)

    def P(f):
        p = dict(READY)
        p.update(T.all(f))
        return p
    return P


# ================================================================== the roll
TURN = (7, 16)          # the frames the body turns its 360 degrees over (0-based)
TUCK_DROP = 0.36        # metres the hips are down in the tuck
TUCK_GAP = 0.20         # metres the ankles are below the hip joints in it


def tuck_lift(ctx, key, drop):
    """How high (metres) to lift a foot for its ankle to be TUCK_GAP below its
    hip joint with the hips `drop` down (measured on this body)."""
    ref = ctx.ref
    L = ref.leg[key]
    hip = L["hip"].z - (ref.hips_pos.z - ref.stand_z)
    return (hip - m(drop) - m(TUCK_GAP) - L["ankle"].z) * SA.METRES_PER_UNIT


def roll_channels(ctx):
    """P(f) for the roll's own frames (from SHARED on), keyed on from where the
    dash's channels are at its frame SHARED - 1."""
    N = ST.frames("roll")
    dash = dash_channels(ctx)
    at = dash(SHARED - 1)
    s = SHARED - 1
    L_push = ft(ctx, "l", 0.085, -0.30, 2.0, pitch=-30.0)
    # tucked: the heels drawn up to the seat, TUCK_GAP below the hip joints
    # (an ankle level with the hip leaves the knee no way to point)
    tuck_l = ft(ctx, "l", 0.09, 0.10, 4.0, pitch=-50.0, lift=tuck_lift(ctx, "l", TUCK_DROP))
    tuck_r = ft(ctx, "r", -0.09, 0.12, 6.0, pitch=-50.0, lift=tuck_lift(ctx, "r", TUCK_DROP) - 0.02)
    land_l = ft(ctx, "l", 0.10, -0.06, 10.0, pitch=0.0)
    land_r = ft(ctx, "r", -0.11, 0.10, 14.0, pitch=-20.0)
    end_l = ft(ctx, "l", 0.08, 0.0, 8.0)
    end_r = ft(ctx, "r", -0.085, 0.03, 10.0)
    # in front of the shins in the tuck, the weapon across (in the chest frame,
    # turning with him)
    hug_r = (-0.05, -0.16, -0.20)
    hug_l = (0.07, -0.16, -0.20)
    across = (-1.0, 0.0, 0.10)
    keys = dict(
        hips=[(s, at["hips"]), (6, (0.0, 0.0, m(0.27), -4.0, 0.0, 52.0)), (8, (0.0, 0.0, m(0.33), 0.0, 0.0, 58.0)),
              (11, (0.0, 0.0, m(TUCK_DROP), 0.0, 0.0, 50.0)), (15, (0.0, 0.03, m(0.40), 0.0, 0.0, 30.0)),
              (16, (0.0, 0.03, m(0.40), 0.0, 0.0, 26.0)), (19, (0.0, 0.01, m(0.20), 0.0, 0.0, 14.0)),
              (21, (0.0, 0.004, m(0.04), 0.0, 0.0, 4.0))],
        spine=[(s, at["spine"]), (7, (34.0, 0.0, 0.0)), (11, (40.0, 0.0, 0.0)), (15, (24.0, 0.0, 0.0)),
               (17, (14.0, 0.0, 0.0)), (21, (2.0, 0.0, 0.0))],
        neck=[(s, at["neck"]), (7, (16.0, 0.0, 0.0)), (12, (20.0, 0.0, 0.0)), (15, (0.0, 0.0, 0.0)),
              (17, (-8.0, 0.0, 0.0)), (21, (-1.0, 0.0, 0.0))],
        head=[(s, at["head"]), (7, (22.0, 0.0, 0.0)), (12, (26.0, 0.0, 0.0)), (15, (0.0, 0.0, 0.0)),
              (17, (-12.0, 0.0, 0.0)), (21, (-2.0, 0.0, 0.0))],
        foot_l=[(s, at["foot_l"]), (6, L_push), (8, tuck_l), (13, tuck_l), (16, land_l), (19, end_l), (21, end_l)],
        foot_r=[(s, at["foot_r"]), (6, ft(ctx, "r", -0.07, 0.34, 10.0, pitch=-30.0, lift=0.22)), (8, tuck_r),
                (13, tuck_r), (16, land_r), (19, end_r), (21, end_r)],
        # the knees kept together in the tuck (- turns a knee in)
        knee_l=[(s, at["knee_l"]), (8, -6.0), (14, -6.0), (17, 6.0)],
        knee_r=[(s, 6.0), (8, -6.0), (14, -6.0), (17, 6.0)],
        arm_r=[(s, at["arm_r"]), (15, (-20.0, 50.0, 70.0, 0.0, 0.0)), (21, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        arm_l=[(s, at["arm_l"]), (15, (-20.0, 50.0, 70.0, 0.0, 0.0)), (21, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        ik_r=1.0,
        ik_l=1.0,
        mix_r=[(s, 0.0), (7, 1.0), (15, 1.0), (17, 0.0)],
        mix_l=[(s, 0.0), (7, 1.0), (15, 1.0), (17, 0.0)],
        grip_r=[(s, at["grip_r"]), (7, GUARD["r"][0])],
        axis_r=[(s, at["axis_r"]), (7, GUARD["r"][1])],
        grip_l=[(s, at["grip_l"]), (7, GUARD["l"][0])],
        axis_l=[(s, at["axis_l"]), (7, GUARD["l"][1])],
        grip2_r=hug_r, axis2_r=across, grip2_l=hug_l, axis2_l=across,
    )
    T = Track(N, False, **keys)

    def P(f):
        if f < SHARED:
            return dash(f)
        p = dict(READY)
        p.update(T.all(f))
        return p
    return P


def turn_angle(f):
    a, b = TURN
    t = min(max((f - a) / (b - a), 0.0), 1.0)
    return 360.0 * smooth(t)


# ================================================================== building
def build(ctx, name, points):
    """(frames, extras, axes) of a dodge."""
    N = ST.frames(name)
    P = dash_channels(ctx) if name == "dash" else roll_channels(ctx)
    poser = DodgePoser(ctx)
    frames = [poser.frame(P(f))[0] for f in range(N)]
    if name == "roll":
        frames = roll_over(ctx, frames, points)
    if poser.worst:
        log(f"{name}: fists miss their grips by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    return frames, AR.extras_for(name, N, [0.0] * N), [None] * N


def roll_over(ctx, frames, points):
    """The roll's turn: frames TURN[0]..TURN[1] turned about the body's middle
    and set on the ground; the middle carried smoothly from where it is as the
    turn starts to where it is as it ends."""
    sk = ctx.sk
    a, b = TURN
    mids = {}
    for f in (a, b):
        X = points.world(sk.fk(frames[f][0]))
        mids[f] = Vector(X.mean(0))
    out = list(frames)
    lows = []
    for f in range(a + 1, b):
        basis, contacts, over = frames[f]
        basis = {k: v.copy() for k, v in basis.items()}
        X = points.world(sk.fk(basis))
        c = Vector(X.mean(0))
        R = SA.rot('X', turn_angle(f))
        t = smooth((f - a) / (b - a))
        goal = mids[a].lerp(mids[b], t)
        M = Matrix.Translation(Vector((goal.x - c.x, goal.y - c.y, 0.0))) @ about(c, R)
        Xt = (np.array(M) @ np.c_[X, np.ones(len(X))].T).T[:, :3]
        low = float(Xt[:, 2].min())
        M = Matrix.Translation(Vector((0.0, 0.0, -low))) @ M
        turn_whole(ctx, basis, M)
        lows.append(low)
        out[f] = (basis, {}, {})
    log(f"roll: turned {a + 1}..{b - 1}, set down by {min(lows) * SA.METRES_PER_UNIT * 100:+.1f}.."
        f"{max(lows) * SA.METRES_PER_UNIT * 100:+.1f} cm")
    return out


# ================================================================== the weapons on bones
def rider_keys(ctx, act, frames):
    """The axe's, the crossbow's and the staff's bones keyed to ride the right
    fist as it held them at rest - taken at HOLD where named."""
    import masculine_model_weapons as WP
    sk = ctx.sk
    arm = ctx.arm
    hand = AR.AXE_HAND
    N = len(frames)
    poses = [sk.fk(basis) for basis, _, _ in frames]
    for bone in RIDERS:
        if bone not in arm.data.bones:
            continue
        rel = sk.rest[hand].inverted() @ sk.rest[bone]
        shift = Matrix.Identity(4)
        if bone in HOLD:
            rest_grip = {AR.STAFF_BONE: AR.STAFF_GRIP * SA.METRES_PER_UNIT}.get(bone)
            if rest_grip is not None:
                shift = Matrix.Translation(Vector((0.0, (rest_grip - HOLD[bone]) * WP.U_PER_M, 0.0)))
        axes = [sk.rest[bone].inverted() @ (pose[hand] @ rel @ shift) for pose in poses]
        AR.axe_keys(arm, act, N, axes, bone=bone)
    log(f"{act.name}: {', '.join(b for b in RIDERS if b in arm.data.bones)} ride the right fist")


# ================================================================== the face and the cape
def face_dash(f, N):
    e = smooth(f / 2.0) * (1.0 - smooth((f - 8) / 3.0))
    return [("Angry", 0.45 * e), ("AA", 0.15 * e)]


def face_roll(f, N):
    if f - 1 < SHARED:
        return face_dash(f, N)
    e = smooth((f - 6) / 2.0) * (1.0 - smooth((f - 17) / 3.0))
    return [("Angry", 0.45), ("Blink", 0.6 * e), ("AA", 0.1)]


def cape_dash(f, N):
    """Streaming back as he drives off, settling as he brakes."""
    return 6.0 + 34.0 * smooth(f / 3.0) * (1.0 - smooth((f - 8) / 4.0))


def cape_roll(f, N):
    if f - 1 < SHARED:
        return cape_dash(f, N)
    return 6.0 + 34.0 * (1.0 - smooth((f - 6) / 4.0)) + 10.0 * smooth((f - 15) / 3.0) * (1.0 - smooth((f - 19) / 3.0))


AR.FACE.update(dash=face_dash, roll=face_roll)
AR.CAPE.update(dash=cape_dash, roll=cape_roll)


# ================================================================== main
def run(states=None, out=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    points = BodyPoints(ctx)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in ST.DODGE:
        if states is not None and name not in states:
            continue
        frames, extras, axes = build(ctx, name, points)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
        rider_keys(ctx, acts[name], frames)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects:
            bpy.data.objects[n].hide_viewport = False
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


if __name__ == "__main__":
    main()
    print("=== DONE ===")
