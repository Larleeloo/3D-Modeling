"""
The double jump and the fall for Larson's Game: two states played in every
stance with whatever is in his hands (masculine_model_states: "double_jump" and
"fall", stance "all" - every carried item is drawn, the weapon kept in the
fist), for the armour and the clothes forged with the double jump:

  double_jump  20 frames: a second push off nothing, high in the air - the
               knees snatched up and both arms flung up (0-3), a tucked front
               flip, once round (3-15: chin down, knees to the chest, the
               weapon held across in front of the shins), and opening out,
               the legs dropping under his and the arms out wide (to 19) -
               ending in the fall's first pose, so the fall follows on.
  fall         20 frames, a loop: dropping through the air - leant back a
               little, the legs bent under his and treading slowly, one knee
               up as the other hangs, the arms out wide and high for balance
               with whatever they hold, the cape and the hair streaming up.
               The game plays it whenever he is falling (off a ledge, after
               a double jump, the way down of a long jump).

Both play in place, as every state does: the game carries his up and down.

How it is built: as masculine_model_dodge's roll - masculine_model_armed's
pose_frame (the body, the feet and the leg IK from keyed channels) with both
fists IK'd by DodgePoser (each grip centre and axis keyed in chest_level:
metres, + his left, - forward, + up) - and the flip a rigid turn of the whole
posed body about its middle (DG.turn_whole), the middle kept where it was in
the air rather than set on the ground. The axe, the crossbow and the staff
are keyed to ride the right fist (DG.rider_keys).

Usage (on the working file, after masculine_model_jump_attack.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_air.py -- [out.blend] [states=double_jump,fall]
then the cloth (masculine_model_cloth_bake.py ... states=double_jump,fall) and
the pixel art (tools/restart.sh states=double_jump,fall).
"""

import bpy
import os
import sys
import numpy as np
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402
import masculine_model_dodge as DG              # noqa: E402

m = AR.m
smooth = SA.smooth
Track = AR.Track
ft = DG.ft

NAMES = ("double_jump", "fall")
# the frames of the double jump's flip, once round (0-based)
FLIP = (3, 15)
# the fall's arms: out wide and high, each fist (chest_level) and the way its weapon points
WIDE = {"r": ((-0.40, -0.10, 0.16), (-0.40, -0.25, 0.88)),
        "l": ((0.40, -0.10, 0.16), (0.40, -0.25, 0.88))}
# the arms a little higher and further out, half a loop on: the slow beat of balance
WIDE_UP = {"r": ((-0.42, -0.04, 0.24), (-0.46, -0.10, 0.88)),
           "l": ((0.42, -0.04, 0.24), (0.46, -0.10, 0.88))}


def log(*a):
    print("[air]", *a, flush=True)


# ================================================================== the fall
def fall_feet(ctx, phase):
    """The feet as they tread the air, at phase 0 (the left knee up, the right
    leg hanging) or 1 (the other way round)."""
    if phase == 0:
        return (ft(ctx, "l", 0.10, -0.12, 6.0, pitch=-26.0, lift=0.30),
                ft(ctx, "r", -0.10, 0.10, 10.0, pitch=-34.0, lift=0.12))
    return (ft(ctx, "l", 0.10, 0.06, 6.0, pitch=-34.0, lift=0.14),
            ft(ctx, "r", -0.10, -0.10, 10.0, pitch=-26.0, lift=0.28))


def fall_keys(ctx):
    N = ST.frames("fall")
    h = N // 2
    a_l, a_r = fall_feet(ctx, 0)
    b_l, b_r = fall_feet(ctx, 1)
    keys = dict(
        # leant back a little (- pitch), swaying with the legs
        hips=[(0, (0.0, 0.0, m(0.02), 3.0, 1.0, -8.0)), (h, (0.0, 0.0, m(0.02), -3.0, -1.0, -6.0))],
        spine=[(0, (-6.0, 2.0, 0.0)), (h, (-4.0, -2.0, 0.0))],
        neck=[(0, (4.0, 0.0, 0.0)), (h, (6.0, 0.0, 0.0))],
        # looking down at where he will land
        head=[(0, (14.0, 0.0, 0.0)), (h, (12.0, 0.0, 0.0))],
        foot_l=[(0, a_l), (h, b_l)],
        foot_r=[(0, a_r), (h, b_r)],
        knee_l=[(0, 12.0), (h, 8.0)],
        knee_r=[(0, 8.0), (h, 12.0)],
        # the FK arms the IK starts from
        arm_r=(-10.0, 40.0, 20.0, 0.0, 0.0),
        arm_l=(-10.0, 40.0, 20.0, 0.0, 0.0),
        ik_r=1.0,
        ik_l=1.0,
        grip_r=[(0, WIDE["r"][0]), (h, WIDE_UP["r"][0])],
        axis_r=[(0, WIDE["r"][1]), (h, WIDE_UP["r"][1])],
        grip_l=[(0, WIDE_UP["l"][0]), (h, WIDE["l"][0])],
        axis_l=[(0, WIDE_UP["l"][1]), (h, WIDE["l"][1])],
    )
    return N, keys


def fall_channels(ctx):
    N, keys = fall_keys(ctx)
    T = Track(N, True, **keys)

    def P(f):
        p = dict(DG.READY)
        p.update(T.all(f))
        return p
    return P


# ================================================================== the double jump
def double_channels(ctx):
    N = ST.frames("double_jump")
    _, fk = fall_keys(ctx)
    F = Track(ST.frames("fall"), True, **fk)
    first = F.all(0)                     # the fall's first pose: where it ends
    a, b = FLIP
    # where it starts: the legs under his as a jump's air pose, the arms low and out
    start_l = ft(ctx, "l", 0.09, -0.04, 6.0, pitch=-24.0, lift=0.18)
    start_r = ft(ctx, "r", -0.09, 0.08, 10.0, pitch=-30.0, lift=0.12)
    # tucked: the heels drawn up to the seat, DG.TUCK_GAP below the hip joints (the hips not dropped: in the air)
    tuck_l = ft(ctx, "l", 0.09, 0.08, 4.0, pitch=-50.0, lift=DG.tuck_lift(ctx, "l", 0.0))
    tuck_r = ft(ctx, "r", -0.09, 0.10, 6.0, pitch=-50.0, lift=DG.tuck_lift(ctx, "r", 0.0) - 0.02)
    kick_l = ft(ctx, "l", 0.09, -0.02, 6.0, pitch=-36.0, lift=0.36)
    kick_r = ft(ctx, "r", -0.09, 0.04, 8.0, pitch=-40.0, lift=0.42)
    # the fists flung up over the head, then hugging the shins, the weapon across
    up_r = ((-0.16, -0.02, 0.48), (-0.20, 0.10, 0.97))
    up_l = ((0.16, -0.02, 0.48), (0.20, 0.10, 0.97))
    hug_r = (-0.05, -0.16, -0.20)
    hug_l = (0.07, -0.16, -0.20)
    across = (-1.0, 0.0, 0.10)
    low_r = ((-0.26, -0.10, -0.22), (-0.40, -0.40, -0.80))
    low_l = ((0.26, -0.10, -0.22), (0.40, -0.40, -0.80))
    keys = dict(
        hips=[(0, (0.0, 0.0, m(0.02), 0.0, 0.0, 6.0)), (2, (0.0, 0.0, m(0.0), 0.0, 0.0, -4.0)),
              (a + 1, (0.0, 0.0, m(0.0), 0.0, 0.0, 30.0)), (b - 2, (0.0, 0.0, m(0.0), 0.0, 0.0, 30.0)),
              (b + 1, (0.0, 0.0, m(0.02), 0.0, 0.0, 0.0)), (N - 1, first["hips"])],
        spine=[(0, (4.0, 0.0, 0.0)), (2, (-10.0, 0.0, 0.0)), (a + 2, (38.0, 0.0, 0.0)), (b - 2, (38.0, 0.0, 0.0)),
               (b + 1, (6.0, 0.0, 0.0)), (N - 1, first["spine"])],
        neck=[(0, (2.0, 0.0, 0.0)), (2, (-8.0, 0.0, 0.0)), (a + 2, (18.0, 0.0, 0.0)), (b - 2, (18.0, 0.0, 0.0)),
              (b + 1, (0.0, 0.0, 0.0)), (N - 1, first["neck"])],
        head=[(0, (6.0, 0.0, 0.0)), (2, (-14.0, 0.0, 0.0)), (a + 2, (24.0, 0.0, 0.0)), (b - 2, (24.0, 0.0, 0.0)),
              (b + 1, (4.0, 0.0, 0.0)), (N - 1, first["head"])],
        foot_l=[(0, start_l), (2, kick_l), (a + 2, tuck_l), (b - 2, tuck_l), (b + 1, kick_l), (N - 1, first["foot_l"])],
        foot_r=[(0, start_r), (2, kick_r), (a + 2, tuck_r), (b - 2, tuck_r), (b + 1, kick_r), (N - 1, first["foot_r"])],
        # the knees kept together in the tuck (- turns a knee in)
        knee_l=[(0, 8.0), (a + 2, -6.0), (b - 2, -6.0), (N - 1, first["knee_l"])],
        knee_r=[(0, 8.0), (a + 2, -6.0), (b - 2, -6.0), (N - 1, first["knee_r"])],
        arm_r=(-10.0, 40.0, 20.0, 0.0, 0.0),
        arm_l=(-10.0, 40.0, 20.0, 0.0, 0.0),
        ik_r=1.0,
        ik_l=1.0,
        # into the hug (frame2 "chest", turning with him) through the flip
        mix_r=[(0, 0.0), (a, 0.0), (a + 2, 1.0), (b - 2, 1.0), (b, 0.0)],
        mix_l=[(0, 0.0), (a, 0.0), (a + 2, 1.0), (b - 2, 1.0), (b, 0.0)],
        grip_r=[(0, low_r[0]), (2, up_r[0]), (a, up_r[0]), (b, up_r[0]), (N - 1, first["grip_r"])],
        axis_r=[(0, low_r[1]), (2, up_r[1]), (a, up_r[1]), (b, up_r[1]), (N - 1, first["axis_r"])],
        grip_l=[(0, low_l[0]), (2, up_l[0]), (a, up_l[0]), (b, up_l[0]), (N - 1, first["grip_l"])],
        axis_l=[(0, low_l[1]), (2, up_l[1]), (a, up_l[1]), (b, up_l[1]), (N - 1, first["axis_l"])],
        grip2_r=hug_r, axis2_r=across, grip2_l=hug_l, axis2_l=across,
    )
    T = Track(N, False, **keys)

    def P(f):
        p = dict(DG.READY)
        p.update(T.all(f))
        return p
    return P


def flip_angle(f):
    a, b = FLIP
    t = min(max((f - a) / (b - a), 0.0), 1.0)
    return 360.0 * smooth(t)


def flip_over(ctx, frames, points):
    """The flip: frames FLIP[0]..FLIP[1] turned about the body's middle, the
    middle carried smoothly from where it is as the turn starts to where it is
    as it ends - in the air, not set on the ground."""
    sk = ctx.sk
    a, b = FLIP
    mids = {}
    for f in (a, b):
        X = points.world(sk.fk(frames[f][0]))
        mids[f] = Vector(X.mean(0))
    out = list(frames)
    for f in range(a + 1, b):
        basis, contacts, over = frames[f]
        basis = {k: v.copy() for k, v in basis.items()}
        X = points.world(sk.fk(basis))
        c = Vector(X.mean(0))
        R = SA.rot('X', flip_angle(f))
        t = smooth((f - a) / (b - a))
        goal = mids[a].lerp(mids[b], t)
        M = Matrix.Translation(goal - c) @ DG.about(c, R)
        DG.turn_whole(ctx, basis, M)
        out[f] = (basis, {}, {})
    log(f"double_jump: flipped {a + 1}..{b - 1} about the middle")
    return out


# ================================================================== the face and the cape
def face_double(f, N):
    e = smooth(f / 2.0) * (1.0 - smooth((f - 14) / 3.0))
    return [("Angry", 0.35 * e), ("AA", 0.10 + 0.20 * e), ("Blink", 0.5 * smooth((f - 5) / 2.0)
                                                            * (1.0 - smooth((f - 12) / 2.0)))]


def face_fall(f, N):
    return [("AA", 0.25), ("Angry", 0.15)]


def cape_double(f, N):
    """Flung down as he springs up, streaming up again as he opens out."""
    return 10.0 + 18.0 * smooth((f - 12) / 5.0) - 4.0 * smooth(f / 3.0) * (1.0 - smooth((f - 10) / 3.0))


def cape_fall(f, N):
    """Streaming up behind his as he drops."""
    import math
    return 30.0 + 4.0 * math.sin(2.0 * math.pi * f / N)


AR.FACE.update(double_jump=face_double, fall=face_fall)
AR.CAPE.update(double_jump=cape_double, fall=cape_fall)


# ================================================================== building
def build(ctx, name, points):
    """(frames, extras, axes) of one of the two."""
    N = ST.frames(name)
    P = double_channels(ctx) if name == "double_jump" else fall_channels(ctx)
    poser = DG.DodgePoser(ctx)
    frames = [poser.frame(P(f))[0] for f in range(N)]
    if name == "double_jump":
        frames = flip_over(ctx, frames, points)
    if poser.worst:
        log(f"{name}: fists miss their grips by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    return frames, AR.extras_for(name, N, [0.0] * N), [None] * N


def run(states=None, out=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    points = DG.BodyPoints(ctx)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in NAMES:
        if states is not None and name not in states:
            continue
        frames, extras, axes = build(ctx, name, points)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
        DG.rider_keys(ctx, acts[name], frames)
        log(f"{name}: {ST.frames(name)} frames")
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
