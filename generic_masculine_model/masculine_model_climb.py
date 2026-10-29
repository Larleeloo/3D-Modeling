"""
Climbing for Larson's Game: one looping state, played with empty hands
(masculine_model_states: "climb", stance "free" - nothing carried is drawn):

  climb  32 frames, loops: on a rock face in front of him, hand over hand and
         foot over foot - the left hand pulls down from over his head while
         the right foot pushes up from a high step, the right hand reaching up
         for the next hold and the left foot stepping up for its own; then
         the other way round. Played in place, as every state is: the holds
         slide down past him at CLIMB_SPEED, which is how fast the game carries
         him up the face (~0.82 m/s), and it holds the frame he is on while
         he hangs still.

How it is built: on masculine_model_dodge's DodgePoser (both fists IK'd, each
grip keyed in the "level" frame - metres from the ground under him, so a hold
he pulls on moves straight down the face) and masculine_model_armed's
pose_frame (the hips, the spine, the head, the feet and the leg IK: a foot on
the face is a foot lifted that high, its toes to the rock).

Usage (on the working file, after masculine_model_aim_up.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_climb.py -- [out.blend]
then the cloth (masculine_model_cloth_bake.py ... states=climb) and the pixel
art (tools/restart.sh states=climb).
"""

import bpy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402
import masculine_model_dodge as DG              # noqa: E402
import masculine_model_moves as MV              # noqa: E402

m = AR.m
smooth = SA.smooth
Track = AR.Track
ft = DG.ft

NAME = "climb"
# metres: the face is WALL in front of him (- forward); a hand pulls from TOP to
# LOW over half the loop, and a foot pushes from STEP down to PUSHED
WALL_HAND, WALL_FOOT = -0.30, -0.32
TOP, LOW = 1.68, 1.24
STEP, PUSHED = 0.42, 0.0
HAND_X, FOOT_X = 0.23, 0.15
AXIS_L = (0.7, 0.0, 0.7)       # the way the left fist's grip runs across a hold (the right's mirrored)
CLIMB_SPEED = (TOP - LOW) / (ST.frames(NAME) / 2 / ST.FPS)   # metres a second the game carries him up


def log(*a):
    print("[climb]", *a, flush=True)


def shifted(keys, by, N, mirror=False):
    """Keys `by` frames later round the loop (the other side's), x mirrored."""
    out = []
    for f, v in keys:
        if mirror and isinstance(v, tuple):
            v = (-v[0],) + tuple(v[1:])
        out.append(((f + by) % N, v))
    return sorted(out, key=lambda k: k[0])


def climb_channels(ctx):
    N = ST.frames(NAME)
    H = N // 2
    # the left hand: pulls down the face over the first half (fist shut on the
    # hold), lets go, comes off the rock and reaches up for the next over the second
    hand_l = [(0, (HAND_X, WALL_HAND, TOP)), (H * 0.5, (HAND_X, WALL_HAND, (TOP + LOW) / 2)),
              (H - 1, (HAND_X, WALL_HAND, LOW + 0.02)), (H + 2, (HAND_X + 0.03, WALL_HAND + 0.13, LOW + 0.08)),
              (H + 8, (HAND_X + 0.04, WALL_HAND + 0.15, (TOP + LOW) / 2 + 0.06)),
              (N - 3, (HAND_X + 0.01, WALL_HAND + 0.04, TOP + 0.04))]
    fist_l = [(0, 1.0), (H - 1, 1.0), (H + 2, 0.35), (N - 4, 0.45), (N - 1, 0.95)]
    # the right foot: pushes down from the high step over the first half, then
    # comes off the rock and steps up again over the second
    foot_r = [(0, (-FOOT_X, WALL_FOOT, STEP)), (H * 0.5, (-FOOT_X, WALL_FOOT, (STEP + PUSHED) / 2)),
              (H - 1, (-FOOT_X, WALL_FOOT, PUSHED + 0.01)), (H + 3, (-FOOT_X, WALL_FOOT + 0.10, PUSHED + 0.12)),
              (H + 9, (-FOOT_X, WALL_FOOT + 0.10, (STEP + PUSHED) / 2 + 0.08)),
              (N - 3, (-FOOT_X, WALL_FOOT + 0.02, STEP + 0.02))]

    def foot_keys(key, keys):
        return [(f, ft(ctx, key, x, y, 0.0, pitch=-12.0 if lift > 0.2 else 0.0, lift=lift))
                for f, (x, y, lift) in keys]

    across_l, across_r = AXIS_L, (-AXIS_L[0], AXIS_L[1], AXIS_L[2])
    keys = dict(
        # the hips close to the face, leant into it, swaying to the side pushing
        hips=[(0, (m(0.02), m(-0.07), m(0.0), 4.0, 2.0, 10.0)), (H, (m(-0.02), m(-0.07), m(0.0), -4.0, -2.0, 10.0))],
        spine=[(0, (4.0, -3.0, 0.0)), (H, (4.0, 3.0, 0.0))],
        neck=(-8.0, 0.0, 0.0),
        head=[(0, (-18.0, 4.0, 0.0)), (H, (-18.0, -4.0, 0.0))],
        foot_l=foot_keys("l", [(f, (-x, y, z)) for f, (x, y, z) in shifted(foot_r, H, N)]),
        foot_r=foot_keys("r", foot_r),
        knee_l=25.0, knee_r=25.0,
        arm_l=(-60.0, 20.0, 40.0, 0.0, 0.0), arm_r=(-60.0, 20.0, 40.0, 0.0, 0.0),
        ik_l=1.0, ik_r=1.0,
        frame_l="level", frame_r="level",
        grip_l=hand_l, grip_r=shifted(hand_l, H, N, mirror=True),
        axis_l=across_l, axis_r=across_r,
        fist_l=fist_l, fist_r=shifted(fist_l, H, N),
        polew_l=0.5, polew_r=0.5,
    )
    T = Track(N, True, **keys)

    def P(f):
        p = dict(MV.REST)
        p.update(T.all(f))
        return p
    return P


def face(f, N):
    # set, a little effort as each pull ends
    import math
    e = 0.5 + 0.5 * math.cos(2 * math.pi * 2 * (f - N / 4) / N)
    return [("Angry", 0.22 + 0.12 * e), ("Blink", 0.0)]


def cape(f, N):
    return 4.0


AR.FACE.update(climb=face)
AR.CAPE.update(climb=cape)


def build(ctx):
    N = ST.frames(NAME)
    P = climb_channels(ctx)
    poser = DG.DodgePoser(ctx)
    frames = [poser.frame(P(f))[0] for f in range(N)]
    if poser.worst:
        log("fists miss their holds by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    return frames, AR.extras_for(NAME, N, [0.0] * N), [None] * N


def run(out=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    specs = SA.spring_specs(arm)
    frames, extras, axes = build(ctx)
    acts = {NAME: AR.write(ctx, NAME, frames, extras, axes, specs)}
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects:
            bpy.data.objects[n].hide_viewport = False
    bpy.context.scene.frame_set(1)
    log(f"climb: {ST.frames(NAME)} frames, the game carries him up at {CLIMB_SPEED:.2f} m/s")
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = next((a for a in argv if a.endswith(".blend")), None)
    run(out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
