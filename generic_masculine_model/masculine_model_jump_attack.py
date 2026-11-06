"""
The jump attack for Larson's Game: a plunging strike from the air, played in
every stance with whatever is in his hands (masculine_model_states: "jump_attack",
stance "all" - every carried item is drawn, the weapon kept in the right fist):

  jump_attack  24 frames: in the air he draws the weapon up over his head,
               the left arm out for balance and the knees tucked (0-5); drives
               it down in front of him (6-8 - the game holds frame PLUNGE_HOLD
               while he falls, fast); lands in a deep crouch, the blow
               striking the ground in front of his feet (IMPACT); and comes up
               ready (to 23). Played in place, as every state is: the game
               carries him down and deals the blow round him where he lands.

How it is built: as masculine_model_dodge's dash - masculine_model_armed's
pose_frame (the body, the feet and the leg IK from keyed channels) with both
fists IK'd by DodgePoser (each grip centre and axis keyed in chest_level:
metres, + his left, - forward, + up) - and the axe, the crossbow and the
staff keyed to ride the right fist (DG.rider_keys).

Usage (on the working file, after masculine_model_dodge.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_jump_attack.py -- [out.blend]
then the cloth (masculine_model_cloth_bake.py ... states=jump_attack) and the
pixel art (tools/restart.sh states=jump_attack).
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

m = AR.m
smooth = SA.smooth
Track = AR.Track
ft = DG.ft

NAME = "jump_attack"
PLUNGE_HOLD = 8          # the frame the game holds while he falls
IMPACT = 11              # the frame the blow lands (the game deals it then)


def log(*a):
    print("[jump_attack]", *a, flush=True)


def channels(ctx):
    N = ST.frames(NAME)
    # the feet: tucked under him in the air, then planted wide in the landing
    tuck_l = ft(ctx, "l", 0.09, 0.08, 6.0, pitch=-30.0, lift=0.26)
    tuck_r = ft(ctx, "r", -0.09, 0.14, 8.0, pitch=-34.0, lift=0.32)
    reach_l = ft(ctx, "l", 0.10, -0.10, 6.0, pitch=-20.0, lift=0.14)
    reach_r = ft(ctx, "r", -0.10, 0.10, 10.0, pitch=-26.0, lift=0.18)
    land_l = ft(ctx, "l", 0.13, -0.16, 10.0, pitch=0.0)
    land_r = ft(ctx, "r", -0.13, 0.20, 16.0, pitch=-22.0)
    end_l = ft(ctx, "l", 0.08, 0.0, 8.0)
    end_r = ft(ctx, "r", -0.085, 0.03, 10.0)
    # the right fist (chest_level: + his left, - forward, + up; metres)
    high_r = (-0.10, 0.10, 0.46)            # over his head, the weapon pointing up and back
    up_ax = (0.05, 0.50, 0.86)
    down_r = (-0.11, -0.36, -0.02)          # driving down in front
    down_ax = (0.0, -0.62, -0.78)
    strike_r = (-0.14, -0.30, -0.30)        # the blow on the ground in front of his feet
    strike_ax = (0.0, -0.86, -0.50)
    # the left arm out for balance (the shield, if any, with it)
    out_l = (0.36, -0.18, 0.02)
    out_ax = (0.35, -0.80, 0.48)
    low_l = (0.30, -0.12, -0.28)
    low_ax = (0.30, -0.62, -0.72)
    keys = dict(
        hips=[(0, (0.0, 0.0, m(0.02), 0.0, 0.0, 4.0)), (4, (0.0, 0.0, m(0.00), -6.0, 0.0, -6.0)),
              (8, (0.0, 0.0, m(0.04), 4.0, 0.0, 16.0)), (IMPACT, (0.0, 0.0, m(0.34), 6.0, 0.0, 30.0)),
              (15, (0.0, 0.0, m(0.32), 6.0, 0.0, 28.0)), (19, (0.0, 0.0, m(0.12), 2.0, 0.0, 12.0)),
              (23, (0.0, 0.004, m(0.035), 0.0, 0.0, 4.0))],
        spine=[(0, (2.0, 0.0, 0.0)), (4, (-12.0, -6.0, 0.0)), (8, (18.0, 4.0, 0.0)), (IMPACT, (26.0, 6.0, 0.0)),
               (15, (24.0, 5.0, 0.0)), (19, (10.0, 2.0, 0.0)), (23, (2.0, 0.0, 0.0))],
        neck=[(0, (-4.0, 0.0, 0.0)), (4, (-2.0, 0.0, 0.0)), (8, (-10.0, 0.0, 0.0)), (IMPACT, (-16.0, 0.0, 0.0)),
              (19, (-6.0, 0.0, 0.0)), (23, (-1.0, 0.0, 0.0))],
        head=[(0, (-6.0, 0.0, 0.0)), (4, (-4.0, 0.0, 0.0)), (8, (-12.0, 0.0, 0.0)), (IMPACT, (-22.0, 0.0, 0.0)),
              (19, (-8.0, 0.0, 0.0)), (23, (-2.0, 0.0, 0.0))],
        foot_l=[(0, reach_l), (3, tuck_l), (7, tuck_l), (9, reach_l), (IMPACT, land_l), (17, land_l),
                (21, end_l), (23, end_l)],
        foot_r=[(0, reach_r), (3, tuck_r), (7, tuck_r), (9, reach_r), (IMPACT, land_r), (17, land_r),
                (21, end_r), (23, end_r)],
        knee_l=[(0, 10.0), (IMPACT, 14.0), (23, 6.0)],
        knee_r=[(0, 10.0), (IMPACT, 14.0), (23, 6.0)],
        # the FK arms the IK starts from and hands back to
        arm_r=[(0, (-40.0, 30.0, 60.0, 0.0, 0.0)), (IMPACT, (-30.0, 20.0, 40.0, 0.0, 0.0)),
               (23, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        arm_l=[(0, (-20.0, 40.0, 70.0, 0.0, 0.0)), (IMPACT, (-20.0, 40.0, 70.0, 0.0, 0.0)),
               (23, (2.5, 18.0, SA.IDLE_ADDUCT, 0.0, 0.0))],
        ik_r=[(0, 1.0), (20, 1.0), (23, 1.0)],
        ik_l=[(0, 1.0), (20, 1.0), (23, 1.0)],
        grip_r=[(0, (-0.20, -0.10, 0.08)), (4, high_r), (5, high_r), (8, down_r), (IMPACT, strike_r),
                (15, strike_r), (20, DG.GUARD["r"][0]), (23, DG.GUARD["r"][0])],
        axis_r=[(0, (-0.10, -0.40, 0.91)), (4, up_ax), (5, up_ax), (8, down_ax), (IMPACT, strike_ax),
                (15, strike_ax), (20, DG.GUARD["r"][1]), (23, DG.GUARD["r"][1])],
        grip_l=[(0, (0.24, -0.10, -0.10)), (4, out_l), (8, out_l), (IMPACT, low_l), (15, low_l),
                (20, DG.GUARD["l"][0]), (23, DG.GUARD["l"][0])],
        axis_l=[(0, (0.30, -0.60, -0.40)), (4, out_ax), (8, out_ax), (IMPACT, low_ax), (15, low_ax),
                (20, DG.GUARD["l"][1]), (23, DG.GUARD["l"][1])],
    )
    T = Track(N, False, **keys)

    def P(f):
        p = dict(DG.READY)
        p.update(T.all(f))
        return p
    return P


def face(f, N):
    e = smooth(f / 3.0) * (1.0 - smooth((f - 16) / 5.0))
    shout = smooth((f - 7) / 2.0) * (1.0 - smooth((f - 14) / 3.0))
    return [("Angry", 0.55 * e), ("AA", 0.15 + 0.35 * shout)]


def cape(f, N):
    """Lifted as he falls, flung forward over him on the landing, settling."""
    fall = smooth((f - 5) / 3.0) * (1.0 - smooth((f - IMPACT) / 2.0))
    land = smooth((f - IMPACT) / 2.0) * (1.0 - smooth((f - 18) / 4.0))
    return 6.0 + 40.0 * fall + 12.0 * land


AR.FACE.update(jump_attack=face)
AR.CAPE.update(jump_attack=cape)


def build(ctx):
    N = ST.frames(NAME)
    P = channels(ctx)
    poser = DG.DodgePoser(ctx)
    frames = [poser.frame(P(f))[0] for f in range(N)]
    if poser.worst:
        log("fists miss their grips by up to " +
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
    DG.rider_keys(ctx, acts[NAME], frames)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects:
            bpy.data.objects[n].hide_viewport = False
    bpy.context.scene.frame_set(1)
    log(f"{NAME}: {ST.frames(NAME)} frames, held at {PLUNGE_HOLD} in the fall, the blow at {IMPACT}")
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
