"""
The felling chop for Larson's Game: one state, played with the battle axe
(masculine_model_states: "axe_chop", stance "axe"), once for every blow she
strikes at a standing tree - the game plays it again while the key is held,
so it starts and ends at the axe's ready (axe_idle's port) and loops cleanly:

  axe_chop   28 frames: a woodcutter's felling blow into a trunk in front of
             her. The axe drawn back and up over the right shoulder, the right
             hand sliding up the haft towards the head, the hips and the
             shoulders coiling right onto the back foot (0-6); the hips drive
             round, the right heel comes up and the axe comes across nearly
             level and a little downward, the right hand sliding back down to
             meet the left as the bit strikes - straight ahead of him at
             about the height of his hips (frame BITE) - knees bent, the body
             over the blow; a beat with the bit in the wood (to 15); a twist
             and a pull to wrench it free (to 19), and back to the ready.

Both feet stay planted - a woodcutter does not step into each blow - so one
blow after another reads as steady chopping, and the game turns him to face
the trunk and stands him CHOP_STAND metres from its axis (Larsons-Game
world/Felling.java: the bit meets the bark at the bite).

How it is built: as masculine_model_armed's axe_attack - its axe stance, port,
swing (the hands on an arc round the shoulders, the axe cocked behind the arms
and coming into line at the hit) and natural arms - with the swing plane laid
almost level (sw_tilt) and its front dipped (sw_pitch), so the head comes in at
the trunk rather than down at the ground.

Usage (on the working file, after masculine_model_air.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_chop.py -- [out.blend]
then the cloth (masculine_model_cloth_bake.py ... states=axe_chop) and the
pixel art (tools/restart.sh states=axe_chop).
"""

import bpy
import os
import sys
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402

m = AR.m
smooth = SA.smooth
foot = AR.foot

NAME = "axe_chop"
# the frame the bit strikes the trunk (0-based), and the frames it stays in the wood
BITE = 12
STUCK = (12, 15)


def log(*a):
    print("[chop]", *a, flush=True)


# ================================================================== the blow
def author_axe_chop(ctx):
    S0 = AR.axe_stance(ctx)
    base = dict(S0, **AR.AXE_PORT)
    L0 = (0.065, -0.075, 5.0)
    R0 = (-0.075, 0.075, -32.0)
    b, s = BITE, STUCK[1]
    keys = {
        # coiled right onto the back foot, then driven round and down into the blow
        "hips": [(0, S0["hips"]), (6, (-0.014, 0.03, 0.026, -34.0, 1.0, -2.0)),
                 (9, (-0.004, 0.0, 0.05, -12.0, 0.5, 5.0)), (b, (0.012, -0.04, 0.08, 12.0, -1.5, 13.0)),
                 (s, (0.012, -0.04, 0.082, 11.0, -1.5, 13.0)), (18, (0.004, -0.02, 0.06, 2.0, -0.5, 8.0)),
                 (27, S0["hips"])],
        "spine": [(0, S0["spine"]), (6, (-4.0, -26.0, 0.0)), (9, (6.0, -8.0, 0.0)), (b, (15.0, 9.0, -2.0)),
                  (s, (15.0, 8.0, -2.0)), (18, (9.0, -2.0, 0.0)), (27, S0["spine"])],
        # eyes on the cut all the way
        "head": [(0, (-2.0, 0.0, 0.0)), (6, (4.0, 16.0, 0.0)), (b, (8.0, -6.0, 0.0)), (s, (8.0, -6.0, 0.0)),
                 (27, (-2.0, 0.0, 0.0))],
        # both feet planted: the right heel comes up and the foot turns in as the hips drive round
        "foot_l": [(0, foot(ctx, "l", *L0)), (27, foot(ctx, "l", *L0))],
        "foot_r": [(0, foot(ctx, "r", *R0)), (7, foot(ctx, "r", *R0)),
                   (b, foot(ctx, "r", -0.075, 0.075, -22.0, pitch=-18.0)),
                   (s, foot(ctx, "r", -0.075, 0.075, -22.0, pitch=-16.0)),
                   (21, foot(ctx, "r", -0.075, 0.075, -28.0, pitch=-4.0)), (25, foot(ctx, "r", *R0))],
        # the right hand up the haft towards the head for the lift, down to the left for the blow
        "slide": [(0, AR.AXE_SLIDE), (6, m(0.34)), (9, m(0.22)), (b, AR.AXE_MEET), (s, AR.AXE_MEET),
                  (19, m(0.20)), (26, AR.AXE_SLIDE)],
    }
    sw = {
        "sw_w": [(0, 0.0), (3, 1.0), (21, 1.0), (26, 0.0)],
        # round from over the right shoulder (below 0) to straight ahead (90), held in the wood, pulled back
        "sw_theta": [(0, 40.0), (6, -8.0), (9, 34.0), (11, 66.0), (b, 79.0), (s, 80.0), (18, 72.0),
                     (21, 66.0), (26, 60.0)],
        "sw_cock": [(0, 60.0), (6, 56.0), (9, 72.0), (11, 34.0), (b, 0.0), (s, -2.0), (18, 12.0), (21, 24.0),
                    (26, 30.0)],
        "sw_r": [(0, m(0.28)), (6, m(0.24)), (9, m(0.27)), (b, m(0.26)), (s, m(0.26)), (18, m(0.27)),
                 (26, m(0.28))],
        # the plane nearly level (its top to his right), its front dipped: a flat blow at hip height
        "sw_tilt": 70.0,
        "sw_pitch": [(0, 10.0), (6, 6.0), (b, 26.0), (s, 26.0), (21, 18.0), (26, 10.0)],
    }
    return AR.axe_swing_state(ctx, NAME, base, keys, sw)


AR.AUTHORS[NAME] = author_axe_chop


# ================================================================== the face and the cape
def face_chop(f, N):
    """Set on the cut; the breath out and the effort as the bit strikes."""
    hit = smooth((f - 9) / 3.0) * (1.0 - smooth((f - 17) / 4.0))
    return [("Angry", 0.15 + 0.35 * hit), ("AA", 0.08 + 0.30 * hit),
            ("Blink", 0.6 * smooth((f - 12) / 1.0) * (1.0 - smooth((f - 14) / 1.5)))]


def cape_chop(f, N):
    """Swung out behind him by the turn of the hips and back."""
    return 8.0 + 10.0 * smooth((f - 8) / 4.0) * (1.0 - smooth((f - 20) / 6.0))


AR.FACE[NAME] = face_chop
AR.CAPE[NAME] = cape_chop


# ================================================================== where the bit strikes
def bite_point(arm, act, frame):
    """Where the axe head's edge is at `frame` (1-based), metres from her
    standing centre: (left, forward, up)."""
    arm.animation_data.action = act
    bpy.context.scene.frame_set(frame)
    ob = bpy.data.objects.get(AR.AXE_OBJECT)
    if ob is None:
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    try:
        pts = [ev.matrix_world @ v.co for v in me.vertices]
    finally:
        ev.to_mesh_clear()
    if not pts:
        return None
    bone = arm.pose.bones[AR.AXE_BONE]
    butt = arm.matrix_world @ bone.head
    far = max((p - butt).length for p in pts)
    head = [p for p in pts if (p - butt).length > 0.80 * far]
    c = sum(head, Vector()) / len(head)
    root = arm.matrix_world.translation
    k = SA.METRES_PER_UNIT
    return ((c.x - root.x) * k, (root.y - c.y) * k, (c.z - root.z) * k)


# ================================================================== building
def run(states=None, out=None):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    specs = SA.spring_specs(arm)
    acts = {}
    if states is None or NAME in states:
        frames, extras, axes = author_axe_chop(ctx)
        acts[NAME] = AR.write(ctx, NAME, frames, extras, axes, specs)
        log(f"{NAME}: {ST.frames(NAME)} frames")
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects:
            bpy.data.objects[n].hide_viewport = False
    if NAME in acts:
        for f in (BITE, BITE + 1, BITE + 2):
            p = bite_point(arm, acts[NAME], f)
            if p:
                log(f"{NAME}: the axe head at frame {f}: {p[0]:+.2f} m left, {p[1]:.2f} m ahead, {p[2]:.2f} m up")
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
