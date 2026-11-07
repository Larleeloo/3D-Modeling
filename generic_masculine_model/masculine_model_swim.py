"""
Swimming for Larson's Game: three looping states, played with empty hands
(masculine_model_states: "swim_idle", "swim", "swim_under", stance "free" -
nothing carried is drawn; the game stows the weapon in deep water):

  swim_idle   32 frames: treading water - upright, leant a little forward,
              the hands sculling in and out at the chest, the legs beating
              round under him (the water line at his shoulders: WATERLINE).
  swim        28 frames: breaststroke on the surface - lying forward
              SURFACE_TILT degrees, the head up out of the water: a glide with
              the arms reached out ahead, the pull (the hands sweep out and
              round in under the chest), the legs drawn up and kicked out wide
              and together again, and the arms shot forward into the glide.
  swim_under  32 frames: the same stroke under the water - lying flat
              (UNDER_TILT), the head in line with the body, a longer glide.

All play in place, as every state does. The swimming ones are posed upright
and then turned forward whole (masculine_model_dodge.turn_whole, the roll's
rigid turn) about the middle of the body, and set so that the body's middle -
the box round every frame - is at SWIM_MIDDLE metres over the sprite's ground
and over its centre: the game puts that point where he is in the water.

Usage (on the working file, after masculine_model_jump_attack.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_swim.py -- [out.blend] [states=swim,swim_under]
then the cloth (masculine_model_cloth_bake.py ... states=swim_idle,swim,swim_under)
and the pixel art (tools/restart.sh states=swim_idle,swim,swim_under).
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
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402
import masculine_model_dodge as DG              # noqa: E402
import masculine_model_moves as MV              # noqa: E402

m = AR.m
smooth = SA.smooth
Track = AR.Track
ft = DG.ft

STATES = ("swim_idle", "swim", "swim_under")
SURFACE_TILT = 68.0      # degrees forward from upright, swimming on the surface
UNDER_TILT = 88.0        # under the water
SWIM_MIDDLE = 0.9        # metres over the sprite's ground the body's middle is put, swimming
WATERLINE = {"swim_idle": 1.32, "swim": 1.02, "swim_under": None}   # where the game puts the water's surface


def log(*a):
    print("[swim]", *a, flush=True)


def shifted(keys, by, N):
    """Keys `by` frames later round the loop."""
    return sorted((((f + by) % N, v) for f, v in keys), key=lambda k: k[0])


# ================================================================== treading water
def tread_channels(ctx):
    N = ST.frames("swim_idle")
    H = N // 2

    def foot(key, x, y, lift, pitch):
        return ft(ctx, key, x, y, 8.0, pitch=pitch, lift=lift)
    # the legs beat round (x, y, lift, toe pitch), the left half a beat behind the right
    round_ = [(-0.15, 0.02, 0.08, -35.0), (-0.19, -0.10, 0.16, -25.0),
              (-0.14, -0.02, 0.22, -45.0), (-0.10, 0.10, 0.14, -50.0)]
    beat_r = [(N * i / 4, foot("r", x, y, lift, pitch)) for i, (x, y, lift, pitch) in enumerate(round_)]
    beat_l = shifted([(N * i / 4, foot("l", -x, y, lift, pitch)) for i, (x, y, lift, pitch) in enumerate(round_)],
                     H, N)
    # the hands scull out and in at the chest (chest_level: + his left, - forward, + up)
    wide_r, near_r = (-0.38, -0.22, -0.18), (-0.16, -0.32, -0.18)
    keys = dict(
        hips=[(0, (0.0, 0.0, m(-0.07), 0.0, 0.0, 8.0)), (H, (0.0, 0.0, m(-0.04), 0.0, 0.0, 10.0))],
        spine=[(0, (6.0, 0.0, 0.0)), (H, (8.0, 0.0, 0.0))],
        neck=(-6.0, 0.0, 0.0),
        head=[(0, (-8.0, 2.0, 0.0)), (H, (-8.0, -2.0, 0.0))],
        foot_l=beat_l, foot_r=beat_r,
        knee_l=30.0, knee_r=30.0,
        arm_l=(-30.0, 40.0, 60.0, 0.0, 0.0), arm_r=(-30.0, 40.0, 60.0, 0.0, 0.0),
        ik_l=1.0, ik_r=1.0,
        grip_r=[(0, wide_r), (H, near_r)],
        axis_r=[(0, (-0.60, -0.70, -0.38)), (H, (0.40, -0.80, -0.44))],
        grip_l=[(0, (-wide_r[0], wide_r[1], wide_r[2])), (H, (-near_r[0], near_r[1], near_r[2]))],
        axis_l=[(0, (0.60, -0.70, -0.38)), (H, (-0.40, -0.80, -0.44))],
        fist_l=0.15, fist_r=0.15,
        polew_l=0.5, polew_r=0.5,
    )
    T = Track(N, True, **keys)

    def P(f):
        p = dict(MV.REST)
        p.update(T.all(f))
        return p
    return P


# ================================================================== the breaststroke
def stroke_channels(ctx, name, head_up):
    """The breaststroke posed upright (the arms reaching up over his head are
    reaching ahead once he lies forward; his front is the water under him).
    head_up: degrees the head is tipped back to look ahead."""
    N = ST.frames(name)

    def at(f):
        # the stroke takes 22 frames; the glide the rest of the loop (longer under the water)
        return f

    # the arms: glide (reached up over the head), the pull out and round in under
    # the chest, and shot up again (chest_level, metres)
    ahead = ((-0.06, -0.08, 0.46), (0.0, -0.10, 0.99))
    wide = ((-0.40, -0.16, 0.26), (-0.30, -0.40, 0.86))
    under = ((-0.10, -0.30, 0.02), (0.10, -0.40, 0.91))
    shoot = ((-0.07, -0.22, 0.30), (0.0, -0.20, 0.98))
    arm_r = [(at(0), ahead), (at(4), ahead), (at(9), wide), (at(14), under), (at(18), shoot), (at(22), ahead)]
    grip_r = [(f, g) for f, (g, a) in arm_r]
    axis_r = [(f, a) for f, (g, a) in arm_r]

    def mir(v):
        return (-v[0],) + tuple(v[1:])
    # the legs: straight, the toes pointed; drawn up (the heels to the seat, the
    # knees apart) as the hands come in; kicked out wide; together again
    straight_l = ft(ctx, "l", 0.06, 0.02, 0.0, pitch=-55.0, lift=0.10)
    drawn_l = ft(ctx, "l", 0.16, 0.26, 20.0, pitch=-20.0, lift=0.46)
    wide_l = ft(ctx, "l", 0.30, 0.12, 30.0, pitch=-30.0, lift=0.26)
    straight_r = ft(ctx, "r", -0.06, 0.02, 0.0, pitch=-55.0, lift=0.10)
    drawn_r = ft(ctx, "r", -0.16, 0.26, 20.0, pitch=-20.0, lift=0.46)
    wide_r = ft(ctx, "r", -0.30, 0.12, 30.0, pitch=-30.0, lift=0.26)
    legs_l = [(at(0), straight_l), (at(9), straight_l), (at(15), drawn_l), (at(18), wide_l), (at(22), straight_l)]
    legs_r = [(at(0), straight_r), (at(9), straight_r), (at(15), drawn_r), (at(18), wide_r), (at(22), straight_r)]
    lift = 6.0 if head_up > 20 else 2.0
    keys = dict(
        # straight, the hips up to straighten the legs; the body rising on the pull
        hips=[(at(0), (0.0, 0.0, m(-0.06), 0.0, 0.0, 0.0)), (at(12), (0.0, 0.0, m(-0.06), 0.0, 0.0, -lift)),
              (at(18), (0.0, 0.0, m(-0.03), 0.0, 0.0, 4.0)), (at(22), (0.0, 0.0, m(-0.06), 0.0, 0.0, 0.0))],
        spine=[(at(0), (0.0, 0.0, 0.0)), (at(12), (-lift * 1.5, 0.0, 0.0)), (at(20), (2.0, 0.0, 0.0))],
        neck=[(at(0), (-head_up * 0.4, 0.0, 0.0)), (at(13), (-head_up * 0.5 - lift, 0.0, 0.0)),
              (at(20), (-head_up * 0.4, 0.0, 0.0))],
        head=[(at(0), (-head_up * 0.6, 0.0, 0.0)), (at(13), (-head_up * 0.6 - lift, 0.0, 0.0)),
              (at(20), (-head_up * 0.6, 0.0, 0.0))],
        foot_l=legs_l, foot_r=legs_r,
        knee_l=[(at(0), 0.0), (at(15), 28.0), (at(19), 12.0), (at(22), 0.0)],
        knee_r=[(at(0), 0.0), (at(15), 28.0), (at(19), 12.0), (at(22), 0.0)],
        arm_l=(-150.0, 10.0, 20.0, 0.0, 0.0), arm_r=(-150.0, 10.0, 20.0, 0.0, 0.0),
        ik_l=1.0, ik_r=1.0,
        grip_r=grip_r, axis_r=axis_r,
        grip_l=[(f, mir(g)) for f, g in grip_r], axis_l=[(f, mir(a)) for f, a in axis_r],
        fist_l=0.1, fist_r=0.1,
        polew_l=0.4, polew_r=0.4,
    )
    T = Track(N, True, **keys)

    def P(f):
        p = dict(MV.REST)
        p.update(T.all(f))
        return p
    return P


def lay_down(ctx, frames, points, tilt, name):
    """Every frame turned forward `tilt` degrees about the middle of the body
    (one turn for them all, so the stroke's own motion shows) and set so that
    the box round every frame is centred over the sprite's centre, its middle
    SWIM_MIDDLE metres up."""
    sk = ctx.sk
    X0 = np.concatenate([points.world(sk.fk(b)) for b, _, _ in frames])
    c = Vector(X0.mean(0))
    R = SA.rot('X', tilt)
    M = DG.about(c, R)
    Ma = np.array(M)
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    for b, _, _ in frames:
        X = points.world(sk.fk(b))
        Xt = (Ma @ np.c_[X, np.ones(len(X))].T).T[:, :3]
        lo, hi = np.minimum(lo, Xt.min(0)), np.maximum(hi, Xt.max(0))
    mid = (lo + hi) / 2
    up = m(SWIM_MIDDLE)
    M = Matrix.Translation(Vector((-mid[0], -mid[1], up - mid[2]))) @ M
    out = []
    for basis, _, _ in frames:
        basis = {k: v.copy() for k, v in basis.items()}
        DG.turn_whole(ctx, basis, M)
        out.append((basis, {}, {}))
    size = (hi - lo) * SA.METRES_PER_UNIT
    log(f"{name}: turned {tilt:.0f} degrees; the body's box {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m, "
        f"its middle {SWIM_MIDDLE} m up")
    return out


# ================================================================== the face and the cape
def face_tread(f, N):
    e = 0.5 + 0.5 * math.cos(2 * math.pi * f / N)
    return [("Angry", 0.12 + 0.08 * e), ("AA", 0.12), ("Blink", 0.0)]


def face_surface(f, N):
    # a breath as the head comes up on the pull
    b = math.exp(-((f - N * 0.45) / (N * 0.12)) ** 2)
    return [("Angry", 0.18), ("AA", 0.1 + 0.4 * b)]


def face_under(f, N):
    return [("Angry", 0.1), ("Blink", 0.35)]


def cape_flat(f, N):
    return 70.0


AR.FACE.update(swim_idle=face_tread, swim=face_surface, swim_under=face_under)
AR.CAPE.update(swim_idle=lambda f, N: 8.0, swim=cape_flat, swim_under=cape_flat)


# ================================================================== building
def build(ctx, name, points):
    N = ST.frames(name)
    if name == "swim_idle":
        P = tread_channels(ctx)
    else:
        P = stroke_channels(ctx, name, 55.0 if name == "swim" else 12.0)
    poser = DG.DodgePoser(ctx)
    frames = [poser.frame(P(f))[0] for f in range(N)]
    if name != "swim_idle":
        frames = lay_down(ctx, frames, points, SURFACE_TILT if name == "swim" else UNDER_TILT, name)
    if poser.worst:
        log(f"{name}: hands miss their marks by up to " +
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
    for name in STATES:
        if states is not None and name not in states:
            continue
        frames, extras, axes = build(ctx, name, points)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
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
