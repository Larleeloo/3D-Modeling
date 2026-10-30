"""
The top of a climb for Larson's Game: two states played with empty hands
(masculine_model_states: stance "free" - nothing carried is drawn), at the lip
of a rock face he climbs:

  ledge_up    36 frames: stepping up over the top. From hanging by both hands
              on the lip he pulls himself up until his chest is over it,
              presses up on straight arms, swings his right foot up onto the
              top beside his right hand, stands up on it - the hands letting
              go - and brings the left foot up beside it.
  ledge_down  36 frames: stepping down over the edge, ledge_up the other way
              round. Standing at the lip with his back to the drop, he sinks
              onto his right leg as the left goes down over the edge onto the
              face, puts his hands on the lip, takes the right foot down off
              the top and lowers himself until he hangs by his hands.

Played in place, as every state is, and the game carries him along PATH: where
the ground under his middle is, frame by frame, from the lip (metres out from
it over the drop, metres up from the top). PATH follows his hips, so he stays
in the sprite's frame; the lip, the face and the top are where they are in the
world, so a hand on the lip or a foot on the top stays put while he moves.
Larson's Game keeps the same PATH (Player.LEDGE_PATH) and moves him along it
the same way (a monotone cubic through the keys).

How it is built: on masculine_model_dodge's DodgePoser (both fists IK'd, each
grip in the "level" frame - metres from the ground under his middle) and
masculine_model_armed's pose_frame (the hips, the spine, the head, the feet and
the leg IK). The hands and the feet are keyed where they are in the world -
on the lip, on the face, on the top - or, swinging, where they are on him, and
moved between their keys in the world; each frame they are put where that is
from him.

Usage (on the working file, after masculine_model_climb.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_ledge.py -- [out.blend]
then the cloth (masculine_model_cloth_bake.py ... states=ledge_up,ledge_down)
and the pixel art (tools/restart.sh states=ledge_up,ledge_down).
"""

import bpy
import math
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
Track = AR.Track
ft = DG.ft

UP, DOWN = "ledge_up", "ledge_down"
NAMES = (UP, DOWN)

# metres, the lip of the rock at (0, 0): where the ground under his middle is
# in ledge_up, (frame, out from the lip over the drop, up from the top) - from
# hanging (CLING out, RISE down: his hands on the lip) to standing BEHIND it
PATH = [(0, 0.30, -1.60), (4, 0.30, -1.63), (13, 0.22, -1.08), (18, 0.14, -0.93),
        (23, 0.06, -0.80), (27, -0.08, -0.45), (31, -0.30, -0.06), (35, -0.35, 0.0)]
CLING, RISE, BEHIND = PATH[0][1], -PATH[0][2], -PATH[-1][1]
HAND_X = 0.24                      # his hands on the lip, either side of his middle
LIP = (0.06, 0.035)                # a fist's grip: this far in over the lip, this high on it
PUSH = (0.22, 0.035)               # a hand pressing down on the top: this far in, this high


def log(*a):
    print("[ledge]", *a, flush=True)


def anchor(f):
    """The ground under his middle at frame f of ledge_up: (in from the lip, up from the top)."""
    out = AR.pchip([(k[0], k[1]) for k in PATH], f)
    up = AR.pchip([(k[0], k[2]) for k in PATH], f)
    return -out, up


def idle_ball(ctx, key):
    """Where his foot `key`'s ball stands at rest: (x his left, metres ahead of his middle)."""
    X, y0, _ = SA.IDLE_FEET[key]
    L = ctx.ref.leg[key]
    by = L["ball"].y - ctx.ref.centre.y + y0
    return X / AR.U, -by / AR.U


class Limb:
    """A hand's or a foot's way through the move: keys (frame, where, (x, a, b))
    with where "w" - the world, (x, in from the lip, up from the top) - "f" -
    on the face or the top but at his height, (x, in from the lip, up from the
    ground under him) - or "b" - on him, (x, ahead of his middle, up from the
    ground under his). Between its keys it moves in the world; at(f) is where
    it is then from him: (x, ahead, up)."""

    def __init__(self, keys):
        self.keys = []
        for f, where, (x, a, b) in keys:
            fin, up = anchor(f)
            if where == "b":
                a, b = a + fin, b + up
            elif where == "f":
                b = b + up
            self.keys.append((f, (x, a, b)))

    def world(self, f):
        return tuple(AR.pchip([(k[0], k[1][c]) for k in self.keys], f) for c in range(3))

    def at(self, f):
        x, a, b = self.world(f)
        fin, up = anchor(f)
        return x, a - fin, b - up


def ledge_channels(ctx):
    """ledge_up's channels: P(f) for frames 0..N-1."""
    N = ST.frames(UP)
    rx, ra = idle_ball(ctx, "r")
    lx, la = idle_ball(ctx, "l")
    stand_r = (rx, BEHIND + ra, 0.0)
    stand_l = (lx, BEHIND + la, 0.0)
    lip_l, lip_r = (HAND_X,) + LIP, (-HAND_X,) + LIP
    push_l, push_r = (HAND_X + 0.02,) + PUSH, (-HAND_X - 0.02,) + PUSH
    # each hand pulls on the lip, then - his chest coming up to it - is put
    # down flat further in to press on, and lets go as he stands up
    hand_l = Limb([(0, "w", lip_l), (11, "w", lip_l), (13, "w", (HAND_X, 0.12, 0.10)), (15, "w", push_l),
                   (28, "w", push_l)])
    hand_r = Limb([(0, "w", lip_r), (10, "w", lip_r), (12, "w", (-HAND_X, 0.12, 0.10)), (14, "w", push_r),
                   (26, "w", push_r)])
    # the right foot pushes on a hold on the face, comes off it with the knee
    # turned out, over the lip and down on the top where it stands at the end
    foot_r = Limb([(0, "w", (-0.13, -0.05, -1.20)), (7, "w", (-0.13, -0.05, -1.20)),
                   (12, "b", (-0.15, 0.02, 0.20)), (16, "w", (-0.18, -0.10, -0.30)),
                   (19, "w", (-0.16, 0.10, 0.09)), (22, "w", (stand_r[0], stand_r[1], 0.04)),
                   (23, "w", stand_r), (35, "w", stand_r)])
    # the left on a low hold, then against the face as he rises, up and over
    # once the right has his weight, and down beside it
    foot_l = Limb([(0, "w", (0.13, -0.05, -1.58)), (2, "w", (0.13, -0.05, -1.58)),
                   (8, "f", (0.13, -0.05, 0.04)), (16, "f", (0.13, -0.05, 0.08)),
                   (24, "f", (0.13, -0.05, 0.16)), (27, "w", (0.14, -0.10, 0.08)),
                   (30, "w", (0.13, 0.22, 0.06)), (32, "w", stand_l), (35, "w", stand_l)])
    hips_rest = MV.REST["hips"]
    T = Track(N, False,
              # the hips on a line from his hands on the lip, then leant over it
              hips=[(0, (m(0.02), m(-0.07), 0.0, 4.0, 2.0, 10.0)), (4, (0.0, m(-0.06), 0.0, 0.0, 0.0, 8.0)),
                    (13, (0.0, m(-0.04), 0.0, 0.0, 0.0, 28.0)), (18, (0.0, 0.0, 0.0, -4.0, 0.0, 38.0)),
                    (23, (m(-0.03), 0.0, 0.0, -8.0, -4.0, 38.0)), (27, (m(-0.02), 0.0, 0.0, -4.0, -2.0, 25.0)),
                    (31, (0.0, 0.0, 0.0, -1.0, 0.0, 10.0)), (35, hips_rest)],
              spine=[(0, (4.0, -3.0, 0.0)), (13, (16.0, 0.0, 0.0)), (18, (20.0, 0.0, 0.0)),
                     (23, (20.0, -6.0, 0.0)), (27, (12.0, -3.0, 0.0)), (31, (4.0, 0.0, 0.0)), (35, MV.REST["spine"])],
              neck=[(0, (-8.0, 0.0, 0.0)), (18, (-14.0, 0.0, 0.0)), (27, (-8.0, 0.0, 0.0)), (35, MV.REST["neck"])],
              head=[(0, (-18.0, 0.0, 0.0)), (13, (-24.0, 0.0, 0.0)), (18, (-28.0, 0.0, 0.0)),
                    (23, (-24.0, 0.0, 0.0)), (27, (-14.0, 0.0, 0.0)), (31, (-5.0, 0.0, 0.0)), (35, MV.REST["head"])],
              knee_l=[(0, 25.0), (24, 25.0), (30, 15.0), (35, 6.0)],
              knee_r=[(0, 25.0), (12, 40.0), (22, 38.0), (27, 22.0), (35, 6.0)],
              # the feet's turn and pitch: toes to the rock, then flat on the top
              turn_r=[(0, (0.0, -12.0)), (12, (0.0, -20.0)), (19, (-4.0, -8.0)), (23, (-7.0, 0.0)), (35, (-7.0, 0.0))],
              turn_l=[(0, (0.0, -12.0)), (16, (0.0, -25.0)), (27, (4.0, -10.0)), (32, (9.0, 0.0)), (35, (9.0, 0.0))],
              ik_l=[(0, 1.0), (23, 1.0), (28, 0.0)], ik_r=[(0, 1.0), (21, 1.0), (26, 0.0)],
              fist_l=[(0, 0.9), (11, 0.9), (13, 0.5), (23, 0.5), (28, MV.REST["fist_l"])],
              fist_r=[(0, 0.9), (10, 0.9), (12, 0.5), (21, 0.5), (26, MV.REST["fist_r"])],
              arm_l=MV.REST["arm_l"], arm_r=MV.REST["arm_r"],
              frame_l="level", frame_r="level",
              axis_l=(0.7, 0.0, 0.7), axis_r=(-0.7, 0.0, 0.7),
              polew_l=0.5, polew_r=0.5)

    def P(f):
        p = dict(MV.REST)
        p.update(T.all(f))
        p["grip_l"] = _grip(hand_l.at(f))
        p["grip_r"] = _grip(hand_r.at(f))
        for key, limb in (("l", foot_l), ("r", foot_r)):
            x, ahead, lift = limb.at(f)
            yaw, pitch = T(f"turn_{key}", f)
            p[f"foot_{key}"] = ft(ctx, key, x, -ahead, yaw, pitch=pitch, lift=max(0.0, lift))
        return p
    return P


def _grip(at):
    x, ahead, up = at
    return (x, -ahead, up)


def face(f, N):
    # set, the effort of the pull and the press
    t = (f - 1) / max(1, N - 1)
    e = math.sin(math.pi * min(1.0, max(0.0, (t - 0.05) / 0.75)))
    return [("Angry", 0.15 + 0.25 * e), ("Blink", 0.0)]


def face_down(f, N):
    return face(N + 1 - f, N)


def cape(f, N):
    return 4.0


AR.FACE.update({UP: face, DOWN: face_down})
AR.CAPE.update({UP: cape, DOWN: cape})


def build(ctx, name):
    N = ST.frames(name)
    P = ledge_channels(ctx)
    poser = DG.DodgePoser(ctx)
    order = range(N) if name == UP else range(N - 1, -1, -1)
    frames = []
    for f in order:
        fr, box = poser.frame(P(f))
        frames.append(fr)
        if os.environ.get("LEDGE_DEBUG"):
            log(f"  {name} {f}: miss " + " ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f}"
                                                  for k, v in sorted(box.get("miss", {}).items())))
    if poser.worst:
        log(f"{name}: fists miss the lip by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    return frames, AR.extras_for(name, N, [0.0] * N), [None] * N


def run(out=None, states=NAMES):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    specs = SA.spring_specs(arm)
    acts = {}
    for name in states:
        frames, extras, axes = build(ctx, name)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects:
            bpy.data.objects[n].hide_viewport = False
    bpy.context.scene.frame_set(1)
    log(f"{', '.join(states)}: {ST.frames(UP)} frames; the game carries him {RISE:.2f} m up and "
        f"{CLING + BEHIND:.2f} m in, along PATH")
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = next((a for a in argv if a.endswith(".blend")), None)
    st = next((a.split("=", 1)[1].split(",") for a in argv if a.startswith("states=")), NAMES)
    run(out, tuple(st))


if __name__ == "__main__":
    main()
    print("=== DONE ===")
