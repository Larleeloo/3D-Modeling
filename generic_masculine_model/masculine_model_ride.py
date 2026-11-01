"""
Riding (the masculine model), for Larson's Game: two states played on the saddled horse
(creatures/animals.py's horse_saddled), with empty hands on the reins
(masculine_model_states: stance "free" - nothing carried is drawn):

  ride      24 frames, a loop: sitting the saddle, upright, the reins in both
            fists low over the withers, the feet in the stirrups with the
            heels down - the hips going with the horse's walk (one stride of
            its walk sheet, 0.8 s), the shoulders and the head steady. The
            game plays it at a stand and a walk.
  ride_run  18 frames, a loop: the gallop - up off the seat in the stirrups,
            leant forward over the neck, the hands pushed forward along it,
            the head up to look ahead - one stride of its run sheet (0.6 s),
            the hips rising and falling with it.

Played in place, as every state is: the game draws him over the horse, his
sprite's ground SEAT_Z below the seat - where the seat is in each of the
horse's frames is its ride.json - and moves the two of them together.

The horse is in the scene as MOUNT ("Horse_Mount"): the saddled horse standing
(creatures/mount/horse_mount.npz, written by `animals.py mount`) with its seat
where his seat is. masculine_model_sprites holds it out in front of every item
in these states (and only these: set_mount), so his far leg is cut where the
horse's barrel hides it, and the sprite drawn over the horse's own is right;
masculine_model_cloth_bake has it as a collider for the garments that hang in
them (cloth_bake.ON_MOUNT), so a skirt or a cape falls over the horse.

How it is built: on masculine_model_dodge's DodgePoser (both fists IK'd to the
reins, in the "level" frame - metres from the ground under his middle) and
masculine_model_armed's pose_frame (the hips, the spine, the head, the feet on
the stirrups and the leg IK, the knees turned out round the barrel). The hips
are set so the seat is SEAT_Z up whatever the body's proportions, so one
SEAT_Z serves both bodies in the game.

Usage (on the working file, after masculine_model_ledge.py; can be rerun):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_ride.py -- [out.blend] [states=ride,ride_run]
then the cloth (masculine_model_cloth_bake.py ... states=ride,ride_run)
and the pixel art (tools/restart.sh states=ride,ride_run).
"""

import bpy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402
import masculine_model_dodge as DG              # noqa: E402
import masculine_model_moves as MV              # noqa: E402
import masculine_model_sprites as S             # noqa: E402

m = AR.m
Track = AR.Track
ft = DG.ft

RIDE, RUN = "ride", "ride_run"
NAMES = (RIDE, RUN)
MOUNT = S.MOUNT
MOUNT_NPZ = os.path.normpath(os.path.join(HERE, "..", "creatures", "mount", "horse_mount.npz"))

# metres, in his sprite's frame (the ground under his middle standing at 0): where
# the saddle's seat is under him. The game draws his sprite SEAT_Z below the seat.
SEAT_Z = 0.92
HIP_OVER_SEAT = 0.085          # his hip joints above the seat he sits on
STIRRUP_X = 0.32               # the stirrups out from his middle (the horse's, mount.npz)
BALL_ON_TREAD = 0.024          # the ball of the foot above the stirrup's tread
REINS = (0.10, 0.24, 1.09)     # his fists on the reins: out, ahead of his middle, up
GALLOP_REINS = (0.10, 0.34, 1.07)


def log(*a):
    print("[ride]", *a, flush=True)


# ================================================================== the horse
def mount_frame(centre_y):
    """(seat, stirrups, offset): the horse's seat and stirrups in its own metres,
    and where its origin goes in his metres so its seat is under his middle
    (centre_y: his standing centre's y, units) at SEAT_Z."""
    d = np.load(MOUNT_NPZ)
    seat = d["seat"].astype(float)
    off = np.array([0.0, SA.METRES_PER_UNIT * centre_y - seat[1], SEAT_Z - seat[2]])
    return seat, d["stirrups"].astype(float), off


def ensure_mount(centre_y):
    """MOUNT as it should be: the horse's mesh (units), its seat under his
    seat; out of the picture and the viewport until a ride state shows it."""
    d = np.load(MOUNT_NPZ)
    seat, _, off = mount_frame(centre_y)
    U = SA.METRES_PER_UNIT
    verts = (d["verts"].astype(float) + off) / U
    me = bpy.data.meshes.new(MOUNT)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, t)) for t in d["tris"]])
    me.update()
    for poly in me.polygons:
        poly.use_smooth = True
    mat = bpy.data.materials.get("Horse_Mount_Coat") or bpy.data.materials.new("Horse_Mount_Coat")
    mat.diffuse_color = (0.45, 0.25, 0.12, 1.0)
    me.materials.append(mat)
    old = bpy.data.objects.get(MOUNT)
    if old is not None:
        old_me = old.data
        old.data = me
        bpy.data.meshes.remove(old_me)
        ob = old
    else:
        ob = bpy.data.objects.new(MOUNT, me)
        bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = ob.matrix_world.Identity(4)
    ob.hide_render = True
    ob.hide_viewport = True
    ob.is_holdout = False
    log(f"{MOUNT}: {len(verts)} vertices, its seat at {SEAT_Z:.3f} m under his middle, its ground "
        f"{off[2]:.3f} m")
    return ob


# ================================================================== her
def hips_drop(ctx):
    """The hips' drop (units) that puts his hip joints HIP_OVER_SEAT over the seat."""
    ref = ctx.ref
    joint_below_hips = ref.hips_pos.z - 0.5 * (ref.leg["l"]["hip"].z + ref.leg["r"]["hip"].z)
    want = m(SEAT_Z + HIP_OVER_SEAT) + joint_below_hips
    return ref.stand_z - 0.002 - want


def stirrup_ball(ctx, key, stirrups, off, ahead_extra=0.0):
    """Where his ball of the foot `key` goes: on the stirrup's tread, as (x his
    left, metres ahead of his middle, lift)."""
    # the horse's +x stirrup is on his left (both face -y)
    s = stirrups[0] if key == "l" else stirrups[1]
    x = s[0] + off[0]
    y = s[1] + off[1]
    centre_y = SA.METRES_PER_UNIT * ctx.ref.centre.y
    ahead = -(y - centre_y) + ahead_extra
    lift = s[2] + off[2] + BALL_ON_TREAD
    return x, ahead, lift


def channels(ctx, name):
    """P(f) for frames 0..N-1 of a ride state."""
    N = ST.frames(name)
    _, stirrups, off = mount_frame(ctx.ref.centre.y)
    drop = hips_drop(ctx)
    run = name == RUN
    feet = {k: stirrup_ball(ctx, k, stirrups, off, 0.02 if run else 0.0) for k in ("l", "r")}

    def P(f):
        t = f / N
        w = 2 * math.pi * t
        p = dict(MV.REST)
        if run:
            # up off the seat, back over the stirrups, leant over the neck; the hips rise and fall
            # with the stride, the hands go with the horse's head
            rise = 0.055 + 0.018 * math.sin(w)
            p["hips"] = (0.0, m(0.05), drop - m(rise), 0.0, 0.0, 34.0 + 2.0 * math.sin(w))
            p["spine"] = (16.0 + 2.0 * math.sin(w - 0.6), 0.0, 0.0)
            p["neck"] = (-12.0, 0.0, 0.0)
            p["head"] = (-30.0 - 2.0 * math.sin(w - 0.6), 0.0, 0.0)
            rx, ra, rz = GALLOP_REINS
            ra += 0.02 * math.sin(w + 0.8)
            rz += 0.015 * math.sin(w + 0.8)
            pitch = 14.0
            knee = 24.0
        else:
            # sitting the walk: the hips go with the horse's back, twice a stride, the head steady
            p["hips"] = (m(0.004 * math.sin(w)), 0.0, drop + m(0.004 * math.cos(2 * w)), 2.0 * math.sin(w),
                         2.5 * math.sin(w), 3.0 + 1.5 * math.cos(2 * w))
            p["spine"] = (3.0 - 1.0 * math.cos(2 * w), -1.5 * math.sin(w), -2.0 * math.sin(w))
            p["neck"] = (-1.0, 0.0, 0.0)
            p["head"] = (-5.0 + 0.8 * math.cos(2 * w), 0.5 * math.sin(w), 0.0)
            rx, ra, rz = REINS
            rz += 0.008 * math.cos(2 * w)
            pitch = 10.0
            knee = 22.0
        p["grip_l"] = (rx, -ra, rz)
        p["grip_r"] = (-rx, -ra, rz)
        p["axis_l"] = (0.0, -0.35, 0.94)
        p["axis_r"] = (0.0, -0.35, 0.94)
        p["frame_l"] = p["frame_r"] = "level"
        p["ik_l"] = p["ik_r"] = 1.0
        p["polew_l"] = p["polew_r"] = 0.4
        p["fist_l"] = p["fist_r"] = 0.95
        for key in ("l", "r"):
            x, ahead, lift = feet[key]
            p[f"foot_{key}"] = ft(ctx, key, x, -ahead, 14.0, pitch=pitch, lift=max(0.0, lift))
            p[f"knee_{key}"] = knee
        return p
    return P


def face(f, N):
    # easy, a little smile
    return [("Smile", 0.12), ("Blink", 0.0)]


def face_run(f, N):
    # set on the gallop, eyes narrowed against the wind
    return [("Smile", 0.08), ("Angry", 0.18)]


def cape(f, N):
    return 12.0


def cape_run(f, N):
    return 34.0 + 4.0 * math.sin(2 * math.pi * (f - 1) / N)


AR.FACE.update({RIDE: face, RUN: face_run})
AR.CAPE.update({RIDE: cape, RUN: cape_run})


def build(ctx, name):
    N = ST.frames(name)
    P = channels(ctx, name)
    poser = DG.DodgePoser(ctx)
    frames = []
    worst = 0.0
    for f in range(N):
        fr, box = poser.frame(P(f))
        frames.append(fr)
        worst = max([worst] + list(fr[2].values()))
    if poser.worst:
        log(f"{name}: fists miss the reins by up to " +
            ", ".join(f"{k} {v * SA.METRES_PER_UNIT * 100:.1f} cm" for k, v in sorted(poser.worst.items())))
    if worst > 0.0005:
        log(f"{name}: a foot out of reach of its stirrup by {worst * SA.METRES_PER_UNIT * 100:.1f} cm "
            "(the hips came down to it)")
    return frames, AR.extras_for(name, N, [0.0] * N), [None] * N


def run(out=None, states=NAMES):
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    ctx, hidden = AR.setup(arm, mesh)
    hidden = [ob.name for ob in hidden]
    ensure_mount(ctx.ref.centre.y)
    specs = SA.spring_specs(arm)
    acts = {}
    for name in states:
        frames, extras, axes = build(ctx, name)
        acts[name] = AR.write(ctx, name, frames, extras, axes, specs)
    SA.build_timeline(arm, bpy.context.scene, acts)
    for n in hidden:
        if n in bpy.data.objects and n != MOUNT:
            bpy.data.objects[n].hide_viewport = False
    bpy.context.scene.frame_set(1)
    log(f"{', '.join(states)}: sitting the horse, the seat {SEAT_Z:.2f} m up")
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
