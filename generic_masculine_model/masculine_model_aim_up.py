"""
Aiming up for Larson's Game: the ranged attacks again with the shot leaving
masculine_model_states.AIM_UP_DEGREES (40) higher, for a target well above him
- a flier, someone on a ledge (masculine_model_states.AIM_UP: each state and
the state it is made from):

  bow_draw_up        the draw, held at full draw, aimed up
  bow_fire_up        the loose from it
  crossbow_fire_up   the shot, the stock at the shoulder, aimed up
  staff_attack_up    the cast: the crystal thrust up at the enemy
  wand_attack_up     the cast: the wand flicked up at the enemy

Each is its source state's action as authored, frame for frame, with the
upper body leant back from the waist: the spine's three bones each turned
about his left-right axis by their share of the angle (SPINE), about their
own joints, so that everything above the waist - the shoulders, the arms,
the head, the weapon in the fists - turns with it and the shot goes up by the
whole angle. That is how an archer shoots uphill: the T of the shoulders and
the arms kept, bent at the waist. The hips and the legs are as they were (the
feet stay planted); the face, the cape and the springs are the source's.
The weapons on bones of their own (masculine_model_armed: the crossbow, the
staff) are turned with the chest.

Usage (on the working file, after masculine_model_dodge.py; can be rerun - the
states are made again from their sources):
  blender -b generic_masculine_model.blend --factory-startup \\
      --python masculine_model_aim_up.py -- [out.blend] [states=bow_draw_up,...] [check]
then the cloth (masculine_model_cloth_bake.py ... states=aim_up) and the pixel
art (tools/restart.sh states=aim_up). `check` prints, for each state, how high
the weapon points at the frame the shot leaves, before and after.
"""

import bpy
import math
import os
import sys
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402
import masculine_model_states as ST             # noqa: E402
import masculine_model_armed as AR              # noqa: E402

B = SA.B
# the spine's bones, waist up, and each one's share of the lean
SPINE = (("mixamorig:Spine", 0.5), ("mixamorig:Spine1", 0.3), ("mixamorig:Spine2", 0.2))
# the weapons on bones of their own, keyed in the armature's space
RIDERS = (AR.AXE_BONE, AR.XB_BONE, AR.STAFF_BONE)
# what points the way the shot goes, per stance (a bone and its axis: the
# arrow along +Y of bow_arrow, ...); for the check
POINTER = {"bow": ("bow_arrow", 1), "crossbow": (AR.XB_BONE, 1), "staff": (AR.STAFF_BONE, 1),
           "wand": ("mixamorig:RightHand", 1)}


def log(*a):
    print("[aim_up]", *a, flush=True)


def act_name(state):
    return f"Sprite_{state.capitalize()}"


def about(c, R):
    """The rigid motion turning by R (3x3) about the point c."""
    return Matrix.Translation(c) @ R.to_4x4() @ Matrix.Translation(-c)


def keyed(act, bone):
    """Whether `act` keys `bone`."""
    return any(f'"{bone}"' in fc.data_path for fc in B.iter_fcurves(act))


def poses(arm, act, N):
    """The armature-space pose matrices of every bone at frames 1..N of `act`."""
    sc = bpy.context.scene
    arm.animation_data.action = act
    out = []
    for f in range(1, N + 1):
        sc.frame_set(f)
        out.append({pb.name: pb.matrix.copy() for pb in arm.pose.bones})
    return out


def lean(arm, P, aim, riders):
    """The new local bases of the spine's bones and of the riders for one
    frame's poses P, the upper body leant back by `aim` degrees: each spine
    bone turned about his left-right axis (the world's X: he faces -Y) by
    its share, about its own joint as it is after the bones below it turned."""
    W = arm.matrix_world
    Wi = W.inverted()
    bones = arm.data.bones
    A = Matrix.Identity(4)              # the motion everything above the bone so far is moved by
    new = {}
    for name, share in SPINE:
        head = W @ (A @ P[name]).translation
        turn = about(head, Matrix.Rotation(math.radians(-aim * share), 3, 'X'))
        A = (Wi @ turn @ W) @ A
        new[name] = A @ P[name]
    basis = {}
    for name, _ in SPINE:
        b = bones[name]
        par = b.parent
        Pp = new.get(par.name, P[par.name])
        basis[name] = (b.matrix_local.inverted() @ par.matrix_local) @ Pp.inverted() @ new[name]
    for r in riders:
        basis[r] = bones[r].matrix_local.inverted() @ (A @ P[r])
    return basis


def pitch_of(arm, P, stance):
    """How many degrees above level the stance's pointer points (world)."""
    bone, axis = POINTER[stance]
    if bone not in P:
        return float("nan")
    d = (arm.matrix_world.to_3x3() @ P[bone].to_3x3() @ Vector((0.0, float(axis), 0.0))).normalized()
    return math.degrees(math.asin(max(-1.0, min(1.0, d.z))))


def make(arm, name, aim, check=False):
    src_state = ST.AIM_UP[name]
    src = bpy.data.actions.get(act_name(src_state))
    if src is None:
        raise RuntimeError(f"{name}: no {act_name(src_state)} to make it from")
    N = ST.frames(name)
    if N != ST.frames(src_state):
        raise RuntimeError(f"{name}: {N} frames, its source {ST.frames(src_state)}")
    riders = [r for r in RIDERS if r in arm.data.bones and arm.data.bones[r].parent is None and keyed(src, r)]
    before = poses(arm, src, N)
    bases = [lean(arm, P, aim, riders) for P in before]

    old = bpy.data.actions.get(act_name(name))
    if old is not None:
        bpy.data.actions.remove(old)
    dst = src.copy()
    dst.name = act_name(name)
    dst.use_fake_user = True
    arm.animation_data.action = dst
    prev = {}
    for f, basis in enumerate(bases, start=1):
        for bone, M in basis.items():
            pb = arm.pose.bones[bone]
            pb.rotation_mode = 'QUATERNION'
            q = M.to_quaternion()
            if bone in prev and q.dot(prev[bone]) < 0:
                q = -q
            prev[bone] = q
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=f, group=bone)
            if bone in riders:
                pb.location = M.translation
                pb.keyframe_insert("location", frame=f, group=bone)
    touched = set(basis_keys for basis in bases for basis_keys in basis)
    for fc in B.iter_fcurves(dst):
        if '"' in fc.data_path and fc.data_path.split('"')[1] in touched:
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()
    log(f"{name}: {N} frames from {src.name}, leant back {aim:.0f} deg"
        + (f"; riders {', '.join(riders)}" if riders else ""))
    if check:
        after = poses(arm, dst, N)
        stance = ST.STATE[name]["stance"]
        for f in sorted({0, N // 3, N // 2, (2 * N) // 3, N - 1}):
            log(f"  {name} frame {f}: {POINTER[stance][0]} {pitch_of(arm, before[f], stance):+.1f} -> "
                f"{pitch_of(arm, after[f], stance):+.1f} deg")
    return dst


def run(states=None, out=None, check=False):
    arm = bpy.data.objects[SA.ARM_NAME]
    sc = bpy.context.scene
    sc.render.fps = ST.FPS
    if arm.animation_data is None:
        arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    acts = {}
    for name in ST.AIM_UP:
        if states and name not in states:
            continue
        acts[name] = make(arm, name, ST.AIM_UP_DEGREES, check)
    arm.animation_data.action = None
    SA.build_timeline(arm, sc, acts)
    sc.frame_set(1)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)
    return acts


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    states, out, check = None, None, False
    for a in argv:
        if a.startswith("states="):
            states = [s for s in a.split("=", 1)[1].split(",") if s]
            states = [s for g in states for s in ST.STANCE_STATES.get(g, [g])]
        elif a == "check":
            check = True
        elif a.endswith(".blend"):
            out = a
    run(states, out, check)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
