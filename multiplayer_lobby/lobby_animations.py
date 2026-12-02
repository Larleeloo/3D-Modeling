"""
The multiplayer lobby's animations, for either generic model, on the model's
own rig and with its own authoring machinery (the *_model_sprite_actions
foot model and leg IK, the *_model_moves keyed channels, the face rig, the
hair and soft-tissue springs) - so the clips carry straight over to the
mid-poly lobby models, which keep that rig.

The lobby's people carry nothing, so the gaits are authored again with the
hands empty and relaxed (Larson's Game's walk, run and sprint hold a sword
and shield); the rest come from the generic models' existing actions, or are
new (the wave, the cheer and the dance).

  action          frames  loops   from
  idle              90     yes    Sprite_Rest (the hands-free idle)
  walk              28     yes    the walk gait, 1.7 m/s, hands empty
  run               20     yes    the run gait, 4.2 m/s, hands empty
  sprint            16     yes    the sprint gait, 7.0 m/s, hands empty
  crouch_idle       48     yes    the crouch, hands resting on the knees
  crouch_walk       32     yes    the crouch walk, 0.9 m/s, hands empty
  jump              27     no     the jump, hands open and straight on the forearms
  fall              20     yes    Sprite_Fall, hands opened
  talk             120     yes    Sprite_Talk
  emote_wave        66     no     new: a wave of the right hand
  emote_laugh       48     no     Sprite_Emote_laugh
  emote_cheer       60     no     new: both fists up, a hop
  emote_surprise    36     no     Sprite_Emote_surprise
  emote_cry         60     no     Sprite_Emote_cry
  emote_angry       48     no     Sprite_Emote_angry
  emote_dance      120     yes    new: a step-and-sway to 120 beats a minute

Run inside Blender with a generic model open (lobby_characters.py does, on
its way to exporting the lobby models):

    import lobby_animations
    lobby_animations.author("feminine")      # or "masculine"
"""

import importlib
import math
import os
import sys

import bpy
from mathutils import Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
two = 2 * math.pi

# the hands' curl while walking or jumping empty-handed: the rest pose's
# open hand (moves.REST's fist 0.35 of the carry fist's closing)
RELAXED = 0.30

COPIED = {
    "idle": "Sprite_Rest",
    "fall": "Sprite_Fall",
    "talk": "Sprite_Talk",
    "emote_laugh": "Sprite_Emote_laugh",
    "emote_surprise": "Sprite_Emote_surprise",
    "emote_cry": "Sprite_Emote_cry",
    "emote_angry": "Sprite_Emote_angry",
}
GAITS = ("walk", "run", "sprint")
NEW_STATES = {
    # name: (frames, loops)
    "emote_wave": (66, False),
    "emote_cheer": (60, False),
    "emote_dance": (120, True),
}
NAMES = ("idle", "walk", "run", "sprint", "crouch_idle", "crouch_walk", "jump", "fall", "talk",
         "emote_wave", "emote_laugh", "emote_cheer", "emote_surprise", "emote_cry", "emote_angry",
         "emote_dance")


def log(*a):
    print("[lobby-anim]", *a, flush=True)


def modules(body):
    """The body's own authoring modules: (sprite actions, states, moves)."""
    folder = os.path.join(REPO, f"generic_{body}_model")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    SA = importlib.import_module(f"{body}_model_sprite_actions")
    ST = importlib.import_module(f"{body}_model_states")
    MV = importlib.import_module(f"{body}_model_moves")
    return SA, ST, MV


def fcurves(action):
    """Every F-curve of an action (a layered one's too)."""
    if getattr(action, "layers", None):
        for lay in action.layers:
            for st in lay.strips:
                for cb in st.channelbags:
                    yield from cb.fcurves
    else:
        yield from action.fcurves


def use(arm, act):
    ad = arm.animation_data
    ad.action = act
    if hasattr(ad, "action_slot") and ad.action_slot is None and len(act.slots):
        ad.action_slot = act.slots[0]


def copy_action(arm, src, name):
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    act = bpy.data.actions[src].copy()
    act.name = name
    act.use_fake_user = True
    use(arm, act)
    return act


def hand_twist(q):
    """A hand key split into (swing, twist): the twist about the bone's own axis (Y) first, then the swing."""
    tw = Quaternion((q.w, 0.0, q.y, 0.0))
    if tw.magnitude < 1e-9:
        return q.copy(), Quaternion()
    tw.normalize()
    return q @ tw.inverted(), tw


def straighten_wrists(frames, idle=None, ease=5):
    """The jump's source turns each hand half a turn about its forearm against this rig (its hands are
    rolled the other way round), which wrung the open hands' wrists thin. Keep the source's small bend
    and drop the twist, so the hands carry straight on from the forearms, palms forward. Given the idle's
    action, its wrists' twist is eased in over the first frames and back out over the last, so the jump
    leaves from and lands on the idle's hands."""
    start = {}
    for side in ("Left", "Right"):
        hn = f"mixamorig:{side}Hand"
        c = {fc.array_index: fc for fc in (fcurves(idle) if idle is not None else ())
             if fc.data_path == f'pose.bones["{hn}"].rotation_quaternion'}
        if len(c) == 4:
            start[hn] = hand_twist(Quaternion([c[i].evaluate(1) for i in range(4)]).normalized())[1]
    N = len(frames)
    for j, (basis, _, _) in enumerate(frames):
        s = max(0.0, 1.0 - j / ease, 1.0 - (N - 1 - j) / ease)
        s = s * s * (3.0 - 2.0 * s)
        for hn in ("mixamorig:LeftHand", "mixamorig:RightHand"):
            M = basis.get(hn)
            if M is None:
                continue
            q, _tw = hand_twist(M.to_quaternion())
            if hn in start:
                q = q @ Quaternion().slerp(start[hn], s)
            basis[hn] = Matrix.Translation(M.translation) @ q.to_matrix().to_4x4()
    log(f"jump: wrists straightened on {N} frames" + (", eased from the idle's" if start else ""))


def open_hands(SA, B, arm, act, hands, curl):
    """Every finger key of act set to the open hand (curl of the carry fist)."""
    sk = SA.Skel(arm)
    basis = {}
    for key, _, _ in SA.SIDES:
        SA.apply_ops(sk, basis, SA.finger_ops(hands, key, curl))
    quats = {n: m.to_quaternion() for n, m in basis.items()}
    changed = 0
    for fc in B.iter_fcurves(act):
        if not fc.data_path.endswith("rotation_quaternion") or '"' not in fc.data_path:
            continue
        bone = fc.data_path.split('"')[1]
        q = quats.get(bone)
        if q is None:
            continue
        for kp in fc.keyframe_points:
            kp.co.y = q[fc.array_index]
            kp.handle_left.y = kp.handle_right.y = kp.co.y
        fc.update()
        changed += 1
    log(f"{act.name}: {changed} finger channels opened")


# ================================================================== the new emotes
def wave_keys(MV, REST):
    k = {
        "hips": [(0, REST["hips"]), (10, (0.006, 0.0, 0.004, -3.0, 2.0, 0.0)),
                 (54, (0.006, 0.0, 0.004, -3.0, 2.0, 0.0)), (65, REST["hips"])],
        "spine": [(0, REST["spine"]), (10, (-1.0, -5.0, -2.0)), (54, (-1.0, -5.0, -2.0)), (65, REST["spine"])],
        "neck": [(0, REST["neck"]), (10, (-3.0, -4.0, 0.0)), (54, (-3.0, -4.0, 0.0)), (65, REST["neck"])],
        "head": [(0, REST["head"]), (10, (-4.0, -6.0, 5.0)), (54, (-4.0, -6.0, 5.0)), (65, REST["head"])],
        "arm_r": [(0, REST["arm_r"]), (6, (-30.0, 70.0, 40.0, 4.0, 0.0)), (58, (-30.0, 70.0, 40.0, 4.0, 0.0)),
                  (65, REST["arm_r"])],
        "fist_r": [(0, 0.35), (7, 0.0), (56, 0.0), (65, 0.35)],
        "fist_l": [(0, 0.35), (65, 0.35)],
        "arm_l": [(0, REST["arm_l"]), (12, (1.0, 16.0, 71.0, 0.0, 0.0)), (65, REST["arm_l"])],
        "foot_l": MV.hold(REST["foot_l"], 0, 65),
        "foot_r": MV.hold(REST["foot_r"], 0, 65),
    }
    weight = MV.Keys(66, False, w=[(0, 0.0), (3, 0.0), (11, 1.0), (52, 1.0), (61, 0.0)])

    def extra(P, f):
        w = weight("w", f)
        if w <= 0.02:
            return
        s = math.sin(two * (f - 11) / 14.0) * MV.bump(f, 9, 13, 50, 54)
        tilt = math.radians(20.0) * s
        # the open hand beside the head, palm out, swinging from the elbow
        x, y, z = -0.17 + 0.03 * s, -0.045, 0.165
        fingers = (math.sin(tilt), 0.0, math.cos(tilt))
        across = (math.cos(tilt), 0.0, -math.sin(tilt))
        P["grip_r"] = (x, y, z) + across + fingers
        P["grip_frame_r"] = "chest"
        P["pole_r"] = (-0.75, 0.25, -0.6)
        P["_blend_r"] = w
    return k, extra


def cheer_keys(MV, REST):
    up = (-18.0, 28.0, -52.0, 8.0, 0.0)
    pump = (-14.0, 12.0, -60.0, 10.0, 0.0)
    k = {
        "hips": [(0, REST["hips"]), (5, (0.0, 0.0, 0.03, 0.0, 0.0, 6.0)), (9, (0.0, 0.0, -0.025, 0.0, 0.0, -3.0)),
                 (14, (0.0, 0.0, 0.012, 0.0, 0.0, 2.0)), (20, (0.0, 0.0, 0.0, 0.0, 0.0, -2.0)),
                 (48, (0.0, 0.0, 0.0, 0.0, 0.0, -2.0)), (59, REST["hips"])],
        "spine": [(0, REST["spine"]), (5, (6.0, 0.0, 0.0)), (10, (-8.0, 0.0, 0.0)), (48, (-6.0, 0.0, 0.0)),
                  (59, REST["spine"])],
        "neck": [(0, REST["neck"]), (10, (-8.0, 0.0, 0.0)), (48, (-6.0, 0.0, 0.0)), (59, REST["neck"])],
        "head": [(0, REST["head"]), (10, (-14.0, 0.0, 0.0)), (48, (-10.0, 0.0, 0.0)), (59, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (5, (8.0, 40.0, 60.0, 0.0, 0.0)), (10, up), (16, pump), (22, up), (28, pump),
                  (34, up), (40, pump), (48, up), (59, REST["arm_l"])],
        "arm_r": [(0, REST["arm_r"]), (5, (8.0, 40.0, 60.0, 0.0, 0.0)), (10, up), (16, pump), (22, up), (28, pump),
                  (34, up), (40, pump), (48, up), (59, REST["arm_r"])],
        "fist_l": [(0, 0.35), (8, 1.0), (50, 1.0), (59, 0.35)],
        "fist_r": [(0, 0.35), (8, 1.0), (50, 1.0), (59, 0.35)],
        # a little hop on the first pump
        "foot_l": [(0, REST["foot_l"]), (8, REST["foot_l"]), (11, (0.0, 0.0, 0.0, -10.0, 0.03)),
                   (14, REST["foot_l"]), (59, REST["foot_l"])],
        "foot_r": [(0, REST["foot_r"]), (8, REST["foot_r"]), (11, (0.0, 0.0, 0.0, -10.0, 0.03)),
                   (14, REST["foot_r"]), (59, REST["foot_r"])],
    }
    return k, None


def dance_keys(MV, REST):
    N = 120
    k = {"foot_l": MV.hold(REST["foot_l"], 0), "foot_r": MV.hold(REST["foot_r"], 0)}

    def extra(P, f):
        side = math.sin(two * f / 30.0)            # once side to side every two beats
        beat = 0.5 - 0.5 * math.cos(two * f / 15.0)  # down on every beat
        slow = math.sin(two * f / 60.0)
        P["hips"] = (0.016 * side, 0.0, 0.010 + 0.016 * beat, 7.0 * slow, 4.0 * side, 3.0 + 2.0 * beat)
        P["spine"] = (2.0 + 2.0 * beat, -5.0 * slow, -3.0 * side)
        P["neck"] = (-1.0, -2.0 * slow, -1.5 * side)
        P["head"] = (-3.0 + 5.0 * math.sin(two * f / 15.0 + 0.6), 4.0 * slow, 3.0 * side)
        swing = math.sin(two * f / 30.0 + 0.4)
        P["arm_l"] = (-26.0 + 22.0 * swing, 96.0 + 10.0 * beat, 64.0, 4.0 * beat, 0.0)
        P["arm_r"] = (-26.0 - 22.0 * swing, 96.0 + 10.0 * beat, 64.0, 4.0 * beat, 0.0)
        P["wrist_l"] = (10.0 * swing, 0.0, 0.0)
        P["wrist_r"] = (-10.0 * swing, 0.0, 0.0)
        P["fist_l"] = P["fist_r"] = 0.75
        # step-touch: the foot on the side being swayed away from lifts at its heel
        lift_l = max(0.0, -side)
        lift_r = max(0.0, side)
        P["foot_l"] = (0.012 * lift_l, 0.0, 0.0, -24.0 * lift_l, 0.0)
        P["foot_r"] = (-0.012 * lift_r, 0.0, 0.0, -24.0 * lift_r, 0.0)
    assert N == NEW_STATES["emote_dance"][0]
    return k, extra


def face_wave(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (8, 0.65), (56, 0.65), (65, 0.15)])),
                ("Blink", MV.blink(i, (34,)))]
    return face


def face_cheer(MV):
    def face(f, N):
        i = f - 1
        return [("SmileOpen", MV.ramp(i, [(0, 0.1), (8, 1.0), (48, 1.0), (59, 0.2)])),
                ("AA", 0.35 * MV.pulses(i, N, 4.0, 10, 46))]
    return face


def face_dance(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", 0.5 + 0.1 * math.sin(two * i / 30.0)), ("Blink", MV.blink(i % 60, (40,)))]
    return face


# ================================================================== authoring
def author(body, names=NAMES):
    """Author (or copy) the lobby's actions into the open generic model."""
    SA, ST, MV = modules(body)
    B = SA.B
    sc = bpy.context.scene
    sc.render.fps = ST.FPS
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    if arm.animation_data is None:
        arm.animation_data_create()
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    for name, (n, loops) in NEW_STATES.items():
        ST.STATE[name] = dict(frames=n, loops=loops, stance="free", speed=0.0, fallback="idle")
    MV.FACE["emote_wave"] = face_wave(MV)
    MV.FACE["emote_cheer"] = face_cheer(MV)
    MV.FACE["emote_dance"] = face_dance(MV)
    MV.FACE["crouch_walk"] = MV.FACE.get("crouch_walk", MV.face_default)

    hidden = []
    for ob in bpy.data.objects:
        if ob is not arm and not ob.hide_viewport:
            ob.hide_viewport = True
            hidden.append(ob)
    ctx = MV.Ctx(arm, mesh)
    specs = SA.spring_specs(arm)
    carry_fist = dict(SA.FIST)
    made = {}
    for name in names:
        if name in COPIED:
            act = copy_action(arm, COPIED[name], name)
            if name == "fall":
                open_hands(SA, B, arm, act, ctx.hands, RELAXED)
            made[name] = act
            log(f"{name}: copied from {COPIED[name]}")
            continue
        loops = True
        if name in GAITS or name == "crouch_walk":
            SA.FIST.update(r=RELAXED, l=RELAXED)
            try:
                if name in GAITS:
                    frames = MV.author_gait(ctx, name, SA.GAITS[name], SA.GAME_SPEED[name], sword=False)
                else:
                    frames = MV.author_gait(ctx, name, MV.CROUCH_GAITS[name], ST.STATE[name]["speed"],
                                            sword=False)
            finally:
                SA.FIST.update(carry_fist)
            face, N = name, ST.frames(name)
        elif name == "crouch_idle":
            def hands_on_knees(P, f, N):
                P["arm_l"] = MV.breathe((-16.0, 42.0, 69.0, 0.0, 0.0), f, N, (1.5, 2.0, 0.0, 0.0, 0.0), phase=1.6)
                P["arm_r"] = MV.breathe((-16.0, 42.0, 69.0, 0.0, 0.0), f, N, (1.5, 2.0, 0.0, 0.0, 0.0), phase=1.0)
                P["wrist_l"] = P["wrist_r"] = (0.0, 0.0, 0.0)
                P["fist_l"] = P["fist_r"] = 0.35
            frames = MV.author_crouch_idle(ctx, "crouch_idle", extra=hands_on_knees)
            face, N = name, ST.frames(name)
        elif name == "jump":
            # empty hands: open and straight on the forearms (the sprites' jump turns each fist so a
            # sword in it points forward and out, which turned the lobby's open hands outward)
            SA.FIST.update(r=RELAXED, l=RELAXED)
            blade, in_frame = SA.hand_blade, SA.keep_blade_in_frame
            SA.hand_blade = lambda *a, **k: None
            SA.keep_blade_in_frame = lambda *a, **k: None
            try:
                frames = SA.author_jump(ctx.sk, ctx.ref)
            finally:
                SA.FIST.update(carry_fist)
                SA.hand_blade, SA.keep_blade_in_frame = blade, in_frame
            straighten_wrists(frames, made.get("idle"))
            face, N, loops = "jump", ST.frames("jump"), False
        elif name in NEW_STATES:
            N, loops = NEW_STATES[name]
            keys, extra = {"emote_wave": wave_keys, "emote_cheer": cheer_keys,
                           "emote_dance": dance_keys}[name](MV, MV.REST)
            if name == "emote_wave":
                frames = MV.keyed_blend(ctx, name, MV.REST, keys, extra)
            else:
                frames = MV.keyed(ctx, name, MV.REST, keys, extra)
            face = name
        else:
            raise ValueError(name)
        act = SA.write_keys(arm, ctx.sk, frames, name)
        if name in GAITS or name == "jump":
            SA.face_keys(arm, act, name, N)          # the first six's faces: a breath, the jump's effort
        else:
            MV.face_keys(arm, act, face, N)
        SA.bake_springs(arm, specs, sc, act, N, loops)
        if loops:
            SA.close_loop(act, N)
        made[name] = act
    for ob in hidden:
        ob.hide_viewport = False
    for act in made.values():
        act.use_fake_user = True
    use(arm, made.get("idle", next(iter(made.values()))))
    sc.frame_set(1)
    return made
