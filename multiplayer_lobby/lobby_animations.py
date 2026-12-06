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

and the emotes unlocked at the prize counter (Larsons-Multiplayer-Game's
tokens/Unlockables), and petting and feeding a pet:

  emote_fingergun   66     no     new: point, a wink, two shots, blow the smoke off
  emote_ballet     120     no     new: a plie, a double pirouette en pointe, a bow
  emote_dap         72     no     new: slap, clasp, fist bump and the hand flung open
  emote_bruh        60     no     new: "Bruh." - a facepalm and a slow shake of the head
  emote_tacobell    60     no     new: "Taco Bell!" - a bell rung overhead, two thumbs up
  emote_sixseven    66     no     new: "Six seven!" - palms up, weighed up and down in turn
  emote_pet         78     no     new: down on the heels, stroking a pet on the floor
  emote_feed        72     no     new: down on the heels, a treat held out on the palm

and sitting at a casino table (Larsons-Multiplayer-Game's Texas hold'em tables seat their players):

  sit              120     yes    new: on a chair's seat 0.52 m up, the feet on the floor ahead, leant
                                  toward the table, the forearms on its edge; breathing, glancing round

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
    "emote_fingergun": (66, False),
    "emote_ballet": (120, False),
    "emote_dap": (72, False),
    "emote_bruh": (60, False),
    "emote_tacobell": (60, False),
    "emote_sixseven": (66, False),
    "emote_pet": (78, False),
    "emote_feed": (72, False),
    "sit": (120, True),
}
UNLOCKED = ("emote_fingergun", "emote_ballet", "emote_dap", "emote_bruh", "emote_tacobell", "emote_sixseven")
PETTING = ("emote_pet", "emote_feed")
NAMES = ("idle", "walk", "run", "sprint", "crouch_idle", "crouch_walk", "jump", "fall", "talk",
         "emote_wave", "emote_laugh", "emote_cheer", "emote_surprise", "emote_cry", "emote_angry",
         "emote_dance") + UNLOCKED + PETTING + ("sit",)
# a lid shut (the face rig's Pose_Blink turns, degrees): one eye alone, for a wink
BLINK_UP, BLINK_LO = 58.0, 10.0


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


# ================================================================== the prize counter's emotes
# Hand targets are (x, y, z, grip axis, knuckles): the grip centre in a frame of the body, the grip's
# axis (from the little finger's side of the fist to the index's) and the way the knuckles point. In
# every frame +x is the body's left, -y its front and +z up. A right hand held out with the thumb up
# (a handshake, a finger gun, a fist bump) is axis +z, knuckles -y.
THUMB_UP_FWD = (0.0, 0.0, 1.0, 0.0, -1.0, 0.0)


def grip(at, orient):
    return tuple(at) + tuple(orient)


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def clamp01(v):
    return max(0.0, min(1.0, v))


def turn_up(orient, deg):
    """A thumb-up, knuckles-forward hand tipped up (the muzzle of a finger gun kicking) by deg."""
    a = math.radians(deg)
    return (0.0, math.sin(a), math.cos(a), 0.0, -math.cos(a), math.sin(a))


def fingers(SA, ctx, frames, key, shape):
    """Each finger of one hand set frame by frame - a pointing index, a thumb up: shape(f) gives
    {finger: curl} for Index, Middle, Ring, Pinky and Thumb (0 straight, 1 the carry fist's closing; a
    finger left out keeps its keyed curl), or None to leave the frame as keyed."""
    B = SA.B
    side = "Left" if key == "l" else "Right"
    h = ctx.hands[key]
    cax = h["curl"]
    for f, fr in enumerate(frames):
        want = shape(f)
        if not want:
            continue
        basis = fr[0]
        ops = {}
        for fing in SA.FINGERS:
            c = want.get(fing)
            if c is None:
                continue
            c *= SA.FIST[key]
            for j, base in B.FINGER_CURL.items():
                o = [(cax, base * c)]
                if j == "1":
                    o.insert(0, (h["spread"][fing], B.FINGER_SPREAD[fing]))
                ops[f"mixamorig:{side}Hand{fing}{j}"] = o
        c = want.get("Thumb")
        if c is not None:
            c *= SA.FIST[key]
            for j, base in B.THUMB_CURL.items():
                o = [(cax, base * c * 0.7)]
                if j == "1":
                    o.insert(0, (h["thumb_opp"], 34.0 * c))
                ops[f"mixamorig:{side}HandThumb{j}"] = o
        SA.apply_ops(ctx.sk, basis, ops)


def shaped(a, b, f0, f1, f2, f3):
    """A hand shape a eased in over frames f0..f1, held, eased back out over f2..f3 (None outside):
    each finger's curl from b (the hand as keyed, given) to a."""
    def shape(f):
        if f < f0 or f > f3:
            return None
        w = clamp01((f - f0) / max(1, f1 - f0)) if f < f1 else 1.0 - clamp01((f - f2) / max(1, f3 - f2)) \
            if f > f2 else 1.0
        w = w * w * (3 - 2 * w)
        return {k: b.get(k, 0.35) + (v - b.get(k, 0.35)) * w for k, v in a.items()}
    return shape


GUN = {"Index": 0.0, "Thumb": 0.0, "Middle": 1.25, "Ring": 1.25, "Pinky": 1.25}
THUMBS_UP = {"Thumb": 0.0, "Index": 1.15, "Middle": 1.2, "Ring": 1.2, "Pinky": 1.2}
OPEN = {"Index": 0.35, "Middle": 0.35, "Ring": 0.35, "Pinky": 0.35, "Thumb": 0.35}


def fingergun_keys(MV, REST):
    """The right hand comes up as a finger gun, pointed straight ahead with a wink; two shots, the
    muzzle kicking up each time; the fingertip brought up to the lips and blown on; back to rest."""
    lean = (0.0, 0.0, 0.004, -8.0, 0.0, 0.0)
    k = {
        "hips": [(0, REST["hips"]), (8, lean), (48, lean), (64, REST["hips"])],
        "spine": [(0, REST["spine"]), (8, (-2.0, -10.0, 2.0)), (14, (-4.0, -10.0, 2.0)), (17, (-1.0, -10.0, 2.0)),
                  (24, (-4.0, -10.0, 2.0)), (27, (-1.0, -10.0, 2.0)), (40, (0.0, -4.0, 0.0)), (64, REST["spine"])],
        "neck": [(0, REST["neck"]), (8, (-2.0, -4.0, 4.0)), (34, (-2.0, -4.0, 4.0)), (42, (-4.0, 0.0, 0.0)),
                 (64, REST["neck"])],
        "head": [(0, REST["head"]), (8, (-3.0, -6.0, 9.0)), (30, (-3.0, -6.0, 9.0)), (40, (2.0, -2.0, 4.0)),
                 (50, (-6.0, 0.0, 0.0)), (64, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (10, (0.0, 30.0, 66.0, 0.0, 0.0)), (50, (0.0, 30.0, 66.0, 0.0, 0.0)),
                  (64, REST["arm_l"])],
        "fist_r": [(0, 0.35), (64, 0.35)],
        "fist_l": [(0, 0.35), (10, 0.7), (50, 0.7), (64, 0.35)],
        "foot_l": MV.hold(REST["foot_l"], 0, 65),
        "foot_r": [(0, REST["foot_r"]), (6, (0.0, -0.02, 0.0, 0.0, 0.02)), (10, (-0.01, -0.05, 8.0, 0.0, 0.0)),
                   (50, (-0.01, -0.05, 8.0, 0.0, 0.0)), (56, (0.0, -0.02, 0.0, 0.0, 0.02)), (62, REST["foot_r"])],
    }
    W = MV.Keys(66, False, w=[(0, 0.0), (2, 0.0), (9, 1.0), (50, 1.0), (60, 0.0)],
                m=[(0, 0.0), (30, 0.0), (38, 1.0), (60, 1.0)])
    point = (0.02, -0.25, -0.01)
    mouth = (0.0, -0.105, -0.03)                  # in the head's frame: the fingertip at the lips
    up = (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)            # pointing up, the thumb to the face

    def extra(P, f):
        w = clamp01(W("w", f))
        if w <= 0.02:
            return
        kick = max(0.0, 1.0 - abs(f - 14) / 4.0) ** 2 + max(0.0, 1.0 - abs(f - 24) / 4.0) ** 2
        m = clamp01(W("m", f))
        lips = (grip(mouth, up), "head", (-0.8, 0.1, -0.6))
        if m >= 0.98:
            P["grip_r"], P["grip_frame_r"], P["pole_r"] = lips
        else:
            # (an index held straight out from this hand points 30 degrees above its knuckles' way, toward
            # its grip axis: the hand turned down that much points it level)
            P["grip_r"] = grip((point[0], point[1] + 0.02 * kick, point[2] + 0.03 * kick),
                               turn_up(THUMB_UP_FWD, -30.0 + 28.0 * kick))
            P["grip_frame_r"] = "shoulder_r"
            P["pole_r"] = (-0.7, 0.3, -0.6)
            if m > 0.02:
                # on the way up from where it pointed to the lips (see keyed_mix)
                P["_to_r"] = lips + (m,)
        P["_blend_r"] = w
    return k, extra


def ballet_keys(MV, REST):
    """A step into fourth, a plie, a rise onto the left toes with the right foot drawn up to the knee
    (passe), arms rounded over the head; two turns; down into fourth, the arms opened; a bow."""
    centre = (-0.068, 0.0, 0.0, 0.0, 0.0)                 # the left foot under the middle
    fourth = (0.03, 0.10, 28.0, 0.0, 0.0)                 # the right foot behind, turned out
    passe = (0.045, -0.015, 72.0, -35.0, 0.24)            # pointed, at the left knee
    first = (-42.0, 58.0, 62.0, 0.0, 4.0)                 # rounded in front, low
    fifth = (-24.0, 52.0, -40.0, 8.0, 0.0)                # rounded over the head
    second = (-14.0, 22.0, 16.0, 0.0, 0.0)                # open to the sides
    low = (-6.0, 22.0, 52.0, 0.0, 0.0)
    k = {
        "hips": [(0, REST["hips"]), (8, (0.0, 0.0, 0.035, 0.0, 0.0, 2.0)), (12, (0.0, 0.0, 0.05, 0.0, 0.0, 3.0)),
                 (17, (0.0, 0.0, -0.03, 0.0, 0.0, 0.0)), (63, (0.0, 0.0, -0.03, 0.0, 0.0, 0.0)),
                 (68, (0.0, 0.0, 0.04, 0.0, 0.0, 2.0)), (74, (0.0, 0.0, 0.01, 0.0, 0.0, 1.0)),
                 (86, (0.0, 0.02, 0.07, 0.0, 0.0, 10.0)), (94, (0.0, 0.02, 0.07, 0.0, 0.0, 10.0)),
                 (104, (0.0, 0.0, 0.01, 0.0, 0.0, 1.0)), (118, REST["hips"])],
        "spine": [(0, REST["spine"]), (12, (2.0, 0.0, 0.0)), (17, (-4.0, 0.0, 0.0)), (63, (-4.0, 0.0, 0.0)),
                  (74, (-2.0, 0.0, 0.0)), (86, (16.0, 0.0, 0.0)), (94, (16.0, 0.0, 0.0)), (106, (0.0, 0.0, 0.0)),
                  (118, REST["spine"])],
        "neck": [(0, REST["neck"]), (17, (-6.0, 0.0, 0.0)), (63, (-6.0, 0.0, 0.0)), (86, (10.0, 0.0, 0.0)),
                 (94, (10.0, 0.0, 0.0)), (118, REST["neck"])],
        "head": [(0, REST["head"]), (10, (-4.0, 6.0, 0.0)), (17, (-8.0, 0.0, 0.0)), (63, (-8.0, 0.0, 0.0)),
                 (74, (-6.0, -8.0, 4.0)), (86, (14.0, 0.0, 0.0)), (94, (14.0, 0.0, 0.0)), (118, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (10, first), (18, fifth), (62, fifth), (72, second), (86, low), (94, low),
                  (106, second), (118, REST["arm_l"])],
        "arm_r": [(0, REST["arm_r"]), (10, first), (18, fifth), (62, fifth), (72, second), (86, low), (94, low),
                  (106, second), (118, REST["arm_r"])],
        "wrist_l": [(0, (0.0, 0.0, 0.0)), (10, (10.0, -10.0, 0.0)), (72, (-12.0, 0.0, 0.0)), (118, (0.0, 0.0, 0.0))],
        "wrist_r": [(0, (0.0, 0.0, 0.0)), (10, (10.0, -10.0, 0.0)), (72, (-12.0, 0.0, 0.0)), (118, (0.0, 0.0, 0.0))],
        "fist_l": [(0, 0.35), (10, 0.18), (106, 0.18), (118, 0.35)],
        "fist_r": [(0, 0.35), (10, 0.18), (106, 0.18), (118, 0.35)],
        "foot_l": [(0, REST["foot_l"]), (4, (-0.03, 0.0, 0.0, 0.0, 0.025)), (8, centre), (13, centre),
                   (17, (-0.068, 0.0, 0.0, -48.0, 0.0)), (63, (-0.068, 0.0, 0.0, -48.0, 0.0)), (67, centre),
                   (104, centre), (110, (-0.03, 0.0, 0.0, 0.0, 0.025)), (116, REST["foot_l"])],
        "foot_r": [(0, REST["foot_r"]), (8, REST["foot_r"]), (11, fourth), (13, fourth), (18, passe), (62, passe),
                   (67, fourth), (78, fourth), (86, (0.04, 0.16, 20.0, -30.0, 0.0)), (94, (0.04, 0.16, 20.0, -30.0, 0.0)),
                   (104, fourth), (110, (0.0, 0.05, 6.0, 0.0, 0.025)), (116, REST["foot_r"])],
    }

    def extra(P, f):
        # two turns on the left toes, clockwise seen from above, easing in and out
        t = clamp01((f - 17) / (63.0 - 17.0))
        P["spin"] = -720.0 * (t * t * (3 - 2 * t))
    return k, extra


def dap_keys(MV, REST):
    """A dap with someone in front: the right hand swung in for a slap, a clasp and a shake, pulled
    back to a fist, a fist bump, and the hand flung open; a nod on the bump."""
    k = {
        "hips": [(0, REST["hips"]), (6, (0.0, 0.01, 0.0, 6.0, 0.0, -2.0)), (12, (0.0, -0.012, 0.008, -4.0, 0.0, 4.0)),
                 (24, (0.0, -0.008, 0.006, -3.0, 0.0, 3.0)), (31, (0.0, -0.014, 0.01, -4.0, 0.0, 5.0)),
                 (42, (0.0, 0.004, 0.004, 0.0, 0.0, 0.0)), (70, REST["hips"])],
        "spine": [(0, REST["spine"]), (6, (-2.0, 10.0, 0.0)), (12, (5.0, -8.0, 0.0)), (24, (3.0, -6.0, 0.0)),
                  (31, (7.0, -8.0, 0.0)), (40, (-3.0, 4.0, 0.0)), (70, REST["spine"])],
        "neck": [(0, REST["neck"]), (12, (2.0, -2.0, 0.0)), (70, REST["neck"])],
        "head": [(0, REST["head"]), (6, (-4.0, 6.0, 0.0)), (12, (0.0, -4.0, 0.0)), (28, (0.0, -4.0, 0.0)),
                 (31, (12.0, -4.0, 0.0)), (35, (-2.0, -2.0, 0.0)), (42, (-8.0, 6.0, 4.0)), (70, REST["head"])],
        "arm_r": [(0, REST["arm_r"]), (6, (16.0, 46.0, 34.0, 4.0, 0.0)), (54, (2.0, 30.0, 66.0, 0.0, 0.0)),
                  (70, REST["arm_r"])],
        "arm_l": [(0, REST["arm_l"]), (12, (-6.0, 26.0, 68.0, 0.0, 0.0)), (60, (-6.0, 26.0, 68.0, 0.0, 0.0)),
                  (70, REST["arm_l"])],
        "fist_r": [(0, 0.35), (8, 0.05), (13, 0.05), (17, 0.95), (24, 0.95), (28, 1.15), (36, 1.15), (40, 0.0),
                   (54, 0.1), (70, 0.35)],
        "fist_l": [(0, 0.35), (70, 0.35)],
        "foot_l": MV.hold(REST["foot_l"], 0, 71),
        "foot_r": [(0, REST["foot_r"]), (8, REST["foot_r"]), (11, (0.0, -0.03, 0.0, 0.0, 0.02)),
                   (14, (-0.005, -0.06, 4.0, 0.0, 0.0)), (50, (-0.005, -0.06, 4.0, 0.0, 0.0)),
                   (56, (0.0, -0.02, 0.0, 0.0, 0.02)), (62, REST["foot_r"])],
    }
    W = MV.Keys(72, False, w=[(0, 0.0), (6, 0.0), (11, 1.0), (40, 1.0), (52, 0.0)])
    path = [(11, (0.0, -0.24, -0.09)), (13, (0.05, -0.23, -0.10)), (17, (0.05, -0.22, -0.11)),
            (20, (0.05, -0.22, -0.095)), (23, (0.05, -0.22, -0.115)), (26, (0.02, -0.14, -0.06)),
            (30, (0.04, -0.26, -0.09)), (34, (0.04, -0.25, -0.09)), (40, (-0.05, -0.15, 0.02)),
            (52, (-0.05, -0.15, 0.0))]
    # (drawn up at full stretch, then brought within the arm's reach: about 0.21 units from the shoulder)
    path = [(f, (x, y * 0.84, z * 0.9)) for f, (x, y, z) in path]
    Kp = MV.Keys(72, False, p=path)

    def extra(P, f):
        w = clamp01(W("w", f))
        if w <= 0.02:
            return
        at = Kp("p", f)
        orient = THUMB_UP_FWD
        if f > 36:
            # flung open: the hand turns palm out as it goes
            t = clamp01((f - 36) / 6.0)
            orient = lerp(THUMB_UP_FWD, (0.6, 0.0, 0.8, -0.3, -0.5, 0.8), t)
        P["grip_r"] = grip(at, orient)
        P["grip_frame_r"] = "shoulder_r"
        P["pole_r"] = (-0.7, 0.5, -0.5)
        P["_blend_r"] = w
    return k, extra


def bruh_keys(MV, REST):
    """"Bruh." The right hand comes up over the face, the head drops into it and shakes slowly; the
    hand comes down and the face is left flat."""
    k = {
        "hips": [(0, REST["hips"]), (12, (0.0, 0.0, 0.012, 0.0, 0.0, 3.0)), (40, (0.0, 0.0, 0.012, 0.0, 0.0, 3.0)),
                 (58, REST["hips"])],
        "spine": [(0, REST["spine"]), (12, (9.0, 0.0, 0.0)), (40, (9.0, 0.0, 0.0)), (48, (2.0, 0.0, 0.0)),
                  (58, REST["spine"])],
        "neck": [(0, REST["neck"]), (12, (8.0, 0.0, 0.0)), (40, (8.0, 0.0, 0.0)), (50, (-2.0, 0.0, 0.0)),
                 (58, REST["neck"])],
        "head": [(0, REST["head"]), (12, (14.0, 0.0, 0.0)), (40, (14.0, 0.0, 0.0)), (48, (-4.0, 0.0, 3.0)),
                 (58, REST["head"])],
        "arm_l": [(0, REST["arm_l"]), (14, (-4.0, 18.0, 70.0, 0.0, 0.0)), (44, (-4.0, 18.0, 70.0, 0.0, 0.0)),
                  (58, REST["arm_l"])],
        "fist_r": [(0, 0.35), (8, 0.15), (44, 0.15), (58, 0.35)],
        "fist_l": [(0, 0.35), (58, 0.35)],
        "foot_l": MV.hold(REST["foot_l"], 0, 59),
        "foot_r": MV.hold(REST["foot_r"], 0, 59),
    }
    W = MV.Keys(60, False, w=[(0, 0.0), (2, 0.0), (11, 1.0), (40, 1.0), (51, 0.0)])
    palm = (-0.005, -0.10, 0.05, -1.0, 0.0, 0.15, 0.2, 0.0, 1.0)      # in the head's frame: over the eyes

    def extra(P, f):
        no = math.sin(two * (f - 14) / 11.0) * MV.bump(f, 13, 17, 34, 39)
        h = P["head"]
        P["head"] = (h[0], h[1] + 8.0 * no, h[2])
        w = clamp01(W("w", f))
        if w > 0.02:
            P["grip_r"] = palm
            P["grip_frame_r"] = "head"
            P["pole_r"] = (-0.7, 0.2, -0.6)
            P["_blend_r"] = w
    return k, extra


def tacobell_keys(MV, REST):
    """"Taco Bell!" A hop, a hand bell rung high overhead in the right hand, the left fist pumped; then
    two thumbs up held out in front."""
    ring = (-18.0, 34.0, -64.0, 12.0, 0.0)
    pump = (-14.0, 96.0, 70.0, 0.0, 0.0)
    k = {
        "hips": [(0, REST["hips"]), (3, (0.0, 0.0, 0.025, 0.0, 0.0, 4.0)), (6, (0.0, 0.0, -0.01, 0.0, 0.0, -2.0)),
                 (10, (0.0, 0.0, 0.004, 0.0, 0.0, 0.0)), (30, (0.0, 0.0, 0.004, 0.0, 0.0, 0.0)),
                 (36, (0.0, 0.0, 0.012, 0.0, 0.0, 4.0)), (48, (0.0, 0.0, 0.012, 0.0, 0.0, 4.0)), (58, REST["hips"])],
        "spine": [(0, REST["spine"]), (6, (-6.0, 0.0, -4.0)), (28, (-6.0, 0.0, -4.0)), (36, (6.0, 0.0, 0.0)),
                  (48, (6.0, 0.0, 0.0)), (58, REST["spine"])],
        "neck": [(0, REST["neck"]), (6, (-6.0, 0.0, 0.0)), (28, (-6.0, 0.0, 0.0)), (58, REST["neck"])],
        "head": [(0, REST["head"]), (6, (-10.0, -6.0, -4.0)), (28, (-8.0, -6.0, -6.0)), (36, (-2.0, 0.0, 4.0)),
                 (48, (-2.0, 0.0, 4.0)), (58, REST["head"])],
        "arm_r": [(0, REST["arm_r"]), (8, ring), (28, ring), (58, REST["arm_r"])],
        "arm_l": [(0, REST["arm_l"]), (8, pump), (12, (-20.0, 110.0, 70.0, 0.0, 0.0)), (16, pump),
                  (20, (-20.0, 110.0, 70.0, 0.0, 0.0)), (24, pump), (58, REST["arm_l"])],
        "fist_r": [(0, 0.35), (6, 0.95), (30, 0.95), (36, 1.0), (50, 1.0), (58, 0.35)],
        "fist_l": [(0, 0.35), (6, 1.05), (30, 1.05), (50, 1.0), (58, 0.35)],
        "foot_l": [(0, REST["foot_l"]), (2, REST["foot_l"]), (4, (0.0, 0.0, 0.0, -8.0, 0.025)),
                   (6, REST["foot_l"]), (59, REST["foot_l"])],
        "foot_r": [(0, REST["foot_r"]), (2, REST["foot_r"]), (4, (0.0, 0.0, 0.0, -8.0, 0.025)),
                   (6, REST["foot_r"]), (59, REST["foot_r"])],
    }
    W = MV.Keys(60, False, w=[(0, 0.0), (28, 0.0), (35, 1.0), (48, 1.0), (56, 0.0)])

    def extra(P, f):
        # the bell rung: the wrist flicked to and fro
        r = math.sin(two * (f - 8) / 5.0) * MV.bump(f, 7, 10, 25, 29)
        P["wrist_r"] = (34.0 * r, 0.0, 0.0)
        w = clamp01(W("w", f))
        if w > 0.02:
            bob = 0.012 * math.sin(two * (f - 36) / 8.0) * MV.bump(f, 35, 38, 44, 48)
            P["grip_r"] = grip((0.035, -0.19, -0.06 + bob), THUMB_UP_FWD)
            P["grip_frame_r"] = "shoulder_r"
            P["pole_r"] = (-0.7, 0.4, -0.6)
            P["_blend_r"] = w
            P["grip_l"] = grip((-0.035, -0.19, -0.06 + bob), THUMB_UP_FWD)
            P["grip_frame_l"] = "shoulder_l"
            P["pole_l"] = (0.7, 0.4, -0.6)
            P["_blend_l"] = w
    return k, extra


def sixseven_keys(MV, REST):
    """"Six seven!" Both forearms out, palms up, the hands weighed up and down in turn like a pair of
    scales, a shrug, the head swaying with them, a bounce in the knees."""
    k = {
        "foot_l": MV.hold(REST["foot_l"], 0, 65),
        "foot_r": MV.hold(REST["foot_r"], 0, 65),
        "fist_l": [(0, 0.35), (6, 0.12), (54, 0.12), (65, 0.35)],
        "fist_r": [(0, 0.35), (6, 0.12), (54, 0.12), (65, 0.35)],
    }
    W = MV.Keys(66, False, w=[(0, 0.0), (1, 0.0), (7, 1.0), (54, 1.0), (63, 0.0)])
    right = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0)       # palm up: the index outward, knuckles ahead
    left = (1.0, 0.0, 0.0, 0.0, -1.0, 0.0)

    def extra(P, f):
        on = MV.bump(f, 1, 7, 52, 62)
        s = math.sin(two * (f - 3) / 16.0)               # right up on "six", left on "seven", and on
        bounce = 0.5 - 0.5 * math.cos(two * (f - 3) / 8.0)
        P["hips"] = (0.0, 0.004, 0.012 * bounce * on, 0.0, 3.0 * s * on, 1.0 + 2.0 * on)
        P["spine"] = (0.5 + 3.0 * on, 0.0, -3.0 * s * on)
        P["neck"] = (-1.0, 0.0, -3.0 * s * on)
        P["head"] = (-1.5 - 3.0 * on, 5.0 * s * on, 9.0 * s * on)
        # a shrug on the first beats
        lift = 6.0 * MV.bump(f, 2, 6, 14, 20)
        for key in ("l", "r"):
            a = P.get(f"arm_{key}", REST[f"arm_{key}"])
            P[f"arm_{key}"] = (a[0], a[1], a[2], lift, a[4])
        w = clamp01(W("w", f))
        if w > 0.02:
            P["grip_r"] = grip((-0.01, -0.145, -0.15 + 0.04 * s), right)
            P["grip_frame_r"] = "shoulder_r"
            P["pole_r"] = (-0.6, 0.5, -0.6)
            P["_blend_r"] = w
            P["grip_l"] = grip((0.01, -0.145, -0.15 - 0.04 * s), left)
            P["grip_frame_l"] = "shoulder_l"
            P["pole_l"] = (0.6, 0.5, -0.6)
            P["_blend_l"] = w
    return {kk: v for kk, v in k.items()}, extra


def down_keys(REST, N, down, up):
    """Down onto the heels for something on the floor in front (from frame 0 to down), back up from
    up to the end: the right foot drawn back onto its toes, the body leant over the knees."""
    squat = dict(hips=(0.0, 0.05, 0.25, 0.0, 0.0, 30.0), spine=(26.0, 0.0, 0.0), neck=(-8.0, 0.0, 0.0),
                 head=(14.0, 0.0, 0.0), foot_l=(0.018, -0.05, 4.0, 0.0, 0.0),
                 foot_r=(-0.016, 0.11, 6.0, -48.0, 0.0), arm_l=(-36.0, 52.0, 62.0, 0.0, 6.0))
    end = N - 1
    k = {}
    for ch, v in squat.items():
        k[ch] = [(0, REST[ch]), (down, v), (up, v), (end, REST[ch])]
    k["fist_l"] = [(0, 0.35), (down, 0.3), (up, 0.3), (end, 0.35)]
    return k


def pet_keys(MV, REST):
    """Down on the heels; the right hand strokes a pet on the floor in front three times, palm down,
    from its head along its back; and up again."""
    N = 78
    k = down_keys(REST, N, 14, 62)
    k["fist_r"] = [(0, 0.35), (12, 0.08), (58, 0.08), (66, 0.35)]
    W = MV.Keys(N, False, w=[(0, 0.0), (11, 0.0), (18, 1.0), (57, 1.0), (63, 0.0)])
    palm_down = (1.0, 0.0, 0.0, 0.0, -1.0, -0.3)

    def extra(P, f):
        w = clamp01(W("w", f))
        if w <= 0.02:
            return
        # each stroke: down onto it at the head, along to the back, lifted, back to the head
        ph = ((f - 18) / 13.0) % 1.0 if 18 <= f < 57 else 0.0
        along = ph / 0.6 if ph < 0.6 else 1.0 - (ph - 0.6) / 0.4
        along = along * along * (3 - 2 * along)
        lifted = 0.0 if ph < 0.6 else math.sin(math.pi * (ph - 0.6) / 0.4)
        # (in the right shoulder's frame: from the pet's head, ahead, back along it toward the knees)
        at = (0.03, -0.165 + 0.07 * along, -0.17 + 0.012 * math.sin(math.pi * along) + 0.03 * lifted)
        P["grip_r"] = grip(at, palm_down)
        P["grip_frame_r"] = "shoulder_r"
        P["pole_r"] = (-0.6, 0.5, -0.4)
        P["_blend_r"] = w
    return k, extra


def feed_keys(MV, REST):
    """Down on the heels; the right hand held out low, palm up with a treat on it, bobbing a little
    as it is eaten; and up again."""
    N = 72
    k = down_keys(REST, N, 14, 56)
    k["fist_r"] = [(0, 0.35), (12, 0.3), (50, 0.3), (60, 0.35)]
    W = MV.Keys(N, False, w=[(0, 0.0), (10, 0.0), (18, 1.0), (50, 1.0), (57, 0.0)])
    palm_up = (-1.0, 0.0, 0.0, 0.0, -1.0, 0.2)

    def extra(P, f):
        w = clamp01(W("w", f))
        if w <= 0.02:
            return
        nib = 0.006 * math.sin(two * (f - 22) / 7.0) * MV.bump(f, 22, 25, 44, 48)
        P["grip_r"] = grip((0.02, -0.17, -0.15 + nib), palm_up)
        P["grip_frame_r"] = "shoulder_r"
        P["pole_r"] = (-0.6, 0.5, -0.5)
        P["_blend_r"] = w
    return k, extra


# Sitting at a casino table. The chair's seat is 0.52 m up (casino_room.py's armchair), the table's
# padded rail 0.83 m up; the game puts the sitter's feet (the model's origin) at the chair's SEAT_
# marker, the middle of its seat, and the rail's rounded top is 0.48 m ahead of that (the hands rest on
# its near side, 0.45 m ahead).
SEAT_HEIGHT = 0.52 / 1.70          # in the model's units (1.0: a 1.70 m woman)
SEAT_PELVIS = 0.06                 # the hips bone over the seat, sitting (0.10 m)
RAIL_HEIGHT = 0.83 / 1.70
TABLE_AHEAD = 0.45 / 1.70
SEAT_BACK = 0.02 / 1.70            # the hips bone behind the seat's middle


def sit_keys(MV, REST, ctx=None):
    """Sitting at a table: the hips down onto the chair's seat (as far as this body's hips stand over
    it), the feet flat on the floor ahead, the body leant a little toward the table and the forearms
    on its edge, palms down; breathing, and a look round the table now and then."""
    N = NEW_STATES["sit"][0]
    stand = ctx.ref.stand_z if ctx is not None else 0.56
    drop = stand - (SEAT_HEIGHT + SEAT_PELVIS)
    # the hips over the seat's middle (the model's origin), a little back toward the chair's back: standing
    # they are ahead of it (the idle's stance), so moved back by that much and more
    back = SEAT_BACK - (ctx.ref.hips_pos.y if ctx is not None else -0.14)
    end = N - 1
    k = {
        "foot_l": MV.hold((-0.01, -0.14, 6.0, 0.0, 0.0), 0, end),
        "foot_r": MV.hold((0.01, -0.13, 4.0, 0.0, 0.0), 0, end),
        "fist_l": MV.hold(0.15, 0, end),
        "fist_r": MV.hold(0.15, 0, end),
    }
    right = (1.0, 0.0, 0.0, 0.0, -1.0, -0.12)       # palm down, the fingers ahead, resting on the rail
    left = (-1.0, 0.0, 0.0, 0.0, -1.0, -0.12)
    hand_z = RAIL_HEIGHT + 0.012

    def extra(P, f):
        b = math.sin(two * f / N)                      # a breath a loop... and the look round, slower
        look = math.sin(two * f / N + 1.1)
        P["hips"] = (0.0, back, drop - 0.002 * b, 0.0, 0.0, 9.0)
        P["spine"] = (18.0 + 0.8 * b, 2.0 * look, 0.0)
        P["neck"] = (-2.0, 3.0 * look, 0.0)
        P["head"] = (5.0, 9.0 * look, 1.5 * look)
        # (the hands' frame stands under the hips: the rail is SEAT_BACK further from them)
        for key, x, orient, pole in (("r", -0.09, right, (-0.35, 0.6, -0.7)), ("l", 0.09, left, (0.35, 0.6, -0.7))):
            P[f"grip_{key}"] = grip((x, -(TABLE_AHEAD + SEAT_BACK), hand_z + 0.002 * b), orient)
            P[f"grip_frame_{key}"] = "body"
            P[f"pole_{key}"] = pole
            P[f"_blend_{key}"] = 1.0
    return k, extra


def wink(w):
    """The right eye shut alone (the face rig's blink is both)."""
    return ({"lid_up.R": -BLINK_UP, "lid_lo.R": BLINK_LO, "brow_in.R": (0.0, 0.0, -0.06), "cheek.R": (0.0, 0.0, 0.06),
             "lip_corner.R": (-0.06, 0.03, 0.08)}, w)


def face_fingergun(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (8, 0.55), (36, 0.55), (40, 0.2), (50, 0.2), (60, 0.5), (65, 0.15)])),
                wink(MV.ramp(i, [(0, 0.0), (8, 0.0), (11, 1.0), (19, 1.0), (22, 0.0)])),
                ("OO", MV.ramp(i, [(0, 0.0), (38, 0.0), (41, 0.9), (47, 0.9), (50, 0.0)]))]
    return face


def face_ballet(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (10, 0.45), (70, 0.45), (86, 0.7), (110, 0.4), (119, 0.1)])),
                ("Blink", MV.ramp(i, [(0, 0.0), (84, 0.0), (88, 0.6), (94, 0.6), (98, 0.0)]))]
    return face


def face_dap(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (8, 0.6), (36, 0.6), (40, 0.2), (71, 0.15)])),
                ("SmileOpen", MV.ramp(i, [(0, 0.0), (36, 0.0), (40, 0.9), (52, 0.9), (60, 0.0)])),
                ("Blink", MV.blink(i, (24,)))]
    return face


def face_bruh(MV):
    def face(f, N):
        i = f - 1
        return [("MBP", MV.ramp(i, [(0, 0.9), (2, 0.9), (4, 0.0), (44, 0.0), (50, 0.5), (59, 0.0)])),
                ("OH", MV.ramp(i, [(0, 0.0), (3, 0.0), (6, 0.6), (10, 0.4), (14, 0.0)])),
                ("AA", MV.ramp(i, [(0, 0.0), (7, 0.0), (10, 0.35), (14, 0.0)])),
                ("Angry", MV.ramp(i, [(0, 0.0), (6, 0.25), (52, 0.25), (59, 0.0)])),
                ("Sad", MV.ramp(i, [(0, 0.0), (10, 0.3), (52, 0.3), (59, 0.0)])),
                ("Blink", MV.ramp(i, [(0, 0.0), (10, 0.45), (46, 0.45), (49, 1.0), (52, 0.45), (59, 0.0)]))]
    return face


def face_tacobell(MV):
    def face(f, N):
        i = f - 1
        return [("SmileOpen", MV.ramp(i, [(0, 0.3), (20, 0.5), (24, 1.0), (50, 1.0), (59, 0.2)])),
                ("Surprise", MV.ramp(i, [(0, 0.0), (4, 0.35), (22, 0.35), (28, 0.0)])),
                ("AA", MV.ramp(i, [(0, 0.0), (1, 0.8), (4, 0.6), (6, 0.0)])),
                ("OH", MV.ramp(i, [(0, 0.0), (5, 0.0), (7, 0.8), (10, 0.0)])),
                ("MBP", MV.ramp(i, [(0, 0.0), (10, 0.0), (11, 1.0), (13, 0.0)])),
                ("EE", MV.ramp(i, [(0, 0.0), (13, 0.0), (15, 0.7), (19, 0.5), (22, 0.0)])),
                ("L", MV.ramp(i, [(0, 0.0), (18, 0.0), (20, 0.8), (24, 0.0)]))]
    return face


def face_sixseven(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (6, 0.35), (54, 0.35), (65, 0.1)])),
                ("EE", MV.ramp(i, [(0, 0.0), (1, 0.6), (3, 0.0), (6, 0.0), (8, 0.5), (10, 0.0),
                                   (14, 0.0), (16, 0.7), (18, 0.0), (21, 0.0), (23, 0.6), (26, 0.0)])),
                ("IH", MV.ramp(i, [(0, 0.0), (3, 0.7), (6, 0.0)])),
                ("FV", MV.ramp(i, [(0, 0.0), (18, 0.0), (19, 0.9), (21, 0.0)])),
                ("L", MV.ramp(i, [(0, 0.0), (25, 0.0), (27, 0.5), (30, 0.0)])),
                ("Blink", MV.blink(i, (44,)))]
    return face


def face_pet(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", MV.ramp(i, [(0, 0.1), (14, 0.8), (62, 0.8), (77, 0.15)])),
                ("Blink", MV.ramp(i, [(0, 0.0), (20, 0.0), (24, 0.35), (54, 0.35), (58, 0.0)]))]
    return face


def face_sit(MV):
    def face(f, N):
        i = f - 1
        return [("Smile", 0.18 + 0.05 * math.sin(two * i / N)), ("Blink", MV.blink(i % 60, (22,)))]
    return face


def face_feed(MV):
    def face(f, N):
        i = f - 1
        return [("SmileOpen", MV.ramp(i, [(0, 0.0), (14, 0.5), (24, 0.8), (50, 0.8), (71, 0.1)])),
                ("Blink", MV.blink(i, (36,)))]
    return face


# the new emotes' keys and faces, and the hands they shape (hand, shape(f))
NEW_KEYS = {"emote_wave": wave_keys, "emote_cheer": cheer_keys, "emote_dance": dance_keys,
            "emote_fingergun": fingergun_keys, "emote_ballet": ballet_keys, "emote_dap": dap_keys,
            "emote_bruh": bruh_keys, "emote_tacobell": tacobell_keys, "emote_sixseven": sixseven_keys,
            "emote_pet": pet_keys, "emote_feed": feed_keys, "sit": sit_keys}
NEW_FACES = {"emote_wave": face_wave, "emote_cheer": face_cheer, "emote_dance": face_dance,
             "emote_fingergun": face_fingergun, "emote_ballet": face_ballet, "emote_dap": face_dap,
             "emote_bruh": face_bruh, "emote_tacobell": face_tacobell, "emote_sixseven": face_sixseven,
             "emote_pet": face_pet, "emote_feed": face_feed, "sit": face_sit}
HAND_SHAPES = {
    "emote_fingergun": [("r", shaped(GUN, OPEN, 1, 8, 50, 58))],
    "emote_tacobell": [("r", shaped(THUMBS_UP, {"Index": 0.95, "Middle": 0.95, "Ring": 0.95, "Pinky": 0.95,
                                                "Thumb": 0.95}, 29, 34, 48, 55)),
                       ("l", shaped(THUMBS_UP, {"Index": 1.0, "Middle": 1.0, "Ring": 1.0, "Pinky": 1.0,
                                                "Thumb": 1.0}, 29, 34, 48, 55))],
}
# which use IK hands, mixed with their FK by a weight (the rest are FK alone)
BLENDED = {"emote_wave", "emote_fingergun", "emote_dap", "emote_bruh", "emote_tacobell", "emote_sixseven",
           "emote_pet", "emote_feed", "sit"}


def keyed_mix(MV, SA, ctx, name, keys, extra):
    """MV.keyed_blend, where extra may also set _to_<k> = (grip, frame, pole, t) while the hand is wholly
    on its IK mark: the hand on its way from its grip_<k> mark (t 0) to that one (t 1), given in another
    frame - the arm's turns mixed between the two."""
    N, loops = NEW_STATES[name]
    marks = {}

    def first(P, f):
        extra(P, f)
        for key in ("l", "r"):
            to = P.pop(f"_to_{key}", None)
            if to is not None and to[3] > 1e-3:
                marks.setdefault(f, {})[key] = to

    frames = MV.keyed_blend(ctx, name, MV.REST, keys, first)
    K = MV.Keys(N, loops, **keys)
    for f, ks in sorted(marks.items()):
        P = dict(MV.REST)
        P.update(MV.evaluate(K, f))
        extra(P, f)
        for key, to in ks.items():
            P[f"grip_{key}"], P[f"grip_frame_{key}"], P[f"pole_{key}"] = to[0], to[1], to[2]
        there = MV.pose_frame(ctx, P)[0]
        basis = dict(frames[f][0])
        for key, to in ks.items():
            side = "Left" if key == "l" else "Right"
            for part in ("Arm", "ForeArm", "Hand"):
                n = f"mixamorig:{side}{part}"
                qa, qb = basis[n].to_quaternion(), there[n].to_quaternion()
                basis[n] = SA.Skel.basis_matrix(qa.slerp(qb, MV.smooth(min(1.0, to[3]))))
        frames[f] = (basis, frames[f][1], frames[f][2])
    if marks:
        log(f"{name}: {len(marks)} frames mixed between two hand marks")
    return frames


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
    for name, face in NEW_FACES.items():
        MV.FACE[name] = face(MV)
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
            keys, extra = sit_keys(MV, MV.REST, ctx) if name == "sit" else NEW_KEYS[name](MV, MV.REST)
            if name in BLENDED:
                frames = keyed_mix(MV, SA, ctx, name, keys, extra)
            else:
                frames = MV.keyed(ctx, name, MV.REST, keys, extra)
            for key, shape in HAND_SHAPES.get(name, ()):
                fingers(SA, ctx, frames, key, shape)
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
