"""
Close-up conversation clips for the cutscenes of Larson's Game: two characters
talking, rendered waist-up and close enough to read their faces.

  clip      frames  what
  listen       90   attentive: breathing, two nods, a blink, a little smile
  talk        120   speaking: mouth shapes, the right hand open and beating
                    with the words, brows lifting on the stresses
  explain     120   both hands up shaping the idea, then palms down to settle
                    it; nods and mouth shapes
  laugh        60   an open smile, eyes narrowed, shoulders bouncing
  surprise     60   brows up, mouth open, a lean back, a hand to the chest

Every clip loops and starts (and ends) on the same quiet pose - arms down,
head turned to the partner, mouth closed - so a cutscene can cut from one to
another at a line's start without a jump. They are authored like the six
sprite states (masculine_model_sprite_actions.py), on the same rig: the legs
stand as in the idle, the upper body is forward kinematics, the face uses the
face rig's poses (feminine_model_face_rig.py), and the hair and the soft
tissue are re-baked with their springs. The actions are Sprite_Listen,
Sprite_Talk, ... and sprite_actions' CLIPS registers them, so the cloth bake
and the renderers handle a clip as they do a state.

Both characters turn their head a few degrees to their left, towards someone to
the right of the camera: rendered from the front-left three-quarter view
(side, se), the character on the left of a two-shot is drawn as rendered and
the one on the right mirrored, so they look at each other.

Every item of a slot that can show close up (CLOSEUP_SLOTS) is rendered for
the clips, a layer of its own like the game sprites and cut against the same
outfit, so a cutscene can dress its characters in anything - the player's own
character included - and recolour every layer. The cast (CAST) is the two
outfits the previews show: Ada and Bryn.
The close-up framing (CLOSEUP) is 0.62 m wide, aimed 1.60 m above his feet -
from the chest to just over the head - which makes a 128-pixel frame show a
face about 50 pixels tall instead of 12.

Usage (on the working file, in place; can be rerun):
  blender -b generic_masculine_model.blend --python masculine_model_conversation.py -- \\
      [out.blend] [clips=talk,listen] [preview=OUT_DIR] [cast=ada]
"""

import bpy
import math
import os
import sys
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import masculine_model_sprite_actions as SA     # noqa: E402

D = math.radians
two = 2 * math.pi

# metres: frame width, and how far above the feet the camera is aimed - 10 cm
# higher than hers (1.50), as his eyes are: his face is where hers is in the
# frame, at the same scale (so his head is a little bigger, as it is)
CLOSEUP = dict(frame=0.62, pivot=1.60, views=[("side", "se")])
# what can stand in front of a close-up's layer, where it differs from the
# game sprites' (masculine_model_sprites.HOLDOUT): the face's parts fill cut-outs
# in the body, so cut against the body alone the far eye - and the far brow -
# would show through the nose's; close up, those layers are cut against the
# nose too
CLOSEUP_HOLDOUT = {s: ["body", "nose"] for s in ("eyes", "eyebrows", "makeup")}

CAST = {
    "ada": {"body": "masculine", "shirt": "laced_dress", "necklace": "gold_pendant", "ears": "round",
            "earrings": "gold_hoops", "nose": "straight", "eyes": "hazel", "eyebrows": "arched",
            "makeup": "rose", "mouth": "full", "hair": "long_waves"},
    "bryn": {"body": "masculine", "shirt": "laced_shirt", "ears": "elven", "nose": "button",
             "eyes": "ice_blue", "eyebrows": "soft", "mouth": "wide", "hair": "side_part"},
}
# the slots that can show in the close-up frame: every item of these is rendered
# for the clips, as a layer of its own, so any character the player builds can
# stand in a cutscene (shoes, trousers, belts, scabbards and what the hands carry
# are below the frame or put away for a conversation)
CLOSEUP_SLOTS = ["body", "bra", "shirt", "chainmail", "chestplate", "necklace", "gloves", "wristwear",
                 "wristwear_left", "ears",
                 "earrings", "nose", "eyes", "eyebrows", "makeup", "mouth", "hair", "eyewear", "hat", "other"]
# the garments the clips' cloth bake needs: what shows, and what they collide with
CLOTH = ["Pants_ClothSim", "Shirt_ClothSim", "LacedShirt", "LacedDress", "Cape"]


def log(*a):
    print("[conversation]", *a, flush=True)


def closeup_items(items):
    """The slot/item keys of `items` (masculine_model_sprites.ITEMS) a close-up shows."""
    return [k for k in items if k.split("/")[0] in CLOSEUP_SLOTS]


def cast_items():
    """slot/item keys the cast wears, each once."""
    out = []
    for outfit in CAST.values():
        for slot, item in outfit.items():
            k = f"{slot}/{item}"
            if k not in out:
                out.append(k)
    return out


def wearer(key):
    """The cast member's outfit an item is cut against (the first who wears it)."""
    slot, item = key.split("/")
    for outfit in CAST.values():
        if outfit.get(slot) == item:
            return outfit
    return None


# ================================================================== motion
def periodic(keys, N):
    """A looping curve through (frame, value) keys, frames 0..N-1."""
    return lambda f: SA.interp_keys(keys, f, periodic=N)


def bump(f, at, width):
    """A smooth 0..1..0 bump centred on frame `at`."""
    x = (f - at) / width
    return math.exp(-x * x * 2.5)


# the quiet pose every clip starts and ends on
REST = dict(phi=4.0, elbow=16.0, adduct=74.0, lift=0.0, fwd=0.0, fist=0.35, pro=0.0, flex=0.0, dev=0.0)
LOOK = dict(neck=2.0, head=4.0, spine=1.0)        # yaw towards the partner (to her left), degrees


def arm(**kw):
    a = dict(REST)
    a.update(kw)
    return a


def blend_arm(a, b, t):
    return {k: a[k] + (b[k] - a[k]) * t for k in a}


def clip_pose(name, f, N):
    """Upper-body parameters of frame f (0-based) of a clip: hips, spine, neck and
    head (degrees) and both arms (arm_ops' parameters plus the hand's own turns)."""
    ph = f / N
    breath = math.sin(two * ph * (2 if N >= 120 else 1) - 0.6)
    p = dict(hx=0.006 * math.sin(two * ph), hz=0.0012 * breath, hyaw=1.2 * math.sin(two * ph + 0.9),
             hroll=-1.4 * math.sin(two * ph), hpitch=1.0,
             sp=0.5 - 0.6 * breath, sy=LOOK["spine"], sr=0.0,
             np_=-1.0, ny=LOOK["neck"], nr=0.0, hp=-1.5, hy=LOOK["head"], hr=1.0 * math.sin(two * ph + 1.1),
             r=arm(), l=arm(phi=3.0, elbow=14.0))
    if name == "listen":
        nod = bump(f, 26, 5) * 6.0 + bump(f, 62, 6) * 4.5
        p["hp"] += nod
        p["np_"] += nod * 0.3
        p["hr"] += 3.0 * math.sin(two * ph - 0.4)
    elif name == "talk":
        # the right hand comes up open, beats on the stresses, and goes down again
        up = SA.smooth((f - 6) / 14) * (1 - SA.smooth((f - 98) / 16))
        beats = bump(f, 30, 4) + bump(f, 52, 4) * 0.8 + bump(f, 78, 5)
        gest = arm(phi=-18.0 - 4.0 * beats, elbow=80.0 + 10.0 * beats, adduct=80.0, fist=0.15,
                   pro=75.0, flex=-5.0, lift=1.0 + 2.0 * beats)
        p["r"] = blend_arm(arm(), gest, up)
        p["hp"] += 2.5 * beats - 1.0 * up
        p["hy"] += -3.0 * math.sin(two * ph * 2) * up
        p["sy"] += 2.0 * up
    elif name == "explain":
        up = SA.smooth((f - 6) / 14) * (1 - SA.smooth((f - 100) / 14))
        # hands apart and together (shaping it), then palms down (settling it)
        shape = 0.5 + 0.5 * math.sin(two * (f - 20) / 30) if f < 70 else 0.5
        down = SA.smooth((f - 64) / 10)
        for key, sgn in (("r", 1.0), ("l", 1.0)):
            g = arm(phi=-20.0 - 4.0 * down, elbow=82.0 + 4.0 * down, adduct=77.0 - 7.0 * shape,
                    fist=0.14, pro=100.0 - 140.0 * down, flex=-5.0, lift=1.5)
            p[key] = blend_arm(arm() if key == "r" else arm(phi=3.0, elbow=14.0), g, up)
        p["hp"] += 3.0 * bump(f, 40, 5) + 4.0 * bump(f, 76, 5)
        p["sp"] += 2.0 * up
    elif name == "laugh":
        k = SA.smooth(f / 8) * (1 - SA.smooth((f - 50) / 9))
        bounce = abs(math.sin(two * f / 15))
        p["hp"] += -6.0 * k + 2.5 * bounce * k
        p["sp"] += -2.0 * k + 1.5 * bounce * k
        p["r"] = blend_arm(arm(), arm(lift=3.0 * bounce, elbow=22.0), k)
        p["l"] = blend_arm(arm(phi=3.0, elbow=14.0), arm(phi=3.0, elbow=20.0, lift=3.0 * bounce), k)
        p["hr"] += 4.0 * k
    elif name == "surprise":
        k = SA.smooth((f - 1) / 6) * (1 - SA.smooth((f - 48) / 10))
        p["sp"] += -4.0 * k
        p["hp"] += -5.0 * k
        p["r"] = blend_arm(arm(), arm(phi=-38.0, elbow=128.0, adduct=64.0, fist=0.25, pro=20.0,
                                      flex=10.0, lift=2.0), k)
    return p


def author_clip(sk, ref, hands, feet, name):
    N = SA.STATE[name]["frames"]
    frames = []
    for f in range(N):
        p = clip_pose(name, f, N)
        basis = {}
        pos = Vector((ref.hips_pos.x + p["hx"], ref.hips_pos.y + 0.004, ref.stand_z - 0.002 + p["hz"]))
        SA.hips_basis(sk, ref, basis, pos, yaw=p["hyaw"], roll=p["hroll"], pitch=p["hpitch"])
        sp, sy, sr = p["sp"], p["sy"], p["sr"]
        ops = SA.spine_ops(pitch=(0.3 * sp, 0.35 * sp, 0.35 * sp),
                           yaw=(-p["hyaw"] * 0.3 + 0.2 * sy, -p["hyaw"] * 0.3 + 0.3 * sy, 0.5 * sy),
                           roll=(-p["hroll"] * 0.45 + 0.3 * sr, -p["hroll"] * 0.35 + 0.3 * sr, 0.4 * sr),
                           neck=(p["np_"], p["ny"], 0.0), head=(p["hp"], p["hy"], p["hr"]))
        for key, side, sgn in SA.SIDES:
            a = p[key]
            h = {k: dict(v) for k, v in hands.items()}
            h[key]["pronate"] += a["pro"] * (1 if key == "r" else -1)
            h[key]["flex"] += a["flex"]
            h[key]["deviate"] += a["dev"]
            ops.update(SA.arm_ops(sk, h, key, a["phi"], a["elbow"], a["adduct"], a["fist"],
                                  lift=a["lift"], fwd=a["fwd"]))
        SA.apply_ops(sk, basis, ops)
        pose = sk.fk(basis)
        over = {}
        for key, side, sgn in SA.SIDES:
            x, dy, psi = SA.IDLE_FEET[key]
            L = ref.leg[key]
            G = Vector((ref.centre.x + x, L["ball"].y + dy, 0.0))
            fp = feet[key].place(G, sgn * psi, 0.0)
            pole = SA.rot('Z', sgn * (psi + 6.0)) @ SA.FWD
            over[key] = SA.solve_leg(sk, ref, pose, basis, key, fp, pole)
        frames.append((basis, {}, over))
    return frames


# ================================================================== face
# mouth shapes for speech, (frame, shape, weight), and frames of stress
SPEECH = {
    "talk": [(0, "MBP", 0.0), (8, "MBP", 0.0), (11, "EE", 0.7), (14, "AA", 0.9), (18, "IH", 0.5),
             (21, "OH", 0.8), (25, "MBP", 1.0), (29, "AA", 1.0), (33, "EE", 0.8), (36, "L", 0.7),
             (40, "OO", 0.7), (44, "IH", 0.6), (48, "AA", 0.9), (52, "EE", 0.9), (55, "FV", 0.6),
             (59, "OH", 0.9), (63, "MBP", 0.0), (70, "MBP", 0.0), (73, "AA", 0.8), (77, "EE", 1.0),
             (81, "IH", 0.6), (85, "OO", 0.8), (89, "AA", 0.9), (93, "MBP", 1.0), (97, "EE", 0.7),
             (101, "OH", 0.7), (106, "MBP", 0.0), (119, "MBP", 0.0)],
    "explain": [(0, "MBP", 0.0), (9, "MBP", 0.0), (12, "OH", 0.8), (16, "EE", 0.8), (20, "AA", 1.0),
                (24, "IH", 0.6), (28, "MBP", 1.0), (31, "OO", 0.8), (35, "AA", 0.9), (39, "L", 0.8),
                (43, "EE", 0.9), (47, "FV", 0.6), (51, "AA", 1.0), (55, "IH", 0.6), (59, "MBP", 0.0),
                (66, "MBP", 0.0), (69, "EE", 0.8), (73, "AA", 1.0), (77, "OH", 0.9), (81, "MBP", 1.0),
                (85, "AA", 0.8), (89, "EE", 0.9), (93, "IH", 0.6), (97, "OO", 0.7), (102, "MBP", 0.0),
                (119, "MBP", 0.0)],
}
STRESS = {"talk": (30, 52, 78), "explain": (20, 40, 76)}
BLINKS = {"listen": (44,), "talk": (66, 110), "explain": (62, 112), "laugh": (), "surprise": (40,)}


def face_parts(name, f, N):
    """The face's expression blend at frame f (0-based)."""
    parts = []
    blink = max([bump(f, b, 1.4) for b in BLINKS[name]] + [0.0])
    if name == "listen":
        nod = bump(f, 26, 5) + bump(f, 62, 6)
        parts += [("Smile", 0.3 + 0.15 * nod),
                  ({"brow_in.L": (0, 0, 0.12), "brow_mid.L": (0, 0, 0.14), "brow_out.L": (0, 0, 0.06)}, nod)]
    elif name in SPEECH:
        seq = SPEECH[name]
        fs = [s[0] for s in seq]
        i = int(np.searchsorted(fs, f, side="right") - 1)
        _f0, shape, w = seq[max(i, 0)]
        # ease each shape in over its first two frames from the previous one
        prev = seq[max(i - 1, 0)]
        t = min(1.0, (f - _f0 + 1) / 2.0)
        parts += [("Smile", 0.22), (prev[1], prev[2] * (1 - t)), (shape, w * t)]
        lift = sum(bump(f, s, 3) for s in STRESS[name])
        parts.append(({"brow_in.L": (0, 0, 0.30), "brow_mid.L": (0, 0, 0.34), "brow_out.L": (0, 0, 0.2)},
                      min(1.0, lift)))
    elif name == "laugh":
        k = SA.smooth(f / 6) * (1 - SA.smooth((f - 50) / 9))
        ha = abs(math.sin(two * f / 15))
        parts += [("Smile", 0.3 * (1 - k)), ("SmileOpen", k), ("AA", 0.35 * ha * k), ("Blink", 0.35 * k)]
    elif name == "surprise":
        k = SA.smooth((f - 1) / 5) * (1 - SA.smooth((f - 48) / 10))
        parts += [("Smile", 0.2 * (1 - k)), ("Surprise", k), ("OH", 0.5 * k)]
    if blink > 0.01:
        parts.append(("Blink", blink))
    return parts


def face_keys(arm, act, name, N):
    from masculine_model_rig import FR
    arm.animation_data.action = act
    for f in range(N):
        FR.apply_pose(arm, FR.blend(face_parts(name, f, N)))
        FR.key_pose(arm, f + 1)
    for fc in SA.B.iter_fcurves(act):
        if '"' in fc.data_path and not fc.data_path.split('"')[1].startswith(SA.BODY_PREFIX):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
            fc.update()


# ================================================================== preview
def show_outfit(S, keys):
    """Render the items `keys` together and nothing else (the collections they
    need switched on, as masculine_model_sprites.setup_visibility does for one)."""
    show = set()
    want = set()
    for k in keys:
        show |= set(S.objects_of(k))
        want |= set(S.ITEMS[k].get("collections", []))
    vl = bpy.context.view_layer
    for grp in ("Hairstyles", "HairColors"):
        lc = S.lc_find(vl.layer_collection, grp)
        for ch in (lc.children if lc else []):
            if ch.name.startswith(("Hair_", "HairColor_")):
                ch.exclude = ch.name not in want
    for grp in ("Eyes", "Mouths", "Noses", "Ears", "Eyebrows", "Wardrobe"):
        lc = S.lc_find(vl.layer_collection, grp)
        if lc is not None:
            lc.exclude = False
            for ch in lc.children:
                ch.exclude = False
    mk = S.lc_find(vl.layer_collection, "Makeup")
    if mk is not None:
        mk.exclude = not any(c.startswith("Makeup_") for c in want)
        for ch in mk.children:
            ch.exclude = ch.name not in want
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'CURVES', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME'}:
            ob.hide_render = ob not in show
            ob.is_holdout = False
            ob.hide_viewport = False if ob.name.startswith("HairRig_") else ob not in show


def preview(out_dir, clips, who, step):
    """A contact sheet per clip of the cast member `who`: every `step`-th frame
    from the close-up three-quarter view, quick Cycles renders (no cloth: the
    garments follow their skinning)."""
    import masculine_model_sprites as S
    from PIL import Image
    sc = bpy.context.scene
    keys = [f"{s}/{i}" for s, i in CAST[who].items()]
    show_outfit(S, keys)
    S.render_setup(sc, 8, 4)
    sc.render.use_border = False
    sc.render.film_transparent = False
    S.FRAME_WORLD = CLOSEUP["frame"] / SA.METRES_PER_UNIT
    S.PIVOT_Z = CLOSEUP["pivot"] / SA.METRES_PER_UNIT
    rig = S.Rig(sc)
    rig.view(*CLOSEUP["views"][0])
    sc.render.resolution_x = sc.render.resolution_y = 256
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    os.makedirs(out_dir, exist_ok=True)
    for name in clips:
        S.set_state(name)
        N = SA.STATE[name]["frames"]
        tiles = []
        for f in range(1, N + 1, step):
            sc.frame_set(f)
            p = os.path.join(out_dir, f"_{name}_{f}.png")
            sc.render.filepath = p
            bpy.ops.render.render(write_still=True)
            tiles.append(Image.open(p).convert("RGB"))
        cols = min(len(tiles), 8)
        W = Image.new("RGB", (256 * cols, 256 * ((len(tiles) + cols - 1) // cols)))
        for i, t in enumerate(tiles):
            W.paste(t, ((i % cols) * 256, (i // cols) * 256))
        W.save(os.path.join(out_dir, f"{who}_{name}.png"))
        log(f"preview {who} {name}: {len(tiles)} frames")


# ================================================================== main
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    opts = dict(a.split("=", 1) for a in argv if "=" in a)
    out = next((a for a in argv if a.endswith(".blend")), None)
    clips = opts["clips"].split(",") if "clips" in opts else [c[0] for c in SA.CLIPS]
    sc = bpy.context.scene
    sc.render.fps = SA.FPS
    arm = bpy.data.objects[SA.ARM_NAME]
    mesh = bpy.data.objects[SA.MESH_NAME]
    for t in arm.animation_data.nla_tracks:
        t.mute = True
    if not opts.get("author", "1") == "0":
        hidden = [ob for ob in bpy.data.objects if ob is not arm and not ob.hide_viewport]
        for ob in hidden:
            ob.hide_viewport = True
        sk = SA.Skel(arm)
        ref = SA.REF = SA.Reference(sk, mesh)
        sk._ref_pose = ref.pose
        hands = SA.HANDS = SA.solve_hand_frames(sk, ref, SA.hand_setup(sk))
        feet = {k: SA.Foot(ref, k) for k, _, _ in SA.SIDES}
        specs = SA.spring_specs(arm)
        for name in clips:
            N = SA.STATE[name]["frames"]
            frames = author_clip(sk, ref, hands, feet, name)
            overs = [max(o.values()) for _, _, o in frames if o]
            log(f"{name}: worst out-of-reach {max(overs) * 1000:.1f} mm")
            act = SA.write_keys(arm, sk, frames, f"Sprite_{name.capitalize()}")
            face_keys(arm, act, name, N)
            if opts.get("springs", "1") != "0":
                SA.bake_springs(arm, specs, sc, act, N, True)
            SA.close_loop(act, N)
        for ob in hidden:
            ob.hide_viewport = False
        arm.animation_data.action = None
        for t in arm.animation_data.nla_tracks:
            t.mute = t.name != SA.NLA_TRACK
    if "preview" in opts:
        preview(os.path.abspath(opts["preview"]), clips, opts.get("cast", "ada"), int(opts.get("step", 10)))
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
