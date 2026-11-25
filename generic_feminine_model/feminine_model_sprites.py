"""
Render the feminine model's wardrobe as sprite sheets for Larson's Game.

The contract is Larsons-Game/assets/sprites/README.md. In short:

  assets/sprites/<slot>/<item>/<state>_<elevation>_<direction>.png
  512 x 512 frames, 30 fps, left to right then top to bottom
  orthographic camera, 2.4 m frame, aimed 0.9 m above the feet
  elevations side (0), middle (45), top (90); directions s se e ne n nw w sw

Every item is its own layer, rendered with the objects of the layers it can be
hidden behind set to HOLDOUT (transparent in the picture, but still casting
their shadows), so the game only has to draw the layers in slot order:

  body -> underwear -> bra -> shoes -> pants -> chainmail_legs -> leg_plating ->
  shirt -> chainmail -> chestplate -> belt -> necklace -> gloves -> wristwear ->
  wristwear_left -> sheath -> ears -> earrings -> nose -> eyes -> eyebrows ->
  makeup -> mouth -> hair -> hat -> other -> carry_left -> carry_right

with one exception, the cape ('other'). It is cut against the body alone, never
against the reference hair or hat (which left a hole at its top under any
other hair). The game draws it under everything when she faces the camera (s,
se and sw, from the side or at 45 degrees: it hangs behind her), and otherwise
over the clothes but under the hair, the hat and the carried items (long hair
falls over it, short hair does not reach it). Nothing is cut against the
cape, so nothing has a hole where it would be.

Scale: the model is 1.0 unit tall and is a 1.70 m woman in the game, so the
render frame is 2.4 / 1.70 units wide and aimed 0.9 / 1.70 units up.

Lighting is fixed to the camera, so all eight directions are lit alike: from
the side and at 45 degrees a key from the upper left, a fill from the right and
a rim from behind; from straight above a key down the view axis with four equal
rims on the diagonals. That top rig looks the same after a quarter turn, so a
birds-eye view of a direction is exactly the 's' (or 'se') picture turned by a
multiple of 90 degrees: only those two are rendered from above, the other six
are rotated copies.

Each frame is rendered only inside the box the item covers in that view (plus
a margin), which is what makes a nose or an earring cheap; everything outside
is transparent anyway.

Usage:
  blender -b generic_feminine_model.blend --factory-startup \
      --python feminine_model_sprites.py -- OUT_DIR [items=body,sword] \
      [states=walk] [views=side:s,middle:e] [samples=16] [threads=2] [sheets_only]
  ... -- OUT_DIR icon [icons=sword,wand]          the weapons' items/<id>/icon.png
  ... -- OUT_DIR wearable_icons [icons=belt,iron_helmet]   the wearables' (WEARABLE_ICONS)

OUT_DIR is the game's assets/sprites folder; frames are kept under
OUT_DIR/../_frames (delete it afterwards) so an interrupted run resumes.
"""

import bpy
import math
import os
import sys
import time
import numpy as np
from mathutils import Vector, Matrix, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feminine_model_sprite_actions as SA     # noqa: E402

H = SA.METRES_PER_UNIT
FRAME_WORLD = 2.4 / H                          # the frame is 2.4 m wide
PIVOT_Z = 0.9 / H                              # aimed 0.9 m above the feet
RES = 512
ELEVATIONS = {"side": 0.0, "middle": 45.0, "top": 90.0}
DIRECTIONS = {"s": 0, "se": 45, "e": 90, "ne": 135, "n": 180, "nw": -135, "w": -90, "sw": -45}
# birds-eye: rendered, and the rotations (quarter turns anticlockwise) that give the rest
TOP_FROM = {"s": ("s", 0), "e": ("s", 1), "n": ("s", 2), "w": ("s", 3),
            "se": ("se", 0), "ne": ("se", 1), "nw": ("se", 2), "sw": ("se", 3)}
ARM_NAME = SA.ARM_NAME
BODY = SA.MESH_NAME
MARGIN_PX = 8

# ------------------------------------------------------------------ the items
FACE = ["Body_Caps"]
HAIR_STYLES = [("long_waves", "A_LongWaves", "LongWaves"), ("bob", "B_Bob", "Bob"),
               ("ponytail", "C_Ponytail", "Ponytail"), ("pixie", "D_Pixie", "Pixie"),
               ("braids", "E_Braids", "Braids"), ("curls", "F_Curls", "Curls"),
               ("crew_cut", "G_CrewCut", "CrewCut"), ("side_part", "H_SidePart", "SidePart"),
               ("undercut", "I_Undercut", "Undercut"), ("beanie_long", "J_BeanieLong", "BeanieLong"),
               ("beanie_short", "K_BeanieShort", "BeanieShort")]
HAIR_TIES = {"Ponytail": ["HairTie_Ponytail"],
             "Braids": ["HairTie_Braid.L", "HairTie_BraidTop.L", "HairTie_Braid.R", "HairTie_BraidTop.R"]}
ITEMS = {
    # slot/item: objects shown; collections to switch on (hair style and colour);
    # holdouts: another item of a slot to cut this one against than the slot's first
    "body/feminine": dict(objects=[BODY, "Body_Caps"]),
    "underwear/cotton_briefs": dict(objects=["Briefs"]),
    "bra/leather_bralette": dict(objects=["Bralette"]),
    "shoes/leather_ankle_boots": dict(objects=["AnkleBoots"]),
    "pants/denim_jeans": dict(objects=["Pants_ClothSim"]),
    "shirt/plaid_flannel": dict(objects=["Shirt_ClothSim"]),
    "shirt/laced_shirt": dict(objects=["LacedShirt", "LacedShirt_Lace"]),
    "shirt/laced_dress": dict(objects=["LacedDress", "LacedDress_Lace"]),
    "belt/leather_belt": dict(objects=["LeatherBelt"]),
    "necklace/gold_pendant": dict(objects=["GoldNecklace"]),
    "gloves/black_leather": dict(objects=["Gloves"]),
    "wristwear/gold_bangle": dict(objects=["GoldBangle"]),
    "wristwear_left/gold_bangle": dict(objects=["GoldBangle_L"]),
    "sheath/sword_left_hip": dict(objects=["Scabbard_LeftHip"]),
    "sheath/sword_right_hip": dict(objects=["Scabbard_RightHip"]),
    "ears/round": dict(objects=["Ears_Round"]),
    "ears/pointed": dict(objects=["Ears_Pointed"]),
    "ears/elven": dict(objects=["Ears_Elven"]),
    "earrings/gold_hoops": dict(objects=["GoldHoops"]),
    "nose/straight": dict(objects=["Nose_Straight"]),
    "nose/button": dict(objects=["Nose_Button"]),
    "nose/aquiline": dict(objects=["Nose_Aquiline"]),
    "eyes/hazel": dict(objects=["Eye_Hazel.L", "Eye_Hazel.R"]),
    "eyes/ice_blue": dict(objects=["Eye_IceBlue.L", "Eye_IceBlue.R"]),
    "eyes/amber_slit": dict(objects=["Eye_AmberSlit.L", "Eye_AmberSlit.R"]),
    "eyebrows/arched": dict(objects=["Brows_Arched"]),
    "eyebrows/soft": dict(objects=["Brows_Soft"]),
    "eyebrows/thin": dict(objects=["Brows_Thin"]),
    "makeup/noir": dict(objects=["Makeup_Noir"], collections=["Makeup_A_Noir"]),
    "makeup/rose": dict(objects=["Makeup_Rose"], collections=["Makeup_B_Rose"]),
    "makeup/plum": dict(objects=["Makeup_Plum"], collections=["Makeup_C_Plum"]),
    "mouth/full": dict(objects=["Mouth_Full", "Teeth_Upper_Full", "Teeth_Lower_Full", "Tongue_Full"]),
    "mouth/wide": dict(objects=["Mouth_Wide", "Teeth_Upper_Wide", "Teeth_Lower_Wide", "Tongue_Wide"]),
    "mouth/heart": dict(objects=["Mouth_Heart", "Teeth_Upper_Heart", "Teeth_Lower_Heart", "Tongue_Heart"]),
}
for _item, _coll, _name in HAIR_STYLES:
    ITEMS[f"hair/{_item}"] = dict(
        objects=[f"Hair_{_name}", f"HairBase_{_name}", f"HairCap_{_name}"] + HAIR_TIES.get(_name, []),
        collections=[f"Hair_{_coll}", "HairColor_01_Brown"])
ITEMS.update({
    "hat/straw_sun_hat": dict(objects=["SunHat"]),
    "hat/beanie": dict(objects=["Beanie"], holdouts={"hair": "hair/beanie_long"}),
    "other/wool_mantle": dict(objects=["Cape"]),
    "carry_left/round_shield": dict(objects=["RoundShield"]),
    "carry_left/sword": dict(objects=["Sword_L"]),
    "carry_right/sword": dict(objects=["Sword"]),
    "carry_right/round_shield": dict(objects=["RoundShield_R"]),
    # the stances' weapons (feminine_model_weapons.py), drawn only in their
    # stances' states (feminine_model_states.renders)
    "carry_right/battle_axe": dict(objects=["BattleAxe"]),
    "carry_left/longbow": dict(objects=["Longbow", "BowString", "Arrow"]),
    "carry_right/crossbow": dict(objects=["Crossbow", "Bolt"]),
    # the crystal staff (feminine_model_staff.py), drawn only in its stance's states
    "carry_right/crystal_staff": dict(objects=["CrystalStaff"]),
    # the one-handed weapons (feminine_model_one_handed.py), likewise
    "carry_right/wand": dict(objects=["Wand"]),
    "carry_right/mace": dict(objects=["Mace"]),
    "carry_right/dagger": dict(objects=["Dagger"]),
    # the shields (feminine_model_shields.py): eleven more held where the round
    # shield is, drawn in its states
    "carry_left/buckler": dict(objects=["Buckler"]),
    "carry_left/wicker_shield": dict(objects=["WickerShield"]),
    "carry_left/targe": dict(objects=["Targe"]),
    "carry_left/heater_shield": dict(objects=["HeaterShield"]),
    "carry_left/kite_shield": dict(objects=["KiteShield"]),
    "carry_left/spiked_shield": dict(objects=["SpikedShield"]),
    "carry_left/tower_shield": dict(objects=["TowerShield"]),
    "carry_left/gear_shield": dict(objects=["GearShield"]),
    "carry_left/lantern_shield": dict(objects=["LanternShield"]),
    "carry_left/crystal_aegis": dict(objects=["CrystalAegis"]),
    "carry_left/mirror_shield": dict(objects=["MirrorShield"]),
    # the armour (feminine_model_armor.py): two slots of mail, two of plate, and
    # gauntlets and helmets in the gloves' and the hats' slots
    "chainmail/chainmail_shirt": dict(objects=["ChainmailShirt"]),
    "chainmail_legs/chainmail_pants": dict(objects=["ChainmailPants"]),
    "chestplate/iron_chestplate": dict(objects=["IronChestplate"]),
    "chestplate/steel_chestplate": dict(objects=["SteelChestplate"]),
    "leg_plating/iron_leg_plating": dict(objects=["IronLegPlating"]),
    "leg_plating/steel_leg_plating": dict(objects=["SteelLegPlating"]),
    "gloves/iron_gauntlets": dict(objects=["IronGauntlets"]),
    "gloves/steel_gauntlets": dict(objects=["SteelGauntlets"]),
    "hat/iron_helmet": dict(objects=["IronHelmet"]),
    "hat/steel_helmet": dict(objects=["SteelHelmet"]),
})
OUTFITS = {
    # the outfits (feminine_model_outfits.py): more clothes, jewellery and armour,
    # and the eyewear - a slot of its own, over the face and under the hat
    "hat/great_helm": dict(objects=["GreatHelm"]),
    "hat/kettle_hat": dict(objects=["KettleHat"]),
    "hat/horned_helm": dict(objects=["HornedHelm", "HornedHelm_Horns"]),
    "hat/chain_coif": dict(objects=["ChainCoif"]),
    "hat/leather_cap": dict(objects=["LeatherCap"]),
    "hat/wizard_hat": dict(objects=["WizardHat"]),
    "hat/top_hat": dict(objects=["TopHat"]),
    "hat/tricorn": dict(objects=["Tricorn"]),
    "hat/hood": dict(objects=["Hood"]),
    "hat/crown": dict(objects=["Crown"]),
    "hat/circlet": dict(objects=["Circlet"]),
    "hat/flower_crown": dict(objects=["FlowerCrown"]),
    "eyewear/brass_goggles": dict(objects=["BrassGoggles"]),
    "eyewear/eyepatch": dict(objects=["Eyepatch"]),
    "eyewear/masquerade_mask": dict(objects=["MasqueradeMask"]),
    "eyewear/monocle": dict(objects=["Monocle"]),
    "necklace/gorget": dict(objects=["Gorget"]),
    "necklace/amulet": dict(objects=["Amulet"]),
    "necklace/choker": dict(objects=["Choker"]),
    "necklace/scarf": dict(objects=["Scarf"]),
    "earrings/gem_studs": dict(objects=["GemStuds"]),
    "earrings/drop_earrings": dict(objects=["DropEarrings"]),
    "shirt/gambeson": dict(objects=["Gambeson"]),
    "shirt/waistcoat": dict(objects=["Waistcoat"]),
    "shirt/robe": dict(objects=["Robe"]),
    "shirt/frock_coat": dict(objects=["FrockCoat"]),
    "pants/breeches": dict(objects=["Breeches"]),
    "pants/pleated_skirt": dict(objects=["PleatedSkirt"]),
    "shoes/riding_boots": dict(objects=["RidingBoots"]),
    "shoes/sandals": dict(objects=["Sandals", "Sandals_Sole"]),
    "shoes/sabatons": dict(objects=["Sabatons"]),
    "gloves/fingerless_gloves": dict(objects=["FingerlessGloves"]),
    "wristwear/leather_bracers": dict(objects=["LeatherBracer"]),
    "wristwear_left/leather_bracers": dict(objects=["LeatherBracer_L"]),
    "wristwear/gear_cuff": dict(objects=["GearCuff"]),
    "wristwear_left/gear_cuff": dict(objects=["GearCuff_L"]),
    "belt/corset": dict(objects=["Corset"]),
    "belt/sash": dict(objects=["Sash"]),
    "belt/pouch_belt": dict(objects=["PouchBelt", "PouchBelt_Pouches"]),
    "chainmail/scale_mail": dict(objects=["ScaleMail"]),
    "chestplate/leather_jerkin": dict(objects=["LeatherJerkin"]),
    "leg_plating/leather_greaves": dict(objects=["LeatherGreaves"]),
    "other/backpack": dict(objects=["Backpack"]),
    "other/clockwork_wings": dict(objects=["ClockworkWings"]),
}
ITEMS.update(OUTFITS)
SLOTS = ["body", "underwear", "bra", "shoes", "pants", "chainmail_legs", "leg_plating", "shirt",
         "chainmail", "chestplate", "belt", "necklace", "gloves", "wristwear", "wristwear_left", "sheath", "ears", "earrings", "nose", "eyes", "eyebrows",
         "makeup", "mouth", "hair", "eyewear", "hat", "other", "carry_left", "carry_right"]
# the outfit the holdouts are cut against: the first item of every slot above
REFERENCE = {}
for key in ITEMS:
    REFERENCE.setdefault(key.split("/")[0], key)

# which earlier layers can stand in front of a layer (the body always can):
# garments are held out by the body only (so a shirt swapped for another does
# not leave holes in the layers above it); what hangs or is carried outside
# the clothes is held out by everything worn under it
FACE_SLOTS = ["ears", "earrings", "nose", "eyes", "eyebrows", "makeup", "mouth"]
WORN = ["body", "underwear", "bra", "shoes", "pants", "shirt", "belt", "necklace", "gloves",
        "wristwear", "wristwear_left"]
HOLDOUT = {
    "body": [],
    "underwear": ["body"], "bra": ["body"], "shoes": ["body"], "pants": ["body", "shoes"],
    "chainmail_legs": ["body", "shoes"], "leg_plating": ["body", "shoes"],
    "shirt": ["body", "pants"], "chainmail": ["body"], "chestplate": ["body"], "belt": ["body"], "necklace": ["body", "bra", "shirt"],
    "gloves": ["body"], "wristwear": ["body", "gloves"], "wristwear_left": ["body", "gloves"],
    "sheath": WORN,
    "ears": ["body"], "earrings": ["body", "ears"], "nose": ["body"], "eyes": ["body"],
    "eyebrows": ["body"], "makeup": ["body"], "mouth": ["body"],
    "hair": ["body", "bra", "shirt", "necklace", "gloves", "wristwear", "wristwear_left"] + FACE_SLOTS,
    "eyewear": ["body"] + FACE_SLOTS,
    "hat": ["body", "hair"] + FACE_SLOTS,
    "other": ["body"],
    "carry_left": WORN + ["sheath", "hair", "hat"] + FACE_SLOTS,
    "carry_right": WORN + ["sheath", "hair", "hat", "carry_left"] + FACE_SLOTS,
}
# per item: the garments that are not cut against a slot's first item; the
# stances' weapons not against the other hand's (the shield), which is empty
# while they are held
HOLDOUT_ITEM = {"shirt/laced_dress": ["body"], "shirt/laced_shirt": ["body"],
                "carry_right/battle_axe": HOLDOUT["carry_left"], "carry_right/crossbow": HOLDOUT["carry_left"],
                "carry_right/crystal_staff": HOLDOUT["carry_left"], "carry_right/wand": HOLDOUT["carry_left"],
                "carry_right/mace": HOLDOUT["carry_left"], "carry_right/dagger": HOLDOUT["carry_left"],
                # a helmet is not cut against the hair: long hair stands out
                # through it, and the game draws the helmet over the hair
                "hat/iron_helmet": ["body"] + FACE_SLOTS, "hat/steel_helmet": ["body"] + FACE_SLOTS}
# ... and so are the outfits' hats; their coats and robes are garments like
# the laced dress, and the gorget, the amulet and the scarf are worn over
# the shirt (cut against the body alone) - as is the gold pendant: cut
# against the flannel shirt, which covers it, it came out empty
HOLDOUT_ITEM.update({k: ["body"] + FACE_SLOTS for k in ITEMS if k.startswith("hat/")
                     and k not in ("hat/straw_sun_hat", "hat/beanie")})
HOLDOUT_ITEM.update({k: ["body"] for k in ("shirt/gambeson", "shirt/waistcoat", "shirt/robe",
                                         "shirt/frock_coat", "necklace/gorget", "necklace/choker",
                                         "necklace/amulet", "necklace/scarf", "necklace/gold_pendant")})
# the one-handed weapons held with a shield (the sword stance's states:
# feminine_model_states.renders) are cut against it as the sword is - rendered with
# SHIELD_HAND=1 set, and only in those states
if os.environ.get("SHIELD_HAND"):
    for _k in ("carry_right/wand", "carry_right/mace", "carry_right/dagger"):
        HOLDOUT_ITEM.pop(_k, None)
# the caps that close the face's cuts must not hide the parts that fill them
NOT_HOLDOUT_FOR = {"Body_Caps": set(FACE_SLOTS) - {"earrings"}}
CLOTH = {"Pants_ClothSim", "Shirt_ClothSim", "LacedShirt", "LacedDress", "Cape"}
# the saddled horse she rides (feminine_model_ride.py), held out in front of every item
MOUNT = "Horse_Mount"

# frames per row of a sheet: a full grid, never an empty cell
COLS = {60: 10, 28: 7, 30: 6, 20: 5, 16: 4, 27: 9, 18: 6, 24: 6}


def log(*a):
    print("[sprites]", *a, flush=True)


# ================================================================== the scene
def objects_of(key):
    return [bpy.data.objects[n] for n in ITEMS[key]["objects"] if n in bpy.data.objects]


def lc_find(lc, name):
    if lc.name == name:
        return lc
    for c in lc.children:
        r = lc_find(c, name)
        if r:
            return r
    return None


def holdout_items(key):
    """The items (one per slot) that can stand in front of `key`."""
    slot = key.split("/")[0]
    over = ITEMS[key].get("holdouts", {})
    return [over.get(s, REFERENCE[s]) for s in HOLDOUT_ITEM.get(key, HOLDOUT[slot])]


def setup_visibility(key):
    """The item's objects render; the holdouts render as holdout; everything
    else is out of the render (and, where it can be, out of evaluation)."""
    slot = key.split("/")[0]
    show = set(objects_of(key))
    hold = set()
    for ref in holdout_items(key):
        for ob in objects_of(ref):
            if slot in NOT_HOLDOUT_FOR.get(ob.name, ()):
                continue
            hold.add(ob)
    vl = bpy.context.view_layer
    # collections the item needs switched on (hair styles and colours are
    # collections whose checkboxes drive the shading)
    want_coll = set(ITEMS[key].get("collections", []))
    for ref in holdout_items(key):
        want_coll |= set(ITEMS[ref].get("collections", []))
    for grp in ("Hairstyles", "HairColors"):
        lc = lc_find(vl.layer_collection, grp)
        if lc is None:
            continue
        for ch in lc.children:
            if ch.name.startswith(("Hair_", "HairColor_")):
                ch.exclude = ch.name not in want_coll
    # variant collections (eyes, mouths, noses, ears, brows, makeup): all on,
    # visibility is per object below; makeup stays off (it is not a slot)
    for grp in ("Eyes", "Mouths", "Noses", "Ears", "Eyebrows", "Wardrobe"):
        lc = lc_find(vl.layer_collection, grp)
        if lc is not None:
            lc.exclude = False
            for ch in lc.children:
                ch.exclude = False
    mk = lc_find(vl.layer_collection, "Makeup")
    if mk is not None:
        # makeup is a slot of its own now: only its item's collection is on
        # (the collections also drive the mouths' lipstick, which stays off)
        mk.exclude = not any(c.startswith("Makeup_") for c in want_coll)
        for ch in mk.children:
            ch.exclude = ch.name not in want_coll
    # the horse a rider sits (feminine_model_ride.py) stands in front of everything she
    # wears; set_state shows it only in the states played on it
    mount = bpy.data.objects.get(MOUNT)
    if mount is not None:
        hold.add(mount)
    needed = show | hold
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'CURVES', 'CURVE', 'SURFACE', 'META', 'FONT', 'VOLUME'}:
            on = ob in needed
            ob.hide_render = not on
            ob.is_holdout = ob in hold and ob not in show
            # hidden rig meshes that drive the hair strands must still evaluate
            if ob.name.startswith("HairRig_"):
                ob.hide_viewport = False
            else:
                ob.hide_viewport = not on
    # the skin a garment covers is not held out against it
    # (feminine_model_cover.py: a Mask modifier Cover_<object> per garment)
    body = bpy.data.objects.get(BODY)
    if body is not None:
        cut = {f"Cover_{ob.name}" for ob in show} if body in hold and body not in show else set()
        for m in body.modifiers:
            if m.name.startswith("Cover_"):
                m.show_render = m.show_viewport = m.name in cut
    return show, hold


def set_cloth_state(state):
    """Point every cloth garment at its cache for `state` - adding the cache
    (and its guard) where a garment has none, as one rebuilt by the wardrobe
    script and not yet saved by a bake would otherwise render unsimulated."""
    import feminine_model_cloth_bake as CB
    for name in CLOTH:
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        path = f"//cloth_cache/{name}_{state}.pc2"
        m = ob.modifiers.get("Cloth_Cache")
        if m is not None:
            m.filepath = path
        elif os.path.exists(bpy.path.abspath(path)):
            CB.set_cache(ob, path)


def set_state(state):
    arm = bpy.data.objects[ARM_NAME]
    ad = arm.animation_data
    for t in ad.nla_tracks:
        t.mute = True
    ad.action = bpy.data.actions[f"Sprite_{state.capitalize()}"]
    set_cloth_state(state)
    set_mount(state)


def set_mount(state):
    """The horse (MOUNT) in the picture only in the states played on it."""
    ob = bpy.data.objects.get(MOUNT)
    if ob is not None:
        on = state in SA.ST.MOUNTED
        ob.hide_render = not on
        ob.hide_viewport = not on


# ------------------------------------------------------------------ camera rig
class Rig:
    """An empty at the pivot carrying the camera and three suns, so turning it
    turns the lighting with the view."""

    def __init__(self, sc):
        self.sc = sc
        for ob in list(bpy.data.objects):
            if ob.name.startswith("Sprite") and ob.type in {'EMPTY', 'CAMERA', 'LIGHT'}:
                bpy.data.objects.remove(ob, do_unlink=True)
        # the scene's own lights are for the look-dev camera, not for sprites
        for ob in bpy.data.objects:
            if ob.type == 'LIGHT':
                ob.hide_render = True
        # the character's axis: where the hips stand (x, y) on the ground
        self.pivot = Vector((0.0, -0.1347, PIVOT_Z))
        self.root = bpy.data.objects.new("SpriteRig", None)
        sc.collection.objects.link(self.root)
        cd = bpy.data.cameras.new("SpriteCam")
        cd.type = 'ORTHO'
        cd.ortho_scale = FRAME_WORLD
        cd.clip_start = 0.01
        cd.clip_end = 20.0
        self.cam = bpy.data.objects.new("SpriteCam", cd)
        sc.collection.objects.link(self.cam)
        self.cam.parent = self.root
        self.cam.location = (0.0, -5.0, 0.0)
        self.cam.rotation_euler = (math.radians(90), 0.0, 0.0)
        sc.camera = self.cam
        self.lights = []
        self.top_lights = []
        # camera-relative directions, in the rig's frame before it turns: the
        # camera sits at -Y looking along +Y, screen right is +X, up is +Z
        sided = (("SpriteKey", (-0.55, -0.65, 0.55), 3.4, 3.0, True),
                 ("SpriteFill", (0.75, -0.55, 0.05), 0.85, 10.0, False),
                 ("SpriteRim", (0.35, 0.85, 0.45), 2.6, 3.0, True))
        # from above the camera is at +Z (after the rig's -90 degree tilt the
        # rig's -Y points up): key straight down the view, rims on the diagonals
        top = [("SpriteTopKey", (0.0, -1.0, 0.0), 3.0, 3.0, True)]
        for i, (sx, sz) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            top.append((f"SpriteTopRim{i}", (0.55 * sx, -0.62, 0.55 * sz), 0.75, 6.0, False))
        for group, specs in ((self.lights, sided), (self.top_lights, top)):
          for name, frm, energy, angle, shadow in specs:
            ld = bpy.data.lights.new(name, 'SUN')
            ld.energy = energy
            ld.angle = math.radians(angle)
            ld.use_shadow = shadow
            lo = bpy.data.objects.new(name, ld)
            sc.collection.objects.link(lo)
            lo.parent = self.root
            d = Vector(frm).normalized()
            lo.location = d * 3.0
            lo.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
            group.append(lo)
        w = bpy.data.worlds.get("SpriteWorld") or bpy.data.worlds.new("SpriteWorld")
        w.use_nodes = True
        nt = w.node_tree
        bg = nt.nodes.get("Background")
        if bg is None:
            bg = nt.nodes.new("ShaderNodeBackground")
            out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
            nt.links.new(bg.outputs[0], out.inputs[0])
        bg.inputs["Color"].default_value = (0.50, 0.53, 0.60, 1.0)
        bg.inputs["Strength"].default_value = 0.55
        sc.world = w

    def view(self, elev, direction):
        top = elev == "top"
        for lo in self.lights:
            lo.hide_render = top
        for lo in self.top_lights:
            lo.hide_render = not top
        e = math.radians(ELEVATIONS[elev])
        a = -math.radians(DIRECTIONS[direction])          # the camera goes the other way round
        self.root.matrix_world = (Matrix.Translation(self.pivot) @
                                  Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-e, 4, 'X'))

    def project(self, P):
        """World points (n, 3) -> pixel coords (x right, y down) in the frame."""
        bpy.context.view_layer.update()
        M = np.array(self.cam.matrix_world.inverted())
        C = P @ M[:3, :3].T + M[:3, 3]
        half = FRAME_WORLD / 2
        px = (C[:, 0] / half * 0.5 + 0.5) * RES
        py = (0.5 - C[:, 1] / half * 0.5) * RES
        return px, py


# ------------------------------------------------------------------ render setup
def render_setup(sc, samples, threads):
    r = sc.render
    r.engine = 'CYCLES'
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.film_transparent = True
    r.use_persistent_data = True
    r.use_border = True
    r.use_crop_to_border = False
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGBA'
    r.image_settings.color_depth = '8'
    r.image_settings.compression = 15
    r.use_stamp = False
    r.threads_mode = 'FIXED'
    r.threads = threads
    c = sc.cycles
    c.device = 'CPU'
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.03
    c.adaptive_min_samples = max(4, samples // 4)
    c.use_denoising = True
    c.denoiser = 'OPENIMAGEDENOISE'
    c.denoising_prefilter = 'FAST'
    c.denoising_quality = 'BALANCED'
    c.max_bounces = 6
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 4
    c.transparent_max_bounces = 16
    c.volume_bounces = 0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 8.0
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.look = 'AgX - Medium High Contrast'
    sc.view_settings.exposure = 0.0
    sc.render.fps = SA.FPS
    if "Ground" in bpy.data.objects:
        bpy.data.objects["Ground"].hide_render = True


# ------------------------------------------------------------------ extents
def world_points(obs):
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for ob in obs:
        ev = ob.evaluated_get(dg)
        M = np.array(ob.matrix_world)
        if ob.type == 'MESH':
            me = ev.to_mesh()
            n = len(me.vertices)
            if n:
                co = np.empty(n * 3, dtype=np.float32)
                me.vertices.foreach_get("co", co)
                pts.append(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3])
            ev.to_mesh_clear()
        else:
            co = np.array([tuple(v) for v in ev.bound_box])
            pts.append(co @ M[:3, :3].T + M[:3, 3])
    return np.vstack(pts) if pts else np.zeros((0, 3))


def border_for(rig, P):
    if len(P) == 0:
        return None, 0
    px, py = rig.project(P)
    x0, x1 = px.min() - MARGIN_PX, px.max() + MARGIN_PX
    y0, y1 = py.min() - MARGIN_PX, py.max() + MARGIN_PX
    over = max(0.0, -px.min(), px.max() - RES, -py.min(), py.max() - RES)
    x0, x1 = max(0.0, x0), min(RES, x1)
    y0, y1 = max(0.0, y0), min(RES, y1)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None, over
    # Blender's border runs bottom-up
    return (x0 / RES, x1 / RES, 1 - y1 / RES, 1 - y0 / RES), over


# ================================================================== frames
def frame_dir(root, key, state, elev, direction):
    return os.path.join(root, key, state, f"{elev}_{direction}")


def render_item(key, states, views, frames_root, samples, threads):
    sc = bpy.context.scene
    render_setup(sc, samples, threads)
    rig = Rig(sc)
    show, hold = setup_visibility(key)
    log(f"{key}: showing {sorted(o.name for o in show)}; holdout {sorted(o.name for o in hold)}")
    empty = None
    for state in states:
        set_state(state)
        N = SA.STATE[state]["frames"]
        t0 = time.time()
        n_done = 0
        worst = 0.0
        for f in range(1, N + 1):
            todo = []
            for elev, direction in views:
                d = frame_dir(frames_root, key, state, elev, direction)
                p = os.path.join(d, f"{f:04d}.png")
                if not os.path.exists(p):
                    todo.append((elev, direction, d, p))
            if not todo:
                continue
            sc.frame_set(f)
            P = world_points(show)
            for elev, direction, d, p in todo:
                os.makedirs(d, exist_ok=True)
                rig.view(elev, direction)
                border, over = border_for(rig, P)
                worst = max(worst, over)
                if border is None:
                    write_empty(p)
                    continue
                r = sc.render
                r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = border
                r.filepath = p
                bpy.ops.render.render(write_still=True)
                n_done += 1
        dt = time.time() - t0
        log(f"{key} {state}: {n_done} renders in {dt:.0f} s"
            + (f" ({dt / n_done:.2f} s each)" if n_done else "")
            + (f"; CLIPPED by up to {worst:.0f} px" if worst > 0.5 else ""))


def write_empty(path):
    from PIL import Image
    Image.new("RGBA", (RES, RES), (0, 0, 0, 0)).save(path)


# ================================================================== sheets
def clean(im):
    """Straight-alpha RGBA: zero the colour under full transparency (it is
    noise the PNG would have to store), and mark a frame that came out
    completely empty with one near-invisible pixel so the game's sheet slicer
    never drops it as a trailing empty grid cell."""
    a = np.array(im.convert("RGBA"))
    a[a[..., 3] == 0] = 0
    if not a[..., 3].any():
        a[0, 0] = (0, 0, 0, 1)
    return a


def assemble(key, states, frames_root, out_root):
    from PIL import Image
    slot, item = key.split("/")
    out_dir = os.path.join(out_root, slot, item)
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for state in states:
        N = SA.STATE[state]["frames"]
        cols = SA.ST.sheet_columns(N)
        rows = int(math.ceil(N / cols))
        for elev in ELEVATIONS:
            for direction in DIRECTIONS:
                if elev == "top":
                    src_dir, quarter = TOP_FROM[direction]
                else:
                    src_dir, quarter = direction, 0
                d = frame_dir(frames_root, key, state, elev, src_dir)
                frames = []
                ok = True
                for f in range(1, N + 1):
                    p = os.path.join(d, f"{f:04d}.png")
                    if not os.path.exists(p):
                        ok = False
                        break
                    a = clean(Image.open(p))
                    if quarter:
                        a = np.ascontiguousarray(np.rot90(a, quarter))
                    frames.append(a)
                if not ok:
                    continue
                sheet = np.zeros((rows * RES, cols * RES, 4), dtype=np.uint8)
                for i, a in enumerate(frames):
                    r, c = divmod(i, cols)
                    sheet[r * RES:(r + 1) * RES, c * RES:(c + 1) * RES] = a
                path = os.path.join(out_dir, f"{state}_{elev}_{direction}.png")
                Image.fromarray(sheet, "RGBA").save(path, optimize=True)
                total += 1
    log(f"{key}: {total} sheets written to {out_dir}")
    return total


# ================================================================== icon
# the pickups' world sprites: item -> (objects, metres across the picture - the
# game's ItemDef.worldSize -, whether the end up and to the right is the one
# nearer the centre of the vertices rather than the far one: the crossbow's
# bow, not its butt)
ICONS = {"sword": (["Sword"], 1.0, False), "battle_axe": (["BattleAxe"], 1.1, False),
         "longbow": (["Longbow", "BowString"], 1.3, False), "crossbow": (["Crossbow", "Bolt"], 1.0, True),
         "crystal_staff": (["CrystalStaff"], 1.5, True), "wand": (["Wand"], 0.4, False),
         "mace": (["Mace"], 0.75, False), "dagger": (["Dagger"], 0.5, False)}


def render_icon(out_root, samples, threads, item="sword"):
    """items/<item>/icon.png: the item lying in the world, seen flat, its long
    axis up and to the right (the sword's tip, the axe's head), in a frame its
    world size across and lit by the same rig as the sprites."""
    from PIL import Image
    names, world, near_end = ICONS[item]
    sc = bpy.context.scene
    render_setup(sc, samples, threads)
    sc.render.use_border = False
    for ob in bpy.data.objects:
        if ob.type in {'MESH', 'CURVES'}:
            ob.hide_render = True
            ob.is_holdout = False
    srcs = [bpy.data.objects[n] for n in names]
    src = srcs[0]
    P = np.array([tuple(v.co) for v in src.data.vertices])
    c = P.mean(axis=0)
    _u, _s, vt = np.linalg.svd(P - c, full_matrices=False)
    blade, edge, flat = (Vector(v) for v in vt)          # longest, widest, thinnest
    # the blade runs from the hilt to the tip, and the tip is the end further
    # from the centre of the vertices (the hilt is short and dense)
    ends = (P - c) @ vt[0]
    if (abs(ends.max()) < abs(ends.min())) != near_end:
        blade = -blade
    # centre the picture on the sword's extent, not its (hilt-heavy) vertex mean
    Q = (P - c) @ vt.T
    c = c + ((Q.min(axis=0) + Q.max(axis=0)) / 2) @ vt
    src_frame = Matrix((blade, edge, blade.cross(edge))).transposed()
    diag = Vector((1, 1, 0)).normalized()
    dst_frame = Matrix((diag, Vector((-1, 1, 0)).normalized(), Vector((0, 0, 1)))).transposed()
    R = (dst_frame @ src_frame.transposed()).to_4x4()
    icons = []
    for ob in srcs:
        icon = bpy.data.objects.new("_Icon_" + ob.name, ob.data)
        sc.collection.objects.link(icon)
        # the mesh is in armature units (100 to a world unit), like every rigged piece
        icon.matrix_world = R @ Matrix.Scale(0.01, 4) @ Matrix.Translation(-Vector(tuple(c)))
        icon.hide_render = False
        icons.append(icon)
    rig = Rig(sc)
    rig.pivot = Vector((0.0, 0.0, 0.0))
    rig.view("top", "s")
    rig.cam.data.ortho_scale = world / H
    out = os.path.join(out_root, "items", item)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "icon.png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    Image.fromarray(clean(Image.open(path)), "RGBA").save(path, optimize=True)
    for icon in icons:
        bpy.data.objects.remove(icon, do_unlink=True)
    log("icon written", path)


# Larson's Game's wearables (world/Wearables.java) with a piece of their own:
# item id -> the sprite item whose objects are drawn, and whether the icon is
# greyed to silver (the silver pieces are the gold ones, recoloured in the game)
WEARABLE_ICONS = {
    "underwear": "underwear/cotton_briefs", "bra": "bra/leather_bralette", "shoes": "shoes/leather_ankle_boots",
    "pants": "pants/denim_jeans", "baggy_shirt": "shirt/plaid_flannel", "straw_sun_hat": "hat/straw_sun_hat",
    "beanie": "hat/beanie", "belt": "belt/leather_belt", "gloves": "gloves/black_leather",
    "sheath": "sheath/sword_left_hip", "laced_shirt": "shirt/laced_shirt", "wool_mantle": "other/wool_mantle",
    "laced_dress": "shirt/laced_dress", "gold_wrist_band": "wristwear/gold_bangle",
    "gold_necklace": "necklace/gold_pendant", "gold_hoops": "earrings/gold_hoops",
    "silver_wrist_band": "wristwear/gold_bangle", "silver_necklace": "necklace/gold_pendant",
    "silver_hoops": "earrings/gold_hoops", "chainmail_shirt": "chainmail/chainmail_shirt",
    "chainmail_pants": "chainmail_legs/chainmail_pants",
}
WEARABLE_ICONS.update({f"hair_{k.split('/')[1]}": k for k in ITEMS if k.startswith("hair/")})
WEARABLE_ICONS.update({f"{m}_{p}": f"{slot}/{m}_{p}" for m in ("iron", "steel")
                       for p, slot in (("chestplate", "chestplate"), ("leg_plating", "leg_plating"),
                                       ("gauntlets", "gloves"), ("helmet", "hat"))})
# the outfits' pieces: item id = the sprite item's name (a wrist pair is one item)
WEARABLE_ICONS.update({k.split("/")[1]: k for k in OUTFITS if not k.startswith("wristwear_left/")})


def render_wearable_icon(out_root, samples, threads, item):
    """items/<item>/icon.png for a wearable: the piece alone as she wears it
    in the first frame of idle, from the front right and a little above,
    filling the frame, lit by the sprites' rig (the face's parts, the dyes and
    the lipstick have none: the game draws them a bundle in their rarity's
    colour)."""
    from PIL import Image
    key = WEARABLE_ICONS[item]
    sc = bpy.context.scene
    render_setup(sc, samples, threads)
    sc.render.use_border = False
    set_state("idle")
    sc.frame_set(1)
    show, hold = setup_visibility(key)        # (switches the hair's collections on)
    for ob in hold - show:
        ob.hide_render, ob.is_holdout = True, False
    obs = sorted(show, key=lambda o: o.name)
    rig = Rig(sc)
    rig.view("side", "se")
    P = world_points(obs)
    rig.pivot = Vector(tuple((P.min(axis=0) + P.max(axis=0)) / 2))
    a, e = -math.radians(DIRECTIONS["se"]), math.radians(20.0)
    rig.root.matrix_world = (Matrix.Translation(rig.pivot) @ Matrix.Rotation(a, 4, 'Z') @
                             Matrix.Rotation(-e, 4, 'X'))
    bpy.context.view_layer.update()
    M = np.array(rig.cam.matrix_world.inverted())
    C = P @ M[:3, :3].T + M[:3, 3]
    lo, hi = C.min(axis=0), C.max(axis=0)
    right, up = rig.cam.matrix_world.col[0].xyz, rig.cam.matrix_world.col[1].xyz
    rig.pivot += right * float((lo[0] + hi[0]) / 2) + up * float((lo[1] + hi[1]) / 2)
    rig.root.matrix_world = (Matrix.Translation(rig.pivot) @ Matrix.Rotation(a, 4, 'Z') @
                             Matrix.Rotation(-e, 4, 'X'))
    rig.cam.data.ortho_scale = float(max(hi[0] - lo[0], hi[1] - lo[1])) * 1.12
    out = os.path.join(out_root, "items", item)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "icon.png")
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    a_ = clean(Image.open(path))
    if item.startswith("silver_"):
        rgb = a_[..., :3].astype(float)
        lum = np.clip((rgb @ np.array([0.30, 0.59, 0.11])) * 1.15 + 14, 0, 255)
        a_[..., :3] = np.clip(lum[..., None] * np.array([0.97, 0.99, 1.03]), 0, 255).astype(np.uint8)
        a_[a_[..., 3] == 0] = 0
    Image.fromarray(a_, "RGBA").save(path, optimize=True)
    log("icon written", path)


# ================================================================== main
def parse_views(s):
    out = []
    for v in s.split(","):
        e, d = v.split(":")
        out.append((e, d))
    return out


def all_views():
    v = [(e, d) for e in ("side", "middle") for d in DIRECTIONS]
    return v + [("top", "s"), ("top", "se")]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out_root = os.path.abspath(argv[0])
    opts = {}
    flags = set()
    for a in argv[1:]:
        if "=" in a:
            k, v = a.split("=", 1)
            opts[k] = v
        else:
            flags.add(a)
    items = opts["items"].split(",") if "items" in opts else list(REFERENCE.values())
    items = [k for k in ITEMS if k in items or k.split("/")[1] in items or k.split("/")[0] in items] \
        if "items" in opts else items
    states = opts["states"].split(",") if "states" in opts else [s[0] for s in SA.STATES]
    views = parse_views(opts["views"]) if "views" in opts else all_views()
    samples = int(opts.get("samples", 16))
    threads = int(opts.get("threads", 2))
    frames_root = opts.get("frames") or os.path.join(os.path.dirname(out_root), "_frames")
    if "icon" in flags:
        for item in opts.get("icons", "sword").split(","):
            render_icon(out_root, max(samples, 32), threads, item)
        return
    if "wearable_icons" in flags:
        for item in opts["icons"].split(",") if "icons" in opts else WEARABLE_ICONS:
            render_wearable_icon(out_root, max(samples, 32), threads, item)
        return
    for key in items:
        if "sheets_only" not in flags:
            render_item(key, states, views, frames_root, samples, threads)
        assemble(key, states, frames_root, out_root)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
