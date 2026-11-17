"""
The outfits for the feminine model (and, run by masculine_model_outfits.py,
for the masculine one): forty-two more things to wear in Larson's Game -
hats and helms, eyewear (a new slot), neckwear, earrings, coats, robes,
breeches and a skirt, boots, sandals and sabatons, gloves, bracers, belts,
more armor and two things worn on the back.

  slot            item               what it is                                   armor
  hat             great_helm         a closed steel bucket helm, eye slit           yes
                  kettle_hat         an iron war hat with a wide drooping brim      yes
                  horned_helm        a bronze helmet with a nasal and two horns     yes
                  chain_coif         a mail hood to the shoulders                   yes
                  leather_cap        a close leather arming cap                     yes
                  wizard_hat         a tall bent cone with a wide brim
                  top_hat            a tall felt hat with a band
                  tricorn            a three-cornered hat with a braided edge
                  hood               a wool hood with a short cape and a point
                  crown              a gold crown with eight points and gems
                  circlet            a silver band with a gem on the brow
                  flower_crown       a vine of leaves and flowers
  eyewear (new)   brass_goggles      two brass lenses on a leather strap
                  eyepatch           a leather patch over the right eye
                  masquerade_mask    a silk mask with swept-up wings
                  monocle            a gold ring over the left eye
  necklace        gorget             steel plate lames round the neck              yes
                  amulet             a gold chain with a medallion and a gem
                  choker             a velvet band with a cameo
                  scarf              a knitted scarf, its ends down the chest
  earrings        gem_studs          a gem on each lobe
                  drop_earrings      a hook, a short chain and a drop
  shirt           gambeson           a quilted padded jacket, long sleeves         yes
                  waistcoat          a buttoned waistcoat, no sleeves
                  robe               a long robe to the ankles, split front and back
                  frock_coat         a coat open below the waist, long tails
  pants           breeches           pants to just under the knee
                  pleated_skirt      a pleated skirt to above the knee
  shoes           riding_boots       tall boots to under the knee
                  sandals            a sole and straps
                  sabatons           steel plate shoes                             yes
  gloves          fingerless_gloves  wool gloves, the fingers bare
  wristwear(_left) leather_bracers   a laced leather bracer on each forearm        yes
                  gear_cuff          a brass cuff with a gear round it
  belt            corset             a laced, boned corset over the waist
                  sash               a silk sash knotted at the hip
                  pouch_belt         a slung belt with three pouches
  chainmail       scale_mail         a bronze scale shirt, short sleeves           yes
  chestplate      leather_jerkin     a sleeveless leather jerkin over the mail     yes
  leg_plating     leather_greaves    leather knee cops and shin guards             yes
  other           backpack           a canvas pack with a bedroll and straps
                  clockwork_wings    brass feather plates fanned from a gear

How they are made, with the wardrobe's and the armor's helpers
(feminine_model_wardrobe.py, feminine_model_armor.py):
  * what is worn on the head is fitted round the skull, the face and the
    round ears (plus room for the hair under it), rigid on the head bone -
    a hat's crown from level sections of the head, a helm's bowl from rays
    out of the head's centre; the hood and the coif go on down over the
    neck, skinned there like the skin under them;
  * what is worn on the face is laid on it: points cast onto the skin, the
    eyes and the nose from in front, a few millimetres off it;
  * garments are cut from the body's own surface and skinned like the skin
    under them (as the mail is), smoothed into an envelope off the skin;
    a skirt, a robe's or a coat's lower part is panels hanging from the
    hips, each going more and more with the thigh on its side towards its
    hem - so they part at the front and the back as the legs stride,
    instead of the legs coming through them;
  * plates and bracers are lofted round the limb they fit (armor's Loft);
  * jewellery, pouches, packs and wings are modelled in place and rigid on
    the bone they hang from.

Everything lives under the collection "Wardrobe" next to the clothes, one
collection per item, skinned to the rig with an Armature modifier.

Usage (on the working file; can be rerun, items= rebuilds only those):
  tools/run_in_blender.sh generic_feminine_model.blend feminine_model_outfits LOG \
      [out.blend] [items=top_hat,brass_goggles]
"""

import bpy
import bmesh
import math
import os
import sys
import numpy as np
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_wardrobe as W     # noqa: E402  (frames, shells, materials)
import feminine_model_armor as A        # noqa: E402  (lofts, weights, parts)

U = 100.0                  # armature units per world unit
MM = W.MM                  # one real millimetre in armature units
D = math.radians

# key: (slot, collection, [objects]) - the objects as the sprite scripts list them
TABLE = {
    "great_helm": ("hat", "Hat_E_GreatHelm", ["GreatHelm"]),
    "kettle_hat": ("hat", "Hat_F_KettleHat", ["KettleHat"]),
    "horned_helm": ("hat", "Hat_G_HornedHelm", ["HornedHelm", "HornedHelm_Horns"]),
    "chain_coif": ("hat", "Hat_H_ChainCoif", ["ChainCoif"]),
    "leather_cap": ("hat", "Hat_I_LeatherCap", ["LeatherCap"]),
    "wizard_hat": ("hat", "Hat_J_WizardHat", ["WizardHat"]),
    "top_hat": ("hat", "Hat_K_TopHat", ["TopHat"]),
    "tricorn": ("hat", "Hat_L_Tricorn", ["Tricorn"]),
    "hood": ("hat", "Hat_M_Hood", ["Hood"]),
    "crown": ("hat", "Hat_N_Crown", ["Crown"]),
    "circlet": ("hat", "Hat_O_Circlet", ["Circlet"]),
    "flower_crown": ("hat", "Hat_P_FlowerCrown", ["FlowerCrown"]),
    "brass_goggles": ("eyewear", "Eyewear_A_BrassGoggles", ["BrassGoggles"]),
    "eyepatch": ("eyewear", "Eyewear_B_Eyepatch", ["Eyepatch"]),
    "masquerade_mask": ("eyewear", "Eyewear_C_MasqueradeMask", ["MasqueradeMask"]),
    "monocle": ("eyewear", "Eyewear_D_Monocle", ["Monocle"]),
    "gorget": ("necklace", "Necklace_B_Gorget", ["Gorget"]),
    "amulet": ("necklace", "Necklace_C_Amulet", ["Amulet"]),
    "choker": ("necklace", "Necklace_D_Choker", ["Choker"]),
    "scarf": ("necklace", "Necklace_E_Scarf", ["Scarf"]),
    "gem_studs": ("earrings", "Earrings_B_GemStuds", ["GemStuds"]),
    "drop_earrings": ("earrings", "Earrings_C_Drops", ["DropEarrings"]),
    "gambeson": ("shirt", "Shirt_D_Gambeson", ["Gambeson"]),
    "waistcoat": ("shirt", "Shirt_E_Waistcoat", ["Waistcoat"]),
    "robe": ("shirt", "Shirt_F_Robe", ["Robe"]),
    "frock_coat": ("shirt", "Shirt_G_FrockCoat", ["FrockCoat"]),
    "breeches": ("pants", "Pants_B_Breeches", ["Breeches"]),
    "pleated_skirt": ("pants", "Pants_C_PleatedSkirt", ["PleatedSkirt"]),
    "riding_boots": ("shoes", "Shoes_B_RidingBoots", ["RidingBoots"]),
    "sandals": ("shoes", "Shoes_C_Sandals", ["Sandals", "Sandals_Sole"]),
    "sabatons": ("shoes", "Shoes_D_Sabatons", ["Sabatons"]),
    "fingerless_gloves": ("gloves", "Gloves_D_Fingerless", ["FingerlessGloves"]),
    "leather_bracers": ("wristwear", "Wristwear_B_LeatherBracer", ["LeatherBracer"]),
    "leather_bracers_l": ("wristwear_left", "WristwearLeft_B_LeatherBracer", ["LeatherBracer_L"]),
    "gear_cuff": ("wristwear", "Wristwear_C_GearCuff", ["GearCuff"]),
    "gear_cuff_l": ("wristwear_left", "WristwearLeft_C_GearCuff", ["GearCuff_L"]),
    "corset": ("belt", "Belt_B_Corset", ["Corset"]),
    "sash": ("belt", "Belt_C_Sash", ["Sash"]),
    "pouch_belt": ("belt", "Belt_D_PouchBelt", ["PouchBelt", "PouchBelt_Pouches"]),
    "scale_mail": ("chainmail", "Chainmail_B_ScaleMail", ["ScaleMail"]),
    "leather_jerkin": ("chestplate", "Chestplate_C_LeatherJerkin", ["LeatherJerkin"]),
    "leather_greaves": ("leg_plating", "LegPlating_C_LeatherGreaves", ["LeatherGreaves"]),
    "backpack": ("other", "Other_B_Backpack", ["Backpack"]),
    "clockwork_wings": ("other", "Other_C_ClockworkWings", ["ClockworkWings"]),
}
ITEMS = list(TABLE)
# the sprite item (slot/name) of each key: the wrist pairs are one item in two slots
SPRITE = {k: f"{s}/{k[:-2] if k.endswith('_l') else k}" for k, (s, _c, _o) in TABLE.items()}


def log(*a):
    print("[outfits]", *a, flush=True)


# ================================================================== materials
def outfit_materials():
    m = W.material
    am = A.armor_materials()
    out = dict(
        steel=am["steel"], steel_trim=am["steel_trim"], iron=am["iron"], iron_trim=am["iron_trim"],
        mail=am["mail"], mail_brass=am["mail_brass"],
        bronze=m("Bronze_Plate", (0.55, 0.33, 0.13), 0.35, metal=1.0, bump=0.06, pattern="noise",
                 color2=(0.42, 0.24, 0.09)),
        bronze_trim=m("Bronze_Trim", (0.20, 0.11, 0.05), 0.45, metal=1.0),
        horn=m("Horn_Bone", (0.78, 0.70, 0.55), 0.45, bump=0.15, pattern="wood", color2=(0.55, 0.45, 0.32)),
        cap=m("Cap_Leather", (0.16, 0.085, 0.040), 0.5, bump=0.12, coat=0.1, pattern="noise",
              color2=(0.12, 0.06, 0.028)),
        cap_trim=m("Cap_Trim", (0.07, 0.035, 0.016), 0.55),
        wizard=m("Wizard_Felt", (0.05, 0.07, 0.28), 0.9, sheen=0.5, bump=0.05, pattern="weave",
                 color2=(0.04, 0.055, 0.22)),
        wizard_band=m("Wizard_Band", (0.95, 0.72, 0.28), 0.3, metal=1.0),
        tophat=m("TopHat_Felt", (0.030, 0.026, 0.026), 0.55, sheen=0.6),
        tophat_band=m("TopHat_Band", (0.30, 0.03, 0.04), 0.45, sheen=0.5),
        tricorn=m("Tricorn_Felt", (0.045, 0.035, 0.030), 0.75, sheen=0.5, bump=0.04, pattern="weave",
                  color2=(0.035, 0.028, 0.024)),
        tricorn_trim=m("Tricorn_Trim", (0.90, 0.68, 0.26), 0.35, metal=1.0),
        hood=m("Hood_Wool", (0.13, 0.20, 0.07), 0.9, sheen=0.5, bump=0.08, pattern="weave",
               color2=(0.10, 0.16, 0.055)),
        hood_lining=m("Hood_Lining", (0.035, 0.030, 0.026), 0.85),
        crown=m("Crown_Gold", (1.0, 0.74, 0.28), 0.2, metal=1.0),
        crown_gem=m("Crown_Gem", (0.70, 0.02, 0.06), 0.1, spec=0.9, coat=1.0),
        circlet=m("Circlet_Silver", (0.85, 0.86, 0.90), 0.2, metal=1.0),
        circlet_gem=m("Circlet_Gem", (0.06, 0.20, 0.75), 0.1, spec=0.9, coat=1.0),
        leaf=m("Flower_Leaf", (0.10, 0.30, 0.06), 0.6, sheen=0.2),
        petal=m("Flower_Petal", (0.95, 0.45, 0.62), 0.6, sheen=0.4),
        flower_heart=m("Flower_Heart", (0.95, 0.80, 0.18), 0.6),
        goggle_strap=m("Goggle_Strap", (0.12, 0.065, 0.030), 0.5, bump=0.1, pattern="noise",
                       color2=(0.09, 0.048, 0.022)),
        goggle_brass=m("Goggle_Brass", (0.86, 0.60, 0.24), 0.28, metal=1.0),
        goggle_lens=m("Goggle_Lens", (0.10, 0.32, 0.30), 0.05, spec=1.0, coat=1.0),
        patch=m("Patch_Leather", (0.030, 0.026, 0.024), 0.45, coat=0.2),
        patch_strap=m("Patch_Strap", (0.09, 0.05, 0.025), 0.55),
        mask=m("Mask_Silk", (0.40, 0.03, 0.30), 0.35, sheen=0.7),
        mask_trim=m("Mask_Trim", (0.95, 0.72, 0.28), 0.3, metal=1.0),
        mask_ribbon=m("Mask_Ribbon", (0.05, 0.02, 0.04), 0.5, sheen=0.5),
        monocle=m("Monocle_Gold", (1.0, 0.76, 0.33), 0.18, metal=1.0),
        monocle_lens=m("Monocle_Lens", (0.20, 0.30, 0.32), 0.03, spec=1.0, coat=1.0),
        gold=m("Jewellery_Gold", (1.0, 0.76, 0.33), 0.18, metal=1.0),
        amulet_gem=m("Amulet_Gem", (0.05, 0.55, 0.30), 0.08, spec=0.9, coat=1.0),
        choker=m("Choker_Velvet", (0.035, 0.012, 0.03), 0.75, sheen=0.9),
        cameo=m("Choker_Cameo", (0.86, 0.80, 0.70), 0.4, coat=0.5),
        scarf=m("Scarf_Wool", (0.42, 0.06, 0.04), 0.9, sheen=0.5, bump=0.25, pattern="weave",
                color2=(0.34, 0.045, 0.03)),
        scarf_stripe=m("Scarf_Stripe", (0.80, 0.72, 0.55), 0.9, sheen=0.5),
        stud_gem=m("Stud_Gem", (0.25, 0.05, 0.60), 0.08, spec=0.9, coat=1.0),
        stud_setting=m("Stud_Setting", (0.85, 0.86, 0.90), 0.2, metal=1.0),
        drop_gold=m("Drop_Gold", (1.0, 0.76, 0.33), 0.18, metal=1.0),
        drop_gem=m("Drop_Gem", (0.70, 0.04, 0.10), 0.08, spec=0.9, coat=1.0),
        gambeson=m("Gambeson_Quilt", (0.55, 0.47, 0.33), 0.85, sheen=0.3, bump=0.45, pattern="weave",
                   color2=(0.46, 0.38, 0.25)),
        gambeson_trim=m("Gambeson_Trim", (0.10, 0.055, 0.028), 0.6),
        waistcoat=m("Waistcoat_Wool", (0.18, 0.05, 0.05), 0.7, sheen=0.4, bump=0.05, pattern="weave",
                    color2=(0.15, 0.04, 0.04)),
        button=m("Waistcoat_Button", (0.86, 0.62, 0.26), 0.25, metal=1.0),
        waistcoat_trim=m("Waistcoat_Trim", (0.03, 0.025, 0.025), 0.4, sheen=0.6),
        robe=m("Robe_Wool", (0.12, 0.06, 0.25), 0.85, sheen=0.5, bump=0.05, pattern="weave",
               color2=(0.10, 0.05, 0.21)),
        robe_trim=m("Robe_Trim", (0.92, 0.70, 0.27), 0.35, metal=0.8),
        coat=m("Coat_Wool", (0.06, 0.08, 0.12), 0.75, sheen=0.5, bump=0.05, pattern="weave",
               color2=(0.05, 0.065, 0.10)),
        coat_lining=m("Coat_Lining", (0.28, 0.04, 0.04), 0.5, sheen=0.5),
        breeches=m("Breeches_Cloth", (0.28, 0.20, 0.11), 0.85, sheen=0.3, bump=0.06, pattern="weave",
                   color2=(0.24, 0.17, 0.09)),
        breeches_band=m("Breeches_Band", (0.08, 0.04, 0.02), 0.55),
        skirt=m("Skirt_Wool", (0.10, 0.20, 0.12), 0.85, sheen=0.4, bump=0.06, pattern="weave",
                color2=(0.085, 0.17, 0.10)),
        skirt_band=m("Skirt_Band", (0.07, 0.035, 0.018), 0.55),
        riding=m("RidingBoots_Leather", (0.075, 0.035, 0.016), 0.38, bump=0.10, coat=0.25, pattern="noise",
                 color2=(0.055, 0.025, 0.012)),
        sole=bpy.data.materials.get("Boots_Sole") or m("Boots_Sole", (0.035, 0.03, 0.028), 0.75),
        riding_cuff=m("RidingBoots_Cuff", (0.30, 0.17, 0.08), 0.5),
        sandal=m("Sandal_Leather", (0.10, 0.050, 0.022), 0.5, bump=0.1, pattern="noise", color2=(0.08, 0.04, 0.018)),
        sandal_sole=m("Sandal_Sole", (0.30, 0.20, 0.10), 0.7),
        fingerless=m("Fingerless_Wool", (0.20, 0.17, 0.14), 0.9, sheen=0.5, bump=0.2, pattern="weave",
                     color2=(0.16, 0.13, 0.10)),
        bracer=m("Bracer_Leather", (0.17, 0.09, 0.04), 0.5, bump=0.12, coat=0.15, pattern="noise",
                 color2=(0.13, 0.07, 0.03)),
        bracer_lace=m("Bracer_Lace", (0.05, 0.03, 0.015), 0.6),
        gear=m("Gear_Brass", (0.85, 0.60, 0.25), 0.28, metal=1.0),
        gear_copper=m("Gear_Copper", (0.72, 0.30, 0.15), 0.3, metal=1.0),
        corset=m("Corset_Silk", (0.06, 0.05, 0.05), 0.4, sheen=0.7, coat=0.2),
        corset_bone=m("Corset_Boning", (0.30, 0.04, 0.06), 0.45, sheen=0.5),
        corset_lace=m("Corset_Lace", (0.85, 0.80, 0.70), 0.6),
        sash=m("Sash_Silk", (0.45, 0.05, 0.06), 0.4, sheen=0.8),
        sash_fringe=m("Sash_Fringe", (0.90, 0.70, 0.28), 0.4, metal=0.6),
        belt=bpy.data.materials.get("Belt_Leather"), buckle=bpy.data.materials.get("Belt_Buckle"),
        pouch=m("Pouch_Leather", (0.16, 0.085, 0.040), 0.5, bump=0.12, coat=0.1, pattern="noise",
                color2=(0.12, 0.06, 0.028)),
        pouch_brass=m("Pouch_Brass", (0.86, 0.62, 0.26), 0.25, metal=1.0),
        scale=m("Scale_Bronze", (0.36, 0.21, 0.085), 0.45, metal=1.0, bump=0.9, pattern="weave",
                color2=(0.22, 0.12, 0.045)),
        scale_trim=m("Scale_Trim", (0.10, 0.05, 0.025), 0.55),
        jerkin=m("Jerkin_Leather", (0.22, 0.12, 0.05), 0.5, bump=0.15, coat=0.1, pattern="noise",
                 color2=(0.17, 0.09, 0.035)),
        jerkin_trim=m("Jerkin_Trim", (0.06, 0.03, 0.014), 0.55),
        greave=m("Greave_Leather", (0.20, 0.11, 0.05), 0.5, bump=0.12, coat=0.15, pattern="noise",
                 color2=(0.15, 0.08, 0.035)),
        greave_strap=m("Greave_Strap", (0.05, 0.03, 0.015), 0.6),
        pack=m("Pack_Canvas", (0.32, 0.28, 0.17), 0.9, sheen=0.3, bump=0.1, pattern="weave",
               color2=(0.27, 0.23, 0.14)),
        pack_leather=m("Pack_Leather", (0.11, 0.055, 0.025), 0.5, coat=0.1),
        bedroll=m("Pack_Bedroll", (0.30, 0.08, 0.05), 0.9, sheen=0.4, bump=0.2, pattern="weave",
                  color2=(0.24, 0.06, 0.04)),
        wing=m("Wing_Brass", (0.86, 0.62, 0.26), 0.26, metal=1.0, bump=0.05, pattern="noise",
               color2=(0.70, 0.48, 0.18)),
        wing_copper=m("Wing_Copper", (0.70, 0.30, 0.15), 0.3, metal=1.0),
    )
    if out["belt"] is None or out["buckle"] is None:
        wm = W.item_materials()
        out["belt"], out["buckle"] = wm["belt"], wm["buckle"]
    return out


# ================================================================== helpers
def collection_for(key):
    root = bpy.data.collections.get(W.ROOT)
    if root is None:
        root = bpy.data.collections.new(W.ROOT)
        bpy.context.scene.collection.children.link(root)
    name = TABLE[key][1]
    old = bpy.data.collections.get(name)
    if old is not None:
        for ob in list(old.objects):
            me = ob.data
            bpy.data.objects.remove(ob, do_unlink=True)
            if me is not None and me.users == 0 and isinstance(me, bpy.types.Mesh):
                bpy.data.meshes.remove(me)
        bpy.data.collections.remove(old)
    c = bpy.data.collections.new(name)
    root.children.link(c)
    return c


bone_pt = A.bone_pt
rigid = A.rigid
bm_points = A.bm_points


def dirh(a):
    """The horizontal direction at angle a (0 = forward, -Y; towards +X, her left)."""
    return Vector((math.sin(a), -math.cos(a), 0.0))


def ang_of(dx, dy):
    return math.atan2(dx, -dy)


def smooth_round(R, n=4, f=0.5):
    """Smooth values round a closed ring (last axis)."""
    for _ in range(n):
        R = (1 - f) * R + f * 0.5 * (np.roll(R, 1, -1) + np.roll(R, -1, -1))
    return R


def fill_ring(R):
    """Empty bins of a ring (0) take the mean of their neighbours round it."""
    R = R.copy()
    if not (R > 0).any():
        return R
    for _ in range(len(R)):
        z = R <= 0
        if not z.any():
            break
        nb = np.where(np.roll(R, 1) > 0, np.roll(R, 1), np.roll(R, -1))
        R[z] = nb[z]
    return R


class Build:
    """Pieces (bmeshes in armature space, each with its own weights) gathered
    into one object, with one material list - like armor's Parts, but the
    thickness optional (closed solids need none)."""

    def __init__(self, fr, name):
        self.fr, self.name = fr, name
        self.bm = bmesh.new()
        self.W = []

    def add(self, bm, Wt=None, bone=None, mat=None):
        if Wt is None:
            Wt = rigid(self.fr, len(bm.verts), bone)
        if mat is not None:
            for f in bm.faces:
                f.material_index = mat
        me = bpy.data.meshes.new(f"{self.name}_part")
        bm.to_mesh(me)
        bm.free()
        self.bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        self.W.append(np.asarray(Wt))

    def build(self, coll, mats, thickness_mm=None, rim=True, offset=1.0, subsurf=0,
              preserve_volume=True, rim_mat=None):
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in mats:
            me.materials.append(m)
        W.shade_smooth(me)
        Wt = np.vstack(self.W)
        ob = W.new_object(self.fr, self.name, me, coll, W=Wt, names=self.fr.wnames,
                          preserve_volume=preserve_volume)
        if subsurf:
            sub = ob.modifiers.new("Subdivision", 'SUBSURF')
            sub.levels = sub.render_levels = subsurf
        if thickness_mm:
            sol = ob.modifiers.new("Thickness", 'SOLIDIFY')
            sol.thickness = thickness_mm * MM
            sol.offset = offset
            sol.use_rim = rim
            sol.use_even_offset = False
            sol.use_quality_normals = True
            if rim_mat is not None:
                sol.material_offset_rim = rim_mat
        log(f"{self.name}: {len(me.vertices)} verts, {len(me.polygons)} faces")
        return ob


def grid_bm(P, closed=True, keep=None, mat_of=None, cap=None, cap_mat=0):
    """A bmesh of quads between the rows of P (rows x columns x 3); `keep(k,
    j, centre)` drops faces, `mat_of(k, j)` gives one its material; `cap`, a
    point, closes the last row with a fan."""
    bm = bmesh.new()
    K, J = len(P), len(P[0])
    V = [[bm.verts.new(tuple(P[k][j])) for j in range(J)] for k in range(K)]
    for k in range(K - 1):
        for j in range(J if closed else J - 1):
            jj = (j + 1) % J
            q = (V[k][j], V[k][jj], V[k + 1][jj], V[k + 1][j])
            if keep is not None and not keep(k, j, sum((v.co for v in q), Vector()) / 4):
                continue
            try:
                f = bm.faces.new(q)
            except ValueError:
                continue
            if mat_of is not None:
                f.material_index = mat_of(k, j)
    if cap is not None:
        c = bm.verts.new(tuple(cap))
        for j in range(J if closed else J - 1):
            try:
                f = bm.faces.new((V[-1][j], V[-1][(j + 1) % J], c))
                f.material_index = cap_mat
            except ValueError:
                pass
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def tube_bm(path, radius, sides=8, cap_ends=True, up=None):
    """A tube along `path` (Vectors); radius a number or a function of 0..1."""
    bm = bmesh.new()
    n = len(path)
    rings = []
    prev_u = None
    for i, p in enumerate(path):
        t = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        ref = up or (Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0)))
        u = (ref - t * ref.dot(t)).normalized() if prev_u is None else (prev_u - t * prev_u.dot(t)).normalized()
        prev_u = u
        w = t.cross(u)
        r = radius(i / max(n - 1, 1)) if callable(radius) else radius
        rings.append([bm.verts.new(p + (u * math.cos(2 * math.pi * s / sides) + w * math.sin(2 * math.pi * s / sides)) * r)
                      for s in range(sides)])
    for i in range(n - 1):
        for s in range(sides):
            ss = (s + 1) % sides
            bm.faces.new((rings[i][s], rings[i][ss], rings[i + 1][ss], rings[i + 1][s]))
    if cap_ends:
        for ring, rev in ((rings[0], True), (rings[-1], False)):
            c = bm.verts.new(sum((v.co for v in ring), Vector()) / len(ring))
            for s in range(sides):
                a, b = ring[s], ring[(s + 1) % sides]
                bm.faces.new((b, a, c) if rev else (a, b, c))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def sphere_bm(c, r, scale=(1, 1, 1), subdiv=2, M=None):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    for v in bm.verts:
        q = Vector((v.co.x * r * scale[0], v.co.y * r * scale[1], v.co.z * r * scale[2]))
        v.co = (M.to_3x3() @ q if M is not None else q) + c
    return bm


def box_bm(c, size, M=None, bevel=0.0, segments=2):
    """A box centred on c, size (x, y, z), turned by M (3x3), edges rounded by `bevel` (units)."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
    if bevel > 0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=segments, affect='EDGES',
                        profile=0.5)
    for v in bm.verts:
        v.co = (M @ v.co if M is not None else v.co) + c
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def frame3(x, y, z):
    return Matrix((x.normalized(), y.normalized(), z.normalized())).transposed()


def surface_ribbon(fr, path, width, lift, steps=1):
    """A flat strap along `path` (points near the body), laid on the skin:
    each point taken to the nearest skin and lifted `lift` off it, the strap
    `width` across, flat on the skin."""
    pts, nrm = [], []
    for p in path:
        loc, n, _i, _d = fr.bvh.find_nearest(p)
        if loc is None:
            pts.append(p)
            nrm.append(Vector((0, 0, 1)))
            continue
        out = (p - loc)
        if out.length < 1e-6:
            out = n
        out = out.normalized()
        if n.dot(out) < 0:
            n = -n
        n = (n + out).normalized()
        pts.append(loc + n * lift)
        nrm.append(n)
    bm = bmesh.new()
    rows = []
    for i, p in enumerate(pts):
        t = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        s = t.cross(nrm[i]).normalized()
        rows.append((bm.verts.new(p - s * width / 2), bm.verts.new(p + s * width / 2)))
    for i in range(len(rows) - 1):
        bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def resample(path, n):
    """`path` (Vectors) resampled to n points evenly along its length."""
    L = [0.0]
    for a, b in zip(path, path[1:]):
        L.append(L[-1] + (b - a).length)
    out = []
    for i in range(n):
        s = L[-1] * i / (n - 1)
        k = max(0, min(len(L) - 2, int(np.searchsorted(L, s) - 1)))
        seg = L[k + 1] - L[k]
        t = (s - L[k]) / seg if seg > 1e-9 else 0.0
        out.append(path[k].lerp(path[k + 1], t))
    return out


def bezier(p0, p1, p2, p3, n):
    out = []
    for i in range(n):
        t = i / (n - 1)
        a = (1 - t) ** 3
        b = 3 * (1 - t) ** 2 * t
        c = 3 * (1 - t) * t * t
        d = t ** 3
        out.append(p0 * a + p1 * b + p2 * c + p3 * d)
    return out


def envelope(fr, bm, off, steps, extra=None):
    """The wardrobe's smooth_envelope, but sure of which side is out: a
    shell whose faces wind inwards is turned round first (smooth_envelope
    trusts the winding it recalculates, and pushes an inward-wound shell
    into the body)."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()
    vote = 0
    for v in list(bm.verts)[::max(1, len(bm.verts) // 400)]:
        loc, _n, _i, _d = fr.bvh.find_nearest(v.co)
        if loc is not None:
            vote += 1 if (v.co - loc).dot(v.normal) > 0 else -1
    if vote < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.normal_update()
    inner = [v for v in bm.verts if not v.is_boundary]
    for _ in range(steps):
        bmesh.ops.smooth_vert(bm, verts=inner, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        bm.normal_update()
        for v in inner:
            loc, nrm, _i, d = fr.bvh.find_nearest(v.co)
            if loc is None:
                continue
            need = off
            if extra:
                w = fr.weights_at([tuple(loc)])[0]
                bone = fr.wnames[int(np.argmax(w))]
                for frag, o in extra.items():
                    if frag in bone:
                        need = o
            h = (v.co - loc).dot(v.normal)
            if h < need:
                v.co = v.co + v.normal * (need - h)


def restricted_at(fr, P, allow, fallback):
    return A.restricted(fr, P, allow, fallback)


# ================================================================== the head
class Head:
    """The skull, the face and the round ears (armature space), and where
    things on the head are measured from."""

    def __init__(self, fr):
        self.fr = fr
        H = A.head_points(fr)
        self.H = H
        self.head = bone_pt(fr, "mixamorig:Head")
        self.neck = bone_pt(fr, "mixamorig:Neck")
        self.top = float(H[:, 2].max())
        self.chin = float(H[:, 2].min())
        self.brow = max(bone_pt(fr, "brow_mid.L").z, bone_pt(fr, "brow_mid.R").z)
        self.eyes = {"L": bone_pt(fr, "eye.L"), "R": bone_pt(fr, "eye.R")}
        self.eye_z = (self.eyes["L"].z + self.eyes["R"].z) / 2
        self.cx = float((H[:, 0].min() + H[:, 0].max()) / 2)
        self.cy = float((H[:, 1].min() + H[:, 1].max()) / 2) + 0.004 * U
        self.front = float(H[:, 1].min())
        self.ang = np.arctan2(H[:, 0] - self.cx, -(H[:, 1] - self.cy))
        self.rad = np.hypot(H[:, 0] - self.cx, H[:, 1] - self.cy)
        ears = bpy.data.objects.get("Ears_Round")
        if ears is not None:
            Am = fr.arm.matrix_world.inverted() @ ears.matrix_world
            E = np.array([tuple(Am @ v.co) for v in ears.data.vertices])
            self.ear_top = float(E[:, 2].max())
        else:
            self.ear_top = self.eye_z + 0.012 * U

    def section(self, z_of, clear, J=72, band=0.55, ok=None):
        """The head's radius (from its axis cx, cy) round the ring at height
        z_of(a) (armature z), plus `clear` (a number or a function of a):
        per bin the farthest point within `band` of that height."""
        H, A_, R_ = self.H, self.ang, self.rad
        zt = np.array([z_of(a) for a in A_])
        sel = np.abs(H[:, 2] - zt) < band
        if ok is not None:
            sel &= ok
        bins = ((A_[sel] + math.pi) / (2 * math.pi) * J).astype(int) % J
        R = np.zeros(J)
        np.maximum.at(R, bins, R_[sel])
        R = fill_ring(R)
        R = np.maximum(R, smooth_round(R, 2))
        out = np.zeros(J)
        for j in range(J):
            a = -math.pi + 2 * math.pi * (j + 0.5) / J
            out[j] = R[j] + (clear(a) if callable(clear) else clear)
        return out

    def angles(self, J):
        return [-math.pi + 2 * math.pi * (j + 0.5) / J for j in range(J)]

    def ring(self, R, z_of, grow=0.0, lift=0.0, centre=None):
        """Points of the ring of radii R (per angle) at heights z_of(a)."""
        cx, cy = centre if centre is not None else (self.cx, self.cy)
        J = len(R)
        out = []
        for j, a in enumerate(self.angles(J)):
            g = grow(a) if callable(grow) else grow
            l = lift(a) if callable(lift) else lift
            d = dirh(a)
            out.append(Vector((cx, cy, z_of(a) + l)) + d * (R[j] + g))
        return out

    def crown(self, z_of, z_top, clear, K=14, J=72, round_top=0.55, flat=False):
        """The rings of a hat's crown from its rim (heights z_of(a)) up to
        z_top: each at least `clear` round the head at its height, rounded
        off towards the top (a quarter ellipse of the rim's footprint, its
        top `round_top` of the way up) - flat=True keeps it straight up."""
        base = self.section(z_of, clear, J)
        rings = []
        for k in range(K + 1):
            t = k / K

            def zk(a, t=t):
                z0 = z_of(a)
                return z0 + (z_top - z0) * t

            need = self.section(zk, clear, J) if t < 0.999 else np.zeros(J)
            need[need <= (clear if not callable(clear) else 0) + 1e-6] = 0.0
            if flat:
                prof = 1.0
            else:
                s = max(0.0, (t - (1 - round_top)) / round_top)
                prof = math.sqrt(max(0.0, 1.0 - s * s))
            R = np.maximum(need, base * prof)
            rings.append(self.ring(R, zk))
        return rings, base

    def dome(self, c, clear, K=34, J=72, th_max=D(150), cone=D(9)):
        """A bowl round the head from its centre c: rays at polar angle th
        (0 straight up) and azimuth ph (0 forward), each as long as the
        farthest head point within `cone` of it, plus `clear`; smoothed."""
        rel = self.H - np.array(tuple(c))
        r = np.linalg.norm(rel, axis=1)
        d = rel / r[:, None]
        R = np.zeros((K + 1, J))
        dirs = np.zeros((K + 1, J, 3))
        cc = math.cos(cone)
        for k in range(K + 1):
            th = th_max * k / K
            for j in range(J):
                ph = 2 * math.pi * j / J
                v = np.array([math.sin(th) * math.sin(ph), -math.sin(th) * math.cos(ph), math.cos(th)])
                dirs[k, j] = v
                sel = d @ v > cc
                R[k, j] = r[sel].max() + clear if sel.any() else 0.0
        for k in range(K + 1):
            if (R[k] > 0).any():
                R[k][R[k] == 0] = R[k][R[k] > 0].min()
            elif k:
                R[k] = R[k - 1]
        for _ in range(6):
            R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
            R[1:-1] = 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:]
        R[0] = R[0].mean()
        return np.array(tuple(c))[None, None, :] + dirs * R[..., None]

    def front_y(self, x, z, r):
        """The most forward skin (smallest y) within r of (x, z) on the face."""
        sel = (self.H[:, 0] - x) ** 2 + (self.H[:, 2] - z) ** 2 < r * r
        return float(self.H[sel, 1].min()) if sel.any() else self.front


def tilt(z0, back=0.0):
    """Rim heights: z0 in front, z0 + back behind."""
    def z_of(a):
        return z0 + back * (1 - math.cos(a)) / 2
    return z_of


def brim_rings(hd, base, z_of, widths, lifts):
    """Rings of a brim out from the crown's base: widths (units) and lifts
    (units or functions of a) per ring, outermost first."""
    return [hd.ring(base, z_of, grow=w, lift=l) for w, l in zip(widths, lifts)]


def rows_bm(rows, mat_rows=None, cap=None, cap_mat=0, keep=None):
    mats = mat_rows

    def mat_of(k, j):
        return mats[k] if mats is not None else 0

    return grid_bm([[tuple(p) for p in r] for r in rows], closed=True, keep=keep, mat_of=mat_of,
                   cap=cap, cap_mat=cap_mat)


# ------------------------------------------------------------------ hats
HAT_CLEAR = 22.0      # mm of room for the hair under a hat


def build_wizard_hat(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.024 * U
    z_of = tilt(z0, back=-0.012 * U)
    J = 72
    base = hd.section(z_of, HAT_CLEAR * MM, J)
    brim = brim_rings(hd, base, z_of, [0.075 * U, 0.050 * U, 0.025 * U, 0.0],
                      [-0.014 * U, -0.007 * U, -0.002 * U, 0.0])
    Hc, K = 0.27 * U, 18
    rows = list(brim)
    for k in range(1, K + 1):
        t = k / K
        bend = max(0.0, t - 0.35) / 0.65
        off = Vector((0.0, 0.085 * U * bend ** 2.2, -0.035 * U * bend ** 3))
        need = hd.section(lambda a, t=t: z_of(a) + Hc * t, HAT_CLEAR * MM, J) if t < 0.3 else np.zeros(J)
        R = np.maximum(base * (1 - t) ** 1.15, need)
        ring = hd.ring(R, lambda a, t=t: z_of(a) + Hc * t)
        rows.append([p + off for p in ring])
    tip = Vector((hd.cx, hd.cy, z0 + Hc)) + Vector((0.0, 0.085 * U, -0.035 * U - 0.004 * U))
    nb = len(brim)
    mat_rows = [0] * (len(rows) - 1)
    for k in range(nb - 1, nb + 1):
        mat_rows[k] = 1
    b = Build(fr, "WizardHat")
    b.add(rows_bm(rows, mat_rows, cap=tip), bone="mixamorig:Head")
    return b.build(coll, [mats["wizard"], mats["wizard_band"]], 1.4)


def build_top_hat(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.030 * U
    z_of = tilt(z0, back=-0.008 * U)
    J = 72
    base = hd.section(z_of, 18.0 * MM, J)
    base = smooth_round(base, 6)
    w = 0.034 * U
    brim = brim_rings(hd, base, z_of, [w, w * 0.65, w * 0.3, 0.0],
                      [lambda a: 0.011 * U * math.sin(a) ** 2 - 0.002 * U * math.cos(a) ** 2,
                       lambda a: 0.004 * U * math.sin(a) ** 2, 0.0, 0.0])
    hs = [0.0, 0.003, 0.018, 0.022, 0.05, 0.08, 0.105]
    rows = list(brim)
    for h in hs[1:]:
        s = h / hs[-1]
        rows.append(hd.ring(base * (1.0 + 0.07 * s), lambda a, h=h: z_of(a) + h * U))
    top = Vector((hd.cx, hd.cy, z0 + hs[-1] * U - 0.004 * U))
    nb = len(brim)
    mat_rows = [0] * (len(rows) - 1)
    mat_rows[nb - 1] = 1          # the band: from the brim to 18 mm up
    mat_rows[nb] = 1
    b = Build(fr, "TopHat")
    b.add(rows_bm(rows, mat_rows, cap=top), bone="mixamorig:Head")
    return b.build(coll, [mats["tophat"], mats["tophat_band"]], 1.4)


def build_tricorn(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.026 * U
    z_of = tilt(z0, back=-0.006 * U)
    J = 96
    rings, base = hd.crown(z_of, hd.top + HAT_CLEAR * MM + 0.012 * U, HAT_CLEAR * MM, K=10, J=J,
                           round_top=0.7)
    Wb = 0.055 * U

    def turn(a):
        # turned up steeply between the three corners (front, back left, back right)
        return D(32) + D(46) * (1 - math.cos(3 * a)) / 2

    brim = []
    for f in (1.0, 0.7, 0.4, 0.15, 0.0):
        brim.append(hd.ring(base, z_of, grow=lambda a, f=f: f * Wb * math.cos(turn(a)),
                            lift=lambda a, f=f: f * Wb * math.sin(turn(a)) - 0.003 * U * f))
    rows = brim + rings[1:]
    mat_rows = [0] * (len(rows) - 1)
    mat_rows[0] = 1
    top = Vector((hd.cx, hd.cy, rings[-1][0].z + 0.002 * U))
    b = Build(fr, "Tricorn")
    b.add(rows_bm(rows, mat_rows, cap=top), bone="mixamorig:Head")
    return b.build(coll, [mats["tricorn"], mats["tricorn_trim"]], 1.6)


def build_kettle_hat(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.016 * U
    z_of = tilt(z0, back=-0.020 * U)
    J = 72
    clear = A.HELMET_OFF * MM
    rings, base = hd.crown(z_of, hd.top + clear + 0.004 * U, clear, K=14, J=J, round_top=0.8)
    w = 0.050 * U
    brim = brim_rings(hd, base, z_of, [w, w * 0.66, w * 0.33, 0.0],
                      [-0.022 * U, -0.012 * U, -0.004 * U, 0.0])
    rows = brim + rings[1:]
    mat_rows = [0] * (len(rows) - 1)
    mat_rows[0] = 1
    nb = len(brim)
    mat_rows[nb - 1] = 1
    top = Vector((hd.cx, hd.cy, rings[-1][0].z + 0.003 * U))
    b = Build(fr, "KettleHat")
    b.add(rows_bm(rows, mat_rows, cap=top), bone="mixamorig:Head")
    return b.build(coll, [mats["iron"], mats["iron_trim"]], 2.0)


def build_leather_cap(fr, coll, mats, lm):
    hd = Head(fr)
    zf = hd.brow + 0.012 * U
    zs = hd.ear_top + 0.004 * U
    zb = hd.head.z + 0.020 * U

    def z_of(a):
        c = math.cos(a)
        return zs + (zf - zs) * max(c, 0.0) ** 1.5 + (zb - zs) * max(-c, 0.0) ** 1.5

    clear = 20.0 * MM
    rings, base = hd.crown(z_of, hd.top + clear + 0.002 * U, clear, K=16, J=72, round_top=0.85)
    # a seam over the top from front to back: the crown's middle row a little proud
    J = len(rings[0])
    for k in range(4, len(rings)):
        for j in (J // 2 - 1, J // 2, 0, J - 1):
            p = rings[k][j]
            rings[k][j] = p + (p - Vector((hd.cx, hd.cy, p.z))).normalized() * 1.2 * MM
    rows = rings
    mat_rows = [0] * (len(rows) - 1)
    mat_rows[0] = 1
    top = Vector((hd.cx, hd.cy, rings[-1][0].z + 0.002 * U))
    b = Build(fr, "LeatherCap")
    b.add(rows_bm(rows, mat_rows, cap=top), bone="mixamorig:Head")
    return b.build(coll, [mats["cap"], mats["cap_trim"]], 2.0)


def build_great_helm(fr, coll, mats, lm):
    """A bucket helm: straight sides round the whole head (the nose and the
    chin inside it), a low dome on top, an eye slit across the front
    between brass bands, a brass cross down the face."""
    hd = Head(fr)
    clear = 26.0 * MM
    J = 72
    zf = hd.chin - 0.010 * U
    zb = hd.head.z + 0.002 * U

    def z_of(a):
        return zf + (zb - zf) * (1 - math.cos(a)) / 2

    ok = hd.H[:, 2] > hd.chin - 0.01 * U
    bins = ((hd.ang[ok] + math.pi) / (2 * math.pi) * J).astype(int) % J
    R = np.zeros(J)
    np.maximum.at(R, bins, hd.rad[ok])
    R = smooth_round(fill_ring(R), 2)
    R = np.maximum(R, smooth_round(R, 4))
    R = smooth_round(R + clear, 6)
    z_top = hd.top + clear + 0.002 * U
    rows = []
    n_side = 14
    for k in range(n_side + 1):
        t = k / n_side
        flare = 0.006 * U * (1 - t) ** 3
        rows.append(hd.ring(R, lambda a, t=t: z_of(a) + (z_top - 0.018 * U - z_of(a)) * t, grow=flare))
    for k, s in enumerate((0.92, 0.75, 0.5)):
        rows.append(hd.ring(R * s, lambda a, k=k: z_top - 0.012 * U + 0.005 * U * k))
    top = Vector((hd.cx, hd.cy, z_top))
    slit_lo, slit_hi = hd.eye_z - 0.004 * U, hd.eye_z + 0.006 * U

    def keep(k, j, c):
        a = ang_of(c.x - hd.cx, c.y - hd.cy)
        return not (abs(a) < D(62) and slit_lo < c.z < slit_hi and abs(c.x - hd.cx) > 0.004 * U)

    def mat_of(k, j):
        return 0

    bm = grid_bm([[tuple(p) for p in r] for r in rows], keep=keep, mat_of=mat_of, cap=top)
    # brass: bands along the slit, down the middle of the face, round the rim
    for f in bm.faces:
        c = f.calc_center_median()
        a = ang_of(c.x - hd.cx, c.y - hd.cy)
        if abs(a) < D(70) and (slit_lo - 0.010 * U < c.z < slit_lo or slit_hi < c.z < slit_hi + 0.010 * U):
            f.material_index = 1
        elif abs(c.x - hd.cx) < 0.006 * U and c.y < hd.cy and c.z < slit_hi + 0.02 * U:
            f.material_index = 1
        elif c.z < z_of(a) + 0.008 * U:
            f.material_index = 1
    b = Build(fr, "GreatHelm")
    b.add(bm, bone="mixamorig:Head")
    log(f"great helm: {2 * R.max() / U:.3f} across, {(zf - fr.sole) / U:.3f}..{(z_top - fr.sole) / U:.3f}")
    return b.build(coll, [mats["steel"], mats["steel_trim"]], 2.2)


def build_horned_helm(fr, coll, mats, lm):
    m = {"bronze": mats["bronze"], "bronze_trim": mats["bronze_trim"]}
    ob = A.build_helmet(fr, coll, m, lm, "bronze", "HornedHelm", nasal=True)
    hd = Head(fr)
    b = Build(fr, "HornedHelm_Horns")
    zh = hd.brow + 0.030 * U
    R = hd.section(lambda a: zh, A.HELMET_OFF * MM, 72)
    for sgn in (1.0, -1.0):
        a = sgn * D(88)
        j = int((a + math.pi) / (2 * math.pi) * 72) % 72
        out = dirh(a)
        p0 = Vector((hd.cx, hd.cy, zh)) + out * (R[j] - 3.0 * MM)
        up = Vector((0, 0, 1))
        fwd = Vector((0, -1, 0))
        path = bezier(p0, p0 + out * 0.045 * U + up * 0.004 * U,
                      p0 + out * 0.075 * U + up * 0.045 * U + fwd * 0.004 * U,
                      p0 + out * 0.060 * U + up * 0.095 * U + fwd * 0.030 * U, 20)
        b.add(tube_bm(path, lambda t: 0.017 * U * (1 - t) ** 0.85 + 0.0012 * U, sides=12), bone="mixamorig:Head")
        # a bronze ring where the horn meets the helm
        rp = [p0 + out * 0.010 * U * 0.0 + (out * 0.006 * U)]
        ring_path = [path[1].lerp(path[2], 0.0), path[2]]
        b.add(tube_bm(ring_path, 0.019 * U, sides=12), bone="mixamorig:Head", mat=1)
    b.build(coll, [mats["horn"], mats["bronze_trim"]])
    return ob


def hood_shell(fr, hd, clear, face_half, face_top, face_bottom, point=0.0, mantle=(0.030, 0.012),
               mantle_out=0.012):
    """A hood or a coif: a bowl round the head with the face open, going
    on down over the neck and out over the base of the neck (its mantle).
    Returns (bmesh, weights)."""
    c = Vector((hd.cx, hd.cy, hd.eye_z + 0.020 * U))
    K, J = 30, 72
    P = hd.dome(c, clear, K=K, J=J, th_max=D(140))
    if point > 0:
        # the hood's point at the back of the crown
        for k in range(K + 1):
            for j in range(J):
                ph = 2 * math.pi * j / J
                back = max(0.0, -math.cos(ph)) ** 3
                th = D(140) * k / K
                g = math.exp(-((th - D(55)) / D(30)) ** 2) * back
                P[k, j] += np.array([0.0, 1.0, 0.35]) * point * g
    rows = [list(map(Vector, P[k])) for k in range(K + 1)]
    # down from the bowl's lowest ring over the neck to its base, and out
    # over the top of the shoulders (where they rise farther out than the
    # mantle reaches, its edge climbs them, as a necklace's does)
    neck = hd.neck
    zf, zb = neck.z - mantle[0] * U, neck.z - mantle[1] * U
    zs = lambda a: zb + (zf - zb) * (0.5 + 0.5 * math.cos(a)) ** 1.5
    reach = lambda a: (0.058 + 0.014 * abs(math.cos(a)) + mantle_out) * U
    Pb, _Nb = W.ring_on_body(fr, (neck.x, neck.y - 0.004 * U), zs, J, clear + mantle_out * U, reach)
    Pb = W.smooth_loop(Pb, 8)
    last = rows[-1]
    n_m = 7
    for i in range(1, n_m + 1):
        t = i / n_m
        ring = []
        for j, p in enumerate(last):
            q = p.lerp(Pb[j], t)
            axis = Vector((neck.x, neck.y, q.z))
            out = Vector((q.x - axis.x, q.y - axis.y, 0.0))
            out = out.normalized() if out.length > 1e-6 else dirh(2 * math.pi * j / J)
            # a little fuller between the bowl and the edge, as cloth falls
            q = q + out * (0.006 * U * math.sin(math.pi * t))
            loc, nrm, _i, _d = fr.bvh.find_nearest(q)
            if loc is not None:
                h = (q - loc).dot(out)
                if h < clear * 0.8:
                    q = q + out * (clear * 0.8 - h)
            ring.append(q)
        rows.append(ring)
    ctr = c

    def keep(k, j, q):
        ph = ang_of(q.x - ctr.x, q.y - ctr.y)
        if abs(ph) < face_half and face_bottom < q.z < face_top:
            # the face's oval: narrower towards its top and bottom
            mid = (face_top + face_bottom) / 2
            half = (face_top - face_bottom) / 2
            s = (q.z - mid) / half
            return abs(ph) > face_half * math.sqrt(max(0.0, 1 - s ** 4))
        return True

    bm = grid_bm([[tuple(p) for p in r] for r in rows], keep=keep)
    # the open edge: smooth it a little
    for _ in range(4):
        for v in [v for v in bm.verts if v.is_boundary]:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                v.co = v.co * 0.5 + (nb[0].co + nb[1].co) * 0.25
    P = bm_points(bm)
    # rigid with the head down to its base; under it like the skin of the
    # neck and the shoulders under it
    Wn = A.restricted(fr, P, lambda n: n.startswith(("mixamorig:Neck", "mixamorig:Spine2",
                                                      "mixamorig:LeftShoulder", "mixamorig:RightShoulder")),
                      "mixamorig:Neck")
    hw = np.clip((P[:, 2] - (hd.head.z - 0.004 * U)) / (0.022 * U), 0.0, 1.0)
    Wh = rigid(fr, len(P), "mixamorig:Head")
    Wt = hw[:, None] * Wh + (1 - hw)[:, None] * Wn
    Wt = A.smooth_weights(bm, Wt, 6)
    return bm, Wt


def build_chain_coif(fr, coll, mats, lm):
    hd = Head(fr)
    bm, Wt = hood_shell(fr, hd, 18.0 * MM, D(52), hd.brow + 0.012 * U, hd.chin + 0.010 * U,
                        mantle=(0.032, 0.014), mantle_out=0.010)
    A.edge_band(bm, A.TRIM_MM * MM)
    b = Build(fr, "ChainCoif")
    b.add(bm, Wt)
    return b.build(coll, [mats["mail"], mats["mail_brass"]], 2.0)


def build_hood(fr, coll, mats, lm):
    hd = Head(fr)
    bm, Wt = hood_shell(fr, hd, 28.0 * MM, D(58), hd.brow + 0.030 * U, hd.chin - 0.002 * U,
                        point=0.045 * U, mantle=(0.055, 0.030), mantle_out=0.022)
    A.edge_band(bm, 6.0 * MM)
    b = Build(fr, "Hood")
    b.add(bm, Wt)
    return b.build(coll, [mats["hood"], mats["hood_lining"]], 2.2)


def band_rows(hd, z_of, clear, heights, J=96, grow=None):
    """Rings of a band round the head: one per height (units over z_of)."""
    base = hd.section(z_of, clear, J)
    base = smooth_round(base, 4)
    rows = []
    for h in heights:
        rows.append(hd.ring(base, lambda a, h=h: z_of(a) + (h(a) if callable(h) else h),
                            grow=(grow(h) if grow else 0.0)))
    return rows, base


def build_crown(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.034 * U
    z_of = tilt(z0, back=-0.006 * U)
    J = 96
    n_pt = 8

    def spike(a):
        s = ((a + math.pi) / (2 * math.pi) * n_pt) % 1.0
        return 0.026 * U * (1 - abs(2 * s - 1)) ** 1.6

    rows, base = band_rows(hd, z_of, 19.0 * MM, [0.0, 0.008 * U, 0.018 * U,
                                                 lambda a: 0.020 * U + 0.5 * spike(a),
                                                 lambda a: 0.020 * U + spike(a)], J,
                           grow=lambda h: 0.0)
    for k in range(len(rows)):
        rows[k] = [p + dirh(ang_of(p.x - hd.cx, p.y - hd.cy)) * (0.6 * MM * k) for p in rows[k]]
    b = Build(fr, "Crown")
    b.add(rows_bm(rows), bone="mixamorig:Head")
    # gems round the band, one under each point, and a ball on each tip
    for i in range(n_pt):
        a = -math.pi + 2 * math.pi * (i + 0.5) / n_pt
        j = int((a + math.pi) / (2 * math.pi) * J) % J
        d = dirh(a)
        c = Vector((hd.cx, hd.cy, z_of(a) + 0.010 * U)) + d * (base[j] + 3.0 * MM)
        M = frame3(d.cross(Vector((0, 0, 1))), Vector((0, 0, 1)), d)
        b.add(sphere_bm(c, 0.0042 * U, (1, 1, 0.55), 2, M), bone="mixamorig:Head", mat=1)
        tip = Vector((hd.cx, hd.cy, z_of(a) + 0.020 * U + spike(a) + 0.002 * U)) + d * (base[j] + 2.4 * MM)
        b.add(sphere_bm(tip, 0.0028 * U), bone="mixamorig:Head", mat=0)
    return b.build(coll, [mats["crown"], mats["crown_gem"]], 1.6)


def build_circlet(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.026 * U
    z_of = tilt(z0, back=-0.004 * U)
    J = 96

    def clear(a):
        return 3.0 * MM + 13.0 * MM * W.smoothstep(D(25), D(80), abs(a))

    def dip(a):
        # the band dips into a point over the middle of the brow
        return -0.010 * U * math.exp(-(a / D(10)) ** 2)

    base = smooth_round(hd.section(z_of, clear, J), 4)
    rows = [hd.ring(base, lambda a: z_of(a) + dip(a)), hd.ring(base, lambda a: z_of(a) + 0.006 * U + 0.4 * dip(a))]
    b = Build(fr, "Circlet")
    b.add(rows_bm(rows), bone="mixamorig:Head")
    j0 = J // 2
    d = dirh(0.0)
    c = Vector((hd.cx, hd.cy, z_of(0.0) + dip(0.0) + 0.002 * U)) + d * (base[j0] + 2.5 * MM)
    M = frame3(Vector((1, 0, 0)), Vector((0, 0, 1)), d)
    b.add(sphere_bm(c, 0.0050 * U, (0.75, 1.0, 0.45), 2, M), bone="mixamorig:Head", mat=1)
    return b.build(coll, [mats["circlet"], mats["circlet_gem"]], 1.4)


def build_flower_crown(fr, coll, mats, lm):
    hd = Head(fr)
    z0 = hd.brow + 0.030 * U
    z_of = tilt(z0, back=-0.016 * U)
    J = 96
    base = smooth_round(hd.section(z_of, 17.0 * MM, J), 4)
    ring = hd.ring(base, z_of)
    b = Build(fr, "FlowerCrown")
    b.add(tube_bm(ring + [ring[0]], 2.6 * MM, sides=6, cap_ends=False), bone="mixamorig:Head", mat=0)
    rng = np.random.default_rng(7)
    up = Vector((0, 0, 1))
    # leaves all round, flowers over the front and sides
    for i in range(28):
        j = int(i * J / 28) % J
        p = ring[j]
        d = dirh(ang_of(p.x - hd.cx, p.y - hd.cy))
        tng = up.cross(d).normalized()
        lean = tng * (1 if i % 2 else -1)
        M = frame3(lean, d, lean.cross(d)) if False else frame3(tng, (up * 0.4 + d).normalized(), d)
        b.add(sphere_bm(p + lean * 0.006 * U + up * (0.002 * U if i % 2 else -0.002 * U),
                        0.0075 * U, (1.0, 0.45, 0.16), 1, M), bone="mixamorig:Head", mat=0)
    for i in range(11):
        a = -D(150) + D(300) * i / 10
        j = int((a + math.pi) / (2 * math.pi) * J) % J
        p = ring[j]
        d = dirh(a)
        tng = up.cross(d).normalized()
        c = p + d * 3.0 * MM + up * (0.003 * U * float(rng.uniform(-1, 1)))
        M = frame3(tng, up, d)
        for k in range(5):
            th = 2 * math.pi * k / 5 + float(rng.uniform(0, 1))
            off = (tng * math.cos(th) + up * math.sin(th)) * 0.0055 * U
            Mp = frame3(tng * math.cos(th) + up * math.sin(th), d.cross(tng * math.cos(th) + up * math.sin(th)), d)
            b.add(sphere_bm(c + off, 0.0055 * U, (1.0, 0.7, 0.3), 1, Mp), bone="mixamorig:Head", mat=1)
        b.add(sphere_bm(c + d * 1.5 * MM, 0.0030 * U, (1, 1, 0.6), 1, M), bone="mixamorig:Head", mat=2)
    return b.build(coll, [mats["leaf"], mats["petal"], mats["flower_heart"]])


# ================================================================== on the face
def face_bvh(fr):
    """The face as it is seen from in front: the skin, the caps in its cuts,
    the eyes, the straight nose and the round ears (armature space)."""
    verts, tris = [], []

    def add(ob):
        if ob is None:
            return
        Am = fr.arm.matrix_world.inverted() @ ob.matrix_world
        me = ob.data
        me.calc_loop_triangles()
        base = len(verts)
        verts.extend(tuple(Am @ v.co) for v in me.vertices)
        tris.extend(tuple(base + i for i in t.vertices) for t in me.loop_triangles)

    for name in (fr.body.name, "Body_Caps", "Eye_Hazel.L", "Eye_Hazel.R", "Nose_Straight", "Ears_Round"):
        add(bpy.data.objects.get(name))
    return BVHTree.FromPolygons(verts, tris, all_triangles=True)


def cast_front(fb, x, z, far=-0.4 * U):
    """Where a ray from in front at (x, z) meets the face (its y), or None."""
    hit, _n, _i, _d = fb.ray_cast(Vector((x, far, z)), Vector((0, 1, 0)))
    return hit.y if hit is not None else None


def front_in_disc(fb, x, z, r, n=9):
    """The most forward point of the face within r of (x, z), seen from in front."""
    best = None
    for i in range(n):
        for j in range(n):
            dx, dz = (2 * i / (n - 1) - 1) * r, (2 * j / (n - 1) - 1) * r
            if dx * dx + dz * dz > r * r:
                continue
            y = cast_front(fb, x + dx, z + dz)
            if y is not None and (best is None or y < best):
                best = y
    return best


def disc_ring(c, r, axis_y=True, n=32, sx=1.0, sz=1.0):
    return [c + Vector((r * sx * math.cos(2 * math.pi * j / n), 0.0, r * sz * math.sin(2 * math.pi * j / n)))
            for j in range(n)]


def head_strap(hd, a0, a1, z_of, clear, width, n=60, J=96):
    """A strap round the head from angle a0 the long way round (through the
    back) to a1, at heights z_of(a), `clear` (or clear(a)) off the head:
    two rows of points."""
    R = hd.section(z_of, clear, J)
    R = smooth_round(R, 3)
    span = (a1 - a0) % (2 * math.pi)
    if span < math.pi:
        span = 2 * math.pi - span
    rows = ([], [])
    for i in range(n + 1):
        a = a0 + span * i / n
        a = (a + math.pi) % (2 * math.pi) - math.pi
        f = (a + math.pi) / (2 * math.pi) * J - 0.5
        j0 = int(math.floor(f)) % J
        j1 = (j0 + 1) % J
        w = f - math.floor(f)
        r = R[j0] * (1 - w) + R[j1] * w
        p = Vector((hd.cx, hd.cy, z_of(a))) + dirh(a) * r
        rows[0].append(p - Vector((0, 0, width / 2)))
        rows[1].append(p + Vector((0, 0, width / 2)))
    return list(rows)


def build_brass_goggles(fr, coll, mats, lm):
    """Two brass lens tubes over the eyes, a bridge over the nose, a strap
    round the back of the head (over the hair)."""
    hd = Head(fr)
    fb = face_bvh(fr)
    b = Build(fr, "BrassGoggles")
    rl, depth = 0.0150 * U, 0.011 * U
    sides = {}
    for side in ("L", "R"):
        e = hd.eyes[side]
        y0 = front_in_disc(fb, e.x, e.z, rl + 0.003 * U) - 0.8 * MM
        rows = []
        for y, r in ((y0, rl * 1.10), (y0 - depth * 0.4, rl * 1.02), (y0 - depth, rl)):
            rows.append(disc_ring(Vector((e.x, y, e.z)), r))
        b.add(grid_bm(rows), bone="mixamorig:Head", mat=1)
        tv, tf = W.torus(rl * 1.02, 1.5 * MM, 32, 8)
        M = W.frame_matrix(Vector((e.x, y0 - depth, e.z)), Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, 1, 0)))
        bm = bmesh.new()
        vv = [bm.verts.new(M @ p) for p in tv]
        for f in tf:
            bm.faces.new([vv[i] for i in f])
        b.add(bm, bone="mixamorig:Head", mat=1)
        lens = disc_ring(Vector((e.x, y0 - depth + 1.2 * MM, e.z)), rl)
        b.add(grid_bm([lens], cap=Vector((e.x, y0 - depth + 0.4 * MM, e.z))), bone="mixamorig:Head", mat=2)
        sides[side] = (e, y0)
    (eL, yL), (eR, yR) = sides["L"], sides["R"]
    nose_y = front_in_disc(fb, (eL.x + eR.x) / 2, (eL.z + eR.z) / 2 + 0.004 * U, 0.006 * U)
    p0 = Vector((eR.x + rl * 0.95, yR - depth * 0.6, eR.z + 0.003 * U))
    p1 = Vector((eL.x - rl * 0.95, yL - depth * 0.6, eL.z + 0.003 * U))
    mid = Vector(((p0.x + p1.x) / 2, min(nose_y - 3.0 * MM, (p0.y + p1.y) / 2), (p0.z + p1.z) / 2 + 0.002 * U))
    b.add(tube_bm(bezier(p0, p0.lerp(mid, 0.6), p1.lerp(mid, 0.6), p1, 10), 1.6 * MM, 8), bone="mixamorig:Head", mat=1)
    # the strap: from the outside of one lens round the back to the other
    ez = (eL.z + eR.z) / 2
    aL = ang_of(eL.x + rl - hd.cx, yL - depth * 0.5 - hd.cy)
    aR = ang_of(eR.x - rl - hd.cx, yR - depth * 0.5 - hd.cy)
    z_of = lambda a: ez + 0.020 * U * max(0.0, -math.cos(a)) ** 1.2
    clear = lambda a: 2.5 * MM + 10.0 * MM * W.smoothstep(D(60), D(115), abs(a))
    rows = head_strap(hd, aL, aR, z_of, clear, 0.010 * U)
    b.add(grid_bm(rows, closed=False), bone="mixamorig:Head", mat=0)
    return b.build(coll, [mats["goggle_strap"], mats["goggle_brass"], mats["goggle_lens"]], 1.2)


def lay_on_face(fb, pts, lift, fallback=None):
    """Points (x, z given; y found) laid `lift` (a number or lift(x)) in front of the face."""
    out = []
    for x, z in pts:
        y = cast_front(fb, x, z)
        if y is None:
            y = fallback
        l = lift(x) if callable(lift) else lift
        out.append(Vector((x, (y if y is not None else 0.0) - l, z)))
    return out


def build_eyepatch(fr, coll, mats, lm):
    """A leather patch over her right eye, a strap from it round the back of
    the head and across the brow."""
    hd = Head(fr)
    fb = face_bvh(fr)
    e = hd.eyes["R"]
    rx, rz = 0.020 * U, 0.016 * U
    rings = []
    n = 32
    for s in (1.0, 0.75, 0.5, 0.25):
        pts = [(e.x + s * rx * math.cos(2 * math.pi * j / n), e.z + 0.001 * U + s * rz * math.sin(2 * math.pi * j / n))
               for j in range(n)]
        rings.append(lay_on_face(fb, pts, 2.2 * MM + 0.004 * U * (1 - s * s), fallback=e.y - 0.02 * U))
    # never dipping into the socket: no point behind the line between its rim's
    rim_y = min(p.y for p in rings[0])
    for k, ring in enumerate(rings):
        for p in ring:
            p.y = min(p.y, rim_y + 0.002 * U - 0.004 * U * (k / 3))
    centre = Vector((e.x, rim_y - 0.004 * U, e.z + 0.001 * U))
    b = Build(fr, "Eyepatch")
    b.add(grid_bm(rings, cap=centre), bone="mixamorig:Head", mat=0)
    ap = ang_of(e.x - hd.cx, e.y - 0.02 * U - hd.cy)
    a0 = ap - D(24)
    a1 = ap + D(24)
    z_of = lambda a: e.z + 0.004 * U + 0.040 * U * (1 - math.cos(a - ap)) / 2
    clear = lambda a: 2.5 * MM + 10.0 * MM * W.smoothstep(D(50), D(110), abs(a))
    rows = head_strap(hd, a0, a1, z_of, clear, 0.0065 * U)
    b.add(grid_bm(rows, closed=False), bone="mixamorig:Head", mat=1)
    return b.build(coll, [mats["patch"], mats["patch_strap"]], 1.2)


def build_masquerade_mask(fr, coll, mats, lm):
    """A silk mask over the eyes and the bridge of the nose, its outer ends
    swept up into points, gold at its edges, tied with a ribbon behind."""
    hd = Head(fr)
    fb = face_bvh(fr)
    eL, eR = hd.eyes["L"], hd.eyes["R"]
    ez = (eL.z + eR.z) / 2
    cx = (eL.x + eR.x) / 2
    X = 0.047 * U
    nx, nz = 47, 31
    xs = [cx - X + 2 * X * i / (nx - 1) for i in range(nx)]
    zs = [ez - 0.024 * U + 0.060 * U * k / (nz - 1) for k in range(nz)]

    def top(x):
        u = min(abs(x - cx) / X, 1.0)
        return ez + 0.012 * U + 0.022 * U * u ** 3

    def bot(x):
        u = min(abs(x - cx) / X, 1.0)
        return ez - 0.016 * U + 0.016 * U * u ** 2.2 + 0.010 * U * math.exp(-((x - cx) / (0.0095 * U)) ** 2)

    def hole(x, z):
        for e in (eL, eR):
            if ((x - e.x) / (0.0112 * U)) ** 2 + ((z - e.z - 0.0008 * U) / (0.0066 * U)) ** 2 < 1.0:
                return True
        return False

    lift = lambda x: 2.0 * MM + 3.0 * MM * math.exp(-((x - cx) / (0.012 * U)) ** 2)
    P = []
    for z in zs:
        row = lay_on_face(fb, [(x, z) for x in xs], lift, fallback=hd.cy + 0.1 * U)
        P.append(row)
    # where a ray missed the face (past the temples), carry the row's last good depth
    for k in range(nz):
        for i in range(nx):
            q = P[k][i]
            if q.y > hd.cy + 0.02 * U:          # missed: no face there
                ref = P[k][i - 1] if i > nx // 2 else P[k][min(i + 1, nx - 1)]
                q.y = ref.y
    # ... and never sweeping back faster than the side of a face does: a ray
    # that slipped past the temple onto the side of the head (a narrower
    # face) would otherwise drag the point of a wing back to the ear
    dx = 2 * X / (nx - 1)
    for k in range(nz):
        c = nx // 2
        for i in range(c + 1, nx):
            P[k][i].y = min(P[k][i].y, P[k][i - 1].y + 1.4 * dx)
        for i in range(c - 1, -1, -1):
            P[k][i].y = min(P[k][i].y, P[k][i + 1].y + 1.4 * dx)
    def keep(k, j, c):
        return bot(c.x) < c.z < top(c.x) and not hole(c.x, c.z)

    bm = grid_bm(P, closed=False, keep=keep)
    for _ in range(3):
        for v in [v for v in bm.verts if v.is_boundary]:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                v.co = v.co * 0.5 + (nb[0].co + nb[1].co) * 0.25
    A.edge_band(bm, 2.6 * MM)
    b = Build(fr, "MasqueradeMask")
    b.add(bm, bone="mixamorig:Head")
    # the ribbon: from the mask's outer edges round the back of the head
    aL = ang_of(cx + X * 0.92 - hd.cx, hd.front + 0.030 * U - hd.cy)
    aR = ang_of(cx - X * 0.92 - hd.cx, hd.front + 0.030 * U - hd.cy)
    z_of = lambda a: ez + 0.004 * U + 0.006 * U * max(0.0, -math.cos(a))
    clear = lambda a: 3.0 * MM + 9.0 * MM * W.smoothstep(D(60), D(115), abs(a))
    rows = head_strap(hd, aL, aR, z_of, clear, 0.006 * U)
    b.add(grid_bm(rows, closed=False), bone="mixamorig:Head", mat=2)
    return b.build(coll, [mats["mask"], mats["mask_trim"], mats["mask_ribbon"]], 1.0)


def build_monocle(fr, coll, mats, lm):
    hd = Head(fr)
    fb = face_bvh(fr)
    e = hd.eyes["L"]
    r = 0.0118 * U
    y = front_in_disc(fb, e.x, e.z, r + 0.001 * U) - 1.6 * MM
    c = Vector((e.x, y, e.z + 0.001 * U))
    b = Build(fr, "Monocle")
    tv, tf = W.torus(r, 1.1 * MM, 40, 8)
    M = W.frame_matrix(c, Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, 1, 0)))
    bm = bmesh.new()
    vv = [bm.verts.new(M @ p) for p in tv]
    for f in tf:
        bm.faces.new([vv[i] for i in f])
    b.add(bm, bone="mixamorig:Head", mat=0)
    b.add(grid_bm([disc_ring(c + Vector((0, 0.3 * MM, 0)), r)], cap=c + Vector((0, -0.2 * MM, 0))),
          bone="mixamorig:Head", mat=1)
    # a little loop for its chain at the outside of the rim
    tv, tf = W.torus(1.6 * MM, 0.5 * MM, 12, 6)
    M = W.frame_matrix(c + Vector((r + 1.6 * MM, 0, -0.004 * U)), Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))
    bm = bmesh.new()
    vv = [bm.verts.new(M @ p) for p in tv]
    for f in tf:
        bm.faces.new([vv[i] for i in f])
    b.add(bm, bone="mixamorig:Head", mat=0)
    return b.build(coll, [mats["monocle"], mats["monocle_lens"]])


# ================================================================== round the neck
NECKWEAR = lambda n: n.startswith(("mixamorig:Spine", "mixamorig:Neck", "mixamorig:LeftShoulder",
                                   "mixamorig:RightShoulder"))


def neck_weights(fr, bm, allow=NECKWEAR, iters=4):
    P = bm_points(bm)
    Wt = A.restricted(fr, P, allow, "mixamorig:Neck")
    return A.smooth_weights(bm, Wt, iters) if iters else Wt


def chain_loop(fr, front_dz, back_dz, lift, reach_extra=0.0, n=72):
    """A loop round the base of the neck (like the necklace's chain): its
    front front_dz under the neck's root, its back back_dz over it."""
    neck = bone_pt(fr, "mixamorig:Neck")
    front_z, back_z = neck.z - front_dz * U, neck.z + back_dz * U
    zs = lambda a: back_z + (front_z - back_z) * (0.5 + 0.5 * math.cos(a)) ** 1.5
    reach = lambda a: (0.052 + 0.012 * abs(math.cos(a)) + reach_extra) * U
    P, N = W.ring_on_body(fr, (neck.x, neck.y - 0.004 * U), zs, n, lift, reach)
    P = W.smooth_loop(P, 12)
    Q = []
    for p in P:
        loc, nrm, _i, d = fr.bvh.find_nearest(p)
        out = (p - loc).normalized() if (p - loc).length > 1e-6 else Vector((0, -1, 0))
        Q.append(loc + out * lift)
    return Q


def build_gorget(fr, coll, mats, lm):
    """Plate round the neck in lames, from under the jaw down over the top
    of the chest and the shoulders, each lame standing a little further out."""
    neck = bone_pt(fr, "mixamorig:Neck")
    head = bone_pt(fr, "mixamorig:Head")
    J = 72
    n = 9
    rows = []
    for i in range(n + 1):
        t = i / n
        zf = (head.z - 0.016 * U) + ((neck.z - 0.030 * U) - (head.z - 0.016 * U)) * t
        zb = (head.z - 0.004 * U) + ((neck.z - 0.002 * U) - (head.z - 0.004 * U)) * t
        zs = lambda a, zf=zf, zb=zb: zb + (zf - zb) * (0.5 + 0.5 * math.cos(a)) ** 1.5
        lift = (8.0 + 12.0 * t ** 1.6 + 2.5 * (i // 3)) * MM
        reach = lambda a, t=t, lift=lift: (0.036 + 0.020 * t + 0.008 * abs(math.cos(a))) * U + lift
        P, _N = W.ring_on_body(fr, (neck.x, neck.y - 0.004 * U), zs, J, lift, reach)
        rows.append(W.smooth_loop(P, 6))
    bm = grid_bm(rows, mat_of=lambda k, j: 1 if k in (0, 2, 5, 8) else 0)
    b = Build(fr, "Gorget")
    Wt = neck_weights(fr, bm)
    b.add(bm, Wt)
    return b.build(coll, [mats["steel"], mats["steel_trim"]], 2.0)


def build_amulet(fr, coll, mats, lm):
    """A gold chain to the breastbone, a medallion on it with a gem."""
    r_chain = 1.3 * MM
    Q = chain_loop(fr, 0.060, 0.004, r_chain + 9.0 * MM, reach_extra=0.012)
    b = Build(fr, "Amulet")
    bm = tube_bm(Q + [Q[0]], r_chain, sides=6, cap_ends=False)
    b.add(bm, neck_weights(fr, bm, iters=2), mat=0)
    front = min(Q, key=lambda q: q.z)
    loc, nrm, _i, _d = fr.bvh.find_nearest(front - Vector((0, 0, 0.016 * U)))
    if nrm.y > 0:
        nrm = -nrm
    c = loc + nrm * 12.0 * MM
    up = Vector((0, 0, 1))
    side = up.cross(nrm).normalized()
    up = nrm.cross(side).normalized()
    R = 0.0150 * U
    rows = [[c + (side * math.cos(t) + up * math.sin(t)) * R - nrm * 1.2 * MM for t in ring_angles(36)],
            [c + (side * math.cos(t) + up * math.sin(t)) * R + nrm * 1.2 * MM for t in ring_angles(36)],
            [c + (side * math.cos(t) + up * math.sin(t)) * R * 0.82 + nrm * 1.8 * MM for t in ring_angles(36)]]
    bm = grid_bm(rows, cap=c + nrm * 2.0 * MM)
    back = grid_bm([rows[0]], cap=c - nrm * 1.4 * MM)
    b.add(bm, bone="mixamorig:Spine2", mat=0)
    b.add(back, bone="mixamorig:Spine2", mat=0)
    M = frame3(side, up, nrm)
    b.add(sphere_bm(c + nrm * 2.4 * MM, 0.0062 * U, (1, 1, 0.5), 2, M), bone="mixamorig:Spine2", mat=1)
    tv, tf = W.torus(1.8 * MM, 0.6 * MM, 12, 6)
    Mb = W.frame_matrix(front.lerp(c + up * R, 0.5), nrm, up, side)
    bm = bmesh.new()
    vv = [bm.verts.new(Mb @ p) for p in tv]
    for f in tf:
        bm.faces.new([vv[i] for i in f])
    b.add(bm, bone="mixamorig:Spine2", mat=0)
    return b.build(coll, [mats["gold"], mats["amulet_gem"]])


def ring_angles(n):
    return [2 * math.pi * i / n for i in range(n)]


def build_choker(fr, coll, mats, lm):
    neck = bone_pt(fr, "mixamorig:Neck")
    zc = neck.z + 0.014 * U
    rows = []
    for dz in (-0.0065 * U, 0.0065 * U):
        P, _N = W.ring_on_body(fr, (neck.x, neck.y - 0.002 * U), lambda a, dz=dz: zc + dz, 72, 1.8 * MM)
        rows.append(W.smooth_loop(P, 4))
    bm = grid_bm(rows)
    b = Build(fr, "Choker")
    allow = lambda n: n.startswith(("mixamorig:Neck", "mixamorig:Spine2"))
    b.add(bm, neck_weights(fr, bm, allow, 2), mat=0)
    front = min(rows[0] + rows[1], key=lambda q: q.y)
    c = Vector((0.0, front.y - 1.5 * MM, zc))
    M = frame3(Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, -1, 0)))
    cam = sphere_bm(c, 0.0068 * U, (0.8, 1.0, 0.35), 2, M)
    b.add(cam, neck_weights(fr, cam, allow, 0), mat=1)
    return b.build(coll, [mats["choker"], mats["cameo"]], 1.4)


def build_scarf(fr, coll, mats, lm):
    """A knitted scarf wound twice round the neck, its two ends hanging down
    the front of the chest."""
    r = 0.0105 * U
    b = Build(fr, "Scarf")
    loops = [chain_loop(fr, 0.010, 0.012, r + 9.0 * MM, reach_extra=0.012),
             chain_loop(fr, 0.026, 0.002, r + 15.0 * MM, reach_extra=0.022)]
    for Q in loops:
        bm = tube_bm(Q + [Q[0]], r, sides=10, cap_ends=False)
        b.add(bm, neck_weights(fr, bm), mat=0)
    knot = min(loops[1], key=lambda q: q.z)
    ends = []
    for k, (dx, length, drift) in enumerate(((0.020, 0.150, 0.010), (-0.008, 0.125, -0.006))):
        path = []
        n = 14
        for i in range(n):
            t = i / (n - 1)
            x = knot.x + dx * U + drift * U * t
            z = knot.z - 0.004 * U - length * U * t
            y = cast_front(fr.bvh, x, z)
            y = (y if y is not None else knot.y) - (16.0 + 3.0 * k) * MM - 0.004 * U * math.sin(math.pi * t)
            path.append(Vector((x, y, z)))
        bm = surface_ribbon(fr, path, 0.034 * U, (16.0 + 3.0 * k) * MM)
        for f in bm.faces:
            if min(v.co.z for v in f.verts) < path[-1].z + 0.020 * U:
                f.material_index = 1
        Wt = A.restricted(fr, bm_points(bm), lambda n: n.startswith(("mixamorig:Spine", "mixamorig:Neck")),
                          "mixamorig:Spine2")
        b.add(bm, A.smooth_weights(bm, Wt, 4))
    return b.build(coll, [mats["scarf"], mats["scarf_stripe"]], 3.0)


# ================================================================== on the ears
def lobes(fr):
    """Where each earring pierces: a little up and in from the bottom of the
    round ear's lobe (as the hoops do)."""
    ears = bpy.data.objects.get("Ears_Round")
    Am = fr.arm.matrix_world.inverted() @ ears.matrix_world
    pts = [Am @ v.co for v in ears.data.vertices]
    out = {}
    for sgn in (1, -1):
        side = [p for p in pts if p.x * sgn > 0]
        lobe = min(side, key=lambda p: p.z)
        out[sgn] = lobe + Vector((-sgn * 0.25, -0.1, 0.45)) * (MM * 10)
    return out


def build_gem_studs(fr, coll, mats, lm):
    b = Build(fr, "GemStuds")
    for sgn, p in lobes(fr).items():
        x = Vector((sgn, 0, 0))
        c = p + x * 2.2 * MM
        M = frame3(Vector((0, 1, 0)), Vector((0, 0, 1)), x)
        b.add(sphere_bm(c, 0.0046 * U, (1, 1, 0.6), 2, M), bone="mixamorig:Head", mat=0)
        tv, tf = W.torus(0.0046 * U, 0.7 * MM, 16, 6)
        Mt = W.frame_matrix(p + x * 1.6 * MM, Vector((0, 1, 0)), Vector((0, 0, 1)), x)
        bm = bmesh.new()
        vv = [bm.verts.new(Mt @ q) for q in tv]
        for f in tf:
            bm.faces.new([vv[i] for i in f])
        b.add(bm, bone="mixamorig:Head", mat=1)
    return b.build(coll, [mats["stud_gem"], mats["stud_setting"]])


def build_drop_earrings(fr, coll, mats, lm):
    b = Build(fr, "DropEarrings")
    for sgn, p in lobes(fr).items():
        x = Vector((sgn, 0, 0))
        tv, tf = W.torus(1.7 * MM, 0.5 * MM, 14, 6)
        Mt = W.frame_matrix(p - Vector((0, 0, 1.2 * MM)), Vector((0, 1, 0)), Vector((0, 0, 1)), x)
        bm = bmesh.new()
        vv = [bm.verts.new(Mt @ q) for q in tv]
        for f in tf:
            bm.faces.new([vv[i] for i in f])
        b.add(bm, bone="mixamorig:Head", mat=1)
        top = p - Vector((0, 0, 2.6 * MM)) + x * 0.6 * MM
        bot = top - Vector((0, 0, 0.011 * U))
        b.add(tube_bm([top, top.lerp(bot, 0.5), bot], 0.45 * MM, 6), bone="mixamorig:Head", mat=1)
        c = bot - Vector((0, 0, 0.0055 * U))
        M = frame3(Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
        drop = sphere_bm(c, 0.0042 * U, (0.8, 0.8, 1.35), 2, M)
        for v in drop.verts:
            # a drop: narrow at the top
            h = (v.co.z - c.z) / (0.0042 * U * 1.35)
            if h > 0:
                v.co.x = c.x + (v.co.x - c.x) * (1 - 0.6 * h)
                v.co.y = c.y + (v.co.y - c.y) * (1 - 0.6 * h)
        b.add(drop, bone="mixamorig:Head", mat=0)
    return b.build(coll, [mats["drop_gem"], mats["drop_gold"]])


# ================================================================== garments
LIMBS_END = ("mixamorig:Head", "mixamorig:LeftHand", "mixamorig:RightHand", "mixamorig:LeftLeg",
             "mixamorig:RightLeg", "mixamorig:LeftFoot", "mixamorig:RightFoot", "mixamorig:LeftToe",
             "mixamorig:RightToe")
TRUNK = lambda n: not any(k in n for k in ("Arm", "Hand", "Leg", "Foot", "Toe", "Head")) \
    and not A.is_face(n)


def torso_keep(fr, lm, hem, sleeves=None, v=None, collar=1.0):
    """keep(s, dom) for a garment on the trunk: from `hem` (standing height,
    or hem(s)) up to a round collar at the base of the neck (`collar` scales
    it), a V in front if v = (its bottom, its half width at the top);
    sleeves None (the arms' skin left out: armholes) or (upper, lower): how
    far down the upper arm and the forearm (0..1; lower None: no forearm)."""
    z_neck = A.std_z(fr, bone_pt(fr, "mixamorig:Neck"))
    neck_y = bone_pt(fr, "mixamorig:Neck").y / U
    arms = {s: (bone_pt(fr, f"mixamorig:{s}Arm"), bone_pt(fr, f"mixamorig:{s}ForeArm"),
                bone_pt(fr, f"mixamorig:{s}Hand")) for s in ("Left", "Right")}

    def keep(s, dom):
        if any(d.startswith(LIMBS_END) or A.is_face(d) for d in dom):
            return False
        if s.z < (hem(s) if callable(hem) else hem):
            return False
        ring = (s.x / (0.062 * collar)) ** 2 + ((s.y - neck_y) / (0.052 * collar)) ** 2 < 1.0
        nz = z_neck - 0.022 + 0.018 * W.smoothstep(-0.03, 0.03, s.y - neck_y)
        if ring and (s.z > nz or any(d.startswith("mixamorig:Neck") for d in dom)):
            return False
        if s.z > z_neck + 0.03:
            return False
        if v is not None and s.y < neck_y - 0.01 and s.z > v[0]:
            half = 0.004 + v[1] * (s.z - v[0]) / max(z_neck - v[0], 1e-6)
            if abs(s.x) < half:
                return False
        for side, (sh, el, wr) in arms.items():
            fore = any(d.startswith(f"mixamorig:{side}ForeArm") for d in dom)
            upper = any(d.startswith(f"mixamorig:{side}Arm") for d in dom)
            if sleeves is None:
                if fore or upper:
                    return False
                continue
            up, low = sleeves
            if fore:
                if low is None:
                    return False
                _r, t = A.radial(fr.arm_pt(s), el, wr)
                if t > low:
                    return False
            elif upper and (up < 1.0 or low is None):
                # (a full sleeve keeps all of the upper arm: its skin reaches
                # past the elbow's joint round the back of the elbow)
                _r, t = A.radial(fr.arm_pt(s), sh, el)
                if t > up:
                    return False
        return True

    return keep


def trunk_weights(fr, bm, iters=4):
    Wt = A.restricted(fr, bm_points(bm), TRUNK, "mixamorig:Spine1")
    return A.smooth_weights(bm, Wt, iters) if iters else Wt


def build_gambeson(fr, coll, mats, lm):
    keep = torso_keep(fr, lm, lm["crotch"] + 0.012, sleeves=(1.0, 0.93))
    bm = W.cut_shell(fr, "Gambeson", keep, offset_mm=12.0, relax=10)
    envelope(fr, bm, 12.0 * MM, steps=40, extra={"Arm": 14.0 * MM, "ForeArm": 13.0 * MM})
    A.edge_band(bm, 9.0 * MM)
    b = Build(fr, "Gambeson")
    b.add(bm, fr.weights_at(bm_points(bm)))
    return b.build(coll, [mats["gambeson"], mats["gambeson_trim"]], 3.0)


def front_points(bm_list, xs, zs):
    """Where rays from in front at (x, z) meet the shells in bm_list: [(point, normal)]."""
    trees = [BVHTree.FromBMesh(bm) for bm in bm_list]
    out = []
    for x, z in zip(xs, zs):
        best = None
        for t in trees:
            hit, nrm, _i, _d = t.ray_cast(Vector((x, -0.5 * U, z)), Vector((0, 1, 0)))
            if hit is not None and (best is None or hit.y < best[0].y):
                best = (hit, nrm if nrm.y < 0 else -nrm)
        out.append(best)
    return out


def buttons(fr, b, shells, zs, x=0.0, r=0.0034, mat=1, allow=TRUNK):
    for hit in front_points(shells, [x * U] * len(zs), [fr.arm_pt(Vector((0, 0, z))).z for z in zs]):
        if hit is None:
            continue
        p, n = hit
        M = frame3(Vector((1, 0, 0)), Vector((0, 0, 1)), n)
        sb = sphere_bm(p + n * 1.2 * MM, r * U, (1, 1, 0.45), 1, M)
        b.add(sb, A.restricted(fr, bm_points(sb), allow, "mixamorig:Spine1"), mat=mat)


def build_waistcoat(fr, coll, mats, lm):
    """A waistcoat over the bare arms: a V to the breastbone, armholes, the
    hem dipping to two points in front; five buttons down the front."""
    base = lm["crotch"] + 0.040

    def hem(s):
        if s.y > 0:
            return base
        return base - 0.022 * math.exp(-((abs(s.x) - 0.045) / 0.035) ** 2)

    keep = torso_keep(fr, lm, hem, sleeves=None, v=(0.732, 0.036))
    bm = W.cut_shell(fr, "Waistcoat", keep, offset_mm=8.0, relax=10)
    envelope(fr, bm, 8.0 * MM, steps=30)
    A.edge_band(bm, 5.0 * MM)
    b = Build(fr, "Waistcoat")
    shell = bm.copy()
    b.add(bm, trunk_weights(fr, bm))
    buttons(fr, b, [shell], [0.725 - 0.026 * i for i in range(5)], mat=2)
    shell.free()
    return b.build(coll, [mats["waistcoat"], mats["waistcoat_trim"], mats["button"]], 2.2)


def skirt_loft(fr, z_top, z_hem, off, J=72, K=20, keep=None, extra=None, legs_below_knee=False):
    """A skirt hanging from z_top to z_hem (standing heights) round the hips
    and both legs (armor's Loft: each section the convex hull of the skin
    there, off(t) mm out). Returns (bmesh, loft)."""
    hips = bone_pt(fr, "mixamorig:Hips")
    a = fr.arm_pt(Vector((0, 0, z_top)))
    b = fr.arm_pt(Vector((0, 0, z_hem)))
    a.x = b.x = hips.x
    a.y = b.y = hips.y
    bones = ("mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg", "jig_glute",
             "jig_belly") + (("mixamorig:LeftLeg", "mixamorig:RightLeg") if legs_below_knee else ())
    lo = A.Loft(fr, a, b, A.lin(0.0, 1.0, K + 1), A.ring(J), off, lambda d: d.startswith(bones),
                front=Vector((0, -1, 0)), smooth=3, closed=True, fill=True)

    def room(k, j):
        # more room behind for the seat (the glutes swing out as the hips
        # bend) and a little in front, most near the top
        t = lo.ts[k]
        c = math.cos(lo.angles[j])
        e = (13.0 * max(0.0, -c) + 5.0 * max(0.0, c)) * MM * math.sin(math.pi * min(1.0, 0.25 + t * 1.2))
        return e + (extra(k, j) if extra else 0.0)

    return lo.bmesh(keep=keep, extra=room), lo


def skirt_weights(fr, bm, lo, follow, split=0.05, start=0.0, full=0.5):
    """Hips at the top; towards the hem more and more with the thigh on its
    side, the middle of the front and the back between both thighs."""
    P = bm_points(bm)
    Wt = np.zeros((len(P), len(fr.wnames)))
    ih = fr.wnames.index("mixamorig:Hips")
    il = fr.wnames.index("mixamorig:LeftUpLeg")
    ir = fr.wnames.index("mixamorig:RightUpLeg")
    x0 = lo.a.x
    for i, p in enumerate(P):
        t = lo.t_of(Vector(p))
        f = follow * W.smoothstep(start, full, t)
        wl = W.smoothstep(-split * U, split * U, p[0] - x0)
        Wt[i, ih] = 1 - f
        Wt[i, il] = f * wl
        Wt[i, ir] = f * (1 - wl)
    return Wt


def build_robe(fr, coll, mats, lm):
    """A long robe: the body and wide sleeves of a shirt to the hips, then a
    full skirt to below the knee, gold at its edges."""
    # (its top runs on under the skirt to the crotch, so the skirt pulling away
    # from the hips in a wide stance shows more robe, not what is under it)
    top = W.garment_top(fr, "Robe", hem=lm["crotch"] - 0.008, sleeve_end=0.95, off_mm=10.0)
    A.edge_band(top, 8.0 * MM, only=lambda v: fr.std(v.co).z > 0.63)
    b = Build(fr, "Robe")
    b.add(top, fr.weights_at(bm_points(top)))
    sk, lo = skirt_loft(fr, 0.630, 0.300, lambda t: 14.0 + 56.0 * t ** 0.8, J=72, K=22, legs_below_knee=True)
    for f in sk.faces:
        if lo.t_of(f.calc_center_median()) > 0.94:
            f.material_index = 1
    b.add(sk, skirt_weights(fr, sk, lo, 0.9))
    return b.build(coll, [mats["robe"], mats["robe_trim"]], 2.0)


def build_frock_coat(fr, coll, mats, lm):
    """A long coat: fitted to the waist and buttoned, open below it, short
    in front and long tails behind, lined in red."""
    top = W.garment_top(fr, "FrockCoat", hem=0.615, sleeve_end=0.97, off_mm=11.0)
    A.edge_band(top, 6.0 * MM, only=lambda v: fr.std(v.co).z > 0.64)
    b = Build(fr, "FrockCoat")
    shell = top.copy()
    b.add(top, fr.weights_at(bm_points(top)))
    buttons(fr, b, [shell], [0.735 - 0.024 * i for i in range(5)], mat=2)
    shell.free()
    z0, z1 = 0.648, 0.270
    t_front = (z0 - 0.470) / (z0 - z1)
    gap = D(13)

    def keep(c):
        a = ang_of(c.x - lo_ref[0].a.x, c.y - lo_ref[0].a.y)
        t = lo_ref[0].t_of(c)
        if abs(a) < gap:
            return False
        return t <= t_front + (1.0 - t_front) * W.smoothstep(D(75), D(125), abs(a))

    lo_ref = [None]
    hips = bone_pt(fr, "mixamorig:Hips")
    a = fr.arm_pt(Vector((0, 0, z0)))
    bb = fr.arm_pt(Vector((0, 0, z1)))
    a.x = bb.x = hips.x
    a.y = bb.y = hips.y
    bones = ("mixamorig:Hips", "mixamorig:Spine", "mixamorig:LeftUpLeg", "mixamorig:RightUpLeg", "jig_glute",
             "jig_belly")
    lo = A.Loft(fr, a, bb, A.lin(0.0, 1.0, 21), A.ring(72), lambda t: 14.0 + 32.0 * t ** 0.9,
                lambda d: d.startswith(bones), front=Vector((0, -1, 0)), smooth=3, closed=True, fill=True)
    lo_ref[0] = lo
    sk = lo.bmesh(keep=keep)
    A.edge_band(sk, 6.0 * MM, only=lambda v: lo.t_of(v.co) > 0.03)
    b.add(sk, skirt_weights(fr, sk, lo, 0.85))
    return b.build(coll, [mats["coat"], mats["coat_lining"], mats["button"]], 2.4)


def build_breeches(fr, coll, mats, lm):
    """Breeches to just under the knee: the mail leggings' cut (the legs
    parting below a gusset, panels between touching thighs), a cloth off
    the skin, a band at the waist and at each knee."""
    knee = A.std_z(fr, bone_pt(fr, "mixamorig:LeftLeg"))
    low = knee - 0.030
    keep_off = A.MAIL_LEGS_OFF
    A.MAIL_LEGS_OFF = 7.0
    try:
        ob = A.build_chainmail_pants(fr, coll, {"mail": mats["breeches"], "mail_leather": mats["breeches_band"]},
                                     dict(lm, ankle=low - 0.034))
    finally:
        A.MAIL_LEGS_OFF = keep_off
    ob.name = "Breeches"
    ob.data.name = "Breeches"
    me = ob.data
    for p in me.polygons:
        if fr.std(p.center).z < low + 0.014:
            p.material_index = 1
    log(f"breeches: to {low:.3f} (knee {knee:.3f})")
    return ob


def build_pleated_skirt(fr, coll, mats, lm):
    z0, z1 = lm["hip_joint"] + 0.032, 0.410
    J = 64

    def pleat(k, j):
        t = k / 18
        return (1.5 + 3.5 * t) * MM * (1 if j % 2 else -1)

    sk, lo = skirt_loft(fr, z0, z1, lambda t: 12.0 + 34.0 * t ** 0.9, J=J, K=18, extra=pleat)
    for f in sk.faces:
        if lo.t_of(f.calc_center_median()) < 0.07:
            f.material_index = 1
    b = Build(fr, "PleatedSkirt")
    # wholly with the thighs from half way down, and each thigh's half to
    # near the middle: a lifted knee carries the skirt's front with it
    # instead of coming out through it
    b.add(sk, skirt_weights(fr, sk, lo, 1.0, split=0.025))
    return b.build(coll, [mats["skirt"], mats["skirt_band"]], 1.6)


# ================================================================== on the feet
FOOT = ("Foot", "Toe", "Leg")


def foot_shell(fr, name, keep, off_mm, env_mm=None, toe_mm=None, subdiv=1, relax=6):
    bm = W.cut_shell(fr, name, keep, offset_mm=off_mm, relax=relax, subdiv=subdiv)
    if env_mm:
        envelope(fr, bm, env_mm * MM, steps=60, extra={"Toe": (toe_mm or env_mm) * MM})
    return bm


def build_riding_boots(fr, coll, mats, lm):
    knee = A.std_z(fr, bone_pt(fr, "mixamorig:LeftLeg"))
    top = knee - 0.028

    def keep(s, dom):
        return s.z < top and any(d.startswith(("mixamorig:Left", "mixamorig:Right")) and
                                 any(k in d for k in FOOT) for d in dom)

    bm = foot_shell(fr, "RidingBoots", keep, 3.2, 3.6, 9.5)

    def mat_of(p):
        z = fr.std(p.center).z
        return 1 if z < 0.0045 else (2 if z > top - 0.024 else 0)

    return W.shell_object(fr, coll, "RidingBoots", bm, [mats["riding"], mats["sole"], mats["riding_cuff"]], 2.4,
                          mat_of=mat_of, same_side=True)


def build_sandals(fr, coll, mats, lm):
    ankle = lm["ankle"]
    ball = {s: A.std_z(fr, bone_pt(fr, f"mixamorig:{s}ToeBase")) for s in ("Left", "Right")}
    ball_y = {s: bone_pt(fr, f"mixamorig:{s}ToeBase").y / U for s in ("Left", "Right")}
    heel_x = {s: bone_pt(fr, f"mixamorig:{s}Foot").x / U for s in ("Left", "Right")}

    def foot(dom):
        return all(d.startswith(("mixamorig:Left", "mixamorig:Right")) and any(k in d for k in FOOT) for d in dom)

    def keep_straps(s, dom):
        if not foot(dom) or s.z < 0.0045:
            return False
        side = "Left" if s.x > 0 else "Right"
        yb = ball_y[side]
        if abs(s.y - (yb - 0.004)) < 0.0080 and s.z < 0.032:
            return True
        if abs(s.y - (yb + 0.034)) < 0.0075 and s.z < 0.048:
            return True
        if ankle - 0.016 < s.z < ankle + 0.001:
            return True
        return s.y > 0.040 and abs(s.x - heel_x[side]) < 0.0085 and s.z < ankle

    def keep_sole(s, dom):
        return foot(dom) and s.z < 0.0045

    straps = foot_shell(fr, "Sandals", keep_straps, 1.4, subdiv=1, relax=3)
    W.shell_object(fr, coll, "Sandals", straps, [mats["sandal"]], 2.0, same_side=True)
    sole = foot_shell(fr, "Sandals_Sole", keep_sole, 0.8, subdiv=1, relax=4)
    return W.shell_object(fr, coll, "Sandals_Sole", sole, [mats["sandal_sole"]], 6.0, same_side=True)


def build_sabatons(fr, coll, mats, lm):
    top = lm["ankle"] + 0.034

    def keep(s, dom):
        return s.z < top and any(d.startswith(("mixamorig:Left", "mixamorig:Right")) and
                                 any(k in d for k in FOOT) for d in dom)

    bm = foot_shell(fr, "Sabatons", keep, 5.0, 5.5, 11.0)

    def mat_of(p):
        s = fr.std(p.center)
        if s.z < 0.0045:
            return 2
        if s.z > top - 0.008:
            return 1
        return 1 if (s.y * 1000.0) % 12.0 < 2.2 and s.y < 0.02 else 0

    return W.shell_object(fr, coll, "Sabatons", bm, [mats["steel"], mats["steel_trim"], mats["iron_trim"]], 2.4,
                          mat_of=mat_of, same_side=True)


# ================================================================== hands and wrists
def build_fingerless_gloves(fr, coll, mats, lm):
    def ok(d):
        return d.endswith(("Hand", "ForeArm", "Index1", "Middle1", "Ring1", "Pinky1", "Thumb1", "Thumb2"))

    def keep(s, dom):
        side_x = lm["wrist_x"] if s.x > 0 else lm["wrist_r_x"]
        if abs(s.x) < side_x - 0.034:
            return False
        return all(("Hand" in d or "ForeArm" in d) and ok(d) for d in dom)

    bm = W.cut_shell(fr, "FingerlessGloves", keep, offset_mm=1.4, relax=6)
    return W.shell_object(fr, coll, "FingerlessGloves", bm, [mats["fingerless"]], 1.4, same_side=True)


def forearm(fr, side):
    return (bone_pt(fr, f"mixamorig:{side}ForeArm"), bone_pt(fr, f"mixamorig:{side}Hand"),
            f"mixamorig:{side}ForeArm", f"mixamorig:{side}Hand")


def build_leather_bracers(fr, coll, mats, lm, side="Right"):
    el, wr, fa, hd = forearm(fr, side)
    t0, t1 = 0.34, 0.93
    lo = A.Loft(fr, el, wr, A.lin(t0, t1, 14), A.ring(40),
                lambda t: 6.0 + 5.0 * max(0.0, (t1 - t) / (t1 - t0)) ** 1.5,
                lambda d: d in (fa, hd), front=Vector((0, 0, 1)), smooth=3, closed=True)
    bm = lo.bmesh()
    for f in bm.faces:
        c = f.calc_center_median()
        r = c - (lo.a + lo.axis * (lo.t_of(c) * lo.L))
        ang = math.atan2(r.dot(lo.v), r.dot(lo.u))
        t = lo.t_of(c)
        if abs(abs(ang) - math.pi) < 0.22 and ((t - t0) * 40) % 1.0 < 0.5:
            f.material_index = 1
    A.edge_band(bm, 4.0 * MM)
    name = "LeatherBracer" + ("_L" if side == "Left" else "")
    b = Build(fr, name)
    b.add(bm, bone=fa)
    return b.build(coll, [mats["bracer"], mats["bracer_lace"]], 2.4)


def build_gear_cuff(fr, coll, mats, lm, side="Right"):
    el, wr, fa, hd = forearm(fr, side)
    lo = A.Loft(fr, el, wr, A.lin(0.74, 0.97, 8), A.ring(48), 5.5, lambda d: d in (fa, hd),
                front=Vector((0, 0, 1)), smooth=3, closed=True)
    bm = lo.bmesh()
    A.edge_band(bm, 2.5 * MM, index=0)
    name = "GearCuff" + ("_L" if side == "Left" else "")
    b = Build(fr, name)
    b.add(bm, bone=fa, mat=0)
    J = 120
    g = A.Loft(fr, el, wr, A.lin(0.81, 0.89, 3), A.ring(J), 8.0, lambda d: d in (fa, hd),
               front=Vector((0, 0, 1)), smooth=3, closed=True)
    gb = g.bmesh(extra=lambda k, j: (3.2 * MM if (j // 3) % 2 == 0 else 0.0))
    b.add(gb, bone=fa, mat=1)
    # its hub: a ring of rivets round the cuff's middle
    for i in range(8):
        k, j = 1, int(i * J / 8)
        p = g.point(k, j, 4.0 * MM)
        b.add(sphere_bm(p, 1.6 * MM, subdiv=1), bone=fa, mat=1)
    return b.build(coll, [mats["gear"], mats["gear_copper"]], 1.6)


# ================================================================== belts
def band_keep(z_lo, z_hi, rise=0.0):
    def keep(s, dom):
        if any(("Arm" in d or "Hand" in d) for d in dom):
            return False
        r = rise * min(max(s.y / 0.05, 0.0), 1.0)
        return z_lo + r <= s.z <= z_hi + r
    return keep


def build_corset(fr, coll, mats, lm):
    z_lo, z_hi = lm["hip_joint"] - 0.004, 0.744
    bm = W.cut_shell(fr, "Corset", band_keep(z_lo, z_hi, -0.006), offset_mm=13.0, relax=10)
    envelope(fr, bm, 13.0 * MM, steps=30)
    hips = bone_pt(fr, "mixamorig:Hips")
    for f in bm.faces:
        c = f.calc_center_median()
        a = math.degrees(ang_of(c.x - hips.x, c.y - hips.y))
        if c.y < hips.y and abs(c.x - hips.x) < 0.007 * U:
            f.material_index = 2 if (fr.std(c).z * 1000) % 14 < 7 else 0
        elif (a + 180.0) % 22.5 < 3.2:
            f.material_index = 1
    A.edge_band(bm, 4.0 * MM, index=1)
    b = Build(fr, "Corset")
    b.add(bm, trunk_weights(fr, bm, 6))
    return b.build(coll, [mats["corset"], mats["corset_bone"], mats["corset_lace"]], 2.4)


def build_sash(fr, coll, mats, lm):
    bm = W.cut_shell(fr, "Sash", band_keep(0.594, 0.648, 0.008), offset_mm=11.0, relax=10)
    envelope(fr, bm, 11.0 * MM, steps=30)
    b = Build(fr, "Sash")
    hip_w = lambda n: n in ("mixamorig:Hips", "mixamorig:Spine")
    Wt = A.restricted(fr, bm_points(bm), hip_w, "mixamorig:Hips")
    shell = bm.copy()
    b.add(bm, Wt)
    # the knot over her left hip, its two ends hanging down the thigh
    tree = BVHTree.FromBMesh(shell)
    hips = bone_pt(fr, "mixamorig:Hips")
    a = D(58)
    zc = fr.arm_pt(Vector((0, 0, 0.616))).z
    o = Vector((hips.x, hips.y, zc))
    hit, nrm, _i, _d = tree.ray_cast(o, dirh(a))
    shell.free()
    if hit is None:
        hit = o + dirh(a) * 0.12 * U
    out = dirh(a)
    knot = hit + out * 0.008 * U
    M = frame3(Vector((0, 0, 1)).cross(out), Vector((0, 0, 1)), out)
    kb = sphere_bm(knot, 0.016 * U, (1.0, 1.25, 0.65), 2, M)
    b.add(kb, rigid(fr, len(kb.verts), "mixamorig:Hips"), mat=0)
    for k, (dx, length) in enumerate(((0.010, 0.150), (-0.012, 0.120))):
        side = Vector((0, 0, 1)).cross(out).normalized()
        path = []
        n = 12
        for i in range(n):
            t = i / (n - 1)
            p = knot + side * dx * U - Vector((0, 0, 0.010 * U + length * U * t)) + out * 0.004 * U * math.sin(math.pi * t)
            path.append(p)
        rb = surface_ribbon(fr, path, 0.030 * U, (18.0 + 3.0 * k) * MM)
        for f in rb.faces:
            if min(v.co.z for v in f.verts) < path[-1].z + 0.014 * U:
                f.material_index = 1
        P = bm_points(rb)
        Wt = np.zeros((len(P), len(fr.wnames)))
        ih, il = fr.wnames.index("mixamorig:Hips"), fr.wnames.index("mixamorig:LeftUpLeg")
        for i, p in enumerate(P):
            f = 0.75 * W.smoothstep(knot.z - 0.02 * U, knot.z - 0.13 * U, p[2])
            Wt[i, ih], Wt[i, il] = 1 - f, f
        b.add(rb, Wt)
    return b.build(coll, [mats["sash"], mats["sash_fringe"]], 2.0)


def build_pouch_belt(fr, coll, mats, lm):
    keep_z, keep_rise = W.BELT_Z, W.BELT_BACK_RISE
    W.BELT_Z, W.BELT_BACK_RISE = (0.570, 0.592), 0.014
    try:
        ob = W.build_belt(fr, coll, {"belt": mats["belt"], "buckle": mats["buckle"]}, lm)
    finally:
        W.BELT_Z, W.BELT_BACK_RISE = keep_z, keep_rise
    ob.name = "PouchBelt"
    ob.data.name = "PouchBelt"
    hips = bone_pt(fr, "mixamorig:Hips")
    b = Build(fr, "PouchBelt_Pouches")
    up = Vector((0, 0, 1))
    for a, (w, h, d) in ((D(-75), (0.036, 0.042, 0.022)), (D(-118), (0.030, 0.036, 0.020)),
                         (D(105), (0.040, 0.044, 0.024))):
        out = dirh(a)
        zc = fr.arm_pt(Vector((0, 0, 0.581 + 0.014 * max(0.0, -math.cos(a))))).z
        o = Vector((hips.x, hips.y, zc))
        hit, _n, _i, _d = fr.bvh.ray_cast(o, out)
        r = (hit - o).length if hit is not None else 0.12 * U
        side = up.cross(out).normalized()
        M = frame3(side, out, up)
        c = o + out * (r + 13.0 * MM + d * U / 2) - up * (h * U * 0.30)
        b.add(box_bm(c, (w * U, d * U, h * U), M, bevel=0.004 * U), bone="mixamorig:Hips", mat=0)
        flap = c + up * (h * U * 0.28) + out * (d * U * 0.06)
        b.add(box_bm(flap, (w * U * 1.06, d * U * 1.12, h * U * 0.42), M, bevel=0.003 * U),
              bone="mixamorig:Hips", mat=0)
        b.add(sphere_bm(flap + out * (d * U * 0.6) - up * (h * U * 0.12), 0.0035 * U, (1, 0.6, 1), 1, M),
              bone="mixamorig:Hips", mat=1)
    return b.build(coll, [mats["pouch"], mats["pouch_brass"]])


# ================================================================== armor
def build_scale_mail(fr, coll, mats, lm):
    keep = torso_keep(fr, lm, lm["crotch"] + 0.002, sleeves=(0.52, None))
    bm = W.cut_shell(fr, "ScaleMail", keep, offset_mm=A.MAIL_OFF, relax=10)
    envelope(fr, bm, A.MAIL_OFF * MM, steps=40, extra={"Arm": (A.MAIL_OFF + 3.0) * MM})
    A.edge_band(bm, A.TRIM_MM * MM)
    b = Build(fr, "ScaleMail")
    b.add(bm, fr.weights_at(bm_points(bm)))
    return b.build(coll, [mats["scale"], mats["scale_trim"]], 2.4)


def build_leather_jerkin(fr, coll, mats, lm):
    off = 22.0
    keep = torso_keep(fr, lm, lm["crotch"] + 0.022, sleeves=None, collar=1.05)
    bm = W.cut_shell(fr, "LeatherJerkin", keep, offset_mm=off, relax=10)
    envelope(fr, bm, off * MM, steps=36)
    A.edge_band(bm, A.TRIM_MM * MM)
    b = Build(fr, "LeatherJerkin")
    b.add(bm, trunk_weights(fr, bm, 6))
    return b.build(coll, [mats["jerkin"], mats["jerkin_trim"]], 3.2)


def build_leather_greaves(fr, coll, mats, lm):
    b = Build(fr, "LeatherGreaves")
    for side in ("Left", "Right"):
        hip = bone_pt(fr, f"mixamorig:{side}UpLeg")
        knee = bone_pt(fr, f"mixamorig:{side}Leg")
        ankle = bone_pt(fr, f"mixamorig:{side}Foot")
        up, shin = f"mixamorig:{side}UpLeg", f"mixamorig:{side}Leg"
        lo = A.Loft(fr, hip, knee, A.lin(0.82, 1.08, 7), A.arc(-95, 95, 23), A.POLEYN_OFF - 6.0,
                    lambda d, up=up, shin=shin: d.startswith((up, shin)), front=Vector((0, -1, 0)),
                    band=0.06, smooth=2, centre="axis")
        bm = lo.bmesh(extra=lambda k, j: 3.5 * MM * math.sin(math.pi * k / 6) * math.cos(math.radians(-95 + 190 * j / 22)) ** 2)
        A.edge_band(bm, 5.0 * MM)
        b.add(bm, A.blend_weights(fr, bm_points(bm), lo.t_of, [(0.92, up), (1.02, shin)]))
        lo = A.Loft(fr, knee, ankle, A.lin(0.08, 0.90, 15), A.arc(-118, 118, 33), A.GREAVE_OFF - 6.0,
                    lambda d, shin=shin: d.startswith(shin), smooth=3)
        bm = lo.bmesh()
        for f in bm.faces:
            t = lo.t_of(f.calc_center_median())
            if abs(t - 0.30) < 0.035 or abs(t - 0.66) < 0.035:
                f.material_index = 1
        A.edge_band(bm, 5.0 * MM)
        b.add(bm, bone=shin)
    return b.build(coll, [mats["greave"], mats["greave_strap"]], 2.6)


# ================================================================== on the back
def back_surface(fr, z, x=0.0, band=0.02):
    """The back's farthest point (largest y) near (x, z) - armature units."""
    P = fr.pts
    sel = (np.abs(P[:, 0] - x) < band * U) & (np.abs(P[:, 2] - z) < band * U)
    trunk = np.array([TRUNK(d) for d in fr.dom])
    sel &= trunk
    return float(P[sel, 1].max()) if sel.any() else 0.06 * U


def build_backpack(fr, coll, mats, lm):
    """A canvas pack between the shoulder blades, a leather flap and a
    bedroll on top, straps over the shoulders."""
    zc = fr.arm_pt(Vector((0, 0, 0.735))).z
    yb = back_surface(fr, zc)
    w, h, d = 0.165 * U, 0.190 * U, 0.080 * U
    c = Vector((0.0, yb + 24.0 * MM + d / 2, zc))
    b = Build(fr, "Backpack")
    ax = frame3(Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
    b.add(box_bm(c, (w, d, h), ax, bevel=0.022 * U, segments=3), bone="mixamorig:Spine2", mat=0)
    b.add(box_bm(c + Vector((0, d * 0.10, h * 0.30)), (w * 1.03, d * 0.92, h * 0.45), ax, bevel=0.016 * U),
          bone="mixamorig:Spine2", mat=1)
    b.add(box_bm(c + Vector((0, d * 0.52, -h * 0.12)), (w * 0.62, d * 0.30, h * 0.40), ax, bevel=0.010 * U),
          bone="mixamorig:Spine2", mat=0)
    for sx in (-1, 1):
        b.add(sphere_bm(c + Vector((sx * w * 0.22, d * 0.58, h * 0.08)), 0.005 * U, (1, 0.5, 1), 1),
              bone="mixamorig:Spine2", mat=3)
    roll = [c + Vector((x, 0.004 * U, h / 2 + 0.024 * U)) for x in np.linspace(-w * 0.62, w * 0.62, 12)]
    b.add(tube_bm(roll, 0.026 * U, 16), bone="mixamorig:Spine2", mat=2)
    for x in (-w * 0.35, w * 0.35):
        ring = [c + Vector((x, 0.004 * U, h / 2 + 0.024 * U)) + Vector((0, math.cos(t), math.sin(t))) * 0.0272 * U
                for t in np.linspace(0, 2 * math.pi, 17)]
        b.add(tube_bm(ring, 2.0 * MM, 6, cap_ends=False), bone="mixamorig:Spine2", mat=1)
    # the straps: from the top of the pack over the shoulders and down the front
    for sx in (-1, 1):
        x0 = sx * 0.050 * U
        sh = bone_pt(fr, "mixamorig:LeftShoulder" if sx > 0 else "mixamorig:RightShoulder")
        pts = [c + Vector((x0, -d / 2, h * 0.42)),
               Vector((x0 * 1.05, yb - 0.004 * U, sh.z + 0.010 * U)),
               Vector((x0 * 1.15, sh.y, sh.z + 0.030 * U)),
               Vector((x0 * 1.25, sh.y - 0.050 * U, sh.z + 0.012 * U)),
               Vector((x0 * 1.45, sh.y - 0.075 * U, sh.z - 0.050 * U)),
               Vector((x0 * 1.80, sh.y - 0.060 * U, sh.z - 0.110 * U)),
               Vector((x0 * 2.05, sh.y - 0.010 * U, sh.z - 0.140 * U)),
               c + Vector((x0 * 1.6, -d / 2, -h * 0.40))]
        path = resample([p for p in bezier(*pts[:4], 10)] + bezier(*pts[3:7], 10)[1:] + [pts[7]], 34)
        rb = surface_ribbon(fr, path, 0.020 * U, 16.0 * MM)
        Wt = A.restricted(fr, bm_points(rb), lambda n: n.startswith(("mixamorig:Spine", "mixamorig:LeftShoulder",
                                                                     "mixamorig:RightShoulder")), "mixamorig:Spine2")
        b.add(rb, A.smooth_weights(rb, Wt, 4), mat=1)
    return b.build(coll, [mats["pack"], mats["pack_leather"], mats["bedroll"], mats["pouch_brass"]])


def gear_bm(c, M, r_out, r_in, teeth, depth, thick):
    """A flat gear: teeth round its rim, a hole in its middle; M (3x3) turns
    its plane (local x, y) and axis (local z)."""
    n = teeth * 4
    outer, inner = [], []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = r_out if (i % 4) in (1, 2) else r_out - depth
        outer.append(Vector((r * math.cos(t), r * math.sin(t), 0)))
        inner.append(Vector((r_in * math.cos(t), r_in * math.sin(t), 0)))
    rows = [[c + M @ (p + Vector((0, 0, -thick / 2))) for p in inner],
            [c + M @ (p + Vector((0, 0, -thick / 2))) for p in outer],
            [c + M @ (p + Vector((0, 0, thick / 2))) for p in outer],
            [c + M @ (p + Vector((0, 0, thick / 2))) for p in inner],
            [c + M @ (p + Vector((0, 0, -thick / 2))) for p in inner]]
    return grid_bm(rows)


def build_clockwork_wings(fr, coll, mats, lm):
    """Brass wings: a gear on the upper back, and from a hub over each
    shoulder blade seven feather plates fanning out and down, overlapping."""
    zc = fr.arm_pt(Vector((0, 0, 0.780))).z
    yb = back_surface(fr, zc)
    b = Build(fr, "ClockworkWings")
    back = Vector((0, 1, 0))
    Mg = frame3(Vector((1, 0, 0)), Vector((0, 0, 1)), back)
    g0 = Vector((0.0, yb + 28.0 * MM, zc))
    b.add(gear_bm(g0, Mg, 0.040 * U, 0.010 * U, 12, 0.007 * U, 0.008 * U), bone="mixamorig:Spine2", mat=1)
    b.add(gear_bm(g0 + Vector((0.026 * U, 0.008 * U, 0.034 * U)), Mg, 0.020 * U, 0.005 * U, 8, 0.005 * U, 0.006 * U),
          bone="mixamorig:Spine2", mat=0)
    b.add(sphere_bm(g0 + back * 0.006 * U, 0.009 * U, (1, 0.6, 1), 1), bone="mixamorig:Spine2", mat=0)
    for sx in (-1, 1):
        hub = Vector((sx * 0.045 * U, yb + 36.0 * MM, zc + 0.020 * U))
        n = 7
        for i in range(n):
            # from up and out to down and out, swept back, the upper ones longest
            ang = D(62) - D(100) * i / (n - 1)
            L = (0.31 - 0.020 * i) * U
            dirv = Vector((sx * math.cos(ang), 0.28, math.sin(ang))).normalized()
            tip = hub + dirv * L
            path = [hub.lerp(tip, t) + back * (0.012 * U * i / n + 0.02 * U * math.sin(math.pi * t))
                    for t in np.linspace(0, 1, 12)]
            pb = bmesh.new()
            rows = []
            for k, p in enumerate(path):
                t = k / (len(path) - 1)
                wdt = 0.046 * U * math.sin(math.pi * min(1.0, 0.18 + t * 0.95)) ** 0.7 + 0.003 * U
                tng = (path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]).normalized()
                sd = tng.cross(back).normalized()
                # each plate's lower edge tucked under the next
                rows.append((pb.verts.new(p - sd * wdt * 0.5 + back * 0.002 * U),
                             pb.verts.new(p + sd * wdt * 0.5 - back * 0.002 * U)))
            for k in range(len(rows) - 1):
                pb.faces.new((rows[k][0], rows[k][1], rows[k + 1][1], rows[k + 1][0]))
            b.add(pb, bone="mixamorig:Spine2", mat=0)
            b.add(tube_bm(path[:8], 2.2 * MM, 6), bone="mixamorig:Spine2", mat=1)
        b.add(gear_bm(hub, Mg, 0.018 * U, 0.004 * U, 8, 0.005 * U, 0.008 * U), bone="mixamorig:Spine2", mat=1)
    return b.build(coll, [mats["wing"], mats["wing_copper"]], 1.2)


# ================================================================== main
def setup(prefix):
    A.setup(prefix)


def main(prefix="feminine_model"):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = None
    out = None
    for a in argv:
        if a.startswith("items="):
            only = [s for s in a.split("=", 1)[1].split(",") if s]
        elif a.endswith(".blend"):
            out = a
    setup(prefix)
    fr = W.Frames()
    lm = W.landmarks(fr)
    mats = outfit_materials()
    for key in ITEMS:
        if only and key not in only and key.removesuffix("_l") not in only:
            continue
        coll = collection_for(key)
        fn = globals().get(f"build_{key}")
        if fn is None and key.endswith("_l"):
            globals()[f"build_{key[:-2]}"](fr, coll, mats, lm, side="Left")
        else:
            fn(fr, coll, mats, lm)
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
