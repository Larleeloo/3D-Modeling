"""
Armor for the feminine model (and, run by masculine_model_armor.py, for the
masculine one) - the ten pieces of Larson's Game's armor, in four new sprite
slots and two of the old ones:

  slot            item               collection                   what it is
  chainmail       chainmail_shirt    Chainmail_A_Shirt            a mail shirt to the hips, long
                                                                  sleeves, brass rings at its edges
  chainmail_legs  chainmail_pants    ChainmailLegs_A_Pants        mail leggings from the waist into
                                                                  the boots, a leather waistband
  chestplate      iron_chestplate    Chestplate_A_Iron            breast- and backplate, a hip lame
                  steel_chestplate   Chestplate_B_Steel           and pauldrons; the steel one
                                                                  polished, with brass edges
  leg_plating     iron_leg_plating   LegPlating_A_Iron            thigh plates, knee cops and greaves
                  steel_leg_plating  LegPlating_B_Steel
  gloves          iron_gauntlets     Gloves_B_IronGauntlets       leather gloves under a flared cuff,
                  steel_gauntlets    Gloves_C_SteelGauntlets      a plate on the back of the hand and
                                                                  one over the knuckles
  hat             iron_helmet        Hat_C_IronHelmet             an open-faced helm with cheek guards
                                                                  and a nasal bar
                  steel_helmet       Hat_D_SteelHelmet            the same helm polished, a crest down
                                                                  its middle and brass edges, no nasal

The mail is worn over a shirt and trousers, the plates over the mail, so
each layer stands further off the skin than the one under it (the baggy
flannel and jeans still stick out from under them in places, like a gambeson
would); in the game's draw order the leg armor comes after the trousers and
before the shirt (a shirt's hem and a dress's skirt hang over it), the mail
shirt and the chestplate after the shirt and before the belt.

How they are made, as the wardrobe's (feminine_model_wardrobe.py, whose
helpers this uses):
  * the mail is cut out of the body's own surface and skinned like the skin
    under it, so it bends like cloth would: the shirt smoothed into an
    envelope that stays its distance off the skin, the leggings only pushed
    out (an envelope webs between the legs) but smoothed over the middle
    above the gusset (the cleft between the buttocks, the groin), and
    deformed volume-preserving as the body is; below the crotch each leg's
    mail goes with its own leg, and where the thighs touch (his) a panel
    lofted round the inside of each leg, just under the leggings, covers the
    skin between them once the legs part;
  * the plates are cut and smoothed the same way but weighted to the bones
    that carry them alone (the cuirass to the spine, a thigh plate to the
    thigh, a greave to the shin, the helmet to the head), the weights
    smoothed, so they stay rigid shells; the cuirass stands further off
    round the armholes, where the shoulders move under it;
  * the cuffs and the helmet are modelled round the limb or head they fit
    (sections of the forearm, the skull and ears, plus clearance);
  * every edge has a band of the trim material (brass on the steel and the
    mail, dark iron on the iron).

Everything lives under the collection "Wardrobe" next to the clothes, one
collection per item, skinned to the rig with an Armature modifier.

Usage (on the working file; can be rerun, items= rebuilds only those):
  tools/run_in_blender.sh generic_feminine_model.blend feminine_model_armor LOG \
      [out.blend] [items=iron_helmet,steel_helmet]
"""

import bpy
import bmesh
import importlib
import math
import os
import sys
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

HERE = os.path.dirname(os.path.abspath(__file__))
FEMININE = os.path.join(os.path.dirname(HERE), "generic_feminine_model")
if FEMININE not in sys.path:
    sys.path.append(FEMININE)
import feminine_model_wardrobe as W     # noqa: E402  (frames, shells, materials)

U = 100.0                  # armature units per world unit
MM = W.MM                  # one real millimetre in armature units
SA = None                  # the model's sprite actions module (setup())

ITEMS = ["chainmail_shirt", "chainmail_pants", "iron_chestplate", "steel_chestplate",
         "iron_leg_plating", "steel_leg_plating", "iron_gauntlets", "steel_gauntlets",
         "iron_helmet", "steel_helmet"]
COLLECTION = {
    "chainmail_shirt": "Chainmail_A_Shirt",
    "chainmail_pants": "ChainmailLegs_A_Pants",
    "iron_chestplate": "Chestplate_A_Iron",
    "steel_chestplate": "Chestplate_B_Steel",
    "iron_leg_plating": "LegPlating_A_Iron",
    "steel_leg_plating": "LegPlating_B_Steel",
    "iron_gauntlets": "Gloves_B_IronGauntlets",
    "steel_gauntlets": "Gloves_C_SteelGauntlets",
    "iron_helmet": "Hat_C_IronHelmet",
    "steel_helmet": "Hat_D_SteelHelmet",
}
# the objects of each item, as the sprite scripts list them
OBJECTS = {
    "chainmail_shirt": ["ChainmailShirt"],
    "chainmail_pants": ["ChainmailPants"],
    "iron_chestplate": ["IronChestplate"],
    "steel_chestplate": ["SteelChestplate"],
    "iron_leg_plating": ["IronLegPlating"],
    "steel_leg_plating": ["SteelLegPlating"],
    "iron_gauntlets": ["IronGauntlets"],
    "steel_gauntlets": ["SteelGauntlets"],
    "iron_helmet": ["IronHelmet"],
    "steel_helmet": ["SteelHelmet"],
}

# how far each layer stands off the skin (real mm): the mail over the clothes,
# the plates over the mail
MAIL_OFF = 20.0
MAIL_LEGS_OFF = 15.0
CUIRASS_OFF = 30.0
FAULD_OFF = 34.0
PAULDRON_OFF = 38.0
CUISSE_OFF = 27.0
POLEYN_OFF = 31.0
GREAVE_OFF = 22.0
CUIRASS_FLARE = 26.0       # the cuirass's sides round the armholes stand this much further off
MAIL_LEGS_BRIDGE = 0.06    # half the width (standing units) of the middle the leggings bridge
HELMET_OFF = 30.0          # over the skull (and its ears)
TRIM_MM = 9.0              # width of the edge band


def log(*a):
    print("[armor]", *a, flush=True)


def setup(prefix):
    """Point the wardrobe's helpers at this model's rig and body."""
    global SA
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    SA = importlib.import_module(f"{prefix}_sprite_actions")
    W.ARM_NAME, W.MESH_NAME = SA.ARM_NAME, SA.MESH_NAME


# ================================================================== materials
def armor_materials():
    m = W.material
    return dict(
        mail=m("Mail_Iron", (0.30, 0.30, 0.32), 0.45, metal=1.0, bump=0.8, pattern="weave",
               color2=(0.14, 0.14, 0.15)),
        mail_brass=m("Mail_Brass", (0.80, 0.58, 0.25), 0.30, metal=1.0),
        mail_leather=m("Mail_Leather", (0.085, 0.042, 0.020), 0.5, bump=0.10, coat=0.15,
                       pattern="noise", color2=(0.060, 0.030, 0.015)),
        iron=m("Iron_Plate", (0.26, 0.26, 0.27), 0.55, metal=1.0, bump=0.08, pattern="noise",
               color2=(0.18, 0.18, 0.19)),
        iron_trim=m("Iron_Trim", (0.11, 0.11, 0.12), 0.50, metal=1.0),
        steel=m("Steel_Plate", (0.62, 0.64, 0.68), 0.26, metal=1.0),
        steel_trim=m("Steel_Trim", (0.86, 0.66, 0.30), 0.25, metal=1.0),
        leather=m("Gauntlet_Leather", (0.070, 0.035, 0.018), 0.45, bump=0.10, coat=0.15,
                  pattern="noise", color2=(0.050, 0.025, 0.012)),
    )


def metal_of(mats, metal):
    return [mats[metal], mats[f"{metal}_trim"]]


# ================================================================== helpers
def collection_for(key):
    root = bpy.data.collections.get(W.ROOT)
    if root is None:
        root = bpy.data.collections.new(W.ROOT)
        bpy.context.scene.collection.children.link(root)
    name = COLLECTION[key]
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


def bone_pt(fr, name, tail=False):
    b = fr.arm.data.bones[name]
    return (b.tail_local if tail else b.head_local).copy()


def std_z(fr, p):
    return (p.z - fr.sole) / U


def restricted(fr, P, allow, fallback):
    """Body weights at P keeping only the bones `allow` passes (renormalised;
    a point with none of them goes to `fallback`)."""
    Wt = fr.weights_at(P)
    mask = np.array([bool(allow(n)) for n in fr.wnames])
    Wt[:, ~mask] = 0.0
    Wt[Wt.sum(1) <= 1e-9, fr.wnames.index(fallback)] = 1.0
    return Wt / Wt.sum(1, keepdims=True)


def restricted_rows(fr, Wt, fallback):
    """Weights renormalised, a row left with none going to `fallback`."""
    Wt[Wt.sum(1) <= 1e-9, fr.wnames.index(fallback)] = 1.0
    return Wt / Wt.sum(1, keepdims=True)


def rigid(fr, n, bone):
    Wt = np.zeros((n, len(fr.wnames)))
    Wt[:, fr.wnames.index(bone)] = 1.0
    return Wt


def smooth_weights(bm, Wt, iters=8, f=0.5):
    """Average each vertex's weights with its neighbours': a plate bends
    smoothly over the joints its bones meet at, never creases."""
    bm.verts.ensure_lookup_table()
    nb = [[e.other_vert(v).index for e in v.link_edges] for v in bm.verts]
    for _ in range(iters):
        avg = np.array([Wt[n].mean(0) if n else Wt[i] for i, n in enumerate(nb)])
        Wt = (1 - f) * Wt + f * avg
    return Wt / np.maximum(Wt.sum(1, keepdims=True), 1e-9)


def envelope_zone(fr, bm, off, zone, steps=30):
    """Smooth part of a shell into an envelope, as W.smooth_envelope does the
    whole of one: each vertex moves by its zone(v) (0..1) of the smoothing,
    and none may end up nearer the skin than `off`. Bridges the hollows
    (between the buttocks, the groin) that a shell pushed straight off the
    skin dips into - where it dips, the skin either side comes out through
    it as soon as the hips bend."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()
    # (the shell's winding is not known: outwards is away from the skin)
    out = 0
    for v in bm.verts[:200]:
        loc, _n, _i, _d = fr.bvh.find_nearest(v.co)
        if loc is not None:
            out += 1 if (v.co - loc).dot(v.normal) > 0 else -1
    flip = -1.0 if out < 0 else 1.0
    zw = {v: zone(v) for v in bm.verts if not v.is_boundary}
    zw = {v: w for v, w in zw.items() if w > 0.0}
    for _ in range(steps):
        new = {}
        for v, w in zw.items():
            nb = [e.other_vert(v).co for e in v.link_edges]
            avg = sum(nb, Vector()) / len(nb)
            new[v] = v.co.lerp(avg, 0.5 * w)
        for v, p in new.items():
            v.co = p
        bm.normal_update()
        for v in zw:
            loc, _n, _i, _d = fr.bvh.find_nearest(v.co)
            if loc is None:
                continue
            n = v.normal * flip
            h = (v.co - loc).dot(n)
            if h < off:
                v.co = v.co + n * (off - h)


def edge_band(bm, width, index=1, only=None):
    """Faces within `width` of the piece's open edges take material `index`
    (the trim) - `only` picks which boundary vertices count."""
    rim = [v for v in bm.verts if v.is_boundary and (only is None or only(v))]
    if not rim:
        return
    kd = KDTree(len(rim))
    for i, v in enumerate(rim):
        kd.insert(v.co, i)
    kd.balance()
    for f in bm.faces:
        _co, _i, d = kd.find(f.calc_center_median())
        if d < width:
            f.material_index = index


def radial(p, a, b):
    """The direction from the segment a-b's axis out to p, and how far along it p is (0..1)."""
    seg = b - a
    t = (p - a).dot(seg) / max(seg.length_squared, 1e-9)
    r = p - (a + seg * max(0.0, min(1.0, t)))
    return (r.normalized() if r.length > 1e-9 else Vector((0, 0, 1))), t


class Parts:
    """Pieces gathered into one object: each a bmesh in armature space with
    its own weights; the object gets them all, one material list and one
    thickness."""

    def __init__(self, fr, name):
        self.fr = fr
        self.name = name
        self.bm = bmesh.new()
        self.W = []

    def add(self, bm, Wt):
        assert len(bm.verts) == len(Wt)
        me = bpy.data.meshes.new(f"{self.name}_part")
        bm.to_mesh(me)
        bm.free()
        self.bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        self.W.append(Wt)

    def build(self, coll, mats, thickness_mm, rim=True, preserve_volume=False):
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in mats:
            me.materials.append(m)
        W.shade_smooth(me)
        Wt = np.vstack(self.W)
        ob = W.new_object(self.fr, self.name, me, coll, W=Wt, names=self.fr.wnames,
                          preserve_volume=preserve_volume)
        sol = ob.modifiers.new("Thickness", 'SOLIDIFY')
        sol.thickness = thickness_mm * MM
        sol.offset = 1.0
        sol.use_rim = rim
        sol.use_even_offset = False
        sol.use_quality_normals = True
        sol.material_offset_rim = 1 if len(mats) > 1 else 0
        log(f"{self.name}: {len(me.vertices)} verts, {len(me.polygons)} faces")
        return ob


def bm_points(bm):
    return np.array([tuple(v.co) for v in bm.verts])


FACE_BONES = ("jaw", "lip", "cheek", "nostril", "brow", "lid", "eye", "tongue")


def is_face(d):
    return d.startswith(FACE_BONES)


# ================================================================== the mail
def build_chainmail_shirt(fr, coll, mats, lm):
    """A mail shirt over the shirt: from the base of the neck to just over the
    crotch, long sleeves to near the wrist; skinned like the skin under it."""
    z_neck = std_z(fr, bone_pt(fr, "mixamorig:Neck"))
    neck_y = bone_pt(fr, "mixamorig:Neck").y / U
    hem = lm["crotch"] + 0.012
    arms = {s: (bone_pt(fr, f"mixamorig:{s}ForeArm"), bone_pt(fr, f"mixamorig:{s}Hand"))
            for s in ("Left", "Right")}

    def keep(s, dom):
        if any(d.startswith(("mixamorig:Head", "mixamorig:LeftHand", "mixamorig:RightHand",
                             "mixamorig:LeftLeg", "mixamorig:RightLeg", "mixamorig:LeftFoot",
                             "mixamorig:RightFoot", "mixamorig:LeftToe", "mixamorig:RightToe"))
               or is_face(d) for d in dom):
            return False
        if s.z < hem:
            return False
        # the neckline: a round collar round the base of the neck, lower at the
        # front than at the back; outside it the shoulders are covered however
        # high they rise (his trapezius stands above the neck's root)
        collar = (s.x / 0.062) ** 2 + ((s.y - neck_y) / 0.052) ** 2 < 1.0
        neck = z_neck - 0.022 + 0.018 * W.smoothstep(-0.03, 0.03, s.y - neck_y)
        if collar and (s.z > neck or any(d.startswith("mixamorig:Neck") for d in dom)):
            return False
        if s.z > z_neck + 0.03:
            return False
        for side, (e, w) in arms.items():
            if any(d.startswith(f"mixamorig:{side}ForeArm") for d in dom):
                _r, t = radial(fr.arm_pt(s), e, w)
                if t > 0.86:
                    return False
        return True

    bm = W.cut_shell(fr, "ChainmailShirt", keep, offset_mm=MAIL_OFF, relax=10)
    W.smooth_envelope(fr, bm, MAIL_OFF * MM, steps=40,
                      extra={"Arm": (MAIL_OFF + 2.0) * MM, "ForeArm": (MAIL_OFF + 1.0) * MM})
    edge_band(bm, TRIM_MM * MM)
    Wt = fr.weights_at(bm_points(bm))
    p = Parts(fr, "ChainmailShirt")
    p.add(bm, Wt)
    return p.build(coll, [mats["mail"], mats["mail_brass"]], 2.0)


def build_chainmail_pants(fr, coll, mats, lm):
    """Mail leggings over the trousers: from the waist (a leather band) down
    into the boots; skinned like the skin under them."""
    # (from the crotch, not the lowest skin between the legs: his thighs
    # touch nearly to the knees)
    top = lm["crotch"] + 0.060
    low = lm["ankle"] + 0.034
    # down to here the leggings join the legs like a gusset; below it each leg
    # has its own
    gusset = lm["crotch"] - 0.045

    def keep(s, dom):
        if any(("Arm" in d or "Hand" in d or "Foot" in d or "Toe" in d) for d in dom):
            return False
        if abs(s.x) > 0.25:
            return False
        rise = 0.010 * min(max(s.y / 0.05, 0.0), 1.0)          # a little higher at the back
        return low <= s.z <= top + rise

    # mail clings like cloth: the skin pushed out, not smoothed into an
    # envelope (which grows a web between the legs and, where his thighs
    # touch, winds one leg inside out)
    bm = W.cut_shell(fr, "ChainmailPants", keep, offset_mm=MAIL_LEGS_OFF, relax=8)
    # no face may join the two legs below the gusset
    crotch = fr.arm_pt(Vector((0, 0, lm["crotch"]))).z
    z_gusset = fr.arm_pt(Vector((0, 0, gusset))).z
    bridge = [f for f in bm.faces if f.calc_center_median().z < z_gusset
              and min(v.co.x for v in f.verts) < 0.0 < max(v.co.x for v in f.verts)]
    bmesh.ops.delete(bm, geom=bridge, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    # from the gusset up, the middle (the cleft between the buttocks, the
    # crotch and the groin) is smoothed over like cloth would lie on it, not
    # dipped into: crouched, the skin either side of a dip came out through it
    z_bridge = fr.arm_pt(Vector((0, 0, gusset))).z

    def zone(v):
        up = min(max((v.co.z - z_bridge) / (0.012 * U), 0.0), 1.0)
        mid = min(max(1.0 - abs(v.co.x) / (MAIL_LEGS_BRIDGE * U), 0.0), 1.0)
        return up * min(1.0, 2.0 * mid)

    envelope_zone(fr, bm, MAIL_LEGS_OFF * MM, zone)
    waist = fr.arm_pt(Vector((0, 0, top - 0.016))).z
    for f in bm.faces:
        if f.calc_center_median().z > waist:
            f.material_index = 1
    P = bm_points(bm)
    Wt = fr.weights_at(P)
    # below the gusset each leg's mail goes with that leg alone: an inner
    # thigh's mail, pushed into the other leg, is nearest that leg's skin, so
    # it takes the weights of the nearest skin of its own leg instead
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        other = np.array([n.startswith(f"mixamorig:{'Right' if side == 'Left' else 'Left'}")
                          and ("Leg" in n or "Foot" in n or "Toe" in n) for n in fr.wnames])
        own = [i for i, d in enumerate(fr.dom) if fr.pts[i, 0] * sg > 0 and d.startswith(f"mixamorig:{side}")
               and "Leg" in d]
        kd = KDTree(len(own))
        for k, i in enumerate(own):
            kd.insert(Vector(fr.pts[i]), k)
        kd.balance()
        rows = (P[:, 0] * sg > 0) & (P[:, 2] < z_gusset)
        for i in np.where(rows & (Wt[:, other].sum(1) > 0.5))[0]:
            _co, k, _d = kd.find(Vector(P[i]))
            Wt[i] = fr.W[own[k]]
        Wt[np.ix_(rows, other)] = 0.0
    Wt = restricted_rows(fr, Wt, "mixamorig:Hips")
    # the front of the gusset goes a little with the hips, the rest evenly
    # with the thighs (as the skin under it does: more with the hips and the
    # skin pokes out); its back goes with the skin under it, the buttocks
    # (with the thighs, the thighs drag it into them as the hips bend)
    T = np.zeros(len(fr.wnames))
    for bone, w in (("Hips", 0.2), ("LeftUpLeg", 0.4), ("RightUpLeg", 0.4)):
        T[fr.wnames.index(f"mixamorig:{bone}")] = w
    # (faded in from a little below the gusset and out above the crotch: a
    # step would stretch the faces across it once the legs part)
    rise = np.clip((P[:, 2] - (z_gusset - 0.030 * U)) / (0.030 * U), 0.0, 1.0)
    fall = np.clip(1.0 - (P[:, 2] - crotch) / (0.020 * U), 0.0, 1.0)
    front = np.clip(0.5 - (P[:, 1] - bone_pt(fr, "mixamorig:Hips").y) / (0.030 * U), 0.0, 1.0)
    f = np.clip(1.0 - np.abs(P[:, 0]) / (0.030 * U), 0.0, 1.0) * rise * fall * front
    Wt = (1 - f)[:, None] * Wt + f[:, None] * T
    p = Parts(fr, "ChainmailPants")
    p.add(bm, Wt)
    # where the thighs touch, the skin between them pushed out lies inside the
    # other leg and goes with the wrong one: a panel of mail just under the
    # leggings, round the inside of each leg, covers it once the legs part
    xs, zs = fr.pts[:, 0] / U, (fr.pts[:, 2] - fr.sole) / U
    if np.any((np.abs(xs) < 0.010) & (zs < lm["crotch"] - 0.030) & (zs > low)):
        for side in ("Left", "Right"):
            hip = bone_pt(fr, f"mixamorig:{side}UpLeg")
            knee = bone_pt(fr, f"mixamorig:{side}Leg")
            ankle = bone_pt(fr, f"mixamorig:{side}Foot")
            up, shin = f"mixamorig:{side}UpLeg", f"mixamorig:{side}Leg"
            inward = Vector((-1 if hip.x > 0 else 1, 0, 0))
            t0 = (hip.z - z_gusset - 0.020 * U) / (hip.z - ankle.z)
            t1 = (hip.z - fr.arm_pt(Vector((0, 0, low))).z) / (hip.z - ankle.z)
            # round all the leg skin on this side of the middle (where the
            # thighs touch, much of it goes with the other leg), each section
            # from a deep slice (his scan's thighs have long faces: a thin one
            # can catch a few points and sink into the skin), not smoothed:
            # smoothing shaves the corners where the thighs meet, and the skin
            # there shows through once they part
            legs = tuple(f"mixamorig:{s}{b}" for s in ("Left", "Right") for b in ("UpLeg", "Leg"))
            lo = Loft(fr, hip, ankle, lin(t0, t1, 26), arc(-130, 130, 53), MAIL_LEGS_OFF - 2.0,
                      lambda d, legs=legs: d.startswith(legs), front=inward, smooth=0, band=0.045,
                      limit=lambda q, sx=-inward.x: q.x * sx > 0)
            pb = lo.bmesh()
            tk = lo.t_of(knee)
            Wt = blend_weights(fr, bm_points(pb), lo.t_of, [(tk - 0.05, up), (tk + 0.05, shin)])
            p.add(pb, smooth_weights(pb, Wt, 4))
    # deformed as the body is (volume preserving): the plain blend bends a
    # crouch's hips thinner than the skin under them, which then shows through
    return p.build(coll, [mats["mail"], mats["mail_leather"]], 2.0, preserve_volume=True)


# ================================================================== the plates
def hull2d(P):
    """Convex hull (counter-clockwise) of 2D points (monotone chain)."""
    pts = sorted(set(map(tuple, np.round(P, 5))))
    if len(pts) < 3:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def ray_hull(H, o, d):
    """How far from o along d the ray leaves the convex polygon H (o inside);
    None when it misses."""
    best = None
    n = len(H)
    for i in range(n):
        a, b = H[i], H[(i + 1) % n]
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-12:
            continue
        w = a - o
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        s_ = (d[0] * w[1] - d[1] * w[0]) / den
        if t >= 0 and -1e-9 <= s_ <= 1 + 1e-9:
            best = t if best is None else max(best, t)
    return best


class Loft:
    """A plate shaped round a limb or the trunk: sections across the axis a-b
    at fractions ts of it, each the convex hull of the skin there (the bones
    `allow` passes, the points `limit` passes) pushed `off` out, sampled at
    `angles` (0 = `front`, the side the plate faces; radians, turning towards
    axis x front) - so it bridges every hollow, is as smooth as a beaten
    plate and stands its distance off the skin."""

    def __init__(self, fr, a, b, ts, angles, off, allow, front=Vector((0, -1, 0)), limit=None,
                 band=None, smooth=2, closed=False, centre="hull", fill=False):
        self.fr = fr
        self.a, self.b = a.copy(), b.copy()
        self.L = (b - a).length
        self.axis = (b - a).normalized()
        u = front - self.axis * front.dot(self.axis)
        self.u = u.normalized()
        self.v = self.axis.cross(self.u)
        self.ts, self.angles, self.closed = list(ts), list(angles), closed
        P = fr.pts
        ok = np.array([bool(allow(d)) for d in fr.dom])
        if limit is not None:
            ok &= np.array([bool(limit(Vector(p))) for p in P])
        rel = P[ok] - np.array(tuple(a))
        t = rel @ np.array(tuple(self.axis)) / self.L
        pu = rel @ np.array(tuple(self.u))
        pv = rel @ np.array(tuple(self.v))
        band = band or max(0.6 * abs(self.ts[1] - self.ts[0]) if len(self.ts) > 1 else 0.05, 0.6 / self.L)
        offs = [off(tk) if callable(off) else off for tk in self.ts]
        R = np.full((len(self.ts), len(self.angles)), np.nan)
        C = np.zeros((len(self.ts), 2))
        for k, tk in enumerate(self.ts):
            sel = np.abs(t - tk) < band
            if fill:
                # a slice must have skin all round the axis: where the scan's
                # faces are long (his upper back) a thin one catches the front
                # alone, its hull loses the back, and the plate sinks into the
                # skin there in a band - so widen it until it has
                bk = band
                for _ in range(6):
                    if sel.sum() >= 4 and len(np.unique(np.floor(
                            (np.arctan2(pv[sel], pu[sel]) + math.pi) / (math.pi / 2)).astype(int) % 4)) == 4:
                        break
                    bk *= 1.5
                    sel = np.abs(t - tk) < bk
            if sel.sum() < 4:
                continue
            Q = np.column_stack([pu[sel], pv[sel]])
            H = hull2d(Q)
            if len(H) < 3:
                continue
            o = H.mean(0) if centre == "hull" else np.zeros(2)
            C[k] = o
            for j, ang in enumerate(self.angles):
                d = np.array([math.cos(ang), math.sin(ang)])
                r = ray_hull(H, o, d)
                if r is not None:
                    R[k, j] = r + offs[k] * MM
        # sections with no skin take their neighbours'
        good = ~np.isnan(R).all(1)
        idx = np.where(good)[0]
        for k in range(len(self.ts)):
            if not good[k]:
                n = idx[np.argmin(np.abs(idx - k))]
                R[k], C[k] = R[n], C[n]
            row = R[k]
            if np.isnan(row).any():
                row[np.isnan(row)] = np.nanmin(row)
        for _ in range(smooth):
            if len(self.ts) > 2:
                R[1:-1] = 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:]
                C[1:-1] = 0.25 * C[:-2] + 0.5 * C[1:-1] + 0.25 * C[2:]
            if closed:
                R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
            elif len(self.angles) > 2:
                R[:, 1:-1] = 0.25 * R[:, :-2] + 0.5 * R[:, 1:-1] + 0.25 * R[:, 2:]
        self.R, self.C = R, C

    def point(self, k, j, extra=0.0):
        tk, ang = self.ts[k], self.angles[j]
        c = self.a + self.axis * (tk * self.L) + self.u * self.C[k][0] + self.v * self.C[k][1]
        d = self.u * math.cos(ang) + self.v * math.sin(ang)
        return c + d * (self.R[k, j] + extra)

    def bmesh(self, keep=None, extra=None):
        """The plate as a bmesh; `keep(centre)` drops faces, `extra(k, j)` adds
        to a vertex's radius (a lame's step out)."""
        bm = bmesh.new()
        K, J = len(self.ts), len(self.angles)
        V = [[bm.verts.new(self.point(k, j, extra(k, j) if extra else 0.0)) for j in range(J)] for k in range(K)]
        for k in range(K - 1):
            for j in range(J if self.closed else J - 1):
                jj = (j + 1) % J
                q = [V[k][j], V[k][jj], V[k + 1][jj], V[k + 1][j]]
                # (kept or not where it would be without the extra)
                if keep is not None and not keep(sum((self.point(a, b) for a, b in
                                                      ((k, j), (k, jj), (k + 1, jj), (k + 1, j))), Vector()) / 4):
                    continue
                bm.faces.new(q)
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        # outward: away from the axis
        f = bm.faces[0] if bm.faces else None
        if f is not None:
            c = f.calc_center_median()
            r, _t = radial(c, self.a, self.b)
            if f.normal.dot(r) < 0:
                bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        return bm

    def t_of(self, p):
        return (p - self.a).dot(self.axis) / self.L


def arc(lo, hi, n):
    return [math.radians(lo + (hi - lo) * i / (n - 1)) for i in range(n)]


def ring(n):
    return [2 * math.pi * i / n for i in range(n)]


def lin(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def blend_weights(fr, P, t_of, pairs):
    """Weights from a fraction along an axis: pairs [(t, bone), ...] in
    order; between two the weight crosses over smoothly."""
    Wt = np.zeros((len(P), len(fr.wnames)))
    for i, p in enumerate(P):
        t = t_of(Vector(p))
        if t <= pairs[0][0]:
            Wt[i, fr.wnames.index(pairs[0][1])] = 1.0
            continue
        if t >= pairs[-1][0]:
            Wt[i, fr.wnames.index(pairs[-1][1])] = 1.0
            continue
        for (t0, b0), (t1, b1) in zip(pairs, pairs[1:]):
            if t0 <= t <= t1:
                x = W.smoothstep(t0, t1, t)
                Wt[i, fr.wnames.index(b0)] += 1 - x
                Wt[i, fr.wnames.index(b1)] += x
                break
    return Wt


TORSO = ("mixamorig:Spine", "mixamorig:Hips", "mixamorig:LeftShoulder", "mixamorig:RightShoulder",
         "jig_breast", "jig_glute")


def armpit_z(fr):
    """Standing height of the armpits: the lowest skin of the upper arms near the trunk."""
    sh = abs(bone_pt(fr, "mixamorig:LeftArm").x)
    arm = np.array([d in ("mixamorig:LeftArm", "mixamorig:RightArm") for d in fr.dom])
    near = arm & (np.abs(fr.pts[:, 0]) < sh + 0.05 * U)
    return (float(fr.pts[near, 2].min()) - fr.sole) / U


def build_chestplate(fr, coll, mats, lm, metal, name):
    """A cuirass - breast- and backplate in one - from the waist to the
    collar with a ridge down the front, armholes cut up to the neck; two
    lames of plate over the hips under it; a pauldron of three lames over
    each shoulder. The cuirass rides on the spine, the hip lames on the
    pelvis, a pauldron on the collarbone and the upper arm."""
    z_neck = std_z(fr, bone_pt(fr, "mixamorig:Neck"))
    z_waist = std_z(fr, bone_pt(fr, "mixamorig:Spine")) + 0.004
    z_pit = armpit_z(fr)
    sh = {s: bone_pt(fr, f"mixamorig:{s}Arm") for s in ("Left", "Right")}
    sh_x = min(abs(p.x) for p in sh.values())
    p = Parts(fr, name)
    a = fr.arm_pt(Vector((0, 0, z_waist - 0.004)))
    b = fr.arm_pt(Vector((0, 0, z_neck)))
    z_top_back, z_top_front = z_neck - 0.004, z_neck - 0.030
    neck_half = 0.034 * U

    lo = Loft(fr, a, b, lin(0.0, 1.0, 30), ring(72), CUIRASS_OFF,
              lambda d: d.startswith(TORSO), limit=lambda q: abs(q.x) < sh_x - 0.010 * U,
              smooth=3, closed=True, fill=True)

    def keep(c):
        s = fr.std(c)
        front = c.y < 0
        top = z_top_front + (z_top_back - z_top_front) * W.smoothstep(-0.02 * U, 0.03 * U, c.y)
        if s.z > top:
            return False
        if s.z > z_pit - 0.006:
            # the armholes: from the armpit up to the shoulder, curving in to the neck
            f = W.smoothstep(z_pit - 0.006, z_neck, s.z)
            half = (sh_x - 0.018 * U) * (1 - f) + (neck_half + 0.024 * U) * f
            if abs(c.x) > half:
                return False
        return True

    def flare(k, j):
        # round the armholes the back of the shoulders and the sides under
        # the arms move out as the arms move: the plate stands further off
        # there (the sides fully, straight back a little less)
        h = W.smoothstep(z_pit - 0.08, z_pit - 0.01, std_z(fr, lo.a + lo.axis * (lo.ts[k] * lo.L)))
        ang = lo.angles[j]
        return CUIRASS_FLARE * MM * h * min(1.0, math.sin(ang) ** 2 + 0.8 * max(0.0, -math.cos(ang)))

    bm = lo.bmesh(keep=keep, extra=flare)
    # a ridge down the breastplate
    for v in bm.verts:
        if v.co.y < 0 and not v.is_boundary:
            v.co.y -= 3.5 * MM * max(0.0, 1.0 - abs(v.co.x) / (0.030 * U))
    edge_band(bm, TRIM_MM * MM)
    Wt = blend_weights(fr, bm_points(bm), lo.t_of, [(0.0, "mixamorig:Spine"), (0.35, "mixamorig:Spine1"),
                                                   (0.75, "mixamorig:Spine2")])
    p.add(bm, smooth_weights(bm, Wt, 6))

    # two lames over the hips, the lower one stepped out over the upper
    zl = [lm["hip_joint"] - 0.010, (lm["hip_joint"] + z_waist) / 2 - 0.006, z_waist + 0.022]
    for i, (z0, z1) in enumerate(((zl[1] - 0.004, zl[2]), (zl[0], zl[1] + 0.004))):
        a = fr.arm_pt(Vector((0, 0, z0)))
        b = fr.arm_pt(Vector((0, 0, z1)))
        lo = Loft(fr, a, b, lin(0.0, 1.0, 6), ring(72), FAULD_OFF + 3.0 * i,
                  lambda d: d.startswith(TORSO + ("mixamorig:LeftUpLeg", "mixamorig:RightUpLeg")),
                  limit=lambda q: abs(q.x) < 0.25 * U, smooth=2, closed=True)
        # a lame flares out a little at its lower edge
        bm = lo.bmesh(extra=lambda k, j: 3.0 * MM * (1 - k / 5))
        edge_band(bm, TRIM_MM * MM, only=lambda v, z0=z0: fr.std(v.co).z < z0 + 0.004)
        p.add(bm, rigid(fr, len(bm.verts), "mixamorig:Hips"))

    # a tasset hanging from the lower lame over the front and outside of each
    # thigh: its top rides with the hips, its lower edge with the thigh
    for side in ("Left", "Right"):
        hip = bone_pt(fr, f"mixamorig:{side}UpLeg")
        knee = bone_pt(fr, f"mixamorig:{side}Leg")
        up = f"mixamorig:{side}UpLeg"
        out = Vector((1 if hip.x > 0 else -1, 0, 0))
        fwd = (Vector((0, -1, 0)) + out * 0.45).normalized()
        lo = Loft(fr, hip, knee, lin(-0.06, 0.26, 8), arc(-70, 70, 23),
                  lambda t: FAULD_OFF + 2.0 + 10.0 * W.smoothstep(-0.06, 0.26, t),
                  lambda d, up=up: d.startswith(up), front=fwd, smooth=3)
        bm = lo.bmesh()
        edge_band(bm, TRIM_MM * MM, only=lambda v, lo=lo: lo.t_of(v.co) > 0.0)
        Wt = blend_weights(fr, bm_points(bm), lo.t_of, [(0.0, "mixamorig:Hips"), (0.30, up)])
        p.add(bm, smooth_weights(bm, Wt, 4))

    # the pauldrons: three lames down from the top of the shoulder
    for side in ("Left", "Right"):
        j0 = sh[side]
        el = bone_pt(fr, f"mixamorig:{side}ForeArm")
        sg = 1.0 if j0.x > 0 else -1.0
        lames = ((-0.34, 0.04, 0.0), (0.0, 0.20, 3.0), (0.16, 0.36, 6.0))
        for t0, t1, step in lames:
            lo = Loft(fr, j0, el, lin(t0, t1, 7), arc(-105, 105, 25), PAULDRON_OFF + step,
                      lambda d, side=side: d.startswith((f"mixamorig:{side}Arm", f"mixamorig:{side}Shoulder",
                                                         "mixamorig:Spine2")),
                      front=Vector((0, 0, 1)), limit=lambda q, sg=sg: q.x * sg > sh_x * 0.45,
                      band=0.05, smooth=2, centre="axis")
            bm = lo.bmesh()
            edge_band(bm, TRIM_MM * MM, only=lambda v, lo=lo, t1=t1: lo.t_of(v.co) > t1 - 0.02)
            Wt = blend_weights(fr, bm_points(bm), lo.t_of, [(-0.12, f"mixamorig:{side}Shoulder"),
                                                           (0.08, f"mixamorig:{side}Arm")])
            p.add(bm, Wt)
    return p.build(coll, metal_of(mats, metal), 2.5)


def build_leg_plating(fr, coll, mats, lm, metal, name):
    """Plate over the legs: a thigh plate round the front and outside of each
    thigh, a knee cop, and a greave all round the shin down over the boot's
    top - the thigh plate on the thigh, the greave on the shin, the cop
    crossing over between them as the knee bends."""
    p = Parts(fr, name)
    for side in ("Left", "Right"):
        hip = bone_pt(fr, f"mixamorig:{side}UpLeg")
        knee = bone_pt(fr, f"mixamorig:{side}Leg")
        ankle = bone_pt(fr, f"mixamorig:{side}Foot")
        up, shin = f"mixamorig:{side}UpLeg", f"mixamorig:{side}Leg"
        out = Vector((1 if hip.x > 0 else -1, 0, 0))
        # the thigh plate faces forward and a little out
        fwd = (Vector((0, -1, 0)) + out * 0.35).normalized()
        lo = Loft(fr, hip, knee, lin(0.16, 0.88, 14), arc(-100, 100, 33), CUISSE_OFF,
                  lambda d, up=up: d.startswith(up), front=fwd, smooth=3)
        bm = lo.bmesh()
        edge_band(bm, TRIM_MM * MM)
        p.add(bm, rigid(fr, len(bm.verts), up))

        lo = Loft(fr, hip, knee, lin(0.80, 1.10, 7), arc(-100, 100, 25), POLEYN_OFF,
                  lambda d, up=up, shin=shin: d.startswith((up, shin)), front=Vector((0, -1, 0)),
                  band=0.06, smooth=2, centre="axis")
        # a cop: domed out in the middle
        bm = lo.bmesh(extra=lambda k, j: 4.0 * MM * math.sin(math.pi * k / 6) * math.cos(math.radians(-100 + 200 * j / 24)) ** 2)
        edge_band(bm, TRIM_MM * MM)
        Wt = blend_weights(fr, bm_points(bm), lo.t_of, [(0.92, up), (1.02, shin)])
        p.add(bm, Wt)

        lo = Loft(fr, knee, ankle, lin(0.05, 0.92, 16), ring(48), GREAVE_OFF,
                  lambda d, shin=shin: d.startswith(shin), smooth=3, closed=True)
        bm = lo.bmesh(extra=lambda k, j: 3.0 * MM * W.smoothstep(12, 15, k))
        edge_band(bm, TRIM_MM * MM)
        p.add(bm, rigid(fr, len(bm.verts), shin))
    return p.build(coll, metal_of(mats, metal), 2.4)


# ================================================================== gauntlets
def build_gauntlets(fr, coll, mats, lm, metal, name):
    """Gauntlets: leather gloves (the hand's own skin, a hair off it), over
    each wrist a flared plate cuff on the forearm, a plate on the back of the
    hand and one over the knuckles."""
    p = Parts(fr, name)

    def keep_glove(s, dom):
        side_x = lm["wrist_x"] if s.x > 0 else lm["wrist_r_x"]
        if abs(s.x) < side_x - 0.034:
            return False
        return all(("Hand" in d or "ForeArm" in d) for d in dom)

    bm = W.cut_shell(fr, f"{name}_glove", keep_glove, offset_mm=1.6, relax=6)
    P = bm_points(bm)
    Wt = fr.weights_at(P)
    left = np.array([n.startswith("mixamorig:Left") for n in fr.wnames])
    right = np.array([n.startswith("mixamorig:Right") for n in fr.wnames])
    for i in range(len(P)):
        Wt[i, right if P[i, 0] > 0 else left] = 0.0
    Wt /= np.maximum(Wt.sum(1, keepdims=True), 1e-9)
    for f in bm.faces:
        f.material_index = 2
    p.add(bm, Wt)

    for side in ("Left", "Right"):
        elbow = bone_pt(fr, f"mixamorig:{side}ForeArm")
        wrist = bone_pt(fr, f"mixamorig:{side}Hand")
        fa, hd = f"mixamorig:{side}ForeArm", f"mixamorig:{side}Hand"
        # the cuff: a flared plate from about half way up the forearm to just
        # over the wrist, shaped round the forearm (wider than deep) and
        # standing off it more at its open end
        t_open, t_wrist = 0.52, 1.04
        lo = Loft(fr, elbow, wrist, lin(t_open, t_wrist, 12), ring(36),
                  lambda t: 12.0 + 13.0 * ((t_wrist - t) / (t_wrist - t_open)) ** 1.4,
                  lambda d, fa=fa, hd=hd: d in (fa, hd), front=Vector((0, 0, 1)),
                  smooth=3, closed=True)
        bm = lo.bmesh()
        edge_band(bm, TRIM_MM * MM, only=lambda v, lo=lo: lo.t_of(v.co) < t_open + 0.02)
        p.add(bm, rigid(fr, len(bm.verts), fa))

        # the plates on the back of the hand and over the knuckles: the side
        # of the hand the back of the wrist faces (away from the palm, which
        # the thumb is under)
        thumb = bone_pt(fr, f"mixamorig:{side}HandThumb2")
        mid1 = bone_pt(fr, f"mixamorig:{side}HandMiddle1")
        hand_axis = (mid1 - wrist).normalized()
        to_thumb = thumb - wrist
        to_thumb -= hand_axis * to_thumb.dot(hand_axis)
        across = to_thumb.normalized()
        back = hand_axis.cross(across).normalized()
        # pick the sign: the back of the hand is the side the fingers do not curl towards
        idx2 = bone_pt(fr, f"mixamorig:{side}HandIndex3") - bone_pt(fr, f"mixamorig:{side}HandIndex1")
        if idx2.dot(back) > 0:
            back = -back
        k1 = tuple(f"mixamorig:{side}Hand{f}1" for f in ("Index", "Middle", "Ring", "Pinky"))

        def keep_plate(s, dom, wrist=wrist, mid1=mid1, back=back, hd=hd, k1=k1):
            q = fr.arm_pt(s)
            if not all(d == hd or d in k1 for d in dom):
                return False
            if (q - wrist).dot(back) < 0.004 * U:
                return False
            t = (q - wrist).dot(mid1 - wrist) / (mid1 - wrist).length_squared
            return 0.10 <= t <= 1.18

        bm = W.cut_shell(fr, f"{name}_hand_{side}", keep_plate, offset_mm=6.0, relax=8)
        W.smooth_envelope(fr, bm, 6.0 * MM, steps=20)
        edge_band(bm, 0.6 * TRIM_MM * MM)
        knuckle_from = wrist + (mid1 - wrist) * 0.86
        P = bm_points(bm)
        Wt = rigid(fr, len(P), hd)
        # past the knuckles the plate goes with the fingers
        Wk = restricted(fr, P, lambda n, k1=k1, hd=hd: n in k1 or n == hd, hd)
        for i, q in enumerate(P):
            if (Vector(q) - knuckle_from).dot(hand_axis) > 0:
                Wt[i] = Wk[i]
        p.add(bm, smooth_weights(bm, Wt, 4))
    return p.build(coll, metal_of(mats, metal) + [mats["leather"]], 1.6)


# ================================================================== helmets
def head_points(fr):
    """The skull, face and round ears (armature space)."""
    mask = np.array([d.startswith("mixamorig:Head") or is_face(d) for d in fr.dom])
    pts = [fr.pts[mask]]
    ears = bpy.data.objects.get("Ears_Round")
    if ears is not None:
        A = fr.arm.matrix_world.inverted() @ ears.matrix_world
        pts.append(np.array([tuple(A @ v.co) for v in ears.data.vertices]))
    return np.vstack(pts)


def nose_tip(fr):
    ob = bpy.data.objects.get("Nose_Straight")
    if ob is None:
        return None
    A = fr.arm.matrix_world.inverted() @ ob.matrix_world
    P = np.array([tuple(A @ v.co) for v in ob.data.vertices])
    i = int(np.argmin(P[:, 1]))
    return Vector(P[i]), float(P[:, 2].min())


def build_helmet(fr, coll, mats, lm, metal, name, nasal=False, crest=False):
    """An open-faced helm: a bowl round the skull and ears down to the jaw,
    cheek guards either side of the face, a neck guard flaring out over the
    nape; a nasal bar down over the nose, or a crest down the middle."""
    H = head_points(fr)
    head = bone_pt(fr, "mixamorig:Head")
    top = float(H[:, 2].max())
    brow = max(bone_pt(fr, "brow_mid.L").z, bone_pt(fr, "brow_mid.R").z)
    eye = bone_pt(fr, "eye.L")
    cz = eye.z + 0.020 * U
    cy = float((H[:, 1].min() + H[:, 1].max()) / 2) + 0.004 * U
    c = Vector((0.0, cy, cz))
    rel = H - np.array(tuple(c))
    r = np.linalg.norm(rel, axis=1)
    d = rel / r[:, None]
    J, K = 72, 34
    TH_MAX = math.radians(150)
    clear = HELMET_OFF * MM
    R = np.zeros((K + 1, J))
    dirs = np.zeros((K + 1, J, 3))
    for k in range(K + 1):
        th = TH_MAX * k / K
        for j in range(J):
            ph = 2 * math.pi * j / J          # 0: forward (-Y), increasing towards +X (her left)
            v = np.array([math.sin(th) * math.sin(ph), -math.sin(th) * math.cos(ph), math.cos(th)])
            dirs[k, j] = v
            sel = d @ v > math.cos(math.radians(9))
            R[k, j] = r[sel].max() + clear if sel.any() else 0.0
    for k in range(K + 1):
        if (R[k] > 0).any():
            R[k][R[k] == 0] = R[k][R[k] > 0].min()
        elif k:
            R[k] = R[k - 1]
    # smooth round and down; never narrower below than the ring above round the skull
    for _ in range(6):
        R = 0.25 * np.roll(R, 1, 1) + 0.5 * R + 0.25 * np.roll(R, -1, 1)
        R[1:-1] = 0.25 * R[:-2] + 0.5 * R[1:-1] + 0.25 * R[2:]
    R[0] = R[0].mean()
    P = c[None, None, :] if False else None
    pts = np.array(tuple(c))[None, None, :] + dirs * R[..., None]
    z_bottom = lm.get("jaw_z", None)
    chin = float(H[:, 2][np.array([True] * len(H))].min())
    nape = head.z - 0.006 * U
    jaw = chin + 0.022 * U
    brow_edge = brow + 0.010 * U
    # the neck guard: the lower back rings flare out
    for k in range(K + 1):
        for j in range(J):
            q = pts[k, j]
            back = -math.cos(2 * math.pi * j / J)          # 1 at the back
            if back > 0.2 and q[2] < head.z + 0.05 * U:
                f = min(1.0, (head.z + 0.05 * U - q[2]) / (0.06 * U)) * (back - 0.2) / 0.8
                rx, ry = q[0] - c.x, q[1] - c.y
                n = math.hypot(rx, ry) or 1.0
                pts[k, j, 0] += rx / n * f * 14.0 * MM
                pts[k, j, 1] += ry / n * f * 14.0 * MM
    bm = bmesh.new()
    bv = [[bm.verts.new(tuple(pts[k, j])) for j in range(J)] for k in range(K + 1)]
    for k in range(K):
        for j in range(J):
            jj = (j + 1) % J
            q = [bv[k][j], bv[k][jj], bv[k + 1][jj], bv[k + 1][j]]
            if k == 0:
                q = [bv[k][j], bv[k + 1][jj], bv[k + 1][j]]
            ctr = sum((v.co for v in q), Vector()) / len(q)
            ph = math.atan2(ctr.x - c.x, -(ctr.y - c.y))       # 0 forward
            bottom = jaw + (nape - jaw) * max(0.0, -math.cos(ph)) ** 1.5
            if ctr.z < bottom:
                continue
            # the face: open below the brow between the cheek guards
            half = math.radians(50 if ctr.z > (brow_edge + jaw) / 2 else 44)
            if abs(ph) < half and ctr.z < brow_edge:
                continue
            try:
                bm.faces.new(q)
            except ValueError:
                pass
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # the edges: smooth the open rims a little
    for _ in range(4):
        rim = [v for v in bm.verts if v.is_boundary]
        for v in rim:
            nb = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(nb) == 2:
                v.co = v.co * 0.5 + (nb[0].co + nb[1].co) * 0.25
    edge_band(bm, TRIM_MM * MM)
    p = Parts(fr, name)
    p.add(bm, rigid(fr, len(bm.verts), "mixamorig:Head"))
    if nasal:
        tip = nose_tip(fr)
        if tip is not None:
            tip_p, nose_low = tip
            k_b = min(range(K + 1), key=lambda k: abs(pts[k, 0, 2] - brow_edge) + 99 * (pts[k, 0, 2] < brow_edge))
            start = Vector(tuple(pts[k_b, 0]))
            end = Vector((0.0, tip_p.y - 3.0 * MM, nose_low + 0.004 * U))
            w = 8.0 * MM
            bm = bmesh.new()
            n = 8
            rows = []
            for i in range(n + 1):
                t = i / n
                q = start.lerp(end, t)
                # bow it out a little, along the nose's ridge
                q.y -= 2.0 * MM * math.sin(math.pi * t)
                rows.append((bm.verts.new(q + Vector((-w * (1 - 0.3 * t), 0, 0))),
                             bm.verts.new(q + Vector((w * (1 - 0.3 * t), 0, 0)))))
            for i in range(n):
                bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
            p.add(bm, rigid(fr, len(bm.verts), "mixamorig:Head"))
    if crest:
        # a fin along the midline from the brow over the top to the back
        bm = bmesh.new()
        rows = []
        k0 = int(K * 0.28)
        line = [(pts[k, 0], k) for k in range(k0, 0, -1)] + [(pts[k, J // 2], -k) for k in range(0, int(K * 0.55))]
        n = len(line)
        for i, (q, _k) in enumerate(line):
            q = Vector(tuple(q))
            out = (q - c).normalized()
            t = i / (n - 1)
            h = 0.016 * U * math.sin(math.pi * min(1.0, t * 1.15)) ** 0.6
            rows.append((bm.verts.new(q - out * 2.0 * MM), bm.verts.new(q + out * h)))
        for i in range(n - 1):
            f = bm.faces.new((rows[i][0], rows[i][1], rows[i + 1][1], rows[i + 1][0]))
            f.material_index = 1
        p.add(bm, rigid(fr, len(bm.verts), "mixamorig:Head"))
    log(f"{name}: centre z {std_z(fr, c):.3f}, top {(top - fr.sole) / U:.3f}, brow {(brow - fr.sole) / U:.3f}, "
        f"chin {(chin - fr.sole) / U:.3f}, nape {(nape - fr.sole) / U:.3f}")
    return p.build(coll, metal_of(mats, metal), 2.0)


# ================================================================== main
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
    mats = armor_materials()
    for key in ITEMS:
        if only and key not in only:
            continue
        coll = collection_for(key)
        metal = "steel" if key.startswith("steel") else "iron"
        name = OBJECTS[key][0]
        if key == "chainmail_shirt":
            build_chainmail_shirt(fr, coll, mats, lm)
        elif key == "chainmail_pants":
            build_chainmail_pants(fr, coll, mats, lm)
        elif key.endswith("chestplate"):
            build_chestplate(fr, coll, mats, lm, metal, name)
        elif key.endswith("leg_plating"):
            build_leg_plating(fr, coll, mats, lm, metal, name)
        elif key.endswith("gauntlets"):
            build_gauntlets(fr, coll, mats, lm, metal, name)
        elif key.endswith("helmet"):
            build_helmet(fr, coll, mats, lm, metal, name, nasal=metal == "iron", crest=metal == "steel")
    if out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
        log("saved", out)


if __name__ == "__main__":
    main()
    print("=== DONE ===")
